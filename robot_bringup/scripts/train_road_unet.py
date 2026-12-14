#!/usr/bin/env python3
"""Train and evaluate a tiny CPU U-Net on paired Gazebo PNGs. No ROS runtime."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


NAMES = ('road', 'white', 'yellow', 'outside', 'obstacle')
COLORS = np.array([[0, 0, 0], [75, 190, 65], [240, 240, 240],
                   [0, 220, 245], [210, 135, 80], [190, 70, 235]], np.uint8)


def double_conv(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
    )


class RoadUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList([double_conv(3, 12), double_conv(12, 24), double_conv(24, 32)])
        self.bottom = double_conv(32, 48)
        self.decoders = nn.ModuleList([double_conv(48 + 32, 32), double_conv(32 + 24, 24), double_conv(24 + 12, 12)])
        self.head = nn.Conv2d(12, len(NAMES), 1)

    def forward(self, image):
        skips = []
        for encoder in self.encoders:
            skip = encoder(image)
            skips.append(skip)
            image = F.max_pool2d(skip, 2)
        image = self.bottom(image)
        for decoder, skip in zip(self.decoders, reversed(skips)):
            image = F.interpolate(image, size=skip.shape[-2:], mode='bilinear', align_corners=False)
            image = decoder(torch.cat((image, skip), dim=1))
        return self.head(image)


class Pairs(Dataset):
    def __init__(self, dataset, frames, augment=False):
        self.samples = []
        self.augment = augment
        for row in frames:
            image = cv2.imread(str(dataset / row['rgb']))
            mask = cv2.imread(str(dataset / row['mask']), cv2.IMREAD_UNCHANGED)
            if image is None or mask is None or mask.shape != (192, 256) or image.shape != (192, 256, 3):
                raise ValueError(f'Invalid image pair: {row["view"]}')
            if int(mask.max()) > len(NAMES):
                raise ValueError(f'Unknown label: {row["view"]}')
            self.samples.append((cv2.cvtColor(image, cv2.COLOR_BGR2RGB), mask, row['view']))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, mask, view = self.samples[index]
        if self.augment and random.random() < .5:
            image = image[:, ::-1]
            mask = mask[:, ::-1]
        x = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255
        if self.augment:
            channels = torch.empty(3, 1, 1).uniform_(.92, 1.08)
            x = (x * channels * random.uniform(.82, 1.20) + random.uniform(-.045, .045)).clamp(0, 1)
        return x, torch.from_numpy(mask.copy()).long() - 1, view


def loss_for(logits, labels, weights):
    loss = F.cross_entropy(logits, labels, weight=weights, ignore_index=-1)
    valid = labels >= 0
    probabilities = logits.softmax(dim=1)
    for lane in (1, 2):
        target = (labels == lane).float()
        prediction = probabilities[:, lane] * valid
        overlap = (target * prediction).sum()
        loss += .25 * (1 - (2 * overlap + 1) / (target.sum() + prediction.sum() + 1))
    return loss


def scores(confusion):
    diagonal = confusion.diagonal().astype(float)
    union = confusion.sum(0) + confusion.sum(1) - diagonal
    iou = np.divide(diagonal, union, out=np.full(len(NAMES), np.nan), where=union > 0)
    return {'iou': {name: float(value) if np.isfinite(value) else None for name, value in zip(NAMES, iou)},
            'mIoU': float(np.nanmean(iou)), 'tape_mIoU': float(np.nanmean(iou[1:3]))}


def tape_errors(prediction, truth):
    # Symmetric distance restricted to known pixels, with explicit missing/excess counts.
    result = {}
    for lane, name in ((2, 'white'), (3, 'yellow')):
        predicted = (prediction == lane) & (truth != 0)
        expected = truth == lane
        distances = []
        if predicted.any() and expected.any():
            for source, target in ((predicted, expected), (expected, predicted)):
                distance = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                distances.append(distance[source])
        result[name] = (sum(int((d <= 2).sum()) for d in distances),
                        int(predicted.sum() + expected.sum()),
                        int(expected.any() and not predicted.any()))
    return result


@torch.inference_mode()
def evaluate(model, loader, groups=None, output=None, samples=None, clear_masks=None):
    model.eval()
    confusions = defaultdict(lambda: np.zeros((len(NAMES), len(NAMES)), dtype=np.int64))
    tapes = defaultdict(lambda: np.zeros((2, 3), dtype=np.int64))
    occluded, hallucinated, occlusion_views = 0, 0, 0
    for images, labels, names in loader:
        pred = model(images.contiguous(memory_format=torch.channels_last)).argmax(1).numpy()
        for est, label, name in zip(pred, labels.numpy(), names):
            valid = label >= 0
            confusion = np.bincount((len(NAMES) * label[valid] + est[valid]),
                                    minlength=len(NAMES) ** 2).reshape(len(NAMES), len(NAMES))
            confusions['all'] += confusion
            if groups is None:
                continue
            group = groups[name]
            confusions[group] += confusion
            label = label + 1
            est = est + 1
            error = np.array(list(tape_errors(est, label).values()))
            tapes['all'] += error
            tapes[group] += error
            if group == 'test_occlusion':
                clear = clear_masks[name.removeprefix('test_occlusion_')]
                hidden = np.isin(clear, (2, 3)) & (label == 5)
                occluded += int(hidden.sum())
                occlusion_views += int(hidden.any())
                hallucinated += int((hidden & np.isin(est, (2, 3))).sum())
            rgb = cv2.cvtColor(samples[name], cv2.COLOR_RGB2BGR)
            # Keep raw predictions for inspection. Masks display arbitrary output over ignored pixels.
            visible_prediction = np.where(label > 0, est, 0)
            comparison = np.concatenate((rgb, COLORS[label], COLORS[visible_prediction]), axis=1)
            cv2.imwrite(str(output / f'{name}.png'), comparison)
            cv2.imwrite(str(output / f'{name}_mask.png'), est.astype(np.uint8))
    result = {name: scores(confusion) for name, confusion in confusions.items()}
    for group, values in tapes.items():
        result[group]['tape_within_2px'] = {
            name: {'symmetric_fraction': float(hit / total) if total else None, 'missing_frames': int(missing)}
            for name, (hit, total, missing) in zip(('white', 'yellow'), values)
        }
    if groups is not None:
        result['occlusion_check'] = {
            'frames_with_hidden_tape': occlusion_views, 'hidden_tape_pixels': occluded,
            'hidden_pixels_predicted_as_tape': hallucinated,
            'hallucination_fraction': hallucinated / occluded if occluded else None,
        }
    return result


@torch.inference_mode()
def latency(model, image):
    image = image.unsqueeze(0).contiguous(memory_format=torch.channels_last)
    for _ in range(10):
        model(image)
    durations = []
    for _ in range(40):
        start = time.perf_counter()
        model(image)
        durations.append(1000 * (time.perf_counter() - start))
    return {f'p{p}_ms': float(np.percentile(durations, p)) for p in (50, 95)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--init-checkpoint', type=Path, help='Start from existing U-Net weights')
    parser.add_argument('--lr', type=float, help='Initial learning rate (default: 0.002, or 0.0003 for fine-tuning)')
    args = parser.parse_args()
    learning_rate = args.lr if args.lr is not None else (.0003 if args.init_checkpoint else .002)
    if learning_rate <= 0 or args.epochs < 1:
        parser.error('--lr and --epochs must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    manifest = json.loads((args.dataset / 'dataset.json').read_text())
    splits = {key: [row for row in manifest['frames'] if row['split'] == key]
              for key in ('train', 'validation', 'test', 'reference')}
    if not all(splits.values()):
        raise ValueError('Dataset requires train, validation, test and paired-clear reference sets')
    sets = {key: Pairs(args.dataset, rows, key == 'train') for key, rows in splits.items()}
    loaders = {key: DataLoader(dataset, batch_size=8, shuffle=(key == 'train')) for key, dataset in sets.items()}
    frequencies = np.bincount(np.concatenate([mask.ravel() for _, mask, _ in sets['train'].samples]), minlength=6)[1:]
    if not np.all(frequencies):
        raise ValueError('All trained classes must appear in training masks')
    weights = torch.tensor(np.sqrt(frequencies.max() / frequencies).clip(1, 5), dtype=torch.float32)
    model = RoadUNet().to(memory_format=torch.channels_last)
    if args.init_checkpoint:
        initial = torch.load(args.init_checkpoint, map_location='cpu', weights_only=True)
        if tuple(initial['labels']) != NAMES or initial['resolution'] != [256, 192]:
            raise ValueError('Checkpoint labels or resolution do not match this model')
        model.load_state_dict(initial['weights'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=learning_rate / 10)
    checkpoint = args.output / 'road_unet.pt'
    history = []
    best = -1
    start = time.perf_counter()
    source = str(args.init_checkpoint) if args.init_checkpoint else None
    if args.init_checkpoint:
        validation = evaluate(model, loaders['validation'])['all']
        best = (validation['mIoU'] + validation['tape_mIoU']) / 2
        torch.save({'weights': model.state_dict(), 'labels': NAMES, 'seed': args.seed,
                    'epoch': 0, 'validation': validation, 'resolution': [256, 192],
                    'init_checkpoint': source}, checkpoint)
        history.append({'epoch': 0, 'validation': validation})
        print(json.dumps(history[-1]), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for images, labels, _ in loaders['train']:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_for(model(images.contiguous(memory_format=torch.channels_last)), labels, weights)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        validation = evaluate(model, loaders['validation'])['all']
        score = (validation['mIoU'] + validation['tape_mIoU']) / 2
        if score > best:
            best = score
            torch.save({'weights': model.state_dict(), 'labels': NAMES, 'seed': args.seed,
                        'epoch': epoch, 'validation': validation, 'resolution': [256, 192],
                        'init_checkpoint': source}, checkpoint)
        entry = {'epoch': epoch, 'loss': float(np.mean(losses)), 'validation': validation}
        history.append(entry)
        (args.output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(json.dumps(entry), flush=True)

    selected = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(selected['weights'])
    predictions = args.output / 'test_predictions'
    predictions.mkdir()
    metrics = evaluate(model, loaders['test'], {row['view']: row['group'] for row in splits['test']}, predictions,
                       {name: image for image, _, name in sets['test'].samples},
                       {name.removeprefix('reference_clear_'): mask for _, mask, name in sets['reference'].samples})
    report = {'checkpoint_epoch': selected['epoch'], 'torch': torch.__version__, 'threads': args.threads,
              'init_checkpoint': source, 'learning_rate': learning_rate,
              'parameters': sum(param.numel() for param in model.parameters()), 'seed': args.seed,
              'splits': {name: len(rows) for name, rows in splits.items()},
              'seconds_training_and_evaluation': time.perf_counter() - start,
              'validation': selected['validation'], 'test': metrics, 'single_frame_inference': latency(model, sets['test'][0][0])}
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
