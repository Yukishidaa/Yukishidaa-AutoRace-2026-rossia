#!/usr/bin/env python3
"""Capture grouped training, validation and held-out AutoRace segmentation scenes."""

import argparse
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET

from road_segmentation_pilot import capture, make_scene


# Each group occupies its own track section or obstacle arrangement. The paired
# clear scene shares occlusion-test camera poses and is used only for evaluation.
GROUPS = {
    'train_south': ('train', [(-1.35, -1.73, 0), (-.95, -1.72, 0), (-.55, -1.73, 0), (-.15, -1.76, 0)], ()),
    'train_braking': ('train', [(.45, -1.76, 0), (.75, -1.76, 0), (1.05, -1.76, 0), (1.35, -1.75, .10)], ()),
    'train_southeast': ('train', [(1.65, -1.73, .25), (1.93, -1.58, .62), (2.03, -1.35, 1.03), (2.10, -1.12, 1.40)], ()),
    'train_east': ('train', [(2.10, -.90, 1.57), (2.11, -.57, 1.57), (2.10, -.13, 1.57), (2.12, .22, 1.57)], ()),
    'train_zigzag': ('train', [(1.24, 1.65, 3.72), (1.02, 1.46, 3.60), (.79, 1.43, 3.02), (.52, 1.60, 2.67)], ()),
    'train_inner': ('train', [(.01, .16, 0), (.31, .12, -.16), (.68, .06, -.27), (1.07, -.15, -1.20)], ()),
    'train_return': ('train', [(1.08, -.52, -1.90), (.94, -.77, -2.35), (.62, -.88, 3.14), (.30, -.91, 3.14)], ()),
    'train_southwest': ('train', [(-1.75, -1.74, 3.14), (-2.03, -1.65, 2.61), (-2.16, -1.40, 1.55), (-2.12, -1.13, .57)], ()),
    'train_occluded': ('train', [(2.10, -.90, 1.57), (2.12, -.81, 1.57), (2.08, -.66, 1.57), (2.10, -.52, 1.57)],
                       ((1.85, -.17, 0.41), (2.33, .01, -.10))),
    'val_northwest': ('validation', [(-1.46, 1.73, 3.14), (-1.72, 1.71, 3.45), (-1.99, 1.54, 4.00), (-2.12, 1.26, 4.62)], ()),
    'val_return': ('validation', [(-.42, -.87, 3.14), (-.62, -.88, 3.05), (-.90, -.90, 3.14), (-1.19, -.94, 3.10)], ()),
    'val_occluded': ('validation', [(-1.47, 1.71, 3.14), (-1.57, 1.70, 3.19), (-1.65, 1.72, 3.19), (-1.76, 1.74, 3.25)],
                     ((-2.03, 1.42, .20),)),
    'test_turn': ('test', [(2.12, .82, 1.57), (2.10, 1.14, 1.80), (1.96, 1.44, 2.26), (1.71, 1.64, 2.80)], ()),
    'test_west_turn': ('test', [(-2.15, .81, -1.57), (-2.13, .49, -1.43), (-2.04, .23, -1.11), (-1.87, .08, -.70)], ()),
}
OCCLUSION_POSES = [(-.69, 1.71, 3.14), (-.78, 1.74, 3.19), (-.86, 1.72, 3.10), (-.95, 1.74, 3.18)]
GROUPS['test_occlusion'] = ('test', OCCLUSION_POSES, ((-1.42, 1.49, .1), (-1.66, 1.99, -.4)))
GROUPS['reference_clear'] = ('reference', OCCLUSION_POSES, ())


def views_for(group, anchors):
    seed = 'paired_occlusion' if group in ('test_occlusion', 'reference_clear') else group
    rng = random.Random(seed)
    views = {}
    for i, (x, y, yaw) in enumerate(anchors):
        for j in range(3):
            shift_x, shift_y, dyaw = (0, 0, 0) if j == 0 else (
                rng.uniform(-.075, .075), rng.uniform(-.085, .085), rng.uniform(-.15, .15)
            )
            views[f'{group}_{i}_{j}'] = (x + shift_x, y + shift_y, yaw + dyaw,
                                           rng.uniform(-.035, .035), rng.uniform(-.009, .009))
    return views


def configure_world(world, group, blocks):
    seed = 'paired_occlusion' if group in ('test_occlusion', 'reference_clear') else group
    rng = random.Random(seed)
    light = world.find('light/diffuse')
    if light is not None:
        diffuse = rng.uniform(.62, .96)
        light.text = f'{diffuse} {diffuse * .96} {diffuse * .91} 1'
    for model in world.findall('model'):
        if model.get('name', '').startswith('work_block_'):
            label_obstacle(model)
    for i, (x, y, yaw) in enumerate(blocks):
        model = ET.SubElement(world, 'model', name=f'seg_occluder_{i}')
        ET.SubElement(model, 'static').text = 'true'
        ET.SubElement(model, 'pose').text = f'{x} {y} 0.105 0 0 {yaw}'
        link = ET.SubElement(model, 'link', name='block')
        visual = ET.SubElement(link, 'visual', name='body')
        box = ET.SubElement(ET.SubElement(visual, 'geometry'), 'box')
        ET.SubElement(box, 'size').text = '0.19 0.25 0.21'
        material = ET.SubElement(visual, 'material')
        color = '0.82 0.23 0.05 1' if i == 0 else '0.37 0.29 0.65 1'
        ET.SubElement(material, 'ambient').text = color
        ET.SubElement(material, 'diffuse').text = color
        label_obstacle(model)


def label_obstacle(model):
    plugin = ET.SubElement(model, 'plugin', filename='gz-sim-label-system', name='gz::sim::systems::Label')
    ET.SubElement(plugin, 'label').text = '5'


def write_index(output):
    rows = []
    for group, (split, _, _) in GROUPS.items():
        path = output / group
        stats = path / 'pixel_counts.json'
        if not stats.exists():
            continue
        for view, counts in json.loads(stats.read_text()).items():
            rows.append({'group': group, 'split': split, 'view': view,
                         'rgb': f'{group}/{view}_rgb.png', 'mask': f'{group}/{view}_labels.png',
                         'pixel_counts': counts['256x192']})
    (output / 'dataset.json').write_text(json.dumps({'labels': {'0': 'ignore', '1': 'road', '2': 'white',
                                                               '3': 'yellow', '4': 'outside', '5': 'obstacle'},
                                                    'frames': rows}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--group', choices=GROUPS, action='append', help='Capture only the named groups')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for group in args.group or GROUPS:
        _, anchors, blocks = GROUPS[group]
        folder = output / group
        if (folder / 'pixel_counts.json').exists():
            continue
        folder.mkdir(exist_ok=True)
        views = views_for(group, anchors)
        scene = make_scene(folder, views, (256, 192), lambda world: configure_world(world, group, blocks))
        capture(scene, views, required_labels={0, 1})
        write_index(output)
        print(f'{group}: {len(views)} pairs', flush=True)


if __name__ == '__main__':
    main()
