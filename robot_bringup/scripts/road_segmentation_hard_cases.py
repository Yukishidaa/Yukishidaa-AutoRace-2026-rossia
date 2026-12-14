#!/usr/bin/env python3
"""Extend a Gazebo segmentation dataset with verified yellow-tape hard cases."""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from road_segmentation_dataset import configure_world, views_for
from road_segmentation_pilot import capture, make_scene


# Held-out v1 test poses are absent from this list. Obstacle arrangements are
# paired with the same pose and lighting with the added boxes removed.
EAST = [(2.13, -.83, 1.18), (2.16, -.56, 1.20), (2.14, -.31, 1.18), (2.12, -.07, 1.22)]
SOUTH = [(-.87, -1.78, -.30), (-.61, -1.80, -.24), (-.32, -1.81, -.28), (-.12, -1.77, -.33)]
INNER = [(.15, .12, -.28), (.35, .10, -.34), (.55, .03, -.44), (.74, -.10, -.55)]
RETURN = [(.86, -.93, 2.85), (.67, -.94, 2.88), (.52, -.95, 2.90), (.35, -.97, 2.90)]
NORTHWEST = [(-1.43, 1.74, 2.86), (-1.59, 1.74, 2.83), (-1.72, 1.73, 2.90), (-1.82, 1.71, 3.03)]
WEST_ENTRY = [(-2.10, 1.56, -1.60), (-2.13, 1.44, -1.57), (-2.12, 1.31, -1.58), (-2.14, 1.21, -1.56)]
GROUPS = {
    'thin_east': ('train', EAST, ()),
    'thin_south': ('train', SOUTH, ()),
    'thin_inner': ('train', INNER, ()),
    'thin_return': ('train', RETURN, ()),
    'thin_zigzag': ('train', [(1.18, 1.56, 3.65), (1.04, 1.51, 3.46), (.74, 1.42, 3.16), (.56, 1.54, 2.85)], ()),
    'thin_southeast': ('train', [(1.59, -1.80, .05), (1.88, -1.66, .32), (2.02, -1.47, .64), (2.13, -1.26, .95)], ()),
    'thin_east_edge': ('train', [(x + .035, y + .09, yaw - .22) for x, y, yaw in EAST], ()),
    'thin_south_edge': ('train', [(x + .07, y - .035, yaw - .24) for x, y, yaw in SOUTH], ()),
    'thin_inner_edge': ('train', [(x - .08, y - .06, yaw - .32) for x, y, yaw in INNER], ()),
    'covered_east': ('train', [(x, y, yaw + .32) for x, y, yaw in EAST], ((1.77, .31, .12),)),
    'covered_south': ('train', [(x, y, yaw + .34) for x, y, yaw in SOUTH], ((.28, -1.40, -.10),)),
    'covered_inner': ('train', [(x, y, yaw + .32) for x, y, yaw in INNER], ((.96, .34, .18),)),
    'covered_return': ('train', [(x, y, yaw + .25) for x, y, yaw in RETURN], ((-.04, -1.20, .10),)),
    'covered_east_far': ('train', [(x, y + .08, yaw + .36) for x, y, yaw in EAST], ((1.75, .60, -.38), (1.81, .10, .42))),
    'covered_south_far': ('train', [(x + .16, y, yaw + .41) for x, y, yaw in SOUTH], ((.70, -1.40, .37), (1.05, -1.42, -.14))),
    'thin_northwest_val': ('validation', NORTHWEST, ()),
    'covered_northwest_val': ('validation', [(x, y, yaw + .32) for x, y, yaw in NORTHWEST], ((-2.03, 1.39, .24),)),
    'thin_west_entry_val': ('validation', [(x, y, yaw - .38) for x, y, yaw in WEST_ENTRY], ()),
    'covered_west_entry_val': ('validation', WEST_ENTRY, ((-1.78, .82, -.22), (-1.79, 1.03, .15))),
}


def acquire(folder, group, views, boxes):
    folder.mkdir(exist_ok=True)
    if not (folder / 'pixel_counts.json').exists():
        scene = make_scene(folder, views, (256, 192), lambda world: configure_world(world, group, boxes))
        capture(scene, views, required_labels={0, 1})


def load_mask(path):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.shape != (192, 256):
        raise ValueError(f'Invalid semantic mask: {path}')
    return mask


def extend(base, output):
    manifest = json.loads((base / 'dataset.json').read_text())
    for row in manifest['frames']:
        for kind in ('rgb', 'mask'):
            path = Path(row[kind])
            target = output / path
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(base / path, target)
    rows = manifest['frames'][:]
    audit = {}
    for group, (split, anchors, blocks) in GROUPS.items():
        views = views_for(group, anchors)
        folder = output / group
        acquire(folder, group, views, blocks)
        clear = output / f'{group}_clear'
        if blocks:
            acquire(clear, group, views, ())
        kept = 0
        for view in views:
            filename = f'{view}_labels.png'
            mask = load_mask(folder / filename)
            yellow_pixels = int(np.count_nonzero(mask == 3))
            hidden_yellow = (int(np.count_nonzero((load_mask(clear / filename) == 3) & (mask == 5)))
                             if blocks else 0)
            if (blocks and hidden_yellow < 4) or (not blocks and not 8 <= yellow_pixels <= 160):
                continue
            ids, counts = np.unique(mask, return_counts=True)
            rows.append({'group': group, 'split': split, 'view': view,
                         'rgb': f'{group}/{view}_rgb.png', 'mask': f'{group}/{filename}',
                         'pixel_counts': {int(k): int(n) for k, n in zip(ids, counts)},
                         'visible_yellow_pixels': yellow_pixels, 'hidden_yellow_pixels': hidden_yellow})
            kept += 1
        audit[group] = {'captured': len(views), 'selected': kept, 'split': split}
        print(f'{group}: {kept}/{len(views)} selected', flush=True)
    manifest['frames'] = rows
    (output / 'dataset.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (output / 'hard_case_counts.json').write_text(json.dumps(audit, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    base, output = args.base.resolve(), args.output.resolve()
    if base == output:
        parser.error('Use a new output directory to keep the original dataset intact')
    output.mkdir(parents=True, exist_ok=True)
    extend(base, output)


if __name__ == '__main__':
    main()
