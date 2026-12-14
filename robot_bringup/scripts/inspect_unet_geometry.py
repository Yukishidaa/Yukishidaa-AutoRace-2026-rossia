#!/usr/bin/env python3
"""Inspect metric lane geometry from saved U-Net predictions, without ROS control."""

import argparse
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'robocar_controller'))
from robocar_controller.lane_geometry import CameraGround, boundary_candidates, choose_boundary, center_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('predictions', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    params = yaml.safe_load((ROOT / 'robot_description/config/robocar_params.yaml').read_text())
    width, height = params['camera_width'], params['camera_height']
    camera_x, camera_y, camera_z = map(float, params['camera_xyz'].split())
    pitch = float(params['camera_rpy'].split()[1])
    camera = CameraGround(width, height, width / (2 * math.tan(params['camera_hfov_rad'] / 2)),
                          camera_z + params['wheel_radius'], pitch, camera_x, camera_y)
    results = []
    entries = json.loads((args.dataset / 'dataset.json').read_text())['frames']
    for row in entries:
        if row['split'] != 'test':
            continue
        label = cv2.imread(str(args.predictions / (row['view'] + '_mask.png')), cv2.IMREAD_UNCHANGED)
        image = cv2.imread(str(args.dataset / row['rgb']))
        if label is None or label.ndim != 2 or image is None or image.shape[:2] != label.shape:
            raise ValueError(f'Missing or incompatible image and prediction: {row["view"]}')
        label = cv2.resize(label, (width, height), interpolation=cv2.INTER_NEAREST)
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
        roi_top, roi_bottom = int(height * .43), int(height * .84)
        bounds = []
        for class_id, side in ((3, 1), (2, -1)):
            mask = (label[roi_top:roi_bottom] == class_id).astype(np.uint8) * 255
            bounds.append(choose_boundary(boundary_candidates(mask, roi_top, camera), side, .65, None))
        path = center_path(*bounds, .65)
        for boundary, color in zip(bounds, ((0, 255, 255), (255, 255, 0))):
            if boundary is not None:
                points = [camera.to_pixel(float(x), boundary.lateral(float(x)))
                          for x in np.linspace(boundary.near, boundary.far, 20)]
                cv2.polylines(image, [np.asarray(points, np.int32)], False, color, 2)
        if path:
            points = [camera.to_pixel(*point) for point in path]
            cv2.polylines(image, [np.asarray(points, np.int32)], False, (0, 255, 0), 2)
        mode = 'two boundaries' if all(b is not None for b in bounds) else ('one boundary' if any(b is not None for b in bounds) else 'no boundary')
        cv2.putText(image, mode, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 2)
        cv2.imwrite(str(args.output / (row['view'] + '.png')), image)
        results.append({'view': row['view'], 'group': row['group'], 'yellow_detected': bounds[0] is not None,
                        'white_detected': bounds[1] is not None, 'path_points': len(path),
                        'path_base_link_m': path})
    (args.output / 'geometry.json').write_text(json.dumps(results, indent=2) + '\n')
    print(f'Processed {len(results)} frames, paths: {sum(bool(r["path_points"]) for r in results)}')


if __name__ == '__main__':
    main()
