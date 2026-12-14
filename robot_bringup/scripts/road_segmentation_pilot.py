#!/usr/bin/env python3
"""Generate Gazebo RGB and semantic-label pairs at three AutoRace start poses."""

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

import yaml


ROOT = Path(__file__).resolve().parents[2]
# Gazebo emits 0 for unlabelled objects and the background above the track.
LABELS = {'asphalt': 1, 'accel_zone': 1, 'braking_zone': 1,
          'white_tape': 2, 'yellow_tape': 3, 'background': 4}
VIEWS = {'center': (-1.42, -1.74, 0.0), 'left': (-1.42, -1.62, -0.10),
         'right': (-1.42, -1.86, 0.10)}


def make_scene(output):
    world_file = ROOT / 'robot_bringup/worlds/autorace_2026.sdf'
    tree = ET.parse(world_file)
    world = tree.find('world')
    for uri in world.findall('.//mesh/uri'):
        uri.text = (world_file.parent / uri.text).as_uri()
    for value in world.findall('.//albedo_map'):
        if value.text.startswith('file://'):
            value.text = (world_file.parent / value.text.removeprefix('file://')).as_uri()
    for visual in world.findall("./model[@name='track_surface']/link/visual"):
        label = LABELS.get(visual.get('name'))
        if label is not None:
            plugin = ET.SubElement(visual, 'plugin', filename='gz-sim-label-system', name='gz::sim::systems::Label')
            ET.SubElement(plugin, 'label').text = str(label)

    params = yaml.safe_load((ROOT / 'robot_description/config/robocar_params.yaml').read_text())
    camera_x, camera_y, camera_z = map(float, params['camera_xyz'].split())
    camera_height = camera_z + params['wheel_radius']
    for view, (x, y, yaw) in VIEWS.items():
        model = ET.SubElement(world, 'model', name=f'road_pilot_{view}')
        ET.SubElement(model, 'static').text = 'true'
        ET.SubElement(model, 'pose').text = f'{x} {y} 0 0 0 {yaw}'
        link = ET.SubElement(model, 'link', name='camera_mount')
        sensor = ET.SubElement(link, 'sensor', type='segmentation', name=f'road_{view}')
        ET.SubElement(sensor, 'pose').text = f'{camera_x} {camera_y} {camera_height} {params["camera_rpy"]}'
        ET.SubElement(sensor, 'topic').text = f'/road_training/{view}'
        ET.SubElement(sensor, 'always_on').text = 'true'
        ET.SubElement(sensor, 'update_rate').text = '5'
        camera = ET.SubElement(sensor, 'camera')
        ET.SubElement(camera, 'segmentation_type').text = 'semantic'
        ET.SubElement(camera, 'horizontal_fov').text = str(params['camera_hfov_rad'])
        image = ET.SubElement(camera, 'image')
        ET.SubElement(image, 'width').text = str(params['camera_width'])
        ET.SubElement(image, 'height').text = str(params['camera_height'])
        clip = ET.SubElement(camera, 'clip')
        ET.SubElement(clip, 'near').text = '0.02'
        ET.SubElement(clip, 'far').text = '12.0'
        rgb_sensor = copy.deepcopy(sensor)
        rgb_sensor.set('type', 'camera')
        rgb_sensor.set('name', f'rgb_{view}')
        rgb_sensor.find('topic').text = f'/road_training/{view}/rgb'
        rgb_camera = rgb_sensor.find('camera')
        rgb_camera.remove(rgb_camera.find('segmentation_type'))
        ET.SubElement(rgb_camera.find('image'), 'format').text = 'R8G8B8'
        link.append(rgb_sensor)

    scene = output / 'road_segmentation.sdf'
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    manifest = {'views': VIEWS, 'visual_labels': LABELS, 'ignore_label': 0,
                'resolution': [params['camera_width'], params['camera_height']]}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return scene


def capture(scene):
    import cv2
    from gz.msgs.image_pb2 import Image
    from gz.transport import Node
    import numpy as np

    output = scene.parent
    os.environ['GZ_PARTITION'] = f'road_segmentation_pilot_{os.getpid()}'
    gz_node = Node()
    frames = {view: {'rgb': {}, 'labels_map': {}} for view in VIEWS}

    def collect(stream):
        def receive(message):
            stamp = message.header.stamp
            stream[(stamp.sec, stamp.nsec)] = (message.width, message.height, message.step, message.data)
        return receive

    for view, streams in frames.items():
        for kind, stream in streams.items():
            gz_node.subscribe(Image, f'/road_training/{view}/{kind}', collect(stream))

    with (output / 'gazebo.log').open('w') as log:
        sim = subprocess.Popen(['gz', 'sim', '-s', '-r', '--headless-rendering', str(scene)],
                               stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline and sim.poll() is None:
                common = {view: streams['rgb'].keys() & streams['labels_map'].keys()
                          for view, streams in frames.items()}
                if all(common.values()):
                    break
                time.sleep(0.20)
            else:
                raise RuntimeError(f'Gazebo did not save all three RGB/mask pairs. See {output / "gazebo.log"}')
        finally:
            if sim.poll() is None:
                sim.terminate()
                try:
                    sim.wait(3)
                except subprocess.TimeoutExpired:
                    sim.kill()
                    sim.wait()

    stats = {}
    for view, streams in frames.items():
        stamp = min(common[view])
        decoded = []
        for stream in streams.values():
            width, height, step, data = stream[stamp]
            pixels = np.frombuffer(data, np.uint8).reshape(height, step)[:, :width * 3]
            decoded.append(pixels.reshape(height, width, 3))
        image, mask = decoded
        if image.shape != mask.shape or np.any(mask != mask[:, :, :1]):
            raise RuntimeError(f'Invalid semantic pair saved for {view}')
        cv2.imwrite(str(output / f'{view}_rgb.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output / f'{view}_labels.png'), mask[:, :, 0])
        counts = {}
        for size in ((image.shape[1], image.shape[0]), (256, 192)):
            resized = cv2.resize(mask[:, :, 0], size, interpolation=cv2.INTER_NEAREST_EXACT)
            ids, pixels = np.unique(resized, return_counts=True)
            if set(ids) != {0, 1, 2, 3, 4}:
                raise RuntimeError(f'Missing or unexpected semantic classes for {view} at {size}: {ids}')
            counts[f'{size[0]}x{size[1]}'] = {int(label): int(count) for label, count in zip(ids, pixels)}
        stats[view] = counts
    (output / 'pixel_counts.json').write_text(json.dumps(stats, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Fresh directory for the SDF and captured pairs')
    parser.add_argument('--capture', action='store_true', help='Run Gazebo and verify the saved pairs')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene = make_scene(output)
    print(scene)
    if args.capture:
        capture(scene)
        print(output / 'pixel_counts.json')


if __name__ == '__main__':
    main()
