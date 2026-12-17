"""Generate full AutoRace worlds and read back installed static block poses.

Test-only utility. No ROS publishers or controller imports.
"""
import argparse
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

WORLD = Path(__file__).resolve().parents[1] / 'worlds/autorace_2026.sdf'
BLOCKS = ('work_block_1', 'work_block_2', 'work_block_3')
LAYOUTS = {
    'original': None,
    'mirrored': [(-.19, 1.908, 0.), (-.68, 1.532, 0.), (-1.17, 1.908, 0.)],
    'shifted': [(-.15, 1.550, .09), (-.72, 1.899, -.12), (-1.25, 1.522, .13)],
}


def prepare(layout, output):
    tree = ET.parse(WORLD)
    for uri in tree.findall('.//mesh/uri') + tree.findall('.//albedo_map'):
        uri.text = (WORLD.parent / uri.text.removeprefix('file://')).as_uri()
    if LAYOUTS[layout] is not None:
        for name, (x, y, angle) in zip(BLOCKS, LAYOUTS[layout], strict=True):
            tree.find(f".//model[@name='{name}']/pose").text = f'{x} {y} 0 0 0 {angle}'
    with output.open('xb') as stream:
        tree.write(stream)


def snapshot(output):
    from gz.msgs.empty_pb2 import Empty
    from gz.msgs.scene_pb2 import Scene
    from gz.transport import Node

    node = Node()
    ok, scene = node.request('/world/autorace_2026/scene/info', Empty(), Empty, Scene, 5000)
    if not ok:
        raise RuntimeError('Gazebo scene unavailable')
    poses = {}
    for model in scene.model:
        if model.name in BLOCKS:
            p, q = model.pose.position, model.pose.orientation
            if abs(q.x) + abs(q.y) > 1e-5:
                raise ValueError('Expected upright blocks')
            poses[model.name] = [p.x, p.y, p.z, 0., 0., 2*math.atan2(q.z, q.w)]
    if set(poses) != set(BLOCKS):
        raise RuntimeError('Incomplete block layout')
    with output.open('x') as stream:
        json.dump(poses, stream, indent=2)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=[*LAYOUTS, 'snapshot'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.action == 'snapshot':
        snapshot(args.output)
    else:
        prepare(args.action, args.output)
