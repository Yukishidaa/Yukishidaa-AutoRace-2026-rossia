"""Read-only, robot-up visualization of the local road and Nav2 costmap."""
import argparse
from collections import deque
import json
import math
from pathlib import Path as File
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
import yaml

SIZE = 540
CENTER = np.array([270., 338.])
SCALE = 310.
WINDOW = 'Robocar | Local road'
ROAD, PATH, TRACE = (67, 55, 42), (102, 240, 118), (240, 175, 74)


def screen_matrix(pose):
    x, y, angle = pose
    c, s = math.cos(angle), math.sin(angle)
    rotation = SCALE * np.array([[s, -c], [-c, -s]])
    return np.column_stack((rotation, CENTER - rotation @ [x, y]))


def raster(msg, matrix):
    info = msg.info
    origin = info.origin.position
    offset = np.array([origin.x, origin.y]) + .5 * info.resolution
    affine = matrix.copy()
    affine[:, 2] += matrix[:, :2] @ offset
    affine[:, :2] *= info.resolution
    data = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
    return cv2.warpAffine(data.view(np.uint8), affine, (SIZE, SIZE),
                          flags=cv2.INTER_NEAREST, borderValue=255)


def draw(pose, corridor, costmap, path, trace, hull, speed, status):
    matrix = screen_matrix(pose)
    image = np.full((SIZE, SIZE, 3), (29, 22, 16), np.uint8)
    free = raster(corridor, matrix) == 0
    image[free] = ROAD
    if costmap is not None:
        cost = raster(costmap, matrix)
        image[free & (cost > 0) & (cost < 99)] = (65, 87, 136)
        image[free & (cost >= 99) & (cost <= 100)] = (69, 76, 255)
    contours = cv2.findContours(free.astype('uint8'), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    cv2.drawContours(image, contours, -1, (199, 205, 208), 2, cv2.LINE_AA)
    for points, color in [(trace, TRACE), (path, PATH)]:
        if len(points) > 1:
            uv = np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]
            cv2.polylines(image, [np.rint(uv).astype(np.int32)], False, color, 3, cv2.LINE_AA)
    body = np.rint(CENTER - SCALE*hull[:, ::-1]).astype(np.int32)
    cv2.fillConvexPoly(image, body, (227, 229, 228))
    cv2.arrowedLine(image, (270, 371), (270, 328), ROAD, 4, cv2.LINE_AA, tipLength=.27)
    cv2.rectangle(image, (0, 0), (SIZE, 34), (29, 22, 16), -1)
    cv2.rectangle(image, (0, 474), (SIZE, SIZE), (29, 22, 16), -1)

    def label(text, x, y, color=(225, 228, 230)):
        cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .49, color, 1, cv2.LINE_AA)

    label('LOCAL ROAD   /   ROBOT UP', 14, 23)
    label(f'{speed[0]:.2f} m/s     {speed[1]:+.2f} rad/s', 313, 23)
    label('Reference', 14, 497, PATH)
    label('Odom trail', 124, 497, TRACE)
    label('Inflation', 245, 497, (98, 157, 245))
    label('High cost', 354, 497, (90, 103, 255))
    label(status, 14, 525)
    cv2.line(image, (446, 521), (508, 521), (222, 222, 222), 2)
    label('20 cm', 449, 511)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=File, help='Directory for timestamped JPEG frames')
    args = parser.parse_args()
    if args.record:
        args.record.mkdir(parents=True, exist_ok=True)
    config = File(get_package_share_directory('robocar_controller')) / 'config/mppi.yaml'
    params = yaml.safe_load(config.read_text())['local_costmap']['local_costmap']['ros__parameters']
    hull = np.asarray(json.loads(params['footprint']))
    cv2.setNumThreads(1)
    rclpy.init()
    node = rclpy.create_node('road_view')
    latest = {}
    trail = deque(maxlen=120)

    def receive(key, msg):
        latest[key] = (time.monotonic(), msg)

    def fresh(key, limit=.7):
        stamp, msg = latest.get(key, (0, None))
        return msg if time.monotonic() - stamp <= limit else None

    for key, topic, kind in [
        ('pose', '/odom', Odometry), ('speed', '/sim/cmd_vel', Twist),
        ('road', '/robocar/mppi/corridor', OccupancyGrid),
        ('cost', '/local_costmap/costmap', OccupancyGrid),
        ('path', '/robocar/mppi/reference_path', Path),
        ('mission', '/robocar/mppi/mission_status', String),
        ('guard', '/robocar/mppi/guard_status', String),
    ]:
        node.create_subscription(kind, topic, lambda m, k=key: receive(k, m), qos_profile_sensor_data)

    def tick():
        odom, road, cost, path = (fresh(key) for key in ('pose', 'road', 'cost', 'path'))
        if not odom or not road or odom.header.frame_id != 'odom' or road.header.frame_id != 'odom':
            trail.clear()
            image = np.zeros((SIZE, SIZE, 3), np.uint8)
            cv2.putText(image, 'Waiting for odom / road', (105, 270), 0, .8, PATH, 1)
        else:
            p = odom.pose.pose
            pose = p.position.x, p.position.y, 2*math.atan2(p.orientation.z, p.orientation.w)
            if not trail or math.dist(trail[-1], pose[:2]) > .008:
                trail.append(pose[:2])
            points = [(q.pose.position.x, q.pose.position.y) for q in path.poses] if path and path.header.frame_id == 'odom' else []
            command = fresh('speed')
            speed = (command.linear.x, command.angular.z) if command else (math.nan, math.nan)
            status = '  /  '.join(m.data for m in (fresh('mission'), fresh('guard')) if m)
            if not cost or cost.header.frame_id != 'odom':
                cost = None
                status = 'No costmap   ' + status
            image = draw(pose, road, cost, points, trail, hull, speed, status)
            if args.record:
                t = odom.header.stamp
                cv2.imwrite(str(args.record / f'{t.sec}.{t.nanosec:09d}.jpg'), image)
        cv2.imshow(WINDOW, image)
        if cv2.waitKey(1) in (27, ord('q')) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            rclpy.try_shutdown()

    node.create_timer(.16, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
