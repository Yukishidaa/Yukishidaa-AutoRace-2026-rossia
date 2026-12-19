"""Publish time-aligned U-Net classes only. No command publisher or training."""

import argparse
import time

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
import torch

from robocar_controller.timed_samples import TimedSamples
from train_road_unet import RoadUNet, NAMES, COLORS


def load_model(path):
    torch.set_num_threads(2)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['resolution'] != [256, 192] or tuple(checkpoint['labels']) != NAMES:
        raise ValueError('Expected RoadUNet v2 labels and resolution')
    model = RoadUNet()
    model.load_state_dict(checkpoint['weights'])
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def segment(model, image):
    small = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255
    logits = model(tensor)
    if not torch.isfinite(logits).all():
        raise ValueError('Invalid U-Net output')
    mask = logits.argmax(1)[0].numpy().astype(np.uint8) + 1
    return cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)


class Masks(Node):
    def __init__(self, model):
        super().__init__('unet_masks')
        self.model = model
        self.bridge = CvBridge()
        reliable = self.declare_parameter('reliable_images', False).value
        qos = QoSProfile(depth=2) if reliable else qos_profile_sensor_data
        self.output = self.create_publisher(Image, '/unet/classes', qos)
        self.debug = self.create_publisher(Image, '/unet/segmentation_debug', qos_profile_sensor_data)
        self.images = TimedSamples(3, .60)
        self.last_clock = 0
        self.create_timer(.01, self.process)
        self.create_subscription(Image, '/camera/image_raw', self.receive,
                                 qos if reliable else QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def receive(self, message):
        received = time.monotonic()
        self.images.add(Time.from_msg(message.header.stamp).nanoseconds, received, (message, received))

    def process(self):
        now = self.get_clock().now().nanoseconds
        if now < self.last_clock:
            self.images.clear()
        self.last_clock = now
        start = time.monotonic()
        item = self.images.latest(now, start, consume=True)
        if item is None:
            return
        message, received = item
        stamp = Time.from_msg(message.header.stamp)
        image = self.bridge.imgmsg_to_cv2(message, desired_encoding='bgr8')
        mask = segment(self.model, image)
        if (time.monotonic() - received >= .60
                or not 0 <= (self.get_clock().now() - stamp).nanoseconds < 600_000_000):
            return
        output = self.bridge.cv2_to_imgmsg(mask, encoding='mono8')
        output.header = message.header
        self.output.publish(output)
        self.get_logger().info(f'v2 mask {(time.monotonic()-start)*1000:.1f} ms', throttle_duration_sec=5.)
        if self.debug.get_subscription_count():
            overlay = cv2.addWeighted(image, .55, COLORS[mask], .45, 0.)
            debug = self.bridge.cv2_to_imgmsg(overlay, encoding='bgr8')
            debug.header = message.header
            self.debug.publish(debug)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint')
    args, ros_args = parser.parse_known_args()
    model = load_model(args.checkpoint)
    rclpy.init(args=ros_args)
    node = Masks(model)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
