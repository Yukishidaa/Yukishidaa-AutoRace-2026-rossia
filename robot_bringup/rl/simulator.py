"""One private Gazebo world, stepped only after a ROS adapter acknowledgement."""

from contextlib import suppress
import math
import os
from pathlib import Path
import signal
import subprocess
from threading import Condition
import time
import uuid
import xml.etree.ElementTree as ET

from geometry_msgs.msg import TwistStamped
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.clock_pb2 import Clock
from gz.msgs.image_pb2 import Image
from gz.msgs.laserscan_pb2 import LaserScan
from gz.msgs.odometry_pb2 import Odometry
from gz.msgs.pose_pb2 import Pose
from gz.msgs.pose_v_pb2 import Pose_V
from gz.msgs.twist_pb2 import Twist
from gz.msgs.world_control_pb2 import WorldControl
from gz.msgs.world_stats_pb2 import WorldStatistics
from gz.transport import Node
import rclpy
from std_srvs.srv import SetBool

from benchmark import WORLD, nanoseconds
from robocar_controller.mppi_geometry import yaw

ROOT = Path(__file__).resolve().parents[2]
STEP = 100_000_000


class Simulator:
    def __init__(self, folder, gui, domain):
        self.cv = Condition()
        self.latest = {}
        self.emergency = False
        self.process = None
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.gui = gui
        self.log = (self.folder / "gazebo.log").open("a")
        self.context = rclpy.context.Context()
        self.domain = domain

    def start(self):
        # The environment owns its process. Never connect to the desktop robot.
        os.environ.update(
            GZ_PARTITION="rl_" + uuid.uuid4().hex,
            GZ_IP="127.0.0.1",
            ROS_DOMAIN_ID=str(self.domain),
            ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
        )
        rclpy.init(context=self.context, domain_id=self.domain)
        self.ros = rclpy.create_node("rl_safety", context=self.context)
        self.executor = rclpy.executors.SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.ros)
        self.cmd = self.ros.create_publisher(TwistStamped, "/cmd_vel", 1)
        self.ros.create_service(SetBool, "~/emergency_stop", self.set_stop)
        self.node = Node()
        self.topics = {}
        for key, typ, topic in [
            ("clock", Clock, WORLD + "/clock"),
            ("stats", WorldStatistics, WORLD + "/stats"),
            ("scan", LaserScan, "/robocar/scan"),
            ("rgb", Image, "/robocar/rgb"),
            ("odom", Odometry, "/model/robocar/odometry"),
            ("truth", Pose_V, WORLD + "/dynamic_pose/info"),
            ("drive", Twist, "/model/robocar/cmd_vel"),
        ]:
            self.topics[key] = topic
            self.node.subscribe(typ, topic, self.callback(key))
        world = ROOT / "robot_bringup/worlds/autorace_2026.sdf"
        flags = "-r"
        if not self.gui:
            flags += " -s --headless-rendering"
            tree = ET.parse(world)
            for tag in ("real_time_factor", "real_time_update_rate"):
                tree.find("world/physics/" + tag).text = "0"
            for uri in tree.findall(".//mesh/uri") + tree.findall(".//albedo_map"):
                uri.text = (world.parent / uri.text.removeprefix("file://")).as_uri()
            world = self.folder / "unlimited.sdf"
            tree.write(world)
        args = [
            "ros2",
            "launch",
            "robot_bringup",
            "autorace_2026.launch.py",
            "rviz:=false",
            "chase_camera:=" + str(self.gui).lower(),
            f'gz_args:={flags} "{world}"',
        ]
        self.process = subprocess.Popen(
            args, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )
        with self.cv:
            if not self.cv.wait_for(
                lambda: all(k in self.latest for k in self.topics if k != "drive"), 40
            ):
                raise RuntimeError(f"Missing Gazebo topics, received {list(self.latest)}")
        self.request("/control", WorldControl(pause=True))
        with self.cv:
            if not self.cv.wait_for(lambda: self.latest["stats"][1].paused, 4):
                raise RuntimeError("World did not pause")
            self.ns = nanoseconds(self.latest["stats"][1].sim_time)
        until = time.monotonic() + 6
        while self.cmd.get_subscription_count() < 1 and time.monotonic() < until:
            time.sleep(0.05)
        if self.cmd.get_subscription_count() != 1 or self.ros.count_publishers("/cmd_vel") != 1:
            raise RuntimeError("Expected exclusive ROS command channel")

    def callback(self, key):
        def receive(msg):
            if key == "drive":
                stamp = (msg.linear.x, msg.angular.z)
            elif key == "stats":
                stamp = msg.iterations
            elif key == "clock":
                stamp = nanoseconds(msg.sim)
            else:
                stamp = nanoseconds(msg.header.stamp)
                if key == "truth":
                    pose = next((p for p in msg.pose if p.name == "robocar"), None)
                    if pose is None:
                        return
                    msg = (pose.position.x, pose.position.y, yaw(pose.orientation))
            with self.cv:
                self.latest[key] = (stamp, msg, time.monotonic())
                self.cv.notify_all()

        return receive

    def request(self, name, msg):
        ok, reply = self.node.request(WORLD + name, msg, type(msg), Boolean, 2500)
        if not ok or not reply.data:
            raise RuntimeError(f"Gazebo rejected {name}")

    def place(self, name, x, y, z, angle=0.0, roll=0.0):
        p = Pose(name=name)
        p.position.x, p.position.y, p.position.z = x, y, z
        p.orientation.w = math.cos((angle + roll) / 2)
        p.orientation.z, p.orientation.x = math.sin(angle / 2), math.sin(roll / 2)
        self.request("/set_pose", p)

    def set_stop(self, req, reply):
        self.emergency = req.data
        if self.emergency:
            self.send((0.0, 0.0))
        reply.success = True
        return reply

    def send(self, command):
        msg = TwistStamped()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(self.ns, 10**9)
        msg.header.frame_id = "base_footprint"
        msg.twist.linear.x, msg.twist.angular.z = map(float, command)
        with self.cv:
            self.latest.pop("drive", None)
            self.cmd.publish(msg)
            if not self.cv.wait_for(
                lambda: self.latest.get("drive", (None,))[0] == tuple(command), 0.5
            ):
                raise RuntimeError("Drive did not confirm guarded command")

    def advance(self, command):
        self.send(command)
        target = self.ns + STEP
        self.request("/control", WorldControl(pause=True, multi_step=100))
        with self.cv:

            def complete():
                return self.latest["clock"][0] >= target and all(
                    self.ns < self.latest[k][0] <= target for k in ("scan", "odom", "rgb", "truth")
                )

            if not self.cv.wait_for(complete, 4) or self.latest["clock"][0] != target:
                ages = {
                    k: target - self.latest[k][0] for k in ("clock", "scan", "odom", "rgb", "truth")
                }
                raise RuntimeError(f"Incomplete 100 ms transition, deltas ns {ages}")
            self.ns = target
            return dict(self.latest)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            try:
                if hasattr(self, "ns"):
                    self.send((0.0, 0.0))
            except RuntimeError as error:
                print(f"Could not confirm final stop: {error}", file=self.log)
            finally:
                self.process.send_signal(signal.SIGINT)
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait()
        # ros2 launch may exit while the grandchild gz-sim-main is still
        # running. Only signal the private group created via start_new_session.
        if self.process is not None:
            with suppress(ProcessLookupError):
                os.killpg(self.process.pid, signal.SIGTERM)
                for _ in range(20):
                    time.sleep(0.1)
                    os.killpg(self.process.pid, 0)
                os.killpg(self.process.pid, signal.SIGKILL)
        for topic in getattr(self, "topics", {}).values():
            self.node.unsubscribe(topic)
        if hasattr(self, "ros"):
            self.executor.shutdown()
            self.ros.destroy_node()
            self.context.try_shutdown()
        self.log.close()
