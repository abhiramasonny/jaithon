"""rclpy twin of bench_pubsub.jai: one node, publish then spin until the callback runs.

Run in the ROS 2 Jazzy env: pixi run --manifest-path ~/Developer/envs/ros2 python bench_rclpy.py
"""

import sys
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile
from sensor_msgs.msg import Image
from std_msgs.msg import UInt8MultiArray


def make(kind, size):
    if kind == "twist":
        m = Twist()
        m.linear.x, m.linear.y, m.linear.z = 1.0, 2.0, 3.0
        return m
    data = bytes([7]) * size
    if kind == "image":
        m = Image()
        m.height, m.width, m.encoding, m.step = 512, size // 2048, "rgba8", 2048
        m.data = data
        return m
    m = UInt8MultiArray()
    m.data = data
    return m


def kind_type(kind):
    return {"twist": Twist, "image": Image}.get(kind, UInt8MultiArray)


def pct(s, p):
    return s[min(len(s) - 1, int(len(s) * p))] / 1000.0


def run(kind, size, n):
    node = Node("bench_intra")
    state = {"t0": 0, "lat": [], "n": 0}

    def cb(_msg):
        state["lat"].append(time.monotonic_ns() - state["t0"])
        state["n"] += 1

    qos = QoSProfile(depth=1000, history=HistoryPolicy.KEEP_LAST)
    node.create_subscription(kind_type(kind), "intra", cb, qos)
    pub = node.create_publisher(kind_type(kind), "intra", qos)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    while pub.get_subscription_count() == 0:
        ex.spin_once(timeout_sec=0.01)
    msg = make(kind, size)
    for i in range(50 + n):
        if i == 50:
            state["lat"] = []
        target = state["n"] + 1
        state["t0"] = time.monotonic_ns()
        pub.publish(msg)
        while state["n"] < target:
            ex.spin_once(timeout_sec=1.0)
    s = sorted(state["lat"])
    start = time.monotonic_ns()
    base = state["n"]
    for _ in range(n):
        target = state["n"] + 1
        pub.publish(msg)
        while state["n"] < target:
            ex.spin_once(timeout_sec=1.0)
    rate = (state["n"] - base) / ((time.monotonic_ns() - start) / 1e9)
    ex.remove_node(node)
    node.destroy_node()
    return pct(s, 0.5), pct(s, 0.99), pct(s, 0.999), rate


def main():
    rclpy.init()
    quick = "--quick" in sys.argv
    scale = 10 if quick else 1
    cases = [
        ("Twist 64 B", "twist", 48, 5000),
        ("bytes 1 KB", "bytes", 1024, 5000),
        ("bytes 64 KB", "bytes", 65536, 2000),
        ("bytes 1 MB", "bytes", 1048576, 300),
        ("Image 1 MB", "image", 1048576, 300),
    ]
    print("| path | message | p50 us | p99 us | p99.9 us | msg/s |")
    print("|---|---|---|---|---|---|")
    for label, kind, size, n in cases:
        p50, p99, p999, rate = run(kind, size, n // scale)
        print(
            f"| rclpy one process | {label} | {p50:.1f} | {p99:.1f} | {p999:.1f} | {int(rate)} |"
        )
    rclpy.shutdown()


main()
