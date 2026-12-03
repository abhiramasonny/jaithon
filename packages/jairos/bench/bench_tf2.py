"""The bench_tf2.jai workloads through ROS 2 Jazzy's tf2_py BufferCore, for a side-by-side.

cd ~/Developer/envs/ros2 && .pixi/envs/default/bin/python -I /path/to/bench_tf2.py
"""

import time

import rclpy.time
import tf2_py as tf2
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import TransformStamped

S = 10**9


def msg(parent, child, t, k):
    m = TransformStamped()
    m.header.frame_id = parent
    m.header.stamp = Time(sec=t // S, nanosec=t % S)
    m.child_frame_id = child
    m.transform.translation.x = 0.1 * k
    m.transform.rotation.z = 0.0998334166
    m.transform.rotation.w = 0.9950041653
    return m


def build(parent_of, prefix):
    b = tf2.BufferCore(Duration(sec=10))
    for step in range(20):
        t = S + step * 50_000_000
        for i in range(1, 30):
            b.set_transform(
                msg(f"{prefix}{parent_of(i)}", f"{prefix}{i}", t, i), "bench"
            )
    return b


def rate(label, fn, budget=0.4):
    fn()
    count = 0
    start = time.perf_counter()
    while time.perf_counter() - start < budget:
        for _ in range(200):
            fn()
        count += 200
    elapsed = time.perf_counter() - start
    per_second = count / elapsed
    print(f"{label:<44} {per_second:>12.0f} /s  {1e6 / per_second:>8.2f} us")


def T(ns):
    return rclpy.time.Time(nanoseconds=ns)


def main():
    tree = build(lambda i: (i - 1) // 2, "f")
    chain = build(lambda i: i - 1, "c")
    t = T(1_520_000_000)
    rate(
        "lookup f29 -> f28, latest (time 0)",
        lambda: tree.lookup_transform_core("f28", "f29", T(0)),
    )
    rate(
        "lookup f29 -> f20 interpolated, depth 4",
        lambda: tree.lookup_transform_core("f20", "f29", t),
    )
    rate(
        "lookup f29 -> f0 interpolated, full depth",
        lambda: tree.lookup_transform_core("f0", "f29", t),
    )
    rate(
        "lookup f29 -> f21 across branches",
        lambda: tree.lookup_transform_core("f21", "f29", t),
    )
    rate(
        "lookup f29 -> f21 latest across branches",
        lambda: tree.lookup_transform_core("f21", "f29", T(0)),
    )
    rate(
        "advanced lookup via f0",
        lambda: tree.lookup_transform_full_core(
            "f21", T(1_500_000_000), "f29", t, "f0"
        ),
    )
    rate("can_transform", lambda: tree.can_transform_core("f21", "f29", t))
    rate(
        "chain lookup c29 -> c0 interpolated",
        lambda: chain.lookup_transform_core("c0", "c29", t),
    )
    rate(
        "chain lookup c29 -> c0 latest",
        lambda: chain.lookup_transform_core("c0", "c29", T(0)),
    )
    rate(
        "chain can_transform c29 -> c0",
        lambda: chain.can_transform_core("c0", "c29", t),
    )
    state = {"stamp": 3 * S}
    m = msg("f0", "f1", 3 * S, 1)

    def insert():
        state["stamp"] += 1_000_000
        m.header.stamp = Time(sec=state["stamp"] // S, nanosec=state["stamp"] % S)
        tree.set_transform(m, "bench")

    rate("set_transform", insert)


main()
