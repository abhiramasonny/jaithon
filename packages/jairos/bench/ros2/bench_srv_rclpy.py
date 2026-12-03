"""rclpy twin of bench_services.jai: AddTwoInts round trips with one call in flight.

Run in the ROS 2 Jazzy env: pixi run --manifest-path ~/Developer/envs/ros2 python bench_srv_rclpy.py
"""

import sys
import threading
import time

import rclpy
from example_interfaces.srv import AddTwoInts
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node


def pct(s, p):
    return s[min(len(s) - 1, int(len(s) * p))] / 1000.0


def add(req, resp):
    resp.sum = req.a + req.b
    return resp


def measure(ex, cli, n):
    req = AddTwoInts.Request(a=1, b=2)
    warm = 0
    while warm < 200:
        f = cli.call_async(req)
        ex.spin_until_future_complete(f, timeout_sec=0.5)
        if f.done():
            warm += 1
        else:
            cli.remove_pending_request(f)
    lat = []
    for _ in range(n):
        t0 = time.monotonic_ns()
        f = cli.call_async(req)
        while not f.done():
            ex.spin_once(timeout_sec=1.0)
        lat.append(time.monotonic_ns() - t0)
    start = time.monotonic_ns()
    for _ in range(n):
        f = cli.call_async(req)
        while not f.done():
            ex.spin_once(timeout_sec=1.0)
    rate = n / ((time.monotonic_ns() - start) / 1e9)
    s = sorted(lat)
    return pct(s, 0.5), pct(s, 0.99), pct(s, 0.999), rate


def one_executor(n):
    server = Node("bench_server")
    server.create_service(AddTwoInts, "bench_add", add)
    client_node = Node("bench_client")
    cli = client_node.create_client(AddTwoInts, "bench_add")
    ex = SingleThreadedExecutor()
    ex.add_node(server)
    ex.add_node(client_node)
    cli.wait_for_service(timeout_sec=10.0)
    out = measure(ex, cli, n)
    ex.shutdown()
    server.destroy_node()
    client_node.destroy_node()
    return out


def two_threads(n):
    server = Node("bench_server_remote")
    server.create_service(AddTwoInts, "bench_add_remote", add)
    server_ex = SingleThreadedExecutor()
    server_ex.add_node(server)
    thread = threading.Thread(target=server_ex.spin, daemon=True)
    thread.start()
    client_node = Node("bench_client_remote")
    cli = client_node.create_client(AddTwoInts, "bench_add_remote")
    ex = SingleThreadedExecutor()
    ex.add_node(client_node)
    cli.wait_for_service(timeout_sec=10.0)
    out = measure(ex, cli, n)
    server_ex.shutdown()
    return out


def main():
    rclpy.init()
    n = 500 if "--quick" in sys.argv else 5000
    print("| path | p50 us | p99 us | p99.9 us | calls/s |")
    print("|---|---|---|---|---|")
    a = one_executor(n)
    print(
        f"| rclpy one executor | {a[0]:.1f} | {a[1]:.1f} | {a[2]:.1f} | {int(a[3])} |"
    )
    b = two_threads(n)
    print(
        f"| rclpy server thread | {b[0]:.1f} | {b[1]:.1f} | {b[2]:.1f} | {int(b[3])} |"
    )
    rclpy.shutdown()


main()
