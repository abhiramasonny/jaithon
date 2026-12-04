"""Drive a paused gz-transport world (real Gazebo or jaiZebo) the same way and record topics, for side-by-side checks.

python -I gz_oracle.py --world diff_drive --steps 3000 --pub /model/vehicle_blue/cmd_vel gz.msgs.Twist 'linear {x: 1} angular {z: 0.5}'
    --record /model/vehicle_blue/odometry gz.msgs.Odometry --out run.json
Run with Gazebo's Python and the same GZ_PARTITION and GZ_IP as the server.
"""

import argparse
import importlib
import pkgutil
import json
import time

from google.protobuf import text_format
from google.protobuf.json_format import MessageToDict
from gz.msgs10 import boolean_pb2, world_control_pb2, world_stats_pb2
from gz.transport13 import Node
import gz.msgs10 as msgs


def msg_class(full):
    name = full.split(".")[-1]
    for info in pkgutil.iter_modules(msgs.__path__):
        if info.name.endswith("_pb2"):
            m = importlib.import_module(f"gz.msgs10.{info.name}")
            if hasattr(m, name):
                return getattr(m, name)
    raise SystemExit(f"unknown type {full}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", required=True)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument(
        "--pub", nargs=3, action="append", default=[], metavar=("TOPIC", "TYPE", "TEXT")
    )
    ap.add_argument(
        "--record", nargs=2, action="append", default=[], metavar=("TOPIC", "TYPE")
    )
    ap.add_argument("--settle", type=float, default=3.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    node = Node()
    got = {t: [] for t, _ in a.record}
    for topic, ty in a.record:
        cls = msg_class(ty)
        node.subscribe(
            cls,
            topic,
            lambda m, t=topic: got[t].append(
                MessageToDict(m, preserving_proto_field_name=True)
            ),
        )
    stats = {}
    node.subscribe(world_stats_pb2.WorldStatistics, f"/world/{a.world}/stats", lambda m: stats.update(it=m.iterations, paused=m.paused))
    pubs = []
    for topic, ty, txt in a.pub:
        cls = msg_class(ty)
        msg = text_format.Parse(txt, cls())
        pubs.append((node.advertise(topic, cls), msg))
    time.sleep(a.settle)
    for p, m in pubs:
        p.publish(m)
    time.sleep(0.5)
    req = world_control_pb2.WorldControl(pause=True, multi_step=a.steps)
    t0 = time.time()
    ok, rep = node.request(
        f"/world/{a.world}/control",
        req,
        world_control_pb2.WorldControl,
        boolean_pb2.Boolean,
        5000,
    )
    if not ok:
        raise SystemExit("control request failed")
    while time.time() - t0 < 900:
        time.sleep(0.2)
        if stats.get("paused") and stats.get("it", 0) >= a.steps:
            break
    time.sleep(1.0)
    with open(a.out, "w") as fh:
        json.dump({"wall": time.time() - t0, "topics": got}, fh, indent=1)
    print({t: len(v) for t, v in got.items()})


main()
