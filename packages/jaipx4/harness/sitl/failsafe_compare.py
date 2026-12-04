# Compares failsafe scenario flights (dll, geofence, battery, posloss) through their ULogs, anchored on the
# scenario's trigger: nav state, failsafe and arming transitions, touchdown, and the path after the trigger.
# Run: uv run --with pyulog --with numpy python failsafe_compare.py REF_DIR RUN_DIR [RUN_DIR ...]
import glob
import json
import sys

import numpy as np
from pyulog import ULog

TOPICS = [
    "vehicle_status",
    "vehicle_local_position",
    "vehicle_land_detected",
    "battery_status",
]


class Run:
    def __init__(self, path):
        with open(f"{path}/summary.json") as f:
            self.summary = json.load(f)
        logs = sorted(glob.glob(f"{path}/fs/log/*/*.ulg")) + sorted(
            glob.glob(f"{path}/log/*.ulg")
        )
        u = ULog(logs[-1], TOPICS)
        self.data = {d.name: d.data for d in u.data_list if d.multi_id == 0}
        ev = self.summary["events_ms"]
        self.t0 = int(ev.get("trigger", ev.get("gps_off", 0))) * 1000

    def rel(self, t):
        return round((int(t) - self.t0) / 1e6, 3)

    def transitions(self, topic, field):
        d = self.data[topic]
        out = []
        prev = None
        for t, v in zip(d["timestamp"], d[field]):
            if int(t) < self.t0 - 1_000_000:
                prev = v
                continue
            if v != prev:
                out.append((self.rel(t), round(float(v), 3)))
            prev = v
        return out

    def timeline(self):
        out = {
            "nav_state": self.transitions("vehicle_status", "nav_state"),
            "failsafe": self.transitions("vehicle_status", "failsafe"),
            "arming_state": self.transitions("vehicle_status", "arming_state"),
            "landed": self.transitions("vehicle_land_detected", "landed"),
        }
        if "battery_status" in self.data:
            out["battery_warning"] = self.transitions("battery_status", "warning")
        return out

    def track(self):
        d = self.data["vehicle_local_position"]
        t = (d["timestamp"].astype(np.int64) - self.t0) / 1e6
        return t, np.stack([d[k].astype(float) for k in ("x", "y", "z")], axis=1)


def first_after(trans, value, after=0.0):
    for t, v in trans:
        if v == value and t >= after:
            return t
    return None


def compare(a, b):
    ta, pa = a.track()
    tb, pb = b.track()
    la = first_after(a.timeline()["landed"], 1.0)
    lb = first_after(b.timeline()["landed"], 1.0)
    end = (
        min(x for x in (la, lb) if x is not None)
        if la is not None and lb is not None
        else 0.0
    )
    grid = np.arange(0.0, max(end, 0.0), 0.02)
    out = {"ref": a.timeline(), "run": b.timeline(), "touchdown_s": [la, lb]}
    if len(grid):
        ra = np.stack([np.interp(grid, ta, pa[:, k]) for k in range(3)], 1)
        rb = np.stack([np.interp(grid, tb, pb[:, k]) for k in range(3)], 1)
        ra -= np.array([np.interp(0.0, ta, pa[:, k]) for k in range(3)])
        rb -= np.array([np.interp(0.0, tb, pb[:, k]) for k in range(3)])
        dist = np.linalg.norm(ra - rb, axis=1)
        out["pos_rms_m"] = round(float(np.sqrt(np.mean(dist**2))), 3)
        out["pos_max_m"] = round(float(np.max(dist)), 3)
    return out


def main():
    ref = Run(sys.argv[1])
    print(json.dumps({p: compare(ref, Run(p)) for p in sys.argv[2:]}, indent=1))


main()
