# Compares `manual` scenario flights (joystick over MAVLink MANUAL_CONTROL) of PX4 SITL and JaiPX4 on jaiZebo: the
# nav state timeline from vehicle_status, and per stick step (aligned on the step's own command time in each run) the
# position change, velocity, attitude and yaw, plus climb, touchdown and disarm times.
# Run: uv run --with pyulog --with numpy python manual_compare.py REF_DIR RUN_DIR [RUN_DIR ...]
import glob
import json
import math
import sys

import numpy as np
from pyulog import ULog

TOPICS = [
    "vehicle_local_position",
    "vehicle_attitude",
    "vehicle_status",
    "vehicle_land_detected",
]
NAV = {
    0: "Manual",
    1: "Altitude",
    2: "Position",
    4: "Hold",
    15: "Stabilized",
    5: "Return",
    12: "Descend",
    18: "Land",
}
STEPS = [
    ("climb", "hover", 3.0),
    ("pos_forward", "pos_stop1", 6.0),
    ("pos_right", "pos_stop2", 6.0),
    ("pos_yaw", "pos_stop3", 5.0),
    ("pos_climb", "pos_stop4", 6.0),
    ("alt_forward", "alt_stop1", 5.0),
    ("alt_descend", "alt_stop2", 4.0),
    ("stabilized", "position", 0.0),
    ("position", "descend", 0.0),
    ("descend", "touchdown", 0.0),
]


class Run:
    def __init__(self, path):
        with open(f"{path}/summary.json") as f:
            self.summary = json.load(f)
        self.events = {k: v / 1000.0 for k, v in self.summary["events_ms"].items()}
        logs = sorted(glob.glob(f"{path}/fs/log/*/*.ulg")) + sorted(
            glob.glob(f"{path}/log/*.ulg")
        )
        u = ULog(logs[-1], TOPICS)
        self.d = {x.name: x.data for x in u.data_list if x.multi_id == 0}
        lp = self.d["vehicle_local_position"]
        self.t = lp["timestamp"] / 1e6
        self.pos = np.stack([lp["x"], lp["y"], lp["z"]], 1)
        self.vel = np.stack([lp["vx"], lp["vy"], lp["vz"]], 1)
        att = self.d["vehicle_attitude"]
        self.ta = att["timestamp"] / 1e6
        q = np.stack([att["q[0]"], att["q[1]"], att["q[2]"], att["q[3]"]], 1)
        w, x, y, z = q.T
        self.roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        self.pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
        self.yaw = np.degrees(
            np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        )
        st = self.d["vehicle_status"]
        self.modes = []
        for t, n in zip(st["timestamp"] / 1e6, st["nav_state"]):
            if not self.modes or self.modes[-1][1] != n:
                self.modes.append((t, int(n)))
        ld = self.d["vehicle_land_detected"]
        self.landed = [(t, int(v)) for t, v in zip(ld["timestamp"] / 1e6, ld["landed"])]
        self.arming = [
            (t, int(v)) for t, v in zip(st["timestamp"] / 1e6, st["arming_state"])
        ]

    def at(self, t, grid):
        p = np.stack([np.interp(grid, self.t, self.pos[:, k]) for k in range(3)], 1)
        v = np.stack([np.interp(grid, self.t, self.vel[:, k]) for k in range(3)], 1)
        a = np.stack(
            [np.interp(grid, self.ta, s) for s in (self.roll, self.pitch, self.yaw)], 1
        )
        return p, v, a

    def first_change(self, series, value, after):
        for t, v in series:
            if t > after and v == value:
                return t
        return math.nan


def mode_timeline(r):
    t0 = r.events["armed"]
    return [
        (round(float(t - t0), 2), NAV.get(n, str(n)))
        for t, n in r.modes
        if t >= r.events["ready"]
    ]


def step(a, b, start, end, extra):
    out = {}
    da = a.events[end] - a.events[start] + extra
    db = b.events[end] - b.events[start] + extra
    dur = min(da, db)
    grid = np.arange(0.0, dur, 0.02)
    pa, va, aa = a.at(0, a.events[start] + grid)
    pb, vb, ab = b.at(0, b.events[start] + grid)
    rel_a = pa - pa[0]
    rel_b = pb - pb[0]
    out["pos_rms_m"] = float(np.sqrt(np.mean(np.sum((rel_a - rel_b) ** 2, 1))))
    out["pos_max_m"] = float(np.max(np.linalg.norm(rel_a - rel_b, axis=1)))
    out["disp_px4_m"] = [round(float(x), 3) for x in rel_a[-1]]
    out["disp_jai_m"] = [round(float(x), 3) for x in rel_b[-1]]
    out["vel_rms_ms"] = float(np.sqrt(np.mean(np.sum((va - vb) ** 2, 1))))
    out["peak_speed_px4"] = float(np.max(np.linalg.norm(va, axis=1)))
    out["peak_speed_jai"] = float(np.max(np.linalg.norm(vb, axis=1)))
    out["roll_pitch_rms_deg"] = float(np.sqrt(np.mean((aa[:, :2] - ab[:, :2]) ** 2)))
    dy_a = aa[:, 2] - aa[0, 2]
    dy_b = ab[:, 2] - ab[0, 2]
    out["yaw_change_px4_deg"] = float(dy_a[-1])
    out["yaw_change_jai_deg"] = float(dy_b[-1])
    out["yaw_rms_deg"] = float(np.sqrt(np.mean((dy_a - dy_b) ** 2)))
    return out


def times(r):
    t_arm = r.events["armed"]
    up = np.nonzero((r.t > r.events["climb"]) & (r.pos[:, 2] < -5.0))[0]
    climb = float(r.t[up[0]] - r.events["climb"]) if len(up) else math.nan
    takeoff = r.first_change(r.landed, 0, t_arm) - r.events["climb"]
    touch = r.first_change(r.landed, 1, r.events["descend"]) - r.events["descend"]
    disarm = r.first_change(r.arming, 1, r.events["descend"]) - r.events["descend"]
    return {
        "takeoff_s": takeoff,
        "climb_to_5m_s": climb,
        "touchdown_s": touch,
        "disarm_s": disarm,
        "gesture_to_disarm_s": r.first_change(r.arming, 1, r.events["touchdown"])
        - r.events["touchdown"],
    }


def compare(a, b):
    print(f"modes PX4    {mode_timeline(a)}")
    print(f"modes JaiPX4 {mode_timeline(b)}")
    ta = times(a)
    tb = times(b)
    for k in ta:
        print(
            f"{k:16s} PX4 {ta[k]:7.2f}  JaiPX4 {tb[k]:7.2f}  diff {tb[k] - ta[k]:+.2f}"
        )
    rows = {}
    for start, end, extra in STEPS:
        s = step(a, b, start, end, extra)
        rows[start] = s
        print(
            f"{start:12s} pos rms {s['pos_rms_m']:.3f} max {s['pos_max_m']:.3f} m  vel rms {s['vel_rms_ms']:.3f}"
            f"  peak {s['peak_speed_px4']:.2f}/{s['peak_speed_jai']:.2f} m/s  rp rms {s['roll_pitch_rms_deg']:.2f}"
            f"  yaw {s['yaw_change_px4_deg']:.1f}/{s['yaw_change_jai_deg']:.1f} deg (rms {s['yaw_rms_deg']:.2f})"
            f"  disp {s['disp_px4_m']} / {s['disp_jai_m']}"
        )
    return {"times_px4": ta, "times_jai": tb, "steps": rows}


def main():
    ref = Run(sys.argv[1])
    for path in sys.argv[2:]:
        print(f"== {sys.argv[1]} vs {path}")
        compare(ref, Run(path))


if __name__ == "__main__":
    main()
