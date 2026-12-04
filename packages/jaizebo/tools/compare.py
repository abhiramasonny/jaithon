"""Compare `jaizebo fly` runs (gz and jaiZebo) through their PX4 ULogs, phases aligned on driver events.
Run with PX4's venv: `$PX4/.venv/bin/python -I compare.py REF_DIR RUN_DIR [...]`."""

import glob
import json
import math
import sys

import numpy as np
from pyulog import ULog

#: gz_bridge's ground truth is the model frame's pose, 0.24 m below `base_link` (x500_base's merged `<pose>0 0 .24`).
GZ_MODEL_TO_BASE_LINK = 0.24

TOPICS = [
    "vehicle_local_position",
    "vehicle_local_position_groundtruth",
    "vehicle_attitude_groundtruth",
    "vehicle_attitude",
    "actuator_motors",
    "sensor_combined",
    "hover_thrust_estimate",
    "vehicle_command",
    "vehicle_status",
    "vehicle_land_detected",
]


class Run:
    def __init__(self, path):
        self.path = path
        with open(f"{path}/summary.json") as f:
            self.summary = json.load(f)
        self.events = {k: v * 1000 for k, v in self.summary["events_ms"].items()}
        logs = sorted(glob.glob(f"{path}/fs/log/*/*.ulg"))
        self.ulog = ULog(logs[-1], TOPICS)
        self.data = {}
        for d in self.ulog.data_list:
            if d.multi_id == 0:
                self.data[d.name] = d.data
        self.events.update(self.log_events())

    def first(self, topic, field, value, after):
        d = self.data[topic]
        sel = (d[field] == value) & (d["timestamp"] > after)
        return int(d["timestamp"][sel][0])

    def log_events(self):
        out = {}
        out["takeoff"] = self.first("vehicle_command", "command", 22, 0)
        climbing = self.first("vehicle_status", "nav_state", 17, out["takeoff"])
        out["hover"] = self.first("vehicle_status", "nav_state", 4, climbing)
        out["mission"] = self.first("vehicle_command", "command", 176, out["hover"])
        out["touchdown"] = self.first("vehicle_land_detected", "landed", 1, out["mission"])
        out["landed"] = self.first("vehicle_status", "arming_state", 1, out["mission"])
        out["armed"] = self.first("vehicle_status", "arming_state", 2, 0)
        return out

    def series(self, topic, fields, t0):
        d = self.data[topic]
        t = (d["timestamp"].astype(np.int64) - int(t0)) / 1e6
        return t, np.stack([d[f].astype(float) for f in fields], axis=1)

    def truth(self, t0):
        t, p = self.series("vehicle_local_position_groundtruth", ["x", "y", "z"], t0)
        if self.summary["simulator"] == "gz":
            tq, q = self.series("vehicle_attitude_groundtruth", ["q[0]", "q[1]", "q[2]", "q[3]"], t0)
            w, x, y, z = (np.interp(t, tq, q[:, k]) for k in range(4))
            h = GZ_MODEL_TO_BASE_LINK
            p = p - h * np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], axis=1)
        return t, p

    def euler(self, t0):
        t, q = self.series("vehicle_attitude", ["q[0]", "q[1]", "q[2]", "q[3]"], t0)
        w, x, y, z = q.T
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return t, np.degrees(np.stack([roll, pitch, yaw], axis=1))


def resample(t, v, grid):
    return np.stack([np.interp(grid, t, v[:, k]) for k in range(v.shape[1])], axis=1)


def phase_errors(a, b, start, end_a, end_b):
    dur = min(end_a - a.events[start], end_b - b.events[start]) / 1e6
    grid = np.arange(0.0, dur, 0.02)
    out = {"duration_s": dur}
    ta, pa = a.series("vehicle_local_position", ["x", "y", "z"], a.events[start])
    tb, pb = b.series("vehicle_local_position", ["x", "y", "z"], b.events[start])
    d = resample(ta, pa, grid) - resample(tb, pb, grid)
    out["pos_rms_m"] = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
    out["pos_max_m"] = float(np.max(np.sqrt(np.sum(d * d, axis=1))))
    out["z_rms_m"] = float(np.sqrt(np.mean(d[:, 2] ** 2)))
    if "vehicle_local_position_groundtruth" in a.data and "vehicle_local_position_groundtruth" in b.data:
        ta, pa = a.truth(a.events[start])
        tb, pb = b.truth(b.events[start])
        g = resample(ta, pa - pa[0], grid) - resample(tb, pb - pb[0], grid)
        out["truth_pos_rms_m"] = float(np.sqrt(np.mean(np.sum(g * g, axis=1))))
    ta, ea = a.euler(a.events[start])
    tb, eb = b.euler(b.events[start])
    de = resample(ta, ea, grid) - resample(tb, eb, grid)
    de[:, 2] = (de[:, 2] + 180.0) % 360.0 - 180.0
    out["roll_pitch_rms_deg"] = float(
        np.sqrt(np.mean(de[:, 0] ** 2 + de[:, 1] ** 2) / 2)
    )
    out["yaw_rms_deg"] = float(np.sqrt(np.mean(de[:, 2] ** 2)))
    return out


def hover_throttle(r):
    t, m = r.series(
        "actuator_motors", [f"control[{k}]" for k in range(4)], r.events["hover"]
    )
    sel = (t > 5.0) & (t < 19.0)
    out = {"hover_motor_mean": float(np.mean(m[sel]))}
    if "hover_thrust_estimate" in r.data:
        h = r.data["hover_thrust_estimate"]
        ht = (h["timestamp"].astype(np.int64) - int(r.events["mission"])) / 1e6
        before = ht < 0
        if np.any(before):
            out["hover_thrust_estimate"] = float(h["hover_thrust"][before][-1])
    return out


def climb_time(r):
    t, p = r.series("vehicle_local_position", ["z"], r.events["takeoff"])
    z0 = float(np.interp(0.0, t, p[:, 0]))
    sel = (t > 0) & (p[:, 0] < z0 - 4.5)
    return float(t[sel][0]) if np.any(sel) else math.nan


def ground_imu(r):
    t, a = r.series(
        "sensor_combined",
        [
            "accelerometer_m_s2[0]",
            "accelerometer_m_s2[1]",
            "accelerometer_m_s2[2]",
            "gyro_rad[0]",
            "gyro_rad[1]",
            "gyro_rad[2]",
        ],
        r.events["armed"],
    )
    sel = (t > -8.0) & (t < -1.0)
    return {
        "acc_z_mean": float(np.mean(a[sel, 2])),
        "acc_xy_std": float(np.mean(np.std(a[sel, 0:2], axis=0))),
        "gyro_std": float(np.mean(np.std(a[sel, 3:6], axis=0))),
    }


def hover_attitude(r):
    t, e = r.euler(r.events["hover"])
    sel = (t > 5.0) & (t < 19.0)
    return {"hover_roll_deg": float(np.mean(e[sel, 0])), "hover_pitch_deg": float(np.mean(e[sel, 1]))}


def describe(r):
    e = r.events
    out = {
        "climb_to_4.5m_s": climb_time(r),
        "takeoff_to_loiter_s": (e["hover"] - e["takeoff"]) / 1e6,
        "mission_s": (e["landed"] - e["mission"]) / 1e6,
        "mission_to_touchdown_s": (e["touchdown"] - e["mission"]) / 1e6,
    }
    out.update(hover_throttle(r))
    out.update(hover_attitude(r))
    out.update(ground_imu(r))
    if "steps" in r.summary:
        out["rtf"] = r.summary["steps"] / 250.0 / r.summary["wall_s"]
    else:
        out["rtf"] = r.summary["sim_s"] / r.summary["wall_s"]
    return out


def compare(a, b):
    e = a.events
    f = b.events
    return {
        "takeoff_hover": phase_errors(a, b, "takeoff", e["mission"], f["mission"]),
        "mission": phase_errors(a, b, "mission", e["landed"], f["landed"]),
    }


def main():
    runs = [Run(p) for p in sys.argv[1:]]
    ref = runs[0]
    report = {"runs": {r.path: describe(r) for r in runs}, "vs_ref": {}}
    for r in runs[1:]:
        report["vs_ref"][r.path] = compare(ref, r)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
