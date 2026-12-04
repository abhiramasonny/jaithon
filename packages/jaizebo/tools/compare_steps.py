"""Compare `jaizebo fly ... steps` runs (gz and jaiZebo) through their PX4 ULogs. Each phase is aligned on its
`MAV_CMD_MARKER` in `vehicle_command`. Position and attitude come from PX4's ground-truth topics, taken at `base_link`
on both sides: gz_bridge publishes the model frame's pose, whose origin sits 0.24 m below `base_link` (x500_base's
merged `<pose>0 0 .24`), so gz positions are moved up that lever arm. Velocity and body rates come from PX4's own
estimates (`vehicle_local_position`, `vehicle_angular_velocity`), since gz_bridge differentiates the model-origin
position for velocity and Euler angles for rates.
Run with PX4's venv: `$PX4/.venv/bin/python -I compare_steps.py [--bands BANDS.json] REF_DIR RUN_DIR [...]`.
With `--bands`, the first `--gz N` runs define the pass bands (gz min/max widened by the stated tolerance)
and the rest are checked against them."""

import glob
import json
import math
import sys

import numpy as np
from pyulog import ULog

PHASES = [
    "offboard",
    "roll10",
    "level_roll10",
    "recover_roll10",
    "roll30",
    "level_roll30",
    "recover_roll30",
    "pitch20",
    "level_pitch20",
    "recover_pitch20",
    "yaw30",
    "yaw120",
    "yaw0",
    "vel5",
    "vel0",
    "hold_vel",
    "climb",
    "idle",
    "recover_climb",
    "descend",
]
TOPICS = [
    "vehicle_command",
    "vehicle_local_position",
    "vehicle_angular_velocity",
    "vehicle_local_position_groundtruth",
    "vehicle_attitude_groundtruth",
    "actuator_motors",
]
#: Tolerance added to each side of the gz band, from ref-px4-gz-x500.md section 7: absolute (units of the
#: metric) or relative to the gz mean ("rel").
TOLERANCE = {
    "rise_s": ("rel", 0.10),
    "overshoot_deg": ("abs", 3.0),
    "yaw_rise_s": ("rel", 0.20),
    "yaw_overshoot_deg": ("abs", 3.0),
    "settle_s": ("rel", 0.10),
    "peak_tilt_deg": ("abs", 1.0),
    "climb_m": ("rel", 0.10),
    "peak_rate_dps": ("rel", 0.10),
}
GRID = 0.01


def quat_euler(q):
    w, x, y, z = q.T
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.degrees(np.stack([roll, pitch, yaw], axis=1))


GZ_MODEL_TO_BASE_LINK = 0.24


class Run:
    def __init__(self, path):
        self.path = path
        with open(f"{path}/summary.json") as f:
            self.gz = json.load(f)["simulator"] == "gz"
        logs = sorted(glob.glob(f"{path}/fs/log/*/*.ulg"))
        self.ulog = ULog(logs[-1], TOPICS)
        self.data = {d.name: d.data for d in self.ulog.data_list if d.multi_id == 0}
        vc = self.data["vehicle_command"]
        sel = vc["command"] == 31010
        stamps = vc["timestamp"][sel].astype(np.int64)
        ks = vc["param1"][sel].astype(int)
        self.marks = {}
        for k, t in zip(ks, stamps):
            if k < len(PHASES) and PHASES[k] not in self.marks:
                self.marks[PHASES[k]] = int(t)
        missing = [p for p in PHASES if p not in self.marks]
        if missing:
            raise ValueError(f"{path}: no marker for {missing}")

    def window(self, phase, seconds):
        t0 = self.marks[phase]
        grid = np.arange(0.0, seconds, GRID)
        out = {"t": grid}
        lp = self.data["vehicle_local_position_groundtruth"]
        t = (lp["timestamp"].astype(np.int64) - t0) / 1e6
        for f in ["x", "y", "z"]:
            out[f] = np.interp(grid, t, lp[f].astype(float))
        est = self.data["vehicle_local_position"]
        t = (est["timestamp"].astype(np.int64) - t0) / 1e6
        for f in ["vx", "vy", "vz"]:
            out[f] = np.interp(grid, t, est[f].astype(float))
        at = self.data["vehicle_attitude_groundtruth"]
        t = (at["timestamp"].astype(np.int64) - t0) / 1e6
        q = np.stack([at[f"q[{k}]"].astype(float) for k in range(4)], axis=1)
        if self.gz:
            w, x, y, z = (np.interp(grid, t, q[:, k]) for k in range(4))
            h = GZ_MODEL_TO_BASE_LINK
            out["x"] -= h * 2 * (x * z + w * y)
            out["y"] -= h * 2 * (y * z - w * x)
            out["z"] -= h * (1 - 2 * (x * x + y * y))
        e = quat_euler(q)
        e[:, 2] = np.degrees(np.unwrap(np.radians(e[:, 2])))
        for k, f in enumerate(["roll", "pitch", "yaw"]):
            out[f] = np.interp(grid, t, e[:, k])
        av = self.data["vehicle_angular_velocity"]
        t = (av["timestamp"].astype(np.int64) - t0) / 1e6
        for k, f in enumerate(["p", "q", "r"]):
            out[f] = np.degrees(np.interp(grid, t, av[f"xyz[{k}]"].astype(float)))
        return out

    def duration(self, phase):
        k = PHASES.index(phase)
        return (self.marks[PHASES[k + 1]] - self.marks[phase]) / 1e6


def rise_overshoot(t, y, y0, step):
    rel = (y - y0) / step
    i10 = np.argmax(rel >= 0.1)
    i90 = np.argmax(rel >= 0.9)
    rise = float(t[i90] - t[i10]) if rel[i90] >= 0.9 else math.nan
    return rise, float(max(0.0, (np.max(rel) - 1.0) * abs(step)))


def tilt(w):
    c = np.cos(np.radians(w["roll"])) * np.cos(np.radians(w["pitch"]))
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def settle(t, y, target, band):
    outside = np.abs(y - target) > band
    if not np.any(outside):
        return 0.0
    last = np.nonzero(outside)[0][-1]
    return float(t[last + 1]) if last + 1 < len(t) else math.nan


def features(r):
    out = {}
    for name, axis, step in [
        ("roll10", "roll", 10.0),
        ("roll30", "roll", 30.0),
        ("pitch20", "pitch", -20.0),
    ]:
        w = r.window(name, r.duration(name))
        rise, over = rise_overshoot(w["t"], w[axis], w[axis][0], step)
        out[f"{name}.rise_s"] = rise
        out[f"{name}.overshoot_deg"] = over
        rate = "p" if axis == "roll" else "q"
        out[f"{name}.peak_rate_dps"] = float(np.max(np.abs(w[rate])))
    base = r.window("yaw30", 0.05)["yaw"][0]
    for name, target in [("yaw30", 30.0), ("yaw120", 120.0), ("yaw0", 0.0)]:
        w = r.window(name, r.duration(name))
        y = w["yaw"] - base
        rise, over = rise_overshoot(w["t"], y, y[0], target - y[0])
        out[f"{name}.yaw_rise_s"] = rise
        out[f"{name}.yaw_overshoot_deg"] = over
        out[f"{name}.peak_rate_dps"] = float(np.max(np.abs(w["r"])))
    w = r.window("vel5", r.duration("vel5"))
    north = w["vx"]
    out["vel5.settle_s"] = settle(w["t"], north, 5.0, 0.25)
    out["vel5.peak_tilt_deg"] = float(np.max(tilt(w)))
    w = r.window("vel0", r.duration("vel0"))
    out["vel0.settle_s"] = settle(w["t"], w["vx"], 0.0, 0.25)
    out["vel0.peak_tilt_deg"] = float(np.max(tilt(w)))
    w = r.window("climb", r.duration("climb") + r.duration("idle"))
    out["climb.climb_m"] = float(w["z"][0] - w["z"][-1])
    return out


def traces(a, b, phase, seconds):
    wa = a.window(phase, seconds)
    wb = b.window(phase, seconds)
    out = {}
    d = np.stack(
        [(wa[f] - wa[f][0]) - (wb[f] - wb[f][0]) for f in ["x", "y", "z"]], axis=1
    )
    out["pos_rms_m"] = float(np.sqrt(np.mean(np.sum(d * d, axis=1))))
    da = np.stack([wa[f] - wb[f] for f in ["roll", "pitch"]], axis=1)
    out["roll_pitch_rms_deg"] = float(np.sqrt(np.mean(da * da)))
    dy = (wa["yaw"] - wa["yaw"][0]) - (wb["yaw"] - wb["yaw"][0])
    out["yaw_rms_deg"] = float(np.sqrt(np.mean(dy * dy)))
    dr = np.stack([wa[f] - wb[f] for f in ["p", "q", "r"]], axis=1)
    out["rate_rms_dps"] = float(np.sqrt(np.mean(dr * dr)))
    if phase == "climb":
        excursion = abs(wa["z"][-1] - wa["z"][0])
        out["z_rms_pct_of_excursion"] = float(
            100.0 * np.sqrt(np.mean(d[:, 2] ** 2)) / excursion
        )
    return out


TRACE_PHASES = [
    "roll10",
    "roll30",
    "pitch20",
    "yaw30",
    "yaw120",
    "yaw0",
    "vel5",
    "vel0",
    "climb",
]


def trace_compare(a, b):
    out = {}
    for p in TRACE_PHASES:
        k = PHASES.index(p)
        seconds = min(a.duration(p), b.duration(p))
        if p == "climb":
            seconds = min(
                a.duration(p) + a.duration("idle"), b.duration(p) + b.duration("idle")
            )
        if p in ("roll10", "roll30", "pitch20"):
            nxt = PHASES[k + 1]
            seconds = min(
                a.duration(p) + a.duration(nxt), b.duration(p) + b.duration(nxt)
            )
        out[p] = traces(a, b, p, seconds)
    return out


def bands(feature_rows):
    out = {}
    for key in feature_rows[0]:
        vals = np.array([f[key] for f in feature_rows], dtype=float)
        kind, tol = TOLERANCE[key.split(".", 1)[1]]
        lo, hi, mean = float(np.min(vals)), float(np.max(vals)), float(np.mean(vals))
        margin = tol * abs(mean) if kind == "rel" else tol
        out[key] = {
            "gz_min": lo,
            "gz_max": hi,
            "gz_mean": mean,
            "lo": lo - margin,
            "hi": hi + margin,
        }
    return out


def main():
    args = sys.argv[1:]
    ngz = 0
    if args and args[0] == "--gz":
        ngz = int(args[1])
        args = args[2:]
    runs = [Run(p) for p in args]
    feats = {r.path: features(r) for r in runs}
    report = {"features": feats, "vs_ref": {}}
    ref = runs[0]
    for r in runs[1:]:
        report["vs_ref"][r.path] = trace_compare(ref, r)
    if ngz >= 2:
        b = bands([feats[r.path] for r in runs[:ngz]])
        report["bands"] = b
        report["checks"] = {}
        for r in runs[ngz:]:
            f = feats[r.path]
            fails = {k: f[k] for k in b if not (b[k]["lo"] <= f[k] <= b[k]["hi"])}
            report["checks"][r.path] = {
                "pass": len(b) - len(fails),
                "of": len(b),
                "outside": fails,
            }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
