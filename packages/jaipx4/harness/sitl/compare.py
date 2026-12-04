# Compares scenario flights (PX4 SITL or JaiPX4 on jaiZebo) through their ULogs, phase-aligned on events read from
# the logs (vehicle_command, vehicle_status, vehicle_land_detected), against the tolerances of the Phase 3 gate. The
# mission phase starts at the navigator's first mission setpoint: PX4 reads the items with a blocking dataman call
# that lets 20-200 ms of lockstep time pass after the mode switch, a delay no deterministic stack reproduces.
# Run: uv run --with pyulog --with numpy python compare.py REF_DIR RUN_DIR [RUN_DIR ...]
import glob
import json
import math
import sys

import numpy as np
from pyulog import ULog

TOPICS = [
    "vehicle_local_position",
    "vehicle_local_position_groundtruth",
    "vehicle_attitude",
    "actuator_motors",
    "hover_thrust_estimate",
    "vehicle_command",
    "vehicle_status",
    "vehicle_land_detected",
    "trajectory_setpoint",
    "position_setpoint_triplet",
]

# Tolerances fixed before measuring, from Phase 2's gz-vs-gz spread: positions within 0.3 m RMS per phase, attitude
# within 1.5 deg roll/pitch and 3 deg yaw RMS, hover motor command within 2%, phase durations within 0.5 s.
TOL = {
    "pos_rms_m": 0.3,
    "truth_pos_rms_m": 0.3,
    "roll_pitch_rms_deg": 1.5,
    "yaw_rms_deg": 3.0,
    "hover_motor_rel": 0.02,
    "duration_s": 0.5,
}


class Run:
    def __init__(self, path):
        self.path = path
        with open(f"{path}/summary.json") as f:
            self.summary = json.load(f)
        self.scenario = self.summary.get("scenario", "mission")
        logs = sorted(glob.glob(f"{path}/fs/log/*/*.ulg")) + sorted(
            glob.glob(f"{path}/log/*.ulg")
        )
        self.ulog = ULog(logs[-1], TOPICS)
        self.data = {}
        for d in self.ulog.data_list:
            if d.multi_id == 0:
                self.data[d.name] = d.data
        self.events = self.log_events()

    def first(self, topic, field, value, after, extra=None):
        d = self.data[topic]
        sel = (d[field] == value) & (d["timestamp"] > after)
        if extra is not None:
            sel &= extra(d)
        idx = np.nonzero(sel)[0]
        return int(d["timestamp"][idx[0]]) if len(idx) else None

    def log_events(self):
        out = {}
        out["armed"] = self.first("vehicle_status", "arming_state", 2, 0)
        out["takeoff"] = self.first("vehicle_command", "command", 22, 0)
        climbing = self.first("vehicle_status", "nav_state", 17, out["takeoff"])
        out["hover"] = self.first("vehicle_status", "nav_state", 4, climbing)
        if self.scenario == "steps":
            out["offboard"] = self.first(
                "vehicle_status", "nav_state", 14, out["hover"]
            )
            out["land"] = self.first("vehicle_command", "command", 21, out["offboard"])
            start = out["land"]
        else:
            out["mission"] = self.first("vehicle_command", "command", 176, out["hover"])
            start = out["mission"]
            auto = self.first("vehicle_status", "nav_state", 3, start)
            out["mission_start"] = self.first(
                "position_setpoint_triplet", "current.valid", 1, auto - 1
            )
        out["touchdown"] = self.first("vehicle_land_detected", "landed", 1, start)
        out["landed"] = self.first("vehicle_status", "arming_state", 1, start)
        return out

    def series(self, topic, fields, t0):
        d = self.data[topic]
        t = (d["timestamp"].astype(np.int64) - int(t0)) / 1e6
        return t, np.stack([d[f].astype(float) for f in fields], axis=1)

    def euler(self, t0):
        t, q = self.series("vehicle_attitude", ["q[0]", "q[1]", "q[2]", "q[3]"], t0)
        w, x, y, z = q.T
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        yaw = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return t, np.degrees(np.stack([roll, pitch, yaw], axis=1))


def resample(t, v, grid):
    return np.stack([np.interp(grid, t, v[:, k]) for k in range(v.shape[1])], axis=1)


def phase(a, b, start, end):
    dur = min(a.events[end] - a.events[start], b.events[end] - b.events[start]) / 1e6
    grid = np.arange(0.0, dur, 0.02)
    out = {"duration_s": round(dur, 3)}
    ta, pa = a.series("vehicle_local_position", ["x", "y", "z"], a.events[start])
    tb, pb = b.series("vehicle_local_position", ["x", "y", "z"], b.events[start])
    d = resample(ta, pa - pa[np.searchsorted(ta, 0.0)], grid) - resample(
        tb, pb - pb[np.searchsorted(tb, 0.0)], grid
    )
    dist = np.sqrt(np.sum(d * d, axis=1))
    out["pos_rms_m"] = float(np.sqrt(np.mean(dist**2)))
    out["pos_max_m"] = float(np.max(dist))
    if (
        "vehicle_local_position_groundtruth" in a.data
        and "vehicle_local_position_groundtruth" in b.data
    ):
        ta, pa = a.series(
            "vehicle_local_position_groundtruth", ["x", "y", "z"], a.events[start]
        )
        tb, pb = b.series(
            "vehicle_local_position_groundtruth", ["x", "y", "z"], b.events[start]
        )
        g = resample(ta, pa - pa[np.searchsorted(ta, 0.0)], grid) - resample(
            tb, pb - pb[np.searchsorted(tb, 0.0)], grid
        )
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


def step_times(r):
    """Instants in the offboard phase where the trajectory setpoint jumps (position, yaw or velocity steps)."""
    d = r.data["trajectory_setpoint"]
    t = d["timestamp"].astype(np.int64)
    sel = (t >= r.events["offboard"]) & (t < r.events["land"])
    cols = [
        "position[0]",
        "position[1]",
        "position[2]",
        "yaw",
        "velocity[0]",
        "velocity[1]",
        "velocity[2]",
    ]
    v = np.stack(
        [np.nan_to_num(d[c][sel].astype(float), nan=1e6) for c in cols], axis=1
    )
    ts = t[sel]
    jumps = np.nonzero(np.max(np.abs(np.diff(v, axis=0)), axis=1) > 0.5)[0]
    out = []
    for j in jumps:
        if not out or ts[j + 1] - out[-1] > 2_000_000:
            out.append(int(ts[j + 1]))
    return out


def steps_aligned(a, b, window=5.5, search=0.3):
    """Each offboard step compared on its own: windows start at the setpoint jumps (PX4 logs trajectory_setpoint
    at 5 Hz, so these anchors are only good to 0.2 s) and the second run's window is shifted by the time offset
    (within `search` seconds) that minimises the position-plus-yaw error, separating the response from input timing."""
    sa = step_times(a)
    sb = step_times(b)
    n = min(len(sa), len(sb))
    pos = []
    att = []
    yaw = []
    shifts = []
    grid = np.arange(0.0, window, 0.02)
    ta, pa = a.series("vehicle_local_position", ["x", "y", "z"], 0)
    tb, pb = b.series("vehicle_local_position", ["x", "y", "z"], 0)
    tea, ea = a.euler(0)
    teb, eb = b.euler(0)
    for k in range(n):
        t0a = sa[k] / 1e6
        ga = resample(ta, pa, grid + t0a)
        ya = resample(tea, ea, grid + t0a)
        best = None
        for sh in np.arange(-search, search + 1e-9, 0.004):
            t0b = sb[k] / 1e6 + sh
            gb = resample(tb, pb, grid + t0b)
            d = (ga - ga[0]) - (gb - gb[0])
            yb = resample(teb, eb, grid + t0b)
            de = ya - yb
            de[:, 2] = (de[:, 2] + 180.0) % 360.0 - 180.0
            cost = np.mean(np.sum(d * d, axis=1)) + np.mean((np.radians(de[:, 2])) ** 2)
            if best is None or cost < best[0]:
                best = (
                    cost,
                    sh,
                    np.sum(d * d, axis=1),
                    (de[:, 0] ** 2 + de[:, 1] ** 2) / 2,
                    de[:, 2] ** 2,
                )
        shifts.append(round(float(best[1]), 3))
        pos.append(best[2])
        att.append(best[3])
        yaw.append(best[4])
    return {
        "steps": n,
        "pos_rms_m": float(np.sqrt(np.mean(np.concatenate(pos)))),
        "roll_pitch_rms_deg": float(np.sqrt(np.mean(np.concatenate(att)))),
        "yaw_rms_deg": float(np.sqrt(np.mean(np.concatenate(yaw)))),
        "shifts_s": shifts,
        "per_step_yaw_rms_deg": [round(float(np.sqrt(np.mean(y))), 3) for y in yaw],
        "per_step_pos_rms_m": [round(float(np.sqrt(np.mean(q))), 3) for q in pos],
    }


def phase_shifted(a, b, start, end, search=0.5):
    """`phase`, with the second run's start moved by the offset (within `search` seconds) that minimises the
    position error: the path and attitude history with the scheduling offset of the phase's start removed."""
    best = None
    for sh in np.arange(-search, search + 1e-9, 0.01):
        b.events["_shifted"] = b.events[start] + int(sh * 1e6)
        a.events["_shifted"] = a.events[start]
        b.events["_end"] = b.events[end] + int(sh * 1e6)
        a.events["_end"] = a.events[end]
        r = phase(a, b, "_shifted", "_end")
        if best is None or r["pos_rms_m"] < best["pos_rms_m"]:
            best = r
            best["shift_s"] = round(float(sh), 3)
    return best


def hover_motor(r):
    t, m = r.series(
        "actuator_motors", [f"control[{k}]" for k in range(4)], r.events["hover"]
    )
    sel = (t > 2.0) & (t < 5.0 if r.scenario == "steps" else t < 19.0)
    return float(np.mean(m[sel]))


def describe(r):
    e = r.events
    t, p = r.series("vehicle_local_position", ["z"], e["takeoff"])
    z0 = float(np.interp(0.0, t, p[:, 0]))
    sel = (t > 0) & (p[:, 0] < z0 - 4.5)
    out = {
        "climb_to_4.5m_s": float(t[sel][0]) if np.any(sel) else math.nan,
        "takeoff_to_loiter_s": (e["hover"] - e["takeoff"]) / 1e6,
        "hover_motor_mean": hover_motor(r),
    }
    start = "land" if r.scenario == "steps" else "mission"
    out[f"{start}_to_touchdown_s"] = (e["touchdown"] - e[start]) / 1e6
    out[f"{start}_to_disarm_s"] = (e["landed"] - e[start]) / 1e6
    if "hover_thrust_estimate" in r.data:
        h = r.data["hover_thrust_estimate"]
        ht = (h["timestamp"].astype(np.int64) - int(e[start])) / 1e6
        before = (ht < 0) & (h["valid"] == 1)
        if np.any(before):
            out["hover_thrust_estimate"] = float(h["hover_thrust"][before][-1])
    return out


def compare(a, b):
    out = {
        "takeoff_hover": phase(
            a, b, "takeoff", "hover" if a.scenario == "steps" else "mission"
        )
    }
    if a.scenario == "steps":
        out["offboard_steps"] = phase(a, b, "offboard", "land")
        out["offboard_steps_aligned"] = steps_aligned(a, b)
        out["landing"] = phase(a, b, "land", "touchdown")
    else:
        out["mission"] = phase(a, b, "mission_start", "touchdown")
        out["mission_shifted"] = phase_shifted(a, b, "mission_start", "touchdown")
    da = describe(a)
    db = describe(b)
    checks = []
    for name, ph in out.items():
        for key in (
            "pos_rms_m",
            "truth_pos_rms_m",
            "roll_pitch_rms_deg",
            "yaw_rms_deg",
        ):
            if key in ph:
                checks.append((f"{name}.{key}", ph[key], TOL[key], ph[key] <= TOL[key]))
    rel = abs(db["hover_motor_mean"] - da["hover_motor_mean"]) / da["hover_motor_mean"]
    checks.append(
        ("hover_motor_rel", rel, TOL["hover_motor_rel"], rel <= TOL["hover_motor_rel"])
    )
    for key in da:
        if key.endswith("_s") and not math.isnan(da[key]):
            diff = abs(db[key] - da[key])
            checks.append(
                (f"{key}_diff", diff, TOL["duration_s"], diff <= TOL["duration_s"])
            )
    out["ref"] = da
    out["run"] = db
    out["checks"] = [
        {"name": n, "value": round(v, 4), "tol": t, "pass": bool(p)}
        for n, v, t, p in checks
    ]
    out["pass"] = all(p for _, _, _, p in checks)
    return out


def main():
    ref = Run(sys.argv[1])
    results = {}
    for path in sys.argv[2:]:
        run = Run(path)
        results[path] = compare(ref, run)
    print(json.dumps(results, indent=1))


main()
