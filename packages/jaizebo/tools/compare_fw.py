"""Fixed-wing gate: per-run features and path errors from PX4 ULogs of the fw_scenario mission.

usage: uv run --with pyulog --with numpy python compare_fw.py <ref-run> <run> [<run> ...] [--json out.json]

Every run directory holds the PX4 working dir of one `fleet fly` (its ULog under fs/log). Features come from
PX4's own topics, so gz and jaiZebo runs are measured the same way. Path errors are against the reference run's
ground-truth path: horizontal cross-track distance to the nearest point of that path, and altitude difference
at that nearest point, so timing differences do not count as position error. Points are only matched against
reference points flown under the same mission item, since the final approach overlaps the takeoff leg.
"""

import glob
import json
import sys

import numpy as np
from pyulog import ULog

TOPICS = [
    "vehicle_local_position_groundtruth",
    "vehicle_attitude_groundtruth",
    "vehicle_land_detected",
    "mission_result",
    "vehicle_status",
    "actuator_motors",
    "actuator_servos",
    "airspeed_validated",
    "vehicle_command",
    "tecs_status",
]


def load(run):
    path = sorted(glob.glob(f"{run}/fs/log/*/*.ulg") + glob.glob(f"{run}/log/*/*.ulg"))[
        -1
    ]
    u = ULog(path, TOPICS)
    return {d.name: d.data for d in u.data_list if d.multi_id == 0}


def at(t, ts, values):
    return np.interp(t, ts / 1e6, values)


def euler(a):
    q0, q1, q2, q3 = (a[f"q[{i}]"] for i in range(4))
    roll = np.degrees(np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1)))
    return roll, pitch


def features(d):
    f = {}
    st = d["vehicle_status"]
    armed = st["arming_state"] == 2
    t_arm = st["timestamp"][np.argmax(armed)] / 1e6
    t_disarm = st["timestamp"][len(armed) - 1 - np.argmax(armed[::-1])] / 1e6
    cmd = d["vehicle_command"]
    mission = cmd["timestamp"][
        (cmd["command"] == 176) & (cmd["timestamp"] / 1e6 > t_arm - 1)
    ]
    t0 = mission[0] / 1e6 if len(mission) else t_arm
    ld = d["vehicle_land_detected"]
    lt = ld["timestamp"] / 1e6
    landed = ld["landed"].astype(bool)
    after = lt > t0
    liftoff = lt[after & ~landed][0]
    late = after & (lt > liftoff + 5)
    touchdown = lt[late & landed][0]
    f["liftoff_s"] = liftoff - t0
    f["touchdown_s"] = touchdown - t0
    f["disarm_s"] = t_disarm - t0
    mr = d["mission_result"]
    for seq in range(7):
        hit = mr["timestamp"][mr["seq_reached"] >= seq]
        hit = hit[hit / 1e6 > t0]
        if len(hit):
            f[f"reached{seq}_s"] = hit[0] / 1e6 - t0
    gp = d["vehicle_local_position_groundtruth"]
    gt = gp["timestamp"] / 1e6
    x, y, z = gp["x"], gp["y"], gp["z"]
    i0 = np.argmin(np.abs(gt - t0))
    il = np.argmin(np.abs(gt - liftoff))
    f["ground_roll_m"] = float(np.hypot(x[il] - x[i0], y[il] - y[i0]))
    above = gt[(gt > t0) & (-z + z[i0] > 10.0)]
    f["to_10m_s"] = float(above[0] - t0) if len(above) else float("nan")
    itd = np.argmin(np.abs(gt - touchdown))
    f["touchdown_east_m"] = float(y[itd] - y[i0])
    f["touchdown_north_m"] = float(x[itd] - x[i0])
    f["max_alt_m"] = float(np.max(-z[gt > t0] + z[i0]))
    # Cruise trim: middle 60 percent of the leg to waypoint 2 (item 2 active), straight and level-ish climb.
    a = f.get("reached1_s")
    b = f.get("reached2_s")
    if a is not None and b is not None:
        lo = t0 + a + 0.2 * (b - a)
        hi = t0 + a + 0.8 * (b - a)
        m = d["actuator_motors"]
        sel = (m["timestamp"] / 1e6 > lo) & (m["timestamp"] / 1e6 < hi)
        f["cruise_throttle"] = float(np.mean(m["control[0]"][sel]))
        sv = d["actuator_servos"]
        sel = (sv["timestamp"] / 1e6 > lo) & (sv["timestamp"] / 1e6 < hi)
        f["cruise_elevator"] = float(np.mean(sv["control[2]"][sel]))
        f["cruise_aileron"] = float(np.mean(sv["control[0]"][sel]))
        at_ = d["vehicle_attitude_groundtruth"]
        sel = (at_["timestamp"] / 1e6 > lo) & (at_["timestamp"] / 1e6 < hi)
        roll, pitch = euler(at_)
        f["cruise_pitch_deg"] = float(np.mean(pitch[sel]))
        f["cruise_roll_deg"] = float(np.mean(roll[sel]))
        av = d["airspeed_validated"]
        sel = (av["timestamp"] / 1e6 > lo) & (av["timestamp"] / 1e6 < hi)
        f["cruise_airspeed"] = float(np.mean(av["calibrated_airspeed_m_s"][sel]))
        gs = np.hypot(gp["vx"], gp["vy"])
        sel = (gt > lo) & (gt < hi)
        f["cruise_groundspeed"] = float(np.mean(gs[sel]))
    return f, t0, touchdown


def path(d, t0, t1):
    gp = d["vehicle_local_position_groundtruth"]
    gt = gp["timestamp"] / 1e6
    i0 = np.argmin(np.abs(gt - t0))
    sel = (gt >= t0) & (gt <= t1)
    mr = d["mission_result"]
    k = np.searchsorted(mr["timestamp"] / 1e6, gt[sel], side="right") - 1
    seq = np.where(k >= 0, mr["seq_current"][np.maximum(k, 0)], 0).astype(float)
    return np.stack(
        [
            gp["x"][sel] - gp["x"][i0],
            gp["y"][sel] - gp["y"][i0],
            -(gp["z"][sel] - gp["z"][i0]),
            seq,
        ],
        1,
    )


def path_errors(ref, run):
    out = {}
    stride = max(1, len(ref) // 4000)
    r = ref[::stride]
    xt = []
    dz = []
    for p in run[:: max(1, len(run) // 4000)]:
        dd = np.hypot(r[:, 0] - p[0], r[:, 1] - p[1])
        dd = np.where(r[:, 3] == p[3], dd, np.inf)
        if not np.isfinite(dd).any():
            continue
        k = int(np.argmin(dd))
        xt.append(dd[k])
        dz.append(p[2] - r[k, 2])
    xt = np.array(xt)
    dz = np.array(dz)
    out["xtrack_rms_m"] = float(np.sqrt(np.mean(xt**2)))
    out["xtrack_max_m"] = float(np.max(xt))
    out["alt_rms_m"] = float(np.sqrt(np.mean(dz**2)))
    out["alt_max_m"] = float(np.max(np.abs(dz)))
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if out_json:
        args.remove(out_json)
    ref = load(args[0])
    fr, r0, r1 = features(ref)
    ref_path = path(ref, r0, r1)
    rows = {args[0]: fr}
    for run in args[1:]:
        d = load(run)
        f, t0, t1 = features(d)
        f.update(path_errors(ref_path, path(d, t0, t1)))
        rows[run] = f
    keys = sorted({k for f in rows.values() for k in f})
    names = [a.rstrip("/").split("/")[-1] for a in rows]
    print("feature".ljust(22) + "".join(n.rjust(12) for n in names))
    for k in keys:
        print(
            k.ljust(22) + "".join(f"{rows[r].get(k, float('nan')):12.3f}" for r in rows)
        )
    if out_json:
        with open(out_json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
