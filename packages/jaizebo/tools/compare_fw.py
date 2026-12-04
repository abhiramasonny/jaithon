"""Fixed-wing gate: per-run features and path errors from PX4 ULogs of the fw_scenario mission.

usage: uv run --with pyulog --with numpy python compare_fw.py <ref-run> <run> [<run> ...] [--gate N] [--json out.json]

With `--gate N` the first N runs are the gz reference set: each feature's band is their min-to-max widened by
MARGINS, and every later run is checked against it.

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
    "vehicle_global_position_groundtruth",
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
        motors = [
            np.nanmean(m[f"control[{i}]"][sel])
            for i in range(8)
            if f"control[{i}]" in m
        ]
        f["cruise_throttle"] = float(np.nanmax(motors))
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
    # Offboard aero phase (fw_scenario.aero_phases): markers 1..6 then 7 in vehicle_command 31010.
    marks = {}
    for i in np.flatnonzero(cmd["command"] == 31010):
        marks.setdefault(int(round(cmd["param1"][i])), cmd["timestamp"][i] / 1e6)
    if all(k in marks for k in range(1, 8)):
        at_ = d["vehicle_attitude_groundtruth"]
        att = at_["timestamp"] / 1e6
        roll, pitch = euler(at_)
        alt = -z + z[i0]
        q0, q1, q2, q3 = (at_[f"q[{i}]"] for i in range(4))
        vn = np.interp(att, gt, gp["vx"])
        ve = np.interp(att, gt, gp["vy"])
        vd = np.interp(att, gt, gp["vz"])
        # body x and z axes (FRD) of the NED attitude quaternion
        bx = np.stack(
            [
                1 - 2 * (q2 * q2 + q3 * q3),
                2 * (q1 * q2 + q0 * q3),
                2 * (q1 * q3 - q0 * q2),
            ]
        )
        bz = np.stack(
            [
                2 * (q1 * q3 + q0 * q2),
                2 * (q2 * q3 - q0 * q1),
                1 - 2 * (q1 * q1 + q2 * q2),
            ]
        )
        u = bx[0] * vn + bx[1] * ve + bx[2] * vd
        w = bz[0] * vn + bz[1] * ve + bz[2] * vd
        alpha = np.degrees(np.arctan2(w, u))
        speed = np.sqrt(vn * vn + ve * ve + vd * vd)

        def win(a, b, lead=0.0):
            return (att > marks[a] + lead) & (att < marks[b])

        def alt_at(t):
            return float(np.interp(t, gt, alt))

        sel = win(2, 3, 4.0)
        f["aero_bank_roll_deg"] = float(np.mean(np.abs(roll[sel])))
        f["aero_bank_alt_change_m"] = alt_at(marks[3]) - alt_at(marks[2])
        sv = d["actuator_servos"]
        svt = sv["timestamp"] / 1e6
        ssel = (svt > marks[2] + 4.0) & (svt < marks[3])
        f["aero_bank_aileron"] = float(np.mean(np.abs(sv["control[0]"][ssel])))
        sel = win(4, 5)
        f["aero_pullup_peak_pitch_deg"] = float(np.max(pitch[sel]))
        f["aero_stall_break_pitch_deg"] = float(np.min(pitch[sel]))
        f["aero_pullup_peak_alpha_deg"] = float(np.max(alpha[sel]))
        f["aero_pullup_min_speed"] = float(np.min(speed[sel]))
        gsel = (gt > marks[4]) & (gt < marks[5])
        f["aero_pullup_alt_gain_m"] = float(np.max(alt[gsel])) - alt_at(marks[4])
        gsel = (gt > marks[5]) & (gt < marks[7])
        f["aero_recover_alt_loss_m"] = alt_at(marks[5]) - float(np.min(alt[gsel]))
    # VTOL: transitions from vehicle_status, hover motor command over the first 3 s of the takeoff climb.
    tr = st["in_transition_mode"].astype(bool)
    if tr.any():
        stt = st["timestamp"] / 1e6
        edges = np.flatnonzero(np.diff(tr.astype(int)) != 0) + 1
        starts = [stt[i] for i in edges if tr[i]]
        ends = [stt[i] for i in edges if not tr[i]]
        if starts:
            f["vtol_front_start_s"] = starts[0] - t0
            f["vtol_front_dur_s"] = (
                min([e for e in ends if e > starts[0]] or [np.nan]) - starts[0]
            )
        if len(starts) > 1:
            f["vtol_back_start_s"] = starts[1] - t0
            f["vtol_back_dur_s"] = (
                min([e for e in ends if e > starts[1]] or [np.nan]) - starts[1]
            )
        m = d["actuator_motors"]
        mt = m["timestamp"] / 1e6
        sel = (mt > liftoff + 1.0) & (mt < liftoff + 4.0)
        f["vtol_climb_motor"] = float(
            np.mean([np.mean(m[f"control[{i}]"][sel]) for i in range(4)])
        )
    # Post hoc (added after the gate was set): the turn at waypoint 1, 2 s before to 6 s after reaching it.
    if a is not None:
        lo = t0 + a - 2.0
        hi = t0 + a + 6.0
        sv = d["actuator_servos"]
        sel = (sv["timestamp"] / 1e6 > lo) & (sv["timestamp"] / 1e6 < hi)
        f["posthoc_turn_peak_aileron"] = float(np.max(np.abs(sv["control[0]"][sel])))
        f["posthoc_turn_peak_rudder"] = float(np.max(np.abs(sv["control[3]"][sel])))
        at_ = d["vehicle_attitude_groundtruth"]
        sel = (at_["timestamp"] / 1e6 > lo) & (at_["timestamp"] / 1e6 < hi)
        roll, _pitch = euler(at_)
        f["posthoc_turn_peak_roll_deg"] = float(np.max(np.abs(roll[sel])))
        rt = at_["timestamp"][sel] / 1e6
        rr = np.gradient(roll[sel], rt)
        f["posthoc_turn_peak_roll_rate_dps"] = float(np.max(np.abs(rr)))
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


def geo_path(d, t0, t1):
    """The ground-truth path from `vehicle_global_position_groundtruth` (WGS84) in one local tangent frame.

    gz_bridge derives the local ground truth from the metric world pose while simulator_mavlink projects
    HIL_STATE_QUATERNION's latitude and longitude through PX4's spherical-earth map projection, which stretches
    east by about 0.3 percent at 47 degrees; the global ground truth is the same quantity in both.
    """
    g = d["vehicle_global_position_groundtruth"]
    gt = g["timestamp"] / 1e6
    i0 = np.argmin(np.abs(gt - t0))
    sel = (gt >= t0) & (gt <= t1)
    a = 6378137.0
    e2 = 6.69437999014e-3
    lat0 = np.radians(g["lat"][i0])
    s2 = np.sin(lat0) ** 2
    m = a * (1 - e2) / (1 - e2 * s2) ** 1.5
    n = a / np.sqrt(1 - e2 * s2)
    north = np.radians(g["lat"][sel] - g["lat"][i0]) * m
    east = np.radians(g["lon"][sel] - g["lon"][i0]) * n * np.cos(lat0)
    mr = d["mission_result"]
    k = np.searchsorted(mr["timestamp"] / 1e6, gt[sel], side="right") - 1
    seq = np.where(k >= 0, mr["seq_current"][np.maximum(k, 0)], 0).astype(float)
    return np.stack([north, east, g["alt"][sel] - g["alt"][i0], seq], 1)


def path_errors(ref, run):
    out = {}
    stride = max(1, len(ref) // 4000)
    r = ref[::stride]
    xt = []
    dz = []
    seqs = []
    for p in run[:: max(1, len(run) // 4000)]:
        dd = np.hypot(r[:, 0] - p[0], r[:, 1] - p[1])
        dd = np.where(r[:, 3] == p[3], dd, np.inf)
        if not np.isfinite(dd).any():
            continue
        k = int(np.argmin(dd))
        xt.append(dd[k])
        dz.append(p[2] - r[k, 2])
        seqs.append(p[3])
    xt = np.array(xt)
    dz = np.array(dz)
    seqs = np.array(seqs)
    for q in np.unique(seqs):
        m = seqs == q
        out[f"posthoc_xtrack_rms_item{int(q)}_m"] = float(np.sqrt(np.mean(xt[m] ** 2)))
    out["xtrack_rms_m"] = float(np.sqrt(np.mean(xt**2)))
    out["xtrack_max_m"] = float(np.max(xt))
    out["alt_rms_m"] = float(np.sqrt(np.mean(dz**2)))
    out["alt_max_m"] = float(np.max(np.abs(dz)))
    return out


# Margins added to the gz min-to-max spread per feature, fixed before any jaiZebo run was compared. The VTOL entries
# were added (before any VTOL comparison) with the standard VTOL.
MARGINS = {
    "vtol_front_start_s": 1.0,
    "vtol_front_dur_s": 1.0,
    "vtol_back_start_s": 3.0,
    "vtol_back_dur_s": 1.0,
    "vtol_climb_motor": 0.02,
    "aero_bank_roll_deg": 2.0,
    "aero_bank_alt_change_m": 3.0,
    "aero_bank_aileron": 0.05,
    "aero_pullup_peak_pitch_deg": 3.0,
    "aero_stall_break_pitch_deg": 5.0,
    "aero_pullup_peak_alpha_deg": 3.0,
    "aero_pullup_min_speed": 1.0,
    "aero_pullup_alt_gain_m": 3.0,
    "aero_recover_alt_loss_m": 3.0,
    "liftoff_s": 0.5,
    "to_10m_s": 0.5,
    "ground_roll_m": 2.0,
    "reached0_s": 1.0,
    "reached1_s": 2.0,
    "reached2_s": 2.0,
    "reached3_s": 2.0,
    "reached4_s": 2.0,
    "reached5_s": 2.0,
    "reached6_s": 3.0,
    "touchdown_s": 3.0,
    "disarm_s": 3.0,
    "touchdown_east_m": 10.0,
    "touchdown_north_m": 1.0,
    "max_alt_m": 1.0,
    "cruise_throttle": 0.02,
    "cruise_elevator": 0.02,
    "cruise_aileron": 0.01,
    "cruise_pitch_deg": 1.0,
    "cruise_roll_deg": 1.0,
    "cruise_airspeed": 0.5,
    "cruise_groundspeed": 0.5,
    "xtrack_rms_m": 1.0,
    "xtrack_max_m": 3.0,
    "alt_rms_m": 1.0,
    "alt_max_m": 2.0,
}


def gate(rows, ref_runs, test_runs):
    """Band per feature from the gz runs (`ref_runs`, path errors from all but the first), then each test run."""
    out = {}
    ok_all = True
    for k, m in MARGINS.items():
        vals = [
            rows[r][k] for r in ref_runs if k in rows[r] and np.isfinite(rows[r][k])
        ]
        if not vals:
            continue
        lo, hi = min(vals) - m, max(vals) + m
        if k.endswith("_rms_m") or k.endswith("_max_m"):
            lo = 0.0
        res = {}
        for r in test_runs:
            v = rows[r].get(k, float("nan"))
            inside = bool(lo <= v <= hi)
            ok_all = ok_all and inside
            res[r.rstrip("/").split("/")[-1]] = [v, inside]
        out[k] = {"band": [lo, hi], "runs": res}
        flag = "".join(f"{v[0]:10.3f}{'' if v[1] else '*'}" for v in res.values())
        print(f"{k.ljust(22)} [{lo:9.3f}, {hi:9.3f}] {flag}")
    print("gate:", "all inside" if ok_all else "outside marked *")
    return out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    if out_json:
        args.remove(out_json)
    n_gate = int(sys.argv[sys.argv.index("--gate") + 1]) if "--gate" in sys.argv else 0
    if n_gate:
        args.remove(str(n_gate))
    ref = load(args[0])
    fr, r0, r1 = features(ref)
    ref_path = path(ref, r0, r1)
    ref_geo = geo_path(ref, r0, r1)
    rows = {args[0]: fr}
    for run in args[1:]:
        d = load(run)
        f, t0, t1 = features(d)
        f.update(path_errors(ref_path, path(d, t0, t1)))
        geo = path_errors(ref_geo, geo_path(d, t0, t1))
        for k, v in geo.items():
            f["posthoc_geo_" + k.replace("posthoc_", "")] = v
        rows[run] = f
    keys = sorted({k for f in rows.values() for k in f})
    names = [a.rstrip("/").split("/")[-1] for a in rows]
    print("feature".ljust(22) + "".join(n.rjust(12) for n in names))
    for k in keys:
        print(
            k.ljust(22) + "".join(f"{rows[r].get(k, float('nan')):12.3f}" for r in rows)
        )
    gate_out = None
    if n_gate:
        gate_out = gate(rows, list(rows)[:n_gate], list(rows)[n_gate:])
        rows = {"features": rows, "gate": gate_out}
    if out_json:
        with open(out_json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
