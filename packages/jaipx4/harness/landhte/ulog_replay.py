# ULog replay for the land detector and hover thrust estimator. `events in.ulg dir` writes dir/land.events (the land
# detector's logged inputs, the logged hover_thrust_estimate, Run() scheduled as PX4 schedules it) and dir/hover.events
# (the estimator's inputs, the logged vehicle_land_detected, Run() on every local position); `score in.ulg land.out
# hover.out` compares ldref's (or JaiPX4's) outputs on them with the logged topics.
# Run: uv run --with pyulog python ulog_replay.py ...
import math
import sys

import numpy as np

from pyulog import ULog


def g(v):
    v = float(v)
    if math.isnan(v):
        return "nan"
    for p in range(1, 10):
        s = "%.*g" % (p, v)
        if np.float32(s) == np.float32(v):
            return s
    return "%.9g" % v


def b(v):
    return "1" if int(v) else "0"


def topic(ulog, name):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == 0:
            return d.data
    return None


def lpos_line(d, i):
    f = [g(d[k][i]) for k in ("vx", "vy", "vz", "z_deriv", "az", "evh", "dist_bottom")]
    flags = [
        b(d[k][i])
        for k in (
            "xy_valid",
            "z_valid",
            "v_xy_valid",
            "v_z_valid",
            "dist_bottom_valid",
            "dead_reckoning",
        )
    ]
    return " ".join(
        ["lp", str(int(d["timestamp"][i])), str(int(d["timestamp_sample"][i]))]
        + f
        + [str(int(d["dist_bottom_sensor_bitfield"][i]))]
        + flags
    )


def inputs(ulog, which):
    ev = []
    lp = topic(ulog, "vehicle_local_position")
    for i, t in enumerate(lp["timestamp"]):
        ev.append((int(t), 5, lpos_line(lp, i)))
    ts = topic(ulog, "vehicle_thrust_setpoint")
    for i, t in enumerate(ts["timestamp"]):
        ev.append(
            (
                int(t),
                2,
                f"ts {int(t)} " + " ".join(g(ts[f"xyz[{k}]"][i]) for k in range(3)),
            )
        )
        if which == "hover":
            ev.append((int(t), 2, "ca 0 0 0"))
    vs = topic(ulog, "vehicle_status")
    for i, t in enumerate(vs["timestamp"]):
        a = int(vs["arming_state"][i])
        ev.append((int(t), 1, f"vs {a}" if which == "hover" else f"aa {b(a == 2)}"))
    if which == "land":
        for name, tag in (
            ("vehicle_angular_velocity", "av"),
            ("vehicle_acceleration", "ac"),
        ):
            d = topic(ulog, name)
            for i, t in enumerate(d["timestamp"]):
                ev.append(
                    (
                        int(t),
                        2,
                        f"{tag} {int(d['timestamp_sample'][i])} "
                        + " ".join(g(d[f"xyz[{k}]"][i]) for k in range(3)),
                    )
                )
        d = topic(ulog, "vehicle_control_mode")
        for i, t in enumerate(d["timestamp"]):
            ev.append((int(t), 1, f"cm {b(d['flag_control_climb_rate_enabled'][i])}"))
        d = topic(ulog, "trajectory_setpoint")
        for i, t in enumerate(d["timestamp"]):
            ev.append((int(t), 2, f"tr {g(d['velocity[2]'][i])}"))
        d = topic(ulog, "takeoff_status")
        for i, t in enumerate(d["timestamp"]):
            ev.append((int(t), 1, f"to {int(d['takeoff_state'][i])}"))
        d = topic(ulog, "vehicle_imu_status")
        for i, t in enumerate(d["timestamp"]):
            ev.append(
                (
                    int(t),
                    2,
                    f"is {int(t)} {g(d['gyro_vibration_metric'][i])} {g(d['accel_vibration_metric'][i])}",
                )
            )
        d = topic(ulog, "hover_thrust_estimate")
        for i, t in enumerate(d["timestamp"]):
            ev.append(
                (int(t), 3, f"hx {int(t)} {g(d['hover_thrust'][i])} {b(d['valid'][i])}")
            )
    else:
        d = topic(ulog, "vehicle_attitude")
        for i, t in enumerate(d["timestamp"]):
            ev.append(
                (
                    int(t),
                    2,
                    f"at {int(t)} " + " ".join(g(d[f"q[{k}]"][i]) for k in range(4)),
                )
            )
        d = topic(ulog, "vehicle_land_detected")
        for i, t in enumerate(d["timestamp"]):
            ev.append((int(t), 3, f"lx {b(d['landed'][i])}"))
    ev.sort(key=lambda e: (e[0], e[1]))
    return ev


def schedule_land(ev):
    # LandDetector runs on a local position at most every 20 ms (SubscriptionInterval's gate, whose last update
    # advances by the interval) and at the latest 50 ms after its previous run.
    out = []
    last_update = 0
    last_run = None
    pending = False

    def run(t):
        nonlocal last_update, last_run, pending
        out.append(f"t {t}")
        out.append("rl")
        if pending and t - last_update >= 20000:
            pending = False
            last_update = (
                min(max(last_update + 20000, t - 20000), t) if t > 20000 else t
            )
        last_run = t

    for t, _, line in ev:
        while last_run is not None and last_run + 50000 < t:
            run(last_run + 50000)
        out.append(f"t {t}")
        out.append(line)
        if line.startswith("lp "):
            pending = True
            if t - last_update >= 20000:
                run(t)
    return out


def schedule_hover(ev):
    out = []
    for t, _, line in ev:
        out.append(f"t {t}")
        out.append(line)
        if line.startswith("lp "):
            out.append("rh")
    return out


def events(path, outdir):
    ulog = ULog(path)
    with open(f"{outdir}/land.events", "w") as f:
        f.write("\n".join(schedule_land(inputs(ulog, "land"))) + "\n")
    with open(f"{outdir}/hover.events", "w") as f:
        f.write("\n".join(schedule_hover(inputs(ulog, "hover"))) + "\n")


FLAGS = [
    "freefall",
    "ground_contact",
    "maybe_landed",
    "landed",
    "in_ground_effect",
    "at_rest",
]
COLUMNS = {
    "freefall": 3,
    "ground_contact": 4,
    "maybe_landed": 5,
    "landed": 6,
    "in_ground_effect": 7,
    "at_rest": 14,
}


def transitions(series):
    out = []
    prev = None
    for t, v in series:
        if v != prev and prev is not None:
            out.append((t, v))
        prev = v
    return out


def score(path, land_out, hover_out):
    ulog = ULog(path)
    ld = topic(ulog, "vehicle_land_detected")
    replay = [l.split() for l in open(land_out) if l.startswith("L 1")]
    print("land detector transitions (logged time -> replay time, delta ms):")
    for name in FLAGS:
        logged = transitions(
            [(int(t), bool(ld[name][i])) for i, t in enumerate(ld["timestamp"])]
        )
        got = transitions([(int(w[2]), w[COLUMNS[name]] == "1") for w in replay])
        pairs = []
        used = set()
        for t, v in logged:
            best = None
            for j, (u, x) in enumerate(got):
                if (
                    x == v
                    and j not in used
                    and (best is None or abs(u - t) < abs(got[best][0] - t))
                ):
                    best = j
            if best is not None and abs(got[best][0] - t) < 5000000:
                used.add(best)
                pairs.append(f"{t / 1e6:.2f}s->{(got[best][0] - t) / 1e3:+.0f}")
            else:
                pairs.append(f"{t / 1e6:.2f}s->none")
        extra = len(got) - len(used)
        print(
            f"  {name}: {len(logged)} logged, {len(got)} replayed, unmatched replay {extra}: "
            + " ".join(f"{'T' if v else 'F'}@{p}" for (t, v), p in zip(logged, pairs))
        )
    hte = topic(ulog, "hover_thrust_estimate")
    rep = []
    for l in open(hover_out):
        if l.startswith("H 1"):
            w = l.split()
            rep.append((int(w[2]), float(w[4]), w[10] == "1"))
    j = 0
    diffs = []
    valid_same = 0
    n = 0
    for i, t in enumerate(hte["timestamp"]):
        t = int(t)
        while j + 1 < len(rep) and rep[j + 1][0] <= t:
            j += 1
        if (
            not rep
            or rep[j][0] > t
            or math.isnan(hte["hover_thrust"][i])
            or math.isnan(rep[j][1])
        ):
            continue
        n += 1
        diffs.append(abs(rep[j][1] - float(hte["hover_thrust"][i])))
        valid_same += rep[j][2] == bool(hte["valid"][i])
    diffs.sort()
    if n:
        print(
            f"hover_thrust: {n} logged samples, |replay - logged| mean {sum(diffs) / n:.5f}, median {diffs[n // 2]:.5f}, "
            f"p95 {diffs[int(n * 0.95)]:.5f}, max {diffs[-1]:.5f}; valid agrees on {valid_same}/{n}"
        )
        print(
            f"  logged final {float(hte['hover_thrust'][-1]):.5f}, replay final {rep[-1][1]:.5f}"
        )


if __name__ == "__main__":
    if sys.argv[1] == "events":
        events(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4])
