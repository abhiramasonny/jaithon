"""Write the planner oracle scenarios: map, costmap params, planner plugin params and start/goal queries."""

import os
import random
import sys

out = sys.argv[1]
maps = sys.argv[2]
os.makedirs(out, exist_ok=True)


def read_pgm(path):
    data = open(path, "rb").read()
    toks = []
    i = 2
    while len(toks) < 3:
        while data[i : i + 1].isspace():
            i += 1
        if data[i : i + 1] == b"#":
            while data[i : i + 1] != b"\n":
                i += 1
            continue
        j = i
        while not data[j : j + 1].isspace():
            j += 1
        toks.append(int(data[i:j]))
        i = j
    w, h = toks[0], toks[1]
    return w, h, data[i + 1 : i + 1 + w * h]


def read_yaml(path):
    d = {}
    for line in open(path):
        if ":" in line:
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def free_cells(name, clearance):
    y = read_yaml(f"{maps}/{name}.yaml")
    w, h, px = read_pgm(f"{maps}/{y['image']}")
    res = float(y["resolution"])
    ox, oy = [float(v) for v in y["origin"].strip("[]").split(",")[:2]]
    ok = []
    for r in range(clearance, h - clearance, 3):
        for c in range(clearance, w - clearance, 3):
            good = True
            for dy in range(-clearance, clearance + 1, 2):
                for dx in range(-clearance, clearance + 1, 2):
                    if px[(r + dy) * w + c + dx] < 250:
                        good = False
                        break
                if not good:
                    break
            if good:
                ok.append((ox + (c + 0.37) * res, oy + (h - 1 - r + 0.61) * res))
    return ok, (ox, oy, w * res, h * res)


def fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    if isinstance(v, str):
        return f"'{v}'"
    return repr(v)


costmap = {
    "global_frame": "map",
    "robot_base_frame": "base_link",
    "robot_radius": 0.22,
    "resolution": 0.05,
    "track_unknown_space": True,
    "plugins": ["static_layer", "inflation_layer"],
    "static_layer.plugin": "nav2_costmap_2d::StaticLayer",
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
    "inflation_layer.cost_scaling_factor": 3.0,
    "inflation_layer.inflation_radius": 0.55,
}


def emit(fname, mapname, robot, ptype, pname, pparams, queries, cm=None):
    lines = [
        f"name: {pname}",
        f"type: {ptype}",
        f"map: {maps}/{mapname}.yaml",
        f"robot: {fmt(list(robot))}",
    ]
    lines.append("costmap:")
    for k, v in (cm or costmap).items():
        lines.append(f"  {k}: {fmt(v)}")
    lines.append("planner:")
    for k, v in pparams.items():
        lines.append(f"  {pname}.{k}: {fmt(v)}")
    if not pparams:
        lines.append("  dummy_param: 0")
    lines.append("queries:")
    for s, g in queries:
        lines.append(f"  - [{fmt(list(s))}, {fmt(list(g))}]")
    open(f"{out}/{fname}.yaml", "w").write("\n".join(lines) + "\n")


def queries_for(mapname, n, seed, extra=True):
    rng = random.Random(seed)
    cells, (ox, oy, ww, hh) = free_cells(mapname, 6)
    q = []
    for _ in range(n):
        s = rng.choice(cells)
        g = rng.choice(cells)
        q.append(
            (
                (round(s[0], 4), round(s[1], 4), round(rng.uniform(-3.1, 3.1), 4)),
                (round(g[0], 4), round(g[1], 4), round(rng.uniform(-3.1, 3.1), 4)),
            )
        )
    if extra:
        s = q[0][0]
        q.append((s, s))
        q.append((s, (s[0], s[1], s[2] + 1.0)))
        q.append((s, (ox + ww + 1.0, oy + 1.0, 0.0)))
        q.append((s, (round(ox + 0.4 * ww, 4), round(oy + 0.97 * hh, 4), 0.0)))
    return q


navfn = "nav2_navfn_planner::NavfnPlanner"
for mapname, robot, n in [
    ("tb3_sandbox", (-2.0, -0.5, 0.0), 14),
    ("depot", (0.0, 0.0, 0.0), 10),
]:
    q = queries_for(mapname, n, 7 + n)
    emit(
        f"navfn_{mapname}",
        mapname,
        robot,
        navfn,
        "GridBased",
        {"tolerance": 0.5, "use_astar": False, "allow_unknown": True},
        q,
    )
    emit(
        f"navfn_astar_{mapname}",
        mapname,
        robot,
        navfn,
        "GridBased",
        {"tolerance": 0.5, "use_astar": True, "allow_unknown": True},
        q,
    )
emit(
    "navfn_tb3_final_orientation",
    "tb3_sandbox",
    (-2.0, -0.5, 0.0),
    navfn,
    "GridBased",
    {
        "tolerance": 0.0,
        "use_astar": False,
        "allow_unknown": False,
        "use_final_approach_orientation": True,
    },
    queries_for("tb3_sandbox", 8, 99),
)
theta = "nav2_theta_star_planner::ThetaStarPlanner"
for mapname, robot, n in [
    ("tb3_sandbox", (-2.0, -0.5, 0.0), 14),
    ("depot", (0.0, 0.0, 0.0), 10),
]:
    q = queries_for(mapname, n, 7 + n)
    emit(f"theta_{mapname}", mapname, robot, theta, "GridBased", {}, q)
emit(
    "theta_tb3_four_corners",
    "tb3_sandbox",
    (-2.0, -0.5, 0.0),
    theta,
    "GridBased",
    {"how_many_corners": 4, "allow_unknown": False, "w_euc_cost": 2.0, "w_traversal_cost": 1.0},
    queries_for("tb3_sandbox", 8, 31),
)
emit(
    "theta_tb3_final_orientation",
    "tb3_sandbox",
    (-2.0, -0.5, 0.0),
    theta,
    "GridBased",
    {"use_final_approach_orientation": True, "w_euc_cost": 0.5},
    queries_for("tb3_sandbox", 8, 77),
)
smac2d = "nav2_smac_planner::SmacPlanner2D"
for mapname, robot, n in [
    ("tb3_sandbox", (-2.0, -0.5, 0.0), 14),
    ("depot", (0.0, 0.0, 0.0), 10),
]:
    q = queries_for(mapname, n, 7 + n)
    emit(f"smac2d_{mapname}", mapname, robot, smac2d, "GridBased", {}, q)
q = queries_for("tb3_sandbox", 8, 41)
emit(
    "smac2d_tb3_downsampled",
    "tb3_sandbox",
    (-2.0, -0.5, 0.0),
    smac2d,
    "GridBased",
    {"downsample_costmap": True, "downsampling_factor": 2, "tolerance": 0.25, "cost_travel_multiplier": 2.0},
    q,
)
emit(
    "smac2d_tb3_no_smoothing",
    "tb3_sandbox",
    (-2.0, -0.5, 0.0),
    smac2d,
    "GridBased",
    {"smoother.max_iterations": 0, "allow_unknown": False, "use_final_approach_orientation": True},
    queries_for("tb3_sandbox", 8, 55),
)
print("ok")
