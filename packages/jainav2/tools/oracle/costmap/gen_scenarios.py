"""Write the costmap oracle scenarios (YAML) shared by the C++ harness and the Jaithon test."""

import math
import os
import sys

out = sys.argv[1]
maps = sys.argv[2]
os.makedirs(out, exist_ok=True)


def scan(
    stamp,
    layer,
    n,
    fn,
    frame="base_scan",
    rmax=3.5,
    rmin=0.12,
    inf_valid=False,
    source=0,
):
    inc = 2 * math.pi / n
    ranges = []
    for i in range(n):
        r = fn(i)
        ranges.append(r if isinstance(r, str) else f"{r:.3f}")
    return {
        "op": "scan",
        "layer": layer,
        "source": source,
        "frame": frame,
        "stamp": stamp,
        "angle_min": 0.0,
        "angle_max": f"{inc * (n - 1):.6f}",
        "angle_increment": f"{inc:.6f}",
        "range_min": rmin,
        "range_max": rmax,
        "ranges": ranges,
        "inf_is_valid": inf_valid,
    }


def tf(parent, child, x=0.0, y=0.0, yaw=0.0, z=0.0):
    return {
        "op": "tf",
        "parent": parent,
        "child": child,
        "x": x,
        "y": y,
        "z": z,
        "yaw": yaw,
    }


def frames(z=0.122):
    return [
        {"parent": "map", "child": "odom", "x": 0.0, "y": 0.0, "yaw": 0.0},
        {"parent": "odom", "child": "base_link", "x": 0.0, "y": 0.0, "yaw": 0.0},
        {
            "parent": "base_link",
            "child": "base_scan",
            "x": -0.064,
            "y": 0.0,
            "z": z,
            "yaw": 0.0,
        },
    ]


def emit(name, params, steps, frm=None):
    lines = [f"name: {name}", "params:"]
    for k, v in params.items():
        lines.append(f"  {k}: {fmt(v)}")
    lines.append("frames:")
    for f in frm or frames():
        lines.append("  - {" + ", ".join(f"{k}: {fmt(v)}" for k, v in f.items()) + "}")
    lines.append("steps:")
    for s in steps:
        lines.append("  - {" + ", ".join(f"{k}: {fmt(v)}" for k, v in s.items()) + "}")
    with open(f"{out}/{name}.yaml", "w") as f:
        f.write("\n".join(lines) + "\n")


def fmt(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    if isinstance(v, str):
        if v in ("inf", "nan") or v.replace(".", "").replace("-", "").isdigit():
            return v
        return f"'{v}'"
    return repr(v)


def wall(i, n=360, d=1.2):
    a = 2 * math.pi * i / n
    c = abs(math.cos(a))
    return min(3.4, d / c) if c > 0.2 else 3.4


glob = {
    "global_frame": "map",
    "robot_base_frame": "base_link",
    "robot_radius": 0.22,
    "resolution": 0.05,
    "track_unknown_space": True,
    "plugins": ["static_layer", "obstacle_layer", "inflation_layer"],
    "static_layer.plugin": "nav2_costmap_2d::StaticLayer",
    "static_layer.map_subscribe_transient_local": True,
    "obstacle_layer.plugin": "nav2_costmap_2d::ObstacleLayer",
    "obstacle_layer.enabled": True,
    "obstacle_layer.observation_sources": "scan",
    "obstacle_layer.scan.topic": "/scan",
    "obstacle_layer.scan.max_obstacle_height": 2.0,
    "obstacle_layer.scan.clearing": True,
    "obstacle_layer.scan.marking": True,
    "obstacle_layer.scan.data_type": "LaserScan",
    "obstacle_layer.scan.raytrace_max_range": 3.0,
    "obstacle_layer.scan.raytrace_min_range": 0.0,
    "obstacle_layer.scan.obstacle_max_range": 2.5,
    "obstacle_layer.scan.obstacle_min_range": 0.0,
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
    "inflation_layer.cost_scaling_factor": 3.0,
    "inflation_layer.inflation_radius": 0.55,
    "always_send_full_costmap": True,
}
tb3 = f"{maps}/tb3_sandbox.yaml"
steps = [
    {"op": "map", "yaml": tb3},
    {"op": "update", "x": -2.0, "y": -0.5, "yaw": 0.0},
    {"op": "dump"},
]
emit(
    "global_static_inflation",
    {**glob, "plugins": ["static_layer", "inflation_layer"]},
    steps,
)

steps = [
    {"op": "map", "yaml": tb3},
    tf("odom", "base_link", -2.0, -0.5, 0.3),
    scan(0.0, "obstacle_layer", 360, lambda i: wall(i)),
    {"op": "update", "x": -2.0, "y": -0.5, "yaw": 0.3},
    {"op": "dump"},
    tf("odom", "base_link", -1.7, -0.4, 0.45),
    scan(0.0, "obstacle_layer", 360, lambda i: wall(i, d=0.9) if i % 7 else "inf"),
    {"op": "update", "x": -1.7, "y": -0.4, "yaw": 0.45},
    {"op": "dump"},
    {"op": "reset"},
    {"op": "update", "x": -1.7, "y": -0.4, "yaw": 0.45},
    {"op": "dump"},
]
emit("global_obstacle_tb3", glob, steps)

local = {
    "global_frame": "odom",
    "robot_base_frame": "base_link",
    "rolling_window": True,
    "width": 3,
    "height": 3,
    "resolution": 0.05,
    "footprint": "[[0.2, 0.15], [0.2, -0.15], [-0.2, -0.15], [-0.2, 0.15]]",
    "plugins": ["obstacle_layer", "inflation_layer"],
    "obstacle_layer.plugin": "nav2_costmap_2d::ObstacleLayer",
    "obstacle_layer.observation_sources": "scan",
    "obstacle_layer.scan.clearing": True,
    "obstacle_layer.scan.marking": True,
    "obstacle_layer.scan.raytrace_max_range": 3.0,
    "obstacle_layer.scan.obstacle_max_range": 2.5,
    "obstacle_layer.combination_method": 1,
    "obstacle_layer.scan.max_obstacle_height": 2.0,
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
    "inflation_layer.cost_scaling_factor": 3.0,
    "inflation_layer.inflation_radius": 0.55,
}
steps = []
for k in range(5):
    x = 0.13 * k
    y = 0.07 * k
    yaw = 0.2 * k
    steps += [
        tf("odom", "base_link", x, y, yaw),
        scan(
            0.0,
            "obstacle_layer",
            240,
            lambda i, k=k: (
                0.6 + 0.4 * abs(math.sin(i * 0.05 + k)) if (i + k) % 11 else "nan"
            ),
        ),
        {"op": "update", "x": x, "y": y, "yaw": yaw},
        {"op": "dump"},
    ]
emit("local_rolling_obstacle", local, steps)

wh = {
    "global_frame": "map",
    "robot_base_frame": "base_link",
    "resolution": 0.03,
    "track_unknown_space": False,
    "use_maximum": True,
    "trinary_costmap": False,
    "robot_radius": 0.3,
    "plugins": ["static_layer", "inflation_layer"],
    "static_layer.plugin": "nav2_costmap_2d::StaticLayer",
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
    "inflation_layer.cost_scaling_factor": 4.5,
    "inflation_layer.inflation_radius": 0.7,
    "inflation_layer.inflate_unknown": True,
}
steps = [
    {"op": "map", "yaml": f"{maps}/warehouse.yaml"},
    {"op": "update", "x": 0.0, "y": 0.0, "yaw": 0.0},
    {"op": "dump"},
]
emit("warehouse_static_max", wh, steps)

dep = {
    "global_frame": "map",
    "robot_base_frame": "base_link",
    "resolution": 0.05,
    "track_unknown_space": True,
    "robot_radius": 0.25,
    "footprint_padding": 0.03,
    "plugins": ["static_layer", "obstacle_layer", "inflation_layer"],
    "static_layer.plugin": "nav2_costmap_2d::StaticLayer",
    "static_layer.footprint_clearing_enabled": True,
    "obstacle_layer.plugin": "nav2_costmap_2d::ObstacleLayer",
    "obstacle_layer.observation_sources": "scan",
    "obstacle_layer.scan.clearing": True,
    "obstacle_layer.scan.inf_is_valid": True,
    "obstacle_layer.scan.raytrace_max_range": 6.0,
    "obstacle_layer.scan.obstacle_max_range": 5.5,
    "obstacle_layer.combination_method": 2,
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
    "inflation_layer.inflate_around_unknown": True,
    "inflation_layer.cost_scaling_factor": 2.58,
    "inflation_layer.inflation_radius": 1.75,
}
steps = [
    {"op": "map", "yaml": f"{maps}/depot.yaml"},
    tf("odom", "base_link", 3.0, 2.0, -1.0),
    scan(
        0.0,
        "obstacle_layer",
        450,
        lambda i: 4.0 + math.sin(i * 0.13) if i % 9 else "inf",
        rmax=6.0,
        inf_valid=True,
    ),
    {"op": "update", "x": 3.0, "y": 2.0, "yaw": -1.0},
    {"op": "dump"},
]
emit("depot_inf_valid", dep, steps)

vox = {
    "global_frame": "odom",
    "robot_base_frame": "base_link",
    "rolling_window": True,
    "width": 3,
    "height": 3,
    "resolution": 0.05,
    "robot_radius": 0.22,
    "plugins": ["voxel_layer", "inflation_layer"],
    "voxel_layer.plugin": "nav2_costmap_2d::VoxelLayer",
    "voxel_layer.publish_voxel_map": True,
    "voxel_layer.origin_z": 0.0,
    "voxel_layer.z_resolution": 0.05,
    "voxel_layer.z_voxels": 16,
    "voxel_layer.max_obstacle_height": 2.0,
    "voxel_layer.mark_threshold": 0,
    "voxel_layer.observation_sources": "scan cloud",
    "voxel_layer.scan.topic": "/scan",
    "voxel_layer.scan.max_obstacle_height": 2.0,
    "voxel_layer.scan.clearing": True,
    "voxel_layer.scan.marking": True,
    "voxel_layer.scan.raytrace_max_range": 3.0,
    "voxel_layer.scan.obstacle_max_range": 2.5,
    "voxel_layer.cloud.topic": "/points",
    "voxel_layer.cloud.data_type": "PointCloud2",
    "voxel_layer.cloud.max_obstacle_height": 2.0,
    "voxel_layer.cloud.min_obstacle_height": 0.05,
    "voxel_layer.cloud.clearing": True,
    "voxel_layer.cloud.marking": True,
    "voxel_layer.cloud.raytrace_max_range": 3.0,
    "voxel_layer.cloud.obstacle_max_range": 2.5,
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
    "inflation_layer.cost_scaling_factor": 3.0,
    "inflation_layer.inflation_radius": 0.55,
}
steps = []
for k in range(4):
    x = 0.1 * k
    y = -0.05 * k
    yaw = -0.15 * k
    pts = []
    for i in range(60):
        a = i * 0.1
        r = 0.8 + 0.3 * math.sin(i * 0.7 + k)
        pts += [
            round(r * math.cos(a), 3),
            round(r * math.sin(a), 3),
            round(0.02 + 0.03 * (i % 20), 3),
        ]
    steps += [
        tf("odom", "base_link", x, y, yaw),
        scan(
            0.0,
            "voxel_layer",
            180,
            lambda i, k=k: (
                1.0 + 0.5 * abs(math.cos(i * 0.03 + k)) if (i + k) % 13 else "inf"
            ),
        ),
        {
            "op": "cloud",
            "layer": "voxel_layer",
            "source": 1,
            "frame": "base_link",
            "points": pts,
        },
        {"op": "update", "x": x, "y": y, "yaw": yaw},
        {"op": "dump"},
    ]
emit("local_voxel", vox, steps)
rng = {
    "global_frame": "odom",
    "robot_base_frame": "base_link",
    "rolling_window": True,
    "width": 4,
    "height": 4,
    "resolution": 0.05,
    "robot_radius": 0.2,
    "plugins": ["range_layer", "inflation_layer"],
    "range_layer.plugin": "nav2_costmap_2d::RangeSensorLayer",
    "range_layer.topics": ["/sonar_front", "/sonar_left"],
    "range_layer.clear_on_max_reading": True,
    "range_layer.inflate_cone": 0.8,
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
}
frm = frames() + [
    {"parent": "base_link", "child": "sonar_front", "x": 0.15, "y": 0.0, "yaw": 0.0},
    {"parent": "base_link", "child": "sonar_left", "x": 0.0, "y": 0.12, "yaw": 1.5707963},
]
steps = []
for k in range(4):
    x = 0.08 * k
    steps += [
        tf("odom", "base_link", x, 0.0, 0.1 * k),
        {"op": "range", "layer": "range_layer", "frame": "sonar_front", "fov": 0.5, "min_range": 0.05, "max_range": 2.0, "range": f"{0.9 - 0.1 * k:.3f}"},
        {"op": "range", "layer": "range_layer", "frame": "sonar_left", "fov": 0.4, "min_range": 0.05, "max_range": 2.0, "range": "2.000" if k == 2 else f"{0.6 + 0.05 * k:.3f}"},
        {"op": "range", "layer": "range_layer", "frame": "sonar_front", "fov": 0.3, "min_range": 0.4, "max_range": 0.4, "range": "inf" if k % 2 else "-inf"},
        {"op": "update", "x": x, "y": 0.0, "yaw": 0.1 * k},
        {"op": "dump"},
    ]
emit("local_range", rng, steps, frm)

w, h = 60, 40
os.makedirs(f"{out}/../masks", exist_ok=True)
mask = bytearray(w * h)
for y in range(h):
    for x in range(w):
        mask[y * w + x] = 0 if 20 <= x < 35 and 10 <= y < 30 else (205 if x > 50 else 254)
with open(f"{out}/../masks/keepout_mask.pgm", "wb") as f:
    f.write(f"P5\n{w} {h}\n255\n".encode() + bytes(mask))
with open(f"{out}/../masks/keepout_mask.yaml", "w") as f:
    f.write("image: keepout_mask.pgm\nmode: trinary\nresolution: 0.1\norigin: [-4.0, -3.0, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
keep = {
    "global_frame": "map",
    "robot_base_frame": "base_link",
    "resolution": 0.05,
    "track_unknown_space": True,
    "robot_radius": 0.22,
    "plugins": ["static_layer", "inflation_layer"],
    "filters": ["keepout_filter"],
    "static_layer.plugin": "nav2_costmap_2d::StaticLayer",
    "inflation_layer.plugin": "nav2_costmap_2d::InflationLayer",
    "keepout_filter.plugin": "nav2_costmap_2d::KeepoutFilter",
    "keepout_filter.filter_info_topic": "/costmap_filter_info",
}
steps = [
    {"op": "map", "yaml": tb3},
    {"op": "mask", "layer": "keepout_filter", "yaml": "/w/tests/golden/costmap/masks/keepout_mask.yaml"},
    {"op": "update", "x": -2.0, "y": -0.5, "yaw": 0.0},
    {"op": "dump"},
    {"op": "update", "x": -1.9, "y": -0.4, "yaw": 0.2},
    {"op": "dump"},
]
emit("global_keepout", keep, steps)
print("ok")
