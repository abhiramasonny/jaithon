"""Writes tests/golden/urdf.json from ROS 2 Jazzy's urdfdom `check_urdf` and PyKDL (built the way kdl_parser builds a tree).

    cd ~/Developer/envs/ros2 && .pixi/envs/default/bin/python -I /path/to/make_urdf.py

Robots are read from where they live (listed in ROBOTS, `~` is the home directory) and the tests skip any that are absent.
Small fixtures under tests/golden/urdf are read from the repository.
"""

import json
import math
import os
import pathlib
import random
import subprocess
import tempfile
import xml.etree.ElementTree as ET

import PyKDL

here = pathlib.Path(__file__).resolve().parent
env_bin = pathlib.Path(
    os.environ.get("CHECK_URDF_BIN", ".pixi/envs/default/bin/check_urdf")
)
share = "~/Developer/envs/ros2/.pixi/envs/default/share"

ROBOTS = [
    (
        "barkour_v0",
        "~/Developer/forks/mujoco_menagerie/google_barkour_v0/barkour_v0.urdf",
    ),
    (
        "barkour_vb",
        "~/Developer/forks/mujoco_menagerie/google_barkour_vb/barkour_vb_rev_1_0_head_straight.urdf",
    ),
    (
        "tar_arm",
        "~/Developer/projects/robotics/tar/ros2_ws/src/tar_arm/urdf/arm_12_22.urdf",
    ),
    ("atlas_v3", f"{share}/doc/dart/data/sdf/atlas/atlas_v3.urdf"),
    ("drchubo", f"{share}/doc/dart/data/urdf/drchubo/drchubo.urdf"),
    ("wam", f"{share}/doc/dart/data/urdf/wam/wam.urdf"),
    ("kr5", f"{share}/doc/dart/data/urdf/KR5/KR5 sixx R650.urdf"),
    ("single_rrbot", f"{share}/dummy_robot_bringup/launch/single_rrbot.urdf"),
]

FIXTURES = sorted(p.name for p in (here / "urdf").glob("*.urdf"))


def expand(path):
    return os.path.expanduser(path)


def check_urdf(path):
    proc = subprocess.run([str(env_bin), path], capture_output=True, text=True)
    errors = [line.split("Error:", 1)[1].strip() for line in proc.stderr.splitlines() if "Error:" in line]
    return proc.returncode, proc.stdout, errors


def floats(text, n, default):
    if text is None:
        return list(default)
    parts = text.split()
    assert len(parts) == n, text
    return [float(x) for x in parts]


def origin_frame(el):
    o = el.find("origin") if el is not None else None
    xyz = floats(o.get("xyz") if o is not None else None, 3, [0, 0, 0])
    rpy = floats(o.get("rpy") if o is not None else None, 3, [0, 0, 0])
    return PyKDL.Frame(PyKDL.Rotation.RPY(*rpy), PyKDL.Vector(*xyz))


def build(root):
    links = {l.get("name") for l in root.findall("link")}
    joints = {}
    for j in root.findall("joint"):
        joints[j.get("name")] = j
    children = {j.find("child").get("link") for j in joints.values()}
    roots = sorted(links - children)
    assert len(roots) == 1, roots
    return roots[0], joints


def segment_pose(joint, q):
    kind = joint.get("type")
    f = origin_frame(joint)
    ax = floats(
        joint.find("axis").get("xyz") if joint.find("axis") is not None else None,
        3,
        [1, 0, 0],
    )
    axis_vec = PyKDL.Vector(*ax)
    n = axis_vec.Norm()
    if n > 0:
        axis_vec = axis_vec * (1.0 / n)
    axis = f.M * axis_vec
    if kind in ("revolute", "continuous"):
        jnt = PyKDL.Joint(joint.get("name"), f.p, axis, PyKDL.Joint.RotAxis)
    elif kind == "prismatic":
        jnt = PyKDL.Joint(joint.get("name"), f.p, axis, PyKDL.Joint.TransAxis)
    else:
        jnt = PyKDL.Joint(
            joint.get("name"),
            PyKDL.Joint.Fixed,
        )
    seg = PyKDL.Segment(joint.find("child").get("link"), jnt, f)
    return seg.pose(q)


def pack(frame):
    x, y, z, w = frame.M.GetQuaternion()
    return [frame.p.x(), frame.p.y(), frame.p.z(), x, y, z, w]


def moving_joints(root):
    out = []
    for j in root.findall("joint"):
        if j.get("type") in ("revolute", "continuous", "prismatic"):
            out.append(j)
    return out


def fk(root, q):
    top, joints = build(root)
    by_parent = {}
    for j in joints.values():
        by_parent.setdefault(j.find("parent").get("link"), []).append(j)
    poses = {top: PyKDL.Frame()}
    stack = [top]
    while stack:
        p = stack.pop()
        for j in by_parent.get(p, []):
            value = q.get(j.get("name"), 0.0)
            mimic = j.find("mimic")
            if mimic is not None and j.get("name") not in q:
                master = q.get(mimic.get("joint"), 0.0)
                value = float(mimic.get("multiplier", 1.0)) * master + float(
                    mimic.get("offset", 0.0)
                )
            child = j.find("child").get("link")
            poses[child] = poses[p] * segment_pose(j, value)
            stack.append(child)
    return {name: pack(f) for name, f in poses.items()}


def sample_configs(root, rng, count):
    configs = []
    movers = moving_joints(root)
    for k in range(count):
        q = {}
        for j in movers:
            if k == 0:
                q[j.get("name")] = 0.0
                continue
            if k % 2 == 0 and j.find("mimic") is not None:
                continue
            lim = j.find("limit")
            if j.get("type") == "continuous" or lim is None:
                lo, hi = -math.pi, math.pi
            else:
                lo, hi = float(lim.get("lower", 0.0)), float(lim.get("upper", 0.0))
                if hi <= lo:
                    lo, hi = -1.0, 1.0
            q[j.get("name")] = rng.uniform(lo, hi)
        configs.append(q)
    return configs


def robot_entry(label, path, rng):
    real = expand(path)
    if not pathlib.Path(real).exists():
        return None
    code, text, errors = check_urdf(real)
    if code != 0:
        return {"name": label, "path": path, "ok": False, "errors": errors}
    root = ET.parse(real).getroot()
    entry = {"name": label, "path": path, "ok": True, "errors": errors, "check": text, "fk": []}
    try:
        for q in sample_configs(root, rng, 4):
            entry["fk"].append({"q": q, "links": fk(root, q)})
    except AssertionError:
        return None
    return entry


INVALID = {
    "no_name": '<robot><link name="a"/></robot>',
    "unnamed_link": '<robot name="r"><link/></robot>',
    "empty_link_name": '<robot name="r"><link name=""/></robot>',
    "duplicate_link": '<robot name="r"><link name="a"/><link name="a"/></robot>',
    "joint_no_parent": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><child link="b"/></joint></robot>',
    "joint_unknown_parent": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="z"/><child link="b"/></joint></robot>',
    "joint_unknown_child": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="z"/></joint></robot>',
    "joint_unknown_type": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="wobbly"><parent link="a"/><child link="b"/></joint></robot>',
    "joint_no_type": '<robot name="r"><link name="a"/><link name="b"/><joint name="j"><parent link="a"/><child link="b"/></joint></robot>',
    "revolute_no_limit": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="revolute"><parent link="a"/><child link="b"/></joint></robot>',
    "prismatic_no_limit": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="prismatic"><parent link="a"/><child link="b"/></joint></robot>',
    "limit_no_effort": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="revolute"><parent link="a"/><child link="b"/><limit lower="0" upper="1" velocity="1"/></joint></robot>',
    "limit_no_velocity": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="revolute"><parent link="a"/><child link="b"/><limit lower="0" upper="1" effort="1"/></joint></robot>',
    "limit_no_bounds": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="revolute"><parent link="a"/><child link="b"/><limit effort="1" velocity="1"/></joint></robot>',
    "continuous_no_limit": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/></joint></robot>',
    "two_roots": '<robot name="r"><link name="a"/><link name="b"/></robot>',
    "cycle": '<robot name="r"><link name="a"/><link name="b"/><joint name="j1" type="fixed"><parent link="a"/><child link="b"/></joint><joint name="j2" type="fixed"><parent link="b"/><child link="a"/></joint></robot>',
    "two_parents": '<robot name="r"><link name="a"/><link name="b"/><link name="c"/><joint name="j1" type="fixed"><parent link="a"/><child link="c"/></joint><joint name="j2" type="fixed"><parent link="b"/><child link="c"/></joint></robot>',
    "bad_xyz": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/><origin xyz="1 2"/></joint></robot>',
    "bad_number": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/><origin xyz="1 two 3"/></joint></robot>',
    "bad_rpy": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/><origin rpy="1 2 3 4"/></joint></robot>',
    "material_undefined": '<robot name="r"><link name="a"><visual><geometry><box size="1 1 1"/></geometry><material name="nope"/></visual></link></robot>',
    "box_no_size": '<robot name="r"><link name="a"><visual><geometry><box/></geometry></visual></link></robot>',
    "box_bad_size": '<robot name="r"><link name="a"><visual><geometry><box size="1 1"/></geometry></visual></link></robot>',
    "mesh_no_filename": '<robot name="r"><link name="a"><visual><geometry><mesh/></geometry></visual></link></robot>',
    "cylinder_no_length": '<robot name="r"><link name="a"><visual><geometry><cylinder radius="1"/></geometry></visual></link></robot>',
    "cylinder_no_radius": '<robot name="r"><link name="a"><visual><geometry><cylinder length="1"/></geometry></visual></link></robot>',
    "sphere_no_radius": '<robot name="r"><link name="a"><visual><geometry><sphere/></geometry></visual></link></robot>',
    "geometry_empty": '<robot name="r"><link name="a"><visual><geometry/></visual></link></robot>',
    "visual_no_geometry": '<robot name="r"><link name="a"><visual/></link></robot>',
    "collision_no_geometry": '<robot name="r"><link name="a"><collision/></link></robot>',
    "inertial_no_mass": '<robot name="r"><link name="a"><inertial><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link></robot>',
    "inertial_no_inertia": '<robot name="r"><link name="a"><inertial><mass value="1"/></inertial></link></robot>',
    "inertia_missing_attr": '<robot name="r"><link name="a"><inertial><mass value="1"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0"/></inertial></link></robot>',
    "mass_no_value": '<robot name="r"><link name="a"><inertial><mass/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial></link></robot>',
    "empty_robot": '<robot name="r"/>',
    "not_urdf": "<notrobot/>",
    "xml_syntax": '<robot name="r"><link name="a"></robot>',
    "color_bad": '<robot name="r"><material name="m"><color rgba="1 2 3"/></material><link name="a"/></robot>',
    "material_empty_global": '<robot name="r"><material name="m"/><link name="a"/></robot>',
    "global_material_dup": '<robot name="r"><material name="m"><color rgba="1 1 1 1"/></material><material name="m"><color rgba="0 0 0 1"/></material><link name="a"/></robot>',
    "joint_dup": '<robot name="r"><link name="a"/><link name="b"/><link name="c"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint><joint name="j" type="fixed"><parent link="b"/><child link="c"/></joint></robot>',
    "mimic_no_joint": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><mimic multiplier="2"/></joint></robot>',
    "dynamics_empty": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><dynamics/></joint></robot>',
    "safety_bad": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><safety_controller soft_lower_limit="x"/></joint></robot>',
    "safety_no_kvel": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><safety_controller soft_lower_limit="0" soft_upper_limit="1"/></joint></robot>',
    "calibration_empty": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><calibration/></joint></robot>',
    "mimic_unknown_master": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><mimic joint="ghost"/></joint></robot>',
    "limit_on_fixed": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/><limit effort="1" velocity="1"/></joint></robot>',
    "link_dup_after_joint": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint><link name="a"/></robot>',
    "axis_no_xyz": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><axis/></joint></robot>',
    "self_joint": '<robot name="r"><link name="a"/><joint name="j" type="fixed"><parent link="a"/><child link="a"/></joint></robot>',
}

VALID = {
    "single_link": '<robot name="r"><link name="a"/></robot>',
    "fixed_pair": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="fixed"><parent link="a"/><child link="b"/></joint></robot>',
    "floating_and_planar": '<robot name="r"><link name="a"/><link name="b"/><link name="c"/><joint name="j1" type="floating"><parent link="a"/><child link="b"/></joint><joint name="j2" type="planar"><parent link="b"/><child link="c"/><axis xyz="0 0 1"/></joint></robot>',
    "continuous_with_limit": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><limit effort="1" velocity="2"/></joint></robot>',
    "revolute_default_bounds": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="revolute"><parent link="a"/><child link="b"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>',
    "unknown_elements": '<robot name="r"><link name="a"><weird x="1"/></link><extra/></robot>',
    "gazebo_and_transmission": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/></joint><transmission name="t"><type>transmission_interface/SimpleTransmission</type><joint name="j"><hardwareInterface>hardware_interface/PositionJointInterface</hardwareInterface></joint><actuator name="m"><mechanicalReduction>2</mechanicalReduction></actuator></transmission><gazebo reference="a"><material>Gazebo/Red</material></gazebo></robot>',
    "materials": '<robot name="r"><material name="red"><color rgba="1 0 0 1"/></material><link name="a"><visual><geometry><sphere radius="1"/></geometry><material name="red"/></visual><visual><geometry><box size="1 2 3"/></geometry><material name="blue"><color rgba="0 0 1 1"/></material></visual></link></robot>',
    "texture_material": '<robot name="r"><link name="a"><visual><geometry><mesh filename="package://x/y.dae" scale="1 2 3"/></geometry><material name="t"><texture filename="a.png"/></material></visual></link></robot>',
    "mimic_valid": '<robot name="r"><link name="a"/><link name="b"/><link name="c"/><joint name="j1" type="continuous"><parent link="a"/><child link="b"/></joint><joint name="j2" type="continuous"><parent link="a"/><child link="c"/><mimic joint="j1" multiplier="2" offset="0.5"/></joint></robot>',
    "full_joint": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="revolute"><parent link="a"/><child link="b"/><origin xyz="1 2 3" rpy="0.1 0.2 0.3"/><axis xyz="0 1 0"/><limit lower="-1" upper="2" effort="3" velocity="4"/><dynamics damping="0.5" friction="0.25"/><calibration rising="0.1" falling="0.2" reference_position="0.3"/><safety_controller soft_lower_limit="-0.9" soft_upper_limit="1.9" k_position="5" k_velocity="6"/></joint></robot>',
    "visual_names": '<robot name="r"><link name="a"><visual name="v1"><geometry><cylinder radius="1" length="2"/></geometry></visual><collision name="c1"><geometry><box size="1 1 1"/></geometry></collision></link></robot>',
    "inertial_full": '<robot name="r"><link name="a"><inertial><origin xyz="0 0 1" rpy="0 0 0.5"/><mass value="2.5"/><inertia ixx="1" ixy="0.1" ixz="0.2" iyy="2" iyz="0.3" izz="3"/></inertial></link></robot>',
    "zero_axis": '<robot name="r"><link name="a"/><link name="b"/><joint name="j" type="continuous"><parent link="a"/><child link="b"/><axis xyz="0 0 0"/></joint></robot>',
}


def run_snippet(text):
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        f.write(text)
        path = f.name
    code, out, errors = check_urdf(path)
    os.unlink(path)
    return {"ok": code == 0, "errors": errors, "check": out if code == 0 else ""}


def main():
    rng = random.Random(3)
    robots = []
    for label, path in ROBOTS:
        entry = robot_entry(label, path, rng)
        if entry:
            robots.append(entry)
    fixtures = []
    for name in FIXTURES:
        real = str(here / "urdf" / name)
        code, text, errors = check_urdf(real)
        root = ET.parse(real).getroot()
        entry = {"name": name, "check": text, "ok": code == 0, "errors": errors, "fk": []}
        if code == 0:
            for q in sample_configs(root, rng, 4):
                entry["fk"].append({"q": q, "links": fk(root, q)})
        fixtures.append(entry)
    snippets = {
        name: dict(run_snippet(text), xml=text)
        for name, text in {**INVALID, **VALID}.items()
    }
    (here / "urdf.json").write_text(
        json.dumps(
            {"robots": robots, "fixtures": fixtures, "snippets": snippets},
            separators=(",", ":"),
        )
    )
    print(
        len(robots),
        "robots,",
        len(fixtures),
        "fixtures,",
        sum(1 for s in snippets.values() if s["ok"]),
        "snippets accepted of",
        len(snippets),
    )


main()
