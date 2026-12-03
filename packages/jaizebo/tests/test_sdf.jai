#: The SDF and URDF loaders on PX4's Gazebo models and worlds (skipped when the PX4 checkout is absent) and on
#: jaiROS's URDF fixture: body and joint counts, dof layout and masses against the files' own text.
from std.io import read_file, Path
from std.math import fabs
from std.os import home_dir
from std.xml import Element, parse as parse_xml
from std.test import assert_eq, assert_true, assert_near
from jaizebo.phys.multibody import JNT_FREE, JNT_BALL, JNT_SLIDE, JNT_HINGE, GEOM_PLANE, GEOM_MESH, GEOM_TRIMESH
from jaizebo.phys.sdf import load_sdf, SdfImporter, default_model_paths
from jaizebo.phys.urdf import load_urdf, UrdfImporter

let _GZ = home_dir() + "/Developer/forks/PX4-Autopilot/Tools/simulation/gz"
let _FIXTURE = "packages/jairos/tests/golden/urdf/all_elements.urdf"

fn _model_file(name: str) -> str { return _GZ + "/models/" + name + "/model.sdf" }

fn _child_float(el: Element, tag: str, fallback: float) -> float {
    let c = el.find(tag)
    if c is null { return fallback }
    return c.text.strip().to_float() ?? fallback
}

fn _expected(name: str) -> (int, int, int, dict[str, float]) {
    let model = parse_xml(read_file(_model_file(name))).find("model")
    assert_true(model is not null, name)
    let m = model ?? Element("model")
    let is_static = (m.find("static")?.text ?? "false").strip() == "true"
    let masses: dict[str, float] = {}
    for l in m.find_all("link") {
        let inertial = l.find("inertial")
        masses[l.get("name") ?? ""] = if inertial is null {
            1.0
        } else {
            _child_float(inertial, "mass", 1.0)
        }
    }
    var njnt = if is_static { 0 } else { 1 }
    var nq = if is_static { 0 } else { 7 }
    for j in m.find_all("joint") {
        let kind = j.get("type") ?? ""
        if kind in ["revolute", "continuous", "prismatic", "screw"] {
            njnt += 1
            nq += 1
        } elif kind == "ball" {
            njnt += 1
            nq += 4
        } elif kind in ["universal", "revolute2"] {
            njnt += 2
            nq += 2
        }
    }
    return (masses.len() + 1, njnt, nq, masses)
}

fn _check_model(name: str) -> void {
    let path = _model_file(name)
    if not Path(path).exists() { return }
    let (nbody, njnt, nq, masses) = _expected(name)
    let m = load_sdf(path).build()
    assert_eq(m.nbody, nbody, name)
    assert_eq(m.njnt, njnt, name)
    assert_eq(m.nq, nq, name)
    for (link, mass) in masses.items() {
        let id = m.body_id(link)
        assert_true(id > 0, f"{name}: {link}")
        assert_near(m.body_mass[id], mass, 1e-12)
    }
    assert_eq(m.jnt_type[0], JNT_FREE)
    assert_eq(m.body_parent[m.jnt_bodyid[0]], 0)
}

fn test_default_world_is_a_static_ground_plane() -> void {
    let path = _GZ + "/worlds/default.sdf"
    if not Path(path).exists() { return }
    let b = load_sdf(path)
    let m = b.build()
    assert_eq(m.nbody, 2)
    assert_eq(m.njnt, 0)
    assert_eq(m.body_names[1], "ground_plane::link")
    assert_eq(m.geom_type, [GEOM_PLANE, GEOM_PLANE])
    assert_eq(m.geom_contype, [1, 0])
    assert_near(m.opt[0], 0.004, 1e-15)
    assert_eq(b.gravity, [0.0, 0.0, -9.8])
    assert_true(m.plugins.filter(|p| p["kind"] == "light").len() >= 1)
}

fn test_x500_merges_its_base_and_keeps_motor_plugins() -> void {
    let path = _model_file("x500")
    if not Path(path).exists() { return }
    let (nbody, njnt, nq, masses) = _expected("x500_base")
    let m = load_sdf(path).build()
    assert_eq((m.nbody, m.njnt, m.nq, m.nv), (nbody, njnt, nq, nq - 1))
    for (link, mass) in masses.items() { assert_near(m.body_mass[m.body_id(link)], mass, 1e-12) }
    for i in 0..4 {
        let j = m.joint_id(f"rotor_{i}_joint")
        assert_eq(m.jnt_type[j], JNT_HINGE)
        assert_eq(m.jnt_limited[j], 0)
        assert_near(fabs(m.jnt_axis[3 * j + 2]), 1.0, 1e-12)
        assert_eq(m.body_parent[m.jnt_bodyid[j]], m.body_id("base_link"))
    }
    let motors = m.plugins.filter(
        |p| p["kind"] == "plugin" and p["name"] == "gz::sim::systems::MulticopterMotorModel"
    )
    assert_eq(motors.len(), 4)
    let sensors = m.plugins.filter(|p| p["kind"] == "sensor").map(|p| p["type"])
    for kind in ["imu", "air_pressure", "magnetometer", "navsat"] {
        assert_true(sensors.contains(kind), kind)
    }
    var meshes = 0
    for t in m.geom_type {
        if t == GEOM_MESH { meshes += 1 }
    }
    assert_true(meshes > 0)
}

fn test_x500_mono_cam_welds_the_camera_link() -> void {
    let path = _model_file("x500_mono_cam")
    if not Path(path).exists() { return }
    let m = load_sdf(path).build()
    let cam = m.body_id("camera_link")
    assert_true(cam > 0)
    assert_eq(m.body_jntnum[cam], 0)
    assert_eq(m.body_parent[cam], m.body_id("base_link"))
    assert_true(m.plugins.filter(|p| p["kind"] == "sensor" and p["type"] == "camera").len() == 1)
}

fn test_px4_vehicle_models_match_their_sdf() -> void {
    for name in [
        "x500_base",
        "rover_differential",
        "rover_mecanum",
        "rover_ackermann",
        "r1_rover",
        "lawnmower",
        "standard_vtol",
        "omnicopter",
        "px4vision",
        "rc_cessna",
        "uuv_bluerov2_heavy",
    ] {
        _check_model(name)
    }
}

fn test_static_models_are_welded_with_trimesh_collisions() -> void {
    let path = _model_file("helipad")
    if not Path(path).exists() { return }
    let m = load_sdf(path).build()
    assert_eq(m.njnt, 0)
    for t in m.geom_type { assert_true(t != GEOM_MESH) }
}

fn test_default_model_paths_find_the_px4_models() -> void {
    let path = _GZ + "/worlds/default.sdf"
    if not Path(path).exists() { return }
    assert_true(default_model_paths(path).contains(_GZ + "/models"))
}

fn test_urdf_fixture_maps_every_joint_type() -> void {
    let loader = UrdfImporter()
    let m = loader.load(_FIXTURE).build()
    assert_eq(m.nbody, 12)
    assert_eq(m.njnt, 10)
    assert_eq(m.jnt_names[0], "shoulder_pan")
    assert_eq(
        m.jnt_type,
        [
            JNT_HINGE,
            JNT_HINGE,
            JNT_SLIDE,
            JNT_HINGE,
            JNT_SLIDE,
            JNT_SLIDE,
            JNT_FREE,
            JNT_SLIDE,
            JNT_SLIDE,
            JNT_HINGE,
        ]
    )
    assert_eq(m.body_jntnum[0], 0)
    assert_eq(m.body_jntnum[m.body_id("base_link")], 0)
    assert_eq(m.body_jntnum[m.body_id("wrist")], 0)
    assert_eq(m.body_jntnum[m.body_id("planar_child")], 3)
    let pan = m.joint_id("shoulder_pan")
    assert_eq(m.jnt_limited[pan], 1)
    assert_eq(m.jnt_range[2 * pan:2 * pan + 2], [-2.5, 2.5])
    assert_near(m.dof_damping[m.jnt_dofadr[pan]], 0.7, 1e-15)
    assert_near(m.dof_frictionloss[m.jnt_dofadr[pan]], 0.1, 1e-15)
    assert_eq(m.jnt_limited[m.joint_id("elbow")], 0)
    assert_near(m.body_mass[m.body_id("base_link")], 4.5, 1e-15)
    assert_near(m.body_mass[m.body_id("shoulder")], 0.0, 1e-15)
    assert_true(loader.issues.len() >= 2)
}

fn test_urdf_robot_from_menagerie_when_present() -> void {
    let path = home_dir() + "/Developer/forks/mujoco_menagerie/google_barkour_v0/barkour_v0.urdf"
    if not Path(path).exists() { return }
    let text = read_file(path)
    let m = load_urdf(path).build()
    let links = parse_xml(text).find_all("link").len()
    var movable = 0
    var total = 0.0
    let root = parse_xml(text)
    for j in root.find_all("joint") {
        if (j.get("type") ?? "") != "fixed" { movable += 1 }
    }
    for l in root.find_all("link") {
        let inertial = l.find("inertial")
        if inertial is null { continue }
        let mass = inertial.find("mass")
        if mass is not null { total += (mass?.get("value") ?? "0").to_float() ?? 0.0 }
    }
    assert_eq(m.nbody, links + 1)
    assert_eq(m.njnt, movable)
    var sum = 0.0
    for x in m.body_mass { sum += x }
    assert_near(sum, total, 1e-9)
}
