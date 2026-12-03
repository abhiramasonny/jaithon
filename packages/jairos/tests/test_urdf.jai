#: URDF parsing and forward kinematics against urdfdom's `check_urdf` and PyKDL (tests/golden/urdf.json), plus hand-checked cases.
from std.io import read_file, Path
from std.json import parse as parse_json
from std.math import PI, fabs, sqrt
from std.os import home_dir
from std.test import assert_eq, assert_true, assert_false, assert_near, assert_throws
from jairos.urdf import parse, parse_file, UrdfError, KinematicModel, joint_transform
from jairos.tf2 import Transform, Vector3, Quaternion, BufferCore, stamp_ns

let _GOLDEN = "packages/jairos/tests/golden/urdf.json"
let _DIR = "packages/jairos/tests/golden/urdf/"

fn _golden() -> any { return parse_json(read_file(_GOLDEN)) }

fn _real(path: str) -> str {
    if path.starts_with("~") { return home_dir() + path.slice(1, path.len()) }
    return path
}

fn _positions(q: any) -> dict[str, float] {
    var out: dict[str, float] = {}
    for name in q.keys() { out[name] = float(q[name]) }
    return out
}

fn _pose_close(t: Transform, want: any, tol: float) -> bool {
    let q = t.rotation
    let sign = if q.x * want[3] + q.y * want[4] + q.z * want[5] + q.w * want[6] < 0.0 {
        -1.0
    } else {
        1.0
    }
    let got = [t.origin.x, t.origin.y, t.origin.z, q.x * sign, q.y * sign, q.z * sign, q.w * sign]
    for i in 0..7 {
        if fabs(got[i] - float(want[i])) > tol { return false }
    }
    return true
}

fn _check_fk(path: str, entry: any) -> int {
    let robot = parse_file(path)
    assert_eq(robot.tree_text(), entry["check"])
    let model = KinematicModel(robot)
    var checked = 0
    for scenario in entry["fk"] {
        let given = _positions(scenario["q"])
        var explicit = false
        for j in robot.joints {
            if j.mimic is not null and given.has(j.name) { explicit = true }
        }
        let poses = model.link_poses(given, not explicit)
        for link in scenario["links"].keys() {
            assert_true(
                _pose_close(poses[link], scenario["links"][link], 1e-9),
                f"{entry["name"]} {link}"
            )
            checked += 1
        }
        assert_eq(poses.len(), scenario["links"].len())
    }
    return checked
}

fn test_repo_fixture_matches_check_urdf_and_pykdl() -> void {
    for entry in _golden()["fixtures"] {
        assert_true(entry["ok"])
        assert_true(_check_fk(_DIR + entry["name"], entry) >= 44)
    }
}

fn test_real_robots_match_check_urdf_and_pykdl() -> void {
    var tested = 0
    for entry in _golden()["robots"] {
        let path = _real(entry["path"])
        if not Path(path).exists() { continue }
        if entry["ok"] {
            assert_true(_check_fk(path, entry) > 0)
            tested += 1
        } else {
            let failure = assert_throws(UrdfError, || parse_file(path))
            assert_true(
                entry["errors"][0].contains("child link [head] of joint [neck_ry] not found")
            )
            assert_true(failure.message.contains("child link [head] of joint [neck_ry] not found"))
            assert_true(failure.line > 0)
        }
    }
}

fn test_snippets_accept_and_reject_like_urdfdom() -> void {
    var mismatches: list[str] = []
    var tolerated = 0
    for name in _golden()["snippets"].keys() {
        let s = _golden()["snippets"][name]
        var accepted = true
        var issues = 0
        try {
            issues = parse(s["xml"]).issues.len()
        } catch e: UrdfError {
            accepted = false
        }
        if accepted != s["ok"] {
            mismatches.push(f"{name}: urdfdom ok={s["ok"]} ours ok={accepted}")
        }
        if accepted and s["errors"].len() > 0 and issues == 0 {
            mismatches.push(f"{name}: urdfdom logged {s["errors"]} but we kept quiet")
        }
        if accepted and s["errors"].len() > 0 { tolerated += 1 }
    }
    if mismatches.len() > 0 { print(mismatches) }
    assert_eq(mismatches.len(), 0)
    assert_true(tolerated >= 10)
}

fn test_every_element_is_parsed() -> void {
    let robot = parse_file(_DIR + "all_elements.urdf")
    assert_eq(robot.name, "all_elements")
    assert_eq(robot.root, "base_link")
    assert_eq(robot.links.len(), 11)
    assert_eq(robot.joints.len(), 10)
    assert_eq(robot.issues.len(), 0)
    let base = robot.link("base_link") ?? (throw KeyError("base_link"))
    let inertial = base.inertial ?? (throw KeyError("inertial"))
    assert_eq(inertial.mass, 4.5)
    assert_eq(inertial.izz, 0.3)
    assert_eq(inertial.origin.rpy, [0.0, 0.0, 0.2])
    assert_eq(base.visuals[0].name, "base_visual")
    assert_eq(base.visuals[0].geometry.kind, "box")
    assert_eq(base.visuals[0].geometry.size, [0.4, 0.3, 0.1])
    assert_eq((base.visuals[0].material ?? (throw KeyError("m"))).rgba, [1.0, 0.0, 0.0, 1.0])
    assert_eq(base.collisions[0].geometry.kind, "cylinder")
    assert_eq(base.collisions[0].geometry.length, 0.1)
    let shoulder = robot.link("shoulder") ?? (throw KeyError("shoulder"))
    assert_eq(shoulder.visuals[0].geometry.radius, 0.08)
    let mesh = (robot.link("upper_arm") ?? (throw KeyError("u"))).visuals[0]
    assert_eq(mesh.geometry.filename, "package://all/upper.dae")
    assert_eq(mesh.geometry.scale, [1.0, 2.0, 3.0])
    assert_eq((mesh.material ?? (throw KeyError("m"))).texture, "package://all/tex.png")
    let pan = robot.joint("shoulder_pan") ?? (throw KeyError("pan"))
    assert_eq(pan.kind, "revolute")
    assert_eq(pan.origin.xyz, [0.1, 0.2, 0.3])
    assert_eq((pan.limit ?? (throw KeyError("l"))).effort, 30.0)
    assert_eq((pan.dynamics ?? (throw KeyError("d"))).damping, 0.7)
    assert_eq((pan.calibration ?? (throw KeyError("c"))).reference_position, 0.5)
    assert_eq((pan.safety ?? (throw KeyError("s"))).k_velocity, 20.0)
    let lift = robot.joint("shoulder_lift") ?? (throw KeyError("lift"))
    assert_near(lift.axis[1], sqrt(0.5), 1e-15)
    let follower = (robot.joint("finger_b_joint") ?? (throw KeyError("f"))).mimic ?? (throw KeyError("mimic"))
    assert_eq(follower.joint, "finger_a_joint")
    assert_eq(follower.offset, 0.001)
    assert_eq((robot.joint("free") ?? (throw KeyError("free"))).kind, "floating")
    assert_eq((robot.joint("slide_xy") ?? (throw KeyError("planar"))).kind, "planar")
    assert_eq(robot.transmissions[0].name, "shoulder_pan_trans")
    assert_eq(robot.transmissions[0].kind, "transmission_interface/SimpleTransmission")
    assert_eq(robot.transmissions[0].joints[0].hardware_interfaces.len(), 2)
    assert_eq(robot.transmissions[0].actuators[0].mechanical_reduction, 50.0)
    assert_eq(robot.gazebo.len(), 2)
    assert_eq(robot.gazebo[0].reference, "base_link")
    assert_true(robot.gazebo[0].xml().contains("<mu1>0.2</mu1>"))
    assert_true(robot.gazebo[1].xml().contains("libctrl.so"))
    assert_eq(robot.extensions[0].name, "ros2_control")
    assert_eq(robot.movable_joints().len(), 6)
    assert_eq(robot.child_joints("base_link").len(), 4)
    assert_eq((robot.parent_joint("forearm") ?? (throw KeyError("p"))).name, "elbow")
    assert_eq(robot.subtree("shoulder").len(), 7)
}

fn test_errors_carry_line_numbers() -> void {
    let text = "<robot name=\"r\">\n  <link name=\"a\"/>\n  <link name=\"b\"/>\n  <joint name=\"j\" type=\"revolute\">\n    <parent link=\"a\"/>\n    <child link=\"b\"/>\n  </joint>\n</robot>\n"
    let e = assert_throws(UrdfError, || parse(text))
    assert_eq(e.line, 4)
    assert_true(e.message.contains("REVOLUTE but it does not specify limits"))
    let bad_origin = "<robot name=\"r\">\n<link name=\"a\"/>\n<link name=\"b\"/>\n<joint name=\"j\" type=\"fixed\">\n<parent link=\"a\"/><child link=\"b\"/>\n<origin xyz=\"1 2\"/>\n</joint></robot>"
    let e2 = assert_throws(UrdfError, || parse(bad_origin))
    assert_eq(e2.line, 6)
    let broken = assert_throws(
        UrdfError,
        || parse("<robot name=\"r\">\n<link name=\"a\">\n</robot>")
    )
    assert_eq(broken.line, 3)
    let dup = assert_throws(
        UrdfError,
        || parse("<robot name=\"r\">\n<link name=\"a\"/>\n<link name=\"a\"/></robot>")
    )
    assert_eq(dup.line, 3)
    assert_throws(UrdfError, || parse("<notrobot/>"))
}

fn test_tolerated_problems_become_issues_and_strict_raises() -> void {
    let text = "<robot name=\"r\">\n<link name=\"a\"><visual><geometry><box/></geometry></visual></link>\n</robot>"
    let robot = parse(text)
    assert_eq(robot.link("a")?.visuals.len(), 0)
    assert_eq(robot.issues.len(), 2)
    assert_eq(robot.issues[0].line, 3 - 1)
    assert_true(robot.issues[0].message.contains("Box shape has no size attribute"))
    assert_throws(UrdfError, || parse(text, true))
}

fn test_forward_kinematics_by_hand() -> void {
    let text = "<robot name=\"r\"><link name=\"base\"/><link name=\"arm\"/><link name=\"hand\"/><link name=\"slide\"/>" +
        "<joint name=\"turn\" type=\"revolute\"><parent link=\"base\"/><child link=\"arm\"/><origin xyz=\"1 0 0\"/><axis xyz=\"0 0 1\"/><limit lower=\"-3\" upper=\"3\" effort=\"1\" velocity=\"1\"/></joint>" +
        "<joint name=\"reach\" type=\"prismatic\"><parent link=\"arm\"/><child link=\"hand\"/><origin xyz=\"1 0 0\"/><axis xyz=\"1 0 0\"/><limit lower=\"0\" upper=\"2\" effort=\"1\" velocity=\"1\"/></joint>" +
        "<joint name=\"fix\" type=\"fixed\"><parent link=\"base\"/><child link=\"slide\"/><origin xyz=\"0 0 5\"/></joint></robot>"
    let model = KinematicModel(parse(text))
    let poses = model.link_poses({"turn": PI / 2.0, "reach": 0.5})
    assert_eq(poses["base"].origin, Vector3())
    assert_eq(poses["slide"].origin, Vector3(0.0, 0.0, 5.0))
    assert_near(poses["arm"].origin.x, 1.0, 1e-12)
    assert_near(poses["hand"].origin.x, 1.0, 1e-12)
    assert_near(poses["hand"].origin.y, 1.5, 1e-12)
    assert_near(model.forward_kinematics("hand", {"turn": 0.0, "reach": 1.0}).origin.x, 3.0, 1e-12)
    assert_throws(KeyError, || model.forward_kinematics("ghost", {}))
    assert_eq(model.joint_limits()["reach"], (0.0, 2.0))
    assert_eq(model.out_of_limits({"turn": 4.0, "reach": 1.0}), ["turn"])
    assert_eq(model.clamp_to_limits({"turn": 4.0, "reach": -1.0}), {"turn": 3.0, "reach": 0.0})
}

fn test_mimic_and_state_publisher_transforms() -> void {
    let robot = parse_file(_DIR + "all_elements.urdf")
    let model = KinematicModel(robot)
    let moving = model.moving_transforms({"finger_a_joint": 0.02}, 7000000000, "robot/")
    assert_eq(moving.len(), 6)
    var finger_b = moving[0]
    for t in moving {
        if t.child_frame_id == "robot/finger_b_joint_link" or t.child_frame_id == "robot/finger_b" {
            finger_b = t
        }
    }
    assert_eq(finger_b.child_frame_id, "robot/finger_b")
    assert_eq(finger_b.header.frame_id, "robot/wrist")
    assert_near(finger_b.transform.translation.y, -0.03 - 0.021, 1e-12)
    assert_eq(stamp_ns(finger_b.header.stamp), 7000000000)
    let fixed_tfs = model.static_transforms()
    assert_eq(fixed_tfs.len(), 4)
    assert_eq(fixed_tfs.map(|t| t.child_frame_id), ["wrist", "floater", "planar_child", "mount"])
    let buffer = BufferCore()
    buffer.set_transforms(fixed_tfs, "static", true)
    buffer.set_transforms(model.moving_transforms({"shoulder_pan": 0.3}, 1000000000), "rsp")
    let chain = buffer.lookup_transform("base_link", "wrist", 1000000000)
    let expected = model.forward_kinematics("wrist", {"shoulder_pan": 0.3})
    assert_near(chain.transform.translation.x, expected.origin.x, 1e-12)
    assert_near(chain.transform.translation.z, expected.origin.z, 1e-12)
    let off = model.moving_transforms({"finger_a_joint": 0.02, "finger_b_joint": 9.0}, 0, "", false)
    assert_true(off.len() == 6)
}

fn test_joint_transform_conventions() -> void {
    let robot = parse(
        "<robot name=\"r\"><link name=\"a\"/><link name=\"b\"/><joint name=\"j\" type=\"revolute\"><parent link=\"a\"/><child link=\"b\"/><origin xyz=\"1 2 3\" rpy=\"0 0 1.5707963267948966\"/><axis xyz=\"1 0 0\"/><limit lower=\"-1\" upper=\"1\" effort=\"1\" velocity=\"1\"/></joint></robot>"
    )
    let j = robot.joint("j") ?? (throw KeyError("j"))
    let t = joint_transform(j, 0.0)
    assert_eq(t.origin, Vector3(1.0, 2.0, 3.0))
    let turned = joint_transform(j, PI)
    let v = turned.rotation.rotate(Vector3(0.0, 1.0, 0.0))
    assert_near(v.x, 1.0, 1e-12)
    assert_near(v.y, 0.0, 1e-12)
}

fn test_a_large_tree_parses_and_solves_quickly() -> void {
    var parts: list[str] = ["<robot name=\"big\"><link name=\"l0\"/>"]
    for i in 1..400 {
        parts.push(
            f"<link name=\"l{i}\"/><joint name=\"j{i}\" type=\"continuous\"><parent link=\"l{i - 1}\"/><child link=\"l{i}\"/><origin xyz=\"0.1 0 0\"/><axis xyz=\"0 0 1\"/></joint>"
        )
    }
    parts.push("</robot>")
    let robot = parse("".join(parts))
    assert_eq(robot.links.len(), 400)
    let poses = KinematicModel(robot).link_poses({})
    assert_near(poses["l399"].origin.x, 39.9, 1e-9)
}
