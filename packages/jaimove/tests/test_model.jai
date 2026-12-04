#: The robot model against MoveIt 2 on the moveit_resources Panda: groups, joints, links and bounds, and the
#: transform of every link at random states (tests/golden/moveit_core.json, made by make_moveit_core.py).
from std.io import Path, read_file
from std.json import parse
from jaimove import RobotModel, panda_model, share_dir
from std.test import assert_eq, assert_true, assert_near

fn _golden() -> dict[str, any] {
    let here = Path(__prim__.function_source(_golden)[0]).parent()
    return parse(read_file(here.join("golden", "moveit_core.json").to_str()))
}

fn _raw_panda() -> RobotModel {
    let share = Path(share_dir())
    return RobotModel(
        read_file(
            share.join("moveit_resources_panda_description", "urdf", "panda.urdf").to_str()
        ),
        read_file(
            share.join("moveit_resources_panda_moveit_config", "config", "panda.srdf").to_str()
        )
    )
}

fn test_groups_match_moveit() -> void {
    let g = _golden()
    let model = _raw_panda()
    assert_eq(model.root_frame, g["model_frame"])
    assert_eq(model.joints[0].name, g["root_joint"])
    for (name, want) in g["groups"].items() {
        let group = model.group(name)
        assert_eq(group.joints, want["joints"], name)
        assert_eq(group.active_joints, want["active"], name)
        assert_eq(group.links, want["links"], name)
        assert_eq(group.end_effector_tip(), want["eef"], name)
        let bounds: list[any] = want["bounds"]
        for (i, v) in group.variable_names.enumerate() {
            let b = model.variable_bounds[model.variable_index[v]]
            assert_eq(
                [b.min_position, b.max_position, b.max_velocity],
                bounds[i].map(|x| float(x)),
                v
            )
        }
    }
    assert_eq(model.disabled_collisions.len(), 34)
    assert_eq(model.group("panda_arm").states["ready"]["panda_joint4"], -2.356)
}

fn test_link_transforms_match_moveit() -> void {
    let model = _raw_panda()
    let arm = model.group("panda_arm")
    let finger = model.variable_index["panda_finger_joint1"]
    for sample in _golden()["fk"] {
        var vars = model.default_positions()
        for (i, v) in arm.variable_indices.enumerate() { vars[v] = float(sample["q"][i]) }
        vars[finger] = float(sample["finger"])
        let t = model.link_transforms(vars)
        for (link, frame) in sample["frames"].items() {
            let base = 12 * model.link_index[link]
            for r in 0..3 {
                for c in 0..4 {
                    assert_near(t[base + 4 * r + c], float(frame[r][c]), 1e-9, f"{link} [{r}][{c}]")
                }
            }
        }
    }
}

fn test_panda_model_applies_joint_limits() -> void {
    let model = panda_model()
    let b = model.variable_bounds[model.variable_index["panda_joint2"]]
    assert_eq(
        (b.max_velocity, b.acceleration_bounded, b.max_acceleration, b.max_jerk),
        (2.175, true, 1.875, 300.0)
    )
    assert_true(
        model.resolve_uri("package://moveit_resources_panda_description/meshes/collision/link1.stl").ends_with(
            "collision/link1.stl"
        )
    )
}
