#: The gz-sim layer: SDF world to entities, plugin keys, server stepping and world control, and DiffDrive against
#: odometry and ground-truth poses recorded from real Gazebo Harmonic on the same world and command.
from std.io import read_file
from std.json import parse as parse_json
from std.math import fabs
from std.test import assert_eq, assert_true, assert_near
from jaizebo.gz.server import SimServer
from jaizebo.gz.system import plugin_key, plugin_class
from jaizebo.gz.gzbus import GzNode, resolve_topic
from jaizebo.gz.gzmsgs import GzMsg
from jaizebo.gz.gzmath import valid_topic
from jaizebo.gz.sys_physics import world_pose

let _WORLD = "packages/jaizebo/tests/golden/gz/worlds/diff_drive.sdf"
let _ODOM = "packages/jaizebo/tests/golden/gz/diff_drive_odom_gz.json"

fn test_plugin_keys() {
    assert_eq(plugin_key("gz-sim-diff-drive-system"), "diff-drive")
    assert_eq(plugin_key("libgz-sim8-diff-drive-system.dylib"), "diff-drive")
    assert_eq(plugin_key("ignition-gazebo-diff-drive-system"), "diff-drive")
    assert_eq(
        plugin_key("libignition-gazebo6-joint-state-publisher-system.so"),
        "joint-state-publisher"
    )
    assert_eq(plugin_key("gz-sim-linearbatteryplugin-system"), "linearbatteryplugin")
    assert_eq(plugin_class("gz::sim::systems::DiffDrive"), "DiffDrive")
}

fn test_topic_names() {
    assert_eq(resolve_topic("/world/w", "stats"), "/world/w/stats")
    assert_eq(resolve_topic("/world/w", "/clock"), "/clock")
    assert_eq(resolve_topic("", "a//b/"), "/a/b")
    assert_eq(resolve_topic("", "bad topic"), "")
    assert_eq(valid_topic("/model/my robot/cmd_vel"), "/model/my_robot/cmd_vel")
    assert_eq(valid_topic("/a//b@c~d:=e"), "/a/bcde")
}

fn test_world_entities() {
    let s = SimServer(_WORLD)
    let ecm = s.ecm
    assert_eq(s.world_name, "diff_drive")
    assert_eq(ecm.each(["Model"]).len(), 3)
    let blue = ecm.by_scoped_name("vehicle_blue")
    assert_true(blue != 0)
    assert_eq(ecm.children_with(blue, "Link").len(), 4)
    assert_eq(ecm.children_with(blue, "Joint").len(), 3)
    assert_eq(ecm.scoped_name(ecm.by_scoped_name("vehicle_blue::chassis")), "vehicle_blue::chassis")
    let p = world_pose(ecm, blue)
    assert_near(p.origin.y, 2.0, 1e-12)
    assert_near(p.origin.z, 0.325, 1e-12)
    assert_true(s.system("physics") is not null)
    assert_true(s.system("diff-drive") is not null)
    assert_eq(s.bus.topic_list().contains("/world/diff_drive/stats"), true)
    assert_eq(s.bus.service_list().contains("/world/diff_drive/control"), true)
}

fn test_world_control_multi_step_and_pause() {
    let s = SimServer(_WORLD)
    let n = GzNode(s.bus)
    let rep = n.request(
        "/world/diff_drive/control",
        GzMsg("gz.msgs.WorldControl", {"pause": true, "multi_step": 25}),
        "gz.msgs.Boolean"
    )
    assert_true(rep is not null)
    for _i in 0..60 { s.step_once() }
    assert_eq(s.info.iterations, 25)
    assert_true(s.paused())
    let _r = n.request(
        "/world/diff_drive/control",
        GzMsg("gz.msgs.WorldControl", {"reset": {"all": true}}),
        "gz.msgs.Boolean"
    )
    s.step_once()
    assert_eq(s.info.iterations, 0)
}

fn test_diff_drive_matches_gazebo() {
    let golden: list[any] = parse_json(read_file(_ODOM))["topics"]["/model/vehicle_blue/odometry"]
    let s = SimServer(_WORLD)
    let n = GzNode(s.bus)
    let got: list[GzMsg] = []
    let _ok = n.subscribe("/model/vehicle_blue/odometry", |m| got.push(m))
    let p = n.advertise("/model/vehicle_blue/cmd_vel", "gz.msgs.Twist") ?? (throw RuntimeError("advertise"))
    let _p = p.publish(GzMsg("gz.msgs.Twist", {"linear": {"x": 1.0}, "angular": {"z": 0.5}}))
    s.step(5000)
    assert_eq(got.len(), golden.len())
    var worst = 0.0
    for (k, g) in golden.enumerate() {
        let m = got[k]
        let pos = m["pose"]["position"]
        let gp = g["pose"]["position"]
        worst = max(worst, fabs(pos["x"] - (gp.get("x") ?? 0.0)))
        worst = max(worst, fabs(pos["y"] - (gp.get("y") ?? 0.0)))
        worst = max(
            worst,
            fabs(m["pose"]["orientation"]["z"] - (g["pose"]["orientation"].get("z") ?? 0.0))
        )
        worst = max(worst, fabs(m["twist"]["linear"]["x"] - (g["twist"]["linear"].get("x") ?? 0.0)))
        assert_eq(str(m["header"]["stamp"]["sec"]), str(g["header"]["stamp"].get("sec") ?? "0"))
    }
    assert_true(worst < 1e-4, f"odometry differs from Gazebo by {worst}")
}

fn test_ground_truth_pose_against_gazebo() {
    let golden: list[any] = parse_json(
        read_file(
            "packages/jaizebo/tests/golden/gz/diff_drive_pose_gz.json"
        )
    )
    let s = SimServer(_WORLD)
    let n = GzNode(s.bus)
    let p = n.advertise("/model/vehicle_blue/cmd_vel", "gz.msgs.Twist") ?? (throw RuntimeError("advertise"))
    let _p = p.publish(GzMsg("gz.msgs.Twist", {"linear": {"x": 1.0}, "angular": {"z": 0.5}}))
    var worst_xy = 0.0
    var worst_z = 0.0
    var worst_q = 0.0
    for g in golden {
        let ns: int = g["ns"]
        while s.info.sim_ns < ns { s.step(1) }
        let w = world_pose(s.ecm, s.ecm.by_scoped_name(g["name"]))
        let gp: list[float] = g["p"]
        let gq: list[float] = g["q"]
        worst_xy = max(worst_xy, max(fabs(w.origin.x - gp[0]), fabs(w.origin.y - gp[1])))
        worst_z = max(worst_z, fabs(w.origin.z - gp[2]))
        let dot = fabs(
            w.rotation.w * gq[0] +
                w.rotation.x * gq[1] +
                w.rotation.y * gq[2] +
                w.rotation.z * gq[3]
        )
        worst_q = max(worst_q, 1.0 - dot)
    }
    let why = f"ground truth vs Gazebo: xy {worst_xy} z {worst_z} 1-|q.q| {worst_q}"
    assert_true(worst_xy < 0.15 and worst_z < 2e-3 and worst_q < 5e-4, why)
}
