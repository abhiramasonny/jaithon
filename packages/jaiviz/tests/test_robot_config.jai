#: RobotModel from a small URDF with joint states through robot_state_publisher (link pixels before and
#: after a joint moves), `.rviz` and `.jaiviz.yaml` configs, panel clicks, and a recorded contact sheet.
from jairos.urdf.state_publisher import RobotStatePublisher
from std.gui import Event
from std.gui.input import Key
from std.io import Path, read_file
from std.os import pid, temp_dir
from std.render import probe
from std.test import assert_eq, assert_true
from jaiviz.config import load_config, parse_rviz
from jaiviz.testing import Rig, dominant, gpu, is_background

fn _here() -> str { return Path(__prim__.function_source(_here)[0]).parent().text }

fn test_robot_model_follows_joint_states() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display("RobotModel")
    rig.static_tf("map", "base_link", 0.0, 0.0, 0.0)
    let rsp = RobotStatePublisher(
        read_file(f"{_here()}/fixtures/arm.urdf"),
        "robot_state_publisher",
        rig.ctx,
        "",
        false
    )
    rig.app.executor.add_node(rsp)
    rig.app.view.distance = 4.0
    rig.app.view.focal = [0.0, 0.0, 0.6]
    rig.app.view.yaw = -1.5707963
    rig.app.view.pitch = 0.0
    rsp.publish_positions({"shoulder": 0.0, "elbow": 0.0}, 0)
    rig.render(3)
    assert_true(
        dominant(rig.rgb_at(0.0, 0.0, 0.6), 0, 30),
        f"orange upper arm: {rig.rgb_at(0.0, 0.0, 0.6)}"
    )
    assert_true(
        dominant(rig.rgb_at(0.3, 0.0, 1.0), 2, 30),
        f"blue forearm along +x: {rig.rgb_at(0.3, 0.0, 1.0)}"
    )
    rsp.publish_positions({"shoulder": 0.0, "elbow": -1.5707963}, 0)
    rig.render(3)
    assert_true(
        dominant(rig.rgb_at(0.0, 0.0, 1.3), 2, 30),
        f"elbow up: the forearm is vertical: {rig.rgb_at(0.0, 0.0, 1.3)}"
    )
    assert_true(is_background(rig.rgb_at(0.35, 0.0, 1.0)), "nothing where the forearm was")
    let d: any = rig.app.display("RobotModel")
    assert_eq(d.parts.len(), 4)
    assert_eq(d.level(), 0, f"{d.status_lines()}")
    rig.close()
}

fn test_rviz_files_map_onto_displays() -> void {
    let cfg = load_config(f"{_here()}/fixtures/gpu_lidar_bridge.rviz")
    assert_eq(cfg.fixed_frame, "model_with_lidar/link/gpu_lidar")
    assert_eq([d["kind"] for d in cfg.displays], ["Grid", "LaserScan", "PointCloud2"])
    assert_eq(cfg.displays[1]["props"]["topic"], "/lidar")
    assert_eq(cfg.displays[1]["props"]["reliability"], "reliable")
    assert_eq(cfg.displays[2]["props"]["max_intensity"], 4096.0)
    assert_eq(cfg.tools["2D Goal Pose"], "/move_base_simple/goal")
    assert_true(cfg.view["distance"] > 15.7 and cfg.view["distance"] < 15.8)
    let d = load_config(f"{_here()}/fixtures/default.rviz")
    assert_eq(d.fixed_frame, "map")
    assert_eq(d.background, [48, 48, 48])
    let odd = parse_rviz(
        "Visualization Manager:\n  Displays:\n    - Class: rviz_default_plugins/DepthCloud\n      Name: Depth\n    - Class: rviz_common/Group\n      Displays:\n        - Class: rviz_default_plugins/Wrench\n          Name: W\n          Topic:\n            Value: /ft\n            Depth: 3\n"
    )
    assert_eq(odd.skipped, ["Depth (rviz_default_plugins/DepthCloud)"])
    assert_eq(odd.displays[0]["kind"], "WrenchStamped")
    assert_eq(odd.displays[0]["props"]["depth"], 3)
}

fn test_config_round_trip_and_panel_clicks() -> void {
    if not gpu() { return }
    let rig = Rig(640, 480)
    let skipped = rig.app.load(f"{_here()}/fixtures/joint_states.rviz")
    assert_eq(skipped, [])
    let kinds = [d.kind for d in rig.app.displays]
    assert_true(kinds.contains("RobotModel") and kinds.contains("TF"), f"{kinds}")
    let path = f"{temp_dir()}/jaiviz_cfg_{pid()}.jaiviz.yaml"
    rig.app.save(path)
    let back = load_config(path)
    assert_eq([d["kind"] for d in back.displays], kinds)
    assert_eq(back.fixed_frame, rig.app.fixed_frame())
    rig.app.show_panels = true
    rig.render(1)
    let n = rig.app.displays.len()
    rig.app.panels.act(rig.app, "add")
    rig.app.panels.act(rig.app, "addkind:Axes")
    assert_eq(rig.app.displays.len(), n + 1)
    rig.app.frame(
        [Event.MouseDown(0, 12, 28 + 30 + 4), Event.MouseUp(0, 12, 28 + 30 + 4)],
        wait: true
    )
    assert_true(not rig.app.displays[0].enabled, "clicking the first checkbox disables the display")
    rig.app.panels.act(rig.app, f"select:{n}")
    rig.app.panels.act(rig.app, "prop:length")
    rig.app.panels.text(rig.app, "")
    rig.app.panels.buffer = "2.5"
    rig.app.panels.key(rig.app, Key.Return)
    assert_eq(rig.app.displays[n].props["length"], 2.5)
    rig.app.panels.act(rig.app, "remove")
    assert_eq(rig.app.displays.len(), n)
    rig.close()
}

fn test_recording_writes_video_and_contact_sheet() -> void {
    if not gpu() { return }
    let rig = Rig(320, 240)
    rig.app.add_display("Grid")
    rig.app.add_display("Axes")
    let dir = f"{temp_dir()}/jaiviz_rec_{pid()}"
    Path(dir).mkdir(parents: true, exist_ok: true)
    let n = rig.app.record(1.0, 10.0, f"{dir}/rec.mp4", f"{dir}/last.png", null, f"{dir}/sheet.png")
    assert_eq(n, 10)
    let info = probe(f"{dir}/rec.mp4")
    assert_eq(info.width, 320)
    assert_true(Path(f"{dir}/sheet.png").exists() and Path(f"{dir}/last.png").exists())
    rig.close()
}
