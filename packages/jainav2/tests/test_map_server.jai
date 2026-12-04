#: map_server, map_saver and costmap_filter_info_server as lifecycle nodes: topics, services, QoS and the CLI.
from jairos import Context, Node, SingleThreadedExecutor, Future
from jairos.testing import claim_test_domain
from jairos.msg.nav_msgs import OccupancyGrid, GetMap
from jainav2.msg.nav2_msgs import LoadMap, SaveMap, CostmapFilterInfo
from jainav2.map_server.nodes import MapServer, MapSaver, CostmapFilterInfoServer, map_qos, map_saver_cli
from jainav2.map_server.nodes import parse_map_saver_arguments
from jainav2.map_server.map_io import load_map_from_yaml, MapMode
from std.os import temp_dir
from std.io import Path
from std.test import assert_eq, assert_true, assert_false

let _MAP = "packages/jainav2/share/nav2_bringup/maps/tb3_sandbox.yaml"

let DOMAIN: int = claim_test_domain()

fn _spin_until(ex: SingleThreadedExecutor, f: Future, limit: float = 30.0) -> void {
    ex.spin_until_future_complete(f, limit)
    assert_true(f.done(), "future did not complete")
}

fn test_map_server_publishes_and_serves() -> void {
    let ctx = Context(args: [], domain_id: DOMAIN)
    let ms = MapServer(context: ctx, parameter_overrides: {"yaml_filename": _MAP})
    let probe = Node("probe", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(ms)
    ex.add_node(probe)
    assert_eq(ms.configure().id, 2)
    assert_eq(ms.activate().id, 3)
    var got: list[OccupancyGrid] = []
    probe.subscribe(OccupancyGrid, "map", |m| got.push(m), qos: map_qos())
    let deadline = Future()
    probe.create_wall_timer(0.3, || if not deadline.done() { deadline.set_result(true) })
    _spin_until(ex, deadline)
    assert_eq(got.len(), 1)
    assert_eq(got[0].info.width, 384)
    assert_eq(got[0].header.frame_id, "map")
    let gm = probe.client(GetMap, "map_server/map")
    let r1 = gm.call_async(GetMap.Request())
    _spin_until(ex, r1)
    assert_eq(r1.result().map.info.height, 384)
    let lm = probe.client(LoadMap, "map_server/load_map")
    let r2 = lm.call_async(
        LoadMap.Request(map_url: "packages/jainav2/share/nav2_bringup/maps/depot.yaml")
    )
    _spin_until(ex, r2)
    assert_eq(r2.result().result, LoadMap.Response.RESULT_SUCCESS)
    assert_eq(r2.result().map.info.width, 604)
    let r3 = lm.call_async(LoadMap.Request(map_url: "nope.yaml"))
    _spin_until(ex, r3)
    assert_eq(r3.result().result, LoadMap.Response.RESULT_INVALID_MAP_METADATA)
    let r4 = lm.call_async(LoadMap.Request(map_url: ""))
    _spin_until(ex, r4)
    assert_eq(r4.result().result, LoadMap.Response.RESULT_MAP_DOES_NOT_EXIST)
    assert_eq(ms.deactivate().id, 2)
    let r5 = lm.call_async(LoadMap.Request(map_url: _MAP))
    _spin_until(ex, r5)
    assert_eq(r5.result().result, LoadMap.Response.RESULT_UNDEFINED_FAILURE)
    assert_eq(ms.cleanup().id, 1)
    ctx.shutdown()
}

fn test_map_saver_service_and_cli() -> void {
    let ctx = Context(args: [], domain_id: DOMAIN)
    let ms = MapServer(context: ctx, parameter_overrides: {"yaml_filename": _MAP})
    let saver = MapSaver(context: ctx)
    let probe = Node("probe", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(ms)
    ex.add_node(saver)
    ex.add_node(probe)
    ms.configure()
    ms.activate()
    saver.configure()
    saver.activate()
    let dir = temp_dir()
    let c = probe.client(SaveMap, "map_saver/save_map")
    let r = c.call_async(
        SaveMap.Request(map_topic: "map", map_url: f"{dir}/saved_tb3", map_mode: "bogus")
    )
    _spin_until(ex, r)
    assert_true(r.result().result)
    let (status, grid) = load_map_from_yaml(f"{dir}/saved_tb3.yaml")
    assert_eq(status, 0)
    let g = grid ?? (throw ValueError("grid"))
    assert_eq(g.data, ms.msg.data)
    let r2 = c.call_async(SaveMap.Request(map_topic: "no_such_map", map_url: f"{dir}/never"))
    _spin_until(ex, r2)
    assert_false(r2.result().result)
    assert_false(Path(f"{dir}/never.yaml").exists())
    ctx.shutdown()
}

fn test_map_saver_cli_arguments() -> void {
    let (s1, t1, p1) = parse_map_saver_arguments(
        [
            "-t",
            "grid",
            "-f",
            "out",
            "--occ",
            "0.7",
            "--free",
            "0.2",
            "--fmt",
            "png",
            "--mode",
            "scale",
            "--ros-args",
            "-r",
            "x:=y",
        ]
    )
    assert_eq(s1, "valid")
    assert_eq(t1, "grid")
    assert_eq(p1.map_file_name, "out")
    assert_eq(p1.occupied_thresh, 0.7)
    assert_eq(p1.free_thresh, 0.2)
    assert_eq(p1.image_format, "png")
    assert_true(p1.mode == MapMode.Scale)
    let (s2, _t2, _p2) = parse_map_saver_arguments(["-f"])
    assert_eq(s2, "invalid")
    let (s3, _t3, _p3) = parse_map_saver_arguments(["--bogus", "1"])
    assert_eq(s3, "invalid")
    let (s4, _t4, p4) = parse_map_saver_arguments(["--mode", "weird"])
    assert_eq(s4, "valid")
    assert_true(p4.mode == MapMode.Trinary)
}

fn test_costmap_filter_info_server() -> void {
    let ctx = Context(args: [], domain_id: DOMAIN)
    let s = CostmapFilterInfoServer(
        context: ctx,
        parameter_overrides: {"type": 1, "mask_topic": "speed_mask", "base": 100.0, "multiplier": -1.0}
    )
    let probe = Node("probe", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(s)
    ex.add_node(probe)
    s.configure()
    s.activate()
    var got: list[CostmapFilterInfo] = []
    probe.subscribe(CostmapFilterInfo, "costmap_filter_info", |m| got.push(m), qos: map_qos())
    let deadline = Future()
    probe.create_wall_timer(0.2, || if not deadline.done() { deadline.set_result(true) })
    _spin_until(ex, deadline)
    assert_eq(got.len(), 1)
    assert_eq(got[0].type_, 1)
    assert_eq(got[0].filter_mask_topic, "speed_mask")
    assert_eq(got[0].base, 100.0)
    assert_eq(got[0].multiplier, -1.0)
    ctx.shutdown()
}
