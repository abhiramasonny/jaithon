#: planner_server end to end: map_server feeds the global costmap over /map, ComputePathToPose and
#: ComputePathThroughPoses go through the action interface, paths equal the NavFn goldens, error codes as Nav2.
from std.io import read_file
from std.json import parse
from std.math import sin, cos
from jairos import Context, Node, SingleThreadedExecutor, ActionClient, Future
from jairos.testing import claim_test_domain
from jairos.yaml import parse_yaml
from jairos.msg.geometry_msgs import PoseStamped, TransformStamped
from jainav2.msg.nav2_msgs import ComputePathToPose, ComputePathThroughPoses
from jainav2.map_server.nodes import MapServer
from jainav2.planners.planner_server import PlannerServer
from .costmap_harness import read_golden
from std.test import assert_eq, assert_true

let _G = "packages/jainav2/tests/golden/planners"

let DOMAIN: int = claim_test_domain()

fn _pose(q: list[any]) -> PoseStamped {
    let p = PoseStamped()
    p.header.frame_id = "map"
    p.pose.position.x = float(q[0])
    p.pose.position.y = float(q[1])
    p.pose.orientation.z = sin(float(q[2]) * 0.5)
    p.pose.orientation.w = cos(float(q[2]) * 0.5)
    return p
}

fn _wait(ex: SingleThreadedExecutor, f: Future, limit: float = 30.0) -> void {
    ex.spin_until_future_complete(f, limit)
    assert_true(f.done(), "future did not complete")
}

fn test_planner_server_matches_navfn_goldens() -> void {
    let sc: dict[str, any] = parse_yaml(read_file(f"{_G}/scenarios/navfn_tb3_sandbox.yaml"))
    var golden: list[dict[str, any]] = []
    for line in read_golden(f"{_G}/navfn_tb3_sandbox.jsonl.z").split("\n") {
        if line.strip() != "" { golden.push(parse(line)) }
    }
    let ctx = Context(args: [], domain_id: DOMAIN)
    var cm: dict[str, any] = sc["costmap"]
    cm = cm.copy()
    cm["update_frequency"] = 20.0
    let ms = MapServer(
        context: ctx,
        parameter_overrides: {"yaml_filename": "packages/jainav2/share/nav2_bringup/maps/tb3_sandbox.yaml"}
    )
    let ps = PlannerServer(context: ctx, parameter_overrides: sc["planner"], costmap_overrides: cm)
    let probe = Node("probe", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(ms)
    for n in ps.nodes() { ex.add_node(n) }
    ex.add_node(probe)
    let t = TransformStamped()
    t.header.frame_id = "map"
    t.child_frame_id = "base_link"
    t.transform.translation.x = -2.0
    t.transform.translation.y = -0.5
    t.transform.rotation.w = 1.0
    ms.configure()
    ms.activate()
    assert_eq(ps.configure().id, 2)
    ps.costmap_ros.tf_buffer.set_transform(t, "test", true)
    assert_eq(ps.activate().id, 3)
    let settled = Future()
    probe.create_wall_timer(0.5, || if not settled.done() { settled.set_result(true) })
    _wait(ex, settled)
    let client = ActionClient(probe, ComputePathToPose, "compute_path_to_pose")
    let queries: list[any] = sc["queries"]
    for k in [0, 3, 7] {
        let goal = ComputePathToPose.Goal(
            goal: _pose(queries[k][1]),
            start: _pose(queries[k][0]),
            planner_id: "GridBased",
            use_start: true
        )
        let h = client.send_goal(goal)
        assert_true(h.accepted)
        let r = h.get_result_async()
        _wait(ex, r)
        let res = r.result().result
        let want: list[list[float]] = golden[k]["poses"]
        assert_eq(res.path.poses.len(), want.len(), f"query {k}")
        for i in 0..want.len() {
            assert_eq(res.path.poses[i].pose.position.x, want[i][0])
            assert_eq(res.path.poses[i].pose.position.y, want[i][1])
        }
        assert_eq(res.error_code, 0)
    }
    let bad = client.send_goal(
        ComputePathToPose.Goal(goal: _pose([30.0, 1.0, 0.0]), planner_id: "GridBased")
    )
    let rb = bad.get_result_async()
    _wait(ex, rb)
    assert_eq(rb.result().result.error_code, ComputePathToPose.Result.GOAL_OUTSIDE_MAP)
    let wrong = client.send_goal(
        ComputePathToPose.Goal(goal: _pose(queries[0][1]), planner_id: "Nope")
    )
    let rw = wrong.get_result_async()
    _wait(ex, rw)
    assert_eq(rw.result().result.error_code, ComputePathToPose.Result.INVALID_PLANNER)
    let thru = ActionClient(probe, ComputePathThroughPoses, "compute_path_through_poses")
    let tg = ComputePathThroughPoses.Goal(
        goals: [_pose(queries[1][1]), _pose(queries[2][1])],
        start: _pose(queries[1][0]),
        use_start: true
    )
    let th = thru.send_goal(tg)
    let rt = th.get_result_async()
    _wait(ex, rt)
    assert_eq(rt.result().result.error_code, 0)
    let first: list[list[float]] = golden[1]["poses"]
    assert_true(rt.result().result.path.poses.len() > first.len())
    assert_eq(
        rt.result().result.path.poses[first.len() - 1].pose.position.x,
        first[first.len() - 1][0]
    )
    let empty = thru.send_goal(ComputePathThroughPoses.Goal(goals: []))
    let re = empty.get_result_async()
    _wait(ex, re)
    assert_eq(re.result().result.error_code, ComputePathThroughPoses.Result.NO_VIAPOINTS_GIVEN)
    ps.deactivate()
    ps.cleanup()
    ctx.shutdown()
}
