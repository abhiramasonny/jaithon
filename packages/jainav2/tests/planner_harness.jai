#: Runs the planner oracle scenarios (tests/golden/planners) on jainav2's planners the way
#: tools/oracle/planners/harness.cpp runs Nav2's, and compares every returned path pose.
from std.io import read_file
from std.json import parse
from std.math import sin, cos
from std.time import monotonic_ns
from jairos import Context
from jairos.yaml import parse_yaml
from jairos.msg.geometry_msgs import PoseStamped, TransformStamped
from jainav2.costmap.costmap_2d_ros import Costmap2DROS
from jainav2.costmap.static_layer import StaticLayer
from jainav2.map_server.map_io import load_map_from_yaml
from jainav2.planners.registry import create_planner
from jainav2.util.lifecycle_node import Nav2LifecycleNode
from .costmap_harness import read_golden

pub let GOLDEN: str = "packages/jainav2/tests/golden/planners"

fn _path(p: str) -> str {
    return if p.starts_with("/w/") { "packages/jainav2/" + p[3:] } else { p }
}

fn _num(x: any) -> float { return if x is str { x.to_float() ?? 0.0 } else { float(x) } }

fn _pose(q: list[any]) -> PoseStamped {
    let p = PoseStamped()
    p.header.frame_id = "map"
    p.pose.position.x = _num(q[0])
    p.pose.position.y = _num(q[1])
    let half = _num(q[2]) * 0.5
    p.pose.orientation.z = sin(half)
    p.pose.orientation.w = cos(half)
    return p
}

#: The outcome of one scenario: mismatch messages and (ours_us, nav2_us) per query.
pub class PlannerRun {
    pub var problems: list[str]
    pub var ours_us: list[float]
    pub var nav2_us: list[float]

    pub fn init(self) {
        self.problems = []
        self.ours_us = []
        self.nav2_us = []
    }
}

pub fn run_scenario(name: str, tolerance: float = 0.0) -> PlannerRun {
    let sc: dict[str, any] = parse_yaml(read_file(f"{GOLDEN}/scenarios/{name}.yaml"))
    var golden: list[dict[str, any]] = []
    for line in read_golden(f"{GOLDEN}/{name}.jsonl.z").split("\n") {
        if line.strip() != "" { golden.push(parse(line)) }
    }
    let ctx = Context(args: [])
    let cm = Costmap2DROS("costmap", "/", context: ctx, parameter_overrides: sc["costmap"])
    cm.configure()
    let lc = cm.get_layered_costmap()
    let (_st, g) = load_map_from_yaml(_path(sc["map"]))
    let grid = g ?? (throw ValueError("map"))
    grid.header.frame_id = "map"
    let t = TransformStamped()
    t.header.frame_id = "map"
    t.child_frame_id = "base_link"
    t.transform.rotation.w = 1.0
    cm.tf_buffer.set_transform(t, "harness", true)
    for layer in lc.plugins {
        if layer is StaticLayer { layer.incoming_map(grid) }
    }
    let r: list[any] = sc["robot"]
    lc.update_map(_num(r[0]), _num(r[1]), _num(r[2]))
    let pparams: dict[str, any] = sc["planner"]
    let node = Nav2LifecycleNode("planner_server", context: ctx, parameter_overrides: pparams)
    let pname: str = sc["name"]
    let planner = create_planner(sc["type"])
    planner.configure(node, pname, cm.tf_buffer, cm)
    planner.activate()
    let out = PlannerRun()
    for (k, q) in sc["queries"].enumerate() {
        let gl = golden[k]
        var status = "ok"
        var poses: list[PoseStamped] = []
        let t0 = monotonic_ns()
        try {
            poses = planner.create_plan(_pose(q[0]), _pose(q[1]), null).poses
        } catch e: Error {
            status = e.message
        }
        out.ours_us.push(float(monotonic_ns() - t0) / 1000.0)
        out.nav2_us.push(_num(gl["us"]))
        if status != gl["status"] {
            out.problems.push(f"{name} query {k}: status '{status}' vs nav2 '{gl["status"]}'")
            continue
        }
        let want: list[list[float]] = gl["poses"]
        if poses.len() != want.len() {
            out.problems.push(f"{name} query {k}: {poses.len()} poses vs nav2 {want.len()}")
            continue
        }
        for i in 0..want.len() {
            let p = poses[i].pose
            let w = want[i]
            let dp = max(abs(p.position.x - w[0]), abs(p.position.y - w[1]))
            let dq = max(abs(p.orientation.z - w[2]), abs(p.orientation.w - w[3]))
            if dp > tolerance or dq > max(tolerance, 1e-15) {
                out.problems.push(
                    f"{name} query {k} pose {i}: ({p.position.x}, {p.position.y}, {p.orientation.z}, {p.orientation.w}) vs nav2 {w}"
                )
                break
            }
        }
    }
    planner.deactivate()
    planner.cleanup()
    node.destroy_node()
    cm.destroy_node()
    ctx.shutdown()
    return out
}
