#: Controller manager jitter at 1 kHz in a real-time isolate: 6-joint mock arm, joint_state_broadcaster and a
#: trajectory controller; tick lateness and cycle cost. Run: ./jaithon run packages/jairos/bench/bench_control.jai [-- --seconds 10 --rate 1000]
import jairos as ros
from jairos import Context, Node, SingleThreadedExecutor, Parameter
from jairos.control import ControllerManager
from jairos.control.testing import arm_urdf
from jairos.msg.trajectory_msgs import JointTrajectory, JointTrajectoryPoint
from jairos.msg.builtin_interfaces import Duration
from std.isolate import spawn_with, Priority, Cores, is_main
from std.math import sin
from std.os import argv
import std.gc as gc

fn _arg(name: str, fallback: float) -> float {
    let a = argv()
    var at = -1
    for (i, x) in a.enumerate() {
        if x == name and at < 0 { at = i }
    }
    return if at >= 0 and at + 1 < a.len() { a[at + 1].to_float() ?? fallback } else { fallback }
}

fn _trajectory(seconds: int) -> JointTrajectory {
    let t = JointTrajectory()
    t.joint_names = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
    var pts: list[JointTrajectoryPoint] = []
    for k in 1..seconds * 10 + 1 {
        let s = float(k) * 0.1
        var pos: list[float] = []
        var vel: list[float] = []
        for j in 0..6 {
            pos.push(0.5 * sin(s + float(j)))
            vel.push(if k == seconds * 10 { 0.0 } else { 0.5 * sin(s + float(j) + 1.5707963) })
        }
        let ns = k * 100_000_000
        pts.push(
            JointTrajectoryPoint(
                positions: pos,
                velocities: vel,
                time_from_start: Duration(ns // 1_000_000_000, ns % 1_000_000_000)
            )
        )
    }
    t.points = pts
    return t
}

#: Runs in the real-time isolate: builds everything, warms up, then records `cycles` ticks.
pub fn control_loop(rate: int, cycles: int, budget_us: int) -> list[list[int]] {
    let ctx = Context(args: [], host: false)
    ros.init(context: ctx)
    let cm = ControllerManager(
        arm_urdf(
            6,
            command: ["position"],
            state: ["position", "velocity"],
            hardware: {"calculate_dynamics": "true"}
        ),
        context: ctx,
        parameter_overrides: {"update_rate": rate, "gc_pause_budget_us": budget_us},
        timer: false
    )
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(cm)
    let jsb = cm.load_controller(
        "joint_state_broadcaster",
        "joint_state_broadcaster/JointStateBroadcaster"
    )
    let jtc: any = cm.load_controller(
        "arm_controller",
        "joint_trajectory_controller/JointTrajectoryController"
    )
    let n = jtc.get_node()
    n.set_parameters(
        [
            Parameter("joints", ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]),
            Parameter("command_interfaces", ["position"]),
            Parameter("state_interfaces", ["position", "velocity"]),
        ]
    )
    if not cm.spawn(["joint_state_broadcaster", "arm_controller"]) {
        throw RuntimeError("spawn failed")
    }
    let probe = Node("probe", context: ctx, enable_rosout: false)
    ex.add_node(probe)
    probe.publisher(JointTrajectory, "/arm_controller/joint_trajectory").publish(
        _trajectory(cycles // rate + 5)
    )
    ex.spin_some()
    cm.run_realtime(ex, rate)
    gc.reset_stats()
    var late: list[int] = []
    var cost: list[int] = []
    cm.stats.max_late_ns = 0
    cm.stats.max_cycle_ns = 0
    var starts: list[int] = []
    cm.run_realtime(ex, cycles, late, cost, starts)
    let g = gc.stats()
    let following = if jtc.is_holding() { 0 } else { 1 }
    ctx.shutdown()
    var deviation: list[int] = []
    let period = 1_000_000_000 // rate
    for i in 1..starts.len() {
        let d = starts[i] - starts[i - 1] - period
        deviation.push(if d < 0 { -d } else { d })
    }
    return [late, cost, [g.collections, int(g.max_pause_us), following, cm.stats.missed], deviation]
}

fn _pct(sorted_ns: list[int], p: float) -> float {
    let i = min(sorted_ns.len() - 1, int(p * float(sorted_ns.len())))
    return float(sorted_ns[i]) / 1000.0
}

if is_main() {
    let seconds = _arg("--seconds", 10.0)
    let rate = int(_arg("--rate", 1000.0))
    let budget = int(_arg("--budget", 200.0))
    let cycles = int(seconds * float(rate))
    let iso = spawn_with(
        control_loop,
        [rate, cycles, budget],
        name: "control",
        priority: Priority.REALTIME,
        cores: Cores.PERFORMANCE
    )
    let r: list[list[int]] = iso.join()
    let late = sorted(r[0])
    let cost = sorted(r[1])
    let dev = sorted(r[3])
    print(
        f"controller manager at {rate} Hz, 6 joints, joint_state_broadcaster + joint_trajectory_controller, {cycles} cycles, gc budget {budget} us"
    )
    print("| metric | p50 us | p99 us | p99.9 us | max us |")
    print("|---|---|---|---|---|")
    print(
        f"| tick lateness | {_pct(late, 0.5):.1f} | {_pct(late, 0.99):.1f} | {_pct(late, 0.999):.1f} | {float(late[late.len() - 1]) / 1000.0:.1f} |"
    )
    print(
        f"| tick period error | {_pct(dev, 0.5):.1f} | {_pct(dev, 0.99):.1f} | {_pct(dev, 0.999):.1f} | {float(dev[dev.len() - 1]) / 1000.0:.1f} |"
    )
    print(
        f"| cycle (read+update+write) | {_pct(cost, 0.5):.1f} | {_pct(cost, 0.99):.1f} | {_pct(cost, 0.999):.1f} | {float(cost[cost.len() - 1]) / 1000.0:.1f} |"
    )
    print(
        f"gc collections {r[2][0]}, max pause {r[2][1]} us, trajectory still running {r[2][2] == 1}, missed ticks {r[2][3]}"
    )
}
