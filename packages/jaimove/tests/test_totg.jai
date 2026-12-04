#: TOTG against MoveIt 2's TimeOptimalTrajectoryGeneration on the Panda arm: the same samples (time, position,
#: velocity, acceleration) for straight and blended paths at several scaling factors. MoveIt reads velocity at the
#: end of the 1 ms integration step holding a sample, so a sample on a step boundary may land one step over.
#: Ruckig smoothing is bounded instead: never faster than MoveIt's, within 1 ms, and exact on analytic cases.
from std.io import Path, read_file
from std.json import parse
from std.time import monotonic_ns
from jaimove import panda_model, RobotState, RobotTrajectory
from jaimove.totg import time_optimal
from jaimove.ruckig import min_time
from std.test import assert_eq, assert_true

fn _golden() -> dict[str, any] {
    let here = Path(__prim__.function_source(_golden)[0]).parent()
    return parse(read_file(here.join("golden", "moveit_traj.json").to_str()))
}

fn _floats(v: list[any]) -> list[float] { return v.map(|x| float(x)) }

fn test_totg_matches_moveit() -> void {
    let g = _golden()
    let model = panda_model()
    let arm = model.group("panda_arm")
    var worst = 0.0
    var flips = 0
    var samples = 0
    var ms = 0.0
    for c in g["cases"] {
        let vs = float(c["velocity_scaling"])
        let acs = float(c["acceleration_scaling"])
        let vmax = arm.variable_indices.map(|i| model.variable_bounds[i].max_velocity * vs)
        let amax = arm.variable_indices.map(|i| model.variable_bounds[i].max_acceleration * acs)
        let path = c["path"].map(|p| _floats(p))
        let t0 = monotonic_ns()
        let got = time_optimal(path, vmax, amax) ?? (throw ValueError("totg failed"))
        ms += float(monotonic_ns() - t0) / 1e6
        let (times, qs, vels, accs) = got
        let want: list[any] = c["totg"]
        assert_eq(times.len(), want.len(), f"sample count for {path.len()} waypoints at {vs}/{acs}")
        for (k, w) in want.enumerate() {
            samples += 1
            worst = max(worst, abs(times[k] - float(w["t"])))
            let wq = _floats(w["q"])
            let wv = _floats(w["v"])
            let wa = _floats(w["a"])
            var flipped = false
            for j in 0..7 {
                worst = max(worst, abs(qs[k][j] - wq[j]))
                worst = max(worst, abs(accs[k][j] - wa[j]))
                let dv = abs(vels[k][j] - wv[j])
                if dv > 1e-8 {
                    assert_true(dv <= amax[j] * 1e-3 + 1e-8, f"velocity off by {dv} at sample {k}")
                    flipped = true
                }
            }
            if flipped { flips += 1 }
        }
    }
    assert_true(worst < 1e-8, f"worst deviation {worst}, {ms:.1f} ms total")
    assert_true(
        flips * 100 <= samples,
        f"{flips} of {samples} samples landed in the neighbouring 1 ms integration step"
    )
}

fn test_robot_trajectory_totg_and_msg_round_trip() -> void {
    let g = _golden()
    let model = panda_model()
    let arm = model.group("panda_arm")
    let c = g["cases"][3]
    let traj = RobotTrajectory(model, arm)
    for p in c["path"] {
        let s = RobotState(model)
        s.set_group_positions(arm, _floats(p))
        traj.add_suffix(s, 0.0)
    }
    assert_true(traj.apply_totg(float(c["velocity_scaling"]), float(c["acceleration_scaling"])))
    let want: list[any] = c["totg"]
    assert_eq(traj.len(), want.len())
    assert_true(abs(traj.duration() - float(want[want.len() - 1]["t"])) < 1e-8)
    let msg = traj.to_msg()
    assert_eq(msg.joint_trajectory.joint_names, arm.variable_names)
    let back = RobotTrajectory(model, arm)
    back.set_from_msg(RobotState(model), msg)
    assert_true(abs(back.duration() - traj.duration()) < 1e-8)
    let mid = back.state_at(traj.duration() / 2.0).group_positions(arm)
    let ref = traj.state_at(traj.duration() / 2.0).group_positions(arm)
    for k in 0..7 { assert_true(abs(mid[k] - ref[k]) < 1e-8) }
    assert_true(traj.path_length() > 0.0)
}

fn test_ruckig_smoothing_matches_moveit() -> void {
    let g = _golden()
    let model = panda_model()
    let arm = model.group("panda_arm")
    var worst = 0.0
    for c in g["cases"] {
        let traj = RobotTrajectory(model, arm)
        for p in c["path"] {
            let s = RobotState(model)
            s.set_group_positions(arm, _floats(p))
            traj.add_suffix(s, 0.0)
        }
        let vs = float(c["velocity_scaling"])
        let acs = float(c["acceleration_scaling"])
        assert_true(traj.apply_totg(vs, acs))
        assert_true(traj.apply_ruckig_smoothing(vs, acs))
        let want: list[any] = c["ruckig"]
        assert_eq(traj.len(), want.len())
        let times = traj.times()
        for (k, w) in want.enumerate() {
            let d = times[k] - float(w["t"])
            assert_true(d > -1e-8, f"shorter than MoveIt's Ruckig at waypoint {k}: {d}")
            worst = max(worst, d)
        }
    }
    assert_true(worst < 1e-3, f"worst time deviation {worst}")
}

fn test_jerk_limited_rest_to_rest_is_time_optimal() -> void {
    let ta = (-0.03 + (0.0009 + 4.0 * (1.0 / 3.0 - 0.0002)) ** 0.5) / 2.0
    let t = min_time(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 3.0, 300.0) ?? -1.0
    assert_true(abs(t - (0.04 + 2.0 * ta)) < 1e-9, f"{t}")
    let cruise = min_time(0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 2.0, 3.0, 300.0) ?? -1.0
    assert_true(abs(cruise - (10.0 / 2.0 + 2.0 / 3.0 + 0.01)) < 1e-9, f"{cruise}")
}
