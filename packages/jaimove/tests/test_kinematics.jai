#: RobotState and IK on the Panda: the Jacobian against MoveIt's, and TRAC-IK style IK success and accuracy
#: on random reachable poses from random seeds.
from std.io import Path, read_file
from std.json import parse
from std.random import Random
from std.time import monotonic_ns
from jaimove import RobotModel, RobotState, IKSolver, panda_model, pose_error, SPEED, DISTANCE
from std.test import assert_eq, assert_true, assert_near

fn _golden() -> dict[str, any] {
    let here = Path(__prim__.function_source(_golden)[0]).parent()
    return parse(read_file(here.join("golden", "moveit_core.json").to_str()))
}

fn test_jacobian_matches_moveit() -> void {
    let model = panda_model()
    let arm = model.group("panda_arm")
    let state = RobotState(model)
    for sample in _golden()["fk"] {
        state.set_group_positions(arm, sample["q"].map(|v| float(v)))
        let j = state.jacobian(arm)
        let want: list[any] = sample["jacobian_link8"]
        for r in 0..6 {
            for c in 0..7 { assert_near(j[r][c], float(want[r][c]), 1e-9, f"[{r}][{c}]") }
        }
    }
}

fn test_ik_solves_random_reachable_poses() -> void {
    let model = panda_model()
    let arm = model.group("panda_arm")
    let rng = Random()
    rng.reseed(5)
    let state = RobotState(model)
    let solver = IKSolver(model, arm, timeout: 0.05)
    var ok = 0
    let trials = 40
    var worst = 0.0
    let t0 = monotonic_ns()
    for i in 0..trials {
        state.set_to_random(arm, rng)
        let target = state.global_transform("panda_link8")
        state.set_to_random(arm, rng)
        let q = solver.solve(target, state.group_positions(arm))
        if q == null { continue }
        ok += 1
        let check = RobotState(model)
        check.set_group_positions(arm, q)
        assert_true(check.satisfies_bounds(arm))
        let e = pose_error(check.global_transform("panda_link8"), 0, target, 0)
        for v in e { worst = max(worst, abs(v)) }
    }
    let ms = float(monotonic_ns() - t0) / 1e6 / float(trials)
    assert_true(ok >= trials - 1, f"{ok}/{trials} solved, {ms:.2f} ms each")
    assert_true(worst < 1e-5, f"worst error {worst}")
}

fn test_distance_mode_prefers_the_seed() -> void {
    let model = panda_model()
    let arm = model.group("panda_arm")
    let state = RobotState(model)
    state.set_named_target(arm, "ready")
    let seed = state.group_positions(arm)
    let target = state.global_transform("panda_link8")
    let q = IKSolver(model, arm, mode: DISTANCE, timeout: 0.02).solve(target, seed) ?? []
    var d = 0.0
    for i in 0..7 { d += abs(q[i] - seed[i]) }
    assert_true(d < 1e-3, f"{d}")
}
