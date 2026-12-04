#: Batched x500 worlds on the GPU: bit-identical reruns, a world inside a large batch equal to the same world in a small
#: one, resets that touch only their world, one float32 step within stated bounds of the float64 `physics.step`, and
#: poses that place the base and rotors where the state says.
from std.gpu import GPU
from std.test import assert_eq, assert_true
from jaizebo.batch import X500Batch, CLASS_DRONE, CLASS_ROTOR
import jaizebo.physics as physics
import jaizebo.x500 as x500

fn _flight(n: int, chunks: int) -> X500Batch {
    let b = X500Batch(n, device: GPU, seed: 11)
    b.yaw_range = 3.0
    b.xy_range = 0.5
    b.mass_range = 0.1
    b.wind_range = 3.0
    b.reset([w for w in 0..n])
    for k in 0..chunks {
        for w in 0..n {
            for i in 0..4 { b.cmd[4 * w + i] = 700.0 + 40.0 * float((w * 7 + i * 3 + k) % 5) }
        }
        b.step(25)
    }
    b.wait()
    return b
}

fn test_batched_worlds_are_deterministic_and_independent_of_batch_size() -> void {
    let a = _flight(64, 8)
    let b = _flight(64, 8)
    assert_true(a.state.to_list() == b.state.to_list(), "two runs differ")
    assert_true(
        a.poses.to_list().map(|t| t.to_list()) == b.poses.to_list().map(|t| t.to_list()),
        "poses differ"
    )
    let big = _flight(1024, 8)
    for w in [0, 17, 63] {
        for k in 0..physics.S_SIZE {
            let o = physics.S_SIZE * w + k
            assert_eq(big.state[o], a.state[o], f"world {w} slot {k}")
        }
    }
}

fn test_reset_touches_only_its_world_and_repeats_with_its_seed() -> void {
    let b = _flight(256, 4)
    let before = b.state.to_list()
    b.seeds[5] = 77
    b.reset([5])
    b.wait()
    let first = b.state.to_list()
    for w in 0..256 {
        var moved = false
        for k in 0..physics.S_SIZE {
            if before[physics.S_SIZE * w + k] != first[physics.S_SIZE * w + k] { moved = true }
        }
        assert_eq(moved, w == 5, f"world {w}")
    }
    b.step(50)
    b.reset([5])
    b.wait()
    for k in 0..physics.S_SIZE {
        assert_eq(b.state[physics.S_SIZE * 5 + k], first[physics.S_SIZE * 5 + k], f"slot {k}")
    }
}

fn test_one_step_matches_the_float64_engine() -> void {
    let one = X500Batch(1, device: GPU)
    let p = x500.params()
    var s = physics.initial_state()
    var worst_pose = 0.0
    var worst_vel = 0.0
    var worst_impulse = 0.0
    var compared = 0
    for k in 0..900 {
        let base = if k // 150 % 3 == 0 { 600.0 } elif k // 150 % 3 == 1 { 900.0 } else { 700.0 }
        let cmd = [base + 30.0, base - 20.0, base + 10.0, base - 25.0]
        for i in 0..physics.S_SIZE { one.state[i] = s[i] }
        for i in 0..4 { one.cmd[i] = cmd[i] }
        one.step(1)
        one.wait()
        physics.step(s, p, cmd)
        if one.state[23] != s[23] { continue }
        compared += 1
        for i in 0..physics.S_SIZE {
            let e = abs(one.state[i] - s[i]) / (1e-3 + abs(s[i]))
            if i < 3 or i >= 6 and i < 10 {
                worst_pose = max(worst_pose, e)
            } elif i < 17 {
                worst_vel = max(worst_vel, e)
            } elif i >= 24 {
                worst_impulse = max(worst_impulse, e)
            }
        }
    }
    assert_true(compared > 850, f"only {compared} steps had the same contacts")
    assert_true(worst_pose < 1e-5, f"pose {worst_pose}")
    assert_true(worst_vel < 3e-3, f"velocity, rates and rotor speeds {worst_vel}")
    assert_true(worst_impulse < 3e-3, f"impulses {worst_impulse}")
}

fn test_poses_place_base_and_rotors_from_the_state() -> void {
    let b = X500Batch(4, device: GPU)
    b.wait()
    assert_eq(b.nbody, 5)
    assert_true(
        b.table.geom_class.contains(CLASS_DRONE) and b.table.geom_class.contains(CLASS_ROTOR),
        "classes"
    )
    for w in 0..4 {
        let base = b.poses[5 * w]
        assert_true(abs(base.p.z - x500.SPAWN_Z) < 1e-5, f"base z {base.p.z}")
        for i in 0..4 {
            let r = b.poses[5 * w + 1 + i].p
            let d = ((r.x - base.p.x) ** 2.0 + (r.y - base.p.y) ** 2.0) ** 0.5
            assert_true(abs(d - x500.ARM * 2.0 ** 0.5) < 1e-3, f"rotor {i} at {d} m")
        }
    }
    let o = b.origins[3]
    assert_true(o.x != 0.0 or o.y != 0.0, "env origins are spread out")
}
