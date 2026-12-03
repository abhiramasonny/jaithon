#: EKF-GSF yaw estimator against PX4's C++ on a recorded fixture: every yaw, variance and full state dump bit for bit.
#: Fixture: `harness/ekf/gsfref.cpp` built crlibm-style, then `gsfref short 100 packages/jaipx4/tests/fixtures/gsf.txt`.
from std.io import read_lines
from std.linalg import round32
from std.math import copysign
from std.test import assert_eq, assert_gt, assert_true
from jaipx4.ekf import GSF_F_SIZE, GSF_YAW_VAR, gsf_init, gsf_reset, gsf_predict, gsf_fuse_velocity, gsf_set_gyro_bias, gsf_set_true_airspeed, gsf_is_active, gsf_yaw, gsf_yaw_var

fn _same(got: float, recorded: float) -> bool {
    let want = round32(recorded)
    if got != got { return want != want }
    return got == want and copysign(1.0, got) == copysign(1.0, want)
}

fn test_gsf_matches_px4_bit_for_bit() -> void {
    let f = [0.0] * GSF_F_SIZE
    gsf_init(f, 0)
    var count = 0
    var dumps = 0
    var active = 0
    for line in read_lines("packages/jaipx4/tests/fixtures/gsf.txt") {
        let w = line.split(" ")
        let op = w[0]
        if op == "P" {
            gsf_predict(
                f,
                0,
                float(w[1]),
                float(w[2]),
                float(w[3]),
                float(w[4]),
                float(w[5]),
                float(w[6]),
                float(w[7]),
                float(w[8]),
                w[9] == "1"
            )
        } elif op == "V" {
            gsf_fuse_velocity(f, 0, float(w[1]), float(w[2]), float(w[3]), w[4] == "1")
        } elif op == "B" {
            gsf_set_gyro_bias(f, 0, float(w[1]), float(w[2]), float(w[3]), w[4] == "1")
        } elif op == "A" {
            gsf_set_true_airspeed(f, 0, float(w[1]))
        } elif op == "R" {
            gsf_reset(f, 0)
        } elif op == "Y" {
            assert_true(_same(gsf_yaw(f, 0), float(w[1])), line)
            assert_true(_same(gsf_yaw_var(f, 0), float(w[2])), line)
            assert_eq(gsf_is_active(f, 0), w[3] == "1", line)
            if gsf_is_active(f, 0) { active += 1 }
            count += 1
        } else {
            for i in 0..w.len() - 1 {
                assert_true(_same(f[i], float(w[i + 1])), f"{line[:40]} slot {i}")
            }
            dumps += 1
        }
    }
    assert_gt(count, 600)
    assert_gt(dumps, 5)
    assert_gt(active, 300)
    assert_gt(count, active)
}

fn test_reset_marks_the_estimate_unusable() -> void {
    let f = [0.0] * GSF_F_SIZE
    gsf_init(f, 0)
    assert_eq(gsf_is_active(f, 0), false)
    assert_true(gsf_yaw_var(f, 0) > 1.0e30)
    gsf_fuse_velocity(f, 0, 3.0, 0.0, 0.5, true)
    assert_true(gsf_is_active(f, 0))
    gsf_reset(f, 0)
    assert_eq(gsf_is_active(f, 0), false)
    assert_true(f[GSF_YAW_VAR] > 1.0e30)
}
