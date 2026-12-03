#: PX4's GNSS checks against its C++: random sequences (`harness/ekf/gnsschecksref 450 7`, inputs then usable, strict
#: fail flags and filter values) and the G samples of a simulator tape (usable and the strict speed accuracy flag).
from std.io import read_lines
from std.linalg import round32
from std.math import is_nan
from std.test import assert_eq, assert_true
from jaipx4.gnss_checks import gnss_checks_state, gnss_checks_run, set_sample, sacc_passes_strict, strict_fail_flags, horizontal_kinematic_inconsistency, GF_HDRIFT_RATE, GF_VDRIFT_RATE, GF_HVEL_FILT

fn _same(got: float, want: str, line: str) -> void {
    let w = round32(float(want))
    if is_nan(w) {
        assert_true(is_nan(got), line)
    } else {
        assert_eq(got, w, line)
    }
}

fn test_random_sequences_match_px4() -> void {
    let st = gnss_checks_state()
    let f = st[0]
    let d = st[1]
    let n = st[2]
    let b = st[3]
    var count = 0
    for line in read_lines("packages/jaipx4/tests/fixtures/gnss_checks.txt") {
        if line == "" { continue }
        let w = line.split(" ")
        set_sample(
            f,
            d,
            float(w[1]),
            float(w[2]),
            float(w[3]),
            float(w[4]),
            float(w[5]),
            float(w[6]),
            float(w[8]),
            float(w[9]),
            float(w[10]),
            float(w[13])
        )
        let usable = gnss_checks_run(
            f,
            d,
            n,
            b,
            int(w[0]),
            int(w[11]),
            int(w[12]),
            w[7] == "1",
            w[14] == "1",
            w[15] == "1",
            w[16] == "1",
            w[17] == "1",
            w[18] == "1"
        )
        assert_eq(usable, w[19] == "1", line)
        assert_eq(strict_fail_flags(n), int(w[20]), line)
        _same(f[GF_HDRIFT_RATE], w[21], line)
        _same(f[GF_VDRIFT_RATE], w[22], line)
        _same(f[GF_HVEL_FILT], w[23], line)
        _same(horizontal_kinematic_inconsistency(f), w[24], line)
        count += 1
    }
    assert_eq(count, 450)
}

fn test_tape_samples_match_px4() -> void {
    let st = gnss_checks_state()
    let f = st[0]
    let d = st[1]
    let n = st[2]
    let b = st[3]
    var count = 0
    for line in read_lines("packages/jaipx4/tests/fixtures/gnss_tape.txt") {
        if not line.starts_with("G ") { continue }
        let w = line.split(" ")
        set_sample(
            f,
            d,
            float(w[2]),
            float(w[3]),
            float(w[4]),
            float(w[5]),
            float(w[6]),
            float(w[7]),
            float(w[8]),
            float(w[9]),
            float(w[10]),
            float(w[13])
        )
        let usable = gnss_checks_run(
            f,
            d,
            n,
            b,
            int(w[1]),
            int(w[11]),
            int(w[12]),
            false,
            w[14] == "1",
            w[15] == "1",
            w[22] == "1",
            w[23] == "1",
            w[24] == "1"
        )
        assert_eq(usable, w[19] == "1", line)
        assert_eq(sacc_passes_strict(n), w[20] == "1", line)
        count += 1
    }
    assert_true(count > 300)
}
