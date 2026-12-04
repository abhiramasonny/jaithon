#: The sensor path against PX4: two sensref tapes (PX4's own simulator_mavlink glue, drivers and sensors module
#: compiled with IEEE float and correctly rounded libm) replayed bit for bit, plus PX4's unit tests for the coning
#: integrator and the atmosphere model and the clang arm64 float-to-int16 conversion the simulated FIFO relies on.
from std.test import assert_eq, assert_true
from std.linalg import zeros32
import std.math as math
from jaipx4.sensors_equiv import replay_file, TAGS
import jaipx4.sensors as sn
import jaipx4.sensor_kernels as k

fn _fixture(name: str) -> str { return f"packages/jaipx4/tests/fixtures/{name}" }

fn _replay_exact(name: str) -> void {
    let r = replay_file(_fixture(name))
    for t in TAGS {
        let s = r.scores[t]
        assert_eq(s.exact, s.count, f"{name} {t}: {s.first}")
        assert_eq(s.lines, s.px4_lines, f"{name} {t} publications")
    }
    let (c, e) = r.totals()
    assert_true(c > 10000)
    assert_eq(e, c)
}

#: sensref `gen` seed 1001 (accelerations to 18 g and rates to 40 rad/s: int16 wrap, clipping flags, coning).
fn test_clipping_tape_matches_px4_bit_for_bit() -> void { _replay_exact("sensors_clip.txt") }

#: sensref `gen` seed 1002 (timestamp jitter, dropped frames and fields, gaps past the backup schedules and voter
#: timeouts, GNSS fix loss, arming and estimator flag changes).
fn test_jitter_tape_matches_px4_bit_for_bit() -> void { _replay_exact("sensors_jitter.txt") }

#: Checked against clang's arm64 code for `int16_t x = float` (fcvtzs to int32, keep 16 bits), as run on this Mac.
fn test_fifo_int16_conversion_matches_clang() -> void {
    let s: float = 0.0047884
    assert_eq(sn.to_i16(191.5 / s), -25544)
    assert_eq(sn.to_i16(-191.5 / s), 25544)
    assert_eq(sn.to_i16(1e10), -1)
    assert_eq(sn.to_i16(-1e10), 0)
    assert_eq(sn.to_i16(math.NAN), 0)
    assert_eq(sn.to_i16(-2.7), -2)
}

#: PX4 src/lib/atmosphere/test_atmosphere.cpp `altitudeFromPressure`.
fn test_altitude_from_pressure_matches_px4_test() -> void {
    assert_eq(sn.altitude_from_pressure(101325.0, 101325.0), 0.0)
    let a = sn.altitude_from_pressure(70109.0, 101325.0)
    assert_true(math.fabs(a - 3000.0) < 0.5)
}

fn _qmul(a: list[float], b: list[float]) -> list[float] {
    return [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

fn _att(cone: float, w: float, t: float) -> list[float] {
    let s = math.sin(0.5 * cone)
    return [math.cos(0.5 * cone), s * math.cos(w * t), s * math.sin(w * t), 0.0]
}

fn _rotvec(q: list[float]) -> list[float] {
    var qq = q
    if qq[0] < 0.0 { qq = [-q[0], -q[1], -q[2], -q[3]] }
    let n = math.sqrt(qq[1] * qq[1] + qq[2] * qq[2] + qq[3] * qq[3])
    if n < 1e-15 { return [2.0 * qq[1], 2.0 * qq[2], 2.0 * qq[3]] }
    let angle = 2.0 * math.atan2(n, qq[0])
    return [qq[1] / n * angle, qq[2] / n * angle, qq[3] / n * angle]
}

#: PX4 src/modules/sensors/test/IntegratorConingTest.cpp `pointSamples`: 1 deg cone at 50 Hz sampled at 1 kHz,
#: 5 samples per window; the coning-compensated drift is below 5% of the uncompensated one.
fn test_coning_correction_matches_px4_test() -> void {
    let cone = math.PI / 180.0
    let w = 2.0 * math.PI * 50.0
    let rate = 1000
    let n = 5
    let dt = 1.0 / float(rate)
    var fc = zeros32(k.IF_SIZE)
    var nc = [0, n]
    var fu = zeros32(k.IF_SIZE)
    var nu = [0, n]
    let reset_us = int(math.floor((float(n) - 0.5) * 1e6 / float(rate) + 0.5))
    fc[k.IF_RESET_INTERVAL] = float(reset_us) * 1e-6
    fu[k.IF_RESET_INTERVAL] = float(reset_us) * 1e-6
    let sample = fn(i: int) -> list[float] {
        let t = float(i) * dt
        return [-w * math.sin(cone) * math.sin(w * t), w * math.sin(cone) * math.cos(w * t), -w * (1.0 - math.cos(cone))]
    }
    let s0 = sample(0)
    k.integ_put(fc, nc, s0[0], s0[1], s0[2], 0.0, true)
    k.integ_put(fu, nu, s0[0], s0[1], s0[2], 0.0, false)
    var err_c = [0.0, 0.0, 0.0]
    var err_u = [0.0, 0.0, 0.0]
    var start = 0
    let count = 100 * rate // 50
    for i in 1..count + 1 {
        let s = sample(i)
        k.integ_put(fc, nc, s[0], s[1], s[2], dt, true)
        k.integ_put(fu, nu, s[0], s[1], s[2], dt, false)
        if not k.integ_ready(fc, nc) { continue }
        var dc = zeros32(3)
        var du = zeros32(3)
        let _a = k.integ_reset(fc, nc, dc, true)
        let _b = k.integ_reset(fu, nu, du, false)
        let qa = _att(cone, w, float(start) * dt)
        let qb = _att(cone, w, float(i) * dt)
        let truth = _rotvec(_qmul([qa[0], -qa[1], -qa[2], -qa[3]], qb))
        for a in 0..3 {
            err_c[a] += dc[a] - truth[a]
            err_u[a] += du[a] - truth[a]
        }
        start = i
    }
    let nc_ = math.sqrt(err_c[0] * err_c[0] + err_c[1] * err_c[1] + err_c[2] * err_c[2])
    let nu_ = math.sqrt(err_u[0] * err_u[0] + err_u[1] * err_u[1] + err_u[2] * err_u[2])
    assert_true(nc_ < 0.05 * nu_)
}
