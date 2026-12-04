#: The HIL MAVLink codec against jaiZebo's MAVLink implementation, and float32 bit conversion.
from std.test import assert_eq, assert_true
from std.linalg import round32
from std.math import copysign
import jaipx4.hil as hil
import jaipx4.inner as inner
import jaipx4.outer as outer
import jaipx4.ekf as ekf
import jaipx4.gnss_checks as gc
import jaizebo.mavlink as mav

fn test_f32_bits_round_trip() -> void {
    let values = [
        0.0,
        -0.0,
        1.0,
        -1.5,
        0.1,
        3.4028234663852886e38,
        1.1754943508222875e-38,
        1.401298464324817e-45,
        123456.789,
        -9.80665,
    ]
    for v in values {
        let x = round32(v)
        let back = hil.from_f32_bits(hil.f32_bits(x))
        assert_eq(back, x)
        assert_eq(copysign(1.0, back), copysign(1.0, x))
    }
    assert_eq(hil.f32_bits(1.0), 0x3F800000)
    assert_eq(hil.f32_bits(-2.0), 0xC0000000)
    assert_eq(hil.from_f32_bits(0x40490FDB), round32(3.141592653589793))
}

fn _feed_all(pk: list[int], data: bytes) -> list[int] {
    var ids: list[int] = []
    for k in 0..data.len() {
        let id = hil.feed(pk, data[k])
        if id >= 0 { ids.push(id) }
    }
    return ids
}

fn test_decodes_jaizebo_sensor_and_gps_frames() -> void {
    let sensor: list[any] = [
        123456789,
        0.5,
        -0.25,
        -9.8,
        0.01,
        0.02,
        -0.03,
        0.2,
        0.0,
        0.4,
        1013.25,
        0.0,
        12.5,
        15.0,
        0x1FFF,
        0,
    ]
    let gps: list[any] = [
        0,
        473977418,
        85455939,
        488000,
        90,
        178,
        120,
        100,
        -20,
        5,
        65535,
        3,
        10,
        0,
        0,
    ]
    let data = mav.encode(mav.HIL_SENSOR, sensor, 3).concat(mav.encode(mav.HIL_GPS, gps, 4))
    var pk = [0] * hil.PK_SIZE
    assert_eq(_feed_all(pk, data), [hil.HIL_SENSOR, hil.HIL_GPS])
    var pk2 = [0] * hil.PK_SIZE
    let first = mav.encode(mav.HIL_SENSOR, sensor, 3)
    for k in 0..first.len() { let _r = hil.feed(pk2, first[k]) }
    var s = [0.0] * hil.S_SIZE
    var si = [0, 0]
    hil.sensor(pk2, s, si)
    assert_eq(si[0], 123456789)
    assert_eq(si[1], 0x1FFF)
    assert_eq(s[hil.S_ACC + 2], round32(-9.8))
    assert_eq(s[hil.S_ALT], 12.5)
    var g = [0.0] * hil.G_SIZE
    var gi = [0, 0]
    hil.gps(pk, g, gi)
    assert_eq(g[hil.G_LAT], 473977418 * 1.0e-7)
    assert_eq(g[hil.G_VEL + 1], -0.2)
    assert_eq(gi, [3, 10])
}

fn test_bad_checksum_is_counted_not_returned() -> void {
    let sensor: list[any] = [
        1,
        0.5,
        -0.25,
        -9.8,
        0.0,
        0.0,
        0.0,
        0.2,
        0.0,
        0.4,
        1013.25,
        0.0,
        12.5,
        15.0,
        7,
        0,
    ]
    var frame = mav.encode(mav.HIL_SENSOR, sensor, 0).to_list()
    frame[12] = frame[12] ^ 1
    var pk = [0] * hil.PK_SIZE
    assert_eq(_feed_all(pk, bytes(frame)), [])
    assert_eq(pk[hil.PK_BAD], 1)
}

fn test_actuator_frame_parses_in_jaizebo() -> void {
    var tx = [0] * hil.TX_SIZE
    var c = [0.0] * 18
    c[2] = 0.25
    c[3] = 0.5
    c[4] = 0.75
    c[5] = 1.0
    c[17] = -2.5
    let n = hil.actuators(tx, 4000, c, 2, true, 9, 3)
    let msgs = mav.Parser().feed(bytes([tx[k] for k in 0..n]))
    assert_eq(msgs.len(), 1)
    let m = msgs[0]
    assert_eq(m.msgid, mav.HIL_ACTUATOR_CONTROLS)
    let t: int = m.get("time_usec")
    assert_eq(t, 4000)
    let got: list[float] = m.get("controls")
    assert_eq([got[0], got[1], got[2], got[3], got[15]], [0.25, 0.5, 0.75, 1.0, -2.5])
    let mode: int = m.get("mode")
    assert_true(mode & 128 != 0)
    let flags: int = m.get("flags")
    assert_eq(flags, 3)
}

fn test_flight_slots_match_their_modules() -> void {
    assert_eq(ekf.F_IN, 2470)
    assert_eq(ekf.D_IN, 80)
    assert_eq(ekf.N_IN, 320)
    assert_eq(ekf.B_IN, 390)
    assert_eq(ekf.B_CS, 0)
    assert_eq(gc.GF_IN_ALT, 21)
    assert_eq(gc.GF_IN_VEL, 22)
    assert_eq(gc.GF_IN_HACC, 25)
    assert_eq(gc.GF_IN_VACC, 26)
    assert_eq(gc.GF_IN_SACC, 27)
    assert_eq(gc.GF_IN_PDOP, 28)
    assert_eq(gc.GD_IN_LAT, 4)
    assert_eq(gc.GD_IN_LON, 5)
    assert_eq(inner.IV_TS, 0)
    assert_eq(inner.BV_ARMED, 0)
    assert_eq(inner.BV_LANDED, 1)
    assert_eq(inner.OUT_MOTORS, 18)
    assert_eq(
        [outer.OI_POS, outer.OI_VEL, outer.OI_ACC, outer.OI_YAW, outer.OI_POS_SP, outer.OI_VEL_SP],
        [0, 3, 6, 9, 10, 13]
    )
    assert_eq(
        [
            outer.OI_ACC_SP,
            outer.OI_YAW_SP,
            outer.OI_YAWSPEED_SP,
            outer.OI_Q,
            outer.OI_DT,
            outer.OI_SP_DT,
        ],
        [16, 19, 20, 21, 25, 26]
    )
    assert_eq(outer.OO_RATE_SP, 43)
    assert_eq(outer.OO_THRUST_Z, 40)
    assert_eq([hil.S_ACC, hil.S_GYRO, hil.S_MAG, hil.S_ALT], [0, 3, 6, 11])
    assert_eq(
        [hil.G_LAT, hil.G_LON, hil.G_ALT, hil.G_EPH, hil.G_EPV, hil.G_VEL],
        [0, 1, 2, 3, 4, 5]
    )
}
