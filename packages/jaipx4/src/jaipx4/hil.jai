#: MAVLink v2 HIL link in typed Jaithon for firmware and host alike: a byte-at-a-time frame parser,
#: HIL_SENSOR and HIL_GPS decoding, and HIL_ACTUATOR_CONTROLS encoding, all over int lists.
from .fmath import nan as _nan

pub const STX: int = 0xFD
pub const HIL_ACTUATOR_CONTROLS: int = 93
pub const HIL_SENSOR: int = 107
pub const HIL_GPS: int = 113
pub const HIL_STATE_QUATERNION: int = 115
pub const HEARTBEAT: int = 0

#: Parser slots: state, bytes so far, payload length, message id, frames with a bad checksum,
#: frames of other ids; the frame follows from `PK_FRAME`.
pub const PK_COUNT: int = 0
pub const PK_LEN: int = 1
pub const PK_ID: int = 2
pub const PK_BAD: int = 3
pub const PK_OTHER: int = 4
pub const PK_FRAMES: int = 5
pub const PK_FRAME: int = 8
pub const PK_SIZE: int = PK_FRAME + 10 + 255 + 2
#: The payload starts here, zero-extended to its full length.
pub const PK_PAYLOAD: int = PK_FRAME + 10

#: Decoded HIL_SENSOR floats: accel (m/s^2, FRD), gyro (rad/s), mag (Gauss), abs pressure (hPa),
#: diff pressure, pressure altitude (m), temperature; ints: time (us), fields updated.
pub const S_ACC: int = 0
pub const S_GYRO: int = 3
pub const S_MAG: int = 6
pub const S_PRESS: int = 9
pub const S_ALT: int = 11
pub const S_TEMP: int = 12
pub const S_SIZE: int = 13
#: Decoded HIL_GPS: lat, lon (deg), alt (m), eph, epv (m), vn, ve, vd (m/s); ints fix, satellites.
pub const G_LAT: int = 0
pub const G_LON: int = 1
pub const G_ALT: int = 2
pub const G_EPH: int = 3
pub const G_EPV: int = 4
pub const G_VEL: int = 5
pub const G_SIZE: int = 8

pub const TX_SIZE: int = 10 + 81 + 2

const _CRC_SENSOR: int = 108
const _CRC_GPS: int = 124
const _CRC_STATE: int = 4
const _CRC_ACT: int = 47
const _LEN_SENSOR: int = 65
const _LEN_GPS: int = 39
const _LEN_STATE: int = 64

@compile
fn _crc_byte(crc: int, byte: int) -> int {
    var tmp = (byte ^ crc & 0xFF) & 0xFF
    tmp = (tmp ^ tmp << 4) & 0xFF
    return (crc >> 8 ^ tmp << 8 ^ tmp << 3 ^ tmp >> 4) & 0xFFFF
}

@compile
fn _extra(id: int) -> int {
    if id == HIL_SENSOR { return _CRC_SENSOR }
    if id == HIL_GPS { return _CRC_GPS }
    if id == HIL_STATE_QUATERNION { return _CRC_STATE }
    if id == HIL_ACTUATOR_CONTROLS { return _CRC_ACT }
    return -1
}

@compile
fn _full_len(id: int) -> int {
    if id == HIL_SENSOR { return _LEN_SENSOR }
    if id == HIL_GPS { return _LEN_GPS }
    if id == HIL_STATE_QUATERNION { return _LEN_STATE }
    return 255
}

#: Feed one received byte. Returns the message id when it completes a frame with a good checksum
#: for one of the HIL messages (payload zero-extended at `PK_PAYLOAD`), otherwise -1.
@compile
pub fn feed(pk: list[int], byte: int) -> int {
    let c = byte & 0xFF
    let k = pk[PK_COUNT]
    if k == 0 {
        if c == STX {
            pk[PK_FRAME] = c
            pk[PK_COUNT] = 1
        }
        return -1
    }
    pk[PK_FRAME + k] = c
    pk[PK_COUNT] = k + 1
    if k == 1 { pk[PK_LEN] = c }
    if k == 2 and c & 1 != 0 {
        pk[PK_COUNT] = 0
        return -1
    }
    let total = 10 + pk[PK_LEN] + 2
    if k + 1 < total { return -1 }
    pk[PK_COUNT] = 0
    let id = pk[PK_FRAME + 7] | pk[PK_FRAME + 8] << 8 | pk[PK_FRAME + 9] << 16
    let extra = _extra(id)
    if extra < 0 {
        pk[PK_OTHER] = pk[PK_OTHER] + 1
        return -1
    }
    var crc = 0xFFFF
    for j in 1..10 + pk[PK_LEN] { crc = _crc_byte(crc, pk[PK_FRAME + j]) }
    crc = _crc_byte(crc, extra)
    let got = pk[PK_FRAME + total - 2] | pk[PK_FRAME + total - 1] << 8
    if got != crc {
        pk[PK_BAD] = pk[PK_BAD] + 1
        return -1
    }
    for j in pk[PK_LEN]..min(_full_len(id), 255) { pk[PK_PAYLOAD + j] = 0 }
    pk[PK_ID] = id
    pk[PK_FRAMES] = pk[PK_FRAMES] + 1
    return id
}

@compile
fn _u(pk: list[int], at: int, n: int) -> int {
    var v = 0
    for j in 0..n { v = v | pk[PK_PAYLOAD + at + j] << 8 * j }
    return v
}

@compile
fn _i(pk: list[int], at: int, n: int) -> int {
    let v = _u(pk, at, n)
    let top = 1 << 8 * n - 1
    return if v >= top { v - 2 * top } else { v }
}

#: 2.0 ** `e` for -160 <= e <= 160, exactly.
@compile
pub fn pow2(e: int) -> float {
    var k = if e < 0 { -e } else { e }
    var x = 1.0
    var p = 2.0
    while k > 0 {
        if k & 1 == 1 { x = x * p }
        p = p * p
        k = k >> 1
    }
    return if e < 0 { 1.0 / x } else { x }
}

#: The float32 with bit pattern `bits`, as a float (exact).
@compile
pub fn from_f32_bits(bits: int) -> float {
    let sign = if bits >> 31 & 1 == 1 { -1.0 } else { 1.0 }
    let e = bits >> 23 & 0xFF
    let m = bits & 0x7FFFFF
    if e == 0xFF {
        if m != 0 { return _nan() }
        return sign * (1.0e308 * 10.0)
    }
    if e == 0 { return sign * float(m) * pow2(-149) }
    return sign * float(m | 0x800000) * pow2(e - 150)
}

#: The bit pattern of `x` rounded to float32 (NaN encodes as the quiet NaN 0x7FC00000).
@compile
@ieee
pub fn f32_bits(x: float) -> int {
    if x != x { return 0x7FC00000 }
    let neg = x < 0.0 or x == 0.0 and 1.0 / x < 0.0
    let s = if neg { 1 << 31 } else { 0 }
    var a = if neg { -x } else { x }
    if a == 0.0 { return s }
    if a > 3.4028234663852886e38 { return s | 0x7F800000 }
    var e = 0
    while a >= 2.0 {
        a = a * 0.5
        e += 1
    }
    while a < 1.0 and e > -126 {
        a = a * 2.0
        e -= 1
    }
    if e == -126 and a < 1.0 {
        let m = int(a * 8388608.0 + 0.5)
        return s | m
    }
    var m = int((a - 1.0) * 8388608.0 + 0.5)
    if m == 8388608 {
        m = 0
        e += 1
    }
    return s | e + 127 << 23 | m
}

#: Decode the HIL_SENSOR in `pk` into `out` (`S_*` slots) and `ints` (time, fields updated).
@compile
pub fn sensor(pk: list[int], out: list[float], ints: list[int]) -> void {
    ints[0] = _u(pk, 0, 8)
    for j in 0..S_SIZE { out[j] = from_f32_bits(_u(pk, 8 + 4 * j, 4)) }
    ints[1] = _u(pk, 60, 4)
}

#: Decode the HIL_GPS in `pk` into `out` (`G_*` slots) and `ints` (fix type, satellites).
@compile
pub fn gps(pk: list[int], out: list[float], ints: list[int]) -> void {
    out[G_LAT] = float(_i(pk, 8, 4)) * 1.0e-7
    out[G_LON] = float(_i(pk, 12, 4)) * 1.0e-7
    out[G_ALT] = float(_i(pk, 16, 4)) * 1.0e-3
    out[G_EPH] = float(_u(pk, 20, 2)) * 0.01
    out[G_EPV] = float(_u(pk, 22, 2)) * 0.01
    out[G_VEL] = float(_i(pk, 26, 2)) * 0.01
    out[G_VEL + 1] = float(_i(pk, 28, 2)) * 0.01
    out[G_VEL + 2] = float(_i(pk, 30, 2)) * 0.01
    ints[0] = _u(pk, 34, 1)
    ints[1] = _u(pk, 35, 1)
}

@compile
fn _put(tx: list[int], at: int, v: int, n: int) -> void {
    for j in 0..n { tx[at + j] = v >> 8 * j & 0xFF }
}

#: Encode HIL_ACTUATOR_CONTROLS (time, four motor controls, armed, `flags`) into `tx`; returns its length.
@compile
pub fn actuators(
    tx: list[int],
    time_us: int,
    c0: float,
    c1: float,
    c2: float,
    c3: float,
    armed: bool,
    seq: int,
    flags: int
) -> int {
    for j in 0..TX_SIZE { tx[j] = 0 }
    _put(tx, 10, time_us, 8)
    _put(tx, 18, flags, 8)
    _put(tx, 26, f32_bits(c0), 4)
    _put(tx, 30, f32_bits(c1), 4)
    _put(tx, 34, f32_bits(c2), 4)
    _put(tx, 38, f32_bits(c3), 4)
    tx[10 + 80] = if armed { 129 } else { 1 }
    var n = 81
    while n > 1 and tx[10 + n - 1] == 0 { n -= 1 }
    tx[0] = STX
    tx[1] = n
    tx[4] = seq & 0xFF
    tx[5] = 1
    tx[6] = 1
    tx[7] = HIL_ACTUATOR_CONTROLS
    var crc = 0xFFFF
    for j in 1..10 + n { crc = _crc_byte(crc, tx[j]) }
    crc = _crc_byte(crc, _CRC_ACT)
    tx[10 + n] = crc & 0xFF
    tx[10 + n + 1] = crc >> 8
    return 10 + n + 2
}
