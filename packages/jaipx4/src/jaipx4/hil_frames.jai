#: Direct decoding of the whole MAVLink v2 frames jaiZebo hands the SITL in process: the same payload unpack as
#: `jaizebo.mavlink.Parser` (zero-extended truncated payload, the spec's struct format), without the stream buffer.
import jaizebo.mavlink as zmav

fn _index(spec: zmav.Spec, names: list[str]) -> list[int] {
    var out: list[int] = []
    for n in names {
        for (i, f) in spec.fields.enumerate() {
            if f == n {
                out.push(i)
                break
            }
        }
    }
    return out
}

#: Unpacked HIL_SENSOR slots: time_usec, xacc..zmag (9), abs_pressure, temperature, fields_updated.
pub let SENSOR_FIELDS: list[int] = _index(
    zmav.SPECS[zmav.HIL_SENSOR],
    [
        "time_usec",
        "xacc",
        "yacc",
        "zacc",
        "xgyro",
        "ygyro",
        "zgyro",
        "xmag",
        "ymag",
        "zmag",
        "abs_pressure",
        "temperature",
        "fields_updated",
    ]
)

#: Unpacked HIL_GPS slots: lat, lon, alt, eph, epv, vn, ve, vd, fix_type, satellites_visible.
pub let GPS_FIELDS: list[int] = _index(
    zmav.SPECS[zmav.HIL_GPS],
    [
        "lat",
        "lon",
        "alt",
        "eph",
        "epv",
        "vn",
        "ve",
        "vd",
        "fix_type",
        "satellites_visible",
    ]
)

#: The message id of `f` when it is exactly one unsigned MAVLink v2 frame, else -1.
pub fn frame_id(f: bytes) -> int {
    let n = f.len()
    if n < 12 or f[0] != 0xFD or f[2] & 1 != 0 or 12 + f[1] != n { return -1 }
    return f[7] | f[8] << 8 | f[9] << 16
}

#: The payload values of a whole frame of known message `msgid`, in the spec's field order.
pub fn unpack(msgid: int, f: bytes) -> list[any] {
    let spec = zmav.SPECS[msgid]
    var data = f.slice(10, f.len() - 2)
    if data.len() < spec.size { data = data.concat(bytes([0] * (spec.size - data.len()))) }
    let raw: list[any] = __prim__.bytes_unpack(spec.fmt, data, 0, 0)
    return raw
}
