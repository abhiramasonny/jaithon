#: Replays `harness/stabilized/stabref` recordings (PX4's stabilized setpoint path and acro mapping) through
#: `jaipx4.stabilized` and scores every float32 output.
from std.io import read_lines
from std.linalg import f32, zeros32
import std.math as math
from .equiv import Report
import .stabilized as sb

fn _num(s: str) -> float {
    if s == "nan" or s == "-nan" { return math.NAN }
    if s == "inf" { return math.INF }
    if s == "-inf" { return -math.INF }
    return s.to_float() ?? math.NAN
}

fn _new_stab(h: list[str]) -> list[f32] {
    let b = zeros32(sb.S_SIZE)
    b[sb.S_DEADZONE] = _num(h[5])
    b[sb.S_TILT_TAU] = _num(h[4])
    b[sb.S_THR_HOVER] = _num(h[6])
    b[sb.S_THR_MAX] = _num(h[7])
    b[sb.S_MANTHR_MIN] = _num(h[8])
    b[sb.S_AIRMODE] = _num(h[9])
    b[sb.S_THR_CURVE] = _num(h[10])
    sb.stab_init(b, _num(h[3]), _num(h[11]), _num(h[12]), 0.0, 0.0, 0.0)
    return b
}

#: Score every row of `path` into `report` ("stabilized" and "acro").
pub fn compare_file(path: str, report: Report) -> void {
    var b = zeros32(sb.S_SIZE)
    let ac = zeros32(15)
    let dq = zeros32(4)
    var kind = ""
    var header: list[str] = []
    for line in read_lines(path) {
        let t = line.split(" ").filter(|x| x != "")
        if t.len() == 0 { continue }
        if t[0] == "S" {
            kind = t[1]
            header = t
            if kind == "stab" {
                b = _new_stab(t)
            } else {
                b = zeros32(sb.S_SIZE)
                sb.stab_init(b, 0.0, 0.0, 0.0, _num(t[3]), _num(t[4]), _num(t[5]))
                b[sb.S_ACRO_EXPO] = _num(t[6])
                b[sb.S_ACRO_SUPEXPO] = _num(t[7])
                b[sb.S_ACRO_EXPO_Y] = _num(t[8])
                b[sb.S_ACRO_SUPEXPOY] = _num(t[9])
            }
            continue
        }
        let semi = t.index(";")
        let out = t.slice(semi + 1, t.len()).map(|x| _num(x))
        let where = f"{kind} {header[2]} row"
        if kind == "acro" {
            for k in 0..4 { b[sb.S_IN_MAN + k] = _num(t[1 + k]) }
            sb.acro_setpoint(b)
            let s = report.stat("acro")
            for k in 0..3 { s.add(b[sb.S_OUT_RATES + k], out[k], where) }
            s.add(b[sb.S_OUT_THRUST], out[3], where)
            continue
        }
        let mode = t[1].to_int() ?? 0
        let hdg = t[2].to_int() ?? 0
        let landed = t[3] == "1"
        let spooled = t[4] == "1"
        let hte_kind = t[5].to_int() ?? 0
        for k in 0..4 { b[sb.S_IN_MAN + k] = _num(t[6 + k]) }
        for k in 0..4 { b[sb.S_IN_Q + k] = _num(t[10 + k]) }
        b[sb.S_IN_DT] = _num(t[14])
        b[sb.S_IN_UNAIDED] = _num(t[15])
        for k in 0..4 { dq[k] = _num(t[16 + k]) }
        let hte_val = _num(t[20])
        if hte_kind == 1 {
            sb.stab_hover_estimate(b, hte_val, true)
        } elif hte_kind == 2 {
            sb.stab_hover_estimate(b, hte_val, false)
        }
        var qd = [1.0, 0.0, 0.0, 0.0]
        var rate = math.NAN
        var thrust = math.NAN
        if mode == 0 {
            sb.stab_generate(b)
            qd = [b[sb.S_OUT_QD], b[sb.S_OUT_QD + 1], b[sb.S_OUT_QD + 2], b[sb.S_OUT_QD + 3]]
            rate = b[sb.S_OUT_YAWRATE]
            thrust = b[sb.S_OUT_THRUST]
        } else {
            sb.stab_reset(b)
        }
        for k in 0..4 { ac[11 + k] = _num(t[21 + k]) }
        if hdg != 0 { sb.stab_heading_reset(b, dq, 0, ac, hdg == 1) }
        sb.stab_slews(b, landed, spooled)
        let s = report.stat("stabilized")
        for k in 0..4 { s.add(qd[k], out[k], where) }
        s.add(rate, out[4], where)
        s.add(thrust, out[5], where)
        s.add(b[sb.S_YAW_SP], out[6], where)
        s.add(b[sb.S_THR_MIN_V], out[7], where)
        s.add(b[sb.S_THR_MAX_V], out[8], where)
        s.add(b[sb.S_HOVER_V], out[9], where)
        if hdg == 1 {
            let a = report.stat("adapt setpoint")
            for k in 0..4 { a.add(ac[11 + k], out[10 + k], where) }
        }
    }
}
