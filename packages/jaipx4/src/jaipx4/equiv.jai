#: Tracking equivalence against PX4: replays the input rows `harness/px4ref` recorded from PX4's
#: own C++ through JaiPX4 and scores every output, per module.
from std.io import read_lines
from std.linalg import f32, round32, zeros32
from std.math import copysign, fabs, is_nan
from .params import Params, x500
import .inner as inner
import .outer as outer
import .loops as loops

#: Agreement of one module's outputs with PX4's: values compared, exact matches, worst error.
pub class Stat {
    pub var name: str
    pub var count: int
    pub var exact: int
    pub var max_err: float
    pub var worst: str

    pub fn init(self, name: str) {
        self.name = name
        self.count = 0
        self.exact = 0
        self.max_err = 0.0
        self.worst = ""
    }

    #: Score `got` against PX4's `want`. The error is relative above magnitude 1 and absolute
    #: below; NaN matches only NaN, and zeros must agree in sign.
    pub fn add(self, got: float, recorded: float, where: str) -> void {
        self.count += 1
        let g = round32(got)
        let want = round32(recorded)
        if g == want and copysign(1.0, g) == copysign(1.0, want) or is_nan(g) and is_nan(want) {
            self.exact += 1
            return
        }
        var err = 1.0e30
        if not is_nan(g) and not is_nan(want) and fabs(want) < 1.0e30 and fabs(g) < 1.0e30 {
            err = fabs(g - want) / max(1.0, fabs(want))
        }
        if err > self.max_err {
            self.max_err = err
            self.worst = f"{where}: got {g}, PX4 {want}"
        }
    }
}

#: Scores per module, filled by `compare_file`.
pub class Report {
    pub var stats: dict[str, Stat]
    pub var order: list[str]

    pub fn init(self) {
        self.stats = {}
        self.order = []
    }

    #: The score for module `name`, created on first use.
    pub fn stat(self, name: str) -> Stat {
        if name not in self.stats {
            self.stats[name] = Stat(name)
            self.order.push(name)
        }
        return self.stats[name]
    }

    #: Largest error over every module.
    pub fn max_err(self) -> float {
        var m = 0.0
        for name in self.order { m = max(m, self.stats[name].max_err) }
        return m
    }

    #: One line per module: values compared, how many were bit-exact, the worst error and where.
    pub fn text(self) -> str {
        var out = ""
        for name in self.order {
            let s = self.stats[name]
            out += f"{name:<20} {s.count:>8} values  exact {s.exact:>8} ({100.0 * float(s.exact) / float(max(1, s.count)):.2f}%)  max err {s.max_err:.3e}"
            if s.worst != "" { out += f"  [{s.worst}]" }
            out += "\n"
        }
        return out
    }
}

fn _numbers(tokens: list[str]) -> list[float] {
    var out: list[f32] = []
    for t in tokens {
        if t != "" { out.push(float(t)) }
    }
    return out
}

fn _split(line: str) -> tuple[list[float], list[float]] {
    let body = line[2:]
    let at = body.find(" ;")
    return (_numbers(body[:at].split(" ")), _numbers(body[at + 2:].split(" ")))
}

fn _config(words: list[str]) -> tuple[Params, dict[str, float]] {
    let p = x500()
    var extra: dict[str, float] = {}
    for w in words {
        let eq = w.find("=")
        if eq < 0 { continue }
        let key = w[:eq]
        let value = float(w[eq + 1:])
        if key == key.upper() {
            p.set(key, value)
        } else {
            extra[key] = value
        }
    }
    return (p, extra)
}

fn _put(dst: list[f32], at: int, values: list[float], start: int, count: int) -> void {
    for k in 0..count { dst[at + k] = values[start + k] }
}

#: Compare every scenario in the recorded file at `path` and add the scores to `report`.
pub fn compare_file(path: str, report: Report) -> void {
    var kind = ""
    var where = ""
    var row = 0
    var p = x500()
    var extra: dict[str, float] = {}
    var b: list[f32] = zeros32(32)
    var gy: list[f32] = []
    var rc: list[f32] = []
    var ca: list[f32] = []
    var iv: list[int] = []
    var bv: list[bool] = []
    var io: list[f32] = zeros32(inner.IO_SIZE)
    var pc: list[f32] = []
    var ac: list[f32] = []
    var ob: list[bool] = []
    var oo: list[f32] = zeros32(outer.OO_SIZE)
    for line in read_lines(path) {
        if line.starts_with("S ") {
            let words = line.split(" ")
            kind = words[1]
            where = line[2:]
            row = 0
            let (pp, ex) = _config(words[2:])
            p = pp
            extra = ex
            b = zeros32(32)
            if kind == "lpf" {
                loops.lpf_cutoff(b, 0, extra["fs"], extra["fc"])
            } elif kind == "notch" {
                loops.notch_parameters(b, 0, extra["fs"], extra["freq"], extra["bw"])
            } elif kind == "alpha" {
                loops.alpha_time_constant(b, 0, extra["fc"])
            } elif kind == "wrap" {
                row = 0
            } elif kind == "alloc" or kind == "inner" {
                let (c, i, f) = loops.allocator_state(p)
                ca = c
                iv = i
                bv = f
                io = zeros32(inner.IO_SIZE)
                if kind == "inner" {
                    gy = loops.gyro_buffer(p, extra["fs"])
                    rc = loops.rate_buffer(p)
                }
            } else {
                pc = loops.position_buffer(p)
                ac = loops.attitude_buffer(p)
                ob = [false] * outer.OB_SIZE
                ob[outer.OB_DECOUPLE] = p.get_int("MPC_ACC_DECOUPLE") != 0
                oo = zeros32(outer.OO_SIZE)
            }
            continue
        }
        if line.starts_with("K ") {
            let want = _numbers(line[2:].split(" "))
            let n = iv[inner.IV_N]
            let s = report.stat("alloc pinv mix")
            for axis in 0..inner.NUM_AXES {
                for i in 0..n {
                    s.add(
                        ca[inner.CA_MIX + i * inner.NUM_AXES + axis],
                        want[axis * n + i],
                        f"{where} mix[{i},{axis}]"
                    )
                }
            }
            continue
        }
        if not line.starts_with("R ") { continue }
        let (ins, want) = _split(line)
        let at = f"{where} row {row}"
        row += 1
        if kind == "lpf" {
            let y = if ins[0] != 0.0 {
                inner.lpf_reset(b, 0, ins[1])
            } else {
                inner.lpf_apply(b, 0, ins[1])
            }
            report.stat("filter lpf2p").add(y, want[0], at)
        } elif kind == "notch" {
            let y = if b[inner.NF_FREQ] > 0.0 {
                inner.notch_apply(b, 0, ins[0])
            } else {
                round32(ins[0])
            }
            report.stat("filter notch").add(y, want[0], at)
        } elif kind == "alpha" {
            report.stat("filter alpha").add(
                inner.alpha_update_dt(b, 0, ins[0], ins[1]),
                want[0],
                at
            )
        } elif kind == "wrap" {
            report.stat("math wrap_pi").add(outer.wrap_pi(ins[0]), want[0], at)
        } elif kind == "alloc" {
            _put(io, inner.OUT_TORQUE, ins, 0, 3)
            _put(io, inner.IN_THRUST_SP, ins, 3, 3)
            inner.allocator_update(ca, iv, bv, io)
            let s = report.stat("alloc desaturation")
            for i in 0..4 { s.add(ca[inner.CA_SP + i], want[i], f"{at} sp[{i}]") }
            for j in 0..6 {
                s.add(io[inner.OUT_UNALLOC + j], want[4 + j], f"{at} unallocated[{j}]")
            }
            s.add(if bv[inner.BV_ACHIEVED] { 1.0 } else { 0.0 }, want[10], f"{at} achieved")
            let m = report.stat("motor output")
            for i in 0..4 { m.add(io[inner.OUT_MOTORS + i], want[11 + i], f"{at} motor[{i}]") }
            for i in 0..4 { m.add(io[inner.OUT_ESC + i], want[15 + i], f"{at} esc[{i}]") }
        } elif kind == "inner" {
            iv[inner.IV_TS] = int(ins[0])
            bv[inner.BV_ARMED] = ins[1] != 0.0
            bv[inner.BV_LANDED] = ins[2] != 0.0
            _put(io, 0, ins, 3, 9)
            inner.inner_step(gy, rc, ca, iv, bv, io)
            let g = report.stat("inner gyro filters")
            for j in 0..6 { g.add(io[inner.OUT_RATES + j], want[j], f"{at} rates/accel[{j}]") }
            let r = report.stat("inner rate control")
            for j in 0..3 { r.add(io[inner.OUT_TORQUE + j], want[6 + j], f"{at} torque[{j}]") }
            for j in 0..3 { r.add(rc[inner.RC_INT + j], want[9 + j], f"{at} integral[{j}]") }
            let a = report.stat("inner allocation")
            for i in 0..4 { a.add(io[inner.OUT_MOTORS + i], want[12 + i], f"{at} motor[{i}]") }
            for i in 0..4 { a.add(io[inner.OUT_ESC + i], want[16 + i], f"{at} esc[{i}]") }
            for j in 0..6 {
                a.add(io[inner.OUT_UNALLOC + j], want[20 + j], f"{at} unallocated[{j}]")
            }
        } elif kind == "attitude" {
            _put(oo, outer.OO_QD, ins, 0, 4)
            oo[outer.OO_YAWSPEED_SP] = ins[4]
            oo[outer.OI_SP_DT] = ins[5]
            _put(oo, outer.OI_Q, ins, 6, 4)
            outer.attitude_set_setpoint(ac, ob, oo)
            outer.attitude_update(ac, oo)
            let s = report.stat("attitude control")
            s.add(if ob[outer.OB_SP_OK] { 1.0 } else { 0.0 }, want[0], f"{at} accepted")
            for j in 0..3 { s.add(oo[outer.OO_RATE_SP + j], want[1 + j], f"{at} rate_sp[{j}]") }
            for j in 0..4 { s.add(oo[outer.OO_QREF + j], want[4 + j], f"{at} q_ref[{j}]") }
        } elif kind == "outer" {
            _put(oo, 0, ins, 0, outer.OO_VEL_SP)
            if not is_nan(ins[outer.OO_VEL_SP]) {
                outer.update_hover_thrust(pc, oo, ins[outer.OO_VEL_SP])
            }
            outer.outer_step(pc, ac, ob, oo)
            let s = report.stat("outer position")
            s.add(if ob[outer.OB_VALID] { 1.0 } else { 0.0 }, want[0], f"{at} valid")
            for j in 0..9 { s.add(oo[outer.OO_VEL_SP + j], want[1 + j], f"{at} vel/acc/thr[{j}]") }
            s.add(oo[outer.OO_YAW_SP], want[15], f"{at} yaw_sp")
            s.add(oo[outer.OO_YAWSPEED_SP], want[16], f"{at} yawspeed_sp")
            let t = report.stat("outer thrust->attitude")
            for j in 0..4 { t.add(oo[outer.OO_QD + j], want[10 + j], f"{at} q_d[{j}]") }
            t.add(oo[outer.OO_THRUST_Z], want[14], f"{at} thrust_z")
            let a = report.stat("outer attitude")
            a.add(if ob[outer.OB_SP_OK] { 1.0 } else { 0.0 }, want[17], f"{at} accepted")
            for j in 0..3 { a.add(oo[outer.OO_RATE_SP + j], want[18 + j], f"{at} rate_sp[{j}]") }
            for j in 0..4 { a.add(oo[outer.OO_QREF + j], want[21 + j], f"{at} q_ref[{j}]") }
        }
    }
}
