#: EKF2 equivalence against PX4: replays a tape of Ekf input calls recorded by `harness/ekf/ekfref` through
#: JaiPX4 and compares every output line PX4 printed (state, position, covariance diagonal, flags, output predictor).
from std.io import read_lines
from std.linalg import round32
from std.math import is_nan, fabs
from .estimator import Estimator
import .ekf as ekf

#: Agreement of one output group with PX4's: values compared, bit-exact matches, worst error and the first mismatch.
pub class Group {
    pub var name: str
    pub var count: int
    pub var exact: int
    pub var max_err: float
    pub var first: str

    pub fn init(self, name: str) {
        self.name = name
        self.count = 0
        self.exact = 0
        self.max_err = 0.0
        self.first = ""
    }

    #: Score one value; the error is relative above magnitude 1 and absolute below, NaN matches NaN only.
    pub fn add(self, got: float, want: float, where: str) -> void {
        self.count += 1
        if got == want or is_nan(got) and is_nan(want) {
            self.exact += 1
            return
        }
        var err = 1.0e30
        if not is_nan(got) and not is_nan(want) and fabs(want) < 1.0e30 and fabs(got) < 1.0e30 {
            err = fabs(got - want) / max(1.0, fabs(want))
        }
        if err > self.max_err { self.max_err = err }
        if self.first == "" { self.first = f"{where}: got {got}, PX4 {want}" }
    }
}

#: Scores per output group for one tape.
pub class TapeReport {
    pub var groups: list[Group]
    pub var updates: int
    pub var imu: int

    pub fn init(self) {
        self.groups = [
            Group("state"),
            Group("position"),
            Group("covariance"),
            Group("flags"),
            Group("output"),
            Group("aid"),
        ]
        self.updates = 0
        self.imu = 0
    }

    #: True when every compared value was bit-exact.
    pub fn exact(self) -> bool {
        for g in self.groups {
            if g.exact != g.count { return false }
        }
        return true
    }

    #: One line per group.
    pub fn text(self) -> str {
        var out = f"{self.imu} IMU samples, {self.updates} filter updates\n"
        for g in self.groups {
            out += f"  {g.name:<11} {g.count:>9} values  exact {g.exact:>9} ({100.0 * float(g.exact) / float(max(1, g.count)):.3f}%)  max err {g.max_err:.3e}"
            if g.first != "" { out += f"  first: {g.first}" }
            out += "\n"
        }
        return out
    }
}

fn _nums(line: str) -> list[float] {
    var out: list[float] = []
    let parts = line.split(" ")
    for i in 1..parts.len() {
        if parts[i] != "" { out.push(float(parts[i])) }
    }
    return out
}

fn _bit(v: float) -> bool { return v != 0.0 }

fn _cmp_out(e: Estimator, w: list[float], ok: bool, r: TapeReport, at: int) -> void {
    let gs = r.groups
    gs[3].add(if ok { 1.0 } else { 0.0 }, w[0], f"update {at} ok")
    gs[3].add(float(e.n[ekf.N_TDELAYED]), w[1], f"update {at} time")
    for i in 0..25 {
        gs[0].add(round32(e.f[ekf.F_ST + i]), round32(w[2 + i]), f"update {at} state[{i}]")
    }
    gs[1].add(e.d[ekf.D_GPOS] * 57.29577951308232, w[27], f"update {at} lat")
    gs[1].add(e.d[ekf.D_GPOS + 1] * 57.29577951308232, w[28], f"update {at} lon")
    gs[1].add(round32(e.f[ekf.F_GPOS_ALT]), round32(w[29]), f"update {at} alt")
    for i in 0..24 {
        gs[2].add(round32(e.f[ekf.F_P + 25 * i]), round32(w[30 + i]), f"update {at} P[{i}]")
    }
    gs[3].add(float(e.bits(ekf.B_CS, 52)), w[54], f"update {at} control status")
    gs[3].add(float(e.bits(ekf.B_FS, 12)), w[55], f"update {at} fault status")
    gs[3].add(float(e.bits(ekf.B_IE, 19)), w[56], f"update {at} information events")
    for i in 0..6 { gs[3].add(float(e.n[ekf.N_RC + i]), w[57 + i], f"update {at} reset count {i}") }
    if w.len() > 63 { _cmp_aid(e, w, gs[5], at) }
}

fn _cmp_aid(e: Estimator, w: list[float], g: Group, at: int) -> void {
    let names = ["airspeed", "sideslip"]
    let rep = [0.0] * ekf.AR_SIZE
    for k in 0..2 {
        ekf.ekf_aid_report(e.f, e.d, e.n, e.b, ekf.A_ASPD + k, rep)
        let o = 63 + 5 * k
        let s = names[k]
        g.add(round32(rep[ekf.AR_INNOV]), round32(w[o]), f"update {at} {s} innovation")
        g.add(round32(rep[ekf.AR_IVAR]), round32(w[o + 1]), f"update {at} {s} innovation variance")
        g.add(round32(rep[ekf.AR_TR]), round32(w[o + 2]), f"update {at} {s} test ratio")
        g.add(rep[ekf.AR_REJECTED], w[o + 3], f"update {at} {s} rejected")
        g.add(rep[ekf.AR_FUSED], w[o + 4], f"update {at} {s} fused")
    }
    g.add(round32(e.f[ekf.F_GSF + ekf.GSF_TAS]), round32(w[73]), f"update {at} gsf airspeed")
    g.add(round32(e.f[ekf.F_GSF + ekf.GSF_YAW]), round32(w[74]), f"update {at} gsf yaw")
    g.add(
        round32(e.f[ekf.F_GSF + ekf.GSF_YAW_VAR]),
        round32(w[75]),
        f"update {at} gsf yaw variance"
    )
}

fn _cmp_output(e: Estimator, w: list[float], r: TapeReport, at: int) -> void {
    ekf.ekf_output(e.f, e.d, e.n, e.b)
    let g = r.groups[4]
    for i in 0..7 { g.add(round32(e.f[ekf.F_IN + 25 + i]), round32(w[i]), f"imu {at} output[{i}]") }
    g.add(e.d[ekf.D_IN + 4], w[7], f"imu {at} output lat")
    g.add(e.d[ekf.D_IN + 5], w[8], f"imu {at} output lon")
    g.add(round32(e.f[ekf.F_IN + 24]), round32(w[9]), f"imu {at} output alt")
}

fn _out_index(lines: list[str], tag: str) -> dict[int, str] {
    var m: dict[int, str] = {}
    for line in lines {
        if line.starts_with(tag) {
            let sp = line.find(" ", 2)
            m[int(line[2:sp])] = "X" + line[sp:]
        }
    }
    return m
}

#: Replay `tape` (ekfref's input calls) through JaiPX4 and score it against `out` (PX4's outputs: every line, or
#: a thinned file whose `o <update>` and `y <imu sample>` lines carry their index). `max_updates` limits the run
#: (0 for the whole tape).
pub fn compare_tape(tape: str, out: str, max_updates: int) -> TapeReport {
    let r = TapeReport()
    let e = Estimator()
    let tl = read_lines(tape)
    let ol = read_lines(out)
    let sparse = ol.len() > 0 and (ol[0].starts_with("o ") or ol[0].starts_with("y "))
    let om = _out_index(ol, "o ")
    let ym = _out_index(ol, "y ")
    var oi = 0
    for line in tl {
        if line == "" { continue }
        let kind = line[0]
        if kind == "P" {
            let parts = line.split(" ")
            e.set_param(parts[1], float(parts[2]))
            ekf.ekf_params_changed(e.f)
        } elif kind == "I" {
            let v = _nums(line)
            e.set_imu(
                int(v[0]),
                [v[1], v[2], v[3]],
                [v[4], v[5], v[6]],
                v[7],
                v[8],
                [_bit(v[9]), _bit(v[10]), _bit(v[11])]
            )
            if not sparse {
                _cmp_output(e, _nums(ol[oi]), r, r.imu)
                oi += 1
            } elif r.imu in ym {
                _cmp_output(e, _nums(ym[r.imu]), r, r.imu)
            }
            r.imu += 1
        } elif kind == "M" {
            let v = _nums(line)
            e.set_mag(int(v[0]), [v[1], v[2], v[3]], _bit(v[4]))
        } elif kind == "B" {
            let v = _nums(line)
            e.set_baro(int(v[0]), v[1], _bit(v[2]))
        } elif kind == "G" {
            let parts = line.split(" ")
            let v = _nums(line)
            let fl = [v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[12], v[15], v[16], v[17], 0.0]
            e.set_gps(
                int(parts[1]),
                float(parts[2]),
                float(parts[3]),
                fl,
                [int(v[10]), int(v[11]), int(v[20])],
                [_bit(v[13]), _bit(v[14]), _bit(v[18]), _bit(v[19])]
            )
        } elif kind == "A" {
            let v = _nums(line)
            e.set_airspeed(int(v[0]), v[1], v[2])
        } elif kind == "F" {
            let parts = line.split(" ")
            let on = parts[2] == "1"
            if parts[1] == "in_air" {
                e.set_in_air(on)
            } elif parts[1] == "at_rest" {
                e.set_at_rest(on)
            } elif parts[1] == "fixed_wing" {
                e.set_fixed_wing(on)
            } elif parts[1] == "in_transition" {
                e.set_in_transition(on)
            }
        } elif kind == "U" {
            let ok = e.update()
            if not sparse {
                _cmp_out(e, _nums(ol[oi]), ok, r, r.updates)
                oi += 1
            } elif r.updates in om {
                _cmp_out(e, _nums(om[r.updates]), ok, r, r.updates)
            }
            r.updates += 1
            if max_updates > 0 and r.updates >= max_updates { return r }
        }
    }
    return r
}

#: Load the input calls of `tape` into `e`'s buffers (after the state, see `ekf.TAPE_D`) for `ekf.ekf_run_tape`;
#: parameter lines are applied directly. Returns the number of records and of IMU samples.
pub fn load_tape(e: Estimator, tape: str) -> tuple[int, int] {
    let lines = read_lines(tape)
    var count = 0
    for line in lines {
        if line != "" and line[0] != "P" and line[0] != "X" { count += 1 }
    }
    let d = [0.0] * (ekf.D_SIZE + ekf.TAPE_D * count)
    for i in 0..ekf.D_SIZE { d[i] = e.d[i] }
    let n = [0] * (ekf.N_SIZE + ekf.TAPE_N * count)
    for i in 0..ekf.N_SIZE { n[i] = e.n[i] }
    var k = 0
    var imu = 0
    for line in lines {
        if line == "" or line[0] == "X" { continue }
        let kind = line[0]
        if kind == "P" {
            let parts = line.split(" ")
            e.set_param(parts[1], float(parts[2]))
            ekf.ekf_params_changed(e.f)
            continue
        }
        let ni = ekf.N_SIZE + ekf.TAPE_N * k
        let di = ekf.D_SIZE + ekf.TAPE_D * k
        k += 1
        if kind == "U" {
            n[ni] = 7
            continue
        }
        if kind == "F" {
            let parts = line.split(" ")
            let kinds: dict[str, int] = {
                "in_air": 5,
                "at_rest": 6,
                "fixed_wing": 9,
                "in_transition": 10,
            }
            n[ni] = kinds[parts[1]]
            n[ni + 5] = int(parts[2])
            continue
        }
        let v = _nums(line)
        n[ni + 1] = int(v[0])
        if kind == "I" {
            n[ni] = 1
            imu += 1
            for j in 0..8 { d[di + j] = round32(v[1 + j]) }
            for j in 0..3 { n[ni + 5 + j] = int(v[9 + j]) }
        } elif kind == "A" {
            n[ni] = 8
            d[di] = round32(v[1])
            d[di + 1] = round32(v[2])
        } elif kind == "M" {
            n[ni] = 2
            for j in 0..3 { d[di + j] = round32(v[1 + j]) }
            n[ni + 5] = int(v[4])
        } elif kind == "B" {
            n[ni] = 3
            d[di] = round32(v[1])
            n[ni + 5] = int(v[2])
        } elif kind == "G" {
            n[ni] = 4
            let parts = line.split(" ")
            let fl = [v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[12], v[15], v[16], v[17], 0.0]
            for j in 0..12 { d[di + j] = round32(fl[j]) }
            d[di + 12] = float(parts[2])
            d[di + 13] = float(parts[3])
            n[ni + 2] = int(v[10])
            n[ni + 3] = int(v[11])
            n[ni + 4] = int(v[20])
            n[ni + 5] = int(v[13])
            n[ni + 6] = int(v[14])
            n[ni + 7] = int(v[18])
            n[ni + 8] = int(v[19])
        }
    }
    e.d = d
    e.n = n
    return (count, imu)
}
