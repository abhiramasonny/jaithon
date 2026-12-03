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
        self.groups = [Group("state"), Group("position"), Group("covariance"), Group("flags"), Group("output")]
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
    for i in 0..25 { gs[0].add(round32(e.f[ekf.F_ST + i]), round32(w[2 + i]), f"update {at} state[{i}]") }
    gs[1].add(e.d[ekf.D_GPOS] * 57.29577951308232, w[27], f"update {at} lat")
    gs[1].add(e.d[ekf.D_GPOS + 1] * 57.29577951308232, w[28], f"update {at} lon")
    gs[1].add(round32(e.f[ekf.F_GPOS_ALT]), round32(w[29]), f"update {at} alt")
    for i in 0..24 { gs[2].add(round32(e.f[ekf.F_P + 25 * i]), round32(w[30 + i]), f"update {at} P[{i}]") }
    gs[3].add(float(e.bits(ekf.B_CS, 52)), w[54], f"update {at} control status")
    gs[3].add(float(e.bits(ekf.B_FS, 12)), w[55], f"update {at} fault status")
    gs[3].add(float(e.bits(ekf.B_IE, 19)), w[56], f"update {at} information events")
    for i in 0..6 { gs[3].add(float(e.n[ekf.N_RC + i]), w[57 + i], f"update {at} reset count {i}") }
}

fn _cmp_output(e: Estimator, w: list[float], r: TapeReport, at: int) -> void {
    ekf.ekf_output(e.f, e.d, e.n, e.b)
    let g = r.groups[4]
    for i in 0..7 { g.add(round32(e.f[ekf.F_IN + 25 + i]), round32(w[i]), f"imu {at} output[{i}]") }
    g.add(e.d[ekf.D_IN + 4], w[7], f"imu {at} output lat")
    g.add(e.d[ekf.D_IN + 5], w[8], f"imu {at} output lon")
    g.add(round32(e.f[ekf.F_IN + 24]), round32(w[9]), f"imu {at} output alt")
}

#: Replay `tape` (ekfref's input calls) through JaiPX4 and score it against `out` (PX4's outputs).
#: `max_updates` limits the run (0 for the whole tape).
pub fn compare_tape(tape: str, out: str, max_updates: int) -> TapeReport {
    let r = TapeReport()
    let e = Estimator()
    let tl = read_lines(tape)
    let ol = read_lines(out)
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
            e.set_imu(int(v[0]), [v[1], v[2], v[3]], [v[4], v[5], v[6]], v[7], v[8], [_bit(v[9]), _bit(v[10]), _bit(v[11])])
            _cmp_output(e, _nums(ol[oi]), r, r.imu)
            oi += 1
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
            e.set_gps(int(parts[1]), float(parts[2]), float(parts[3]), fl, [int(v[10]), int(v[11]), int(v[20])], [_bit(v[13]), _bit(v[14]), _bit(v[18]), _bit(v[19])])
        } elif kind == "F" {
            let parts = line.split(" ")
            let on = parts[2] == "1"
            if parts[1] == "in_air" { e.set_in_air(on) } elif parts[1] == "at_rest" { e.set_at_rest(on) }
        } elif kind == "U" {
            let ok = e.update()
            _cmp_out(e, _nums(ol[oi]), ok, r, r.updates)
            oi += 1
            r.updates += 1
            if max_updates > 0 and r.updates >= max_updates { return r }
        }
    }
    return r
}
