#: Auto-trajectory equivalence against PX4: replays the rows `harness/auto/autoref` recorded from PX4's
#: VelocitySmoothing, HeadingSmoothing, PositionSmoothing, TakeoffHandling, geo and FlightTaskAuto.
from std.io import read_lines
from std.linalg import f32, zeros32
from std.math import fabs, is_nan
from .equiv import Report, Stat
import .motion as mo
import .geo as geo
from .takeoff import Takeoff
from .trajectory import AutoTrajectory, PositionSetpoint, PositionSetpointTriplet, VehicleLocalPosition, HomePosition, auto_params

#: One recorded row: input and output values with the header's names.
pub class Row {
    pub var ins: list[float]
    pub var outs: list[float]
    pub var at: dict[str, int]
    pub var kinds: list[str]

    pub fn init(self, ins: list[float], outs: list[float], at: dict[str, int], kinds: list[str]) {
        self.ins = ins
        self.outs = outs
        self.at = at
        self.kinds = kinds
    }

    #: Input `name` (the `k`-th of that name when it repeats).
    pub fn get(self, name: str, k: int = 0) -> float { return self.ins[self.at[name] + k] }

    #: Input `name` as an int.
    pub fn int_of(self, name: str) -> int { return int(self.get(name)) }

    #: Input `name` as a flag.
    pub fn flag(self, name: str) -> bool { return self.get(name) != 0.0 }
}

fn _numbers(tokens: list[str], prev: list[float]) -> list[float] {
    var out: list[float] = []
    for t in tokens {
        if t == "" { continue }
        if t.starts_with("=") {
            let n = if t == "=" { 1 } else { int(t[1:]) }
            for _k in 0..n { out.push(prev[out.len()]) }
        } else {
            out.push(float(t))
        }
    }
    return out
}

#: Score a float64 output exactly: equal bits (or both NaN) count as exact.
fn _add_double(s: Stat, got: float, want: float, where: str) -> void {
    s.count += 1
    if got == want or is_nan(got) and is_nan(want) {
        s.exact += 1
        return
    }
    var err = 1.0e30
    if not is_nan(got) and not is_nan(want) { err = fabs(got - want) / max(1.0, fabs(want)) }
    if err > s.max_err {
        s.max_err = err
        s.worst = f"{where}: got {got}, PX4 {want}"
    }
}

fn _score(report: Report, name: str, row: Row, got: list[float], where: str) -> void {
    let s = report.stat(name)
    for k in 0..got.len() {
        if row.kinds[k] == "d" {
            _add_double(s, got[k], row.outs[k], f"{where} out {k}")
        } else {
            s.add(got[k], row.outs[k], f"{where} out {k}")
        }
    }
}

fn _vs_row(b: list[f32], r: Row) -> list[float] {
    if r.flag("reset") {
        for i in 0..3 {
            mo.vs_reset(
                b,
                i * mo.VS_SIZE,
                r.get("ra", 3 * i),
                r.get("ra", 3 * i + 1),
                r.get("ra", 3 * i + 2)
            )
        }
    }
    for i in 0..3 {
        let o = i * mo.VS_SIZE
        b[o + mo.VS_MAX_JERK] = if i < 2 { r.get("jxy") } else { r.get("jz") }
        b[o + mo.VS_MAX_ACCEL] = if i < 2 { r.get("axy") } else { r.get("az") }
        b[o + mo.VS_MAX_VEL] = if i < 2 { r.get("vxy") } else { r.get("vz") }
        mo.vs_update_durations(b, o, r.get("vsp", i))
    }
    if r.flag("sync") { mo.vs_time_sync(b, 0, 3) }
    var out: list[float] = []
    for i in 0..3 {
        let o = i * mo.VS_SIZE
        mo.vs_update_traj(b, o, r.get("dt"), r.get("stretch"))
        for slot in [mo.VS_J, mo.VS_A, mo.VS_V, mo.VS_X, mo.VS_T1, mo.VS_T2, mo.VS_T3] {
            out.push(b[o + slot])
        }
    }
    return out
}

fn _hs_row(b: list[f32], r: Row) -> list[float] {
    if r.flag("reset") { mo.hs_reset(b, 0, r.get("rh"), r.get("rr")) }
    b[mo.VS_MAX_ACCEL] = r.get("rate_max")
    b[mo.VS_MAX_JERK] = r.get("acc_max")
    mo.hs_update(b, 0, r.get("sp"), r.get("dt"))
    return [b[mo.VS_V], b[mo.VS_A]]
}

fn _ps_row(b: list[f32], r: Row) -> list[float] {
    let q = mo.PS_SIZE
    if r.flag("reset") {
        let a = [r.get("ra", 0), r.get("ra", 3), r.get("ra", 6)]
        let v = [r.get("ra", 1), r.get("ra", 4), r.get("ra", 7)]
        let x = [r.get("ra", 2), r.get("ra", 5), r.get("ra", 8)]
        for i in 0..3 { mo.vs_reset(b, mo.PS_TRAJ + i * mo.VS_SIZE, a[i], v[i], x[i]) }
    }
    for k in 0..6 { b[mo.PS_ERR_XY + k] = r.get("set", k) }
    for i in 0..3 {
        let o = mo.PS_TRAJ + i * mo.VS_SIZE
        b[o + mo.VS_MAX_JERK] = r.get("jerk")
        b[o + mo.VS_MAX_ACCEL] = if i < 2 { r.get("acc_xy") } else { r.get("acc_z") }
        b[o + mo.VS_MAX_VEL] = if i < 2 { r.get("vel_xy") } else { r.get("vel_z") }
    }
    let force = r.int_of("force")
    if force > 0 {
        let slot = if force == 1 { mo.VS_X } elif force == 2 { mo.VS_V } else { mo.VS_A }
        let n = mo.PS_TRAJ + slot
        for i in 0..3 {
            let v = r.get("fv", i)
            if v == v and fabs(v) < 1.0e38 {
                b[n + i * mo.VS_SIZE] = v
                b[n + i * mo.VS_SIZE + mo.VS_INIT_J - mo.VS_J] = v
            }
        }
    }
    for k in 0..3 { b[q + mo.PI_POS + k] = r.get("pos", k) }
    for k in 0..9 { b[q + mo.PI_WP + k] = r.get("wp", k) }
    for k in 0..3 { b[q + mo.PI_FF + k] = r.get("ff", k) }
    b[q + mo.PI_DT] = r.get("dt")
    mo.ps_generate(b, 0, q, r.flag("single"), r.flag("force_zero"))
    return [b[q + k] for k in mo.PO_JERK..mo.PIO_SIZE]
}

fn _geo_row(r: Row) -> list[float] {
    var d: list[float] = [0.0] * geo.MP_SIZE
    geo.map_init(d, 0, r.get("ref_lat"), r.get("ref_lon"))
    var xy = zeros32(2)
    geo.map_project(d, 0, r.get("lat"), r.get("lon"), xy, 0)
    var ll: list[float] = [0.0, 0.0, 0.0, 0.0]
    geo.map_reproject(d, 0, r.get("x"), r.get("y"), ll, 0)
    geo.waypoint_from_heading_and_distance(
        r.get("lat"),
        r.get("lon"),
        r.get("bearing"),
        r.get("dist"),
        ll,
        2
    )
    let bearing = geo.bearing_to_next_waypoint(
        r.get("ref_lat"),
        r.get("ref_lon"),
        r.get("lat"),
        r.get("lon")
    )
    let dist = geo.distance_to_next_waypoint(
        r.get("ref_lat"),
        r.get("ref_lon"),
        r.get("lat"),
        r.get("lon")
    )
    return [xy[0], xy[1], ll[0], ll[1], ll[2], ll[3], bearing, dist]
}

fn _fill_sp(sp: PositionSetpoint, r: Row, prefix: str) -> void {
    sp.valid = r.flag(prefix + "valid")
    sp.type_ = r.int_of(prefix + "type")
    sp.lat = r.get(prefix + "lat")
    sp.lon = r.get(prefix + "lon")
    sp.alt = r.get(prefix + "alt")
    sp.yaw = r.get(prefix + "yaw")
    sp.acceptance_radius = r.get(prefix + "acceptance_radius")
    sp.cruising_speed = r.get(prefix + "cruising_speed")
    sp.timestamp = r.int_of(prefix + "timestamp")
}

fn _auto_inputs(r: Row) -> tuple[PositionSetpointTriplet, VehicleLocalPosition, HomePosition] {
    let lp = VehicleLocalPosition()
    lp.timestamp = r.int_of("timestamp")
    lp.xy_valid = r.flag("xy_valid")
    lp.z_valid = r.flag("z_valid")
    lp.v_xy_valid = r.flag("v_xy_valid")
    lp.v_z_valid = r.flag("v_z_valid")
    lp.x = r.get("x")
    lp.y = r.get("y")
    lp.z = r.get("z")
    lp.vx = r.get("vx")
    lp.vy = r.get("vy")
    lp.vz = r.get("vz")
    lp.ax = r.get("ax")
    lp.ay = r.get("ay")
    lp.az = r.get("az")
    lp.heading = r.get("heading")
    lp.heading_good_for_control = r.flag("heading_good_for_control")
    lp.delta_xy = [r.get("delta_xy0"), r.get("delta_xy1")]
    lp.xy_reset_counter = r.int_of("xy_reset_counter")
    lp.delta_z = r.get("delta_z")
    lp.z_reset_counter = r.int_of("z_reset_counter")
    lp.delta_vxy = [r.get("delta_vxy0"), r.get("delta_vxy1")]
    lp.vxy_reset_counter = r.int_of("vxy_reset_counter")
    lp.delta_vz = r.get("delta_vz")
    lp.vz_reset_counter = r.int_of("vz_reset_counter")
    lp.delta_heading = r.get("delta_heading")
    lp.heading_reset_counter = r.int_of("heading_reset_counter")
    lp.delta_dist_bottom = r.get("delta_dist_bottom")
    lp.dist_bottom_reset_counter = r.int_of("dist_bottom_reset_counter")
    lp.xy_global = r.flag("xy_global")
    lp.z_global = r.flag("z_global")
    lp.ref_timestamp = r.int_of("ref_timestamp")
    lp.ref_lat = r.get("ref_lat")
    lp.ref_lon = r.get("ref_lon")
    lp.ref_alt = r.get("ref_alt")
    lp.dist_bottom_valid = r.flag("dist_bottom_valid")
    lp.dist_bottom = r.get("dist_bottom")
    let home = HomePosition()
    home.x = r.get("home_x")
    home.y = r.get("home_y")
    home.z = r.get("home_z")
    home.valid_alt = r.flag("home_valid_alt")
    home.valid_lpos = r.flag("home_valid_lpos")
    let t = PositionSetpointTriplet()
    _fill_sp(t.previous, r, "previous.")
    _fill_sp(t.current, r, "current.")
    _fill_sp(t.next, r, "next.")
    return (t, lp, home)
}

#: State for replaying one auto scenario.
class _AutoRun {
    pub var traj: AutoTrajectory
    pub var tk: Takeoff

    fn init(self, params: dict[str, float]) {
        self.traj = AutoTrajectory(params)
        let p = auto_params(params)
        self.tk = Takeoff(p["COM_SPOOLUP_TIME"], p["MPC_TKO_RAMP_T"], p["MPC_Z_VEL_P_ACC"])
    }
}

fn _manual_row(traj: AutoTrajectory, r: Row) -> list[float] {
    let (t, lp, home) = _auto_inputs(r)
    lp.unaided_heading = r.get("unaided_heading")
    lp.hagl_min = r.get("hagl_min")
    lp.hagl_max_z = r.get("hagl_max_z")
    lp.hagl_max_xy = r.get("hagl_max_xy")
    lp.vxy_max = r.get("vxy_max")
    traj.set_manual_control(
        r.int_of("now"),
        r.get("roll"),
        r.get("pitch"),
        r.get("yaw_stick"),
        r.get("throttle"),
        r.flag("stick_valid"),
        r.int_of("stick_gen")
    )
    traj.set_failsafe_flags(r.int_of("fs_gen"), r.flag("fs_lost"))
    traj.set_takeoff_status(r.int_of("tko_gen"), r.get("tilt_limit"))
    traj.set_lpos_setpoint(
        r.int_of("lpsp_ts"),
        r.get("lpsp_vx"),
        r.get("lpsp_vy"),
        r.get("lpsp_vz")
    )
    let (sp, con) = traj.update(
        r.int_of("now"),
        r.int_of("nav_state"),
        t,
        lp,
        home,
        r.int_of("takeoff_state")
    )
    var out: list[float] = []
    for v in sp.position { out.push(v) }
    for v in sp.velocity { out.push(v) }
    for v in sp.acceleration { out.push(v) }
    for v in sp.jerk { out.push(v) }
    out.push(sp.yaw)
    out.push(sp.yawspeed)
    out.push(con.speed_up)
    out.push(con.speed_down)
    out.push(if con.want_takeoff { 1.0 } else { 0.0 })
    out.push(float(traj.landing_gear()))
    out.push(float(traj.task()))
    return out
}

fn _auto_row(run: _AutoRun, r: Row) -> tuple[list[float], list[float]] {
    let (t, lp, home) = _auto_inputs(r)
    let (sp, con) = run.traj.update(
        r.int_of("now"),
        r.int_of("nav_state"),
        t,
        lp,
        home,
        r.int_of("takeoff_state")
    )
    var out: list[float] = []
    for v in sp.position { out.push(v) }
    for v in sp.velocity { out.push(v) }
    for v in sp.acceleration { out.push(v) }
    for v in sp.jerk { out.push(v) }
    out.push(sp.yaw)
    out.push(sp.yawspeed)
    out.push(con.speed_up)
    out.push(con.speed_down)
    out.push(if con.want_takeoff { 1.0 } else { 0.0 })
    out.push(float(run.traj.landing_gear()))
    out.push(float(run.traj.task()))
    run.tk.update_state(
        r.flag("tk_armed"),
        r.flag("tk_landed"),
        r.flag("tk_want"),
        r.get("tk_speed_up"),
        r.flag("tk_skip"),
        r.int_of("now")
    )
    let limit = run.tk.update_ramp(r.get("tk_dt"), r.get("tk_ramp_in"))
    return (out, [float(run.tk.state()), limit])
}

#: Compare every scenario in the recorded file at `path` and add the scores to `report`.
pub fn compare_file(path: str, report: Report) -> void {
    var kind = ""
    var where = ""
    var at: dict[str, int] = {}
    var kinds: list[str] = []
    var row_n = 0
    var prev_in: list[float] = []
    var prev_out: list[float] = []
    var vs = zeros32(3 * mo.VS_SIZE)
    var hs = zeros32(mo.VS_SIZE)
    var ps = zeros32(mo.PS_SIZE + mo.PIO_SIZE)
    var tk = Takeoff(1.0, 3.0, 4.0)
    var run = _AutoRun({})
    for line in read_lines(path) {
        if line.starts_with("S ") {
            let words = line.split(" ")
            kind = words[1]
            where = line[2:]
            row_n = 0
            vs = zeros32(3 * mo.VS_SIZE)
            hs = zeros32(mo.VS_SIZE)
            hs[mo.VS_MAX_VEL] = 6.283185307179586
            ps = zeros32(mo.PS_SIZE + mo.PIO_SIZE)
            if kind == "auto" or kind == "manual" {
                var params: dict[str, float] = {}
                for w in words[3:] {
                    let eq = w.find("=")
                    if eq > 0 { params[w[:eq]] = float(w[eq + 1:]) }
                }
                run = _AutoRun(params)
            }
            continue
        }
        if line.starts_with("H ") {
            at = {}
            kinds = []
            let parts = line[2:].split(" ;")
            var k = 0
            for t in parts[0].split(" ") {
                if t == "" { continue }
                let name = t[:t.len() - 2]
                if name not in at { at[name] = k }
                k += 1
            }
            for t in parts[1].split(" ") {
                if t != "" { kinds.push(t[t.len() - 1:]) }
            }
            continue
        }
        if not line.starts_with("R ") { continue }
        let body = line[2:]
        let cut = body.find(" ;")
        let r = Row(
            _numbers(body[:cut].split(" "), prev_in),
            _numbers(body[cut + 2:].split(" "), prev_out),
            at,
            kinds
        )
        prev_in = r.ins
        prev_out = r.outs
        let place = f"{where} row {row_n}"
        row_n += 1
        if kind == "vs" {
            _score(report, "velocity smoothing", r, _vs_row(vs, r), place)
        } elif kind == "hs" {
            _score(report, "heading smoothing", r, _hs_row(hs, r), place)
        } elif kind == "ps" {
            _score(report, "position smoothing", r, _ps_row(ps, r), place)
        } elif kind == "takeoff" {
            if row_n == 1 { tk = Takeoff(r.get("spool"), r.get("ramp"), r.get("gain")) }
            tk.update_state(
                r.flag("armed"),
                r.flag("landed"),
                r.flag("want"),
                r.get("vz"),
                r.flag("skip"),
                r.int_of("now")
            )
            let limit = tk.update_ramp(r.get("dt"), r.get("vz"))
            _score(report, "takeoff", r, [float(tk.state()), limit], place)
        } elif kind == "geo" {
            _score(report, "geo", r, _geo_row(r), place)
        } elif kind == "auto" {
            let (out, tko) = _auto_row(run, r)
            let n = out.len()
            let s = report.stat("auto task")
            for k in 0..n { s.add(out[k], r.outs[k], f"{place} out {k}") }
            let t = report.stat("auto takeoff")
            for k in 0..2 { t.add(tko[k], r.outs[n + k], f"{place} tk {k}") }
        } elif kind == "manual" {
            let out = _manual_row(run.traj, r)
            let s = report.stat("manual tasks")
            for k in 0..out.len() { s.add(out[k], r.outs[k], f"{place} out {k}") }
        }
    }
}
