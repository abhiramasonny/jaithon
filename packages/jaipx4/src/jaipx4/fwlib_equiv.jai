#: Fixed-wing library equivalence against PX4: replays the rows `harness/fwlib/fwref` recorded from PX4's TECS,
#: NPFG and PerformanceModel through JaiPX4 and scores every output.
from std.io import read_lines
from std.linalg import f32, zeros32
from .equiv import Report
import .tecs as te
import .npfg as ng
import .fw_perf as pf
import .fw_ctrl as fc
import .fw_lat_lon as fl

#: One recorded row: input and output values with the header's names.
class _Row {
    pub var ins: list[float]
    pub var outs: list[float]
    pub var at: dict[str, int]

    pub fn init(self, ins: list[float], outs: list[float], at: dict[str, int]) {
        self.ins = ins
        self.outs = outs
        self.at = at
    }

    pub fn get(self, name: str) -> float { return self.ins[self.at[name]] }

    pub fn int_of(self, name: str) -> int { return int(self.get(name)) }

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

#: Apply the 23 TECS setter values in fwref's order.
pub fn tecs_apply_settings(t: te.Tecs, s: list[float]) -> void {
    t.set_max_climb_rate(s[0])
    t.set_max_sink_rate(s[1])
    t.set_min_sink_rate(s[2])
    t.set_equivalent_airspeed_trim(s[3])
    t.set_equivalent_airspeed_max(s[4])
    t.set_throttle_damp(s[5])
    t.set_integrator_gain_throttle(s[6])
    t.set_integrator_gain_pitch(s[7])
    t.set_throttle_slewrate(s[8])
    t.set_vertical_accel_limit(s[9])
    t.set_roll_throttle_compensation(s[10])
    t.set_pitch_damping(s[11])
    t.set_altitude_error_time_constant(s[12])
    t.set_fast_descend_altitude_error(s[13])
    t.set_altitude_rate_ff(s[14])
    t.set_airspeed_error_time_constant(s[15])
    t.set_ste_rate_time_const(s[16])
    t.set_seb_rate_ff_gain(s[17])
    t.set_level_flight_pitch(s[18])
    t.set_speed_weight(s[19])
    t.set_load_factor(s[20])
    t.set_equivalent_airspeed_min(s[21])
    t.set_equivalent_airspeed_stall(s[22])
}

fn _tecs_row(t: te.Tecs, r: _Row) -> list[float] {
    let base = r.at["max_climb"]
    tecs_apply_settings(t, [r.ins[base + k] for k in 0..23])
    t.enable_airspeed(r.flag("airspeed"))
    t.set_detect_underspeed_enabled(r.flag("underspeed_on"))
    if r.flag("reset_integrals") { t.reset_integrals() }
    if r.flag("alt_step") { t.handle_alt_step(r.get("alt"), r.get("alt_rate")) }
    let a = r.at["alt"]
    for k in 0..15 { t.f[te.TI_ALT + k] = r.ins[a + k] }
    t.i[te.TT_NOW] = r.int_of("now")
    te.tecs_update(t.f, t.i, t.b)
    var out = [
        t.pitch_setpoint(),
        t.throttle_setpoint(),
        t.underspeed_ratio(),
        t.altitude_error_time_constant(),
    ]
    for v in t.status() { out.push(v) }
    return out
}

fn _parts_row(f: list[f32], b: list[bool], r: _Row) -> list[float] {
    let part = r.int_of("part")
    let dt = r.get("dt")
    if part == 0 { te.tecs_af_initialize(f, r.get("eas"), r.get("trim"), r.flag("sensor")) }
    if part == 1 {
        te.tecs_af_update(f, dt, r.get("eas"), r.get("eas_rate"), r.get("trim"), r.flag("sensor"))
    }
    if part == 2 { te.tecs_ref_initialize(f, b, r.get("in_alt"), r.get("in_rate")) }
    if part == 3 {
        let o = r.at["r_climb_tgt"]
        for k in 0..5 { f[te.TR_CLIMB_TGT + k] = r.ins[o + k] }
        te.tecs_ref_update(
            f,
            b,
            dt,
            r.get("sp_alt"),
            r.get("sp_rate"),
            r.get("in_alt"),
            r.get("in_rate")
        )
    }
    if part == 4 or part == 5 {
        let p = r.at["max_sink"]
        for k in 0..29 { f[te.TP_MAX_SINK + k] = r.ins[p + k] }
        let c = r.at["cs_alt"]
        for k in 0..8 { f[te.CS_ALT + k] = r.ins[c + k] }
        b[te.TB_AIRSPEED] = r.flag("f_airspeed")
        b[te.TB_UNDERSPEED] = r.flag("f_underspeed")
        if part == 4 { te.tecs_control_initialize(f, b) } else { te.tecs_control_update(f, b, dt) }
    }
    if part == 6 { te.tecs_reset_integrals(f) }
    var out: list[float] = [
        f[te.TF_SPEED],
        f[te.TF_RATE],
        f[te.TM_ALT + te.MV_X],
        f[te.TM_ALT + te.MV_V],
        f[te.TM_HR_DIRECT],
        f[te.TC_PITCH_SP],
        f[te.TC_THR_SP],
        f[te.TC_UNDERSPEED],
    ]
    for k in te.TD_ALT_RATE..te.TD_THR_I + 1 { out.push(f[k]) }
    return out
}

fn _npfg_row(f: list[f32], b: list[bool], r: _Row) -> tuple[list[float], list[float], list[float]] {
    let period = r.get("period")
    let damping = r.get("damping")
    ng.npfg_configure(f, period, damping, r.get("roll_tc"), r.get("sw_mult"), r.get("safety"))
    b[ng.NB_PERIOD_LB] = r.flag("lb")
    b[ng.NB_PERIOD_UB] = r.flag("ub")
    ng.npfg_set_heading_gain(f, damping, period)
    let o = r.at["px"]
    for k in 0..11 { f[ng.NI_POS + k] = r.ins[o + k] }
    ng.npfg_guide(f, b)
    let guide = [
        f[ng.NG_COURSE],
        f[ng.NG_LAT_FF],
        f[ng.NG_FEAS],
        f[ng.NG_FEAS_TRACK],
        f[ng.NG_TRACK_ERR],
        f[ng.NG_TEB],
        f[ng.NG_ADAPTED],
        ng.npfg_switch_distance(f, 500.0),
        ng.npfg_switch_distance(f, r.get("radius_q")),
    ]
    let bearing = r.get("map_bearing")
    let wx = r.get("wx")
    let wy = r.get("wy")
    let mapper = [
        ng.npfg_course_to_heading(bearing, wx, wy, r.get("map_as")),
        ng.npfg_min_airspeed(bearing, wx, wy, r.get("map_as_max"), r.get("map_min_gs")),
    ]
    let heading = [ng.npfg_control_heading(f, r.get("hc_sp"), r.get("hc_heading"), r.get("hc_as"))]
    return (guide, mapper, heading)
}

fn _perf_row(f: list[f32], r: _Row) -> list[float] {
    var params: dict[str, float] = {}
    for name in pf.PERF_PARAM_NAMES { params[name] = r.get(name) }
    pf.perf_set_params(f, params)
    if r.flag("set_fuel") { pf.perf_set_fuel_fraction(f, r.get("fuel")) }
    let rho = r.get("rho")
    let load = r.get("load")
    let flaps = r.get("flaps")
    return [pf.perf_max_climb_rate(f, rho), pf.perf_min_sink_rate(f, rho), pf.perf_weight_ratio(f), pf.perf_trim_throttle(f, r.get("thr_min"), r.get("thr_max"), r.get("aspd"), rho), pf.perf_density_throttle_scale(f, rho), pf.perf_trim_airspeed(f), pf.perf_min_airspeed(f, load, flaps), pf.perf_stall_airspeed(f, load, flaps), pf.perf_max_airspeed(f), if pf.perf_sanity_checks(f) {
        1.0
    } else {
        0.0
    }, if pf.perf_fuel_compensation(f) {
        1.0
    } else {
        0.0
    }, pf.perf_fuel_fraction(r.int_of("percent"), r.get("remaining"), r.get("capacity"), r.get("consumed"))]
}

fn _set3(f: list[f32], at: int, r: _Row, prefix: str) -> void {
    f[at] = r.get(prefix + "r")
    f[at + 1] = r.get(prefix + "p")
    f[at + 2] = r.get(prefix + "y")
}

fn _frate_row(f: list[f32], b: list[bool], io: list[f32], r: _Row) -> list[float] {
    _set3(f, 0, r, "p_")
    _set3(f, 3, r, "i_")
    _set3(f, 6, r, "d_")
    _set3(f, 12, r, "imax_")
    _set3(f, fc.FW_GAIN_FF, r, "ff_")
    _set3(f, fc.FW_TRIM, r, "trim_")
    _set3(f, fc.FW_DTRIM_VMIN, r, "dtmin_")
    _set3(f, fc.FW_DTRIM_VMAX, r, "dtmax_")
    f[fc.FW_ASP_TRIM] = r.get("asp_trim")
    f[fc.FW_ASP_MIN] = r.get("asp_min")
    f[fc.FW_ASP_MAX] = r.get("asp_max")
    f[fc.FW_ASP_STALL] = r.get("asp_stall")
    f[fc.FW_RLL_TO_YAW] = r.get("rll_to_yaw")
    f[fc.FW_ASP_FILTER + 1] = 1.0
    fc.gc_set_min(f, r.get("gc_min"))
    b[fc.FB_USE_AIRSPD] = r.flag("use_airspd")
    b[fc.FB_SCALE_EN] = r.flag("scale_en")
    b[fc.FB_GC_EN] = r.flag("gc_en")
    b[fc.FB_BAT_EN] = r.flag("bat_en")
    b[fc.FB_TAILSITTER] = r.flag("tailsitter")
    b[fc.FB_VTOL_HOVER] = r.flag("vtol_hover")
    b[fc.FB_LANDED] = r.flag("landed")
    b[fc.FB_IN_FW] = r.flag("in_fw")
    b[fc.FB_RATES_EN] = r.flag("rates_en")
    b[fc.FB_ATT_EN] = r.flag("att_en")
    b[fc.FB_MANUAL] = r.flag("manual")
    b[fc.FB_LOCKED] = r.flag("locked")
    b[fc.FB_RESET_IN] = r.flag("reset_in")
    b[fc.FB_UPDATED0] = r.flag("upd0")
    b[fc.FB_UPDATED1] = r.flag("upd1")
    b[fc.FB_DIFFTHR] = r.flag("diff_r")
    b[fc.FB_DIFFTHR + 1] = r.flag("diff_p")
    b[fc.FB_DIFFTHR + 2] = r.flag("diff_y")
    b[fc.FB_ACRO_YAW] = r.flag("acro_yaw")
    _set3(io, fc.IR_RATES, r, "rate_")
    _set3(io, fc.IR_ACCEL, r, "accel_")
    _set3(io, fc.IR_RATE_SP, r, "sp_")
    io[fc.IR_THRUST] = r.get("thrust")
    io[fc.IR_DT] = r.get("dt")
    io[fc.IR_AIRSPEED] = r.get("cas")
    io[fc.IR_BATTERY] = r.get("battery")
    _set3(io, fc.IR_UNALLOC0, r, "un0_")
    _set3(io, fc.IR_UNALLOC1, r, "un1_")
    io[fc.IR_ACRO_YAW] = r.get("acro_yaw_in")
    _set3(io, fc.IR_TORQUE_IN, r, "tq_in_")
    fc.fw_rate_step(f, b, io)
    var out: list[float] = []
    for k in 0..15 { out.push(io[fc.OR_TORQUE + k]) }
    return out
}

fn _fatt_row(f: list[f32], b: list[bool], io: list[f32], r: _Row) -> list[float] {
    f[fc.FW_ASP_STALL] = r.get("asp_stall")
    f[fc.FW_ASP_TRIM] = r.get("asp_trim")
    f[fc.FW_ASP_MAX] = r.get("asp_max")
    fc.att_set_gains(f, r.get("r_tc"), r.get("p_tc"))
    f[fc.FW_R_RMAX] = r.get("r_rmax")
    f[fc.FW_P_RMAX_NEG] = r.get("p_rmax_neg")
    f[fc.FW_P_RMAX_POS] = r.get("p_rmax_pos")
    f[fc.FW_Y_RMAX] = r.get("y_rmax")
    f[fc.FW_MAN_YR_MAX] = r.get("man_yr_max")
    fc.wheel_configure(
        f,
        r.get("wr_p"),
        r.get("wr_i"),
        r.get("wr_ff"),
        r.get("wr_imax"),
        r.get("w_rmax")
    )
    for k in 0..4 { f[fc.FW_QMC + k] = r.get(f"qmc{k}") }
    b[fc.FB_USE_AIRSPD] = r.flag("use_airspd")
    b[fc.FB_RATES_EN] = r.flag("rates_en")
    b[fc.FB_ATT_EN] = r.flag("att_en")
    b[fc.FB_IN_FW] = r.flag("in_fw")
    b[fc.FB_LANDED] = r.flag("landed")
    b[fc.FB_MANUAL] = r.flag("manual")
    b[fc.FB_AUTOTUNE] = r.flag("autotune")
    b[fc.FB_TAILSITTER] = r.flag("tailsitter")
    b[fc.FB_VTOL_HOVER] = r.flag("vtol_hover")
    b[fc.FB_WHEEL_ON] = r.flag("wheel_on")
    for k in 0..4 { io[fc.IA_Q + k] = r.get(f"q{k}") }
    for k in 0..4 { io[fc.IA_QSP + k] = r.get(f"qsp{k}") }
    io[fc.IA_AIRSPEED] = r.get("cas")
    io[fc.IA_RHO] = r.get("rho")
    io[fc.IA_MAN_YAW] = r.get("man_yaw")
    for k in 0..3 { io[fc.IA_AUTOTUNE + k] = r.get(f"at{k}") }
    io[fc.IA_RUNWAY_YAW] = r.get("runway_yaw")
    io[fc.IA_NUDGE] = r.get("nudge")
    io[fc.IA_GS] = r.get("gs")
    io[fc.IA_BODY_YAW_RATE] = r.get("body_yaw_rate")
    io[fc.IA_DT] = r.get("dt")
    fc.fw_att_step(f, b, io)
    var out: list[float] = []
    for k in 0..3 { out.push(io[fc.OA_RATE_SP + k]) }
    out.push(io[fc.OA_WHEEL])
    for k in 0..3 { out.push(io[fc.OA_ERR + k]) }
    out.push(io[fc.OA_V])
    out.push(io[fc.OA_YAW])
    out.push(io[fc.OA_PUBLISHED])
    out.push(if b[fc.FB_RESET_OUT] { 1.0 } else { 0.0 })
    return out
}

let _FLAT_FLOATS: list[tuple[int, str]] = [
    (fl.X_Z, "z"),
    (fl.X_VX, "vx"),
    (fl.X_VY, "vy"),
    (fl.X_VZ, "vz"),
    (fl.X_REF_ALT, "ref_alt"),
    (fl.X_EVH, "evh"),
    (fl.X_DIST_BOTTOM, "dist_bottom"),
    (fl.X_RHO, "rho"),
    (fl.X_FLAPS, "flaps"),
    (fl.X_Q, "q0"),
    (fl.X_Q + 1, "q1"),
    (fl.X_Q + 2, "q2"),
    (fl.X_Q + 3, "q3"),
    (fl.X_CAS, "cas"),
    (fl.X_TAS, "tas"),
    (fl.X_WN, "wn"),
    (fl.X_WE, "we"),
    (fl.X_LS_ALT, "ls_alt"),
    (fl.X_LS_HRATE, "ls_hrate"),
    (fl.X_LS_EAS, "ls_eas"),
    (fl.X_LS_PITCH, "ls_pitch"),
    (fl.X_LS_THR, "ls_thr"),
    (fl.X_LAT_COURSE, "lat_course"),
    (fl.X_LAT_AIRSPEED_DIR, "lat_airspeed_dir"),
    (fl.X_LAT_ACCEL, "lat_accel"),
    (fl.X_LCFG, "lcfg_pitch_min"),
    (fl.X_LCFG + 1, "lcfg_pitch_max"),
    (fl.X_LCFG + 2, "lcfg_thr_min"),
    (fl.X_LCFG + 3, "lcfg_thr_max"),
    (fl.X_LCFG + 4, "lcfg_climb"),
    (fl.X_LCFG + 5, "lcfg_sink"),
    (fl.X_LCFG + 6, "lcfg_weight"),
    (fl.X_LATCFG_ACCEL_MAX, "latcfg_accel_max"),
]

let _FLAT_INTS: list[tuple[int, str]] = [
    (fl.XI_NOW, "now"),
    (fl.XI_HRT_NOW, "hrt_now"),
    (fl.XI_Z_GLOBAL, "z_global"),
    (fl.XI_DIST_BOTTOM_VALID, "dist_bottom_valid"),
    (fl.XI_Z_RESET, "z_reset_counter"),
    (fl.XI_AIR_DATA_UPDATED, "air_data_updated"),
    (fl.XI_LANDED_UPDATED, "landed_updated"),
    (fl.XI_LANDED, "landed"),
    (fl.XI_VTYPE_FW, "vtype_fw"),
    (fl.XI_IN_TRANSITION, "in_transition"),
    (fl.XI_IS_VTOL, "is_vtol"),
    (fl.XI_TAILSITTER, "tailsitter"),
    (fl.XI_CM_POSITION, "cm_position"),
    (fl.XI_CM_VELOCITY, "cm_velocity"),
    (fl.XI_CM_ALTITUDE, "cm_altitude"),
    (fl.XI_CM_CLIMB_RATE, "cm_climb_rate"),
    (fl.XI_CM_MANUAL, "cm_manual"),
    (fl.XI_FLAPS_UPDATED, "flaps_updated"),
    (fl.XI_ATT_UPDATED, "att_updated"),
    (fl.XI_ASP_UPDATED, "asp_updated"),
    (fl.XI_ASP_SYNTH, "asp_synth"),
    (fl.XI_ASP_TS, "asp_ts"),
    (fl.XI_WIND_UPDATED, "wind_updated"),
    (fl.XI_LS_UPDATED, "ls_updated"),
    (fl.XI_LAT_UPDATED, "lat_updated"),
    (fl.XI_LCFG_UPDATED, "lcfg_updated"),
    (fl.XI_LCFG_EVER, "lcfg_ever"),
    (fl.XI_LCFG_ENFORCE, "lcfg_enforce"),
    (fl.XI_LCFG_DISABLE_US, "lcfg_disable_us"),
    (fl.XI_LATCFG_UPDATED, "latcfg_updated"),
    (fl.XI_LATCFG_EVER, "latcfg_ever"),
    (fl.XI_PARAMS_UPDATED, "params_updated"),
]

fn _flat_params(r: _Row) -> dict[str, float] {
    var p: dict[str, float] = {}
    for name in r.at.keys() {
        if name[0:1] >= "A" and name[0:1] <= "Z" { p[name] = r.get(name) }
    }
    return p
}

fn _flat_row(ctl: fl.FwLatLon, started: bool, r: _Row) -> list[float] {
    let params = _flat_params(r)
    if not started { ctl.parameters_update(params) }
    let x: list[f32] = zeros32(fl.X_SIZE)
    let xi: list[int] = [0] * fl.XI_SIZE
    for item in _FLAT_FLOATS { x[item[0]] = r.get(item[1]) }
    for item in _FLAT_INTS { xi[item[0]] = r.int_of(item[1]) }
    if xi[fl.XI_PARAMS_UPDATED] != 0 { ctl.parameters_update(params) }
    ctl.run(x, xi)
    var out: list[float] = []
    for k in 0..fl.O_SIZE { out.push(ctl.out[k]) }
    return out
}

fn _score(
    report: Report,
    name: str,
    got: list[float],
    want: list[float],
    start: int,
    where: str
) -> void {
    let s = report.stat(name)
    for k in 0..got.len() {
        s.add(got[k], want[start + k], f"{where} out {start + k}")
    }
}

#: Compare every scenario in the recorded file at `path` and add the scores to `report`, one score per module, or
#: per module and scenario with `by_scenario`.
pub fn compare_file(path: str, report: Report, by_scenario: bool = false) -> void {
    var kind = ""
    var where = ""
    var at: dict[str, int] = {}
    var row_n = 0
    var prev_in: list[float] = []
    var prev_out: list[float] = []
    var tecs = te.Tecs()
    var parts_f = te.tecs_buffer()
    var parts_b: list[bool] = [false] * te.TB_SIZE
    var npfg_f = ng.npfg_buffer()
    var npfg_b: list[bool] = [true, true]
    var perf_f = pf.perf_buffer({})
    var fw_f = fc.fw_buffer()
    var lat_ctl = fl.FwLatLon()
    var lat_started = false
    var fw_b: list[bool] = [false] * fc.FB_SIZE
    var fw_io: list[f32] = zeros32(40)
    for line in read_lines(path) {
        if line.starts_with("S ") {
            kind = line.split(" ")[1]
            where = line[2:]
            row_n = 0
            tecs = te.Tecs()
            parts_f = te.tecs_buffer()
            parts_b = [false] * te.TB_SIZE
            npfg_f = ng.npfg_buffer()
            npfg_b = [true, true]
            perf_f = pf.perf_buffer({})
            fw_f = fc.fw_buffer()
            lat_ctl = fl.FwLatLon()
            lat_started = false
            fw_b = [false] * fc.FB_SIZE
            fw_io = zeros32(40)
            continue
        }
        if line.starts_with("H ") {
            at = {}
            var k = 0
            for t in line[2:].split(" ;")[0].split(" ") {
                if t == "" { continue }
                let name = t[:t.len() - 2]
                if name not in at { at[name] = k }
                k += 1
            }
            continue
        }
        if not line.starts_with("R ") { continue }
        let body = line[2:]
        let cut = body.find(" ;")
        let r = _Row(
            _numbers(body[:cut].split(" "), prev_in),
            _numbers(body[cut + 2:].split(" "), prev_out),
            at
        )
        prev_in = r.ins
        prev_out = r.outs
        let place = f"{where} row {row_n}"
        let tag = if by_scenario { f" [{where}]" } else { "" }
        row_n += 1
        if kind == "tecs" {
            _score(report, "tecs" + tag, _tecs_row(tecs, r), r.outs, 0, place)
        } elif kind == "parts" {
            _score(report, "tecs parts" + tag, _parts_row(parts_f, parts_b, r), r.outs, 0, place)
        } elif kind == "npfg" {
            let (guide, mapper, heading) = _npfg_row(npfg_f, npfg_b, r)
            _score(report, "npfg guidance" + tag, guide, r.outs, 0, place)
            _score(report, "course mapper" + tag, mapper, r.outs, 9, place)
            _score(report, "heading control" + tag, heading, r.outs, 11, place)
        } elif kind == "frate" {
            _score(
                report,
                "fw rate control" + tag,
                _frate_row(fw_f, fw_b, fw_io, r),
                r.outs,
                0,
                place
            )
        } elif kind == "flat" {
            _score(
                report,
                "fw lateral longitudinal" + tag,
                _flat_row(lat_ctl, lat_started, r),
                r.outs,
                0,
                place
            )
            lat_started = true
        } elif kind == "fatt" {
            _score(
                report,
                "fw attitude control" + tag,
                _fatt_row(fw_f, fw_b, fw_io, r),
                r.outs,
                0,
                place
            )
        } elif kind == "perf" {
            _score(report, "performance model" + tag, _perf_row(perf_f, r), r.outs, 0, place)
        }
    }
}
