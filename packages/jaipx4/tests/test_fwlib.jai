#: TECS, NPFG and the fixed-wing performance model against PX4's C++ bit for bit, plus class behaviour.
#: Fixtures: `harness/fwlib/build.sh <out> crlibm`, then `<out>/fwref_crlibm fixture packages/jaipx4/tests/fixtures/fwlib`.
import std.math as math
from std.linalg import zeros32
from std.test import assert_eq, assert_gt, assert_lt, assert_near, assert_true, assert_false
from jaipx4.equiv import Report
from jaipx4.fwlib_equiv import compare_file
import jaipx4.motion as mo
import jaipx4.tecs as te
import jaipx4.npfg as ng
import jaipx4.fw_perf as pf
import jaipx4.fw_lat_lon as fl

let _DIR = "packages/jaipx4/tests/fixtures/fwlib"

fn _bit_exact(name: str, modules: list[str]) -> void {
    let report = Report()
    let before = __prim__.tier_stats()
    compare_file(f"{_DIR}/{name}.txt", report)
    let after = __prim__.tier_stats()
    assert_eq(after[1], before[1])
    assert_gt(after[0], before[0])
    assert_eq(report.order, modules)
    for part in report.order {
        let s = report.stats[part]
        assert_gt(s.count, 0, part)
        assert_eq(s.exact, s.count, f"{part}: {s.worst}")
    }
}

fn test_tecs_matches_px4() -> void { _bit_exact("tecs", ["tecs"]) }

fn test_tecs_parts_match_px4() -> void { _bit_exact("tecs_parts", ["tecs parts"]) }

fn test_npfg_matches_px4() -> void {
    _bit_exact("npfg", ["npfg guidance", "course mapper", "heading control"])
}

fn test_performance_model_matches_px4() -> void { _bit_exact("perf", ["performance model"]) }

#: Fixtures for the next two: `harness/fwctl/build.sh <out> crlibm`, then `<out>/fwctl_crlibm gen packages/jaipx4/tests/fixtures/fwlib 60`.
fn test_fw_rate_control_matches_px4() -> void { _bit_exact("frate", ["fw rate control"]) }

fn test_fw_attitude_control_matches_px4() -> void { _bit_exact("fatt", ["fw attitude control"]) }

#: Fixture: `harness/fwlib/build_lat.sh <out> crlibm`, then `<out>/fwlat_crlibm gen packages/jaipx4/tests/fixtures/fwlib 150`.
fn test_fw_lateral_longitudinal_matches_px4() -> void {
    _bit_exact("flat", ["fw lateral longitudinal"])
}

fn test_fw_lat_lon_mirrors_the_tecs_slots() -> void {
    assert_eq(fl.TP_MAX_SINK, te.TP_MAX_SINK)
    assert_eq(fl.TP_MIN_SINK, te.TP_MIN_SINK)
    assert_eq(fl.TP_MAX_CLIMB, te.TP_MAX_CLIMB)
    assert_eq(fl.TP_EAS_TRIM, te.TP_EAS_TRIM)
    assert_eq(fl.TP_SPEED_WEIGHT, te.TP_SPEED_WEIGHT)
    assert_eq(fl.TP_LOAD, te.TP_LOAD)
    assert_eq(fl.TR_MAX_CLIMB, te.TR_MAX_CLIMB)
    assert_eq(fl.TR_MAX_SINK, te.TR_MAX_SINK)
    assert_eq(fl.TW_EAS_MIN, te.TW_EAS_MIN)
    assert_eq(fl.TW_EAS_STALL, te.TW_EAS_STALL)
    assert_eq(fl.TW_EAS_MAX, te.TW_EAS_MAX)
    assert_eq(fl.TC_PITCH_SP, te.TC_PITCH_SP)
    assert_eq(fl.TC_THR_SP, te.TC_THR_SP)
    assert_eq(fl.TC_UNDERSPEED, te.TC_UNDERSPEED)
    assert_eq(fl.TS_ALT_REF, te.TS_ALT_REF)
    assert_eq(fl.TS_HR_REF, te.TS_HR_REF)
    assert_eq(fl.TI_ALT, te.TI_ALT)
    assert_eq(fl.TT_NOW, te.TT_NOW)
    assert_eq(fl.TB_AIRSPEED, te.TB_AIRSPEED)
    assert_eq(fl.TB_UNDERSPEED, te.TB_UNDERSPEED)
}

fn test_tecs_mirrors_the_velocity_smoothing_slots() -> void {
    assert_eq(
        [
            te.MV_MAX_JERK,
            te.MV_MAX_ACCEL,
            te.MV_MAX_VEL,
            te.MV_A,
            te.MV_V,
            te.MV_X,
            te.MV_INIT_V,
            te.MV_INIT_X,
            te.MV_SIZE,
        ],
        [
            mo.VS_MAX_JERK,
            mo.VS_MAX_ACCEL,
            mo.VS_MAX_VEL,
            mo.VS_A,
            mo.VS_V,
            mo.VS_X,
            mo.VS_INIT_V,
            mo.VS_INIT_X,
            mo.VS_SIZE,
        ]
    )
    assert_eq(te.TM_VEL - te.TM_ALT, mo.VS_SIZE)
}

fn _compiled(name: str, calls: int) -> int {
    let now = __prim__.tier_stats()[0]
    assert_gt(now, calls, f"{name} ran interpreted")
    return now
}

fn test_every_entry_point_runs_compiled() -> void {
    let t = te.Tecs()
    let f = t.f
    let i = t.i
    let b = t.b
    let g = ng.npfg_buffer()
    let gb = [true, true]
    let p = pf.perf_buffer(pf.PERF_PARAMS)
    var c = __prim__.tier_stats()[0]
    te.tecs_af_initialize(f, 15.0, 15.0, true)
    c = _compiled("tecs_af_initialize", c)
    te.tecs_af_update(f, 0.02, 15.0, 0.0, 15.0, true)
    c = _compiled("tecs_af_update", c)
    te.tecs_ref_initialize(f, b, 100.0, 0.0)
    c = _compiled("tecs_ref_initialize", c)
    te.tecs_ref_update(f, b, 0.02, 110.0, math.NAN, 100.0, 0.0)
    c = _compiled("tecs_ref_update", c)
    te.tecs_reset_integrals(f)
    c = _compiled("tecs_reset_integrals", c)
    te.tecs_control_initialize(f, b)
    c = _compiled("tecs_control_initialize", c)
    te.tecs_control_update(f, b, 0.02)
    c = _compiled("tecs_control_update", c)
    i[te.TT_NOW] = 1000000
    te.tecs_update(f, i, b)
    c = _compiled("tecs_update", c)
    te.tecs_set_alt_time_constant(f, 5.0)
    c = _compiled("tecs_set_alt_time_constant", c)
    te.tecs_set_airspeed_time_constant(f, 5.0)
    c = _compiled("tecs_set_airspeed_time_constant", c)
    te.tecs_alt_time_constant(f)
    c = _compiled("tecs_alt_time_constant", c)
    var rows = zeros32(15)
    rows[0] = 100.0
    rows[7] = 1.0
    te.tecs_run(f, i, b, rows, [1020000], 20000, 2)
    c = _compiled("tecs_run", c)
    ng.npfg_configure(g, 12.0, 0.7, 0.5, 0.32, 1.5)
    c = _compiled("npfg_configure", c)
    ng.npfg_set_heading_gain(g, 0.7, 12.0)
    c = _compiled("npfg_set_heading_gain", c)
    g[ng.NI_GROUND_VEL] = 15.0
    g[ng.NI_TANGENT] = 1.0
    ng.npfg_guide(g, gb)
    c = _compiled("npfg_guide", c)
    ng.npfg_switch_distance(g, 500.0)
    c = _compiled("npfg_switch_distance", c)
    ng.npfg_control_heading(g, 0.1, 0.0, 15.0)
    c = _compiled("npfg_control_heading", c)
    ng.npfg_course_to_heading(0.1, 2.0, 3.0, 15.0)
    c = _compiled("npfg_course_to_heading", c)
    ng.npfg_min_airspeed(0.1, 2.0, 3.0, 25.0, 5.0)
    c = _compiled("npfg_min_airspeed", c)
    var path = zeros32(11)
    path[2] = 15.0
    path[6] = 1.0
    ng.npfg_run(g, gb, path, 2)
    c = _compiled("npfg_run", c)
    pf.perf_pow_base(p)
    c = _compiled("perf_pow_base", c)
    pf.perf_pow_exponent()
    c = _compiled("perf_pow_exponent", c)
    pf.perf_weight_ratio(p)
    c = _compiled("perf_weight_ratio", c)
    pf.perf_max_climb_rate(p, 1.0)
    c = _compiled("perf_max_climb_rate", c)
    pf.perf_min_sink_rate(p, 1.0)
    c = _compiled("perf_min_sink_rate", c)
    pf.perf_density_throttle_scale(p, 1.0)
    c = _compiled("perf_density_throttle_scale", c)
    pf.perf_trim_throttle(p, 0.0, 1.0, 15.0, 1.0)
    c = _compiled("perf_trim_throttle", c)
    pf.perf_trim_airspeed(p)
    c = _compiled("perf_trim_airspeed", c)
    pf.perf_min_airspeed(p, 1.0, 0.0)
    c = _compiled("perf_min_airspeed", c)
    pf.perf_stall_airspeed(p, 1.0, 0.0)
    c = _compiled("perf_stall_airspeed", c)
    pf.perf_max_airspeed(p)
    c = _compiled("perf_max_airspeed", c)
    pf.perf_set_fuel_fraction(p, 0.5)
    c = _compiled("perf_set_fuel_fraction", c)
    pf.perf_fuel_fraction(50, 1.0, 2.0, 1.0)
    c = _compiled("perf_fuel_fraction", c)
    pf.perf_sanity_checks(p)
    c = _compiled("perf_sanity_checks", c)
    pf.perf_fuel_compensation(p)
    c = _compiled("perf_fuel_compensation", c)
}

fn _tecs_cessna() -> te.Tecs {
    let t = te.Tecs()
    t.set_max_climb_rate(5.0)
    t.set_max_sink_rate(3.5)
    t.set_min_sink_rate(3.0)
    t.set_equivalent_airspeed_trim(15.0)
    t.set_equivalent_airspeed_max(20.0)
    t.set_equivalent_airspeed_min(10.0)
    t.set_equivalent_airspeed_stall(7.0)
    t.set_throttle_damp(0.05)
    t.set_integrator_gain_throttle(0.02)
    t.set_integrator_gain_pitch(0.1)
    t.set_vertical_accel_limit(7.0)
    t.set_pitch_damping(0.1)
    t.set_altitude_error_time_constant(5.0)
    t.set_altitude_rate_ff(0.5)
    t.set_airspeed_error_time_constant(5.0)
    t.set_ste_rate_time_const(0.4)
    t.enable_airspeed(true)
    return t
}

fn test_tecs_pitches_up_and_adds_throttle_below_the_setpoint() -> void {
    let t = _tecs_cessna()
    var now = 1000000
    for _k in 0..100 {
        now += 20000
        t.update(
            now,
            100.0,
            0.0,
            130.0,
            math.NAN,
            15.0,
            0.0,
            15.0,
            1.0,
            0.0,
            1.0,
            0.6,
            -0.26,
            0.52,
            3.0,
            2.0
        )
    }
    assert_gt(t.pitch_setpoint(), 0.05)
    assert_lt(t.pitch_setpoint(), 0.52 + 1e-6)
    assert_gt(t.throttle_setpoint(), 0.6)
    let s = t.status()
    assert_gt(s[11], 100.0)
    assert_near(s[8], 15.0, 1e-5)
    assert_near(t.altitude_error_time_constant(), 5.0, 1e-6)
}

fn test_tecs_follows_a_height_rate_setpoint() -> void {
    let t = _tecs_cessna()
    var now = 1000000
    for _k in 0..200 {
        now += 20000
        t.update(
            now,
            100.0,
            0.0,
            math.NAN,
            -2.0,
            15.0,
            0.0,
            15.0,
            1.0,
            0.0,
            1.0,
            0.6,
            -0.26,
            0.52,
            3.0,
            2.0
        )
    }
    let s = t.status()
    assert_near(s[13], -2.0, 1e-5)
    assert_lt(t.pitch_setpoint(), 0.0)
}

fn test_tecs_detects_underspeed() -> void {
    let t = _tecs_cessna()
    t.set_detect_underspeed_enabled(true)
    var now = 1000000
    for _k in 0..50 {
        now += 20000
        t.update(
            now,
            100.0,
            0.0,
            100.0,
            math.NAN,
            6.0,
            0.0,
            15.0,
            1.0,
            0.0,
            1.0,
            0.6,
            -0.26,
            0.52,
            3.0,
            2.0
        )
    }
    assert_gt(t.underspeed_ratio(), 0.5)
    assert_near(t.throttle_setpoint(), 1.0, 0.05)
}

fn test_npfg_turns_toward_a_line_and_reports_track_error() -> void {
    let g = ng.Npfg()
    g.configure(12.0, 0.7, 0.5, 0.32, 1.5, true, true)
    let course = g.guide_to_path(0.0, 50.0, 15.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    assert_lt(course, 0.0)
    assert_gt(course, -math.PI / 2.0 - 1e-6)
    assert_near(g.f[ng.NG_TRACK_ERR], 50.0, 1e-5)
    assert_lt(g.switch_distance(500.0), 500.0)
    let on_track = g.guide_to_path(0.0, 0.0, 15.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    assert_near(on_track, 0.0, 1e-6)
    assert_near(g.lateral_acceleration(), 0.0, 1e-9)
}

fn test_course_mapper_crabs_into_crosswind() -> void {
    let heading = ng.npfg_course_to_heading(0.0, 0.0, 5.0, 15.0)
    assert_near(heading, -math.asin(5.0 / 15.0), 1e-6)
    assert_near(ng.npfg_min_airspeed(0.0, -3.0, 4.0, 25.0, 5.0), math.sqrt(64.0 + 16.0), 1e-5)
    let g = ng.Npfg()
    g.configure(12.0, 0.7, 0.5, 0.32, 1.5, true, true)
    assert_gt(g.control_heading(0.5, 0.0, 15.0), 0.0)
    assert_lt(g.control_heading(-0.5, 0.0, 15.0), 0.0)
}

fn test_performance_model_defaults_and_limits() -> void {
    let pm = pf.PerformanceModel(pf.PERF_PARAMS)
    assert_near(pm.trim_airspeed(), 15.0, 1e-6)
    assert_near(pm.max_airspeed(), 20.0, 1e-6)
    assert_near(pm.max_climb_rate(1.225), 5.0, 1e-6)
    assert_near(pm.min_sink_rate(1.225), 3.0, 1e-6)
    assert_near(pm.min_airspeed(2.0, 0.0), 10.0 * math.sqrt(2.0), 1e-5)
    assert_near(pm.trim_throttle(0.0, 1.0, 15.0, 1.225), 0.6, 1e-6)
    assert_near(pm.weight_ratio(), 1.0, 0.0)
    assert_true(pm.sanity_checks())
    assert_false(pm.fuel_compensation_enabled())
    let hm = pf.PerformanceModel(
        {"WEIGHT_BASE": 10.0, "WEIGHT_GROSS": 15.0, "FW_SERVICE_CEIL": 4000.0}
    )
    assert_near(hm.weight_ratio(), 1.5, 1e-6)
    assert_lt(hm.max_climb_rate(0.8), hm.max_climb_rate(1.225))
    assert_false(pf.PerformanceModel({"FW_AIRSPD_TRIM": 25.0}).sanity_checks())
    assert_near(pf.PERF_PARAMS["FW_AIRSPD_TRIM"], 15.0, 0.0)
}
