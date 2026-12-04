#: PX4's FailureInjectionManagerTest.cpp (FailureTable, FailureStrings) and FailureInjectionConfigTest.cpp (Config and
#: the consumer helpers), case for case with PX4's expected values, plus the manager's command handling.
import std.math as math
from std.test import assert_eq, assert_true, assert_false, assert_near
from jaipx4.paramstore import ParamStore
from jaipx4.topics import VehicleCommand
from jaipx4.sensor_msgs import SensorGnss, SensorFifo
import jaipx4.failure_injection as fi
from jaipx4.failure_injection import FailureTable, FailureInjectionMsg, FailureInjectionTopic, FailureInjectionManager, Config, Stuck, AirspeedState, DifferentialPressure, EscStatus, ImuFailureState

let GYRO = fi.FAILURE_UNIT_SENSOR_GYRO
let ACCEL = fi.FAILURE_UNIT_SENSOR_ACCEL
let MAG = fi.FAILURE_UNIT_SENSOR_MAG
let BARO = fi.FAILURE_UNIT_SENSOR_BARO
let GPS = fi.FAILURE_UNIT_SENSOR_GPS
let AIRSPEED = fi.FAILURE_UNIT_SENSOR_AIRSPEED
let DIST = fi.FAILURE_UNIT_SENSOR_DISTANCE_SENSOR
let VIO = fi.FAILURE_UNIT_SENSOR_VIO
let MOTOR = fi.FAILURE_UNIT_SYSTEM_MOTOR
let ESC = fi.FAILURE_UNIT_SYSTEM_ESC
let BATTERY = fi.FAILURE_UNIT_SYSTEM_BATTERY
let TRAFFIC = fi.FAILURE_UNIT_SYSTEM_TRAFFIC_AVOIDANCE
let CAN = fi.FAILURE_UNIT_BUS_CAN
let OK = fi.FAILURE_TYPE_OK
let OFF = fi.FAILURE_TYPE_OFF
let STUCK = fi.FAILURE_TYPE_STUCK
let WRONG = fi.FAILURE_TYPE_WRONG
let GARBAGE = fi.FAILURE_TYPE_GARBAGE
let DRIFT = fi.FAILURE_TYPE_DRIFT
let SLOW = fi.FAILURE_TYPE_SLOW
let ACCEPTED = fi.ACK_ACCEPTED
let UNSUPPORTED = fi.ACK_UNSUPPORTED
let REJECTED = fi.ACK_REJECTED

fn _cfg(unit: int, mask: int, t: int) -> FailureInjectionMsg {
    let m = FailureInjectionMsg()
    m.count = 1
    m.unit[0] = unit
    m.instance_mask[0] = mask
    m.failure_type[0] = t
    return m
}

fn _config(unit: int, mask: int, t: int) -> Config {
    let c = Config()
    c.set(_cfg(unit, mask, t))
    return c
}

fn test_supported_catalogue_matches_inventory() -> void {
    assert_true(fi.is_supported(GYRO, OFF))
    assert_true(fi.is_supported(GYRO, STUCK))
    assert_true(fi.is_supported(GYRO, WRONG))
    assert_true(fi.is_supported(GYRO, GARBAGE))
    assert_true(fi.is_supported(GYRO, DRIFT))
    assert_true(fi.is_supported(GPS, WRONG))
    assert_true(fi.is_supported(MOTOR, OFF))
    assert_true(fi.is_supported(MOTOR, WRONG))
    assert_true(fi.is_supported(MOTOR, STUCK))
    assert_true(fi.is_supported(ESC, OFF))
    assert_true(fi.is_supported(ESC, WRONG))
    assert_false(fi.is_supported(ESC, STUCK))
    assert_false(fi.is_supported(GYRO, SLOW))
    assert_true(fi.is_supported(DIST, OFF))
    assert_true(fi.is_supported(DIST, STUCK))
    assert_false(fi.is_supported(DIST, WRONG))
    assert_true(fi.is_supported(VIO, OFF))
    assert_true(fi.is_supported(VIO, STUCK))
    assert_false(fi.is_supported(VIO, WRONG))
    assert_true(fi.is_supported(TRAFFIC, OK))
    assert_true(fi.is_supported(TRAFFIC, OFF))
    assert_false(fi.is_supported(TRAFFIC, STUCK))
    assert_false(fi.is_supported(TRAFFIC, WRONG))
    assert_true(fi.is_supported(CAN, OFF))
    assert_true(fi.is_supported(CAN, OK))
    assert_false(fi.is_supported(CAN, STUCK))
    assert_false(fi.is_supported(CAN, WRONG))
    assert_false(fi.is_supported(fi.FAILURE_UNIT_SYSTEM_RC_SIGNAL, OFF))
    assert_false(fi.is_supported(fi.FAILURE_UNIT_BUS_I2C, OFF))
    assert_false(fi.is_supported(fi.FAILURE_UNIT_DATALINK_LTE, OFF))
}

fn test_traffic_stuck_is_rejected_without_change() -> void {
    let t = FailureTable()
    assert_eq(t.inject(TRAFFIC, STUCK, 0), UNSUPPORTED)
    assert_false(t.changed())
    assert_eq(t.count(), 0)
}

fn test_traffic_off_is_accepted_for_all_instances() -> void {
    let t = FailureTable()
    assert_eq(t.inject(TRAFFIC, OFF, 0), ACCEPTED)
    assert_true(t.changed())
    let m = t.fill()
    assert_eq(m.count, 1)
    assert_eq(m.unit[0], TRAFFIC)
    assert_eq(m.failure_type[0], OFF)
    assert_eq(m.instance_mask[0], 0xFFFF)
}

fn test_traffic_ok_clears_off_entry() -> void {
    let t = FailureTable()
    assert_eq(t.inject(TRAFFIC, OFF, 0), ACCEPTED)
    t.clear_changed()
    assert_eq(t.inject(TRAFFIC, OK, 0), ACCEPTED)
    assert_true(t.changed())
    assert_eq(t.count(), 0)
}

fn test_unsupported_is_rejected_without_change() -> void {
    let t = FailureTable()
    assert_eq(t.inject(GYRO, SLOW, 0), UNSUPPORTED)
    assert_false(t.changed())
    assert_eq(t.count(), 0)
}

fn test_inject_specific_instance_sets_bit() -> void {
    let t = FailureTable()
    assert_eq(t.inject(GYRO, OFF, 2), ACCEPTED)
    assert_true(t.changed())
    assert_eq(t.count(), 1)
    let m = t.fill()
    assert_eq(m.count, 1)
    assert_eq(m.unit[0], GYRO)
    assert_eq(m.failure_type[0], OFF)
    assert_eq(m.instance_mask[0], 0x2)
}

fn test_inject_all_instances_uses_full_mask() -> void {
    let t = FailureTable()
    assert_eq(t.inject(MOTOR, OFF, 0), ACCEPTED)
    assert_eq(t.fill().instance_mask[0], 0xFFFF)
}

fn test_duplicate_inject_does_not_change() -> void {
    let t = FailureTable()
    assert_eq(t.inject(GYRO, OFF, 1), ACCEPTED)
    assert_true(t.changed())
    t.clear_changed()
    assert_eq(t.inject(GYRO, OFF, 1), ACCEPTED)
    assert_false(t.changed())
}

fn test_ok_clears_the_instance() -> void {
    let t = FailureTable()
    let _a = t.inject(GYRO, OFF, 0)
    t.clear_changed()
    assert_eq(t.inject(GYRO, OK, 0), ACCEPTED)
    assert_true(t.changed())
    assert_eq(t.count(), 0)
}

fn test_ok_clears_only_the_addressed_instance() -> void {
    let t = FailureTable()
    let _a = t.inject(GYRO, OFF, 0)
    assert_eq(t.inject(GYRO, OK, 2), ACCEPTED)
    let m = t.fill()
    assert_eq(m.count, 1)
    assert_eq(m.instance_mask[0], 0xFFFF & ~0x2)
}

fn test_new_mode_on_instance_clears_old_mode() -> void {
    let t = FailureTable()
    let _a = t.inject(GYRO, OFF, 1)
    let _b = t.inject(GYRO, STUCK, 1)
    let m = t.fill()
    assert_eq(m.count, 1)
    assert_eq(m.unit[0], GYRO)
    assert_eq(m.failure_type[0], STUCK)
    assert_eq(m.instance_mask[0], 0x1)
}

fn test_motor_mask_accumulates_instances() -> void {
    let t = FailureTable()
    let _a = t.inject(MOTOR, OFF, 1)
    let _b = t.inject(MOTOR, OFF, 3)
    let _c = t.inject(MOTOR, OFF, 5)
    let m = t.fill()
    assert_eq(m.count, 1)
    assert_eq(m.instance_mask[0], 0x1 | 0x4 | 0x10)
}

fn test_overflow_beyond_four_distinct_failures_is_rejected() -> void {
    let t = FailureTable()
    assert_eq(t.inject(GYRO, OFF, 1), ACCEPTED)
    assert_eq(t.inject(ACCEL, OFF, 1), ACCEPTED)
    assert_eq(t.inject(MAG, OFF, 1), ACCEPTED)
    assert_eq(t.inject(BARO, OFF, 1), ACCEPTED)
    assert_eq(t.count(), 4)
    t.clear_changed()
    assert_eq(t.inject(GPS, OFF, 1), REJECTED)
    assert_false(t.changed())
    assert_eq(t.count(), 4)
}

fn test_adding_instance_to_existing_entry_does_not_count_as_new() -> void {
    let t = FailureTable()
    let _a = t.inject(GYRO, OFF, 1)
    let _b = t.inject(ACCEL, OFF, 1)
    let _c = t.inject(MAG, OFF, 1)
    let _d = t.inject(BARO, OFF, 1)
    assert_eq(t.count(), 4)
    assert_eq(t.inject(GYRO, OFF, 2), ACCEPTED)
    assert_eq(t.count(), 4)
    assert_eq(t.fill().instance_mask[0], 0x1 | 0x2)
}

fn test_inject_mask_sets_multiple_instances() -> void {
    let t = FailureTable()
    assert_eq(t.inject_mask(GYRO, OFF, 0x5), ACCEPTED)
    assert_true(t.changed())
    assert_eq(t.count(), 1)
    let m = t.fill()
    assert_eq(m.unit[0], GYRO)
    assert_eq(m.failure_type[0], OFF)
    assert_eq(m.instance_mask[0], 0x5)
}

fn test_inject_mask_zero_is_accepted_no_op() -> void {
    let t = FailureTable()
    assert_eq(t.inject_mask(GYRO, OFF, 0), ACCEPTED)
    assert_false(t.changed())
    assert_eq(t.count(), 0)
}

fn test_inject_mask_unsupported_is_rejected() -> void {
    let t = FailureTable()
    assert_eq(t.inject_mask(GYRO, SLOW, 0x1), UNSUPPORTED)
    assert_eq(t.count(), 0)
}

fn test_unit_and_type_names() -> void {
    assert_eq(fi.unit_name(GYRO), "gyro")
    assert_eq(fi.unit_name(MOTOR), "motor")
    assert_eq(fi.unit_name(ESC), "esc")
    assert_eq(fi.unit_name(TRAFFIC), "traffic")
    assert_eq(fi.unit_name(CAN), "can")
    assert_eq(fi.unit_name(42), "unknown")
    assert_eq(fi.type_name(OK), "ok")
    assert_eq(fi.type_name(OFF), "off")
    assert_eq(fi.type_name(STUCK), "stuck")
    assert_eq(fi.type_name(DRIFT), "drift")
    assert_eq(fi.type_name(0xFF), "unknown")
}

fn test_every_message_constant_is_named() -> void {
    for u in [0, 1, 2, 3, 4, 5, 6, 7, 8, 100, 101, 102, 103, 104, 105, 106, 107, 150, 151, 152, 200, 201] {
        assert_true(fi.unit_name(u) != "unknown", f"FAILURE_UNIT {u}")
    }
    for t in 0..9 { assert_true(fi.type_name(t) != "unknown", f"FAILURE_TYPE {t}") }
}

fn test_instance_phrase() -> void {
    assert_eq(fi.instance_phrase(0x0004), "instances 3")
    assert_eq(fi.instance_phrase(0x8000), "instances 16")
    assert_eq(fi.instance_phrase(0x000B), "instances 1,2,4")
    assert_eq(fi.instance_phrase(0x0003), "instances 1,2")
    assert_eq(fi.instance_phrase(0xFFFF), "all instances")
    assert_eq(fi.instance_phrase(0), "no instances")
    let short = fi.instance_phrase(0x7FFF, 8)
    assert_true(short.len() < 8)
    assert_eq(short, "instanc")
}

fn test_empty_config_returns_ok() -> void {
    let c = Config()
    assert_false(c.any_active())
    assert_eq(c.mode(GYRO, 1), OK)
}

fn test_specific_instance_match() -> void {
    let c = _config(GYRO, 0x2, OFF)
    assert_true(c.any_active())
    assert_eq(c.mode(GYRO, 2), OFF)
    assert_eq(c.mode(GYRO, 1), OK)
    assert_eq(c.mode(GYRO, 3), OK)
    assert_eq(c.mode(ACCEL, 2), OK)
    assert_eq(c.mode(GYRO, 0), OFF)
}

fn test_all_instances_mask() -> void {
    let c = _config(MAG, 0xFFFF, STUCK)
    assert_eq(c.mode(MAG, 1), STUCK)
    assert_eq(c.mode(MAG, 8), STUCK)
    assert_eq(c.mode(MAG, 16), STUCK)
}

fn test_multiple_entries_resolve_independently() -> void {
    let m = FailureInjectionMsg()
    m.count = 2
    m.unit[0] = MOTOR
    m.instance_mask[0] = 0x5
    m.failure_type[0] = OFF
    m.unit[1] = GPS
    m.instance_mask[1] = 0xFFFF
    m.failure_type[1] = WRONG
    let c = Config()
    c.set(m)
    assert_eq(c.mode(MOTOR, 1), OFF)
    assert_eq(c.mode(MOTOR, 2), OK)
    assert_eq(c.mode(MOTOR, 3), OFF)
    assert_eq(c.mode(GPS, 1), WRONG)
}

fn test_count_is_clamped_to_max() -> void {
    let m = FailureInjectionMsg()
    m.count = 200
    for i in 0..fi.MAX_FAILURES {
        m.unit[i] = BARO
        m.instance_mask[i] = 0xFFFF
        m.failure_type[i] = OFF
    }
    let c = Config()
    c.set(m)
    assert_true(c.any_active())
    assert_eq(c.mode(BARO, 1), OFF)
}

#: PX4's uORB round-trip test, on the JaiPX4 topic object.
fn test_update_picks_up_published_sample() -> void {
    let topic = FailureInjectionTopic()
    let c = Config(topic)
    assert_false(c.update())
    assert_false(c.any_active())
    let m = _cfg(GYRO, 0x2, OFF)
    m.timestamp = 1
    topic.publish(m)
    assert_true(c.update())
    assert_true(c.any_active())
    assert_eq(c.mode(GYRO, 2), OFF)
    assert_false(c.update())
    assert_eq(c.mode(GYRO, 2), OFF)
}

class FakeMsg {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var value: float

    pub fn init(self, ts: int, tss: int, value: float) {
        self.timestamp = ts
        self.timestamp_sample = tss
        self.value = value
    }
}

class FakeMsgNoSample {
    pub var timestamp: int
    pub var value: float

    pub fn init(self, ts: int, value: float) {
        self.timestamp = ts
        self.value = value
    }
}

fn _clone_fake(m: any) -> any { return FakeMsg(m.timestamp, m.timestamp_sample, m.value) }

fn _clone_fake_ns(m: any) -> any { return FakeMsgNoSample(m.timestamp, m.value) }

fn test_process_off_suppresses() -> void {
    let s = Stuck()
    assert_true(fi.process(OFF, FakeMsg(100, 90, 1.0), s, _clone_fake) is null)
}

fn test_process_stuck_replays_value_but_keeps_live_timestamps() -> void {
    let s = Stuck()
    let good = FakeMsg(100, 90, 1.0)
    assert_true(fi.process(OK, good, s, _clone_fake) is not null)
    assert_true(s.valid)
    let later: FakeMsg = fi.process(STUCK, FakeMsg(200, 190, 2.0), s, _clone_fake)
    assert_eq(later.value, 1.0)
    assert_eq(later.timestamp, 200)
    assert_eq(later.timestamp_sample, 190)
}

fn test_process_stuck_without_snapshot_leaves_message_unchanged() -> void {
    let s = Stuck()
    let m: FakeMsg = fi.process(STUCK, FakeMsg(200, 190, 2.0), s, _clone_fake)
    assert_eq(m.value, 2.0)
    assert_eq(m.timestamp, 200)
    assert_eq(m.timestamp_sample, 190)
}

fn test_process_ok_records_last_good() -> void {
    let s = Stuck()
    let m: FakeMsg = fi.process(OK, FakeMsg(100, 90, 5.0), s, _clone_fake)
    assert_true(s.valid)
    let v: FakeMsg = s.value
    assert_eq(v.value, 5.0)
    assert_eq(m.value, 5.0)
}

fn test_process_stuck_without_timestamp_sample_keeps_live_timestamp() -> void {
    let s = Stuck()
    assert_true(fi.process(OK, FakeMsgNoSample(100, 1.0), s, _clone_fake_ns, false) is not null)
    assert_true(s.valid)
    let later: FakeMsgNoSample = fi.process(
        STUCK,
        FakeMsgNoSample(200, 2.0),
        s,
        _clone_fake_ns,
        false
    )
    assert_eq(later.value, 1.0)
    assert_eq(later.timestamp, 200)
}

fn test_process_message_less_suppresses_only_off() -> void {
    assert_false(fi.process_signal(OFF))
    assert_true(fi.process_signal(OK))
    assert_true(fi.process_signal(STUCK))
    let c = _config(GYRO, 0x2, OFF)
    assert_false(fi.process_instance(c, GYRO, 1))
    assert_true(fi.process_instance(c, GYRO, 0))
}

fn _clean_gnss() -> SensorGnss {
    let g = SensorGnss()
    g.timestamp = 1000
    g.timestamp_sample = 900
    g.fix = 3
    g.lat = 47.0
    g.lon = 8.0
    g.alt = 500.0
    g.eph = 0.9
    g.epv = 1.78
    g.sats = 25
    g.vel = [1.0, 2.0, 0.5]
    g.vel_ned_valid = true
    return g
}

fn test_process_gnss_wrong_sets_configured_fix_type() -> void {
    let p = ParamStore()
    let c = _config(GPS, 0x1, WRONG)
    for expected in [2, 0, 5, 6] {
        let _s = p.set("SYS_FAIL_GPS_WRG", float(expected))
        let g = fi.process_gnss(c, 0, _clean_gnss(), Stuck(), p)
        assert_true(g is not null)
        assert_eq(g?.fix, expected)
    }
}

fn test_process_gnss_wrong_leaves_position_untouched() -> void {
    let p = ParamStore()
    let c = _config(GPS, 0x1, WRONG)
    let truth = _clean_gnss()
    let s = Stuck()
    let out = fi.process_gnss(c, 0, truth, s, p) ?? (throw ValueError("suppressed"))
    assert_eq(out.fix, 2)
    assert_eq(out.lat, truth.lat)
    assert_eq(out.lon, truth.lon)
    assert_eq(out.alt, truth.alt)
    assert_eq(out.vel, truth.vel)
    assert_eq(out.eph, truth.eph)
    assert_eq(out.sats, truth.sats)
    assert_eq(truth.fix, 3)
    let cached: SensorGnss = s.value
    assert_eq(cached.fix, 3)
}

fn test_process_gnss_wrong_reports_jamming_state() -> void {
    let p = ParamStore()
    let c = _config(GPS, 0x1, WRONG)
    assert_eq(fi.process_gnss(c, 0, _clean_gnss(), Stuck(), p)?.jamming_state, 0)
    let _s = p.set("SYS_FAIL_GPS_JAM", 3.0)
    assert_eq(fi.process_gnss(c, 0, _clean_gnss(), Stuck(), p)?.jamming_state, 3)
}

fn test_process_gnss_wrong_leaves_unselected_instance_untouched() -> void {
    let p = ParamStore()
    let c = _config(GPS, 0x2, WRONG)
    assert_eq(fi.process_gnss(c, 0, _clean_gnss(), Stuck(), p)?.fix, 3)
    assert_eq(fi.process_gnss(c, 1, _clean_gnss(), Stuck(), p)?.fix, 2)
}

fn test_process_gnss_off_suppresses_publication() -> void {
    let c = _config(GPS, 0x1, OFF)
    let g = _clean_gnss()
    assert_true(fi.process_gnss(c, 0, g, Stuck(), null) is null)
    assert_eq(g.fix, 3)
}

fn test_process_gnss_stuck_replays_last_good_sample() -> void {
    let c = Config()
    let s = Stuck()
    let good = _clean_gnss()
    assert_true(fi.process_gnss(c, 0, good, s, null) is not null)
    c.set(_cfg(GPS, 0x1, STUCK))
    let moved = _clean_gnss()
    moved.timestamp = 2000
    moved.timestamp_sample = 1900
    moved.lat = 48.0
    moved.lon = 9.0
    let out = fi.process_gnss(c, 0, moved, s, null) ?? (throw ValueError("suppressed"))
    assert_eq(out.lat, good.lat)
    assert_eq(out.lon, good.lon)
    assert_eq(out.timestamp, 2000)
    assert_eq(out.timestamp_sample, 1900)
}

fn test_process_gnss_recovery_uses_live_sample() -> void {
    let c = Config()
    let s = Stuck()
    let initial = _clean_gnss()
    assert_true(fi.process_gnss(c, 0, initial, s, null) is not null)
    c.set(_cfg(GPS, 0x1, STUCK))
    let frozen = _clean_gnss()
    frozen.lat = 48.0
    assert_eq(fi.process_gnss(c, 0, frozen, s, null)?.lat, initial.lat)
    c.set(_cfg(GPS, 0x1, OFF))
    assert_true(fi.process_gnss(c, 0, _clean_gnss(), s, null) is null)
    c.set(FailureInjectionMsg())
    let recovered = _clean_gnss()
    recovered.lat = 48.0
    assert_eq(fi.process_gnss(c, 0, recovered, s, null)?.lat, 48.0)
}

fn test_process_airspeed_wrong_ramps_down_to_blockage_floor() -> void {
    let c = _config(AIRSPEED, 0x1, WRONG)
    let st = AirspeedState()
    let onset = 1000000
    assert_eq(
        fi.process_airspeed(c, 0, DifferentialPressure(onset, 100.0), st)?.differential_pressure_pa,
        100.0
    )
    let half = fi.process_airspeed(c, 0, DifferentialPressure(onset + 15000000, 100.0), st)
    assert_near(half?.differential_pressure_pa ?? 0.0, 50.0, 1e-3)
    let floor = fi.process_airspeed(c, 0, DifferentialPressure(onset + 60000000, 100.0), st)
    assert_near(floor?.differential_pressure_pa ?? 0.0, 30.0, 1e-3)
}

fn test_process_airspeed_clearing_wrong_restarts_ramp() -> void {
    let c = _config(AIRSPEED, 0x1, WRONG)
    let st = AirspeedState()
    let _a = fi.process_airspeed(c, 0, DifferentialPressure(1000000, 100.0), st)
    c.set(FailureInjectionMsg())
    assert_eq(
        fi.process_airspeed(c, 0, DifferentialPressure(61000000, 100.0), st)?.differential_pressure_pa,
        100.0
    )
    c.set(_cfg(AIRSPEED, 0x1, WRONG))
    assert_eq(
        fi.process_airspeed(c, 0, DifferentialPressure(62000000, 100.0), st)?.differential_pressure_pa,
        100.0
    )
}

fn test_process_airspeed_wrong_leaves_unselected_instance_untouched() -> void {
    let c = _config(AIRSPEED, 0x2, WRONG)
    let st = AirspeedState()
    let _a = fi.process_airspeed(c, 0, DifferentialPressure(1000000, 100.0), st)
    assert_eq(
        fi.process_airspeed(c, 0, DifferentialPressure(61000000, 100.0), st)?.differential_pressure_pa,
        100.0
    )
}

fn test_process_airspeed_off_suppresses_publication() -> void {
    let c = _config(AIRSPEED, 0x1, OFF)
    let dp = DifferentialPressure(1000000, 100.0)
    assert_true(fi.process_airspeed(c, 0, dp, AirspeedState()) is null)
    assert_eq(dp.differential_pressure_pa, 100.0)
}

fn test_process_airspeed_stuck_replays_last_good_sample() -> void {
    let c = Config()
    let st = AirspeedState()
    assert_true(fi.process_airspeed(c, 0, DifferentialPressure(1000000, 100.0), st) is not null)
    c.set(_cfg(AIRSPEED, 0x1, STUCK))
    let out = fi.process_airspeed(c, 0, DifferentialPressure(2000000, 250.0), st) ?? (throw ValueError("suppressed"))
    assert_eq(out.differential_pressure_pa, 100.0)
    assert_eq(out.timestamp, 2000000)
    assert_eq(out.timestamp_sample, 2000000)
}

fn _esc_status(n: int) -> EscStatus {
    let s = EscStatus()
    s.esc_count = n
    s.esc_online_flags = (1 << n) - 1
    for i in 0..n {
        let e = s.esc[i]
        e.actuator_function = fi.ACTUATOR_FUNCTION_MOTOR1 + i
        e.timestamp = 1000
        e.esc_voltage = 16.0
        e.esc_current = 5.0
        e.esc_rpm = 4000
    }
    return s
}

fn test_process_esc_off_reports_offline() -> void {
    let s = fi.process_esc(_config(ESC, 0x1, OFF), _esc_status(4))
    assert_eq(s.esc_online_flags & 0x1, 0)
    assert_eq(s.esc_online_flags & 0xE, 0xE)
}

fn test_process_esc_maps_by_actuator_function() -> void {
    let s = EscStatus()
    s.esc_count = 1
    s.esc_online_flags = 0x1
    s.esc[0].actuator_function = fi.ACTUATOR_FUNCTION_MOTOR1 + 2
    assert_eq(fi.process_esc(_config(ESC, 0x4, OFF), s).esc_online_flags & 0x1, 0)
}

fn test_process_esc_wrong_scales_telemetry_but_stays_online() -> void {
    let input = _esc_status(4)
    let s = fi.process_esc(_config(ESC, 0x1, WRONG), input)
    assert_eq(s.esc_online_flags & 0xF, 0xF)
    assert_eq(s.esc[0].esc_voltage, 1.600000023841858)
    assert_eq(s.esc[0].esc_current, 0.5)
    assert_eq(s.esc[0].esc_rpm, 40000)
    assert_eq(s.esc[1].esc_voltage, 16.0)
    assert_eq(input.esc[0].esc_voltage, 16.0)
}

fn test_traffic_off_suppresses_at_both_consumers() -> void {
    let c = _config(TRAFFIC, 0xFFFF, OFF)
    assert_false(fi.process_instance(c, TRAFFIC, 0))
    assert_eq(c.mode(TRAFFIC, 1), OFF)
}

fn test_traffic_ok_lets_reports_through() -> void {
    let c = Config()
    assert_true(fi.process_instance(c, TRAFFIC, 0))
    c.set(_cfg(TRAFFIC, 0xFFFF, OK))
    assert_true(fi.process_instance(c, TRAFFIC, 0))
    assert_eq(c.mode(TRAFFIC, 1), OK)
}

fn test_traffic_off_leaves_other_units_untouched() -> void {
    let c = _config(TRAFFIC, 0xFFFF, OFF)
    assert_eq(c.mode(GYRO, 1), OK)
    assert_true(fi.process_instance(c, GYRO, 0))
}

class FakeBattery {
    pub var remaining: float
    pub var warning: int

    pub fn init(self) {
        self.remaining = 0.800000011920929
        self.warning = 0
    }
}

fn test_process_battery_wrong_maps_severity_to_warning() -> void {
    let p = ParamStore()
    let c = _config(BATTERY, 0x1, WRONG)
    for (level, warning, name) in [
        (1, 1, "BAT_LOW_THR"),
        (2, 2, "BAT_CRIT_THR"),
        (3, 3, "BAT_EMERGEN_THR"),
        (99, 2, "BAT_CRIT_THR"),
    ] {
        let _s = p.set("SYS_FAIL_BAT_LVL", float(level))
        let threshold = p.get(name)
        let b = FakeBattery()
        assert_true(fi.process_battery(c, 1, b, p))
        assert_eq(b.warning, warning)
        assert_near(b.remaining, threshold - 0.01, 1e-7)
        assert_true(b.remaining < threshold)
    }
}

fn test_process_battery_off_suppresses_publication() -> void {
    let b = FakeBattery()
    assert_false(fi.process_battery(_config(BATTERY, 0x1, OFF), 1, b, null))
    assert_eq(b.remaining, 0.800000011920929)
    assert_eq(b.warning, 0)
}

fn test_process_battery_leaves_unselected_instance_untouched() -> void {
    let b = FakeBattery()
    assert_true(fi.process_battery(_config(BATTERY, 0x2, WRONG), 1, b, ParamStore()))
    assert_eq(b.remaining, 0.800000011920929)
    assert_eq(b.warning, 0)
}

fn test_process_motor_masks() -> void {
    assert_eq(fi.process_motor(_config(MOTOR, 0x5, OFF)), (0, 0x5))
    assert_eq(fi.process_motor(_config(MOTOR, 0x5, WRONG)), (0x5, 0))
    let m = FailureInjectionMsg()
    m.count = 2
    m.unit[0] = MOTOR
    m.instance_mask[0] = 0x1
    m.failure_type[0] = OFF
    m.unit[1] = MOTOR
    m.instance_mask[1] = 0x2
    m.failure_type[1] = WRONG
    let c = Config()
    c.set(m)
    assert_eq(fi.process_motor(c), (0x2, 0x1))
    assert_eq(fi.process_motor(Config()), (0, 0))
    assert_eq(fi.process_motor(_config(ESC, 0x1, OFF)), (0, 0))
    assert_eq(fi.process_motor(_config(MOTOR, 0x1, STUCK)), (0, 0))
    assert_eq(fi.process_motor(_config(MOTOR, 0xFFFF, OFF)), (0, 0xFFF))
}

#: Not in PX4's tests: `imu_offset` and `add_imu_offset` on a FIFO sample, against the formulas in FailureInjection.
fn test_process_imu_fifo_bias_drift_and_stuck() -> void {
    let p = ParamStore()
    let st = ImuFailureState()
    let f = SensorFifo()
    f.timestamp = 1000000
    f.scale = 0.0010652645
    f.samples = 1
    f.raw = [100, -100, 32760]
    let c = _config(GYRO, 0x1, WRONG)
    let out = fi.process_imu_fifo(c, GYRO, 0, f, st, p) ?? (throw ValueError("suppressed"))
    assert_eq(out.raw, [109, -91, 32767])
    assert_eq(f.raw, [100, -100, 32760])
    c.set(_cfg(GYRO, 0x1, DRIFT))
    let _a = fi.process_imu_fifo(c, GYRO, 0, f, st, p)
    assert_eq(st.drift_start, 1000000)
    let later = SensorFifo()
    later.timestamp = 11000000
    later.scale = f.scale
    later.raw = [0, 0, 0]
    assert_eq(fi.process_imu_fifo(c, GYRO, 0, later, st, p)?.raw, [9, 9, 9])
    c.set(_cfg(GYRO, 0x1, STUCK))
    let stuck = fi.process_imu_fifo(c, GYRO, 0, later, st, p) ?? (throw ValueError("suppressed"))
    assert_eq(stuck.raw, [0, 0, 0])
    assert_eq(st.drift_start, 0)
    c.set(_cfg(GYRO, 0x1, OFF))
    assert_true(fi.process_imu_fifo(c, GYRO, 0, later, st, p) is null)
}

fn _inject(m: FailureInjectionManager, params: list[float]) -> void {
    m.run(5000000, [VehicleCommand(420, params)])
}

#: FailureInjectionManager::handleCommand: instance from param3 when finite, else the param4 mask; acks, announcements
#: and a publish only on change.
fn test_manager_commands_acks_and_announcements() -> void {
    let topic = FailureInjectionTopic()
    let m = FailureInjectionManager(ParamStore(), topic)
    _inject(m, [4.0, 1.0, 1.0, 0.0])
    assert_eq(m.acks, [(420, 0)])
    assert_eq(m.messages, [(4, "Injected: gps off, instances 1")])
    assert_eq(topic.generation, 1)
    assert_eq(topic.msg.unit[0], 4)
    assert_eq(topic.msg.instance_mask[0], 1)
    _inject(m, [4.0, 1.0, 1.0])
    assert_eq(topic.generation, 1)
    assert_eq(m.messages.len(), 2)
    _inject(m, [101.0, 1.0, 0.0])
    assert_eq(m.messages[2], (4, "Injected: motor off, all instances"))
    _inject(m, [0.0, 5.0, 0.0])
    assert_eq(m.acks[3], (420, 3))
    _inject(m, [0.0, 1.0, 1.0])
    _inject(m, [1.0, 1.0, 1.0])
    _inject(m, [2.0, 1.0, 1.0])
    assert_eq(m.acks[6], (420, 1))
    _inject(m, [101.0, 0.0, 0.0])
    assert_eq(m.messages[m.messages.len() - 1], (4, "Cleared: motor, all instances"))
    _inject(m, [3.0, 1.0, math.NAN, 6.0])
    assert_eq(m.messages[m.messages.len() - 1], (4, "Injected: baro off, instances 2,3"))
    _inject(m, [4.0, 0.0, 1.0])
    assert_eq(m.messages[m.messages.len() - 1], (4, "Cleared: gps, instances 1"))
    _inject(m, [4.0, 1.0, 17.0])
    assert_eq(m.acks[m.acks.len() - 1], (420, 0))
    assert_eq(m.messages[m.messages.len() - 1], (4, "Cleared: gps, instances 1"))
}
