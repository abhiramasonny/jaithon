#: Health and arming checks against PX4: ReporterTest (HealthAndArmingChecksTest.cpp), the one-battery and ground cases
#: of batteryChecksTest.cpp and estimatorChecksTest.cpp, ekf_helper.cpp test ratios, other checks against checks/*.cpp.
import std.math as math
from std.test import assert_eq, assert_true, assert_false
from jaipx4.paramstore import ParamStore
import jaipx4.ekf as ekf
from jaipx4.estimator import Estimator
from jaipx4.failsafe import FailsafeFlags, VEHICLE_TYPE_ROTARY_WING
from jaipx4.health_checks import HealthChecks, HealthInputs, CheckContext, BatteryState, Report, NAV_ALL, NAV_NONE, LOG_INFO, LOG_WARNING, HC_REMOTE_CONTROL, HC_LOCAL_POSITION_ESTIMATE, HC_BATTERY, HC_GPS, HC_ACCEL, HC_ABSOLUTE_PRESSURE, estimator_gps_fail_flags, calibration_index
from jaipx4.topics import VehicleLocalPosition, VehicleGlobalPosition, VehicleAttitude, NAV_POSCTL, NAV_STAB, NAV_AUTO_MISSION, NAV_AUTO_LOITER, NAV_MANUAL, NAV_OFFBOARD, NAV_TERMINATION

const T: int = 20000000

class Fixture {
    pub var p: ParamStore
    pub var hc: HealthChecks
    pub var f: FailsafeFlags
    pub var c: CheckContext
    pub var h: HealthInputs

    pub fn init(self) {
        self.p = ParamStore()
        self.hc = HealthChecks(self.p)
        self.f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
        self.c = CheckContext()
        self.c.now = T
        self.c.nav_state = NAV_AUTO_LOITER
        self.c.gcs_connection_lost = false
        self.h = HealthInputs()
        let h = self.h
        h.accel_device_id = 1310988
        h.accel_timestamp = T
        h.gyro_device_id = 1310988
        h.gyro_timestamp = T
        h.mag_device_id = 197388
        h.mag_timestamp = T
        h.mag_preflight_time = T
        h.baro_device_id = 6620172
        h.baro_timestamp = T
        h.imu_status_time = T
        h.est_time = T
        h.est_mag_id = 197388
        h.cs_yaw_align = true
        h.cs_gnss_pos = true
    }

    pub fn begin(self) -> Report {
        self.hc.report.reset()
        return self.hc.report
    }

    pub fn finish(self) -> Report {
        let r = self.hc.report
        let _c = r.finalize()
        let _r = r.report(self.c.now, true)
        return r
    }

    pub fn has_text(self, text: str) -> bool {
        for (sev, t) in self.hc.report.texts {
            if t == text { return true }
        }
        return false
    }

    pub fn sensors(self) -> Report {
        let _r = self.begin()
        self.hc.accelerometer(self.c, self.h)
        self.hc.baro(self.c, self.h)
        self.hc.gyro(self.c, self.h)
        self.hc.imu_consistency(self.c, self.h)
        self.hc.magnetometer(self.c, self.h)
        return self.finish()
    }

    pub fn estimator(self, lpos: VehicleLocalPosition) -> Report {
        let _r = self.begin()
        self.hc.estimator(
            self.c,
            self.h,
            self.f,
            lpos,
            VehicleGlobalPosition(),
            VehicleAttitude(),
            0
        )
        return self.finish()
    }

    pub fn battery(self, b: BatteryState, armed: bool) -> Report {
        self.c.armed = armed
        let _r = self.begin()
        self.hc.battery(self.c, b, self.f)
        return self.finish()
    }
}

fn _battery(warning: int, remaining: float = 0.5) -> BatteryState {
    let b = BatteryState()
    b.timestamp = T
    b.warning = warning
    b.remaining = remaining
    return b
}

fn test_reporter_basic_no_checks_and_fail_all_modes() -> void {
    let r = Report()
    r.min_interval = 0
    assert_false(r.can_arm_in(NAV_AUTO_MISSION))
    r.reset()
    let _c = r.finalize()
    assert_true(r.can_arm_in(NAV_AUTO_MISSION))
    assert_eq(r.can_arm & 255, 255)
    assert_eq(r.arm_error, 0)
    assert_eq(r.is_present, 0)
    for nav in 0..23 {
        r.reset()
        r.arming_failure(NAV_ALL, HC_REMOTE_CONTROL, LOG_INFO, "")
        let _f = r.finalize()
        assert_false(r.can_arm_in(nav))
        assert_true(r.can_run_in(nav))
    }
}

fn test_reporter_mode_categories() -> void {
    let r = Report()
    let pos_stab = 1 << NAV_POSCTL | 1 << NAV_STAB
    r.reset()
    r.arming_failure(pos_stab, HC_REMOTE_CONTROL, LOG_WARNING, "")
    r.clear_can_run(pos_stab)
    r.health_failure(1 << NAV_POSCTL, HC_LOCAL_POSITION_ESTIMATE, LOG_INFO, "")
    r.present(HC_BATTERY)
    let _c = r.finalize()
    assert_true(r.can_arm_in(NAV_AUTO_MISSION))
    assert_true(r.can_run_in(NAV_AUTO_MISSION))
    assert_false(r.can_run_in(NAV_POSCTL))
    assert_eq(r.can_arm & 255, ~pos_stab & 255)
    assert_eq(r.arm_error, 0)
    assert_eq(r.arm_warning, HC_REMOTE_CONTROL)
    assert_eq(r.is_present, HC_BATTERY)
    assert_eq(r.health_warning, 0)
    r.reset()
    r.health_failure(1 << NAV_AUTO_MISSION, HC_REMOTE_CONTROL, LOG_WARNING, "")
    let _d = r.finalize()
    assert_false(r.can_arm_in(NAV_AUTO_MISSION))
    assert_eq(r.health_warning, HC_REMOTE_CONTROL)
    assert_eq(r.arm_warning, 0)
}

fn test_reporter_reports_a_result_once_and_rate_limits() -> void {
    let r = Report()
    r.min_interval = 0
    for i in 0..3 {
        r.reset()
        r.arming_failure(1 << NAV_POSCTL, HC_REMOTE_CONTROL, LOG_WARNING, "fail")
        let _c = r.finalize()
        assert_eq(r.report(T + i, false), i == 0)
        assert_false(r.can_arm_in(NAV_POSCTL))
    }
    let q = Report()
    q.reset()
    q.arming_failure(NAV_ALL, HC_REMOTE_CONTROL, LOG_WARNING, "a")
    let _a = q.finalize()
    assert_true(q.report(T, false))
    q.reset()
    let _b = q.finalize()
    assert_false(q.report(T + 1000000, false))
    q.reset()
    let _e = q.finalize()
    assert_true(q.report(T + 2000000, false))
}

fn test_accelerometer_missing_stale_uncalibrated() -> void {
    let x = Fixture()
    assert_true(x.sensors().can_arm_in(NAV_AUTO_LOITER))
    x.h.accel_timestamp = 0
    var r = x.sensors()
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_eq(r.health_error, HC_ACCEL)
    assert_true(x.has_text("Preflight Fail: Accel Sensor 0 missing"))
    x.h.accel_timestamp = T - 1000000
    r = x.sensors()
    assert_true(x.has_text("Preflight Fail: No valid data from Accel 0"))
    x.h.accel_timestamp = T
    x.h.accel_device_id = 42
    r = x.sensors()
    assert_true(x.has_text("Preflight Fail: Accel 0 uncalibrated"))
    assert_eq(r.arm_error, HC_ACCEL)
    assert_eq(r.health_error, 0)
    assert_eq(calibration_index(x.p, "ACC", 1310996), 1)
    assert_eq(calibration_index(x.p, "ACC", 0), -1)
}

fn test_gyro_and_baro() -> void {
    let x = Fixture()
    x.h.gyro_device_id = 7
    let _r = x.sensors()
    assert_true(x.has_text("Preflight Fail: Gyro 0 uncalibrated"))
    x.h.gyro_device_id = 1310988
    x.h.baro_timestamp = T - 2000000
    let r = x.sensors()
    assert_true(x.has_text("Preflight Fail: No valid data from Baro 0"))
    assert_eq(r.health_error, HC_ABSOLUTE_PRESSURE)
    let _s = x.p.set("SYS_HAS_BARO", 0.0)
    assert_true(x.sensors().can_arm_in(NAV_AUTO_LOITER))
}

fn test_imu_consistency_thresholds_and_armed() -> void {
    let x = Fixture()
    x.h.accel_inconsistency = 0.69
    x.h.gyro_inconsistency = 0.24
    assert_true(x.sensors().can_arm_in(NAV_AUTO_LOITER))
    x.h.accel_inconsistency = 0.71
    let r = x.sensors()
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_eq(r.arm_warning, HC_ACCEL)
    assert_true(x.has_text("Preflight Fail: Accel 0 inconsistent - check cal"))
    x.h.gyro_inconsistency = 0.26
    let _g = x.sensors()
    assert_true(x.has_text("Preflight Fail: Gyro 0 inconsistent - check cal"))
    x.c.armed = true
    assert_true(x.sensors().can_arm_in(NAV_AUTO_LOITER))
}

fn test_magnetometer_required_inconsistent_and_priority() -> void {
    let x = Fixture()
    x.h.mag_inconsistency_angle = math.radians(61.0)
    let r = x.sensors()
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Preflight Fail: Compasses 61° inconsistent"))
    x.h.mag_inconsistency_angle = 0.0
    x.h.mag_timestamp = T - 1000000
    let _s = x.sensors()
    assert_true(x.has_text("Preflight Fail: No valid data from Compass 0"))
    x.h.est_mag_id = 0
    assert_true(x.sensors().can_arm_in(NAV_AUTO_LOITER))
    x.h.mag_timestamp = T
    x.h.est_mag_id = 197388
    let _p = x.p.set("CAL_MAG0_PRIO", 0.0)
    let w = x.sensors()
    assert_false(w.can_arm_in(NAV_AUTO_LOITER))
    assert_eq(w.events[0].text, "Waiting for compass (found 0, required: 1)")
    assert_eq(w.texts.len(), 0)
    let _m = x.p.set("SYS_HAS_MAG", 0.0)
    assert_true(x.sensors().can_arm_in(NAV_AUTO_LOITER))
}

fn test_preflight_innovation_failure_is_reported_on_the_ground() -> void {
    let x = Fixture()
    let lpos = VehicleLocalPosition()
    x.h.ratio_hdg = 0.6
    var r = x.estimator(lpos)
    assert_true(r.arm_error & HC_LOCAL_POSITION_ESTIMATE != 0)
    assert_true(x.has_text("Preflight Fail: heading estimate invalid"))
    x.c.armed = true
    r = x.estimator(lpos)
    assert_false(r.arm_error & HC_LOCAL_POSITION_ESTIMATE != 0)
    x.c.armed = false
    x.h.ratio_hdg = math.NAN
    x.h.ratio_hgt = 0.51
    r = x.estimator(lpos)
    assert_true(r.arm_error & HC_LOCAL_POSITION_ESTIMATE != 0)
    assert_true(x.has_text("Preflight Fail: height estimate not stable"))
    x.h.ratio_hgt = 0.5
    r = x.estimator(lpos)
    assert_false(r.arm_error & HC_LOCAL_POSITION_ESTIMATE != 0)
}

fn test_magnetic_interference_is_reported_as_configured() -> void {
    let x = Fixture()
    let lpos = VehicleLocalPosition()
    x.h.mag_field_disturbed = true
    let _a = x.p.set("COM_ARM_MAG_STR", 1.0)
    var r = x.estimator(lpos)
    assert_true(r.arm_warning & HC_LOCAL_POSITION_ESTIMATE != 0)
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Preflight Fail: Strong magnetic interference"))
    let _b = x.p.set("COM_ARM_MAG_STR", 2.0)
    r = x.estimator(lpos)
    assert_true(r.arm_warning & HC_LOCAL_POSITION_ESTIMATE != 0)
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Preflight: Strong magnetic interference"))
    let _c = x.p.set("COM_ARM_MAG_STR", 0.0)
    r = x.estimator(lpos)
    assert_false(r.arm_warning & HC_LOCAL_POSITION_ESTIMATE != 0)
    let _d = x.p.set("COM_ARM_MAG_STR", 1.0)
    x.c.armed = true
    r = x.estimator(lpos)
    assert_false(r.arm_warning & HC_LOCAL_POSITION_ESTIMATE != 0)
}

fn test_a_failing_gnss_check_blocks_arming_as_configured() -> void {
    let x = Fixture()
    let lpos = VehicleLocalPosition()
    let good = x.estimator(lpos).can_arm
    assert_eq(estimator_gps_fail_flags(1024), 1)
    assert_eq(estimator_gps_fail_flags(16 | 512), 1 << 5 | 1 << 10)
    x.h.gnss_failed_checks = 1024
    let _a = x.p.set("COM_ARM_WO_GPS", 0.0)
    var r = x.estimator(lpos)
    assert_true(r.arm_error & HC_GPS != 0)
    assert_eq(r.can_arm, 0)
    assert_true(x.has_text("Preflight Fail: GPS fix too low"))
    let _b = x.p.set("COM_ARM_WO_GPS", 1.0)
    r = x.estimator(lpos)
    assert_false(r.arm_error & HC_GPS != 0)
    assert_true(r.arm_warning & HC_GPS != 0)
    assert_eq(r.can_arm, good)
    assert_true(x.has_text("Preflight: GPS fix too low"))
    let _c = x.p.set("COM_ARM_WO_GPS", 2.0)
    r = x.estimator(lpos)
    assert_false(r.arm_error & HC_GPS != 0)
    assert_false(r.arm_warning & HC_GPS != 0)
    let _d = x.p.set("COM_ARM_WO_GPS", 0.0)
    x.c.armed = true
    r = x.estimator(lpos)
    assert_false(r.arm_error & HC_GPS != 0)
}

fn test_heading_reference_and_preflight_position_innovation() -> void {
    let x = Fixture()
    let lpos = VehicleLocalPosition()
    lpos.xy_global = true
    lpos.xy_valid = true
    lpos.v_xy_valid = true
    lpos.z_valid = true
    lpos.eph = 0.5
    lpos.evh = 0.1
    lpos.timestamp = T
    x.c.now = T + 2000000
    lpos.timestamp = x.c.now
    let _w = x.estimator(lpos)
    assert_false(x.f.local_position_invalid)
    x.h.cs_yaw_align = false
    var r = x.estimator(lpos)
    assert_eq(r.failures_for(NAV_AUTO_LOITER), ["No heading reference"])
    assert_true(x.has_text("Preflight Fail: no heading reference"))
    assert_true(r.can_arm_in(NAV_STAB))
    x.h.cs_yaw_align = true
    x.h.ratio_pos_xy = 0.6
    r = x.estimator(lpos)
    assert_true(x.f.local_position_invalid)
    assert_true(x.has_text("Preflight Fail: horizontal position unstable"))
}

fn test_battery_charging_low_critical_and_latch_while_armed() -> void {
    let x = Fixture()
    var r = x.battery(_battery(7), false)
    assert_eq(x.f.battery_warning, 0)
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    r = x.battery(_battery(1), false)
    assert_eq(x.f.battery_warning, 1)
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Low battery\t"))
    r = x.battery(_battery(2), false)
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Critical battery\t"))
    r = x.battery(_battery(3), true)
    assert_eq(x.f.battery_warning, 3)
    assert_true(x.has_text("Emergency battery level\t"))
    r = x.battery(_battery(1), true)
    assert_eq(x.f.battery_warning, 3)
    r = x.battery(_battery(0), false)
    assert_eq(x.f.battery_warning, 0)
    let _a = x.p.set("COM_ARM_BAT_MIN", 0.6)
    r = x.battery(_battery(0, 0.5), false)
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
}

fn test_battery_disconnected_in_flight_is_critical_and_unknown_charge() -> void {
    let x = Fixture()
    let _a = x.battery(_battery(0), false)
    let _b = x.battery(_battery(0), true)
    let gone = _battery(0)
    gone.connected = false
    let _c = x.battery(gone, true)
    assert_eq(x.f.battery_warning, 2)
    assert_true(x.has_text("Battery 1 disconnected\t"))
    let y = Fixture()
    let r = y.battery(_battery(0, -1.0), false)
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(y.has_text("Preflight Fail: Battery 1 charge unknown, set BAT1_N_CELLS\t"))
}

fn test_manual_control_and_data_link() -> void {
    let x = Fixture()
    let _r = x.begin()
    x.hc.rc_and_data_link(x.c, x.h, x.f)
    x.hc.modes(x.c, x.f)
    var r = x.finish()
    assert_true(x.f.manual_control_signal_lost)
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    assert_false(r.can_arm_in(NAV_POSCTL))
    assert_false(r.can_arm_in(NAV_MANUAL))
    assert_false(r.can_run_in(NAV_POSCTL))
    assert_eq(r.arm_warning & HC_REMOTE_CONTROL, HC_REMOTE_CONTROL)
    x.h.manual_control_valid = true
    x.h.manual_control_time = T
    let _s = x.begin()
    x.hc.rc_and_data_link(x.c, x.h, x.f)
    x.hc.modes(x.c, x.f)
    r = x.finish()
    assert_false(x.f.manual_control_signal_lost)
    x.h.manual_control_time = T - 600000
    x.c.gcs_connection_lost = true
    let _t = x.begin()
    x.hc.rc_and_data_link(x.c, x.h, x.f)
    r = x.finish()
    assert_true(x.f.manual_control_signal_lost)
    assert_true(x.f.gcs_connection_lost)
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Preflight Fail: No connection to the GCS"))
    let _n = x.p.set("NAV_DLL_ACT", 0.0)
    let _u = x.begin()
    x.hc.rc_and_data_link(x.c, x.h, x.f)
    r = x.finish()
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    assert_eq(r.texts.len(), 0)
}

fn test_failure_detector_flags_and_refusal() -> void {
    let x = Fixture()
    let _r = x.begin()
    x.hc.failure_detector(x.f, true, false, false, false)
    var r = x.finish()
    assert_true(x.f.fd_critical_failure)
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Preflight Fail: Attitude failure (tilt)"))
    let _s = x.begin()
    x.hc.failure_detector(x.f, false, true, false, true)
    r = x.finish()
    assert_false(x.f.fd_critical_failure)
    assert_true(x.f.fd_alt_loss)
    assert_true(x.f.fd_imbalanced_prop)
    assert_true(x.has_text("Preflight Fail: Altitude failure"))
    assert_true(x.has_text("Preflight Fail: Imbalanced propeller detected"))
}

const F_AID_TRF: int = 2535
const AID_STRIDE: int = 18

fn test_ekf_status_report_follows_ekf_helper_test_ratios() -> void {
    let e = Estimator()
    let out = [0.0] * ekf.ST_SIZE
    ekf.ekf_status_report(e.f, e.b, out)
    for k in 0..5 { assert_true(out[k] != out[k]) }
    e.b[ekf.B_CS + 9] = true
    e.f[F_AID_TRF] = 0.36
    e.b[ekf.B_CS + 11] = true
    e.f[F_AID_TRF + AID_STRIDE] = -0.16
    e.b[ekf.B_CS + 44] = true
    e.f[F_AID_TRF + 3 * AID_STRIDE] = -0.25
    e.f[F_AID_TRF + 3 * AID_STRIDE + 1] = 0.09
    e.f[F_AID_TRF + 3 * AID_STRIDE + 2] = 0.16
    ekf.ekf_status_report(e.f, e.b, out)
    assert_true(out[ekf.ST_HDG] != out[ekf.ST_HDG])
    assert_true(abs(out[ekf.ST_VEL_XY] - 0.5) < 1e-6)
    assert_true(abs(out[ekf.ST_VEL_Z] - 0.4) < 1e-6)
    assert_true(out[ekf.ST_POS_XY] != out[ekf.ST_POS_XY])
    assert_true(abs(out[ekf.ST_HGT] - 0.5) < 1e-6)
}

fn test_system_geofence_esc_and_open_drone_id() -> void {
    let x = Fixture()
    x.c.nav_state = NAV_TERMINATION
    let _a = x.begin()
    x.hc.system(x.c, x.h, x.f)
    var r = x.finish()
    assert_false(r.can_arm_in(NAV_TERMINATION))
    assert_true(x.has_text("Preflight Fail: Flight termination active"))
    x.c.nav_state = NAV_AUTO_LOITER
    let _w = x.p.set("COM_ARM_WO_GPS", 0.0)
    x.f.global_position_invalid = true
    let _b = x.begin()
    x.hc.system(x.c, x.h, x.f)
    r = x.finish()
    assert_true(x.has_text("Preflight Fail: Global position estimate required"))
    let _c = x.begin()
    x.hc.geofence(x.f, 2, false, true, false)
    r = x.finish()
    assert_true(x.f.geofence_breached)
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Geofence: exceeding maximum altitude above Home\t"))
    let _d = x.begin()
    x.hc.geofence(x.f, 0, false, true, false)
    r = x.finish()
    assert_false(x.f.geofence_breached)
    x.f.fd_motor_stuck_failure = true
    x.f.fd_motor_failure = true
    let _e = x.begin()
    x.hc.esc(x.c, x.h, x.f)
    r = x.finish()
    assert_false(x.f.fd_motor_stuck_failure)
    assert_true(x.f.fd_motor_failure)
    x.h.esc_count = 4
    let _f = x.begin()
    x.hc.esc(x.c, x.h, x.f)
    r = x.finish()
    assert_false(x.f.fd_motor_failure)
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    let _g = x.begin()
    x.hc.open_drone_id(x.f)
    r = x.finish()
    assert_true(x.f.remote_id_unhealthy)
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    let _o = x.p.set("COM_ARM_ODID", 2.0)
    let _h = x.begin()
    x.hc.open_drone_id(x.f)
    r = x.finish()
    assert_false(r.can_arm_in(NAV_AUTO_LOITER))
    assert_true(x.has_text("Preflight Fail: Open Drone ID system missing"))
}

fn test_offboard_signal_and_specific_reasons() -> void {
    let x = Fixture()
    let _a = x.begin()
    x.hc.offboard(x.c, x.f, 0, [false, false, false, false, false])
    var r = x.finish()
    assert_true(x.f.offboard_control_signal_lost)
    assert_eq(r.failures_for(NAV_OFFBOARD), ["No offboard signal"])
    assert_false(r.can_run_in(NAV_OFFBOARD))
    assert_true(r.can_arm_in(NAV_AUTO_LOITER))
    x.f.local_position_invalid = false
    let _b = x.begin()
    x.hc.offboard(x.c, x.f, T, [true, false, false, false, false])
    r = x.finish()
    assert_false(x.f.offboard_control_signal_lost)
    assert_true(r.can_arm_in(NAV_OFFBOARD))
    x.f.local_position_invalid = true
    let _c = x.begin()
    x.hc.offboard(x.c, x.f, T, [true, false, false, false, false])
    r = x.finish()
    assert_eq(r.failures_for(NAV_OFFBOARD), ["Offboard requires local position"])
    let _d = x.begin()
    x.hc.offboard(x.c, x.f, T - 2000000, [false, true, false, false, false])
    r = x.finish()
    assert_true(x.f.offboard_control_signal_lost)
    assert_eq(r.failures_for(NAV_OFFBOARD), ["No offboard signal"])
}
