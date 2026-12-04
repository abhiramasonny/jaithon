#: PX4's commander health and arming checks (src/modules/commander/HealthAndArmingChecks): the `Report` that turns
#: failures into per-mode arming and mode-switch refusals and rate-limited messages, and the checks SITL runs.
import std.math as math
import .ieee as ie
from .paramstore import ParamStore
from .failsafe import FailsafeFlags
from .topics import VehicleLocalPosition, VehicleGlobalPosition, VehicleAttitude, NAV_AUTO_TAKEOFF, NAV_TERMINATION

pub const NAV_ALL: int = 4294967295
pub const NAV_NONE: int = 0

pub const LOG_EMERGENCY: int = 0
pub const LOG_ALERT: int = 1
pub const LOG_CRITICAL: int = 2
pub const LOG_ERROR: int = 3
pub const LOG_WARNING: int = 4
pub const LOG_NOTICE: int = 5
pub const LOG_INFO: int = 6
pub const LOG_DISABLED: int = 9

pub const SEV_EMERGENCY: int = 0
pub const SEV_CRITICAL: int = 2
pub const SEV_WARNING: int = 4
pub const SEV_INFO: int = 6

pub const HC_ABSOLUTE_PRESSURE: int = 2
pub const HC_GPS: int = 8
pub const HC_REMOTE_CONTROL: int = 128
pub const HC_MOTORS_ESCS: int = 256
pub const HC_BATTERY: int = 2048
pub const HC_COMMUNICATION_LINKS: int = 4096
pub const HC_ATTITUDE_ESTIMATE: int = 65536
pub const HC_LOCAL_POSITION_ESTIMATE: int = 131072
pub const HC_SYSTEM: int = 1048576
pub const HC_GLOBAL_POSITION_ESTIMATE: int = 16777216
pub const HC_MAGNETOMETER: int = 134217728
pub const HC_ACCEL: int = 268435456
pub const HC_GYRO: int = 536870912
pub const HC_OPEN_DRONE_ID: int = 1073741824

pub const GPS_FAIL_FIX: int = 0
pub const GPS_FAIL_NSATS: int = 1
pub const GPS_FAIL_PDOP: int = 2
pub const GPS_FAIL_HORZ_ERR: int = 3
pub const GPS_FAIL_VERT_ERR: int = 4
pub const GPS_FAIL_SPD_ERR: int = 5
pub const GPS_FAIL_HORZ_DRIFT: int = 6
pub const GPS_FAIL_VERT_DRIFT: int = 7
pub const GPS_FAIL_HORZ_SPD: int = 8
pub const GPS_FAIL_VERT_SPD: int = 9
pub const GPS_FAIL_SPOOFED: int = 10
pub const GPS_FAIL_JAMMED: int = 11
pub const GPS_FAIL_HKIN: int = 12

const PREFLIGHT_TEST_RATIO: float = 0.5

#: EKF2.cpp `toEstimatorStatusCheckFlags`: `vehicle_gnss` check bits to `estimator_status.gps_check_fail_flags` bits.
pub fn estimator_gps_fail_flags(failed: int) -> int {
    let pairs: list[tuple[int, int]] = [
        (1024, GPS_FAIL_FIX),
        (1, GPS_FAIL_NSATS),
        (2, GPS_FAIL_PDOP),
        (4, GPS_FAIL_HORZ_ERR),
        (8, GPS_FAIL_VERT_ERR),
        (16, GPS_FAIL_SPD_ERR),
        (32, GPS_FAIL_HORZ_DRIFT),
        (64, GPS_FAIL_VERT_DRIFT),
        (128, GPS_FAIL_HORZ_SPD),
        (256, GPS_FAIL_VERT_SPD),
        (512, GPS_FAIL_SPOOFED),
        (2048, GPS_FAIL_JAMMED),
        (4096, GPS_FAIL_HKIN),
    ]
    var out = 0
    for (check, bit) in pairs {
        if failed & check != 0 { out |= 1 << bit }
    }
    return out
}

#: `calibration::FindCurrentCalibrationIndex`: the `CAL_<type>n_ID` slot holding `device_id`, or -1.
pub fn calibration_index(p: ParamStore, sensor: str, device_id: int) -> int {
    if device_id == 0 { return -1 }
    for i in 0..4 {
        let name = f"CAL_{sensor}{i}_ID"
        if not p.has(name) { continue }
        if p.get_int(name) == device_id { return i }
    }
    return -1
}

#: The topics the checks read besides the commander's own state. Timestamps of 0 mean never published.
pub class HealthInputs {
    pub var accel_device_id: int
    pub var accel_timestamp: int
    pub var gyro_device_id: int
    pub var gyro_timestamp: int
    pub var mag_device_id: int
    pub var mag_timestamp: int
    pub var baro_device_id: int
    pub var baro_timestamp: int
    pub var imu_status_time: int
    pub var accel_inconsistency: float
    pub var gyro_inconsistency: float
    pub var mag_preflight_time: int
    pub var mag_inconsistency_angle: float
    pub var est_time: int
    pub var est_accel_id: int
    pub var est_gyro_id: int
    pub var est_mag_id: int
    pub var est_baro_id: int
    pub var ratio_hdg: float
    pub var ratio_vel_xy: float
    pub var ratio_vel_z: float
    pub var ratio_pos_xy: float
    pub var ratio_hgt: float
    pub var mag_field_disturbed: bool
    pub var cs_gnss_pos: bool
    pub var cs_mag_fault: bool
    pub var cs_gnss_yaw_fault: bool
    pub var cs_yaw_align: bool
    pub var cs_inertial_dr: bool
    pub var cs_wind_dr: bool
    pub var gnss_failed_checks: int
    pub var bias_time: int
    pub var gyro_bias: list[float]
    pub var gyro_bias_var: list[float]
    pub var accel_bias: list[float]
    pub var accel_bias_var: list[float]
    pub var esc_count: int
    pub var manual_control_advertised: bool
    pub var manual_control_valid: bool
    pub var manual_control_time: int
    pub var safety_off: bool

    pub fn init(self) {
        self.accel_device_id = 0
        self.accel_timestamp = 0
        self.gyro_device_id = 0
        self.gyro_timestamp = 0
        self.mag_device_id = 0
        self.mag_timestamp = 0
        self.baro_device_id = 0
        self.baro_timestamp = 0
        self.imu_status_time = 0
        self.accel_inconsistency = 0.0
        self.gyro_inconsistency = 0.0
        self.mag_preflight_time = 0
        self.mag_inconsistency_angle = 0.0
        self.est_time = 0
        self.est_accel_id = 0
        self.est_gyro_id = 0
        self.est_mag_id = 0
        self.est_baro_id = 0
        self.ratio_hdg = math.NAN
        self.ratio_vel_xy = math.NAN
        self.ratio_vel_z = math.NAN
        self.ratio_pos_xy = math.NAN
        self.ratio_hgt = math.NAN
        self.mag_field_disturbed = false
        self.cs_gnss_pos = false
        self.cs_mag_fault = false
        self.cs_gnss_yaw_fault = false
        self.cs_yaw_align = false
        self.cs_inertial_dr = false
        self.cs_wind_dr = false
        self.gnss_failed_checks = 0
        self.bias_time = 0
        self.gyro_bias = [0.0, 0.0, 0.0]
        self.gyro_bias_var = [0.0, 0.0, 0.0]
        self.accel_bias = [0.0, 0.0, 0.0]
        self.accel_bias_var = [0.0, 0.0, 0.0]
        self.esc_count = 0
        self.manual_control_advertised = true
        self.manual_control_valid = false
        self.manual_control_time = 0
        self.safety_off = true
    }
}

#: One reported failure: the event text, the modes whose arming it refuses, and the modes it is reported for.
pub class CheckEvent {
    pub var text: str
    pub var fail_modes: int
    pub var modes: int

    pub fn init(self, text: str, fail_modes: int, modes: int) {
        self.text = text
        self.fail_modes = fail_modes
        self.modes = modes
    }
}

#: `Report` (Common.cpp): one pass of results, compared with the previous pass to decide when to report.
pub class Report {
    pub var can_arm: int
    pub var can_run: int
    pub var arm_error: int
    pub var arm_warning: int
    pub var health_error: int
    pub var health_warning: int
    pub var is_present: int
    pub var valid: bool
    pub var events: list[CheckEvent]
    pub var texts: list[tuple[int, str]]
    pub var results_changed: bool
    var prev: list[int]
    var prev_events: list[str]
    var last_report: int
    var already_reported: bool
    var had_unreported: bool
    pub var min_interval: int

    pub fn init(self) {
        self.prev = [-1, -1, -1, -1, -1, -1, -1, 0]
        self.prev_events = []
        self.last_report = 0
        self.already_reported = false
        self.had_unreported = false
        self.min_interval = 2000000
        self.results_changed = false
        self.reset()
    }

    #: Start a pass (`Report::reset`).
    pub fn reset(self) -> void {
        self.can_arm = NAV_ALL
        self.can_run = NAV_ALL
        self.arm_error = 0
        self.arm_warning = 0
        self.health_error = 0
        self.health_warning = 0
        self.is_present = 0
        self.valid = false
        self.events = []
        self.texts = []
        self.results_changed = false
    }

    fn _event(self, text: str, fail_modes: int, message_modes: int) -> void {
        let modes = if message_modes == NAV_NONE { NAV_ALL } else { message_modes }
        self.events.push(CheckEvent(text, fail_modes, modes))
    }

    #: `Report::healthFailure`: a health error or warning that refuses arming in `modes`.
    pub fn health_failure(self, modes: int, component: int, level: int, text: str) -> void {
        if level <= LOG_ERROR {
            self.health_error |= component
        } elif level <= LOG_WARNING {
            self.health_warning |= component
        }
        self.clear_arming(modes)
        self._event(text, modes, modes)
    }

    #: `Report::armingCheckFailure`: an arming check that refuses arming in `fail_modes`, reported for `message_modes`.
    pub fn arming_failure(
        self,
        fail_modes: int,
        component: int,
        level: int,
        text: str,
        message_modes: int = -1
    ) -> void {
        if level <= LOG_ERROR {
            self.arm_error |= component
        } elif level <= LOG_WARNING {
            self.arm_warning |= component
        }
        self.clear_arming(fail_modes)
        self._event(text, fail_modes, if message_modes < 0 {
            fail_modes
        } else {
            message_modes | fail_modes
        })
    }

    #: `clearArmingBits`.
    pub fn clear_arming(self, modes: int) -> void { self.can_arm = self.can_arm & ~modes & NAV_ALL }

    #: `clearCanRunBits`.
    pub fn clear_can_run(self, modes: int) -> void {
        self.can_run = self.can_run & ~modes & NAV_ALL
    }

    #: `setIsPresent`.
    pub fn present(self, component: int) -> void { self.is_present |= component }

    #: A `mavlink_log_*` text, sent only when the pass is reported.
    pub fn say(self, severity: int, text: str) -> void { self.texts.push((severity, text)) }

    #: `Report::finalize`: whether the results differ from the previous pass.
    pub fn finalize(self) -> bool {
        self.valid = true
        self.already_reported = false
        let cur = [
            self.can_arm,
            self.can_run,
            self.arm_error,
            self.arm_warning,
            self.health_error,
            self.health_warning,
            self.is_present,
            1,
        ]
        let ev: list[str] = []
        for e in self.events { ev.push(f"{e.text}|{e.modes}") }
        var changed = ev.len() != self.prev_events.len()
        if not changed {
            for i in 0..ev.len() {
                if ev[i] != self.prev_events[i] { changed = true }
            }
        }
        for i in 0..cur.len() {
            if cur[i] != self.prev[i] { changed = true }
        }
        self.prev = cur
        self.prev_events = ev
        self.results_changed = changed
        return changed
    }

    #: `Report::report`: whether this pass is reported now (rate limited to one per 2 s unless forced).
    pub fn report(self, now: int, force: bool) -> bool {
        let diff = self.had_unreported or self.results_changed
        if now < self.last_report + self.min_interval and not force {
            if diff { self.had_unreported = true }
            return false
        }
        if not (diff and not self.already_reported or force) { return false }
        self.last_report = now
        self.already_reported = true
        self.had_unreported = false
        return true
    }

    #: `canArm`.
    pub fn can_arm_in(self, nav: int) -> bool { return self.valid and self.can_arm & 1 << nav != 0 }

    #: `canRun`.
    pub fn can_run_in(self, nav: int) -> bool { return self.valid and self.can_run & 1 << nav != 0 }

    #: The texts of the failures that refuse arming in `nav`.
    pub fn failures_for(self, nav: int) -> list[str] {
        let out: list[str] = []
        for e in self.events {
            if e.fail_modes & 1 << nav != 0 { out.push(e.text) }
        }
        return out
    }
}

#: The commander state the checks read (`Context` plus the commander's own topics).
pub class CheckContext {
    pub var now: int
    pub var armed: bool
    pub var nav_state: int
    pub var arming_request: bool
    pub var gcs_connection_lost: bool

    pub fn init(self) {
        self.now = 0
        self.armed = false
        self.nav_state = 0
        self.arming_request = false
        self.gcs_connection_lost = true
    }
}

#: The battery as `battery_status` instance 0 reports it.
pub class BatteryState {
    pub var timestamp: int
    pub var connected: bool
    pub var required: bool
    pub var remaining: float
    pub var warning: int
    pub var faults: int
    pub var time_remaining_s: float

    pub fn init(self) {
        self.timestamp = 0
        self.connected = true
        self.required = false
        self.remaining = 1.0
        self.warning = 0
        self.faults = 0
        self.time_remaining_s = math.NAN
    }
}

#: The checks with their state across passes.
pub class HealthChecks {
    pub var report: Report
    var p: ParamStore
    var last_lpos_fail: int
    var last_lpos_relaxed_fail: int
    var last_gpos_fail: int
    var last_gpos_relaxed_fail: int
    var last_lvel_fail: int
    var last_valid_manual: int
    var battery_last_armed: bool
    var battery_connected_at_arming: bool
    var gps_was_fused: bool
    var gnss_spoofed: bool
    var gnss_jammed: bool
    var nav_failure_warned: bool
    var esc_start: int

    pub fn init(self, p: ParamStore, now: int = 0) {
        self.p = p
        self.report = Report()
        self.last_lpos_fail = now
        self.last_lpos_relaxed_fail = now
        self.last_gpos_fail = now
        self.last_gpos_relaxed_fail = now
        self.last_lvel_fail = now
        self.last_valid_manual = 0
        self.battery_last_armed = false
        self.battery_connected_at_arming = false
        self.gps_was_fused = false
        self.gnss_spoofed = false
        self.gnss_jammed = false
        self.nav_failure_warned = false
        self.esc_start = now
    }

    fn _imu_sensor(
        self,
        c: CheckContext,
        sensor: str,
        name: str,
        event_name: str,
        component: int,
        device_id: int,
        timestamp: int
    ) -> void {
        let r = self.report
        let exists = timestamp != 0
        var valid = false
        var cal_valid = false
        if exists {
            valid = device_id != 0 and c.now < timestamp + 1000000
            cal_valid = calibration_index(self.p, sensor, device_id) >= 0
            r.present(component)
        }
        if valid and cal_valid { return }
        if not exists {
            r.health_failure(NAV_ALL, component, LOG_ERROR, f"{event_name} sensor 0 missing")
            r.say(SEV_CRITICAL, f"Preflight Fail: {name} Sensor 0 missing")
        } elif not valid {
            r.health_failure(NAV_ALL, component, LOG_ERROR, f"No valid data from {event_name} 0")
            r.say(SEV_CRITICAL, f"Preflight Fail: No valid data from {name} 0")
        } else {
            r.arming_failure(NAV_ALL, component, LOG_ERROR, f"{event_name} 0 uncalibrated")
            r.say(SEV_CRITICAL, f"Preflight Fail: {name} 0 uncalibrated")
        }
    }

    #: `AccelerometerChecks` (instance 0, the only one SITL has).
    pub fn accelerometer(self, c: CheckContext, h: HealthInputs) -> void {
        self._imu_sensor(
            c,
            "ACC",
            "Accel",
            "Accelerometer",
            HC_ACCEL,
            h.accel_device_id,
            h.accel_timestamp
        )
    }

    #: `GyroChecks`.
    pub fn gyro(self, c: CheckContext, h: HealthInputs) -> void {
        self._imu_sensor(c, "GYRO", "Gyro", "Gyro", HC_GYRO, h.gyro_device_id, h.gyro_timestamp)
    }

    #: `BaroChecks` with SYS_HAS_BARO; the single barometer is the primary once `vehicle_air_data` has published.
    pub fn baro(self, c: CheckContext, h: HealthInputs) -> void {
        if not self.p.get_bool("SYS_HAS_BARO") { return }
        let r = self.report
        let exists = h.baro_timestamp != 0
        if not exists {
            r.health_failure(NAV_ALL, HC_ABSOLUTE_PRESSURE, LOG_ERROR, "Barometer 0 missing")
            r.say(SEV_CRITICAL, "Preflight Fail: barometer 0 missing")
            return
        }
        r.present(HC_ABSOLUTE_PRESSURE)
        let valid = h.baro_device_id != 0 and c.now < h.baro_timestamp + 1000000
        if not valid {
            r.health_failure(
                NAV_ALL,
                HC_ABSOLUTE_PRESSURE,
                LOG_ERROR,
                "No valid data from barometer 0"
            )
            r.say(SEV_CRITICAL, "Preflight Fail: No valid data from Baro 0")
        }
    }

    #: `ImuConsistencyChecks`: COM_ARM_IMU_ACC / COM_ARM_IMU_GYR against `sensors_status_imu`, disarmed only.
    pub fn imu_consistency(self, c: CheckContext, h: HealthInputs) -> void {
        if h.imu_status_time == 0 or c.armed { return }
        let r = self.report
        let acc = if h.accel_device_id != 0 and ie.gt(h.accel_inconsistency, 0.0) {
            h.accel_inconsistency
        } else {
            0.0
        }
        let acc_thr = self.p.get("COM_ARM_IMU_ACC")
        if acc > acc_thr {
            r.arming_failure(NAV_ALL, HC_ACCEL, LOG_WARNING, "Accel 0 inconsistent")
            r.say(SEV_CRITICAL, "Preflight Fail: Accel 0 inconsistent - check cal")
        }
        let gyr = if h.gyro_device_id != 0 and ie.gt(h.gyro_inconsistency, 0.0) {
            h.gyro_inconsistency
        } else {
            0.0
        }
        if gyr > self.p.get("COM_ARM_IMU_GYR") {
            r.arming_failure(NAV_ALL, HC_GYRO, LOG_WARNING, "Gyro 0 inconsistent")
            r.say(SEV_CRITICAL, "Preflight Fail: Gyro 0 inconsistent - check cal")
        }
    }

    #: `MagnetometerChecks` with SYS_HAS_MAG and the COM_ARM_MAG_ANG consistency check.
    pub fn magnetometer(self, c: CheckContext, h: HealthInputs) -> void {
        let has_mag = self.p.get_int("SYS_HAS_MAG")
        if has_mag == 0 { return }
        let r = self.report
        var had_failure = false
        var num_cal = 0
        let exists = h.mag_timestamp != 0
        var valid = false
        var cal_valid = false
        if exists {
            valid = h.mag_device_id != 0 and c.now < h.mag_timestamp + 1000000
            let idx = calibration_index(self.p, "MAG", h.mag_device_id)
            cal_valid = idx >= 0
            if cal_valid and self.p.get_int(f"CAL_MAG{idx}_PRIO") > 0 { num_cal += 1 }
            r.present(HC_MAGNETOMETER)
        }
        let required = h.mag_device_id != 0 and h.est_time != 0 and h.est_mag_id == h.mag_device_id
        let fault = required and h.cs_mag_fault
        if required and not (valid and cal_valid and not fault) {
            if not exists {
                r.health_failure(NAV_ALL, HC_MAGNETOMETER, LOG_ERROR, "Compass sensor 0 missing")
                r.say(SEV_CRITICAL, "Preflight Fail: Compass Sensor 0 missing")
            } elif not valid {
                r.health_failure(
                    NAV_ALL,
                    HC_MAGNETOMETER,
                    LOG_ERROR,
                    "No valid data from Compass 0"
                )
                r.say(SEV_CRITICAL, "Preflight Fail: No valid data from Compass 0")
            } elif not cal_valid {
                r.arming_failure(NAV_ALL, HC_MAGNETOMETER, LOG_ERROR, "Compass 0 uncalibrated")
                r.say(SEV_CRITICAL, "Preflight Fail: Compass 0 uncalibrated")
            } elif fault {
                r.arming_failure(
                    NAV_ALL,
                    HC_MAGNETOMETER,
                    LOG_ERROR,
                    "Estimator fault due to Compass 0"
                )
                r.say(SEV_CRITICAL, "Preflight Fail: Compass 0 fault")
            }
            had_failure = true
        }
        if not had_failure and not c.armed {
            let ang = self.p.get("COM_ARM_MAG_ANG")
            if ang >= 0.0 and
                h.mag_preflight_time != 0 and
                ie.gt(h.mag_inconsistency_angle, math.radians(ang)) {
                let deg = int(math.degrees(h.mag_inconsistency_angle))
                r.arming_failure(
                    NAV_ALL,
                    HC_MAGNETOMETER,
                    LOG_ERROR,
                    f"Compass inconsistent by {deg} degrees"
                )
                r.say(SEV_CRITICAL, f"Preflight Fail: Compasses {deg}° inconsistent")
            }
            if num_cal < has_mag {
                r.arming_failure(
                    NAV_ALL,
                    HC_MAGNETOMETER,
                    LOG_INFO,
                    f"Waiting for compass (found {num_cal}, required: {has_mag})"
                )
            }
        }
    }

    #: `EscChecks` without ESC telemetry checks: COM_ARM_CHK_ESCS and FD_ACT_EN gate everything SITL could report.
    pub fn esc(self, c: CheckContext, h: HealthInputs, f: FailsafeFlags) -> void {
        f.fd_motor_stuck_failure = false
        if h.esc_count > 0 {
            self.report.present(HC_MOTORS_ESCS)
            f.fd_motor_failure = false
        } elif self.p.get_int("COM_ARM_CHK_ESCS") > 0 and c.now > self.esc_start + 3000000 {
            self.report.health_failure(
                NAV_ALL,
                HC_MOTORS_ESCS,
                LOG_CRITICAL,
                "ESC telemetry missing"
            )
            self.report.say(SEV_CRITICAL, "Preflight Fail: ESC telemetry missing")
        }
    }

    fn _validity(
        self,
        now: int,
        valid: bool,
        acc: float,
        req: float,
        ts: int,
        last_fail: int,
        was_valid: bool
    ) -> list[int] {
        var v = was_valid
        var lf = last_fail
        let stale = now > ts + 1000000 or ts == 0
        let req_acc = if was_valid { req * 2.5 } else { req }
        if valid and not stale and ie.lt(acc, req_acc) {
            if not was_valid and now > lf + 1000000 { v = true }
        } else {
            v = false
            lf = now
        }
        return [if v { 1 } else { 0 }, lf]
    }

    #: `EstimatorChecks`: pre-flight innovations, magnetic interference, GNSS fusion and checks, sensor bias,
    #: heading reference, the position/velocity/attitude mode-requirement flags and low position accuracy.
    pub fn estimator(
        self,
        c: CheckContext,
        h: HealthInputs,
        f: FailsafeFlags,
        lpos: VehicleLocalPosition,
        gpos: VehicleGlobalPosition,
        att: VehicleAttitude,
        rates_time: int
    ) -> void {
        let r = self.report
        let required = f.mode_req_attitude
        let fail_vel_xy = ie.lt(PREFLIGHT_TEST_RATIO, h.ratio_vel_xy)
        let fail_pos_xy = ie.lt(PREFLIGHT_TEST_RATIO, h.ratio_pos_xy)
        let missing = h.est_time == 0
        if not missing {
            self._innovations_preflight(c, h, f, required)
            self._mag_interference(c, h, required)
            if self.p.get_bool("SYS_HAS_GPS") { self._gnss_fusion(c, h, f) }
            self._status_flags(c, h, f, lpos)
            r.present(HC_LOCAL_POSITION_ESTIMATE)
            self._sensor_bias(c, h, required)
        } elif not self.p.get_bool("EKF2_EN") {
            r.present(HC_LOCAL_POSITION_ESTIMATE)
            self._sensor_bias(c, h, required)
        }
        self._mode_requirement_flags(c, f, fail_vel_xy, fail_pos_xy, lpos, gpos, att, rates_time)
        self._low_position_accuracy(c, f, lpos)
    }

    fn _innovations_preflight(
        self,
        c: CheckContext,
        h: HealthInputs,
        f: FailsafeFlags,
        required: int
    ) -> void {
        if c.armed { return }
        let r = self.report
        let heading_required = f.mode_req_local_position |
            f.mode_req_local_position_relaxed |
            1 << NAV_AUTO_TAKEOFF
        let comp = HC_LOCAL_POSITION_ESTIMATE
        if ie.lt(PREFLIGHT_TEST_RATIO, h.ratio_hdg) {
            r.arming_failure(heading_required, comp, LOG_ERROR, "Heading estimate invalid")
            r.say(SEV_CRITICAL, "Preflight Fail: heading estimate invalid")
        } elif ie.lt(PREFLIGHT_TEST_RATIO, h.ratio_vel_xy) {
            r.arming_failure(required, comp, LOG_ERROR, "Horizontal velocity unstable")
            r.say(SEV_CRITICAL, "Preflight Fail: horizontal velocity unstable")
        } elif ie.lt(PREFLIGHT_TEST_RATIO, h.ratio_vel_z) {
            r.arming_failure(required, comp, LOG_ERROR, "Vertical velocity unstable")
            r.say(SEV_CRITICAL, "Preflight Fail: vertical velocity unstable")
        } elif ie.lt(PREFLIGHT_TEST_RATIO, h.ratio_pos_xy) {
            r.arming_failure(required, comp, LOG_ERROR, "Horizontal position unstable")
            r.say(SEV_CRITICAL, "Preflight Fail: horizontal position unstable")
        } elif ie.lt(PREFLIGHT_TEST_RATIO, h.ratio_hgt) {
            r.arming_failure(required, comp, LOG_ERROR, "Height estimate not stable")
            r.say(SEV_CRITICAL, "Preflight Fail: height estimate not stable")
        }
    }

    fn _mag_interference(self, c: CheckContext, h: HealthInputs, required: int) -> void {
        let mode = self.p.get_int("COM_ARM_MAG_STR")
        if mode == 0 or c.armed or not h.mag_field_disturbed { return }
        let deny = mode == 1
        self.report.arming_failure(if deny {
            required
        } else {
            NAV_NONE
        }, HC_LOCAL_POSITION_ESTIMATE, LOG_WARNING, "Strong magnetic interference")
        if deny {
            self.report.say(SEV_CRITICAL, "Preflight Fail: Strong magnetic interference")
        } else {
            self.report.say(SEV_WARNING, "Preflight: Strong magnetic interference")
        }
    }

    fn _gnss_fusion(self, c: CheckContext, h: HealthInputs, f: FailsafeFlags) -> void {
        let r = self.report
        let fused = h.cs_gnss_pos
        if fused { r.present(HC_GPS) }
        self.gps_was_fused = fused
        let flags = if self.p.get_int("EKF2_GPS_CTRL") != 0 {
            estimator_gps_fail_flags(h.gnss_failed_checks)
        } else {
            0
        }
        self.gnss_spoofed = flags & 1 << GPS_FAIL_SPOOFED != 0
        self.gnss_jammed = flags & 1 << GPS_FAIL_JAMMED != 0
        if c.armed or flags == 0 { return }
        let mode = self.p.get_int("COM_ARM_WO_GPS")
        var msg_modes = NAV_ALL
        var fail_modes = NAV_ALL
        var level = LOG_ERROR
        if mode == 1 {
            msg_modes = f.mode_req_local_position |
                f.mode_req_local_position_relaxed |
                f.mode_req_global_position
            fail_modes = NAV_NONE
            level = LOG_WARNING
        } elif mode == 2 {
            msg_modes = NAV_NONE
            fail_modes = NAV_NONE
            level = LOG_DISABLED
        }
        let texts: list[tuple[int, str, str]] = [
            (
                GPS_FAIL_FIX,
                "GPS fix too low",
                "GPS fix too low"
            ),
            (
                GPS_FAIL_NSATS,
                "Not enough GPS Satellites",
                "not enough GPS Satellites"
            ),
            (
                GPS_FAIL_PDOP,
                "GPS PDOP too high",
                "GPS PDOP too high"
            ),
            (
                GPS_FAIL_HORZ_ERR,
                "GPS Horizontal Position Error too high",
                "GPS Horizontal Pos Error too high"
            ),
            (
                GPS_FAIL_VERT_ERR,
                "GPS Vertical Position Error too high",
                "GPS Vertical Pos Error too high"
            ),
            (
                GPS_FAIL_SPD_ERR,
                "GPS Speed Accuracy too low",
                "GPS Speed Accuracy too low"
            ),
            (
                GPS_FAIL_HORZ_DRIFT,
                "GPS Horizontal Position Drift too high",
                "GPS Horizontal Pos Drift too high"
            ),
            (
                GPS_FAIL_VERT_DRIFT,
                "GPS Vertical Position Drift too high",
                "GPS Vertical Pos Drift too high"
            ),
            (
                GPS_FAIL_HORZ_SPD,
                "GPS Horizontal Speed Drift too high",
                "GPS Hor Speed Drift too high"
            ),
            (
                GPS_FAIL_VERT_SPD,
                "GPS Vertical Speed Drift too high",
                "GPS Vert Speed Drift too high"
            ),
            (
                GPS_FAIL_SPOOFED,
                "GPS signal spoofed",
                "GPS signal spoofed"
            ),
            (
                GPS_FAIL_JAMMED,
                "GPS signal jammed",
                "GPS signal jammed"
            ),
            (
                GPS_FAIL_HKIN,
                "GPS position inconsistent with velocity",
                "GPS position inconsistent with velocity"
            ),
        ]
        var event = ""
        var message = ""
        for (bit, ev, msg) in texts {
            if event == "" and flags & 1 << bit != 0 {
                event = ev
                message = msg
            }
        }
        if event == "" {
            if not fused {
                event = "Estimator not using GPS"
                message = "Estimator not using GPS"
            } else {
                event = "Poor GPS Quality"
                message = "Poor GPS Quality"
            }
        }
        r.arming_failure(fail_modes, HC_GPS, level, event, msg_modes)
        if level == LOG_ERROR {
            r.say(SEV_CRITICAL, f"Preflight Fail: {message}")
        } elif level == LOG_WARNING {
            r.say(SEV_WARNING, f"Preflight: {message}")
        }
    }

    fn _sensor_bias(self, c: CheckContext, h: HealthInputs, required: int) -> void {
        if h.bias_time == 0 or c.now >= h.bias_time + 30000000 { return }
        let r = self.report
        let ctrl = self.p.get_int("EKF2_IMU_CTRL")
        if ctrl & 2 != 0 and _bias_valid(h.accel_bias_var) {
            let lim = 0.75 * self.p.get("EKF2_ABL_LIM")
            for k in 0..3 {
                let unc = 3.0 * math.sqrt(max(h.accel_bias_var[k], 0.0))
                if ie.gt(abs(h.accel_bias[k]), lim + unc) {
                    r.arming_failure(
                        required,
                        HC_LOCAL_POSITION_ESTIMATE,
                        LOG_ERROR,
                        "High Accelerometer Bias"
                    )
                    r.say(SEV_CRITICAL, "Preflight Fail: High Accelerometer Bias")
                    return
                }
            }
        }
        if ctrl & 1 != 0 and _bias_valid(h.gyro_bias_var) {
            let lim = 0.75 * self.p.get("EKF2_GYR_B_LIM")
            for k in 0..3 {
                let unc = 3.0 * math.sqrt(max(h.gyro_bias_var[k], 0.0))
                if ie.gt(abs(h.gyro_bias[k]), lim + unc) {
                    r.arming_failure(
                        required,
                        HC_LOCAL_POSITION_ESTIMATE,
                        LOG_ERROR,
                        "High Gyro Bias"
                    )
                    r.say(SEV_CRITICAL, "Preflight Fail: High Gyro Bias")
                    return
                }
            }
        }
    }

    fn _status_flags(
        self,
        c: CheckContext,
        h: HealthInputs,
        f: FailsafeFlags,
        lpos: VehicleLocalPosition
    ) -> void {
        let r = self.report
        if h.cs_mag_fault {
            r.arming_failure(
                NAV_ALL,
                HC_LOCAL_POSITION_ESTIMATE,
                LOG_CRITICAL,
                "Stopping compass use"
            )
            r.say(SEV_CRITICAL, "Compass needs calibration - Land now!\t")
        }
        if h.cs_gnss_yaw_fault {
            r.arming_failure(
                NAV_ALL,
                HC_LOCAL_POSITION_ESTIMATE,
                LOG_CRITICAL,
                "GNSS heading not reliable"
            )
            r.say(SEV_CRITICAL, "GNSS heading not reliable - Land now!\t")
        }
        if not c.armed and c.now - h.est_time < 5000000 and not h.cs_yaw_align and lpos.xy_global {
            let modes = f.mode_req_local_position |
                f.mode_req_local_position_relaxed |
                1 << NAV_AUTO_TAKEOFF
            r.arming_failure(modes, HC_LOCAL_POSITION_ESTIMATE, LOG_ERROR, "No heading reference")
            r.say(SEV_CRITICAL, "Preflight Fail: no heading reference")
        }
    }

    fn _mode_requirement_flags(
        self,
        c: CheckContext,
        f: FailsafeFlags,
        fail_vel_xy: bool,
        fail_pos_xy: bool,
        lpos: VehicleLocalPosition,
        gpos: VehicleGlobalPosition,
        att: VehicleAttitude,
        rates_time: int
    ) -> void {
        let now = c.now
        let fs_eph = self.p.get("COM_POS_FS_EPH")
        let thr = if fs_eph < 0.0 { math.INF } else { fs_eph }
        var xy_valid = lpos.xy_valid
        var v_xy_valid = lpos.v_xy_valid
        if not c.armed {
            if fail_pos_xy { xy_valid = false }
            if fail_vel_xy { v_xy_valid = false }
        }
        let gvalid = gpos.lat_lon_valid and gpos.alt_valid
        var v = self._validity(
            now,
            gvalid,
            gpos.eph,
            thr,
            gpos.timestamp,
            self.last_gpos_fail,
            not f.global_position_invalid
        )
        f.global_position_invalid = v[0] == 0
        self.last_gpos_fail = v[1]
        v = self._validity(
            now,
            gvalid,
            gpos.eph,
            math.INF,
            gpos.timestamp,
            self.last_gpos_relaxed_fail,
            not f.global_position_invalid_relaxed
        )
        f.global_position_invalid_relaxed = v[0] == 0
        self.last_gpos_relaxed_fail = v[1]
        v = self._validity(
            now,
            xy_valid,
            lpos.eph,
            thr,
            lpos.timestamp,
            self.last_lpos_fail,
            not f.local_position_invalid
        )
        f.local_position_invalid = v[0] == 0
        self.last_lpos_fail = v[1]
        v = self._validity(
            now,
            xy_valid,
            lpos.eph,
            math.INF,
            lpos.timestamp,
            self.last_lpos_relaxed_fail,
            not f.local_position_invalid_relaxed
        )
        f.local_position_invalid_relaxed = v[0] == 0
        self.last_lpos_relaxed_fail = v[1]
        v = self._validity(
            now,
            v_xy_valid,
            lpos.evh,
            self.p.get("COM_VEL_FS_EVH"),
            lpos.timestamp,
            self.last_lvel_fail,
            not f.local_velocity_invalid
        )
        f.local_velocity_invalid = v[0] == 0
        self.last_lvel_fail = v[1]
        f.local_altitude_invalid = not lpos.z_valid or now > lpos.timestamp + 1000000
        if att.timestamp == 0 {
            f.attitude_invalid = true
        } else {
            let q = att.q
            let qn = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
            let eps = 1e-5
            var elems_ok = true
            for k in 0..4 {
                if not ie.le(abs(q[k]), 1.0 + eps) { elems_ok = false }
            }
            f.attitude_invalid = now > att.timestamp + 1000000 or
                not ie.le(abs(1.0 - qn), eps) or
                not elems_ok
        }
        f.angular_velocity_invalid = not (rates_time != 0 and now < rates_time + 1000000)
    }

    fn _low_position_accuracy(
        self,
        c: CheckContext,
        f: FailsafeFlags,
        lpos: VehicleLocalPosition
    ) -> void {
        var low = false
        if f.mode_req_global_position != 0 and not f.global_position_invalid or
            f.mode_req_global_position_relaxed != 0 and not f.global_position_invalid_relaxed or
            f.mode_req_local_position != 0 and not f.local_position_invalid {
            let thr = self.p.get("COM_POS_LOW_EPH")
            low = thr > 1.1920929e-07 and ie.gt(lpos.eph, thr)
        }
        if low and self.p.get_int("COM_POS_LOW_ACT") != 0 and c.armed {
            self.report.arming_failure(
                NAV_ALL,
                HC_LOCAL_POSITION_ESTIMATE,
                LOG_ERROR,
                "Position estimate has low accuracy"
            )
            self.report.say(SEV_WARNING, "Position estimate has low accuracy\t")
        }
        f.position_accuracy_low = low
    }

    #: `FailureDetectorChecks`: failure_detector_status into the fd_* failsafe flags.
    pub fn failure_detector(
        self,
        f: FailsafeFlags,
        tilt: bool,
        alt: bool,
        ext: bool,
        imbalanced: bool
    ) -> void {
        let r = self.report
        if tilt {
            r.arming_failure(NAV_ALL, HC_SYSTEM, LOG_CRITICAL, "Attitude failure detected")
            r.say(SEV_CRITICAL, "Preflight Fail: Attitude failure (tilt)")
        }
        if alt {
            r.arming_failure(NAV_ALL, HC_SYSTEM, LOG_CRITICAL, "Altitude failure detected")
            r.say(SEV_CRITICAL, "Preflight Fail: Altitude failure")
        }
        if ext {
            r.arming_failure(
                NAV_ALL,
                HC_SYSTEM,
                LOG_CRITICAL,
                "Failure triggered by external system"
            )
            r.say(SEV_CRITICAL, "Preflight Fail: triggered by external system")
        }
        f.fd_critical_failure = tilt or ext
        f.fd_alt_loss = alt
        f.fd_imbalanced_prop = imbalanced
        if imbalanced {
            r.health_failure(NAV_ALL, HC_SYSTEM, LOG_CRITICAL, "Imbalanced propeller detected")
            r.say(SEV_CRITICAL, "Preflight Fail: Imbalanced propeller detected")
        }
    }

    #: `OffboardChecks`: `offboard_control_mode` (time 0 when never published; flags position, velocity,
    #: acceleration, attitude, body rate) against COM_OF_LOSS_T and the estimate each setpoint type needs.
    pub fn offboard(self, c: CheckContext, f: FailsafeFlags, time: int, mode: list[bool]) -> void {
        let r = self.report
        f.offboard_control_signal_lost = true
        let affected = f.mode_req_offboard_signal
        let has_affected = affected != NAV_NONE
        var specific = false
        if time != 0 {
            let recent = c.now < time + int(self.p.get("COM_OF_LOSS_T") * 1e6)
            var available = (mode[0] or mode[1] or mode[2] or mode[3] or mode[4]) and recent
            var reason = ""
            if mode[0] and f.local_position_invalid {
                reason = "Offboard requires local position"
            } elif mode[1] and f.local_velocity_invalid {
                reason = "Offboard requires local velocity"
            } elif (mode[2] or mode[3]) and f.attitude_invalid {
                reason = "Offboard requires attitude estimate"
            }
            if reason != "" {
                available = false
                specific = true
                if has_affected {
                    r.arming_failure(affected, HC_SYSTEM, LOG_ERROR, reason)
                    r.clear_can_run(affected)
                }
            }
            f.offboard_control_signal_lost = not available
        }
        if f.offboard_control_signal_lost and not specific and has_affected {
            r.arming_failure(affected, HC_SYSTEM, LOG_ERROR, "No offboard signal")
            r.clear_can_run(affected)
        }
    }

    #: `ModeChecks`: mode requirements against the failsafe flags.
    pub fn modes(self, c: CheckContext, f: FailsafeFlags) -> void {
        let r = self.report
        if not c.armed and f.mode_req_prevent_arming & 1 << c.nav_state != 0 {
            r.arming_failure(
                f.mode_req_prevent_arming,
                HC_SYSTEM,
                LOG_INFO,
                "Mode not suitable for arming"
            )
        }
        if f.angular_velocity_invalid and f.mode_req_angular_velocity != 0 {
            r.arming_failure(
                f.mode_req_angular_velocity,
                HC_SYSTEM,
                LOG_CRITICAL,
                "Angular velocity not valid"
            )
            r.clear_can_run(f.mode_req_angular_velocity)
        }
        if f.attitude_invalid and f.mode_req_attitude != 0 {
            r.arming_failure(
                f.mode_req_attitude,
                HC_ATTITUDE_ESTIMATE,
                LOG_CRITICAL,
                "No valid attitude estimate"
            )
            r.clear_can_run(f.mode_req_attitude)
        }
        var lp = NAV_NONE
        if f.local_position_invalid and f.mode_req_local_position != 0 {
            lp = f.mode_req_local_position
        }
        if f.local_position_invalid_relaxed and f.mode_req_local_position_relaxed != 0 {
            lp = lp | f.mode_req_local_position_relaxed
        }
        if lp != NAV_NONE {
            r.arming_failure(
                lp,
                HC_LOCAL_POSITION_ESTIMATE,
                LOG_ERROR,
                "Navigation error: No valid position estimate"
            )
            r.clear_can_run(lp)
        }
        var gp = NAV_NONE
        if f.global_position_invalid and f.mode_req_global_position != 0 {
            gp = f.mode_req_global_position
        }
        if f.global_position_invalid_relaxed and f.mode_req_global_position_relaxed != 0 {
            gp = gp | f.mode_req_global_position_relaxed
        }
        if gp != NAV_NONE {
            r.arming_failure(
                gp,
                HC_GLOBAL_POSITION_ESTIMATE,
                LOG_ERROR,
                "Navigation error: No valid global position estimate"
            )
            r.clear_can_run(gp)
        }
        if f.local_altitude_invalid and f.mode_req_local_alt != 0 {
            r.arming_failure(
                f.mode_req_local_alt,
                HC_SYSTEM,
                LOG_CRITICAL,
                "Navigation error: No valid altitude estimate"
            )
            r.clear_can_run(f.mode_req_local_alt)
        }
        let mission_modes = if self.p.get_bool("COM_ARM_MIS_REQ") {
            NAV_ALL
        } else {
            f.mode_req_mission
        }
        if f.auto_mission_missing and mission_modes != NAV_NONE {
            r.arming_failure(mission_modes, HC_SYSTEM, LOG_INFO, "No valid mission available")
            r.clear_can_run(f.mode_req_mission)
        }
        if f.home_position_invalid and f.mode_req_home_position != 0 {
            r.arming_failure(f.mode_req_home_position, HC_SYSTEM, LOG_INFO, "Home position not set")
            r.clear_can_run(f.mode_req_home_position)
        }
        if f.manual_control_signal_lost and f.mode_req_manual_control != 0 {
            let rc_disabled = self.p.get_int("COM_RC_IN_MODE") == 4
            r.arming_failure(if rc_disabled {
                f.mode_req_manual_control
            } else {
                NAV_NONE
            }, HC_REMOTE_CONTROL, if rc_disabled {
                LOG_ERROR
            } else {
                LOG_WARNING
            }, "No manual control input")
            r.clear_arming(f.mode_req_manual_control)
            r.clear_can_run(f.mode_req_manual_control)
            r.events[r.events.len() - 1].fail_modes = f.mode_req_manual_control
        }
        if f.mode_not_supported != 0 {
            r.arming_failure(f.mode_not_supported, HC_SYSTEM, LOG_ERROR, "Mode not supported")
            r.clear_can_run(f.mode_not_supported)
        }
        if f.mode_req_other != 0 { r.clear_can_run(f.mode_req_other) }
        if (f.flight_time_limit_exceeded or f.wind_limit_exceeded) and
            f.mode_req_wind_and_flight_time_compliance != 0 {
            r.clear_can_run(f.mode_req_wind_and_flight_time_compliance)
        }
    }

    #: `OpenDroneIDChecks` without an Open Drone ID system (COM_ARM_ODID decides whether that is reported).
    pub fn open_drone_id(self, f: FailsafeFlags) -> void {
        f.remote_id_unhealthy = true
        let mode = self.p.get_int("COM_ARM_ODID")
        if mode == 0 { return }
        let error = mode >= 2
        self.report.health_failure(if error {
            NAV_ALL
        } else {
            NAV_NONE
        }, HC_OPEN_DRONE_ID, if error {
            LOG_ERROR
        } else {
            LOG_WARNING
        }, "Open Drone ID system missing")
        self.report.say(SEV_CRITICAL, "Preflight Fail: Open Drone ID system missing")
    }

    #: `SystemChecks` for a SITL multicopter (no USB, VTOL, arm authorization or UAVCAN firmware updates).
    pub fn system(self, c: CheckContext, h: HealthInputs, f: FailsafeFlags) -> void {
        let r = self.report
        if c.nav_state == NAV_TERMINATION {
            r.arming_failure(NAV_ALL, HC_SYSTEM, LOG_CRITICAL, "Flight termination active")
            r.say(SEV_CRITICAL, "Preflight Fail: Flight termination active")
        }
        if not self.p.get_bool("COM_ARM_WO_GPS") and not c.armed {
            if f.global_position_invalid {
                r.arming_failure(NAV_ALL, HC_SYSTEM, LOG_ERROR, "Global position estimate required")
                r.say(SEV_CRITICAL, "Preflight Fail: Global position estimate required")
            } elif f.home_position_invalid {
                r.arming_failure(NAV_ALL, HC_SYSTEM, LOG_ERROR, "Home position required")
                r.say(SEV_CRITICAL, "Preflight Fail: Home position required")
            }
        }
        if not h.safety_off and not c.armed {
            r.arming_failure(NAV_ALL, HC_SYSTEM, LOG_INFO, "Turn safety off first")
            r.say(SEV_CRITICAL, "Preflight Fail: Turn safety off first")
        }
    }

    #: `BatteryChecks` for one battery: warning levels (only rising while armed), COM_ARM_BAT_MIN, unhealthy.
    pub fn battery(self, c: CheckContext, b: BatteryState, f: FailsafeFlags) -> void {
        let r = self.report
        if self.p.get_int("CBRK_SUPPLY_CHK") == 894281 {
            f.battery_unhealthy = false
            f.battery_low_remaining_time = false
            f.battery_warning = 0
            return
        }
        var has_fault = false
        var worst = 0
        var worst_remaining = 1.0
        var oldest = c.now
        var connected = 0
        var required_missing = false
        if b.timestamp != 0 {
            if b.required and not b.connected {
                required_missing = true
                r.health_failure(NAV_ALL, HC_BATTERY, LOG_ERROR, "Battery 1 missing")
                r.say(SEV_CRITICAL, "Battery 1 missing\t")
            }
            if not self.battery_last_armed and c.armed {
                self.battery_connected_at_arming = b.connected
            }
            if c.armed and not b.connected and self.battery_connected_at_arming {
                r.health_failure(NAV_ALL, HC_BATTERY, LOG_EMERGENCY, "Battery 1 disconnected")
                r.say(SEV_CRITICAL, "Battery 1 disconnected\t")
                if worst < 2 { worst = 2 }
            }
            if b.connected {
                connected += 1
                let w = if b.warning == 7 { 0 } else { b.warning }
                if w > worst { worst = w }
                if ie.lt(b.remaining, worst_remaining) { worst_remaining = b.remaining }
                if not c.armed and ie.lt(b.remaining, 0.0) {
                    r.arming_failure(
                        NAV_ALL,
                        HC_BATTERY,
                        LOG_ERROR,
                        "Battery 1: charge unknown, set BAT1_N_CELLS"
                    )
                    r.say(
                        SEV_CRITICAL,
                        "Preflight Fail: Battery 1 charge unknown, set BAT1_N_CELLS\t"
                    )
                }
                if b.timestamp < oldest { oldest = b.timestamp }
                if b.faults > 0 { has_fault = true }
            }
        }
        if c.armed {
            if worst > f.battery_warning { f.battery_warning = worst }
        } else {
            f.battery_warning = worst
        }
        let bw = f.battery_warning
        let warn = bw > 0 and bw < 4
        let arm_min = self.p.get("COM_ARM_BAT_MIN")
        let thr_in_use = not c.armed and arm_min >= -1.1920929e-07
        let below = ie.lt(worst_remaining, arm_min)
        if warn or thr_in_use and below {
            let crit = bw >= 2
            let modes = if not thr_in_use and crit or thr_in_use and below {
                NAV_ALL
            } else {
                NAV_NONE
            }
            if bw == 2 {
                r.arming_failure(modes, HC_BATTERY, LOG_CRITICAL, "Critical battery")
                r.say(SEV_CRITICAL, "Critical battery\t")
            } elif bw == 3 {
                r.arming_failure(modes, HC_BATTERY, LOG_EMERGENCY, "Emergency battery level")
                r.say(SEV_EMERGENCY, "Emergency battery level\t")
            } else {
                r.arming_failure(modes, HC_BATTERY, LOG_CRITICAL, "Low battery")
                r.say(SEV_CRITICAL, "Low battery\t")
            }
        }
        f.battery_low_remaining_time = false
        f.battery_unhealthy = c.now - oldest > 5000000 or required_missing or has_fault or bw == 4
        if f.battery_unhealthy and not required_missing and not has_fault {
            r.health_failure(NAV_ALL, HC_BATTERY, LOG_ERROR, "Battery unhealthy")
            r.say(SEV_CRITICAL, "Preflight Fail: Battery unhealthy")
        }
        if connected > 0 { r.present(HC_BATTERY) }
        self.battery_last_armed = c.armed
    }

    #: `GeofenceChecks` from `geofence_result` (action and which limit triggered).
    pub fn geofence(
        self,
        f: FailsafeFlags,
        action: int,
        max_dist: bool,
        max_alt: bool,
        custom: bool
    ) -> void {
        let r = self.report
        let triggered = action != 0 and (max_dist or max_alt or custom)
        f.geofence_breached = triggered
        if triggered {
            if max_dist {
                r.arming_failure(
                    NAV_ALL,
                    HC_SYSTEM,
                    LOG_ERROR,
                    "Geofence violation: exceeding maximum distance to Home"
                )
                r.say(SEV_CRITICAL, "Geofence: exceeding maximum distance to Home\t")
            }
            if max_alt {
                r.arming_failure(
                    NAV_ALL,
                    HC_SYSTEM,
                    LOG_ERROR,
                    "Geofence violation: exceeding maximum altitude above Home"
                )
                r.say(SEV_CRITICAL, "Geofence: exceeding maximum altitude above Home\t")
            }
            if custom {
                r.arming_failure(
                    NAV_ALL,
                    HC_SYSTEM,
                    LOG_ERROR,
                    "Geofence violation: approaching or outside geofence"
                )
                r.say(SEV_CRITICAL, "Geofence: approaching or outside geofence\t")
            }
        }
        if action == 3 and f.home_position_invalid {
            r.arming_failure(
                NAV_ALL,
                HC_SYSTEM,
                LOG_ERROR,
                "Geofence Return action requires valid home"
            )
            r.say(SEV_CRITICAL, "Preflight Fail: Geofence Return action requires valid home")
        }
    }

    #: `RcAndDataLinkChecks`: manual control signal (COM_RC_LOSS_T) and the GCS connection (NAV_DLL_ACT).
    pub fn rc_and_data_link(self, c: CheckContext, h: HealthInputs, f: FailsafeFlags) -> void {
        let r = self.report
        if h.manual_control_advertised {
            let loss_t = int(self.p.get("COM_RC_LOSS_T") * 1e6)
            if not h.manual_control_valid or c.now - h.manual_control_time > loss_t {
                f.manual_control_signal_lost = true
            } else {
                r.present(HC_REMOTE_CONTROL)
                f.manual_control_signal_lost = false
                self.last_valid_manual = h.manual_control_time
            }
        }
        f.gcs_connection_lost = c.gcs_connection_lost
        if f.gcs_connection_lost {
            let required = self.p.get_int("NAV_DLL_ACT") > 0
            r.arming_failure(if required {
                NAV_ALL
            } else {
                NAV_NONE
            }, HC_COMMUNICATION_LINKS, if required {
                LOG_ERROR
            } else {
                LOG_INFO
            }, "No connection to the ground control station")
            if required { r.say(SEV_WARNING, "Preflight Fail: No connection to the GCS") }
        } else {
            r.present(HC_COMMUNICATION_LINKS)
        }
    }
}

fn _bias_valid(var3: list[float]) -> bool {
    let n2 = var3[0] * var3[0] + var3[1] * var3[1] + var3[2] * var3[2]
    return ie.gt(n2, 0.0) and not ie.gt(n2, 0.01)
}
