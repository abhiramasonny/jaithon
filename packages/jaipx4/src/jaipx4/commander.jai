#: PX4's commander (src/modules/commander) for a multicopter: arming and disarming with the health and arming
#: checks that set the failsafe flags, mode changes from commands (UserModeIntention), the failsafe state machine
#: (`jaipx4.failsafe`), home position, take-off and landing detection, auto-disarm, data link and offboard loss,
#: the simulated battery, and vehicle_control_mode. One `run` per 10 ms of sim time, as COMMANDER_MONITORING_INTERVAL.
import std.math as math
import .ieee as ie
from .paramstore import ParamStore
from .failsafe import Failsafe, FailsafeFlags, FailsafeState, mode_requirements, failsafe_defaults, ACTION_WARN, ACTION_DISARM, ACTION_TERMINATE, VEHICLE_TYPE_ROTARY_WING
from .health_checks import HealthChecks, HealthInputs, CheckContext, BatteryState, NAV_ALL, HC_SYSTEM, LOG_ERROR
from .failure_detector import FailureDetector, FailureDetectorInputs
from .failure_injection import Config, process_battery
from .manual_control import ManualControlSetpoint, ActionRequest
import .manual_control as mc
from .topics import VehicleStatus, VehicleControlMode, HomePosition, VehicleCommand, VehicleLocalPosition, VehicleGlobalPosition, VehicleAttitude, VehicleAttitudeSetpoint, VehicleLandDetected, MissionResult, ARMING_STATE_ARMED, ARMING_STATE_DISARMED, NAV_MANUAL, NAV_ALTCTL, NAV_POSCTL, NAV_AUTO_MISSION, NAV_AUTO_LOITER, NAV_AUTO_RTL, NAV_ACRO, NAV_DESCEND, NAV_TERMINATION, NAV_OFFBOARD, NAV_STAB, NAV_AUTO_TAKEOFF, NAV_AUTO_LAND, NAV_AUTO_FOLLOW_TARGET, NAV_AUTO_PRECLAND, NAV_ORBIT

pub const CMD_NAV_WAYPOINT: int = 16
pub const CMD_NAV_LOITER_UNLIM: int = 17
pub const CMD_NAV_RETURN_TO_LAUNCH: int = 20
pub const CMD_NAV_LAND: int = 21
pub const CMD_NAV_TAKEOFF: int = 22
pub const CMD_NAV_PRECLAND: int = 23
pub const CMD_DO_SET_MODE: int = 176
pub const CMD_DO_CHANGE_SPEED: int = 178
pub const CMD_DO_SET_HOME: int = 179
pub const CMD_DO_FLIGHTTERMINATION: int = 185
pub const CMD_DO_CHANGE_ALTITUDE: int = 186
pub const CMD_DO_REPOSITION: int = 192
pub const CMD_DO_ORBIT: int = 34
pub const CMD_COMPONENT_ARM_DISARM: int = 400
pub const CMD_MISSION_START: int = 300
pub const CMD_SET_NAV_STATE: int = 100000
pub const CMD_RUN_PREARM_CHECKS: int = 401

pub const RESULT_ACCEPTED: int = 0
pub const RESULT_TEMPORARILY_REJECTED: int = 1
pub const RESULT_DENIED: int = 2
pub const RESULT_UNSUPPORTED: int = 3
pub const RESULT_FAILED: int = 4

#: Commands Commander leaves to other modules without a reply (PX4's ignore list in `handle_command`).
let _ANSWERED_ELSEWHERE: set[int] = {
    31010,
    31011,
    31012,
    204,
    205,
    220,
    242,
    243,
    30001,
    30002,
    3000,
    2003,
    203,
    206,
    260,
    214,
    530,
    531,
    532,
    178,
    189,
    191,
    224,
    2510,
    2511,
    93,
    201,
    80,
    195,
    196,
    197,
    420,
    100000,
    611,
    1000,
    1001,
    311,
    312,
    512,
    42600,
    211,
    43003,
    521,
    43004,
    212,
    43005,
    310,
}

pub const SEV_CRITICAL: int = 2
pub const SEV_WARNING: int = 4
pub const SEV_INFO: int = 6

const REASON_STICK_GESTURE: int = 1
const REASON_RC_SWITCH: int = 2
const REASON_COMMAND_INTERNAL: int = 3
const REASON_COMMAND_EXTERNAL: int = 4
const REASON_MISSION_START: int = 5
const REASON_LANDING: int = 6
const REASON_PREFLIGHT_INACTION: int = 7
const REASON_KILL_SWITCH: int = 8
const REASON_RC_BUTTON: int = 13
const REASON_FAILSAFE: int = 14

pub const MAIN_MANUAL: int = 1
pub const MAIN_ALTCTL: int = 2
pub const MAIN_POSCTL: int = 3
pub const MAIN_AUTO: int = 4
pub const MAIN_ACRO: int = 5
pub const MAIN_OFFBOARD: int = 6
pub const MAIN_STABILIZED: int = 7
pub const SUB_AUTO_READY: int = 1
pub const SUB_AUTO_TAKEOFF: int = 2
pub const SUB_AUTO_LOITER: int = 3
pub const SUB_AUTO_MISSION: int = 4
pub const SUB_AUTO_RTL: int = 5
pub const SUB_AUTO_LAND: int = 6
pub const SUB_AUTO_FOLLOW_TARGET: int = 8
pub const SUB_AUTO_PRECLAND: int = 9
pub const SUB_AUTO_DESCEND: int = 20

fn _reason_str(r: int) -> str {
    if r == REASON_STICK_GESTURE { return "stick gesture" }
    if r == REASON_RC_SWITCH { return "RC switch" }
    if r == REASON_KILL_SWITCH { return "kill-switch" }
    if r == REASON_RC_BUTTON { return "RC button" }
    if r == REASON_COMMAND_INTERNAL { return "internal command" }
    if r == REASON_COMMAND_EXTERNAL { return "external command" }
    if r == REASON_MISSION_START { return "mission start" }
    if r == REASON_LANDING { return "landing" }
    if r == REASON_PREFLIGHT_INACTION { return "auto preflight disarming" }
    if r == REASON_FAILSAFE { return "failsafe" }
    return ""
}

#: PX4 `get_px4_custom_mode`: (main mode, sub mode) of a nav state, for HEARTBEAT `custom_mode`.
pub fn custom_mode(nav_state: int) -> int {
    var main = 0
    var sub = 0
    if nav_state == NAV_MANUAL {
        main = MAIN_MANUAL
    } elif nav_state == NAV_ALTCTL {
        main = MAIN_ALTCTL
    } elif nav_state == NAV_POSCTL {
        main = MAIN_POSCTL
    } elif nav_state == NAV_AUTO_MISSION {
        main = MAIN_AUTO
        sub = SUB_AUTO_MISSION
    } elif nav_state == NAV_AUTO_LOITER {
        main = MAIN_AUTO
        sub = SUB_AUTO_LOITER
    } elif nav_state == NAV_AUTO_RTL {
        main = MAIN_AUTO
        sub = SUB_AUTO_RTL
    } elif nav_state == NAV_AUTO_TAKEOFF {
        main = MAIN_AUTO
        sub = SUB_AUTO_TAKEOFF
    } elif nav_state == NAV_AUTO_LAND {
        main = MAIN_AUTO
        sub = SUB_AUTO_LAND
    } elif nav_state == NAV_AUTO_FOLLOW_TARGET {
        main = MAIN_AUTO
        sub = SUB_AUTO_FOLLOW_TARGET
    } elif nav_state == NAV_AUTO_PRECLAND {
        main = MAIN_AUTO
        sub = SUB_AUTO_PRECLAND
    } elif nav_state == NAV_ACRO {
        main = MAIN_ACRO
    } elif nav_state == NAV_DESCEND {
        main = MAIN_AUTO
        sub = SUB_AUTO_DESCEND
    } elif nav_state == NAV_TERMINATION {
        main = MAIN_MANUAL
    } elif nav_state == NAV_OFFBOARD {
        main = MAIN_OFFBOARD
    } elif nav_state == NAV_STAB {
        main = MAIN_STABILIZED
    } elif nav_state == NAV_ORBIT {
        main = MAIN_POSCTL
        sub = 1
    }
    return main << 16 | sub << 24
}

#: The nav state a `DO_SET_MODE` (base mode, custom main mode, custom sub mode) asks for, or -1.
pub fn nav_state_from_mode(base_mode: int, main: int, sub: int) -> int {
    if base_mode & 1 != 0 {
        if main == MAIN_MANUAL { return NAV_MANUAL }
        if main == MAIN_ALTCTL { return NAV_ALTCTL }
        if main == MAIN_POSCTL { return if sub == 2 { 6 } else { NAV_POSCTL } }
        if main == MAIN_AUTO {
            if sub == 0 { return NAV_AUTO_MISSION }
            if sub == SUB_AUTO_LOITER { return NAV_AUTO_LOITER }
            if sub == SUB_AUTO_MISSION { return NAV_AUTO_MISSION }
            if sub == SUB_AUTO_RTL { return NAV_AUTO_RTL }
            if sub == SUB_AUTO_TAKEOFF { return NAV_AUTO_TAKEOFF }
            if sub == SUB_AUTO_LAND { return NAV_AUTO_LAND }
            if sub == SUB_AUTO_FOLLOW_TARGET { return NAV_AUTO_FOLLOW_TARGET }
            if sub == SUB_AUTO_PRECLAND { return NAV_AUTO_PRECLAND }
            return -1
        }
        if main == MAIN_ACRO { return NAV_ACRO }
        if main == MAIN_STABILIZED { return NAV_STAB }
        if main == MAIN_OFFBOARD { return NAV_OFFBOARD }
        return -1
    }
    if base_mode & 4 != 0 { return NAV_AUTO_MISSION }
    if base_mode & 64 != 0 {
        if base_mode & 8 != 0 { return NAV_POSCTL }
        if base_mode & 16 != 0 { return NAV_STAB }
        return NAV_MANUAL
    }
    return -1
}

fn _traj(out: VehicleControlMode) -> void {
    out.flag_control_allocation_enabled = true
    out.flag_control_rates_enabled = true
    out.flag_control_attitude_enabled = true
    out.flag_control_altitude_enabled = true
    out.flag_control_velocity_enabled = true
    out.flag_control_position_enabled = true
    out.flag_control_climb_rate_enabled = true
}

fn _att(out: VehicleControlMode) -> void {
    out.flag_control_allocation_enabled = true
    out.flag_control_rates_enabled = true
    out.flag_control_attitude_enabled = true
}

#: `mode_util::getVehicleControlMode` for a multicopter, plus Commander's multicopter position control flag.
pub fn control_mode_for(nav_state: int, offboard: list[bool], out: VehicleControlMode) -> void {
    out.flag_control_manual_enabled = false
    out.flag_control_auto_enabled = false
    out.flag_control_offboard_enabled = false
    out.flag_control_position_enabled = false
    out.flag_control_velocity_enabled = false
    out.flag_control_altitude_enabled = false
    out.flag_control_climb_rate_enabled = false
    out.flag_control_acceleration_enabled = false
    out.flag_control_attitude_enabled = false
    out.flag_control_rates_enabled = false
    out.flag_control_allocation_enabled = false
    out.flag_control_termination_enabled = false
    if nav_state == NAV_MANUAL or nav_state == 9 or nav_state == NAV_STAB {
        out.flag_control_manual_enabled = true
        _att(out)
    } elif nav_state == NAV_ALTCTL or nav_state == 8 {
        out.flag_control_manual_enabled = true
        _traj(out)
        out.flag_control_velocity_enabled = false
        out.flag_control_position_enabled = false
    } elif nav_state == NAV_POSCTL or nav_state == 6 {
        out.flag_control_manual_enabled = true
        _traj(out)
    } elif nav_state == NAV_AUTO_RTL or
        nav_state == NAV_AUTO_LAND or
        nav_state == NAV_AUTO_PRECLAND or
        nav_state == NAV_AUTO_MISSION or
        nav_state == NAV_AUTO_LOITER or
        nav_state == 7 or
        nav_state == NAV_AUTO_TAKEOFF or
        nav_state == 22 {
        _traj(out)
        out.flag_control_auto_enabled = true
    } elif nav_state == NAV_ACRO {
        out.flag_control_manual_enabled = true
        out.flag_control_allocation_enabled = true
        out.flag_control_rates_enabled = true
    } elif nav_state == NAV_DESCEND {
        out.flag_control_auto_enabled = true
        out.flag_control_climb_rate_enabled = true
        out.flag_control_attitude_enabled = true
        out.flag_control_rates_enabled = true
        out.flag_control_allocation_enabled = true
    } elif nav_state == NAV_OFFBOARD {
        out.flag_control_offboard_enabled = true
        if offboard[0] {
            _traj(out)
        } elif offboard[1] {
            _traj(out)
            out.flag_control_position_enabled = false
        } elif offboard[2] {
            _traj(out)
            out.flag_control_velocity_enabled = true
            out.flag_control_position_enabled = false
            out.flag_control_altitude_enabled = false
            out.flag_control_climb_rate_enabled = false
        } elif offboard[3] {
            _att(out)
        } elif offboard[4] {
            out.flag_control_allocation_enabled = true
            out.flag_control_rates_enabled = true
        }
    } elif nav_state == NAV_AUTO_FOLLOW_TARGET or nav_state == NAV_ORBIT {
        _traj(out)
    }
    out.flag_multicopter_position_control_enabled = out.flag_control_altitude_enabled or
        out.flag_control_climb_rate_enabled or
        out.flag_control_position_enabled or
        out.flag_control_velocity_enabled
}

#: One command acknowledgement (`vehicle_command_ack`).
pub class CommandAck {
    pub var command: int
    pub var result: int
    pub var target_system: int
    pub var target_component: int

    pub fn init(self, command: int, result: int, target_system: int, target_component: int) {
        self.command = command
        self.result = result
        self.target_system = target_system
        self.target_component = target_component
    }
}

#: `systemlib::Hysteresis`: a boolean that turns true only after `true` was held for `delay_us`.
class Hysteresis {
    pub var state: bool
    pub var requested: bool
    pub var since: int
    pub var delay_true: int

    pub fn init(self) {
        self.state = false
        self.requested = false
        self.since = 0
        self.delay_true = 0
    }

    pub fn update(self, s: bool, now: int) -> void {
        if s != self.requested {
            self.requested = s
            self.since = now
        }
        if s == self.state { return }
        if not s {
            self.state = false
        } elif now - self.since >= self.delay_true {
            self.state = true
        }
    }
}

#: Inputs the commander reads each cycle.
pub class CommanderInputs {
    pub var lpos: VehicleLocalPosition
    pub var gpos: VehicleGlobalPosition
    pub var att: VehicleAttitude
    pub var rates_time: int
    pub var land: VehicleLandDetected
    pub var mission: MissionResult
    pub var gnss_time: int
    pub var gnss_lat: float
    pub var gnss_lon: float
    pub var gnss_alt: float
    pub var gnss_eph: float
    pub var gnss_epv: float
    pub var gnss_sacc: float
    pub var gnss_fix: int
    pub var ekf_tilt_align: bool
    pub var ekf_yaw_align: bool
    pub var gcs_heartbeat_time: int
    pub var offboard_time: int
    pub var offboard: list[bool]
    pub var geofence_breached: bool
    pub var mission_failure: bool
    pub var navigator_failure: bool
    pub var setpoint_takeoff: bool
    #: `geofence_result` limits (the check reports which one triggered).
    pub var gf_max_dist: bool
    pub var gf_max_alt: bool
    pub var gf_custom: bool
    #: Sensor, estimator and ESC topics for the health checks, and the failure detector's extra inputs.
    pub var health: HealthInputs
    pub var att_sp: VehicleAttitudeSetpoint
    pub var fd: FailureDetectorInputs
    #: The latest `manual_control_setpoint`, whether it was published since the last cycle, and the
    #: `action_request`s since then.
    pub var manual: ManualControlSetpoint
    pub var manual_updated: bool
    pub var actions: list[ActionRequest]

    pub fn init(self) {
        self.lpos = VehicleLocalPosition()
        self.gpos = VehicleGlobalPosition()
        self.att = VehicleAttitude()
        self.rates_time = 0
        self.land = VehicleLandDetected()
        self.mission = MissionResult()
        self.gnss_time = 0
        self.gnss_lat = 0.0
        self.gnss_lon = 0.0
        self.gnss_alt = 0.0
        self.gnss_eph = 100.0
        self.gnss_epv = 100.0
        self.gnss_sacc = 100.0
        self.gnss_fix = 0
        self.ekf_tilt_align = false
        self.ekf_yaw_align = false
        self.gcs_heartbeat_time = 0
        self.offboard_time = 0
        self.offboard = [false, false, false, false, false]
        self.geofence_breached = false
        self.mission_failure = false
        self.navigator_failure = false
        self.setpoint_takeoff = false
        self.gf_max_dist = false
        self.gf_max_alt = false
        self.gf_custom = false
        self.health = HealthInputs()
        self.att_sp = VehicleAttitudeSetpoint()
        self.fd = FailureDetectorInputs()
        self.manual = ManualControlSetpoint()
        self.manual_updated = false
        self.actions = []
    }
}

#: The commander: state, outputs (`status`, `control_mode`, `home`, acks, messages) and the failsafe machine.
pub class Commander {
    pub var status: VehicleStatus
    pub var control_mode: VehicleControlMode
    pub var home: HomePosition
    pub var flags: FailsafeFlags
    pub var failsafe: Failsafe
    pub var acks: list[CommandAck]
    pub var messages: list[tuple[int, str]]
    pub var battery_remaining: float
    pub var battery_voltage: float
    pub var have_taken_off: bool
    pub var status_changed: bool
    var p: ParamStore
    var pversion: int
    var user_intention: int
    var after_disarm: int
    var had_mode_change: bool
    var last_land: VehicleLandDetected?
    var mission_in_progress: bool
    var auto_disarm: Hysteresis
    var auto_disarm_killed: Hysteresis
    var last_hb_gcs: int
    pub var checks: HealthChecks
    pub var failure_detector: FailureDetector
    pub var battery: BatteryState
    #: The battery simulator's `failure_injection` config (battery Off suppresses, Wrong reports SYS_FAIL_BAT_LVL).
    pub var failure_config: Config
    var ctx: CheckContext
    var last_check: int
    var home_heading_counter: int
    var gps_home_valid: bool
    var last_status_pub: int
    var last_mission_ts: int
    #: `actuator_armed.kill` (ACTION_KILL), the last valid manual throttle, the stick override request for the
    #: failsafe, the last manual control loss state and the last disarm time.
    pub var kill: bool
    var last_manual_throttle: float
    var override_request: bool
    var manual_lost_prev: bool
    var last_disarmed: int

    pub fn init(self, p: ParamStore) {
        self.p = p
        self.pversion = -1
        self.status = VehicleStatus()
        self.control_mode = VehicleControlMode()
        self.home = HomePosition()
        self.home.lat = math.NAN
        self.home.lon = math.NAN
        self.home.alt = math.NAN
        self.home.yaw = math.NAN
        self.flags = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
        self.flags.global_position_invalid = true
        self.flags.global_position_invalid_relaxed = true
        self.flags.local_position_invalid = true
        self.flags.local_position_invalid_relaxed = true
        self.flags.local_velocity_invalid = true
        self.flags.local_altitude_invalid = true
        self.flags.attitude_invalid = true
        self.flags.angular_velocity_invalid = true
        self.flags.home_position_invalid = true
        self.flags.auto_mission_missing = true
        self.flags.offboard_control_signal_lost = true
        self.flags.manual_control_signal_lost = true
        self.failsafe = Failsafe(self._failsafe_params())
        self.acks = []
        self.messages = []
        self.battery_remaining = 1.0
        self.battery_voltage = 16.8
        self.have_taken_off = false
        self.status_changed = true
        self.user_intention = NAV_POSCTL
        self.after_disarm = NAV_POSCTL
        self.had_mode_change = false
        self.last_land = null
        self.mission_in_progress = false
        self.auto_disarm = Hysteresis()
        self.auto_disarm_killed = Hysteresis()
        self.last_hb_gcs = 0
        self.status.gcs_connection_lost = true
        self.checks = HealthChecks(p)
        self.failure_detector = FailureDetector(p)
        self.battery = BatteryState()
        self.failure_config = Config()
        self.ctx = CheckContext()
        self.last_check = -1000000000
        self.home_heading_counter = 0
        self.gps_home_valid = false
        self.last_status_pub = 0
        self.last_mission_ts = 0
        self.kill = false
        self.last_manual_throttle = 0.0
        self.override_request = false
        self.manual_lost_prev = false
        self.last_disarmed = 0
        let _boot = self._change_intention(p.get_int("COM_FLTMODE_BOOT"), true)
        self.status.nav_state = self.user_intention
        self.status.nav_state_user_intention = self.user_intention
    }

    fn _failsafe_params(self) -> dict[str, float] {
        let out: dict[str, float] = {}
        for name in failsafe_defaults().keys() {
            if self.p.has(name) { out[name] = self.p.get(name) }
        }
        return out
    }

    fn _say(self, severity: int, text: str) -> void { self.messages.push((severity, text + "\t")) }

    #: True when armed.
    pub fn armed(self) -> bool { return self.status.arming_state == ARMING_STATE_ARMED }

    fn _prevents_arming(self, nav: int) -> bool {
        return self.flags.mode_req_prevent_arming & 1 << nav != 0
    }

    fn _change_intention(self, nav: int, force: bool) -> bool {
        var allow = force or not self.armed() or self.checks.report.can_run_in(nav)
        if self.status.nav_state == NAV_TERMINATION { allow = false }
        if allow {
            self.had_mode_change = true
            self.user_intention = nav
            let takeoff = nav == NAV_AUTO_TAKEOFF or nav == 22
            if not self._prevents_arming(nav) and not takeoff or nav == NAV_TERMINATION {
                self.after_disarm = nav
            }
        }
        return allow
    }

    fn _reject_mode(self, nav: int) -> void {
        self._say(SEV_CRITICAL, "Switching to mode is currently not possible")
    }

    #: The event texts of the last health and arming check pass that refuse arming in `nav` (`canArm` is false
    #: exactly when this is non-empty, or before the first pass).
    pub fn arming_failures(self, nav: int) -> list[str] {
        return self.checks.report.failures_for(nav)
    }

    #: `HealthAndArmingChecks::update`: run every check in PX4's order, set the failsafe flags, and send the
    #: checks' messages when the pass is reported (on a change, at most every 2 s, or when forced).
    fn _run_checks(self, inp: CommanderInputs, force: bool, arming_request: bool) -> bool {
        let c = self.ctx
        c.now = self.now
        c.armed = self.armed()
        c.nav_state = self.status.nav_state
        c.arming_request = arming_request
        c.gcs_connection_lost = self.status.gcs_connection_lost
        let hc = self.checks
        let r = hc.report
        let f = self.flags
        let h = inp.health
        r.reset()
        hc.accelerometer(c, h)
        hc.baro(c, h)
        hc.esc(c, h, f)
        hc.estimator(c, h, f, inp.lpos, inp.gpos, inp.att, inp.rates_time)
        let fd = self.failure_detector
        hc.failure_detector(f, fd.tilt, fd.alt, fd.ext, fd.imbalanced_prop)
        f.navigator_failure = inp.navigator_failure
        hc.gyro(c, h)
        hc.imu_consistency(c, h)
        hc.magnetometer(c, h)
        f.home_position_invalid = not self.home.valid_alt or not self.home.valid_hpos
        f.mission_failure = false
        f.auto_mission_missing = true
        if inp.mission.valid {
            f.mission_failure = inp.mission_failure
            if f.mission_failure {
                r.arming_failure(NAV_ALL, HC_SYSTEM, LOG_ERROR, "Mission cannot be completed")
                r.say(SEV_CRITICAL, "Mission cannot be completed\t")
            }
            f.auto_mission_missing = inp.mission.seq_total == 0
        }
        hc.offboard(c, f, inp.offboard_time, inp.offboard)
        hc.modes(c, f)
        hc.open_drone_id(f)
        hc.system(c, h, f)
        hc.battery(c, self.battery, f)
        hc.geofence(f, self.p.get_int("GF_ACTION"), inp.gf_max_dist, inp.gf_max_alt, inp.gf_custom)
        hc.rc_and_data_link(c, h, f)
        let changed = r.finalize()
        if self.now > f.timestamp + 500000 or changed { f.timestamp = self.now }
        let reported = r.report(self.now, force)
        if reported {
            for (sev, text) in r.texts { self.messages.push((sev, text)) }
        }
        return reported
    }

    fn _arm(self, reason: int, run_checks: bool, inp: CommanderInputs) -> int {
        if self.armed() { return 0 }
        var checks = run_checks
        if reason == REASON_RC_SWITCH and
            self.last_disarmed != 0 and
            self.now - self.last_disarmed < 5000000 {
            checks = false
        }
        if checks and
            self.control_mode.flag_control_manual_enabled and
            not self.flags.manual_control_signal_lost {
            let thr = self.last_manual_throttle
            let safe = if self.control_mode.flag_control_climb_rate_enabled {
                thr <= 0.20000000298023224
            } else {
                thr < -0.800000011920929
            }
            if not safe {
                self._say(SEV_CRITICAL, "Arming denied: throttle not in safe position")
                return -1
            }
        }
        if checks {
            let _r = self._run_checks(inp, false, true)
            if not self.checks.report.can_arm_in(self.status.nav_state) {
                self._say(SEV_CRITICAL, "Arming denied: Resolve system health failures first")
                return -1
            }
        }
        if self.p.get_bool("COM_HOME_EN") and
            inp.land.landed and
            (not self.mission_in_progress or inp.mission.seq_current == 0) {
            let _h = self._set_home(inp, false)
        }
        self.status.armed_time = self.now
        self.status.arming_state = ARMING_STATE_ARMED
        self.status.latest_arming_reason = reason
        self._say(SEV_INFO, f"Armed by {_reason_str(reason)}")
        self.status_changed = true
        return 1
    }

    fn _disarm(self, reason: int, forced: bool, inp: CommanderInputs) -> int {
        if not self.armed() { return 0 }
        if not forced {
            let landed = inp.land.landed or inp.land.maybe_landed
            let manual_thrust = self.control_mode.flag_control_manual_enabled and
                not self.control_mode.flag_control_climb_rate_enabled
            let by_rc = reason == REASON_STICK_GESTURE or
                reason == REASON_RC_SWITCH or
                reason == REASON_RC_BUTTON
            if not landed and not (manual_thrust and by_rc) {
                if reason != REASON_STICK_GESTURE {
                    self._say(SEV_CRITICAL, "Disarming denied: not landed")
                }
                return -1
            }
        }
        self.status.armed_time = 0
        self.status.arming_state = ARMING_STATE_DISARMED
        self.status.latest_disarming_reason = reason
        self.status.takeoff_time = 0
        self.have_taken_off = false
        self.user_intention = self.after_disarm
        self.last_disarmed = self.now
        self._say(SEV_INFO, f"Disarmed by {_reason_str(reason)}")
        let _u = self.p.set("COM_FLIGHT_UUID", self.p.get("COM_FLIGHT_UUID") + 1.0)
        self.status_changed = true
        return 1
    }

    pub var now: int = 0

    fn _ack(self, cmd: VehicleCommand, result: int) -> void {
        if not cmd.from_external { return }
        self.acks.push(CommandAck(cmd.command, result, cmd.source_system, cmd.source_component))
    }

    #: `Commander::handle_command`: returns whether the commander handled (and acknowledged) it.
    pub fn handle_command(self, cmd: VehicleCommand, inp: CommanderInputs) -> bool {
        if cmd.target_system != self.status.system_id and cmd.target_system != 0 { return false }
        if cmd.target_component != self.status.component_id and cmd.target_component != 0 {
            return false
        }
        var result = RESULT_UNSUPPORTED
        let c = cmd.command
        if c == CMD_DO_REPOSITION {
            let change = int(if ie.finite(cmd.param2) { cmd.param2 } else { 0.0 }) & 1 != 0
            if change {
                if self._change_intention(NAV_AUTO_LOITER, false) {
                    result = RESULT_ACCEPTED
                } else {
                    self._reject_mode(NAV_AUTO_LOITER)
                    result = RESULT_TEMPORARILY_REJECTED
                }
            } elif self.status.nav_state == NAV_AUTO_LOITER {
                result = RESULT_ACCEPTED
            } else {
                result = RESULT_DENIED
            }
        } elif c == CMD_DO_CHANGE_ALTITUDE {
            result = if self.status.nav_state == NAV_AUTO_LOITER {
                RESULT_ACCEPTED
            } else {
                RESULT_TEMPORARILY_REJECTED
            }
        } elif c == CMD_DO_SET_MODE {
            let base = int(if ie.finite(cmd.param1) { cmd.param1 } else { 0.0 })
            let main = int(if ie.finite(cmd.param2) { cmd.param2 } else { 0.0 })
            let sub = int(if ie.finite(cmd.param3) { cmd.param3 } else { 0.0 })
            let nav = nav_state_from_mode(base, main, sub)
            if nav < 0 {
                self._say(SEV_CRITICAL, "Unsupported main mode")
                result = RESULT_TEMPORARILY_REJECTED
            } elif self._change_intention(nav, nav == NAV_AUTO_LAND) {
                result = RESULT_ACCEPTED
            } else {
                if cmd.from_external and cmd.source_component == 190 { self._reject_mode(nav) }
                result = RESULT_TEMPORARILY_REJECTED
            }
        } elif c == CMD_SET_NAV_STATE {
            result = if self._change_intention(int(cmd.param1 + 0.5), false) {
                RESULT_ACCEPTED
            } else {
                RESULT_TEMPORARILY_REJECTED
            }
        } elif c == CMD_COMPONENT_ARM_DISARM {
            let action = int(math.round(if ie.finite(cmd.param1) { cmd.param1 } else { -1.0 }))
            if action != 0 and action != 1 {
                self._say(SEV_CRITICAL, f"Unsupported ARM_DISARM param: {cmd.param1:.3f}")
            } else {
                let forced = int(math.round(if ie.finite(cmd.param2) {
                    cmd.param2
                } else {
                    0.0
                })) == 21196
                let reason = if cmd.from_external {
                    REASON_COMMAND_EXTERNAL
                } else {
                    REASON_COMMAND_INTERNAL
                }
                let res = if action == 1 {
                    self._arm(reason, cmd.from_external or not forced, inp)
                } else {
                    self._disarm(reason, forced, inp)
                }
                result = if res < 0 { RESULT_TEMPORARILY_REJECTED } else { RESULT_ACCEPTED }
            }
        } elif c == CMD_DO_FLIGHTTERMINATION {
            result = RESULT_DENIED
            if ie.gt(cmd.param1, 0.5) and self.armed() {
                result = if self._change_intention(NAV_TERMINATION, false) {
                    RESULT_ACCEPTED
                } else {
                    RESULT_TEMPORARILY_REJECTED
                }
            }
        } elif c == CMD_DO_SET_HOME {
            if not abs(cmd.param1) < 1.1920929e-07 and not abs(cmd.param1 - 1.0) < 1.1920929e-07 {
                result = RESULT_DENIED
            } elif abs(cmd.param1 - 1.0) < 1.1920929e-07 {
                result = if self._set_home(inp, true) {
                    RESULT_ACCEPTED
                } else {
                    RESULT_TEMPORARILY_REJECTED
                }
            } elif ie.finite(cmd.param5) and ie.finite(cmd.param6) and ie.finite(cmd.param7) {
                result = if self._set_home_manually(cmd.param5, cmd.param6, cmd.param7, cmd.param4, inp) {
                    RESULT_ACCEPTED
                } else {
                    RESULT_TEMPORARILY_REJECTED
                }
            } else {
                result = RESULT_DENIED
            }
        } elif c == CMD_NAV_RETURN_TO_LAUNCH {
            if self._change_intention(NAV_AUTO_RTL, false) {
                self._say(SEV_INFO, "Switching to Return")
                result = RESULT_ACCEPTED
            } else {
                self._reject_mode(NAV_AUTO_RTL)
                result = RESULT_TEMPORARILY_REJECTED
            }
        } elif c == CMD_NAV_TAKEOFF {
            if self._change_intention(NAV_AUTO_TAKEOFF, false) {
                result = RESULT_ACCEPTED
            } else {
                self._reject_mode(NAV_AUTO_TAKEOFF)
                result = RESULT_TEMPORARILY_REJECTED
            }
        } elif c == CMD_NAV_LAND {
            if self._change_intention(NAV_AUTO_LAND, true) {
                self._say(SEV_INFO, "Landing at current position")
                result = RESULT_ACCEPTED
            } else {
                self._reject_mode(NAV_AUTO_LAND)
                result = RESULT_TEMPORARILY_REJECTED
            }
        } elif c == CMD_NAV_PRECLAND {
            if self._change_intention(NAV_AUTO_PRECLAND, false) {
                self._say(SEV_INFO, "Precision landing")
                result = RESULT_ACCEPTED
            } else {
                result = RESULT_TEMPORARILY_REJECTED
            }
        } elif c == CMD_MISSION_START {
            result = RESULT_DENIED
            if not self.flags.auto_mission_missing {
                let first = cmd.param1
                if ie.finite(first) and
                    ie.ge(first, -1.0) and
                    ie.lt(first, float(inp.mission.seq_total)) {
                    if self._change_intention(NAV_AUTO_MISSION, false) {
                        result = RESULT_ACCEPTED
                    } else {
                        self._reject_mode(NAV_AUTO_MISSION)
                        result = RESULT_TEMPORARILY_REJECTED
                    }
                }
            } else {
                self._say(SEV_CRITICAL, "Mission start denied! No valid mission")
            }
        } elif c == CMD_RUN_PREARM_CHECKS {
            let _r = self._run_checks(inp, true, false)
            result = RESULT_ACCEPTED
        } elif c == CMD_DO_ORBIT {
            result = if self._change_intention(NAV_ORBIT, false) {
                RESULT_ACCEPTED
            } else {
                self._say(SEV_CRITICAL, "Orbit command rejected")
                RESULT_TEMPORARILY_REJECTED
            }
        } else {
            if _ANSWERED_ELSEWHERE.contains(c) { return true }
            result = RESULT_UNSUPPORTED
        }
        self._ack(cmd, result)
        return true
    }

    fn _set_home(self, inp: CommanderInputs, force: bool) -> bool {
        if self.home.manual_home and not force { return false }
        let h = self.home
        var updated = false
        let l = inp.lpos
        if not self.flags.local_position_invalid {
            h.x = l.x
            h.y = l.y
            h.z = l.z
            h.valid_lpos = true
            self.home_heading_counter = l.heading_reset_counter
            updated = true
        }
        if not self.flags.attitude_invalid and inp.land.landed {
            h.yaw = _yaw_of(inp.att.q)
            updated = true
        }
        if not self.flags.global_position_invalid {
            h.lat = inp.gpos.lat
            h.lon = inp.gpos.lon
            h.alt = inp.gpos.alt
            h.valid_hpos = true
            h.valid_alt = true
            updated = true
        } elif self.gps_home_valid {
            h.lat = inp.gnss_lat
            h.lon = inp.gnss_lon
            h.alt = inp.gnss_alt
            h.valid_hpos = true
            h.valid_alt = true
            updated = true
        } elif l.z_global {
            h.alt = l.ref_alt
            h.valid_alt = true
            updated = true
        }
        if updated {
            h.timestamp = self.now
            h.manual_home = false
            h.update_count += 1
        }
        return updated
    }

    fn _set_home_manually(
        self,
        lat: float,
        lon: float,
        alt: float,
        yaw_deg: float,
        inp: CommanderInputs
    ) -> bool {
        let l = inp.lpos
        if not l.xy_global or not l.z_global { return false }
        let h = self.home
        h.manual_home = true
        h.lat = lat
        h.lon = lon
        h.valid_hpos = true
        h.alt = alt
        h.valid_alt = true
        let xy = _project(l.ref_lat, l.ref_lon, lat, lon)
        h.x = xy[0]
        h.y = xy[1]
        h.z = -(alt - l.ref_alt)
        h.valid_lpos = l.xy_valid and l.z_valid
        h.yaw = if ie.finite(yaw_deg) { math.radians(yaw_deg) } else { math.NAN }
        h.timestamp = self.now
        h.update_count += 1
        return true
    }

    fn _home_moved(self, inp: CommanderInputs) -> bool {
        let h = self.home
        let l = inp.lpos
        var dxy = -1.0
        var dz = -1.0
        var eph = 0.0
        var epv = 0.0
        if h.valid_lpos and l.xy_valid and l.z_valid {
            dxy = math.sqrt((h.x - l.x) ** 2 + (h.y - l.y) ** 2)
            dz = abs(h.z - l.z)
            eph = l.eph
            epv = l.epv
        } elif h.valid_hpos and h.valid_alt and not self.flags.global_position_invalid {
            let xy = _project(h.lat, h.lon, inp.gpos.lat, inp.gpos.lon)
            dxy = math.sqrt(xy[0] * xy[0] + xy[1] * xy[1])
            dz = abs(h.alt - inp.gpos.alt)
            eph = inp.gpos.eph
            epv = inp.gpos.epv
        }
        return dxy > max(eph * 2.0, 1.0) or dz > max(epv * 2.0, 1.5)
    }

    fn _home_update(self, inp: CommanderInputs, check: bool) -> void {
        let set_auto = self.p.get_bool("COM_HOME_EN")
        let g_time_valid = self.now < inp.gnss_time + 1000000
        self.gps_home_valid = g_time_valid and
            inp.gnss_fix >= 3 and
            inp.gnss_eph < 3.0 and
            inp.gnss_epv < 5.0 and
            inp.gnss_sacc < 1.0
        let h = self.home
        let l = inp.lpos
        if l.heading_reset_counter != self.home_heading_counter {
            if h.valid_hpos and set_auto and ie.finite(h.yaw) {
                h.yaw = _wrap_pi(h.yaw + l.delta_heading)
            }
            self.home_heading_counter = l.heading_reset_counter
        }
        if check and set_auto {
            let lpos_first = not h.valid_lpos and not self.flags.local_position_invalid
            let gpos_first = (not h.valid_hpos or not h.valid_alt) and
                (not self.flags.global_position_invalid or self.gps_home_valid)
            let alt_first = not h.valid_alt and l.z_global
            if lpos_first or gpos_first or alt_first or self._home_moved(inp) {
                let _h = self._set_home(inp, false)
            }
        }
    }

    #: battery_status from the battery simulator, as the commander's subscription sees it.
    pub fn set_battery(
        self,
        timestamp: int,
        voltage: float,
        remaining: float,
        connected: bool,
        warning: int,
        faults: int,
        time_remaining: float
    ) -> void {
        let b = BatteryState()
        b.timestamp = timestamp
        b.connected = connected
        b.required = self.battery.required
        b.remaining = remaining
        b.warning = warning
        b.faults = faults
        b.time_remaining_s = time_remaining
        let _u = self.failure_config.update()
        if not process_battery(self.failure_config, 1, b, self.p) { return }
        self.battery = b
        self.battery_voltage = voltage
        self.battery_remaining = b.remaining
    }

    #: One Commander cycle at `now` (us) with the new commands; returns whether vehicle_status was published.
    pub fn run(self, now: int, inp: CommanderInputs, commands: list[VehicleCommand]) -> bool {
        self.now = now
        if self.pversion != self.p.version {
            self.pversion = self.p.version
            self.failsafe.set_params(self._failsafe_params())
            self.status_changed = true
        }
        self._land_detector(inp)
        self.mission_in_progress = self.status.nav_state == NAV_AUTO_MISSION and
            not inp.mission.finished
        self._home_update(
            inp,
            not self.armed() and inp.land.landed and not self.mission_in_progress
        )
        self._auto_disarm(inp)
        self._mission_update(inp)
        self._manual_control_check(inp)
        self._manual_control_loss_mode_switch()
        self._data_link(inp)
        if self.failure_detector.update(
            now,
            self.control_mode,
            inp.att,
            inp.att_sp,
            inp.lpos,
            inp.fd
        ) {
            self.status_changed = true
        }
        let changed = self._mode_and_failsafe(inp)
        if now >= self.last_check + 100000 or self.status_changed or changed {
            self.last_check = now
            let _r = self._run_checks(inp, false, false)
            let pass = self.checks.report.can_arm_in(self.status.nav_state)
            if pass != self.status.pre_flight_checks_pass {
                self.status.pre_flight_checks_pass = pass
                self.status_changed = true
            }
        }
        for cmd in commands {
            if self.handle_command(cmd, inp) { self.status_changed = true }
        }
        for a in inp.actions { self._execute_action(a, inp) }
        let published = now >= self.last_status_pub + 500000 or self.status_changed or changed
        if published {
            control_mode_for(self.status.nav_state, inp.offboard, self.control_mode)
            self.control_mode.flag_armed = self.armed()
            self.control_mode.timestamp = now
            self.status.timestamp = now
            self.last_status_pub = now
        }
        self.status_changed = false
        return published
    }

    fn _manual_control_check(self, inp: CommanderInputs) -> void {
        let m = inp.manual
        if not (inp.manual_updated and m.valid) { return }
        self.last_manual_throttle = m.throttle
        if not self.armed() { return }
        let overridable = self.control_mode.flag_control_auto_enabled or
            self.control_mode.flag_control_offboard_enabled
        if m.sticks_moving and overridable {
            if self.failsafe.selected_action() <= ACTION_WARN {
                if self._change_intention(NAV_POSCTL, false) {
                    self._say(SEV_INFO, "Pilot took over using sticks")
                }
            } else {
                self.override_request = true
            }
        }
    }

    fn _manual_control_loss_mode_switch(self) -> void {
        let lost = self.flags.manual_control_signal_lost
        if lost and
            not self.manual_lost_prev and
            self.armed() and
            self.p.get_int("NAV_RCL_ACT") == 7 and
            self.control_mode.flag_control_manual_enabled {
            let _c = self._change_intention(NAV_AUTO_LOITER, true)
            self._say(SEV_INFO, "Manual control lost: switching to Hold")
        }
        self.manual_lost_prev = lost
    }

    #: `Commander::executeActionRequest`.
    fn _execute_action(self, a: ActionRequest, inp: CommanderInputs) -> void {
        var reason = 0
        if a.source == mc.SOURCE_STICK_GESTURE {
            reason = REASON_STICK_GESTURE
        } elif a.source == mc.SOURCE_RC_SWITCH {
            reason = REASON_RC_SWITCH
        } elif a.source == mc.SOURCE_RC_BUTTON {
            reason = REASON_RC_BUTTON
        }
        let act = a.action
        if act == mc.ACTION_DISARM {
            let _d = self._disarm(reason, false, inp)
        } elif act == mc.ACTION_ARM {
            let _a = self._arm(reason, true, inp)
        } elif act == mc.ACTION_TOGGLE_ARMING {
            if self.armed() {
                let _d = self._disarm(reason, false, inp)
            } else {
                let _a = self._arm(reason, true, inp)
            }
        } elif act == mc.ACTION_UNKILL {
            if self.kill {
                self._say(SEV_INFO, "Kill disengaged")
                self.status_changed = true
                self.kill = false
            }
        } elif act == mc.ACTION_KILL {
            if not self.kill {
                self._say(if inp.land.landed { SEV_INFO } else { SEV_CRITICAL }, "Kill engaged")
                self.status_changed = true
                self.kill = true
            }
        } elif act == mc.ACTION_TERMINATION {
            let _t = self._change_intention(NAV_TERMINATION, false)
        } elif act == mc.ACTION_SWITCH_MODE {
            if not self._change_intention(a.mode, false) { self._reject_mode(a.mode) }
        }
    }

    fn _mission_update(self, inp: CommanderInputs) -> void {
        let r = inp.mission
        if r.timestamp == self.last_mission_ts { return }
        self.last_mission_ts = r.timestamp
        if self.armed() and
            not inp.land.landed and
            r.timestamp >= self.status.nav_state_timestamp and
            r.finished {
            let nav = self.status.nav_state
            if nav == NAV_AUTO_TAKEOFF or nav == 22 {
                let _c = self._change_intention(NAV_AUTO_LOITER, true)
            } elif nav == NAV_AUTO_MISSION and self.user_intention == NAV_AUTO_MISSION {
                let _c = self._change_intention(NAV_AUTO_LOITER, false)
            }
        }
    }

    fn _land_detector(self, inp: CommanderInputs) -> void {
        let land = inp.land
        let last = self.last_land
        let was_landed = if last is null { true } else { last.landed }
        if self.last_land is null or land.timestamp != last.timestamp {
            if self.armed() {
                if not was_landed and land.landed {
                    self._say(SEV_INFO, "Landing detected")
                } elif was_landed and not land.landed {
                    self._say(SEV_INFO, "Takeoff detected")
                    self.status.takeoff_time = self.now
                    self.have_taken_off = true
                }
                if self.p.get_bool("COM_HOME_EN") and
                    not self.mission_in_progress and
                    not land.landed and
                    was_landed {
                    let _h = self._set_home(inp, false)
                }
            }
            self.last_land = _copy_land(land)
        }
    }

    fn _auto_disarm(self, inp: CommanderInputs) -> void {
        let h = self.auto_disarm
        if self.armed() {
            let dl = self.p.get("COM_DISARM_LAND")
            let dp = self.p.get("COM_DISARM_PRFLT")
            if dl > 0.0 or dp > 0.0 {
                if dl > 0.0 and not self.mission_in_progress and self.have_taken_off {
                    h.delay_true = int(dl * 1e6)
                    h.update(inp.land.landed, self.now)
                } elif dp > 0.0 and not self.have_taken_off {
                    h.delay_true = int((self.p.get("COM_SPOOLUP_TIME") + dp) * 1e6)
                    h.update(true, self.now)
                }
                if h.state {
                    let reason = if self.have_taken_off {
                        REASON_LANDING
                    } else {
                        REASON_PREFLIGHT_INACTION
                    }
                    let _d = self._disarm(reason, false, inp)
                }
            }
            let k = self.auto_disarm_killed
            k.delay_true = 5000000
            k.update(self.kill, self.now)
            if k.state { let _k = self._disarm(REASON_KILL_SWITCH, true, inp) }
        } else {
            h.update(false, self.now)
            self.auto_disarm_killed.update(false, self.now)
        }
    }

    fn _data_link(self, inp: CommanderInputs) -> void {
        if inp.gcs_heartbeat_time > self.last_hb_gcs {
            if self.status.gcs_connection_lost {
                self.status.gcs_connection_lost = false
                self.status_changed = true
                if self.last_hb_gcs != 0 { self._say(SEV_INFO, "GCS connection regained") }
            }
            self.last_hb_gcs = inp.gcs_heartbeat_time
        }
        if not self.status.gcs_connection_lost and
            self.last_hb_gcs != 0 and
            self.now - self.last_hb_gcs > int(self.p.get("COM_DL_LOSS_T") * 1e6) {
            self.status.gcs_connection_lost = true
            self.status.gcs_connection_lost_counter += 1
            self._say(SEV_INFO, "Connection to ground station lost")
            self.status_changed = true
        }
    }

    fn _mode_and_failsafe(self, inp: CommanderInputs) -> bool {
        let prev_nav = self.status.nav_state
        let prev_action = self.failsafe.selected_action()
        let state = FailsafeState(self.armed(), self.user_intention, VEHICLE_TYPE_ROTARY_WING)
        state.mission_finished = inp.mission.finished
        let requested = self.had_mode_change
        self.had_mode_change = false
        let nav = self.failsafe.update(
            self.now,
            state,
            self.user_intention,
            self.flags,
            false,
            requested,
            self.override_request
        )
        self.override_request = false
        let intended = self.failsafe.user_intended_mode()
        if intended != self.user_intention {
            let _c = self._change_intention(intended, true)
            self.had_mode_change = false
        }
        for m in self.failsafe.messages() { self._say(SEV_WARNING, m) }
        self.status.nav_state_user_intention = self.user_intention
        self.status.nav_state = nav
        let action = self.failsafe.selected_action()
        if action == ACTION_DISARM {
            let _d = self._disarm(REASON_FAILSAFE, true, inp)
        } elif action == ACTION_TERMINATE {
            self.status.nav_state = NAV_TERMINATION
        }
        self.status.failsafe = self.failsafe.in_failsafe()
        self.status.failsafe_and_user_took_over = self.failsafe.user_takeover_active()
        if prev_nav != self.status.nav_state { self.status.nav_state_timestamp = self.now }
        return prev_nav != self.status.nav_state or prev_action != action
    }

    #: The messages queued since the last call, cleared.
    pub fn take_messages(self) -> list[tuple[int, str]] {
        let m = self.messages
        self.messages = []
        return m
    }

    #: The acknowledgements queued since the last call, cleared.
    pub fn take_acks(self) -> list[CommandAck] {
        let a = self.acks
        self.acks = []
        return a
    }
}

fn _copy_land(l: VehicleLandDetected) -> VehicleLandDetected {
    let c = VehicleLandDetected()
    c.timestamp = l.timestamp
    c.landed = l.landed
    c.maybe_landed = l.maybe_landed
    c.ground_contact = l.ground_contact
    c.at_rest = l.at_rest
    c.in_ground_effect = l.in_ground_effect
    c.freefall = l.freefall
    return c
}

fn _wrap_pi(x: float) -> float {
    var v = x
    while v >= math.PI { v -= 2.0 * math.PI }
    while v < -math.PI { v += 2.0 * math.PI }
    return v
}

fn _yaw_of(q: list[float]) -> float {
    return math.atan2(2.0 * (q[0] * q[3] + q[1] * q[2]), 1.0 - 2.0 * (q[2] * q[2] + q[3] * q[3]))
}

#: PX4 `MapProjection::project` (azimuthal equidistant) of `(lat, lon)` around `(ref_lat, ref_lon)`, degrees in.
pub fn _project(ref_lat: float, ref_lon: float, lat: float, lon: float) -> list[float] {
    let rl = math.radians(ref_lat)
    let rlon = math.radians(ref_lon)
    let la = math.radians(lat)
    let lo = math.radians(lon)
    let sin_lat = math.sin(la)
    let cos_lat = math.cos(la)
    let cos_d = math.cos(lo - rlon)
    let arg = max(-1.0, min(1.0, math.sin(rl) * sin_lat + math.cos(rl) * cos_lat * cos_d))
    let c = math.acos(arg)
    let k = if abs(c) > 0.0 { c / math.sin(c) } else { 1.0 }
    let x = k * (math.cos(rl) * sin_lat - math.sin(rl) * cos_lat * cos_d) * 6371000.0
    let y = k * cos_lat * math.sin(lo - rlon) * 6371000.0
    return [x, y]
}
