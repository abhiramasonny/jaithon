#: PX4's commander (src/modules/commander) for a multicopter: arming and disarming with the health and arming
#: checks that set the failsafe flags, mode changes from commands (UserModeIntention), the failsafe state machine
#: (`jaipx4.failsafe`), home position, take-off and landing detection, auto-disarm, data link and offboard loss,
#: the simulated battery, and vehicle_control_mode. One `run` per 10 ms of sim time, as COMMANDER_MONITORING_INTERVAL.
import std.math as math
import .ieee as ie
from .paramstore import ParamStore
from .failsafe import Failsafe, FailsafeFlags, FailsafeState, mode_requirements, mode_can_run, failsafe_defaults, ACTION_WARN, ACTION_DISARM, ACTION_TERMINATE, VEHICLE_TYPE_ROTARY_WING
from .topics import VehicleStatus, VehicleControlMode, HomePosition, VehicleCommand, VehicleLocalPosition, VehicleGlobalPosition, VehicleAttitude, VehicleLandDetected, MissionResult, ARMING_STATE_ARMED, ARMING_STATE_DISARMED, NAV_MANUAL, NAV_ALTCTL, NAV_POSCTL, NAV_AUTO_MISSION, NAV_AUTO_LOITER, NAV_AUTO_RTL, NAV_ACRO, NAV_DESCEND, NAV_TERMINATION, NAV_OFFBOARD, NAV_STAB, NAV_AUTO_TAKEOFF, NAV_AUTO_LAND, NAV_AUTO_FOLLOW_TARGET, NAV_AUTO_PRECLAND, NAV_ORBIT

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

const REASON_COMMAND_INTERNAL: int = 3
const REASON_COMMAND_EXTERNAL: int = 4
const REASON_MISSION_START: int = 5
const REASON_LANDING: int = 6
const REASON_PREFLIGHT_INACTION: int = 7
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

fn _reason_str(r: int) -> str {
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
        sub = SUB_AUTO_LAND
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
    var last_hb_gcs: int
    var last_gpos_fail: int
    var last_gpos_relaxed_fail: int
    var last_lpos_fail: int
    var last_lpos_relaxed_fail: int
    var last_lvel_fail: int
    var last_bat: int
    var home_heading_counter: int
    var gps_home_valid: bool
    var last_status_pub: int
    var last_mission_ts: int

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
        self.last_hb_gcs = 0
        self.last_gpos_fail = 0
        self.last_gpos_relaxed_fail = 0
        self.last_lpos_fail = 0
        self.last_lpos_relaxed_fail = 0
        self.last_lvel_fail = 0
        self.last_bat = 0
        self.home_heading_counter = 0
        self.gps_home_valid = false
        self.last_status_pub = 0
        self.last_mission_ts = 0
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
        var allow = force or not self.armed() or mode_can_run(self.flags, nav)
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

    #: PX4 `HealthAndArmingChecks::canArm` for the current mode, with the reasons it would deny.
    pub fn arming_failures(self, nav: int, inp: CommanderInputs) -> list[str] {
        let out: list[str] = []
        let f = self.flags
        if self._prevents_arming(nav) { out.push("Arming not possible in this mode") }
        let m = 1 << nav
        if f.attitude_invalid and f.mode_req_attitude & m != 0 { out.push("No valid attitude") }
        if f.angular_velocity_invalid and f.mode_req_angular_velocity & m != 0 {
            out.push("No valid angular velocity")
        }
        if f.local_position_invalid and f.mode_req_local_position & m != 0 {
            out.push("No valid local position")
        }
        if f.global_position_invalid and f.mode_req_global_position & m != 0 {
            out.push("No valid global position")
        }
        if f.local_altitude_invalid and f.mode_req_local_alt & m != 0 {
            out.push("No valid altitude")
        }
        if f.home_position_invalid and f.mode_req_home_position & m != 0 {
            out.push("No valid home position")
        }
        if f.auto_mission_missing and f.mode_req_mission & m != 0 { out.push("No valid mission") }
        if f.offboard_control_signal_lost and f.mode_req_offboard_signal & m != 0 {
            out.push("No offboard signal")
        }
        if f.mode_not_supported & m != 0 { out.push("Mode not supported") }
        if not inp.ekf_tilt_align or not inp.ekf_yaw_align {
            out.push("Preflight Fail: ekf2 not aligned")
        }
        if self.p.get_bool("COM_ARM_MIS_REQ") and f.auto_mission_missing {
            out.push("Mission required")
        }
        if f.geofence_breached { out.push("Vehicle outside geofence") }
        return out
    }

    fn _arm(self, reason: int, run_checks: bool, inp: CommanderInputs) -> int {
        if self.armed() { return 0 }
        if run_checks {
            let fails = self.arming_failures(self.status.nav_state, inp)
            if fails.len() > 0 {
                for f in fails { self._say(SEV_CRITICAL, f"Preflight Fail: {f}") }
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
            if not landed {
                self._say(SEV_CRITICAL, "Disarming denied: not landed")
                return -1
            }
        }
        self.status.armed_time = 0
        self.status.arming_state = ARMING_STATE_DISARMED
        self.status.latest_disarming_reason = reason
        self.status.takeoff_time = 0
        self.have_taken_off = false
        self.user_intention = self.after_disarm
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

    fn _validity(
        self,
        now: int,
        valid: bool,
        acc: float,
        req: float,
        ts: int,
        last_fail: int,
        was_valid: bool
    ) -> list[any] {
        var v = was_valid
        var lf = last_fail
        let stale = now > ts + 1000000 or ts == 0
        let req_acc = if was_valid { req * 2.5 } else { req }
        let ok = valid and not stale and ie.lt(acc, req_acc)
        if ok {
            if not was_valid and now > lf + 1000000 { v = true }
        } else {
            v = false
            lf = now
        }
        let out: list[any] = [v, lf]
        return out
    }

    fn _estimator_flags(self, inp: CommanderInputs) -> void {
        let now = self.now
        let f = self.flags
        let fs_eph = self.p.get("COM_POS_FS_EPH")
        let thr = if fs_eph < 0.0 { math.INF } else { fs_eph }
        let g = inp.gpos
        let gvalid = g.lat_lon_valid and g.alt_valid
        var r = self._validity(
            now,
            gvalid,
            g.eph,
            thr,
            g.timestamp,
            self.last_gpos_fail,
            not f.global_position_invalid
        )
        f.global_position_invalid = not r[0]
        self.last_gpos_fail = r[1]
        r = self._validity(
            now,
            gvalid,
            g.eph,
            math.INF,
            g.timestamp,
            self.last_gpos_relaxed_fail,
            not f.global_position_invalid_relaxed
        )
        f.global_position_invalid_relaxed = not r[0]
        self.last_gpos_relaxed_fail = r[1]
        let l = inp.lpos
        r = self._validity(
            now,
            l.xy_valid,
            l.eph,
            thr,
            l.timestamp,
            self.last_lpos_fail,
            not f.local_position_invalid
        )
        f.local_position_invalid = not r[0]
        self.last_lpos_fail = r[1]
        r = self._validity(
            now,
            l.xy_valid,
            l.eph,
            math.INF,
            l.timestamp,
            self.last_lpos_relaxed_fail,
            not f.local_position_invalid_relaxed
        )
        f.local_position_invalid_relaxed = not r[0]
        self.last_lpos_relaxed_fail = r[1]
        r = self._validity(
            now,
            l.v_xy_valid,
            l.evh,
            self.p.get("COM_VEL_FS_EVH"),
            l.timestamp,
            self.last_lvel_fail,
            not f.local_velocity_invalid
        )
        f.local_velocity_invalid = not r[0]
        self.last_lvel_fail = r[1]
        f.local_altitude_invalid = not l.z_valid or now > l.timestamp + 1000000
        let q = inp.att.q
        let qn = math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
        let eps = 1e-5
        var elems_ok = true
        for k in 0..4 {
            if not ie.le(abs(q[k]), 1.0 + eps) { elems_ok = false }
        }
        f.attitude_invalid = inp.att.timestamp == 0 or
            now > inp.att.timestamp + 1000000 or
            not ie.le(abs(1.0 - qn), eps) or
            not elems_ok
        f.angular_velocity_invalid = inp.rates_time == 0 or now >= inp.rates_time + 1000000
    }

    fn _battery(self) -> void {
        let now = self.now
        let drain = max(self.p.get("SIM_BAT_DRAIN"), 1.0) * 1e6
        if self.armed() {
            if self.last_bat != 0 { self.battery_remaining -= float(now - self.last_bat) / drain }
        } else {
            self.battery_remaining = 1.0
        }
        self.battery_remaining = max(self.battery_remaining, self.p.get("SIM_BAT_MIN_PCT") / 100.0)
        let ve = self.p.get("BAT1_V_EMPTY")
        let vc = self.p.get("BAT1_V_CHARGED")
        self.battery_voltage = (ve + self.battery_remaining * (vc - ve)) *
            self.p.get("BAT1_N_CELLS")
        self.last_bat = if self.armed() { now } else { 0 }
        let r = self.battery_remaining
        self.flags.battery_warning = if r < self.p.get("BAT_EMERGEN_THR") {
            3
        } elif r < self.p.get("BAT_CRIT_THR") {
            2
        } elif r < self.p.get("BAT_LOW_THR") {
            1
        } else {
            0
        }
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
        self._estimator_flags(inp)
        self.flags.home_position_invalid = not self.home.valid_hpos
        self._home_update(
            inp,
            not self.armed() and inp.land.landed and not self.mission_in_progress
        )
        self.flags.home_position_invalid = not self.home.valid_hpos
        self._auto_disarm(inp)
        self._mission_update(inp)
        self._battery()
        self.flags.auto_mission_missing = not inp.mission.valid or inp.mission.seq_total == 0
        self.flags.mission_failure = inp.mission_failure
        self.flags.navigator_failure = inp.navigator_failure
        self.flags.geofence_breached = inp.geofence_breached
        self.flags.manual_control_signal_lost = true
        self.flags.offboard_control_signal_lost = inp.offboard_time == 0 or
            now > inp.offboard_time + int(self.p.get("COM_OF_LOSS_T") * 1e6)
        self._data_link(inp)
        self.flags.gcs_connection_lost = self.status.gcs_connection_lost
        let changed = self._mode_and_failsafe(inp)
        self.status.pre_flight_checks_pass = self.arming_failures(self.status.nav_state, inp).len() ==
            0
        for cmd in commands {
            if self.handle_command(cmd, inp) { self.status_changed = true }
        }
        let published = now >= self.last_status_pub + 500000 or self.status_changed or changed
        if published {
            control_mode_for(self.status.nav_state, inp.offboard, self.control_mode)
            self.control_mode.flag_armed = self.armed()
            self.control_mode.timestamp = now
            self.status.gcs_connection_lost = self.status.gcs_connection_lost
            self.status.timestamp = now
            self.last_status_pub = now
        }
        self.status_changed = false
        return published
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
        } else {
            h.update(false, self.now)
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
            requested
        )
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
