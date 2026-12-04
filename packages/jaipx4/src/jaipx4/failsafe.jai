#: PX4's commander failsafe state machine: `FailsafeBase` is `failsafe/framework.cpp` (action slots, clear
#: conditions, the COM_FAIL_ACT_T Hold delay, user takeover, deferring, mode fallbacks and the user
#: notifications), `Failsafe` is `failsafe/failsafe.cpp` (the checks and their parameters) and
#: `mode_requirements` is `ModeUtil/mode_requirements.cpp`. Replayed step for step against PX4's own
#: code by `harness/failsafe`.
#:
#: Ported: every check of `Failsafe::checkStateAndMode` (RC and data link loss with COM_RCL_EXCEPT,
#: COM_DLL_EXCEPT and COM_RC_IN_MODE, quadchute, mission, wind, flight time, low position accuracy,
#: navigator, geofence, battery levels and remaining flight time, battery unhealthy, parachute, traffic
#: avoidance, Remote ID, failure detector during spool-up, takeoff and flight, motor failure, GNSS loss)
#: and `checkModeFallback` (offboard loss, PosCtl to AltCtl to Stabilized, RTL when the intended mode
#: cannot run), for every vehicle type. Messages are PX4's events (name, arguments and text).
#: Not ported: the MAVLink custom mode in the events, `mavlink_log_critical`, Commander's mode
#: management (`getNavStateReplacementIfValid`, external modes, executors) and the arming checks that
#: set the flags. `user_takeover_allowed` is the framework's internal takeover level, which PX4 does not
#: publish; it is checked only through its effect on stick and mode switch takeover. Message texts are
#: PX4's event templates filled in here; the harness compares event names and arguments.
from std.linalg import round32

pub const NAVIGATION_STATE_MANUAL: int = 0
pub const NAVIGATION_STATE_ALTCTL: int = 1
pub const NAVIGATION_STATE_POSCTL: int = 2
pub const NAVIGATION_STATE_AUTO_MISSION: int = 3
pub const NAVIGATION_STATE_AUTO_LOITER: int = 4
pub const NAVIGATION_STATE_AUTO_RTL: int = 5
pub const NAVIGATION_STATE_POSITION_SLOW: int = 6
pub const NAVIGATION_STATE_GUIDED_COURSE: int = 7
pub const NAVIGATION_STATE_ALTITUDE_CRUISE: int = 8
pub const NAVIGATION_STATE_MANUAL_PARKING: int = 9
pub const NAVIGATION_STATE_ACRO: int = 10
pub const NAVIGATION_STATE_DESCEND: int = 12
pub const NAVIGATION_STATE_TERMINATION: int = 13
pub const NAVIGATION_STATE_OFFBOARD: int = 14
pub const NAVIGATION_STATE_STAB: int = 15
pub const NAVIGATION_STATE_AUTO_TAKEOFF: int = 17
pub const NAVIGATION_STATE_AUTO_LAND: int = 18
pub const NAVIGATION_STATE_AUTO_FOLLOW_TARGET: int = 19
pub const NAVIGATION_STATE_AUTO_PRECLAND: int = 20
pub const NAVIGATION_STATE_ORBIT: int = 21
pub const NAVIGATION_STATE_AUTO_VTOL_TAKEOFF: int = 22
pub const NAVIGATION_STATE_EXTERNAL1: int = 23
pub const NAVIGATION_STATE_EXTERNAL8: int = 30

pub const VEHICLE_TYPE_UNSPECIFIED: int = 0
pub const VEHICLE_TYPE_ROTARY_WING: int = 1
pub const VEHICLE_TYPE_FIXED_WING: int = 2
pub const VEHICLE_TYPE_ROVER: int = 3

pub const BATTERY_WARNING_NONE: int = 0
pub const BATTERY_WARNING_LOW: int = 1
pub const BATTERY_WARNING_CRITICAL: int = 2
pub const BATTERY_WARNING_EMERGENCY: int = 3
const _BATTERY_WARNING_DISTANCE_AWARE_RETURN: int = 255

#: `FailsafeBase::Action`, in order of precedence.
pub const ACTION_NONE: int = 0
pub const ACTION_WARN: int = 1
pub const ACTION_FALLBACK_POSCTRL: int = 2
pub const ACTION_FALLBACK_ALTCTRL: int = 3
pub const ACTION_FALLBACK_STAB: int = 4
pub const ACTION_HOLD: int = 5
pub const ACTION_RTL: int = 6
pub const ACTION_LAND: int = 7
pub const ACTION_DESCEND: int = 8
pub const ACTION_DISARM: int = 9
pub const ACTION_TERMINATE: int = 10

pub const CLEAR_WHEN_CONDITION_CLEARS: int = 0
pub const CLEAR_ON_MODE_CHANGE_OR_DISARM: int = 1
pub const CLEAR_ON_DISARM: int = 2
pub const CLEAR_NEVER: int = 3

pub const CAUSE_GENERIC: int = 0
pub const CAUSE_MANUAL_CONTROL_LOSS: int = 1
pub const CAUSE_GCS_CONNECTION_LOSS: int = 2
pub const CAUSE_BATTERY_LOW: int = 3
pub const CAUSE_BATTERY_CRITICAL: int = 4
pub const CAUSE_BATTERY_EMERGENCY: int = 5
pub const CAUSE_REMAINING_FLIGHT_TIME_LOW: int = 6
const _CAUSE_COUNT: int = 7

#: `UserTakeoverAllowed`, from least to most restrictive.
pub const TAKEOVER_ALWAYS: int = 0
pub const TAKEOVER_ALWAYS_MODE_SWITCH_ONLY: int = 1
pub const TAKEOVER_AUTO: int = 2
pub const TAKEOVER_NEVER: int = 3

pub const DEFAULT_DEFER_TIMEOUT_US: int = 30000000

let _ACTION_STR: list[str] = [
    "None",
    "Warn",
    "Fallback to PosCtrl",
    "Fallback to AltCtrl",
    "Fallback to Stabilized",
    "Hold",
    "Return",
    "Land",
    "Descend",
    "Disarm",
    "Terminate",
]
let _ACTION_EVENT: list[str] = [
    "",
    "warning",
    "Position mode",
    "Altitude mode",
    "Stabilized mode",
    "Hold",
    "Return",
    "Land",
    "Descend",
    "disarm",
    "terminate",
]
let _CAUSE_EVENT: list[str] = [
    "",
    "Manual control loss",
    "GCS connection loss",
    "Low battery level",
    "Critical battery level",
    "Emergency battery level",
    "Remaining flight time low",
]

#: PX4's name for an action (`FailsafeBase::actionStr`).
pub fn action_str(action: int) -> str {
    if action < 0 or action > ACTION_TERMINATE { return "(invalid)" }
    return _ACTION_STR[action]
}

#: The commander parameters the failsafe state machine reads, with PX4 main's defaults.
let _DEFAULTS: dict[str, float] = {
    "COM_FAIL_ACT_T": 5.0,
    "COM_POS_FS_ACT": 0.0,
    "NAV_DLL_ACT": 0.0,
    "NAV_RCL_ACT": 2.0,
    "COM_RCL_EXCEPT": 0.0,
    "COM_DLL_EXCEPT": 0.0,
    "COM_RC_IN_MODE": 3.0,
    "GF_ACTION": 2.0,
    "COM_SPOOLUP_TIME": 1.0,
    "CBRK_FLIGHTTERM": 121212.0,
    "COM_ACT_FAIL_ACT": 0.0,
    "COM_LOW_BAT_ACT": 0.0,
    "COM_OBL_RC_ACT": 0.0,
    "COM_QC_ACT": 0.0,
    "COM_WIND_MAX_ACT": 0.0,
    "COM_POS_LOW_ACT": 3.0,
    "COM_ARM_ODID": 0.0,
    "COM_PARACHUTE": 0.0,
    "COM_TRAFF_AVOID": 0.0,
    "COM_GNSSLOSS_ACT": 0.0,
}

#: The `init.d-posix/rcS` and `4001_gz_x500` overrides of those defaults.
let _SITL: dict[str, float] = {"NAV_DLL_ACT": 2.0, "COM_RC_IN_MODE": 1.0, "COM_LOW_BAT_ACT": 3.0}

const _CBRK_FLIGHTTERM_KEY: int = 121212

#: PX4 main's defaults for the failsafe parameters.
pub fn failsafe_defaults() -> dict[str, float] { return _DEFAULTS.copy() }

#: The defaults with the x500 SITL overrides (NAV_DLL_ACT 2, COM_RC_IN_MODE 1, COM_LOW_BAT_ACT 3).
pub fn failsafe_sitl_defaults() -> dict[str, float] {
    let p = _DEFAULTS.copy()
    for (k, v) in _SITL.items() { p[k] = v }
    return p
}

#: `failsafe_flags` (msg/FailsafeFlags.msg), all clear. With a vehicle type the mode requirement masks are
#: filled in as PX4's arming checks do (`mode_requirements`).
pub class FailsafeFlags {
    pub var timestamp: int = 0
    pub var mode_req_angular_velocity: int = 0
    pub var mode_req_attitude: int = 0
    pub var mode_req_local_alt: int = 0
    pub var mode_req_local_position: int = 0
    pub var mode_req_local_position_relaxed: int = 0
    pub var mode_req_global_position: int = 0
    pub var mode_req_global_position_relaxed: int = 0
    pub var mode_req_mission: int = 0
    pub var mode_req_offboard_signal: int = 0
    pub var mode_req_home_position: int = 0
    pub var mode_req_wind_and_flight_time_compliance: int = 0
    pub var mode_req_prevent_arming: int = 0
    pub var mode_req_manual_control: int = 0
    pub var mode_req_other: int = 0
    pub var mode_not_supported: int = 0
    pub var angular_velocity_invalid: bool = false
    pub var attitude_invalid: bool = false
    pub var local_altitude_invalid: bool = false
    pub var local_position_invalid: bool = false
    pub var local_position_invalid_relaxed: bool = false
    pub var local_velocity_invalid: bool = false
    pub var global_position_invalid: bool = false
    pub var global_position_invalid_relaxed: bool = false
    pub var auto_mission_missing: bool = false
    pub var offboard_control_signal_lost: bool = false
    pub var home_position_invalid: bool = false
    pub var manual_control_signal_lost: bool = false
    pub var gcs_connection_lost: bool = false
    pub var battery_warning: int = 0
    pub var battery_low_remaining_time: bool = false
    pub var battery_unhealthy: bool = false
    pub var fd_critical_failure: bool = false
    pub var fd_esc_arming_failure: bool = false
    pub var fd_imbalanced_prop: bool = false
    pub var fd_motor_failure: bool = false
    pub var fd_motor_stuck_failure: bool = false
    pub var fd_alt_loss: bool = false
    pub var geofence_breached: bool = false
    pub var mission_failure: bool = false
    pub var vtol_fixed_wing_system_failure: bool = false
    pub var wind_limit_exceeded: bool = false
    pub var flight_time_limit_exceeded: bool = false
    pub var position_accuracy_low: bool = false
    pub var navigator_failure: bool = false
    pub var parachute_unhealthy: bool = false
    pub var traffic_avoidance_unhealthy: bool = false
    pub var remote_id_unhealthy: bool = false
    pub var gnss_lost: bool = false

    pub fn init(self, vehicle_type: int? = null) {
        if vehicle_type is not null { mode_requirements(vehicle_type, self) }
    }

    pub fn copy(self) -> FailsafeFlags {
        let f = FailsafeFlags()
        f.timestamp = self.timestamp
        f.set_masks(self.masks())
        f.set_bool_bits(self.bool_bits())
        f.battery_warning = self.battery_warning
        return f
    }

    #: The 15 `mode_req_*` and `mode_not_supported` masks in message order.
    pub fn masks(self) -> list[int] {
        return [
            self.mode_req_angular_velocity,
            self.mode_req_attitude,
            self.mode_req_local_alt,
            self.mode_req_local_position,
            self.mode_req_local_position_relaxed,
            self.mode_req_global_position,
            self.mode_req_global_position_relaxed,
            self.mode_req_mission,
            self.mode_req_offboard_signal,
            self.mode_req_home_position,
            self.mode_req_wind_and_flight_time_compliance,
            self.mode_req_prevent_arming,
            self.mode_req_manual_control,
            self.mode_req_other,
            self.mode_not_supported,
        ]
    }

    pub fn set_masks(self, m: list[int]) -> void {
        self.mode_req_angular_velocity = m[0]
        self.mode_req_attitude = m[1]
        self.mode_req_local_alt = m[2]
        self.mode_req_local_position = m[3]
        self.mode_req_local_position_relaxed = m[4]
        self.mode_req_global_position = m[5]
        self.mode_req_global_position_relaxed = m[6]
        self.mode_req_mission = m[7]
        self.mode_req_offboard_signal = m[8]
        self.mode_req_home_position = m[9]
        self.mode_req_wind_and_flight_time_compliance = m[10]
        self.mode_req_prevent_arming = m[11]
        self.mode_req_manual_control = m[12]
        self.mode_req_other = m[13]
        self.mode_not_supported = m[14]
    }

    #: The 32 bool flags as bits, bit i for the i-th bool field in message order.
    pub fn bool_bits(self) -> int {
        var b = 0
        var i = 0
        for v in self._bools() {
            if v { b = b | 1 << i }
            i += 1
        }
        return b
    }

    fn _bools(self) -> list[bool] {
        return [
            self.angular_velocity_invalid,
            self.attitude_invalid,
            self.local_altitude_invalid,
            self.local_position_invalid,
            self.local_position_invalid_relaxed,
            self.local_velocity_invalid,
            self.global_position_invalid,
            self.global_position_invalid_relaxed,
            self.auto_mission_missing,
            self.offboard_control_signal_lost,
            self.home_position_invalid,
            self.manual_control_signal_lost,
            self.gcs_connection_lost,
            self.battery_low_remaining_time,
            self.battery_unhealthy,
            self.fd_critical_failure,
            self.fd_esc_arming_failure,
            self.fd_imbalanced_prop,
            self.fd_motor_failure,
            self.fd_motor_stuck_failure,
            self.fd_alt_loss,
            self.geofence_breached,
            self.mission_failure,
            self.vtol_fixed_wing_system_failure,
            self.wind_limit_exceeded,
            self.flight_time_limit_exceeded,
            self.position_accuracy_low,
            self.navigator_failure,
            self.parachute_unhealthy,
            self.traffic_avoidance_unhealthy,
            self.remote_id_unhealthy,
            self.gnss_lost,
        ]
    }

    pub fn set_bool_bits(self, b: int) -> void {
        self.angular_velocity_invalid = b >> 0 & 1 == 1
        self.attitude_invalid = b >> 1 & 1 == 1
        self.local_altitude_invalid = b >> 2 & 1 == 1
        self.local_position_invalid = b >> 3 & 1 == 1
        self.local_position_invalid_relaxed = b >> 4 & 1 == 1
        self.local_velocity_invalid = b >> 5 & 1 == 1
        self.global_position_invalid = b >> 6 & 1 == 1
        self.global_position_invalid_relaxed = b >> 7 & 1 == 1
        self.auto_mission_missing = b >> 8 & 1 == 1
        self.offboard_control_signal_lost = b >> 9 & 1 == 1
        self.home_position_invalid = b >> 10 & 1 == 1
        self.manual_control_signal_lost = b >> 11 & 1 == 1
        self.gcs_connection_lost = b >> 12 & 1 == 1
        self.battery_low_remaining_time = b >> 13 & 1 == 1
        self.battery_unhealthy = b >> 14 & 1 == 1
        self.fd_critical_failure = b >> 15 & 1 == 1
        self.fd_esc_arming_failure = b >> 16 & 1 == 1
        self.fd_imbalanced_prop = b >> 17 & 1 == 1
        self.fd_motor_failure = b >> 18 & 1 == 1
        self.fd_motor_stuck_failure = b >> 19 & 1 == 1
        self.fd_alt_loss = b >> 20 & 1 == 1
        self.geofence_breached = b >> 21 & 1 == 1
        self.mission_failure = b >> 22 & 1 == 1
        self.vtol_fixed_wing_system_failure = b >> 23 & 1 == 1
        self.wind_limit_exceeded = b >> 24 & 1 == 1
        self.flight_time_limit_exceeded = b >> 25 & 1 == 1
        self.position_accuracy_low = b >> 26 & 1 == 1
        self.navigator_failure = b >> 27 & 1 == 1
        self.parachute_unhealthy = b >> 28 & 1 == 1
        self.traffic_avoidance_unhealthy = b >> 29 & 1 == 1
        self.remote_id_unhealthy = b >> 30 & 1 == 1
        self.gnss_lost = b >> 31 & 1 == 1
    }
}

#: `FailsafeBase::State`: the vehicle state the checks read.
pub class FailsafeState {
    pub var armed: bool = false
    pub var user_intended_mode: int = 0
    pub var vehicle_type: int = VEHICLE_TYPE_ROTARY_WING
    pub var vtol_in_transition_mode: bool = false
    pub var mission_finished: bool = false
    pub var fw_mission_takeoff: bool = false

    pub fn init(
        self,
        armed: bool = false,
        user_intended_mode: int = 0,
        vehicle_type: int = VEHICLE_TYPE_ROTARY_WING
    ) {
        self.armed = armed
        self.user_intended_mode = user_intended_mode
        self.vehicle_type = vehicle_type
    }
}

fn _bit(mode: int) -> int { return 1 << mode }

#: `mode_util::getModeRequirements`: fills the `mode_req_*` and `mode_not_supported` masks of `flags`.
pub fn mode_requirements(vehicle_type: int, flags: FailsafeFlags) -> void {
    let fw = vehicle_type == VEHICLE_TYPE_FIXED_WING
    let rover = vehicle_type == VEHICLE_TYPE_ROVER
    var av = 0
    var att = 0
    var lpos = 0
    var lpos_r = 0
    var gpos = 0
    var gpos_r = 0
    var lalt = 0
    var mission = 0
    var home = 0
    var wind = 0
    var prevent = 0
    var manual = 0
    var unsupported = 0
    manual |= _bit(NAVIGATION_STATE_MANUAL)
    manual |= _bit(NAVIGATION_STATE_MANUAL_PARKING)
    for m in [NAVIGATION_STATE_ALTCTL, NAVIGATION_STATE_ALTITUDE_CRUISE] {
        av |= _bit(m)
        att |= _bit(m)
        lalt |= _bit(m)
        manual |= _bit(m)
        if rover { unsupported |= _bit(m) }
    }
    for m in [NAVIGATION_STATE_POSCTL, NAVIGATION_STATE_POSITION_SLOW] {
        av |= _bit(m)
        att |= _bit(m)
        lalt |= _bit(m)
        lpos_r |= _bit(m)
        manual |= _bit(m)
    }
    for m in [NAVIGATION_STATE_AUTO_MISSION, NAVIGATION_STATE_AUTO_LOITER, NAVIGATION_STATE_AUTO_RTL] {
        av |= _bit(m)
        att |= _bit(m)
        if fw {
            gpos_r |= _bit(m)
            lpos_r |= _bit(m)
        } else {
            gpos |= _bit(m)
            lpos |= _bit(m)
        }
        lalt |= _bit(m)
    }
    mission |= _bit(NAVIGATION_STATE_AUTO_MISSION)
    wind |= _bit(NAVIGATION_STATE_AUTO_MISSION)
    wind |= _bit(NAVIGATION_STATE_AUTO_LOITER)
    let gc = _bit(NAVIGATION_STATE_GUIDED_COURSE)
    av |= gc
    att |= gc
    lalt |= gc
    wind |= gc
    lpos_r |= gc
    home |= _bit(NAVIGATION_STATE_AUTO_RTL)
    prevent |= _bit(NAVIGATION_STATE_AUTO_RTL)
    av |= _bit(NAVIGATION_STATE_ACRO)
    manual |= _bit(NAVIGATION_STATE_ACRO)
    let d = _bit(NAVIGATION_STATE_DESCEND)
    av |= d
    att |= d
    prevent |= d
    if rover { unsupported |= d }
    prevent |= _bit(NAVIGATION_STATE_TERMINATION)
    let ob = _bit(NAVIGATION_STATE_OFFBOARD)
    av |= ob
    att |= ob
    let st = _bit(NAVIGATION_STATE_STAB)
    av |= st
    att |= st
    manual |= st
    let to = _bit(NAVIGATION_STATE_AUTO_TAKEOFF)
    av |= to
    att |= to
    lalt |= to
    if vehicle_type == VEHICLE_TYPE_ROTARY_WING { lpos |= to }
    let ld = _bit(NAVIGATION_STATE_AUTO_LAND)
    av |= ld
    att |= ld
    lalt |= ld
    lpos_r |= ld
    prevent |= ld
    for m in [NAVIGATION_STATE_AUTO_FOLLOW_TARGET, NAVIGATION_STATE_AUTO_PRECLAND, NAVIGATION_STATE_ORBIT] {
        av |= _bit(m)
        att |= _bit(m)
        lpos |= _bit(m)
        lalt |= _bit(m)
        prevent |= _bit(m)
    }
    wind |= _bit(NAVIGATION_STATE_AUTO_FOLLOW_TARGET)
    wind |= _bit(NAVIGATION_STATE_ORBIT)
    if fw {
        unsupported |= _bit(NAVIGATION_STATE_AUTO_FOLLOW_TARGET)
        unsupported |= _bit(NAVIGATION_STATE_ORBIT)
    }
    let vt = _bit(NAVIGATION_STATE_AUTO_VTOL_TAKEOFF)
    av |= vt
    att |= vt
    lalt |= vt
    if fw { lpos_r |= vt } else { lpos |= vt }
    if rover { unsupported |= vt }
    flags.set_masks(
        [
            av,
            att,
            lalt,
            lpos,
            lpos_r,
            gpos,
            gpos_r,
            mission,
            ob,
            home,
            wind,
            prevent,
            manual,
            0,
            unsupported,
        ]
    )
}

#: `FailsafeBase::modeFromAction`: the nav_state an action flies, or `user_intended_mode`.
pub fn mode_from_action(action: int, user_intended_mode: int) -> int {
    if action == ACTION_FALLBACK_POSCTRL { return NAVIGATION_STATE_POSCTL }
    if action == ACTION_FALLBACK_ALTCTRL { return NAVIGATION_STATE_ALTCTL }
    if action == ACTION_FALLBACK_STAB { return NAVIGATION_STATE_STAB }
    if action == ACTION_HOLD { return NAVIGATION_STATE_AUTO_LOITER }
    if action == ACTION_RTL { return NAVIGATION_STATE_AUTO_RTL }
    if action == ACTION_LAND { return NAVIGATION_STATE_AUTO_LAND }
    if action == ACTION_DESCEND { return NAVIGATION_STATE_DESCEND }
    return user_intended_mode
}

#: `FailsafeBase::modeCanRun`: whether `mode` can run with the current flags.
pub fn mode_can_run(f: FailsafeFlags, mode: int) -> bool {
    let m = 1 << mode
    return (not f.angular_velocity_invalid or f.mode_req_angular_velocity & m == 0) and
        (not f.attitude_invalid or f.mode_req_attitude & m == 0) and
        (not f.local_position_invalid or f.mode_req_local_position & m == 0) and
        (not f.local_position_invalid_relaxed or f.mode_req_local_position_relaxed & m == 0) and
        (not f.global_position_invalid or f.mode_req_global_position & m == 0) and
        (not f.global_position_invalid_relaxed or f.mode_req_global_position_relaxed & m == 0) and
        (not f.local_altitude_invalid or f.mode_req_local_alt & m == 0) and
        (not f.auto_mission_missing or f.mode_req_mission & m == 0) and
        (not f.offboard_control_signal_lost or f.mode_req_offboard_signal & m == 0) and
        (not f.home_position_invalid or f.mode_req_home_position & m == 0) and
        f.mode_req_other & m == 0 and
        f.mode_not_supported & m == 0
}

#: `FailsafeBase::ActionOptions`: an action and how it is cleared, taken over and deferred.
pub class ActionOptions {
    pub var action: int = ACTION_NONE
    pub var clear_condition: int = CLEAR_WHEN_CONDITION_CLEARS
    pub var cause: int = CAUSE_GENERIC
    pub var takeover: int = TAKEOVER_AUTO
    pub var can_be_deferred: bool = true
    pub var clear_during_delay: bool = false
    pub var state_failure: bool = false
    pub var activated: bool = false
    pub var id: str = ""

    pub fn init(self, action: int = ACTION_NONE) { self.action = action }

    pub fn allow_takeover(self, allow: int = TAKEOVER_AUTO) -> ActionOptions {
        self.takeover = allow
        return self
    }

    pub fn clear_on(self, condition: int) -> ActionOptions {
        self.clear_condition = condition
        return self
    }

    pub fn caused_by(self, cause: int) -> ActionOptions {
        self.cause = cause
        return self
    }

    pub fn cannot_be_deferred(self) -> ActionOptions {
        self.can_be_deferred = false
        return self
    }

    pub fn valid(self) -> bool { return self.id != "" }

    pub fn copy(self) -> ActionOptions {
        let o = ActionOptions(self.action)
        o.clear_condition = self.clear_condition
        o.cause = self.cause
        o.takeover = self.takeover
        o.can_be_deferred = self.can_be_deferred
        o.clear_during_delay = self.clear_during_delay
        o.state_failure = self.state_failure
        o.activated = self.activated
        o.id = self.id
        return o
    }
}

class _Selected {
    pub var action: int = ACTION_NONE
    pub var delayed_action: int = ACTION_NONE
    pub var cause: int = CAUSE_GENERIC
    pub var updated_user_intended_mode: int = 0
    pub var user_takeover: bool = false
    pub var failsafe_deferred: bool = false
    pub var allow_user_takeover: int = TAKEOVER_NEVER
}

const _MAX_NUM_ACTIONS: int = 8
const _S: int = 1000000

fn _seconds_to_us(seconds: float) -> int { return int(round32(round32(seconds) * 1000000.0)) }

#: `FailsafeBase`: the action slots and the selection logic. Subclasses override `check_state_and_mode` and
#: `check_mode_fallback` (and optionally `modify_user_intended_mode`), as PX4's `Failsafe` does.
pub class FailsafeBase {
    pub var params: dict[str, float]
    var actions: list[ActionOptions]
    var last_update: int = 0
    var last_armed: bool = false
    var last_user_intended_mode: int = 0
    var last_flags: FailsafeFlags
    var selected: int = ACTION_NONE
    var takeover_active: bool = false
    var takeover_level: int = TAKEOVER_ALWAYS
    var pending_notification_cause: int = _CAUSE_COUNT
    var defer_enabled: bool = false
    var defer_timeout: int = 0
    var defer_started: int = 0
    var current_start_delay: int = 0
    var current_delay: int = 0
    var step_events: list[str]
    var step_messages: list[str]
    var history: list[str]

    pub fn init(self, params: dict[str, float]? = null) {
        self.params = _DEFAULTS.copy()
        if params is not null {
            for (k, v) in params.items() { self._set(k, v) }
        }
        self.actions = []
        for _ in 0.._MAX_NUM_ACTIONS { self.actions.push(ActionOptions()) }
        self.last_flags = FailsafeFlags()
        self.step_events = []
        self.step_messages = []
        self.history = []
        self.current_start_delay = _seconds_to_us(self.param_float("COM_FAIL_ACT_T"))
    }

    fn _set(self, name: str, value: float) -> void {
        if not name in self.params { throw KeyError(f"not a failsafe parameter: {name}") }
        self.params[name] = value
    }

    #: Change parameters (PX4's `updateParams`, which also resets the Hold start delay).
    pub fn set_params(self, values: dict[str, float]) -> void {
        for (k, v) in values.items() { self._set(k, v) }
        self.current_start_delay = _seconds_to_us(self.param_float("COM_FAIL_ACT_T"))
    }

    pub fn param_int(self, name: str) -> int { return int(self.params[name]) }

    pub fn param_float(self, name: str) -> float { return round32(self.params[name]) }

    #: `FailsafeBase::update`: returns the user intended mode, changed by a stick takeover or by
    #: `modify_user_intended_mode`. Commander feeds it back as the next `state.user_intended_mode`.
    pub fn update_intention(
        self,
        time_us: int,
        state: FailsafeState,
        user_intended_mode_updated: bool,
        rc_sticks_takeover_request: bool,
        flags: FailsafeFlags
    ) -> int {
        self.step_events = []
        self.step_messages = []
        if self.last_update == 0 { self.last_update = time_us }
        if self.last_armed != state.armed {
            self._remove_actions(CLEAR_ON_DISARM)
            self._remove_actions(CLEAR_ON_MODE_CHANGE_OR_DISARM)
            self.takeover_active = false
        }
        let mode_updated = user_intended_mode_updated or
            self.last_user_intended_mode != state.user_intended_mode
        if mode_updated or self.takeover_active {
            self._remove_actions(CLEAR_ON_MODE_CHANGE_OR_DISARM)
        }
        if self.defer_enabled and
            self.defer_started != 0 and
            self.defer_timeout > 0 and
            time_us > self.defer_started + self.defer_timeout {
            self.defer_enabled = false
        }
        if self.defer_started == 0 { self._update_delay(time_us - self.last_update) }
        self.check_state_and_mode(time_us, state, flags)
        self._remove_non_activated_actions()
        self._clear_delay_if_needed(flags)
        let sel = self._get_selected_action(state, flags, mode_updated, rc_sticks_takeover_request)
        self._update_start_delay(time_us - self.last_update, sel.delayed_action != ACTION_NONE)
        if sel.failsafe_deferred {
            if self.defer_started == 0 { self.defer_started = time_us }
        } else {
            self.defer_started = 0
        }
        if sel.action > self.selected {
            self._notify_user(sel.action, sel.delayed_action, sel.cause)
        } elif self.pending_notification_cause != _CAUSE_COUNT and
            state.armed and
            sel.action != ACTION_TERMINATE {
            self._notify_user(ACTION_WARN, ACTION_NONE, self.pending_notification_cause)
        }
        self.pending_notification_cause = _CAUSE_COUNT
        self.last_user_intended_mode = self.modify_user_intended_mode(
            self.selected,
            sel.action,
            sel.updated_user_intended_mode
        )
        self.takeover_active = sel.user_takeover
        self.takeover_level = sel.allow_user_takeover
        self.selected = sel.action
        self.last_update = time_us
        self.last_flags = flags.copy()
        self.last_armed = state.armed
        return self.last_user_intended_mode
    }

    #: The flags of the previous update, for edge detection in `check_state_and_mode`.
    pub fn last_status_flags(self) -> FailsafeFlags { return self.last_flags }

    pub fn check_state_and_mode(
        self,
        time_us: int,
        state: FailsafeState,
        flags: FailsafeFlags
    ) -> void {
    }

    pub fn check_mode_fallback(self, flags: FailsafeFlags, user_intended_mode: int) -> int {
        return ACTION_NONE
    }

    pub fn modify_user_intended_mode(
        self,
        previous_action: int,
        current_action: int,
        user_intended_mode: int
    ) -> int {
        return user_intended_mode
    }

    #: `FailsafeBase::checkFailsafe`: registers the condition of `caller_id` and returns `cur_state_failure`.
    pub fn check_failsafe(
        self,
        caller_id: str,
        last_state_failure: bool,
        cur_state_failure: bool,
        options: ActionOptions
    ) -> bool {
        if cur_state_failure {
            var free_idx = -1
            var found_idx = -1
            for i in 0.._MAX_NUM_ACTIONS {
                if not self.actions[i].valid() {
                    free_idx = i
                } elif self.actions[i].id == caller_id {
                    found_idx = i
                    break
                }
            }
            if found_idx != -1 {
                let a = self.actions[found_idx]
                a.state_failure = true
                a.activated = true
                a.action = options.action
            } else {
                if free_idx == -1 {
                    for i in 0.._MAX_NUM_ACTIONS {
                        if options.action > self.actions[i].action { free_idx = i }
                    }
                }
                if free_idx != -1 {
                    let a = options.copy()
                    a.id = caller_id
                    a.state_failure = true
                    a.activated = true
                    if options.takeover == TAKEOVER_AUTO {
                        if self.param_float("COM_FAIL_ACT_T") > round32(0.1) {
                            if options.action != ACTION_WARN and self.current_delay == 0 {
                                self.current_delay = self.current_start_delay
                            }
                            a.takeover = TAKEOVER_ALWAYS
                        } else {
                            a.takeover = TAKEOVER_ALWAYS_MODE_SWITCH_ONLY
                        }
                    }
                    self.actions[free_idx] = a
                    if options.action != ACTION_NONE {
                        self.pending_notification_cause = options.cause
                    }
                    if options.action >= ACTION_HOLD { self.takeover_active = false }
                }
            }
        } elif last_state_failure {
            for i in 0.._MAX_NUM_ACTIONS {
                if self.actions[i].id == caller_id { self._remove_action(self.actions[i]) }
            }
        }
        return cur_state_failure
    }

    fn _remove_action(self, a: ActionOptions) -> void {
        let remove_while_deferring = self.defer_enabled and a.can_be_deferred
        let remove_during_delay = a.clear_during_delay and
            self.current_delay > 0 and
            self.selected <= ACTION_HOLD
        if a.clear_condition == CLEAR_WHEN_CONDITION_CLEARS or
            remove_while_deferring or
            remove_during_delay {
            a.id = ""
        } else {
            a.state_failure = false
        }
    }

    fn _remove_actions(self, condition: int) -> void {
        for a in self.actions {
            if a.valid() and not a.state_failure and a.clear_condition == condition { a.id = "" }
        }
    }

    fn _remove_non_activated_actions(self) -> void {
        for a in self.actions {
            if a.valid() and not a.activated { self._remove_action(a) }
            a.activated = false
        }
    }

    fn _update_delay(self, elapsed_us: int) -> void {
        if self.current_delay < elapsed_us {
            self.current_delay = 0
        } else {
            self.current_delay -= elapsed_us
        }
    }

    fn _update_start_delay(self, dt: int, delay_active: bool) -> void {
        if delay_active {
            if dt < self.current_start_delay {
                self.current_start_delay -= dt
            } else {
                self.current_start_delay = 0
            }
        } else {
            self.current_start_delay += dt // 4
            let configured = _seconds_to_us(self.param_float("COM_FAIL_ACT_T"))
            if self.current_start_delay > configured { self.current_start_delay = configured }
        }
    }

    fn _clear_delay_if_needed(self, flags: FailsafeFlags) -> void {
        if self.selected > ACTION_HOLD or
            not mode_can_run(flags, NAVIGATION_STATE_AUTO_LOITER) or
            self.takeover_active {
            self.current_delay = 0
        }
    }

    fn _get_selected_action(
        self,
        state: FailsafeState,
        flags: FailsafeFlags,
        mode_updated: bool,
        sticks: bool
    ) -> _Selected {
        let r = _Selected()
        r.updated_user_intended_mode = state.user_intended_mode
        if state.user_intended_mode == NAVIGATION_STATE_TERMINATION or
            self.selected == ACTION_TERMINATE {
            r.action = ACTION_TERMINATE
            return r
        }
        if not state.armed { return r }
        var selected = ACTION_NONE
        var allow = TAKEOVER_ALWAYS
        var deferrable = true
        for a in self.actions {
            if not a.valid() or a.action == ACTION_NONE { continue }
            if a.takeover > allow { allow = a.takeover }
            if a.action > selected {
                selected = a.action
                r.cause = a.cause
            }
            if not a.can_be_deferred { deferrable = false }
        }
        if self.defer_enabled and deferrable and selected != ACTION_NONE {
            r.failsafe_deferred = selected > ACTION_WARN
            return r
        }
        let can_be_delayed = selected != ACTION_NONE and
            selected != ACTION_WARN and
            selected != ACTION_DISARM and
            selected != ACTION_TERMINATE and
            selected != ACTION_HOLD
        if self.current_delay > 0 and
            not self.takeover_active and
            allow <= TAKEOVER_ALWAYS_MODE_SWITCH_ONLY and
            can_be_delayed {
            r.delayed_action = selected
            selected = ACTION_HOLD
            allow = TAKEOVER_ALWAYS_MODE_SWITCH_ONLY
        }
        let want_mode_switch = mode_updated and self.selected > ACTION_WARN
        let want = want_mode_switch or sticks
        let takeover_allowed = allow == TAKEOVER_ALWAYS and (self.takeover_active or want) or
            allow == TAKEOVER_ALWAYS_MODE_SWITCH_ONLY and (self.takeover_active or want_mode_switch)
        r.allow_user_takeover = if _action_allows_user_takeover(selected) {
            allow
        } else {
            TAKEOVER_NEVER
        }
        if _action_allows_user_takeover(selected) and takeover_allowed {
            if not self.takeover_active and sticks {
                r.updated_user_intended_mode = NAVIGATION_STATE_POSCTL
            }
            selected = ACTION_WARN
            r.user_takeover = true
            r.delayed_action = ACTION_NONE
            if not self.takeover_active {
                self._event("failsafe_rc_override", [], "Pilot took over using sticks")
            }
            let fallback = self.check_mode_fallback(
                flags,
                mode_from_action(selected, r.updated_user_intended_mode)
            )
            if fallback > selected { selected = fallback }
        }
        var a = selected
        var done = false
        if a == ACTION_FALLBACK_POSCTRL {
            if mode_can_run(flags, NAVIGATION_STATE_POSCTL) {
                done = true
            } else {
                r.cause = CAUSE_GENERIC
                a = ACTION_FALLBACK_ALTCTRL
            }
        }
        if not done and a == ACTION_FALLBACK_ALTCTRL {
            if mode_can_run(flags, NAVIGATION_STATE_ALTCTL) {
                done = true
            } else {
                r.cause = CAUSE_GENERIC
                a = ACTION_FALLBACK_STAB
            }
        }
        if not done and a == ACTION_FALLBACK_STAB {
            if mode_can_run(flags, NAVIGATION_STATE_STAB) {
                done = true
            } else {
                r.cause = CAUSE_GENERIC
                a = ACTION_HOLD
            }
        }
        if not done and a == ACTION_HOLD {
            if mode_can_run(flags, NAVIGATION_STATE_AUTO_LOITER) {
                done = true
            } else {
                r.cause = CAUSE_GENERIC
                a = ACTION_RTL
            }
        }
        if not done and a == ACTION_RTL {
            if mode_can_run(flags, NAVIGATION_STATE_AUTO_RTL) {
                done = true
            } else {
                r.cause = CAUSE_GENERIC
                a = ACTION_LAND
            }
        }
        if not done and a == ACTION_LAND {
            if mode_can_run(flags, NAVIGATION_STATE_AUTO_LAND) {
                done = true
            } else {
                r.cause = CAUSE_GENERIC
                a = ACTION_DESCEND
            }
        }
        if not done and a == ACTION_DESCEND {
            let terminate = self.param_int("COM_POS_FS_ACT") == 1
            if mode_can_run(flags, NAVIGATION_STATE_DESCEND) and not terminate {
                done = true
            } else {
                r.cause = CAUSE_GENERIC
                if flags.mode_not_supported & _bit(NAVIGATION_STATE_DESCEND) != 0 and not terminate {
                    a = ACTION_DISARM
                } else {
                    a = ACTION_TERMINATE
                }
            }
        }
        selected = a
        let mode = r.updated_user_intended_mode
        if mode == NAVIGATION_STATE_AUTO_LAND {
            if (selected == ACTION_RTL or r.delayed_action == ACTION_RTL) and
                mode_can_run(flags, NAVIGATION_STATE_AUTO_LAND) {
                selected = ACTION_WARN
                r.delayed_action = ACTION_NONE
            }
        }
        if mode == NAVIGATION_STATE_AUTO_RTL {
            if (selected == ACTION_RTL or r.delayed_action == ACTION_RTL) and
                mode_can_run(flags, NAVIGATION_STATE_AUTO_RTL) {
                selected = ACTION_WARN
                r.delayed_action = ACTION_NONE
            }
        }
        if mode == NAVIGATION_STATE_AUTO_PRECLAND {
            let rtl_or_land = selected == ACTION_RTL or
                selected == ACTION_LAND or
                r.delayed_action == ACTION_RTL or
                r.delayed_action == ACTION_LAND
            if rtl_or_land and mode_can_run(flags, NAVIGATION_STATE_AUTO_PRECLAND) {
                selected = ACTION_WARN
                r.delayed_action = ACTION_NONE
            }
        }
        r.action = selected
        return r
    }

    fn _event(self, name: str, args: list[int], text: str) -> void {
        var e = name
        for a in args { e = f"{e} {a}" }
        self.step_events.push(e)
        self.step_messages.push(text)
        self.history.push(text)
    }

    fn _notify_user(self, action: int, delayed_action: int, cause: int) -> void {
        let delay_s = (self.current_delay + 500000) // _S
        if action == ACTION_HOLD and delayed_action != ACTION_NONE {
            let what = _ACTION_EVENT[delayed_action]
            if cause == CAUSE_GENERIC {
                self._event(
                    "commander_failsafe_enter_generic_hold",
                    [delayed_action, delay_s],
                    f"Failsafe activated: switching to {what} in {delay_s} seconds"
                )
            } else {
                self._event(
                    "commander_failsafe_enter_hold",
                    [delayed_action, delay_s, cause],
                    f"{_CAUSE_EVENT[cause]}: switching to {what} in {delay_s} seconds"
                )
            }
            return
        }
        let what = _ACTION_EVENT[action]
        if cause == CAUSE_GENERIC {
            if action == ACTION_WARN {
                self._event("commander_failsafe_enter_generic_warn", [], "Failsafe warning:")
            } elif action == ACTION_DESCEND or
                action == ACTION_FALLBACK_ALTCTRL or
                action == ACTION_FALLBACK_STAB {
                self._event(
                    "commander_failsafe_enter_autopilot_disengaged",
                    [action],
                    f"Failsafe activated: Autopilot disengaged, switching to {what}"
                )
            } else {
                self._event(
                    "commander_failsafe_enter_generic",
                    [action],
                    f"Failsafe activated: switching to {what}"
                )
            }
        } elif action == ACTION_WARN {
            if cause == CAUSE_BATTERY_LOW {
                self._event(
                    "commander_failsafe_enter_low_bat",
                    [],
                    "Low battery level, return advised"
                )
            } elif cause == CAUSE_BATTERY_CRITICAL {
                self._event(
                    "commander_failsafe_enter_crit_bat_warn",
                    [],
                    "Critical battery level, land now"
                )
            } elif cause == CAUSE_BATTERY_EMERGENCY {
                self._event(
                    "commander_failsafe_enter_crit_low_bat_warn",
                    [],
                    "Emergency battery level, land immediately"
                )
            } elif cause == CAUSE_REMAINING_FLIGHT_TIME_LOW {
                self._event(
                    "commander_failsafe_enter_low_flight_time_warn",
                    [],
                    "Low remaining flight time, return advised"
                )
            } else {
                self._event(
                    "commander_failsafe_enter_warn",
                    [cause],
                    f"Failsafe warning: {_CAUSE_EVENT[cause]}"
                )
            }
        } else {
            self._event(
                "commander_failsafe_enter",
                [action, cause],
                f"{_CAUSE_EVENT[cause]}: switching to {what}"
            )
        }
    }

    #: `FailsafeBase::deferFailsafes`: `timeout_s` 0 uses the 30 s default, negative never times out.
    #: Returns false (and changes nothing) when enabling while a failsafe beyond Warn is active.
    pub fn defer_failsafes(self, enabled: bool, timeout_s: int) -> bool {
        if enabled and self.selected > ACTION_WARN { return false }
        if not enabled and self.defer_enabled and self.defer_started == 0 { self.current_delay = 0 }
        if timeout_s == 0 {
            self.defer_timeout = DEFAULT_DEFER_TIMEOUT_US
        } elif timeout_s < 0 {
            self.defer_timeout = 0
        } else {
            self.defer_timeout = timeout_s * _S
        }
        self.defer_enabled = enabled
        return true
    }

    pub fn get_defer_failsafes(self) -> bool { return self.defer_enabled }

    pub fn failsafe_deferred(self) -> bool { return self.defer_started != 0 }

    pub fn selected_action(self) -> int { return self.selected }

    pub fn in_failsafe(self) -> bool {
        return self.selected != ACTION_NONE and self.selected != ACTION_WARN
    }

    pub fn user_takeover_active(self) -> bool { return self.takeover_active }

    #: How the user could take over the action of the last update (`TAKEOVER_*`): the most restrictive
    #: level of the active actions, mode switch only during the Hold delay, and `TAKEOVER_NEVER` when the
    #: action is not Hold, Return, Land or Descend (nothing to take over, disarmed, terminated or deferred).
    pub fn user_takeover_allowed(self) -> int { return self.takeover_level }

    #: The user intended mode returned by the last update.
    pub fn user_intended_mode(self) -> int { return self.last_user_intended_mode }

    #: The nav_state Commander flies: the action's mode, or termination.
    pub fn nav_state(self) -> int {
        if self.selected == ACTION_TERMINATE { return NAVIGATION_STATE_TERMINATION }
        return mode_from_action(self.selected, self.last_user_intended_mode)
    }

    #: The events of the last update as `name arg...` (the MAVLink custom mode argument left out).
    pub fn events(self) -> list[str] { return self.step_events }

    #: The user messages of the last update, PX4's event texts.
    pub fn messages(self) -> list[str] { return self.step_messages }

    #: Every user message since construction.
    pub fn all_messages(self) -> list[str] { return self.history }
}

fn _action_allows_user_takeover(action: int) -> bool {
    return action == ACTION_HOLD or
        action == ACTION_RTL or
        action == ACTION_LAND or
        action == ACTION_DESCEND
}

fn _manual_control_fallback_action(action: int) -> bool {
    return action == ACTION_FALLBACK_POSCTRL or
        action == ACTION_FALLBACK_ALTCTRL or
        action == ACTION_FALLBACK_STAB
}

#: `Failsafe::fromNavDllOrRclActParam`.
pub fn from_nav_dll_or_rcl_act_param(value: int) -> ActionOptions {
    let o = ActionOptions()
    if value == 1 {
        o.action = ACTION_HOLD
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 2 {
        o.action = ACTION_RTL
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 3 {
        o.action = ACTION_LAND
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 5 {
        o.takeover = TAKEOVER_NEVER
        o.action = ACTION_TERMINATE
        o.clear_condition = CLEAR_NEVER
    } elif value == 6 {
        o.takeover = TAKEOVER_NEVER
        o.action = ACTION_DISARM
    }
    return o
}

fn _from_gf_act_param(value: int) -> ActionOptions {
    let o = ActionOptions(ACTION_WARN)
    if value == 0 {
        o.action = ACTION_NONE
    } elif value == 2 {
        o.takeover = TAKEOVER_ALWAYS_MODE_SWITCH_ONLY
        o.action = ACTION_HOLD
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 3 {
        o.action = ACTION_RTL
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 4 {
        o.takeover = TAKEOVER_NEVER
        o.action = ACTION_TERMINATE
        o.clear_condition = CLEAR_NEVER
    } elif value == 5 {
        o.action = ACTION_LAND
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    }
    return o
}

fn _from_actuator_failure_act_param(value: int) -> ActionOptions {
    let o = ActionOptions(ACTION_WARN)
    if value == 1 {
        o.action = ACTION_HOLD
    } elif value == 2 {
        o.action = ACTION_LAND
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 3 {
        o.action = ACTION_RTL
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 4 {
        o.action = ACTION_TERMINATE
        o.clear_condition = CLEAR_NEVER
    }
    return o
}

fn _from_battery_warning_act_param(value: int, warning: int) -> ActionOptions {
    let o = ActionOptions()
    if warning == BATTERY_WARNING_LOW {
        o.action = ACTION_WARN
        o.cause = CAUSE_BATTERY_LOW
    } elif warning == BATTERY_WARNING_CRITICAL {
        o.action = ACTION_WARN
        o.cause = CAUSE_BATTERY_CRITICAL
        if value == 1 or value == 3 or value == 4 or value == 5 or value == 6 {
            o.action = ACTION_RTL
        } elif value == 2 {
            o.action = ACTION_LAND
        }
    } elif warning == BATTERY_WARNING_EMERGENCY {
        o.action = ACTION_WARN
        o.cause = CAUSE_BATTERY_EMERGENCY
        if value == 1 {
            o.action = ACTION_RTL
        } elif value == 2 or value == 3 or value == 5 {
            o.action = ACTION_LAND
        } elif value == 4 or value == 6 {
            o.action = ACTION_TERMINATE
        }
    } elif warning == _BATTERY_WARNING_DISTANCE_AWARE_RETURN {
        o.action = ACTION_WARN
        o.cause = CAUSE_REMAINING_FLIGHT_TIME_LOW
        if value == 1 or value == 3 or value == 4 {
            o.action = ACTION_RTL
            o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
        }
    }
    return o
}

fn _from_quadchute_act_param(value: int) -> ActionOptions {
    let o = ActionOptions(ACTION_WARN)
    if value == 0 {
        o.action = ACTION_RTL
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 1 {
        o.action = ACTION_LAND
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 2 {
        o.action = ACTION_HOLD
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    }
    return o
}

fn _from_offboard_loss_act_param(value: int, user_intended_mode: int) -> (int, int) {
    if value == 1 { return (ACTION_FALLBACK_ALTCTRL, NAVIGATION_STATE_ALTCTL) }
    if value == 2 { return (ACTION_FALLBACK_STAB, NAVIGATION_STATE_STAB) }
    if value == 3 { return (ACTION_RTL, NAVIGATION_STATE_AUTO_RTL) }
    if value == 4 { return (ACTION_LAND, NAVIGATION_STATE_AUTO_LAND) }
    if value == 5 { return (ACTION_HOLD, NAVIGATION_STATE_AUTO_LOITER) }
    if value == 6 { return (ACTION_TERMINATE, NAVIGATION_STATE_TERMINATION) }
    if value == 7 { return (ACTION_DISARM, user_intended_mode) }
    return (ACTION_FALLBACK_POSCTRL, NAVIGATION_STATE_POSCTL)
}

fn _from_high_wind_limit_act_param(value: int) -> ActionOptions {
    let o = ActionOptions(ACTION_WARN)
    if value == 0 {
        o.action = ACTION_NONE
    } elif value == 2 {
        o.takeover = TAKEOVER_ALWAYS_MODE_SWITCH_ONLY
        o.action = ACTION_HOLD
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 3 {
        o.action = ACTION_RTL
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 4 {
        o.takeover = TAKEOVER_NEVER
        o.action = ACTION_TERMINATE
        o.clear_condition = CLEAR_NEVER
    } elif value == 5 {
        o.action = ACTION_LAND
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    }
    return o
}

fn _from_pos_low_act_param(value: int) -> ActionOptions {
    let o = ActionOptions(ACTION_WARN)
    o.takeover = TAKEOVER_ALWAYS_MODE_SWITCH_ONLY
    if value == 0 {
        o.action = ACTION_NONE
    } elif value == 2 {
        o.action = ACTION_HOLD
    } elif value == 3 {
        o.action = ACTION_RTL
    } elif value == 4 {
        o.takeover = TAKEOVER_NEVER
        o.action = ACTION_TERMINATE
        o.clear_condition = CLEAR_NEVER
    } elif value == 5 {
        o.action = ACTION_LAND
    }
    return o
}

fn _from_gnss_loss_act_param(value: int) -> ActionOptions {
    let o = ActionOptions(ACTION_WARN)
    if value == 1 or value == 2 {
        o.action = if value == 1 { ACTION_RTL } else { ACTION_LAND }
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
        o.clear_during_delay = true
    } elif value == 3 {
        o.takeover = TAKEOVER_NEVER
        o.action = ACTION_TERMINATE
        o.clear_condition = CLEAR_NEVER
    }
    return o
}

fn _from_parachute_or_traffic_act_param(value: int) -> ActionOptions {
    let o = ActionOptions()
    if value == 1 or value == 2 {
        o.action = ACTION_WARN
    } elif value == 3 {
        o.action = ACTION_RTL
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 4 {
        o.action = ACTION_LAND
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    }
    return o
}

fn _from_odid_fail_act_param(value: int) -> ActionOptions {
    let o = ActionOptions()
    if value == 3 {
        o.action = ACTION_RTL
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 4 {
        o.action = ACTION_LAND
        o.clear_condition = CLEAR_ON_MODE_CHANGE_OR_DISARM
    } elif value == 5 {
        o.takeover = TAKEOVER_NEVER
        o.action = ACTION_TERMINATE
        o.clear_condition = CLEAR_NEVER
    }
    return o
}

fn _is_failsafe_ignored(mode: int, mask: int) -> bool {
    if mode == NAVIGATION_STATE_AUTO_MISSION { return mask & 1 != 0 }
    if mode == NAVIGATION_STATE_AUTO_LOITER or
        mode == NAVIGATION_STATE_AUTO_TAKEOFF or
        mode == NAVIGATION_STATE_AUTO_VTOL_TAKEOFF or
        mode == NAVIGATION_STATE_AUTO_LAND or
        mode == NAVIGATION_STATE_AUTO_RTL or
        mode == NAVIGATION_STATE_DESCEND or
        mode == NAVIGATION_STATE_AUTO_FOLLOW_TARGET or
        mode == NAVIGATION_STATE_AUTO_PRECLAND or
        mode == NAVIGATION_STATE_ORBIT or
        mode == NAVIGATION_STATE_GUIDED_COURSE {
        return mask & 2 != 0
    }
    if mode == NAVIGATION_STATE_OFFBOARD { return mask & 4 != 0 }
    if mode >= NAVIGATION_STATE_EXTERNAL1 and mode <= NAVIGATION_STATE_EXTERNAL8 {
        return mask & 8 != 0
    }
    if mode == NAVIGATION_STATE_ALTITUDE_CRUISE { return mask & 16 != 0 }
    return false
}

#: PX4's commander failsafe state machine (`Failsafe`) with its parameters by PX4 name (unset names keep PX4
#: main's defaults; `failsafe_sitl_defaults()` gives the x500 SITL set).
#:
#: ```
#: let fs = Failsafe(failsafe_sitl_defaults())
#: let flags = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
#: let state = FailsafeState(armed: true)
#: flags.gcs_connection_lost = true
#: fs.update(5000000, state, NAVIGATION_STATE_POSCTL, flags)   # NAVIGATION_STATE_AUTO_LOITER: Hold, then Return
#: ```
pub class Failsafe extends FailsafeBase {
    var last_mode_fallback: bool = false
    var last_battery_low: bool = false
    var last_battery_critical: bool = false
    var last_battery_emergency: bool = false
    var last_fd_esc_arming: bool = false
    var last_fd_motor_stuck: bool = false
    var last_battery_unhealthy_spoolup: bool = false
    var armed_time: int = 0
    var was_armed: bool = false
    var manual_control_lost_at_arming: bool = false
    var battery_warning_at_arming: int = 0

    pub fn init(self, params: dict[str, float]? = null) { super(params) }

    #: One Commander cycle as PX4's standalone failsafe build runs it: `defer_failsafes(defer_all, 0)`, then
    #: `update_intention` with `user_intended_nav_state` (written into `state`). Returns the nav_state to fly,
    #: termination for Terminate; on Disarm the caller disarms. The next call must pass `user_intended_mode()`
    #: (or a new user choice with `mode_change_requested`), as Commander does: the state machine changes the
    #: intention (sticks take over to Position mode, Orbit becomes Loiter) and a stale one reads as a mode switch.
    pub fn update(
        self,
        now_us: int,
        state: FailsafeState,
        user_intended_nav_state: int,
        flags: FailsafeFlags,
        defer_all: bool = false,
        mode_change_requested: bool = false,
        sticks_takeover: bool = false
    ) -> int {
        state.user_intended_mode = user_intended_nav_state
        self.defer_failsafes(defer_all, 0)
        self.update_intention(now_us, state, mode_change_requested, sticks_takeover, flags)
        return self.nav_state()
    }

    pub fn check_state_and_mode(
        self,
        time_us: int,
        state: FailsafeState,
        flags: FailsafeFlags
    ) -> void {
        let last = self.last_status_flags()
        let mode = state.user_intended_mode
        self._update_arming_state(time_us, state.armed, flags)
        let in_forward_flight = state.vehicle_type == VEHICLE_TYPE_FIXED_WING or
            state.vtol_in_transition_mode
        let ignore_link_loss_vtol = mode == NAVIGATION_STATE_AUTO_VTOL_TAKEOFF and
            in_forward_flight and
            not state.mission_finished
        if not flags.manual_control_signal_lost { self.manual_control_lost_at_arming = false }
        let rc_loss_ignored = _is_failsafe_ignored(mode, self.param_int("COM_RCL_EXCEPT")) or
            ignore_link_loss_vtol or
            self.manual_control_lost_at_arming
        if self.param_int("COM_RC_IN_MODE") != 4 and not rc_loss_ignored {
            self.check_failsafe(
                "manual_control_signal_lost",
                last.manual_control_signal_lost,
                flags.manual_control_signal_lost,
                from_nav_dll_or_rcl_act_param(self.param_int("NAV_RCL_ACT")).caused_by(
                    CAUSE_MANUAL_CONTROL_LOSS
                )
            )
        }
        let dll_loss_ignored_land = mode == NAVIGATION_STATE_AUTO_LAND or
            mode == NAVIGATION_STATE_AUTO_PRECLAND
        let dll_loss_ignored = _is_failsafe_ignored(mode, self.param_int("COM_DLL_EXCEPT")) or
            ignore_link_loss_vtol or
            dll_loss_ignored_land or
            not state.armed
        if self.param_int("NAV_DLL_ACT") != 0 and not dll_loss_ignored {
            self.check_failsafe(
                "gcs_connection_lost",
                last.gcs_connection_lost,
                flags.gcs_connection_lost,
                from_nav_dll_or_rcl_act_param(self.param_int("NAV_DLL_ACT")).caused_by(
                    CAUSE_GCS_CONNECTION_LOSS
                )
            )
        }
        if mode == NAVIGATION_STATE_AUTO_MISSION or
            mode == NAVIGATION_STATE_AUTO_LOITER or
            mode == NAVIGATION_STATE_AUTO_TAKEOFF or
            mode == NAVIGATION_STATE_AUTO_VTOL_TAKEOFF {
            self.check_failsafe(
                "vtol_fixed_wing_system_failure",
                last.vtol_fixed_wing_system_failure,
                flags.vtol_fixed_wing_system_failure,
                _from_quadchute_act_param(self.param_int("COM_QC_ACT"))
            )
        }
        if mode == NAVIGATION_STATE_AUTO_MISSION {
            self.check_failsafe(
                "mission_failure",
                last.mission_failure,
                flags.mission_failure,
                ActionOptions(ACTION_RTL)
            )
        }
        self.check_failsafe(
            "wind_limit_exceeded",
            last.wind_limit_exceeded,
            flags.wind_limit_exceeded,
            _from_high_wind_limit_act_param(self.param_int("COM_WIND_MAX_ACT")).cannot_be_deferred()
        )
        self.check_failsafe(
            "flight_time_limit_exceeded",
            last.flight_time_limit_exceeded,
            flags.flight_time_limit_exceeded,
            ActionOptions(ACTION_RTL).cannot_be_deferred()
        )
        if mode == NAVIGATION_STATE_AUTO_MISSION or mode == NAVIGATION_STATE_AUTO_LOITER {
            self.check_failsafe(
                "position_accuracy_low",
                last.position_accuracy_low,
                flags.position_accuracy_low,
                _from_pos_low_act_param(self.param_int("COM_POS_LOW_ACT"))
            )
        }
        let nav_action = if mode == NAVIGATION_STATE_AUTO_TAKEOFF or mode == NAVIGATION_STATE_AUTO_RTL {
            ACTION_LAND
        } else {
            ACTION_HOLD
        }
        self.check_failsafe(
            "navigator_failure",
            last.navigator_failure,
            flags.navigator_failure,
            ActionOptions(nav_action).clear_on(CLEAR_ON_MODE_CHANGE_OR_DISARM)
        )
        self.check_failsafe(
            "geofence_breached",
            last.geofence_breached,
            flags.geofence_breached,
            _from_gf_act_param(self.param_int("GF_ACTION")).cannot_be_deferred()
        )
        let spoolup = _seconds_to_us(self.param_float("COM_SPOOLUP_TIME"))
        let in_spoolup = self.armed_time != 0 and time_us < self.armed_time + spoolup
        let battery_unhealthy_action = if in_spoolup {
            ActionOptions(ACTION_DISARM).cannot_be_deferred()
        } else {
            ActionOptions(ACTION_WARN)
        }
        self.check_failsafe(
            "battery_unhealthy",
            last.battery_unhealthy,
            flags.battery_unhealthy,
            battery_unhealthy_action
        )
        self.check_failsafe(
            "parachute_unhealthy",
            last.parachute_unhealthy,
            flags.parachute_unhealthy,
            _from_parachute_or_traffic_act_param(self.param_int("COM_PARACHUTE"))
        )
        self.check_failsafe(
            "traffic_avoidance_unhealthy",
            last.traffic_avoidance_unhealthy,
            flags.traffic_avoidance_unhealthy,
            _from_parachute_or_traffic_act_param(self.param_int("COM_TRAFF_AVOID"))
        )
        let odid = self.param_int("COM_ARM_ODID")
        if state.armed and odid >= 3 {
            self.check_failsafe(
                "remote_id_unhealthy",
                last.remote_id_unhealthy,
                flags.remote_id_unhealthy,
                _from_odid_fail_act_param(odid)
            )
        }
        let low_battery_action = if flags.battery_warning > self.battery_warning_at_arming {
            self.param_int("COM_LOW_BAT_ACT")
        } else {
            0
        }
        let bw = flags.battery_warning
        if bw == BATTERY_WARNING_LOW {
            self.last_battery_low = self.check_failsafe(
                "battery_warning_low",
                self.last_battery_low,
                true,
                _from_battery_warning_act_param(
                    low_battery_action,
                    BATTERY_WARNING_LOW
                )
            )
        } elif bw == BATTERY_WARNING_CRITICAL {
            self.last_battery_critical = self.check_failsafe(
                "battery_warning_critical",
                self.last_battery_critical,
                true,
                _from_battery_warning_act_param(
                    low_battery_action,
                    BATTERY_WARNING_CRITICAL
                )
            )
        } elif bw == BATTERY_WARNING_EMERGENCY {
            self.last_battery_emergency = self.check_failsafe(
                "battery_warning_emergency",
                self.last_battery_emergency,
                true,
                _from_battery_warning_act_param(
                    low_battery_action,
                    BATTERY_WARNING_EMERGENCY
                )
            )
        }
        self.check_failsafe(
            "battery_low_remaining_time",
            last.battery_low_remaining_time,
            flags.battery_low_remaining_time,
            _from_battery_warning_act_param(
                self.param_int("COM_LOW_BAT_ACT"),
                _BATTERY_WARNING_DISTANCE_AWARE_RETURN
            )
        )
        if in_spoolup {
            self.last_fd_esc_arming = self.check_failsafe(
                "fd_esc_arming",
                self.last_fd_esc_arming,
                flags.fd_esc_arming_failure,
                ActionOptions(ACTION_DISARM).cannot_be_deferred()
            )
            self.last_fd_motor_stuck = self.check_failsafe(
                "fd_motor_stuck",
                self.last_fd_motor_stuck,
                flags.fd_motor_stuck_failure,
                ActionOptions(ACTION_DISARM).cannot_be_deferred()
            )
            self.last_battery_unhealthy_spoolup = self.check_failsafe(
                "battery_unhealthy_spoolup",
                self.last_battery_unhealthy_spoolup,
                flags.battery_unhealthy,
                ActionOptions(ACTION_DISARM).cannot_be_deferred()
            )
        }
        var fd_action = ActionOptions(ACTION_WARN)
        if self.armed_time != 0 and time_us < self.armed_time + spoolup + 3 * _S {
            fd_action = ActionOptions(ACTION_DISARM).cannot_be_deferred()
        } elif self.param_int("CBRK_FLIGHTTERM") != _CBRK_FLIGHTTERM_KEY {
            fd_action = ActionOptions(ACTION_TERMINATE).cannot_be_deferred()
        }
        self.check_failsafe(
            "fd_critical_failure",
            last.fd_critical_failure,
            flags.fd_critical_failure,
            fd_action
        )
        self.check_failsafe("fd_alt_loss", last.fd_alt_loss, flags.fd_alt_loss, fd_action)
        self.check_failsafe(
            "fd_imbalanced_prop",
            last.fd_imbalanced_prop,
            flags.fd_imbalanced_prop,
            ActionOptions(ACTION_WARN)
        )
        self.check_failsafe(
            "fd_motor_failure",
            last.fd_motor_failure,
            flags.fd_motor_failure,
            _from_actuator_failure_act_param(self.param_int("COM_ACT_FAIL_ACT"))
        )
        self.check_failsafe(
            "gnss_lost",
            last.gnss_lost,
            flags.gnss_lost,
            _from_gnss_loss_act_param(self.param_int("COM_GNSSLOSS_ACT"))
        )
        let fallback_mode = if state.fw_mission_takeoff {
            NAVIGATION_STATE_AUTO_TAKEOFF
        } else {
            mode
        }
        let fallback = self.check_mode_fallback(flags, fallback_mode)
        self.last_mode_fallback = self.check_failsafe(
            "mode_fallback",
            self.last_mode_fallback,
            fallback != ACTION_NONE,
            ActionOptions(fallback).allow_takeover(TAKEOVER_ALWAYS).cannot_be_deferred()
        )
    }

    fn _update_arming_state(self, time_us: int, armed: bool, flags: FailsafeFlags) -> void {
        if not self.was_armed and armed {
            self.armed_time = time_us
            self.manual_control_lost_at_arming = flags.manual_control_signal_lost
            self.battery_warning_at_arming = flags.battery_warning
        } elif not armed {
            self.manual_control_lost_at_arming = flags.manual_control_signal_lost
            self.armed_time = 0
        }
        self.was_armed = armed
    }

    pub fn check_mode_fallback(self, flags: FailsafeFlags, user_intended_mode: int) -> int {
        var action = ACTION_NONE
        var mode = user_intended_mode
        if flags.offboard_control_signal_lost and flags.mode_req_offboard_signal & 1 << mode != 0 {
            let r = _from_offboard_loss_act_param(self.param_int("COM_OBL_RC_ACT"), mode)
            action = r[0]
            mode = r[1]
            if action == ACTION_DISARM { return action }
        }
        if (mode == NAVIGATION_STATE_POSCTL or mode == NAVIGATION_STATE_POSITION_SLOW) and
            not mode_can_run(flags, mode) {
            action = ACTION_FALLBACK_ALTCTRL
            mode = NAVIGATION_STATE_ALTCTL
        }
        if mode == NAVIGATION_STATE_ALTCTL and not mode_can_run(flags, mode) {
            action = ACTION_FALLBACK_STAB
            mode = NAVIGATION_STATE_STAB
        }
        if flags.manual_control_signal_lost and _manual_control_fallback_action(action) {
            let rcl = from_nav_dll_or_rcl_act_param(self.param_int("NAV_RCL_ACT")).action
            action = if rcl == ACTION_NONE { ACTION_HOLD } else { rcl }
        }
        if not mode_can_run(flags, mode) { action = ACTION_RTL }
        return action
    }

    pub fn modify_user_intended_mode(
        self,
        previous_action: int,
        current_action: int,
        user_intended_mode: int
    ) -> int {
        if previous_action <= ACTION_WARN and
            current_action > ACTION_WARN and
            user_intended_mode == NAVIGATION_STATE_ORBIT {
            return NAVIGATION_STATE_AUTO_LOITER
        }
        return user_intended_mode
    }
}
