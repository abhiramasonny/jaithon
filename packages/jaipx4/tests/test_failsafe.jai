#: PX4's commander failsafe state machine: a tape recorded from PX4's own failsafe.cpp and framework.cpp
#: (`harness/failsafe/fsref`: scripted scenarios, then 40 random ones), and the scenarios of PX4's failsafe_test.cpp.
from std.test import assert_eq, assert_true, assert_false
from jaipx4.failsafe_equiv import replay_tape
from jaipx4.failsafe import Failsafe, FailsafeBase, FailsafeFlags, FailsafeState, ActionOptions, mode_from_action, failsafe_sitl_defaults
from jaipx4.failsafe import ACTION_NONE, ACTION_WARN, ACTION_FALLBACK_POSCTRL, ACTION_HOLD, ACTION_RTL, ACTION_LAND, ACTION_DESCEND
from jaipx4.failsafe import ACTION_DISARM, ACTION_TERMINATE, CLEAR_ON_MODE_CHANGE_OR_DISARM, CAUSE_REMAINING_FLIGHT_TIME_LOW
from jaipx4.failsafe import TAKEOVER_ALWAYS, TAKEOVER_NEVER, TAKEOVER_ALWAYS_MODE_SWITCH_ONLY, VEHICLE_TYPE_ROTARY_WING, VEHICLE_TYPE_FIXED_WING
from jaipx4.failsafe import VEHICLE_TYPE_ROVER, BATTERY_WARNING_NONE, BATTERY_WARNING_CRITICAL, BATTERY_WARNING_EMERGENCY
from jaipx4.failsafe import NAVIGATION_STATE_MANUAL, NAVIGATION_STATE_ALTCTL, NAVIGATION_STATE_POSCTL, NAVIGATION_STATE_AUTO_MISSION
from jaipx4.failsafe import NAVIGATION_STATE_AUTO_LOITER, NAVIGATION_STATE_AUTO_RTL, NAVIGATION_STATE_DESCEND, NAVIGATION_STATE_TERMINATION
from jaipx4.failsafe import NAVIGATION_STATE_OFFBOARD, NAVIGATION_STATE_STAB, NAVIGATION_STATE_AUTO_FOLLOW_TARGET, NAVIGATION_STATE_ORBIT

const S: int = 1000000
const MS: int = 1000
const T0: int = 3847124342

fn test_tape_matches_px4() -> void {
    let r = replay_tape("packages/jaipx4/tests/fixtures/failsafe_tape.txt")
    assert_eq(r.mismatches, [])
    assert_eq(r.steps, 1062)
    assert_true(r.events > 200)
}

class FailsafeTester extends Failsafe {
    var last_state_test: bool = false

    pub fn init(self, params: dict[str, float]? = null) { super(params) }

    pub fn check_state_and_mode(
        self,
        time_us: int,
        state: FailsafeState,
        flags: FailsafeFlags
    ) -> void {
        let last = self.last_status_flags()
        self.check_failsafe(
            "manual_control_signal_lost",
            last.manual_control_signal_lost,
            flags.manual_control_signal_lost,
            ActionOptions(ACTION_RTL).clear_on(CLEAR_ON_MODE_CHANGE_OR_DISARM)
        )
        self.check_failsafe(
            "gcs_connection_lost",
            last.gcs_connection_lost,
            flags.gcs_connection_lost,
            ActionOptions(ACTION_DESCEND)
        )
        if state.user_intended_mode == NAVIGATION_STATE_AUTO_MISSION {
            self.check_failsafe(
                "mission_failure",
                last.mission_failure,
                flags.mission_failure,
                ActionOptions(ACTION_DESCEND)
            )
        }
        self.check_failsafe(
            "wind_limit_exceeded",
            last.wind_limit_exceeded,
            flags.wind_limit_exceeded,
            ActionOptions(ACTION_RTL).allow_takeover(TAKEOVER_NEVER)
        )
        self.check_failsafe(
            "battery_low_remaining_time",
            last.battery_low_remaining_time,
            flags.battery_low_remaining_time,
            ActionOptions(ACTION_RTL).caused_by(CAUSE_REMAINING_FLIGHT_TIME_LOW)
        )
        self.check_failsafe(
            "offboard_control_signal_lost",
            last.offboard_control_signal_lost,
            flags.offboard_control_signal_lost,
            ActionOptions(ACTION_HOLD)
        )
        self.check_failsafe(
            "navigator_failure",
            last.navigator_failure,
            flags.navigator_failure,
            ActionOptions(ACTION_WARN)
        )
        self.check_failsafe(
            "fd_imbalanced_prop",
            last.fd_imbalanced_prop,
            flags.fd_imbalanced_prop,
            ActionOptions(ACTION_NONE).allow_takeover(TAKEOVER_ALWAYS_MODE_SWITCH_ONLY)
        )
        self.last_state_test = self.check_failsafe(
            "test",
            self.last_state_test,
            flags.fd_motor_failure and flags.fd_critical_failure,
            ActionOptions(ACTION_TERMINATE).cannot_be_deferred()
        )
    }

    pub fn check_mode_fallback(self, flags: FailsafeFlags, user_intended_mode: int) -> int {
        return ACTION_NONE
    }
}

fn _notifications(fs: FailsafeBase) -> int {
    var n = 0
    for e in fs.all_messages() {
        if e != "Pilot took over using sticks" { n += 1 }
    }
    return n
}

fn test_general() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    var t = 5 * S
    assert_eq(fs.update_intention(t, st, false, false, f), st.user_intended_mode)
    assert_eq(fs.selected_action(), ACTION_NONE)
    t += 10 * MS
    f.manual_control_signal_lost = true
    assert_eq(fs.update_intention(t, st, false, false, f), st.user_intended_mode)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 6 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    f.gcs_connection_lost = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_DESCEND)
    t += 10 * MS
    f.gcs_connection_lost = false
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    f.manual_control_signal_lost = false
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    st.user_intended_mode = NAVIGATION_STATE_ALTCTL
    assert_eq(fs.update_intention(t, st, false, false, f), NAVIGATION_STATE_ALTCTL)
    assert_eq(fs.selected_action(), ACTION_NONE)
}

fn test_takeover() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    f.mission_failure = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    t += 10 * MS
    st.user_intended_mode = NAVIGATION_STATE_AUTO_MISSION
    assert_eq(fs.update_intention(t, st, false, false, f), NAVIGATION_STATE_AUTO_MISSION)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 3 * S
    fs.update_intention(t, st, false, true, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 3 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_DESCEND)
    t += 10 * MS
    assert_eq(fs.update_intention(t, st, false, true, f), NAVIGATION_STATE_POSCTL)
    st.user_intended_mode = NAVIGATION_STATE_POSCTL
    assert_eq(fs.selected_action(), ACTION_WARN)
    assert_true(fs.user_takeover_active())
    t += 10 * MS
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_false(fs.user_takeover_active())
}

fn test_takeover_denied() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    f.wind_limit_exceeded = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    st.user_intended_mode = NAVIGATION_STATE_STAB
    assert_eq(fs.update_intention(t, st, false, true, f), NAVIGATION_STATE_STAB)
    assert_eq(fs.selected_action(), ACTION_RTL)
    assert_eq(fs.user_takeover_allowed(), TAKEOVER_NEVER)
    f.fd_motor_failure = true
    f.fd_critical_failure = true
    t += 10 * MS
    fs.update_intention(t, st, false, true, f)
    assert_eq(fs.selected_action(), ACTION_TERMINATE)
    f.wind_limit_exceeded = false
    f.fd_motor_failure = false
    f.fd_critical_failure = false
    st.armed = false
    t += 10 * MS
    fs.update_intention(t, st, false, true, f)
    assert_eq(fs.selected_action(), ACTION_TERMINATE)
}

fn test_can_takeover_degraded_failsafe() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(true, NAVIGATION_STATE_MANUAL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    f.battery_low_remaining_time = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 5 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    f.global_position_invalid = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_LAND)
    t += 10 * MS
    st.user_intended_mode = NAVIGATION_STATE_ALTCTL
    assert_eq(fs.update_intention(t, st, true, false, f), NAVIGATION_STATE_ALTCTL)
    assert_eq(fs.selected_action(), ACTION_WARN)
    assert_true(fs.user_takeover_active())
}

fn test_no_delay_for_warn() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_MANUAL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    f.navigator_failure = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_WARN)
    t += 5 * S
    f.fd_imbalanced_prop = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_WARN)
}

fn test_none_action_does_not_restrict_user_takeover() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_MANUAL)
    var t = T0
    f.fd_imbalanced_prop = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    t += 10 * MS
    f.battery_low_remaining_time = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 5 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    assert_eq(fs.update_intention(t, st, false, true, f), NAVIGATION_STATE_POSCTL)
    assert_eq(fs.selected_action(), ACTION_WARN)
    assert_true(fs.user_takeover_active())
}

fn test_no_immediate_takeover_when_failsafe_on_mode_switch() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    st.user_intended_mode = NAVIGATION_STATE_OFFBOARD
    f.offboard_control_signal_lost = true
    assert_eq(fs.update_intention(t, st, true, false, f), NAVIGATION_STATE_OFFBOARD)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    assert_false(fs.user_takeover_active())
}

fn test_orbit_after_failsafe_explicit_command_allowed() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    f.wind_limit_exceeded = true
    fs.update_intention(t, st, false, false, f)
    t += 5 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    f.wind_limit_exceeded = false
    st.user_intended_mode = NAVIGATION_STATE_ORBIT
    assert_eq(fs.update_intention(t, st, true, false, f), NAVIGATION_STATE_ORBIT)
    assert_eq(fs.selected_action(), ACTION_NONE)
}

fn test_orbit_autoresume_after_failsafe_downgraded_to_loiter() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_ORBIT)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    f.wind_limit_exceeded = true
    st.user_intended_mode = fs.update_intention(t, st, false, false, f)
    t += 5 * S
    st.user_intended_mode = fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    assert_eq(st.user_intended_mode, NAVIGATION_STATE_AUTO_LOITER)
    t += 10 * MS
    f.wind_limit_exceeded = false
    assert_eq(fs.update_intention(t, st, false, false, f), NAVIGATION_STATE_AUTO_LOITER)
    assert_eq(fs.selected_action(), ACTION_NONE)
}

fn test_defer() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    fs.defer_failsafes(true, 10)
    assert_true(fs.get_defer_failsafes())
    assert_false(fs.failsafe_deferred())
    t += 10 * MS
    f.gcs_connection_lost = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_true(fs.failsafe_deferred())
    t += 5 * S
    st.user_intended_mode = NAVIGATION_STATE_STAB
    assert_eq(fs.update_intention(t, st, false, false, f), NAVIGATION_STATE_STAB)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_true(fs.failsafe_deferred())
    t += S
    fs.defer_failsafes(false, 0)
    assert_false(fs.get_defer_failsafes())
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    assert_false(fs.failsafe_deferred())
    assert_false(fs.defer_failsafes(true, 0))
    t += 4 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 4 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_DESCEND)
    f.gcs_connection_lost = false
    t += 10 * MS
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    fs.defer_failsafes(true, 10)
    t += 10 * MS
    f.wind_limit_exceeded = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_true(fs.failsafe_deferred())
    t += 10 * S + 10 * MS
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    assert_false(fs.failsafe_deferred())
    t += 10 * MS
    f.wind_limit_exceeded = false
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    fs.defer_failsafes(true, 10)
    t += 10 * MS
    f.wind_limit_exceeded = true
    fs.update_intention(t, st, false, false, f)
    assert_true(fs.failsafe_deferred())
    t += 10 * MS
    f.wind_limit_exceeded = false
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_false(fs.failsafe_deferred())
    fs.defer_failsafes(false, 10)
    t += 10 * MS
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    fs.defer_failsafes(true, 10)
    t += 10 * MS
    f.wind_limit_exceeded = true
    fs.update_intention(t, st, false, false, f)
    assert_true(fs.failsafe_deferred())
    t += 10 * MS
    f.fd_motor_failure = true
    f.fd_critical_failure = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_TERMINATE)
    assert_false(fs.failsafe_deferred())
}

fn test_defer_and_clear() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    var t = T0
    fs.update_intention(t, st, false, false, f)
    fs.defer_failsafes(true, -1)
    t += 10 * MS
    f.manual_control_signal_lost = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_true(fs.failsafe_deferred())
    f.manual_control_signal_lost = false
    t += 5 * S
    fs.update_intention(t, st, false, false, f)
    assert_false(fs.failsafe_deferred())
    t += S
    fs.defer_failsafes(false, 0)
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_false(fs.get_defer_failsafes())
}

fn test_skip_failsafe_in_return() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_AUTO_RTL)
    fs.update_intention(5 * S, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    f.manual_control_signal_lost = true
    fs.update_intention(5 * S, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_WARN)
}

fn test_user_termination() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_TERMINATION)
    fs.update_intention(5 * S, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_TERMINATE)
    f.gcs_connection_lost = true
    f.manual_control_signal_lost = true
    fs.update_intention(5 * S, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_TERMINATE)
    assert_eq(fs.nav_state(), NAVIGATION_STATE_TERMINATION)
}

fn _armed_without_rc(nav_rcl_act: float, mode: int) -> (Failsafe, FailsafeFlags, FailsafeState) {
    let fs = Failsafe({"NAV_RCL_ACT": nav_rcl_act})
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    f.manual_control_signal_lost = true
    let st = FailsafeState(false, mode)
    fs.update_intention(5 * S, st, false, false, f)
    st.armed = true
    fs.update_intention(5 * S + 10 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    return (fs, f, st)
}

fn test_fallback_altitude_requires_manual_control() -> void {
    let r = _armed_without_rc(2.0, NAVIGATION_STATE_POSCTL)
    r[1].local_position_invalid_relaxed = true
    r[0].update_intention(5 * S + 20 * MS, r[2], false, false, r[1])
    assert_eq(r[0].selected_action(), ACTION_RTL)
}

fn test_fallback_altitude_uses_nav_rcl_act_param() -> void {
    let r = _armed_without_rc(5.0, NAVIGATION_STATE_POSCTL)
    r[1].local_position_invalid_relaxed = true
    r[0].update_intention(5 * S + 20 * MS, r[2], false, false, r[1])
    assert_eq(r[0].selected_action(), ACTION_TERMINATE)
}

fn test_offboard_loss_without_manual_control_holds() -> void {
    for rcl in [7.0, 0.0] {
        let r = _armed_without_rc(rcl, NAVIGATION_STATE_OFFBOARD)
        r[1].offboard_control_signal_lost = true
        r[0].update_intention(5 * S + 20 * MS, r[2], false, false, r[1])
        assert_eq(r[0].selected_action(), ACTION_HOLD)
    }
}

fn test_offboard_loss_with_manual_control_falls_back_to_position() -> void {
    let fs = Failsafe({"NAV_RCL_ACT": 7.0})
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(false, NAVIGATION_STATE_OFFBOARD)
    fs.update_intention(5 * S, st, false, false, f)
    st.armed = true
    fs.update_intention(5 * S + 10 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    f.offboard_control_signal_lost = true
    fs.update_intention(5 * S + 20 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_FALLBACK_POSCTRL)
}

fn _first_action(params: dict[str, float], f: FailsafeFlags) -> int {
    let fs = Failsafe(params)
    fs.update_intention(5 * S, FailsafeState(true, 0), false, false, f)
    return fs.selected_action()
}

fn test_traffic_avoidance_unhealthy_uses_traff_avoid_param() -> void {
    let want = [ACTION_NONE, ACTION_WARN, ACTION_WARN, ACTION_RTL, ACTION_LAND]
    for v in 0..5 {
        let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
        f.traffic_avoidance_unhealthy = true
        assert_eq(_first_action({"COM_TRAFF_AVOID": float(v), "COM_FAIL_ACT_T": 0.0}, f), want[v])
    }
}

fn test_fallback_stabilized_requires_manual_control() -> void {
    let r = _armed_without_rc(2.0, NAVIGATION_STATE_ALTCTL)
    r[1].local_altitude_invalid = true
    r[0].update_intention(5 * S + 20 * MS, r[2], false, false, r[1])
    assert_eq(r[0].selected_action(), ACTION_DESCEND)
}

fn test_no_notification_while_disarmed() -> void {
    let fs = Failsafe()
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(false, NAVIGATION_STATE_POSCTL)
    fs.update_intention(5 * S, st, false, false, f)
    let before = _notifications(fs)
    f.local_position_invalid = true
    f.local_position_invalid_relaxed = true
    f.local_velocity_invalid = true
    f.global_position_invalid = true
    f.global_position_invalid_relaxed = true
    fs.update_intention(5 * S + 10 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_eq(_notifications(fs), before)
    st.armed = true
    fs.update_intention(5 * S + 20 * MS, st, false, false, f)
    assert_true(fs.selected_action() != ACTION_NONE)
    assert_true(_notifications(fs) > before)
}

fn test_no_notification_after_termination() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_TERMINATION)
    fs.update_intention(5 * S, st, false, false, f)
    let before = _notifications(fs)
    f.gcs_connection_lost = true
    fs.update_intention(5 * S + 10 * MS, st, false, false, f)
    f.manual_control_signal_lost = true
    fs.update_intention(5 * S + 20 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_TERMINATE)
    assert_eq(_notifications(fs), before)
}

fn test_notifies_about_subsumed_condition() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    fs.update_intention(5 * S, st, false, false, f)
    f.offboard_control_signal_lost = true
    fs.update_intention(5 * S + 10 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    let before = _notifications(fs)
    f.navigator_failure = true
    fs.update_intention(5 * S + 20 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    assert_eq(_notifications(fs), before + 1)
}

fn test_no_notification_for_disabled_failsafe() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    let st = FailsafeState(true, NAVIGATION_STATE_POSCTL)
    fs.update_intention(5 * S, st, false, false, f)
    let before = _notifications(fs)
    f.fd_imbalanced_prop = true
    fs.update_intention(5 * S + 10 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    assert_eq(_notifications(fs), before)
}

fn test_rover_unsupported_descend_to_disarm() -> void {
    let fs = FailsafeTester()
    let f = FailsafeFlags()
    f.mode_not_supported = 1 << NAVIGATION_STATE_DESCEND
    f.mission_failure = true
    let st = FailsafeState(true, NAVIGATION_STATE_AUTO_MISSION, VEHICLE_TYPE_ROVER)
    fs.update_intention(T0 + 10 * MS, st, false, false, f)
    fs.update_intention(T0 + 6 * S + 10 * MS, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_DISARM)
}

fn test_fixed_wing_cannot_run_follow_target_or_orbit() -> void {
    let fw = FailsafeFlags(VEHICLE_TYPE_FIXED_WING)
    assert_true(fw.mode_not_supported & 1 << NAVIGATION_STATE_AUTO_FOLLOW_TARGET != 0)
    assert_true(fw.mode_not_supported & 1 << NAVIGATION_STATE_ORBIT != 0)
    let mc = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    assert_eq(mc.mode_not_supported & 1 << NAVIGATION_STATE_AUTO_FOLLOW_TARGET, 0)
    assert_eq(mc.mode_not_supported & 1 << NAVIGATION_STATE_ORBIT, 0)
    let fs = Failsafe()
    let st = FailsafeState(true, NAVIGATION_STATE_AUTO_FOLLOW_TARGET, VEHICLE_TYPE_FIXED_WING)
    fs.update_intention(5 * S, st, false, false, fw)
    let mode = fs.update_intention(11 * S, st, false, false, fw)
    assert_eq(fs.selected_action(), ACTION_RTL)
    assert_eq(mode_from_action(fs.selected_action(), mode), NAVIGATION_STATE_AUTO_RTL)
}

fn test_fixed_wing_mission_takeoff_without_position() -> void {
    let f = FailsafeFlags(VEHICLE_TYPE_FIXED_WING)
    f.local_position_invalid = true
    f.local_position_invalid_relaxed = true
    f.global_position_invalid = true
    f.global_position_invalid_relaxed = true
    let fs = Failsafe()
    let st = FailsafeState(true, NAVIGATION_STATE_AUTO_MISSION, VEHICLE_TYPE_FIXED_WING)
    st.fw_mission_takeoff = true
    fs.update_intention(5 * S, st, false, false, f)
    fs.update_intention(11 * S, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    st.fw_mission_takeoff = false
    fs.update_intention(11 * S, st, false, false, f)
    fs.update_intention(17 * S, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_DESCEND)
}

fn test_gnss_lost_uses_gnss_loss_act_param() -> void {
    let want = [ACTION_WARN, ACTION_RTL, ACTION_LAND, ACTION_TERMINATE, ACTION_WARN]
    for v in 0..5 {
        let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
        f.gnss_lost = true
        assert_eq(_first_action({"COM_GNSSLOSS_ACT": float(v), "COM_FAIL_ACT_T": 0.0}, f), want[v])
    }
}

fn _battery_action(act: int, warning: int, time_low: bool) -> int {
    let fs = Failsafe({"COM_LOW_BAT_ACT": float(act), "COM_FAIL_ACT_T": 0.0})
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(true, 0)
    fs.update_intention(5 * S, st, false, false, f)
    f.battery_warning = warning
    f.battery_low_remaining_time = time_low
    fs.update_intention(5 * S + 10 * MS, st, false, false, f)
    return fs.selected_action()
}

fn test_battery_failsafe_uses_low_bat_act_param() -> void {
    assert_eq(_battery_action(0, BATTERY_WARNING_NONE, true), ACTION_WARN)
    assert_eq(_battery_action(2, BATTERY_WARNING_NONE, true), ACTION_WARN)
    assert_eq(_battery_action(3, BATTERY_WARNING_NONE, true), ACTION_RTL)
    assert_eq(_battery_action(4, BATTERY_WARNING_NONE, true), ACTION_RTL)
    assert_eq(_battery_action(5, BATTERY_WARNING_NONE, true), ACTION_WARN)
    assert_eq(_battery_action(6, BATTERY_WARNING_NONE, true), ACTION_WARN)
    for act in [3, 4, 5, 6] {
        assert_eq(_battery_action(act, BATTERY_WARNING_CRITICAL, false), ACTION_RTL)
    }
    assert_eq(_battery_action(3, BATTERY_WARNING_EMERGENCY, false), ACTION_LAND)
    assert_eq(_battery_action(5, BATTERY_WARNING_EMERGENCY, false), ACTION_LAND)
    assert_eq(_battery_action(4, BATTERY_WARNING_EMERGENCY, false), ACTION_TERMINATE)
    assert_eq(_battery_action(6, BATTERY_WARNING_EMERGENCY, false), ACTION_TERMINATE)
}

fn _gnss_mission() -> (Failsafe, FailsafeFlags, FailsafeState) {
    let fs = Failsafe({"COM_GNSSLOSS_ACT": 1.0})
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(true, NAVIGATION_STATE_AUTO_MISSION)
    fs.update_intention(5 * S, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_NONE)
    return (fs, f, st)
}

fn test_gnss_lost_recovers_during_hold_delay() -> void {
    let r = _gnss_mission()
    let fs = r[0]
    let f = r[1]
    let st = r[2]
    var t = 5 * S + 10 * MS
    f.gnss_lost = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 300 * MS
    f.gnss_lost = false
    assert_eq(fs.update_intention(t, st, false, false, f), NAVIGATION_STATE_AUTO_MISSION)
    assert_eq(fs.selected_action(), ACTION_NONE)
    t += 20 * S
    f.gnss_lost = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 6 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 10 * MS
    f.gnss_lost = false
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
}

fn test_gnss_recovery_does_not_abort_rtl_when_another_failsafe_starts_a_delay() -> void {
    let r = _gnss_mission()
    let fs = r[0]
    let f = r[1]
    let st = r[2]
    var t = 5 * S + 10 * MS
    f.gnss_lost = true
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    t += 6 * S
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
    t += 8 * S
    fs.update_intention(t, st, false, false, f)
    t += 10 * MS
    f.navigator_failure = true
    f.gnss_lost = false
    fs.update_intention(t, st, false, false, f)
    assert_eq(fs.selected_action(), ACTION_RTL)
}

fn test_update_wraps_one_commander_cycle() -> void {
    let fs = Failsafe(failsafe_sitl_defaults())
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(true)
    assert_eq(fs.update(5 * S, st, NAVIGATION_STATE_POSCTL, f), NAVIGATION_STATE_POSCTL)
    f.gcs_connection_lost = true
    assert_eq(fs.update(6 * S, st, NAVIGATION_STATE_POSCTL, f), NAVIGATION_STATE_AUTO_LOITER)
    assert_eq(fs.selected_action(), ACTION_HOLD)
    assert_eq(fs.events(), ["commander_failsafe_enter_hold 6 5 2"])
    assert_eq(fs.messages(), ["GCS connection loss: switching to Return in 5 seconds"])
    assert_eq(fs.update(12 * S, st, NAVIGATION_STATE_POSCTL, f), NAVIGATION_STATE_AUTO_RTL)
    assert_eq(fs.messages(), ["GCS connection loss: switching to Return"])
    assert_eq(
        fs.update(13 * S, st, NAVIGATION_STATE_POSCTL, f, false, false, true),
        NAVIGATION_STATE_POSCTL
    )
    assert_true(fs.user_takeover_active())
    assert_eq(fs.selected_action(), ACTION_WARN)
}

fn test_unknown_parameter_raises() -> void {
    var raised = false
    try {
        Failsafe({"NAV_DLL_ACTX": 1.0})
    } catch _e: KeyError {
        raised = true
    }
    assert_true(raised)
}

fn test_update_needs_the_returned_intention_fed_back() -> void {
    let fed = Failsafe({"COM_WIND_MAX_ACT": 3.0})
    let stale = Failsafe({"COM_WIND_MAX_ACT": 3.0})
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(true)
    var mode = NAVIGATION_STATE_ORBIT
    fed.update(5 * S, st, mode, f)
    stale.update(5 * S, st, mode, f)
    f.wind_limit_exceeded = true
    for t in [6 * S, 7 * S, 12 * S] {
        fed.update(t, st, mode, f)
        mode = fed.user_intended_mode()
        stale.update(t, st, NAVIGATION_STATE_ORBIT, f)
    }
    assert_eq(mode, NAVIGATION_STATE_AUTO_LOITER)
    assert_eq(fed.nav_state(), NAVIGATION_STATE_AUTO_RTL)
    assert_eq(stale.selected_action(), ACTION_WARN)
    assert_true(stale.user_takeover_active())
}

fn test_takeover_levels() -> void {
    let fs = Failsafe({"COM_WIND_MAX_ACT": 3.0})
    let f = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    let st = FailsafeState(true)
    fs.update(5 * S, st, NAVIGATION_STATE_POSCTL, f)
    assert_eq(fs.user_takeover_allowed(), TAKEOVER_NEVER)
    f.wind_limit_exceeded = true
    fs.update(6 * S, st, NAVIGATION_STATE_POSCTL, f)
    assert_eq(fs.user_takeover_allowed(), TAKEOVER_ALWAYS_MODE_SWITCH_ONLY)
    fs.update(12 * S, st, NAVIGATION_STATE_POSCTL, f)
    assert_eq(fs.user_takeover_allowed(), TAKEOVER_ALWAYS)
    let term = Failsafe({"CBRK_FLIGHTTERM": 0.0})
    let g = FailsafeFlags(VEHICLE_TYPE_ROTARY_WING)
    term.update(5 * S, st, NAVIGATION_STATE_POSCTL, g)
    g.fd_critical_failure = true
    term.update(10 * S, st, NAVIGATION_STATE_POSCTL, g)
    assert_eq(term.selected_action(), ACTION_TERMINATE)
    assert_eq(term.user_takeover_allowed(), TAKEOVER_NEVER)
}
