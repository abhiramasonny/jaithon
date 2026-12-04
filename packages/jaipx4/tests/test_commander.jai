#: The commander against PX4's Commander.cpp behaviour: boot into Hold, arming checks and their messages, command
#: acknowledgements, DO_SET_MODE custom modes, disarm refused in the air, auto-disarm after landing and after
#: COM_DISARM_PRFLT of inaction, GCS loss, the custom mode encoding, vehicle_control_mode per nav state, and the manual control paths (stick arming and its
#: throttle check, stick takeover, RC mode actions, manual control loss).
from std.test import assert_eq, assert_true, assert_false
from jaipx4.paramstore import ParamStore
from jaipx4.commander import Commander, CommanderInputs, custom_mode, nav_state_from_mode, control_mode_for, RESULT_ACCEPTED, RESULT_TEMPORARILY_REJECTED, RESULT_DENIED
from jaipx4.manual_control import ActionRequest
import jaipx4.manual_control as mc
from jaipx4.topics import VehicleCommand, VehicleControlMode, NAV_AUTO_LOITER, NAV_AUTO_MISSION, NAV_AUTO_TAKEOFF, NAV_AUTO_RTL, NAV_POSCTL, NAV_OFFBOARD, NAV_DESCEND

fn _inputs(t: int) -> CommanderInputs {
    let i = CommanderInputs()
    let l = i.lpos
    l.timestamp = t
    l.xy_valid = true
    l.z_valid = true
    l.v_xy_valid = true
    l.v_z_valid = true
    l.eph = 0.5
    l.epv = 0.8
    l.evh = 0.1
    l.xy_global = true
    l.z_global = true
    l.ref_lat = 47.397971
    l.ref_lon = 8.546164
    l.ref_alt = 488.0
    let g = i.gpos
    g.timestamp = t
    g.lat = 47.397971
    g.lon = 8.546164
    g.alt = 488.2
    g.lat_lon_valid = true
    g.alt_valid = true
    g.eph = 0.5
    i.att.timestamp = t
    i.rates_time = t
    let h = i.health
    h.accel_device_id = 1310988
    h.gyro_device_id = 1310988
    h.mag_device_id = 197388
    h.baro_device_id = 6620172
    h.est_mag_id = 197388
    h.cs_yaw_align = true
    h.cs_gnss_pos = true
    i.land.timestamp = 1
    i.land.landed = true
    i.mission.valid = true
    i.mission.seq_total = 3
    return i
}

fn _run(
    c: Commander,
    i: CommanderInputs,
    t0: int,
    t1: int,
    cmds: list[VehicleCommand],
    heartbeat: bool = true
) -> int {
    var t = t0
    var first = true
    while t < t1 {
        i.lpos.timestamp = t
        i.gpos.timestamp = t
        i.att.timestamp = t
        i.rates_time = t
        let h = i.health
        h.accel_timestamp = t
        h.gyro_timestamp = t
        h.mag_timestamp = t
        h.baro_timestamp = t
        h.est_time = t
        if heartbeat { i.gcs_heartbeat_time = t }
        let _p = c.run(t, i, if first { cmds } else { [] })
        first = false
        t += 10000
    }
    return t
}

fn _cmd(command: int, params: list[float]) -> VehicleCommand {
    let c = VehicleCommand(command, params)
    c.from_external = true
    c.source_system = 255
    c.source_component = 190
    return c
}

fn test_boots_into_hold_and_maps_custom_modes() -> void {
    let c = Commander(ParamStore())
    assert_eq(c.status.nav_state, NAV_AUTO_LOITER)
    assert_eq(custom_mode(NAV_AUTO_LOITER), 4 << 16 | 3 << 24)
    assert_eq(custom_mode(NAV_AUTO_MISSION), 4 << 16 | 4 << 24)
    assert_eq(custom_mode(NAV_OFFBOARD), 6 << 16)
    assert_eq(nav_state_from_mode(1, 4, 4), NAV_AUTO_MISSION)
    assert_eq(nav_state_from_mode(1, 4, 2), NAV_AUTO_TAKEOFF)
    assert_eq(nav_state_from_mode(1, 4, 0), NAV_AUTO_MISSION)
    assert_eq(nav_state_from_mode(1, 9, 0), -1)
    assert_eq(nav_state_from_mode(0, 0, 0), -1)
}

fn test_control_modes() -> void {
    let m = VehicleControlMode()
    control_mode_for(NAV_AUTO_MISSION, [false, false, false, false, false], m)
    assert_true(m.flag_control_auto_enabled and m.flag_control_position_enabled)
    assert_true(m.flag_multicopter_position_control_enabled)
    control_mode_for(NAV_DESCEND, [false, false, false, false, false], m)
    assert_false(m.flag_control_position_enabled)
    assert_true(m.flag_control_climb_rate_enabled and m.flag_multicopter_position_control_enabled)
    control_mode_for(NAV_OFFBOARD, [false, true, false, false, false], m)
    assert_true(m.flag_control_offboard_enabled and m.flag_control_velocity_enabled)
    assert_false(m.flag_control_position_enabled)
}

fn test_arming_needs_an_aligned_estimator_and_valid_position() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    i.health.cs_yaw_align = false
    let t = _run(c, i, 1000000, 3000000, [_cmd(400, [1.0])])
    assert_false(c.armed())
    let acks = c.take_acks()
    assert_eq(acks[0].result, RESULT_TEMPORARILY_REJECTED)
    var denied = false
    var reason = false
    for (sev, text) in c.take_messages() {
        if text == "Arming denied: Resolve system health failures first\t" { denied = true }
        if text == "Preflight Fail: no heading reference" { reason = true }
    }
    assert_true(denied)
    assert_true(reason)
    assert_eq(c.arming_failures(NAV_AUTO_LOITER), ["No heading reference"])
    assert_false(c.status.pre_flight_checks_pass)
    i.health.cs_yaw_align = true
    let t2 = _run(c, i, t, t + 2000000, [_cmd(400, [1.0])])
    assert_true(c.armed())
    assert_eq(c.take_acks()[0].result, RESULT_ACCEPTED)
    assert_true(c.home.valid_hpos)
    var said = false
    for (sev, text) in c.take_messages() {
        if text == "Armed by external command\t" { said = true }
    }
    assert_true(said)
}

fn test_takeoff_mission_and_disarm_rules() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    var t = _run(c, i, 1000000, 3000000, [])
    t = _run(c, i, t, t + 100000, [_cmd(400, [1.0])])
    assert_true(c.armed(), "check 1")
    t = _run(c, i, t, t + 100000, [_cmd(22, [])])
    assert_eq(c.status.nav_state, NAV_AUTO_TAKEOFF)
    i.land.timestamp = t
    i.land.landed = false
    i.land.maybe_landed = false
    t = _run(c, i, t, t + 500000, [])
    assert_true(c.have_taken_off, "check 2")
    t = _run(c, i, t, t + 100000, [_cmd(400, [0.0])])
    assert_true(c.armed(), "check 3")
    assert_eq(c.take_acks().pop().result, RESULT_TEMPORARILY_REJECTED)
    t = _run(c, i, t, t + 100000, [_cmd(176, [1.0, 4.0, 4.0])])
    assert_eq(c.status.nav_state, NAV_AUTO_MISSION)
    i.mission.finished = true
    i.land.timestamp = t
    i.land.landed = true
    i.land.maybe_landed = true
    t = _run(c, i, t, t + 1900000, [])
    assert_true(c.armed(), "check 4")
    t = _run(c, i, t, t + 300000, [])
    assert_false(c.armed())
    var by_landing = false
    for (sev, text) in c.take_messages() {
        if text == "Disarmed by landing\t" { by_landing = true }
    }
    assert_true(by_landing, "check 5")
}

fn test_preflight_inaction_disarms_after_spoolup_and_timeout() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    let t0 = _run(c, i, 1000000, 3000000, [])
    let t = _run(c, i, t0, t0 + 100000, [_cmd(400, [1.0])])
    assert_true(c.armed())
    let t2 = _run(c, i, t, t + 10800000, [])
    assert_true(c.armed())
    let _t3 = _run(c, i, t2, t2 + 400000, [])
    assert_false(c.armed())
}

fn test_gcs_loss_is_detected_after_com_dl_loss_t() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    i.gcs_heartbeat_time = 1000000
    let t = _run(c, i, 1000000, 10900000, [], false)
    assert_false(c.status.gcs_connection_lost)
    let _t2 = _run(c, i, t, t + 300000, [], false)
    assert_true(c.status.gcs_connection_lost)
    assert_eq(c.status.gcs_connection_lost_counter, 1)
}

fn test_unknown_and_invalid_commands() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    let _t = _run(c, i, 1000000, 1100000, [_cmd(300, [0.0]), _cmd(185, [0.0]), _cmd(400, [3.0])])
    let acks = c.take_acks()
    assert_eq(acks.len(), 3)
    assert_eq(acks[0].result, RESULT_ACCEPTED)
    assert_eq(acks[1].result, RESULT_DENIED)
    assert_eq(acks[2].result, 3)
}

fn test_unknown_commands_get_unsupported_and_others_are_left_alone() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    let internal = VehicleCommand(31337, [])
    let _t = _run(c, i, 1000000, 1100000, [_cmd(31337, []), _cmd(178, [1.0, 3.0]), internal])
    let acks = c.take_acks()
    assert_eq(acks.len(), 1)
    assert_eq(acks[0].command, 31337)
    assert_eq(acks[0].result, 3)
}

fn test_ulog_height_innovation_dip_refuses_arming_once() -> void {
    let samples: list[tuple[int, float]] = [
        (10512000, 0.003),
        (10560000, 1.001),
        (10608000, 0.955),
        (10672000, 0.91),
        (10712000, 0.868),
        (10760000, 0.827),
        (10808000, 0.789),
        (10872000, 0.752),
        (10912000, 0.717),
        (10960000, 0.684),
        (11008000, 0.652),
        (11072000, 0.622),
        (11112000, 0.593),
        (11160000, 0.566),
        (11208000, 0.54),
        (11272000, 0.515),
        (11312000, 0.491),
        (11360000, 0.468),
    ]
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    i.health.ratio_hgt = 0.003
    var t = _run(c, i, 1000000, 10500000, [])
    let _m = c.take_messages()
    assert_true(c.status.pre_flight_checks_pass)
    var failed_at = 0
    var passed_at = 0
    while t < 12000000 {
        for (ts, ratio) in samples {
            if ts <= t { i.health.ratio_hgt = ratio }
        }
        let was = c.status.pre_flight_checks_pass
        t = _run(c, i, t, t + 10000, [])
        if was and not c.status.pre_flight_checks_pass { failed_at = t }
        if not was and c.status.pre_flight_checks_pass { passed_at = t }
    }
    assert_true(failed_at > 10560000 and failed_at <= 10670000)
    assert_true(passed_at > 11312000 and passed_at <= 11420000)
    var said = 0
    for (sev, text) in c.take_messages() {
        if text == "Preflight Fail: height estimate not stable" { said += 1 }
    }
    assert_eq(said, 1)
}

fn test_offboard_needs_a_signal_to_arm_and_switch() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    var t = _run(c, i, 1000000, 3000000, [_cmd(176, [1.0, 6.0, 0.0])])
    assert_eq(c.status.nav_state, NAV_OFFBOARD)
    assert_true(c.flags.offboard_control_signal_lost)
    assert_eq(c.arming_failures(NAV_OFFBOARD), ["No offboard signal"])
    t = _run(c, i, t, t + 100000, [_cmd(400, [1.0])])
    assert_false(c.armed())
    i.offboard = [true, false, false, false, false]
    i.offboard_time = t
    t = _run(c, i, t, t + 100000, [])
    assert_false(c.flags.offboard_control_signal_lost)
    assert_true(c.checks.report.can_run_in(NAV_OFFBOARD))
    t = _run(c, i, t, t + 100000, [_cmd(400, [1.0])])
    assert_true(c.armed())
    t = _run(c, i, t, t + 1200000, [])
    assert_true(c.flags.offboard_control_signal_lost)
    assert_false(c.checks.report.can_run_in(NAV_OFFBOARD))
    let _a = c.take_acks()
    t = _run(c, i, t, t + 100000, [_cmd(401, [])])
    assert_eq(c.take_acks().pop().result, RESULT_ACCEPTED)
}

fn _sticks(
    c: Commander,
    i: CommanderInputs,
    t0: int,
    t1: int,
    thr: float,
    moving: bool,
    valid: bool = true
) -> int {
    var t = t0
    while t < t1 {
        i.manual.valid = valid
        i.manual.throttle = thr
        i.manual.sticks_moving = moving
        i.manual.timestamp = t
        i.manual_updated = valid
        i.health.manual_control_valid = valid
        if valid { i.health.manual_control_time = t }
        t = _run(c, i, t, t + 10000, [])
        i.actions = []
    }
    return t
}

fn _said(c: Commander, text: str) -> bool {
    var found = false
    for (_sev, m) in c.take_messages() {
        if m == text + "\t" { found = true }
    }
    return found
}

#: Commander::executeActionRequest and arm(): a stick gesture arms in Position mode with the throttle low ("Armed by
#: stick gesture"); a throttle above 0.2 in a climb-rate mode refuses arming ("throttle not in safe position").
fn test_stick_arming_and_throttle_check() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    var t = _sticks(c, i, 1000000, 3000000, 0.5, false)
    t = _run(c, i, t, t + 100000, [_cmd(176, [1.0, 3.0, 0.0])])
    assert_eq(c.status.nav_state, NAV_POSCTL)
    t = _sticks(c, i, t, t + 100000, 0.5, false)
    let _m = c.take_messages()
    t = _run(c, i, t, t + 20000, [_cmd(400, [1.0])])
    assert_false(c.armed())
    assert_true(_said(c, "Arming denied: throttle not in safe position"))
    t = _sticks(c, i, t, t + 100000, -1.0, false)
    i.actions = [ActionRequest(t, mc.ACTION_ARM, mc.SOURCE_STICK_GESTURE, -1)]
    t = _run(c, i, t, t + 10000, [])
    i.actions = []
    assert_true(c.armed())
    assert_true(_said(c, "Armed by stick gesture"))
    i.actions = [ActionRequest(t, mc.ACTION_DISARM, mc.SOURCE_STICK_GESTURE, -1)]
    t = _run(c, i, t, t + 10000, [])
    i.actions = []
    assert_false(c.armed())
}

#: Commander::manualControlCheck: moving sticks in an auto mode while armed switch to Position ("Pilot took over
#: using sticks"); an RC mode slot action changes the user intention.
fn test_stick_takeover_and_mode_switch_action() -> void {
    let c = Commander(ParamStore())
    let i = _inputs(1000000)
    var t = _sticks(c, i, 1000000, 3000000, 0.0, false)
    t = _run(c, i, t, t + 100000, [_cmd(400, [1.0])])
    assert_true(c.armed())
    assert_eq(c.status.nav_state, NAV_AUTO_LOITER)
    let _m = c.take_messages()
    t = _sticks(c, i, t, t + 30000, 0.0, true)
    assert_eq(c.status.nav_state, NAV_POSCTL)
    assert_true(_said(c, "Pilot took over using sticks"))
    i.actions = [ActionRequest(t, mc.ACTION_SWITCH_MODE, mc.SOURCE_RC_MODE_SLOT, NAV_AUTO_LOITER)]
    t = _run(c, i, t, t + 20000, [])
    i.actions = []
    assert_eq(c.status.nav_state, NAV_AUTO_LOITER)
}

#: Commander::manualControlLossModeSwitch and the failsafe: with NAV_RCL_ACT 7 losing manual control while flying
#: Position switches to Hold as a plain mode change; with the default NAV_RCL_ACT 2 the failsafe holds for COM_FAIL_ACT_T, then takes Return.
fn test_manual_control_loss() -> void {
    for act in [7.0, 2.0] {
        let p = ParamStore()
        let _s = p.set("NAV_RCL_ACT", act)
        let c = Commander(p)
        let i = _inputs(1000000)
        var t = _sticks(c, i, 1000000, 3000000, 0.0, false)
        t = _run(c, i, t, t + 100000, [_cmd(176, [1.0, 3.0, 0.0])])
        t = _sticks(c, i, t, t + 100000, 0.0, false)
        t = _run(c, i, t, t + 20000, [_cmd(400, [1.0])])
        assert_true(c.armed())
        i.land.timestamp = t
        i.land.landed = false
        i.land.maybe_landed = false
        t = _sticks(c, i, t, t + 500000, 0.0, false)
        assert_eq(c.status.nav_state, NAV_POSCTL)
        let _m = c.take_messages()
        t = _sticks(c, i, t, t + 1500000, 0.0, false, false)
        assert_true(c.flags.manual_control_signal_lost)
        if act == 7.0 {
            assert_eq(c.status.nav_state, NAV_AUTO_LOITER)
            assert_false(c.status.failsafe)
            assert_true(_said(c, "Manual control lost: switching to Hold"))
        } else {
            assert_eq(c.status.nav_state, NAV_AUTO_LOITER)
            assert_true(c.status.failsafe)
            t = _sticks(c, i, t, t + 5000000, 0.0, false, false)
            assert_eq(c.status.nav_state, NAV_AUTO_RTL)
        }
    }
}
