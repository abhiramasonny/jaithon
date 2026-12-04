#: manual_control: the selector cases of PX4's ManualControlSelectorTest.cpp, MovingDiffTest.cpp, the switch and
#: gesture cases of ManualControlTest.cpp, and MavlinkReceiver's MANUAL_CONTROL scaling.
from std.test import assert_eq, assert_true, assert_false, assert_near, assert_lt, assert_gt
from jaipx4.paramstore import ParamStore
import jaipx4.manual_control as mc
from std.linalg import round32

const T0: int = 12345678
const RC: int = 1
const MAV0: int = 2
const MAV3: int = 5
const MAV4: int = 6

fn _sel(mode: int) -> mc.ManualControlSelector {
    let s = mc.ManualControlSelector()
    s.rc_in_mode = mode
    s.timeout = 500000
    return s
}

fn _in(source: int, ts: int, valid: bool = true) -> mc.ManualControlSetpoint {
    let m = mc.ManualControlSetpoint()
    m.data_source = source
    m.valid = valid
    m.timestamp_sample = ts
    return m
}

#: ManualControlSelector.RcInputInvalidValid.
fn test_selector_rc_invalid_then_valid() -> void {
    let s = _sel(0)
    var t = T0
    for _i in 0..2 {
        s.update_with_sample(t, _in(RC, t, false), 1)
        assert_false(s.setpoint.valid)
        assert_eq(s.setpoint.timestamp_sample, 0)
        assert_eq(s.instance, -1)
        assert_eq(s.setpoint.data_source, 0)
        t += 100000
    }
    s.update_with_sample(t, _in(RC, t), 1)
    assert_true(s.setpoint.valid)
    assert_eq(s.setpoint.timestamp_sample, t)
    assert_eq(s.instance, 1)
}

#: ManualControlSelector.RcInputOnly and MavlinkInputOnly.
fn test_selector_single_source_modes() -> void {
    let r = _sel(0)
    r.update_with_sample(T0, _in(MAV0, T0), 0)
    assert_false(r.setpoint.valid)
    r.update_with_sample(T0 + 100000, _in(RC, T0 + 100000), 1)
    assert_true(r.setpoint.valid)
    assert_eq(r.instance, 1)
    let m = _sel(1)
    m.update_with_sample(T0, _in(RC, T0), 0)
    assert_false(m.setpoint.valid)
    m.update_with_sample(T0 + 100000, _in(MAV3, T0 + 100000), 1)
    assert_eq(m.setpoint.data_source, MAV3)
    m.update_with_sample(T0 + 200000, _in(MAV4, T0 + 200000), 1)
    assert_true(m.setpoint.valid)
    assert_eq(m.setpoint.data_source, MAV3)
}

#: ManualControlSelector.RcMavlinkInputFallback.
fn test_selector_fallback() -> void {
    let s = _sel(2)
    var t = T0
    s.update_with_sample(t, _in(RC, t), 0)
    assert_eq(s.setpoint.data_source, RC)
    t += 100000
    s.update_with_sample(t, _in(MAV0, t), 1)
    assert_eq(s.setpoint.data_source, RC)
    assert_eq(s.instance, 0)
    t += 500000
    s.update_with_sample(t, _in(MAV0, t), 1)
    assert_eq(s.setpoint.data_source, MAV0)
    assert_eq(s.instance, 1)
    s.update_with_sample(t, _in(RC, t), 1)
    assert_eq(s.setpoint.data_source, MAV0)
}

#: ManualControlSelector.RcMavlinkInputKeepFirst.
fn test_selector_keep_first() -> void {
    let s = _sel(3)
    var t = T0
    s.update_with_sample(t, _in(RC, t), 0)
    t += 100000
    s.update_with_sample(t, _in(MAV0, t), 1)
    assert_eq(s.setpoint.data_source, RC)
    t += 500000
    s.update_with_sample(t, _in(MAV0, t), 1)
    assert_false(s.setpoint.valid)
    assert_true(s.setpoint.data_source != MAV0)
    assert_eq(s.instance, -1)
    t += 100000
    s.update_with_sample(t, _in(RC, t), 0)
    assert_true(s.setpoint.valid)
    assert_eq(s.instance, 0)
}

#: ManualControlSelector.DisabledInput, RcTimeout and RcOutdated.
fn test_selector_disabled_timeout_outdated() -> void {
    let d = _sel(4)
    d.update_with_sample(T0, _in(MAV0, T0), 0)
    d.update_with_sample(T0 + 100000, _in(RC, T0 + 100000), 1)
    assert_false(d.setpoint.valid)
    assert_eq(d.instance, -1)
    let r = _sel(0)
    r.update_with_sample(T0, _in(RC, T0), 0)
    assert_true(r.setpoint.valid)
    r.update_validity(T0 + 600000)
    assert_false(r.setpoint.valid)
    assert_eq(r.instance, -1)
    let o = _sel(0)
    o.update_with_sample(T0, _in(RC, T0 - 600000), 0)
    o.update_with_sample(T0, _in(RC, T0 - 600000), 0)
    assert_false(o.setpoint.valid)
}

#: MovingDiffTest: ConsistentMovement, SingleSampleOutlier, SignalStepOnSourceSwitch, ErraticSameSign.
fn test_moving_diff() -> void {
    let d = mc.MovingDiff()
    let _f = d.update(0.0, 1.0)
    assert_near(d.update(1.0, 1.0), 1.0, 0.1)
    assert_near(d.update(2.0, 1.0), 1.0, 0.01)
    for v in [3.0, 4.0, 5.0] { assert_near(d.update(v, 1.0), 1.0, 0.001) }
    assert_near(d.update(6.0, 1.0), 1.0, 1e-6)
    assert_true(d.consecutive_same_sign >= 6)
    let o = mc.MovingDiff()
    let seq = [0.0, 0.0, 1.0, 0.0, 0.0]
    let want = [0, 0, 1, 1, 1]
    for k in 0..5 {
        let _u = o.update(seq[k], 1.0)
        assert_eq(o.consecutive_same_sign, want[k])
    }
    let s = mc.MovingDiff()
    let seq2 = [0.2, 0.2, 0.2, -0.8, -0.8, -0.8, -0.8]
    let want2 = [0, 0, 0, 1, 1, 1, 1]
    for k in 0..7 {
        let _u = s.update(seq2[k], 1.0)
        assert_eq(s.consecutive_same_sign, want2[k])
    }
    let e = mc.MovingDiff()
    let _g = e.update(0.0, 0.019999999552965164)
    var val = 0.0
    for i in 0..100 {
        val = round32(val + (if i % 3 == 0 { 0.03999999910593033 } else { 0.0010000000474974513 }))
        assert_lt(e.update(val, 0.019999999552965164), 1.0)
    }
    assert_gt(e.consecutive_same_sign, 3)
}

fn _module() -> mc.ManualControl {
    let p = ParamStore()
    let _a = p.set("COM_RC_LOSS_T", 0.5)
    let modes = [10, 0, 1, 2, 4, 3]
    for k in 0..6 { let _b = p.set(f"COM_FLTMODE{k + 1}", float(modes[k])) }
    let _c = p.set("MAN_KILL_GEST_T", 0.5)
    let _d = p.set("MAN_ARM_GESTURE", 1.0)
    let _e = p.set("COM_RC_IN_MODE", 0.0)
    return mc.ManualControl(p)
}

fn _rc(
    m: mc.ManualControl,
    ts: int,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    thr: float = 0.0
) -> void {
    let i = _in(RC, ts)
    i.roll = roll
    i.pitch = pitch
    i.yaw = yaw
    i.throttle = thr
    let _r = m.input(0, i)
}

fn _sw(m: mc.ManualControl, slot: int = 0, kill: int = 0) -> void {
    let s = mc.ManualControlSwitches()
    s.mode_slot = slot
    s.kill_switch = kill
    m.switches_input(s)
}

#: ManualControlTest SwitchTest.KillSwitch.
fn test_kill_switch() -> void {
    let m = _module()
    var t = T0
    _rc(m, t)
    _sw(m, 0, mc.SWITCH_POS_ON)
    t += 100000
    m.process(t)
    assert_true(m.setpoint.valid)
    assert_eq(m.take_actions().len(), 0)
    _sw(m, 0, mc.SWITCH_POS_OFF)
    t += 100000
    m.process(t)
    assert_eq(m.take_actions()[0].action, mc.ACTION_UNKILL)
    _sw(m, 0, mc.SWITCH_POS_ON)
    t += 100000
    m.process(t)
    assert_eq(m.take_actions()[0].action, mc.ACTION_KILL)
}

#: ManualControlTest SwitchTest.ModeSwitch and ModeSwitchInitialization.
fn test_mode_switch() -> void {
    let m = _module()
    var t = T0
    _rc(m, t)
    _sw(m, 1)
    t += 10000
    m.process(t)
    let a = m.take_actions()
    assert_eq(a[0].action, mc.ACTION_SWITCH_MODE)
    assert_eq(a[0].mode, mc.nav_state_from_param(10))
    let want = [0, 1, 2, 4, 3]
    for k in 0..5 {
        _sw(m, k + 2)
        t += 10000
        m.process(t)
        assert_eq(m.take_actions()[0].mode, mc.nav_state_from_param(want[k]))
    }
    let n = _module()
    t = T0
    _sw(n, 1)
    t += 10000
    n.process(t)
    assert_eq(n.take_actions().len(), 0)
    _rc(n, t)
    t += 10000
    n.process(t)
    assert_eq(n.take_actions().len(), 0)
    _sw(n, 1)
    t += 10000
    n.process(t)
    assert_eq(n.take_actions()[0].mode, mc.nav_state_from_param(10))
}

#: ManualControlTest GestureTest.ArmingGesture, DisarmGesture and KillGesture.
fn test_gestures() -> void {
    let m = _module()
    var t = T0 + 100000
    _rc(m, t, 0.0, 0.0, 1.0, -0.9)
    m.process(t)
    assert_eq(m.take_actions().len(), 0)
    t += 500000
    _rc(m, t, 0.0, 0.0, 1.0, -0.9)
    m.process(t)
    t += 600000
    _rc(m, t, 0.0, 0.0, 1.0, -0.9)
    m.process(t)
    assert_eq(m.take_actions()[0].action, mc.ACTION_ARM)
    let d = _module()
    t = T0 + 100000
    _rc(d, t, 0.0, 0.0, -1.0, -0.9)
    d.process(t)
    t += 1100000
    _rc(d, t, 0.0, 0.0, -1.0, -0.9)
    d.process(t)
    assert_eq(d.take_actions()[0].action, mc.ACTION_DISARM)
    let k = _module()
    t = T0 + 100000
    _rc(k, t, 1.0, -1.0, -1.0, -0.9)
    k.process(t)
    assert_near(k.setpoint.throttle, -1.0, 1e-7)
    assert_near(k.setpoint.roll, 0.0, 1e-7)
    assert_eq(k.take_actions().len(), 0)
    t += 600000
    _rc(k, t, 1.0, -1.0, -1.0, -0.9)
    k.process(t)
    assert_eq(k.take_actions()[0].action, mc.ACTION_KILL)
}

#: MavlinkReceiver::handle_message_manual_control: x/y/r over 1000, z from [0, 1000] to [-1, 1], out of range is 0.
fn test_from_mavlink() -> void {
    let m = mc.from_mavlink(5, 1000, -500, 500, 2000, 3, 1, 255, 190)
    assert_eq(m.pitch, 1.0)
    assert_eq(m.roll, -0.5)
    assert_eq(m.throttle, 0.0)
    assert_eq(m.yaw, 0.0)
    assert_eq(m.data_source, 3)
    assert_eq(m.buttons, 3)
    assert_true(m.valid)
}

#: Two runs at the same time (two samples in one MAVLink batch): MovingDiff returns NaN for dt 0, which never counts
#: as stick movement (PX4: `fabsf(NAN) > threshold` is false).
fn test_same_time_runs_do_not_raise() -> void {
    let m = _module()
    _rc(m, T0, 0.5, 0.5, 0.0, 0.0)
    m.process(T0)
    _rc(m, T0, 0.6, 0.5, 0.0, 0.0)
    m.process(T0)
    assert_true(m.setpoint.valid)
    assert_false(m.setpoint.sticks_moving)
}
