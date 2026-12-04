#: PX4's manual_control module (src/modules/manual_control): ManualControlSelector with COM_RC_IN_MODE, stick arm,
#: disarm and kill gestures, MovingDiff stick override detection, RC switch actions, and `manual_control_setpoint`.
import std.math as math
from std.linalg import round32
import .ieee as ie
from .paramstore import ParamStore
from .hysteresis import Hysteresis, diff_as_float

pub const SOURCE_UNKNOWN: int = 0
pub const SOURCE_RC: int = 1
pub const SOURCE_MAVLINK_0: int = 2

pub const ACTION_DISARM: int = 0
pub const ACTION_ARM: int = 1
pub const ACTION_TOGGLE_ARMING: int = 2
pub const ACTION_UNKILL: int = 3
pub const ACTION_KILL: int = 4
pub const ACTION_SWITCH_MODE: int = 5
pub const ACTION_VTOL_TRANSITION_TO_MULTICOPTER: int = 6
pub const ACTION_VTOL_TRANSITION_TO_FIXEDWING: int = 7
pub const ACTION_TERMINATION: int = 8

pub const SOURCE_STICK_GESTURE: int = 0
pub const SOURCE_RC_SWITCH: int = 1
pub const SOURCE_RC_BUTTON: int = 2
pub const SOURCE_RC_MODE_SLOT: int = 3

pub const SWITCH_POS_NONE: int = 0
pub const SWITCH_POS_ON: int = 1
pub const SWITCH_POS_MIDDLE: int = 2
pub const SWITCH_POS_OFF: int = 3

const MAX_MANUAL_INPUT_COUNT: int = 3
const MIN_SIGN_CONSECUTIVE: int = 3
const FLT_EPS: float = 1.1920928955078125e-07

fn _r(x: float) -> float { return round32(x) }

#: `manual_control_setpoint` (also `manual_control_input`).
pub class ManualControlSetpoint {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var valid: bool
    pub var data_source: int
    pub var source_system_id: int
    pub var source_component_id: int
    pub var roll: float
    pub var pitch: float
    pub var yaw: float
    pub var throttle: float
    pub var flaps: float
    pub var aux: list[float]
    pub var sticks_moving: bool
    pub var buttons: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.valid = false
        self.data_source = SOURCE_UNKNOWN
        self.source_system_id = 0
        self.source_component_id = 0
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.throttle = 0.0
        self.flaps = 0.0
        self.aux = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.sticks_moving = false
        self.buttons = 0
    }

    #: A field-by-field copy.
    pub fn copy(self) -> ManualControlSetpoint {
        let c = ManualControlSetpoint()
        c.timestamp = self.timestamp
        c.timestamp_sample = self.timestamp_sample
        c.valid = self.valid
        c.data_source = self.data_source
        c.source_system_id = self.source_system_id
        c.source_component_id = self.source_component_id
        c.roll = self.roll
        c.pitch = self.pitch
        c.yaw = self.yaw
        c.throttle = self.throttle
        c.flaps = self.flaps
        c.aux = self.aux.copy()
        c.sticks_moving = self.sticks_moving
        c.buttons = self.buttons
        return c
    }
}

#: `manual_control_switches` (from rc_update; positions `SWITCH_POS_*`, `mode_slot` 0 to 6).
pub class ManualControlSwitches {
    pub var timestamp_sample: int
    pub var mode_slot: int
    pub var arm_switch: int
    pub var return_switch: int
    pub var loiter_switch: int
    pub var offboard_switch: int
    pub var kill_switch: int
    pub var termination_switch: int
    pub var gear_switch: int
    pub var transition_switch: int

    pub fn init(self) {
        self.timestamp_sample = 0
        self.mode_slot = 0
        self.arm_switch = 0
        self.return_switch = 0
        self.loiter_switch = 0
        self.offboard_switch = 0
        self.kill_switch = 0
        self.termination_switch = 0
        self.gear_switch = 0
        self.transition_switch = 0
    }
}

#: `action_request`: an arm, disarm, kill or mode request for the commander.
pub class ActionRequest {
    pub var timestamp: int
    pub var action: int
    pub var source: int
    pub var mode: int

    pub fn init(self, timestamp: int, action: int, source: int, mode: int) {
        self.timestamp = timestamp
        self.action = action
        self.source = source
        self.mode = mode
    }
}

#: The MANUAL_CONTROL message as MavlinkReceiver::handle_message_manual_control turns it into `manual_control_input`.
pub fn from_mavlink(
    now: int,
    x: int,
    y: int,
    z: int,
    r: int,
    buttons: int,
    instance: int,
    sysid: int,
    compid: int
) -> ManualControlSetpoint {
    let m = ManualControlSetpoint()
    if x >= -1000 and x <= 1000 { m.pitch = _r(float(x) / 1000.0) }
    if y >= -1000 and y <= 1000 { m.roll = _r(float(y) / 1000.0) }
    if z >= 0 and z <= 1000 { m.throttle = _r(_r(float(z) / 500.0) - 1.0) }
    if r >= -1000 and r <= 1000 { m.yaw = _r(float(r) / 1000.0) }
    m.buttons = buttons
    m.data_source = SOURCE_MAVLINK_0 + instance
    m.source_system_id = sysid
    m.source_component_id = compid
    m.timestamp = now
    m.timestamp_sample = now
    m.valid = true
    return m
}

fn _is_rc(s: int) -> bool { return s == SOURCE_RC }

fn _is_mavlink(s: int) -> bool { return s >= SOURCE_MAVLINK_0 and s <= SOURCE_MAVLINK_0 + 5 }

#: ManualControlSelector: picks one input by COM_RC_IN_MODE and times it out.
pub class ManualControlSelector {
    pub var setpoint: ManualControlSetpoint
    pub var instance: int
    pub var rc_in_mode: int
    pub var timeout: int
    var first_valid_source: int

    pub fn init(self) {
        self.setpoint = ManualControlSetpoint()
        self.instance = -1
        self.rc_in_mode = 4
        self.timeout = 0
        self.first_valid_source = SOURCE_UNKNOWN
    }

    #: `updateValidityOfChosenInput`.
    pub fn update_validity(self, now: int) -> void {
        if not self._input_valid(self.setpoint, now) {
            self.setpoint.valid = false
            self.instance = -1
        }
    }

    #: `updateWithNewInputSample`.
    pub fn update_with_sample(self, now: int, input: ManualControlSetpoint, instance: int) -> void {
        self.update_validity(now)
        if self._input_valid(input, now) {
            self.setpoint = input.copy()
            self.setpoint.valid = true
            self.setpoint.timestamp = now
            self.instance = instance
            if self.first_valid_source == SOURCE_UNKNOWN {
                self.first_valid_source = self.setpoint.data_source
            }
        }
    }

    fn _input_valid(self, input: ManualControlSetpoint, now: int) -> bool {
        let fresh = now < input.timestamp_sample + self.timeout
        let s = input.data_source
        let cur = self.setpoint
        let m = self.rc_in_mode
        var matches = false
        if m == 0 {
            matches = _is_rc(s)
        } elif m == 1 {
            matches = _is_mavlink(s) and (s == cur.data_source or not cur.valid)
        } elif m == 2 {
            matches = s == cur.data_source or not cur.valid
        } elif m == 3 {
            matches = s == self.first_valid_source or self.first_valid_source == SOURCE_UNKNOWN
        } elif m == 5 {
            matches = not cur.valid or s <= cur.data_source
        } elif m == 6 {
            matches = not cur.valid or
                _is_rc(s) and _is_rc(cur.data_source) or
                _is_mavlink(s) and (_is_rc(cur.data_source) or s <= cur.data_source)
        } elif m == 7 {
            matches = not cur.valid or
                _is_rc(s) or
                _is_mavlink(s) and _is_mavlink(cur.data_source) and s >= cur.data_source
        } elif m == 8 {
            matches = not cur.valid or s >= cur.data_source
        }
        return fresh and input.valid and matches
    }
}

#: PX4 `MovingDiff`: a 50 ms low-passed derivative of one stick and its same-sign run length (float32).
pub class MovingDiff {
    pub var alpha: float
    pub var state: float
    pub var last_value: float
    pub var last_sign: int
    pub var consecutive_same_sign: int

    pub fn init(self) {
        self.alpha = 0.0
        self.state = 0.0
        self.last_value = math.NAN
        self.last_sign = 0
        self.consecutive_same_sign = 0
    }

    #: The filtered derivative after `value` arrived `dt_s` after the last one (NaN for a NaN or zero dt).
    pub fn update(self, value: float, dt_s: float) -> float {
        if not ie.finite(value) or dt_s < FLT_EPS { return math.NAN }
        let den = _r(0.05000000074505806 + dt_s)
        if den > FLT_EPS { self.alpha = _r(dt_s / den) }
        if ie.finite(self.last_value) {
            let d = _r(_r(value - self.last_value) / dt_s)
            self.state = _r(self.state + _r(self.alpha * _r(d - self.state)))
            let s = if d > 0.0 { 1 } elif d < 0.0 { -1 } else { 0 }
            if s != 0 {
                if s == self.last_sign and self.consecutive_same_sign < 255 {
                    self.consecutive_same_sign += 1
                } else {
                    self.consecutive_same_sign = 1
                }
                self.last_sign = s
            }
        }
        self.last_value = value
        return self.state
    }

    #: `reset`.
    pub fn reset(self) -> void {
        self.state = 0.0
        self.last_value = math.NAN
        self.last_sign = 0
        self.consecutive_same_sign = 0
    }
}

#: `ManualControl::navStateFromParam` (COM_FLTMODEn to nav state, -1 unassigned).
pub fn nav_state_from_param(v: int) -> int {
    let table = [0, 1, 2, 3, 4, 5, 10, 14, 15, 6, 17, 18, 19, 20, 21, 22, 8, 9]
    if v >= 0 and v < table.len() { return table[v] }
    if v >= 100 and v <= 107 { return 23 + (v - 100) }
    return -1
}

#: The manual_control module: feed inputs and switches, `process(now)` on each scheduled run, then collect
#: `published` (manual_control_setpoint publications) and `actions`.
pub class ManualControl {
    pub var selector: ManualControlSelector
    pub var setpoint: ManualControlSetpoint
    #: Count of manual_control_setpoint publications.
    pub var generation: int
    pub var actions: list[ActionRequest]
    pub var armed: bool
    pub var next_run: int
    var p: ParamStore
    var pversion: int
    var inputs: list[ManualControlSetpoint?]
    var input_new: list[bool]
    var callback_instance: int
    var switches: ManualControlSwitches?
    var switches_new: bool
    var prev_switches: ManualControlSwitches
    var prev_switches_init: bool
    var published_invalid_once: bool
    var last_loop: int
    var arm_h: Hysteresis
    var disarm_h: Hysteresis
    var kill_h: Hysteresis
    var button_h: Hysteresis
    var diffs: list[MovingDiff]
    var arm_gesture: bool

    pub fn init(self, p: ParamStore) {
        self.p = p
        self.pversion = -1
        self.selector = ManualControlSelector()
        self.setpoint = ManualControlSetpoint()
        self.generation = 0
        self.actions = []
        self.armed = false
        self.next_run = 0
        self.inputs = [null, null, null]
        self.input_new = [false, false, false]
        self.callback_instance = -1
        self.switches = null
        self.switches_new = false
        self.prev_switches = ManualControlSwitches()
        self.prev_switches_init = false
        self.published_invalid_once = false
        self.last_loop = 0
        self.arm_h = Hysteresis(false)
        self.disarm_h = Hysteresis(false)
        self.kill_h = Hysteresis(false)
        self.button_h = Hysteresis(false)
        self.diffs = [MovingDiff(), MovingDiff(), MovingDiff(), MovingDiff()]
        self.arm_gesture = true
        self._params()
    }

    fn _params(self) -> void {
        if self.pversion == self.p.version { return }
        self.pversion = self.p.version
        self.arm_h.set_hysteresis_time_from(false, 1000000)
        self.disarm_h.set_hysteresis_time_from(false, 1000000)
        self.button_h.set_hysteresis_time_from(false, 1000000)
        self.kill_h.set_hysteresis_time_from(
            false,
            int(max(self.p.get("MAN_KILL_GEST_T"), 0.0) * 1e6)
        )
        self.selector.rc_in_mode = self.p.get_int("COM_RC_IN_MODE")
        self.selector.timeout = int(_r(_r(self.p.get("COM_RC_LOSS_T")) * 1e6))
        self.arm_gesture = self.p.get_bool("MAN_ARM_GESTURE")
        if self.arm_gesture and self.p.get_int("RC_MAP_ARM_SW") > 0 {
            let _s = self.p.set("MAN_ARM_GESTURE", 0.0)
            self.arm_gesture = false
            self.pversion = self.p.version
        }
        if self.arm_gesture and self.p.get_int("MC_AIRMODE") == 2 {
            let _s = self.p.set("MC_AIRMODE", 1.0)
            self.pversion = self.p.version
        }
    }

    #: A new `manual_control_input` sample on `instance` (0 to 2); true when it should run now (its callback is set).
    pub fn input(self, instance: int, m: ManualControlSetpoint) -> bool {
        self.inputs[instance] = m
        self.input_new[instance] = true
        return instance == self.callback_instance
    }

    #: A new `manual_control_switches` sample.
    pub fn switches_input(self, s: ManualControlSwitches) -> void {
        self.switches = s
        self.switches_new = true
    }

    fn _action(self, now: int, action: int, source: int, mode: int = -1) -> void {
        if action == ACTION_SWITCH_MODE and mode < 0 { return }
        self.actions.push(ActionRequest(now, action, source, mode))
    }

    fn _publish(self, now: int) -> void {
        self.setpoint = self.selector.setpoint.copy()
        self.generation += 1
    }

    #: `Run`/`processInput` at `now`; the next timeout run is 200 ms later.
    pub fn process(self, now: int) -> void {
        self._params()
        let sel = self.selector
        sel.update_validity(now)
        for i in 0..MAX_MANUAL_INPUT_COUNT {
            let m = self.inputs[i]
            if self.input_new[i] and m is not null {
                self.input_new[i] = false
                sel.update_with_sample(now, m, i)
            }
        }
        if sel.setpoint.valid {
            self.published_invalid_once = false
            self._stick_arming(sel.setpoint)
            if self._kill_gesture(sel.setpoint, now) {
                sel.setpoint.roll = 0.0
                sel.setpoint.pitch = 0.0
                sel.setpoint.throttle = -1.0
                sel.setpoint.yaw = 0.0
            }
            let dt_s = _r(_r(diff_as_float(now, self.last_loop)) / 1e6)
            let thr = _r(self.p.get("MAN_OVERRIDE_SPD"))
            let s = sel.setpoint
            let vals = [s.roll, s.pitch, s.yaw, s.throttle]
            var moving = false
            if thr >= 0.0 {
                for k in 0..4 {
                    let d = self.diffs[k]
                    if ie.gt(abs(d.update(vals[k], dt_s)), thr) and
                        d.consecutive_same_sign >= MIN_SIGN_CONSECUTIVE {
                        moving = true
                        break
                    }
                }
            }
            s.sticks_moving = moving
            s.timestamp = now
            self._publish(now)
            self.callback_instance = sel.instance
        } else {
            if not self.published_invalid_once {
                self.published_invalid_once = true
                self._publish(now)
            }
            for d in self.diffs { d.reset() }
            self.arm_h.set_state_and_update(false, now)
            self.disarm_h.set_state_and_update(false, now)
            self.kill_h.set_state_and_update(false, now)
            self.button_h.set_state_and_update(false, now)
        }
        self._switches(now)
        self.last_loop = now
        self.next_run = now + 200000
    }

    fn _stick_arming(self, s: ManualControlSetpoint) -> void {
        let centered = abs(s.pitch) < 0.10000000149011612 and abs(s.roll) < 0.10000000149011612
        let low_right = s.throttle < -0.800000011920929 and s.yaw > 0.8999999761581421
        let prev_arm = self.arm_h.state
        self.arm_h.set_state_and_update(low_right and centered, s.timestamp)
        if self.arm_gesture and not prev_arm and self.arm_h.state {
            self._action(s.timestamp, ACTION_ARM, SOURCE_STICK_GESTURE)
        }
        let low_left = s.throttle < -0.800000011920929 and s.yaw < -0.8999999761581421
        let prev_disarm = self.disarm_h.state
        self.disarm_h.set_state_and_update(low_left and centered, s.timestamp)
        if self.arm_gesture and not prev_disarm and self.disarm_h.state {
            self._action(s.timestamp, ACTION_DISARM, SOURCE_STICK_GESTURE)
        }
    }

    fn _kill_gesture(self, s: ManualControlSetpoint, now: int) -> bool {
        if not self.p.get("MAN_KILL_GEST_T") > 0.0 { return false }
        let right = s.pitch < -0.8999999761581421 and s.roll > 0.8999999761581421
        let left = s.throttle < -0.800000011920929 and s.yaw < -0.8999999761581421
        let gesture = right and left
        let prev = self.kill_h.state
        self.kill_h.set_state_and_update(gesture, s.timestamp)
        if not prev and self.kill_h.state { self._action(now, ACTION_KILL, SOURCE_STICK_GESTURE) }
        return gesture
    }

    fn _mode_slot(self, now: int, slot: int) -> void {
        if slot >= 1 and slot <= 6 {
            let mode = nav_state_from_param(self.p.get_int(f"COM_FLTMODE{slot}"))
            self._action(now, ACTION_SWITCH_MODE, SOURCE_RC_MODE_SLOT, mode)
        }
    }

    fn _switches(self, now: int) -> void {
        let updated = self.switches_new
        self.switches_new = false
        let sel = self.selector.setpoint
        let sw = self.switches
        if not (sel.valid and sel.data_source == SOURCE_RC) {
            self.prev_switches_init = false
            return
        }
        if not updated or sw is null { return }
        let prev = self.prev_switches
        if self.prev_switches_init {
            if sw.mode_slot != prev.mode_slot { self._mode_slot(now, sw.mode_slot) }
            if self.p.get_bool("COM_ARM_SWISBTN") {
                let before = self.button_h.state
                self.button_h.set_state_and_update(sw.arm_switch == SWITCH_POS_ON, now)
                if not before and self.button_h.state {
                    self._action(now, ACTION_TOGGLE_ARMING, SOURCE_RC_BUTTON)
                }
            } elif sw.arm_switch != prev.arm_switch {
                if sw.arm_switch == SWITCH_POS_ON {
                    self._action(now, ACTION_ARM, SOURCE_RC_SWITCH)
                } elif sw.arm_switch == SWITCH_POS_OFF {
                    self._action(now, ACTION_DISARM, SOURCE_RC_SWITCH)
                }
            }
            let mode_switches = [
                (sw.return_switch, prev.return_switch, 5),
                (sw.loiter_switch, prev.loiter_switch, 4),
                (sw.offboard_switch, prev.offboard_switch, 14),
            ]
            for (cur, old, nav) in mode_switches {
                if cur != old {
                    if cur == SWITCH_POS_ON {
                        self._action(now, ACTION_SWITCH_MODE, SOURCE_RC_SWITCH, nav)
                    } elif cur == SWITCH_POS_OFF {
                        self._mode_slot(now, sw.mode_slot)
                    }
                }
            }
            if sw.kill_switch != prev.kill_switch {
                if sw.kill_switch == SWITCH_POS_ON {
                    self._action(now, ACTION_KILL, SOURCE_RC_SWITCH)
                } elif sw.kill_switch == SWITCH_POS_OFF {
                    self._action(now, ACTION_UNKILL, SOURCE_RC_SWITCH)
                }
            }
            if sw.termination_switch != prev.termination_switch and
                sw.termination_switch == SWITCH_POS_ON {
                self._action(now, ACTION_TERMINATION, SOURCE_RC_SWITCH)
            }
            if sw.transition_switch != prev.transition_switch {
                if sw.transition_switch == SWITCH_POS_ON {
                    self._action(now, ACTION_VTOL_TRANSITION_TO_FIXEDWING, SOURCE_RC_SWITCH)
                } elif sw.transition_switch == SWITCH_POS_OFF {
                    self._action(now, ACTION_VTOL_TRANSITION_TO_MULTICOPTER, SOURCE_RC_SWITCH)
                }
            }
        } elif not self.armed {
            self._mode_slot(now, sw.mode_slot)
        }
        self.prev_switches = sw
        self.prev_switches_init = true
    }

    #: Action requests since the last call, cleared.
    pub fn take_actions(self) -> list[ActionRequest] {
        let a = self.actions
        self.actions = []
        return a
    }
}
