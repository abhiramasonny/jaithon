#: The failure detector against PX4's own unit tests, case for case: FailureDetectorTiltTest.cpp (multicopter
#: cases) and FailureDetectorAltitudeLossTest.cpp (same fixtures, steps, setpoints and expected flags).
import std.math as math
from std.test import assert_true, assert_false
from jaipx4.paramstore import ParamStore
from jaipx4.failure_detector import FailureDetector, FailureDetectorInputs
from jaipx4.topics import VehicleAttitude, VehicleAttitudeSetpoint, VehicleLocalPosition, VehicleControlMode

fn _tilt(angle_deg: float, direction_deg: float = 0.0) -> list[float] {
    let a = math.radians(angle_deg) / 2.0
    let d = math.radians(direction_deg)
    return [math.cos(a), math.sin(a) * math.cos(d), math.sin(a) * math.sin(d), 0.0]
}

fn _euler(roll: float, pitch: float, yaw: float) -> list[float] {
    let cr = math.cos(roll / 2.0)
    let sr = math.sin(roll / 2.0)
    let cp = math.cos(pitch / 2.0)
    let sp = math.sin(pitch / 2.0)
    let cy = math.cos(yaw / 2.0)
    let sy = math.sin(yaw / 2.0)
    return [
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ]
}

let LEVEL: list[float] = [1.0, 0.0, 0.0, 0.0]

class TiltFixture {
    pub var fd: FailureDetector
    pub var p: ParamStore
    pub var t: int
    pub var mode: VehicleControlMode
    pub var lpos: VehicleLocalPosition
    pub var fi: FailureDetectorInputs

    pub fn init(self) {
        self.p = ParamStore()
        self.set_params(60.0, 0.1)
        self.fd = FailureDetector(self.p)
        self.t = 10000000
        self.mode = VehicleControlMode()
        self.lpos = VehicleLocalPosition()
        self.fi = FailureDetectorInputs()
    }

    pub fn set_params(self, max_deg: float, trigger_s: float) -> void {
        let _a = self.p.set("FD_TILT_ERROR", max_deg)
        let _b = self.p.set("FD_TILT_ERROR_T", trigger_s)
    }

    pub fn update(
        self,
        q: list[float],
        q_sp: list[float] = LEVEL,
        sp_age: int = 0,
        control: bool = true
    ) -> bool {
        self.t += 10000
        let sp = VehicleAttitudeSetpoint()
        sp.timestamp = self.t - sp_age
        sp.q_d = q_sp
        let att = VehicleAttitude()
        att.timestamp = self.t
        att.q = q
        self.mode.flag_control_attitude_enabled = control
        let _c = self.fd.update(self.t, self.mode, att, sp, self.lpos, self.fi)
        return self.fd.tilt
    }

    pub fn after_trigger(self, q: list[float], q_sp: list[float] = LEVEL, sp_age: int = 0) -> bool {
        let _u = self.update(q, q_sp, sp_age)
        self.t += 150000
        return self.update(q, q_sp, sp_age)
    }

    pub fn reset(self) -> void { let _u = self.update(LEVEL, LEVEL, 0, false) }
}

fn test_tilt_no_trigger_when_level() -> void {
    let f = TiltFixture()
    assert_false(f.after_trigger(LEVEL))
}

fn test_tilt_threshold_in_all_directions() -> void {
    let f = TiltFixture()
    var d = 0.0
    while d < 360.0 {
        f.reset()
        assert_false(f.after_trigger(_tilt(59.0, d)))
        f.reset()
        assert_true(f.after_trigger(_tilt(61.0, d)))
        d += 45.0
    }
}

fn test_tilt_combined_roll_and_pitch() -> void {
    let f = TiltFixture()
    assert_false(f.after_trigger(_euler(math.radians(44.0), math.radians(44.0), 0.0)))
    f.reset()
    assert_true(f.after_trigger(_euler(math.radians(46.0), math.radians(46.0), 0.0)))
}

fn test_tilt_upside_down_and_yaw_ignored() -> void {
    let f = TiltFixture()
    assert_true(f.after_trigger(_tilt(180.0)))
    f.reset()
    assert_false(f.after_trigger(_euler(0.0, 0.0, math.PI), LEVEL))
    assert_false(
        f.after_trigger(
            _euler(math.radians(30.0), 0.0, math.PI),
            _euler(math.radians(30.0), 0.0, 0.0)
        )
    )
}

fn test_tilt_error_relative_to_setpoint() -> void {
    let f = TiltFixture()
    assert_false(f.after_trigger(_tilt(80.0), _tilt(80.0)))
    assert_false(f.after_trigger(_tilt(130.0), _tilt(80.0)))
    assert_false(f.after_trigger(_tilt(139.0), _tilt(80.0)))
    f.reset()
    assert_true(f.after_trigger(_tilt(141.0), _tilt(80.0)))
    f.reset()
    assert_false(f.after_trigger(LEVEL, _tilt(59.0, 90.0)))
    f.reset()
    assert_true(f.after_trigger(LEVEL, _tilt(61.0, 90.0)))
    f.reset()
    assert_true(f.after_trigger(_tilt(50.0, 0.0), _tilt(50.0, 90.0)))
}

fn test_tilt_stale_setpoint_falls_back_to_level() -> void {
    let f = TiltFixture()
    assert_false(f.after_trigger(_tilt(80.0), _tilt(80.0), 400000))
    assert_true(f.after_trigger(_tilt(80.0), _tilt(80.0), 600000))
    f.reset()
    assert_false(f.after_trigger(_tilt(59.0), _tilt(80.0), 600000))
}

fn test_tilt_disabled() -> void {
    let f = TiltFixture()
    f.set_params(-1.0, 0.1)
    assert_false(f.after_trigger(_tilt(180.0)))
    f.set_params(0.0, 0.1)
    assert_false(f.after_trigger(_tilt(180.0)))
}

fn test_tilt_trigger_time_and_restart() -> void {
    let f = TiltFixture()
    f.set_params(60.0, 0.5)
    assert_false(f.update(_tilt(90.0)))
    f.t += 480000
    assert_false(f.update(_tilt(90.0)))
    assert_true(f.update(_tilt(90.0)))
    let g = TiltFixture()
    g.set_params(60.0, 0.5)
    assert_false(g.update(_tilt(90.0)))
    g.t += 470000
    assert_false(g.update(_tilt(90.0)))
    assert_false(g.update(_tilt(59.0)))
    assert_false(g.update(_tilt(90.0)))
    g.t += 480000
    assert_false(g.update(_tilt(90.0)))
    assert_true(g.update(_tilt(90.0)))
}

fn test_tilt_clears_immediately_and_resets_without_attitude_control() -> void {
    let f = TiltFixture()
    assert_true(f.after_trigger(_tilt(90.0)))
    assert_false(f.update(_tilt(59.0)))
    let g = TiltFixture()
    g.set_params(60.0, 0.5)
    assert_false(g.update(_tilt(90.0)))
    g.t += 470000
    assert_false(g.update(_tilt(90.0)))
    assert_false(g.update(_tilt(90.0), LEVEL, 0, false))
    assert_false(g.update(_tilt(90.0)))
}

class AltFixture {
    pub var fd: FailureDetector
    pub var p: ParamStore
    pub var t: int
    pub var mode: VehicleControlMode
    pub var att: VehicleAttitude
    pub var sp: VehicleAttitudeSetpoint
    pub var fi: FailureDetectorInputs

    pub fn init(self) {
        self.p = ParamStore()
        self.set_params(5.0, 0.0)
        self.fd = FailureDetector(self.p)
        self.t = 1000000
        self.mode = VehicleControlMode()
        self.mode.flag_control_attitude_enabled = true
        self.mode.flag_control_altitude_enabled = true
        self.att = VehicleAttitude()
        self.sp = VehicleAttitudeSetpoint()
        self.fi = FailureDetectorInputs()
    }

    pub fn set_params(self, threshold: float, trigger_s: float) -> void {
        let _a = self.p.set("FD_ALT_LOSS", threshold)
        let _b = self.p.set("FD_ALT_LOSS_T", trigger_s)
    }

    pub fn update(
        self,
        z: float,
        sp_z: float,
        delta_z: float = 0.0,
        reset_counter: int = 0,
        sp_vz: float = 0.0,
        publish_sp: bool = true,
        vz: float = 0.0
    ) -> bool {
        self.t += 1000000
        let l = VehicleLocalPosition()
        l.timestamp = self.t
        l.z = z
        l.z_valid = true
        l.vz = vz
        l.v_z_valid = true
        l.delta_z = delta_z
        l.z_reset_counter = reset_counter
        if publish_sp {
            self.fi.lpos_sp_time = self.t
            self.fi.lpos_sp_z = sp_z
            self.fi.lpos_sp_vz = sp_vz
        }
        let _c = self.fd.update(self.t, self.mode, self.att, self.sp, l, self.fi)
        return self.fd.alt
    }

    pub fn vel(self, z: float, sp_vz: float) -> bool {
        return self.update(z, math.NAN, 0.0, 0, sp_vz)
    }

    pub fn pos_only(self, z: float) -> bool {
        return self.update(z, math.NAN, 0.0, 0, math.NAN, false)
    }
}

fn test_alt_disabled_above_setpoint_and_within_threshold() -> void {
    let f = AltFixture()
    f.set_params(0.0, 0.0)
    assert_false(f.update(-90.0, -100.0))
    let g = AltFixture()
    assert_false(g.update(-105.0, -100.0))
    let h = AltFixture()
    assert_false(h.update(-97.0, -100.0))
}

fn test_alt_trigger_after_sustained_drop_and_ratchet() -> void {
    let f = AltFixture()
    assert_false(f.update(-97.0, -100.0))
    assert_false(f.update(-95.0, -100.0))
    assert_false(f.update(-93.0, -100.0))
    assert_true(f.update(-91.0, -100.0))
    let g = AltFixture()
    assert_false(g.update(-96.0, -100.0))
    assert_false(g.update(-94.0, -100.0))
    assert_false(g.update(-96.0, -100.0))
    assert_false(g.update(-95.0, -100.0))
    assert_true(g.update(-90.0, -100.0))
}

fn test_alt_reset_above_setpoint_ekf_reset_and_setpoint_jump() -> void {
    let f = AltFixture()
    assert_false(f.update(-97.0, -100.0))
    assert_true(f.update(-91.0, -100.0))
    assert_false(f.update(-101.0, -100.0))
    assert_false(f.update(-97.0, -100.0))
    assert_false(f.update(-95.0, -100.0))
    let g = AltFixture()
    assert_false(g.update(-97.0, -100.0))
    assert_false(g.update(-91.0, -100.0, 6.0, 1))
    let h = AltFixture()
    assert_false(h.update(-97.0, -100.0))
    assert_false(h.update(-97.0, -110.0))
    assert_false(h.update(-97.0, -110.0))
}

fn test_alt_velocity_setpoints() -> void {
    let f = AltFixture()
    assert_false(f.vel(-100.0, -2.0))
    assert_false(f.vel(-102.0, -2.0))
    assert_false(f.vel(-99.0, -2.0))
    assert_true(f.vel(-96.0, -2.0))
    let g = AltFixture()
    assert_false(g.vel(-100.0, 0.0))
    assert_false(g.vel(-97.0, 0.0))
    assert_true(g.vel(-94.0, 0.0))
    let h = AltFixture()
    var z = -100.0
    while z <= -85.0 {
        assert_false(h.vel(z, 3.0))
        z += 3.0
    }
    let k = AltFixture()
    assert_false(k.vel(-100.0, 3.0))
    assert_false(k.vel(-99.0, 3.0))
    assert_false(k.vel(-98.0, 3.0))
    assert_false(k.vel(-97.0, 0.0))
    assert_false(k.vel(-93.0, 0.0))
    let m = AltFixture()
    assert_false(m.vel(-100.0, 1.0))
    assert_false(m.vel(-94.0, 1.0))
    assert_true(m.vel(-88.0, 1.0))
}

fn test_alt_without_setpoints_and_reset_without_height_target() -> void {
    let f = AltFixture()
    assert_false(f.update(-100.0, math.NAN, 0.0, 0, math.NAN))
    assert_false(f.update(-80.0, math.NAN, 0.0, 0, math.NAN))
    let g = AltFixture()
    assert_false(g.vel(-100.0, 0.0))
    assert_false(g.update(-94.0, math.NAN, 6.0, 1, 0.0))
}

fn test_alt_climb_hold_descend_climb_sequences() -> void {
    let f = AltFixture()
    assert_false(f.vel(-100.0, -5.0))
    assert_false(f.vel(-105.0, -5.0))
    assert_false(f.vel(-110.0, -5.0))
    assert_false(f.update(-110.0, -110.0))
    assert_false(f.vel(-110.0, 5.0))
    assert_false(f.vel(-105.0, 5.0))
    assert_false(f.vel(-100.0, 5.0))
    assert_false(f.vel(-102.0, -2.0))
    assert_false(f.vel(-104.0, -2.0))
    assert_false(f.vel(-101.0, -2.0))
    assert_true(f.vel(-98.0, -2.0))
    let g = AltFixture()
    assert_false(g.vel(-110.0, -5.0))
    assert_false(g.vel(-110.0, 0.0))
    assert_false(g.vel(-105.0, 5.0))
    assert_false(g.vel(-100.0, 5.0))
    assert_false(g.vel(-104.0, -2.0))
    assert_false(g.vel(-104.0, 0.0))
    assert_true(g.vel(-98.0, 0.0))
}

fn test_alt_stale_setpoint_and_falls_with_setpoint() -> void {
    let f = AltFixture()
    assert_false(f.vel(-100.0, 3.0))
    assert_false(f.vel(-97.0, 3.0))
    assert_false(f.pos_only(-94.0))
    assert_true(f.pos_only(-91.0))
    let g = AltFixture()
    assert_false(g.update(-100.0, -100.5, 0.0, 0, 0.0, true, 0.0))
    assert_false(g.update(-97.0, -97.5, 0.0, 0, 0.0, true, 3.0))
    assert_true(g.update(-94.0, -94.5, 0.0, 0, 0.0, true, 3.0))
    let h = AltFixture()
    assert_false(h.update(-100.0, -100.5, 0.0, 0, 0.0, true, 0.0))
    assert_false(h.update(-97.0, -96.5, 0.0, 0, 0.0, true, 3.0))
    assert_true(h.update(-94.0, -94.5, 0.0, 0, 0.0, true, 3.0))
    let k = AltFixture()
    for i in 0..6 {
        let s = 6.0 * float(i)
        assert_false(k.update(-100.0 + s, -99.5 + s, 0.0, 0, 3.0, true, 6.0))
    }
    assert_true(k.update(-64.0, -63.5, 0.0, 0, 3.0, true, 6.0))
}
