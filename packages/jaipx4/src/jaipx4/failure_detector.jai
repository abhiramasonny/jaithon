#: PX4's commander failure detector (src/modules/commander/failure_detector/FailureDetector.cpp): tilt against the
#: attitude setpoint (FD_TILT_ERROR), altitude loss (FD_ALT_LOSS) and imbalanced propeller (FD_IMB_PROP_THR).
import std.math as math
import .ieee as ie
from .hysteresis import Hysteresis
from .paramstore import ParamStore
from .topics import VehicleAttitude, VehicleAttitudeSetpoint, VehicleLocalPosition, VehicleControlMode

const ALT_LOSS_SP_TIMEOUT: int = 500000
const ALT_LOSS_DESCENT_MARGIN: float = 2.0
const IMB_PROP_TAU_US: float = 5000000.0

#: What the detector reads besides attitude and local position: the local position setpoint and the selected
#: accelerometer's `vehicle_imu_status` (device id, timestamp, `var_accel`); `imu_time` 0 means none published.
pub class FailureDetectorInputs {
    pub var lpos_sp_z: float
    pub var lpos_sp_vz: float
    pub var lpos_sp_time: int
    pub var selected_accel_id: int
    pub var imu_accel_id: int
    pub var imu_time: int
    pub var var_accel: list[float]

    pub fn init(self) {
        self.lpos_sp_z = math.NAN
        self.lpos_sp_vz = math.NAN
        self.lpos_sp_time = 0
        self.selected_accel_id = 0
        self.imu_accel_id = 0
        self.imu_time = 0
        self.var_accel = [0.0, 0.0, 0.0]
    }
}

#: The detector's state and its `failure_detector_status` flags.
pub class FailureDetector {
    pub var tilt: bool
    pub var alt: bool
    pub var ext: bool
    pub var battery: bool
    pub var imbalanced_prop: bool
    pub var imbalanced_prop_metric: float
    var p: ParamStore
    var tilt_hyst: Hysteresis
    var alt_hyst: Hysteresis
    var last_att_time: int
    var alt_ref_z: float
    var alt_reset_counter: int
    var alt_time_prev: int
    var imu_time_prev: int
    var imu_time_seen: int

    pub fn init(self, p: ParamStore) {
        self.p = p
        self.tilt = false
        self.alt = false
        self.ext = false
        self.battery = false
        self.imbalanced_prop = false
        self.imbalanced_prop_metric = 0.0
        self.tilt_hyst = Hysteresis(false)
        self.alt_hyst = Hysteresis(false)
        self.last_att_time = 0
        self.alt_ref_z = math.NAN
        self.alt_reset_counter = 0
        self.alt_time_prev = 0
        self.imu_time_prev = 0
        self.imu_time_seen = 0
    }

    fn _value(self) -> int {
        var v = 0
        if self.tilt { v |= 1 }
        if self.alt { v |= 2 }
        if self.ext { v |= 4 }
        if self.battery { v |= 8 }
        if self.imbalanced_prop { v |= 16 }
        return v
    }

    #: `FailureDetector::update` for a multicopter at `now`; returns whether a flag changed.
    pub fn update(
        self,
        now: int,
        mode: VehicleControlMode,
        att: VehicleAttitude,
        att_sp: VehicleAttitudeSetpoint,
        lpos: VehicleLocalPosition,
        fi: FailureDetectorInputs
    ) -> bool {
        let prev = self._value()
        if mode.flag_control_attitude_enabled {
            self._attitude(att, att_sp)
            self._altitude(now, mode, lpos, fi)
        } else {
            self.tilt = false
            self.tilt_hyst.set_state_and_update(false, now)
            self.alt = false
            self.ext = false
            self.alt_ref_z = math.NAN
            self.alt_hyst.set_state_and_update(false, now)
        }
        if self.p.get_int("FD_IMB_PROP_THR") > 0 { self._imbalanced_prop(fi) }
        return self._value() != prev
    }

    fn _attitude(self, att: VehicleAttitude, att_sp: VehicleAttitudeSetpoint) -> void {
        if att.timestamp == self.last_att_time { return }
        self.last_att_time = att.timestamp
        let q = att.q
        var zs = [0.0, 0.0, 1.0]
        if att.timestamp < att_sp.timestamp + 500000 { zs = _dcm_z(att_sp.q_d) }
        let z = _dcm_z(q)
        let dot = z[0] * zs[0] + z[1] * zs[1] + z[2] * zs[2]
        let max_deg = self.p.get("FD_TILT_ERROR")
        var status = false
        if ie.finite(dot) and max_deg > 0.0 {
            let tilt_error = math.acos(max(-1.0, min(1.0, dot)))
            status = tilt_error > math.radians(max_deg)
        }
        self.tilt_hyst.set_hysteresis_time_from(false, int(1e6 * self.p.get("FD_TILT_ERROR_T")))
        self.tilt_hyst.set_state_and_update(status, att.timestamp)
        self.tilt = self.tilt_hyst.state
    }

    fn _altitude(
        self,
        now: int,
        mode: VehicleControlMode,
        lpos: VehicleLocalPosition,
        fi: FailureDetectorInputs
    ) -> void {
        let threshold = self.p.get("FD_ALT_LOSS")
        if threshold < 1.1920929e-07 or not mode.flag_control_altitude_enabled {
            self.alt = false
            self.alt_ref_z = math.NAN
            return
        }
        if lpos.z_reset_counter != self.alt_reset_counter {
            if ie.finite(self.alt_ref_z) { self.alt_ref_z += lpos.delta_z }
            self.alt_reset_counter = lpos.z_reset_counter
        }
        var dt = 0.0
        if self.alt_time_prev > 0 and lpos.timestamp > self.alt_time_prev {
            dt = min(float(lpos.timestamp - self.alt_time_prev) * 1e-6, 1.0)
        }
        self.alt_time_prev = lpos.timestamp
        let fresh = lpos.timestamp < fi.lpos_sp_time + ALT_LOSS_SP_TIMEOUT
        let rate = if fresh and ie.finite(fi.lpos_sp_vz) and ie.gt(fi.lpos_sp_vz, 0.0) {
            fi.lpos_sp_vz + ALT_LOSS_DESCENT_MARGIN
        } else {
            0.0
        }
        var ref_valid = false
        if ie.finite(fi.lpos_sp_z) {
            if ie.gt(lpos.z, fi.lpos_sp_z) or lpos.v_z_valid and ie.gt(lpos.vz, rate) {
                if not ie.finite(self.alt_ref_z) { self.alt_ref_z = lpos.z }
                self.alt_ref_z = _fmin(self.alt_ref_z + rate * dt, lpos.z)
                ref_valid = true
            }
        } elif ie.finite(fi.lpos_sp_vz) {
            if not ie.finite(self.alt_ref_z) { self.alt_ref_z = lpos.z }
            self.alt_ref_z = _fmin(self.alt_ref_z + rate * dt, lpos.z)
            ref_valid = true
        }
        if ref_valid {
            let below = ie.gt(lpos.z - self.alt_ref_z, threshold)
            self.alt_hyst.set_hysteresis_time_from(false, int(1e6 * self.p.get("FD_ALT_LOSS_T")))
            self.alt_hyst.set_state_and_update(below, now)
        } else {
            self.alt_ref_z = math.NAN
            self.alt_hyst.set_state_and_update(false, now)
        }
        self.alt = self.alt_hyst.state
    }

    fn _imbalanced_prop(self, fi: FailureDetectorInputs) -> void {
        let updated = fi.imu_time != self.imu_time_seen
        self.imu_time_seen = fi.imu_time
        if not updated or fi.imu_accel_id == 0 or fi.imu_accel_id != fi.selected_accel_id { return }
        let dt_us = max(10000, min(1000000, fi.imu_time - self.imu_time_prev))
        self.imu_time_prev = fi.imu_time
        let alpha = float(dt_us) / (IMB_PROP_TAU_US + float(dt_us))
        let sx = math.sqrt(max(fi.var_accel[0], 0.0))
        let sy = math.sqrt(max(fi.var_accel[1], 0.0))
        let sz = math.sqrt(max(fi.var_accel[2], 0.0))
        let metric = (sx + sy) / 2.0 - sz
        self.imbalanced_prop_metric += alpha * (metric - self.imbalanced_prop_metric)
        self.imbalanced_prop = self.imbalanced_prop_metric >
            float(self.p.get_int("FD_IMB_PROP_THR"))
    }
}

fn _fmin(a: float, b: float) -> float { return if ie.lt(a, b) { a } else { b } }

fn _dcm_z(q: list[float]) -> list[float] {
    let a = q[0]
    let b = q[1]
    let c = q[2]
    let d = q[3]
    return [2.0 * (a * c + b * d), 2.0 * (c * d - a * b), a * a - b * b - c * c + d * d]
}
