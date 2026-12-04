#: PX4's hover thrust estimator (src/modules/mc_hover_thrust_estimator): ZeroOrderHoverThrustEkf as compiled float32
#: code on one buffer, and MulticopterHoverThrustEstimator's Run() with uORB topic and field names.
from std.linalg import f32, round32
from std.math import fabs, sqrt
from jaipx4.fmath import finite as _finite, lt as _lt, gt as _gt, fmax as _max, constrain as _constrain, nan as _nan
from jaipx4.hysteresis import Hysteresis, elapsed_us, diff_as_float

const ONE_G: f32 = 9.80665

#: EKF slots (ZeroOrderHoverThrustEkf members).
pub const HT_HOVER: int = 0
pub const HT_MIN: int = 1
pub const HT_MAX: int = 2
pub const HT_GATE: int = 3
pub const HT_STATE_VAR: int = 4
pub const HT_PROCESS_VAR: int = 5
pub const HT_ACC_VAR: int = 6
pub const HT_ACC_VAR_SCALE: int = 7
pub const HT_DT: int = 8
pub const HT_INNOV: int = 9
pub const HT_INNOV_VAR: int = 10
pub const HT_RATIO: int = 11
pub const HT_RES_LPF: int = 12
pub const HT_SIGNED_LPF: int = 13

#: Module slots: the local position, thrust setpoint, unallocated thrust and attitude of one sample, two parameters.
pub const HI_VX: int = 14
pub const HI_VY: int = 15
pub const HI_VZ: int = 16
pub const HI_AZ: int = 17
pub const HI_THRUST: int = 18
pub const HI_UNALLOCATED: int = 21
pub const HI_Q: int = 24
pub const HP_VZ_THR: int = 28
pub const HP_VXY_THR: int = 29
pub const HT_SIZE: int = 30

#: Parameters the module reads, PX4 defaults with the 4001_gz_x500 MPC_THR_HOVER.
pub let HOVER_THRUST_PARAMS: dict[str, float] = {
    "HTE_HT_NOISE": 0.0036,
    "HTE_ACC_GATE": 3.0,
    "HTE_HT_ERR_INIT": 0.1,
    "HTE_THR_RANGE": 0.2,
    "HTE_VXY_THR": 10.0,
    "HTE_VZ_THR": 2.0,
    "MPC_THR_HOVER": 0.6,
}

const ARMING_STATE_ARMED: int = 2

#: A fresh EKF buffer with the class's member initializers.
@compile
@ieee
pub fn hte_init(h: list[float]) -> void {
    let hover: f32 = 0.5
    let lo: f32 = 0.1
    let hi: f32 = 0.9
    let gate: f32 = 3.0
    let state_var: f32 = 0.01
    let process_var: f32 = 12.5e-6
    let acc_var: f32 = 5.0
    let dt: f32 = 0.02
    h[HT_HOVER] = hover
    h[HT_MIN] = lo
    h[HT_MAX] = hi
    h[HT_GATE] = gate
    h[HT_STATE_VAR] = state_var
    h[HT_PROCESS_VAR] = process_var
    h[HT_ACC_VAR] = acc_var
    h[HT_ACC_VAR_SCALE] = 1.0
    h[HT_DT] = dt
    h[HT_INNOV] = 0.0
    h[HT_INNOV_VAR] = 0.0
    h[HT_RATIO] = 0.0
    h[HT_RES_LPF] = 0.0
    h[HT_SIGNED_LPF] = 0.0
}

#: `setHoverThrust`.
@compile
@ieee
pub fn hte_set_hover_thrust(h: list[float], v: f32) -> void {
    let lo: f32 = h[HT_MIN]
    let hi: f32 = h[HT_MAX]
    h[HT_HOVER] = _constrain(v, lo, hi)
}

#: `setProcessNoiseStdDev`.
@compile
@ieee
pub fn hte_set_process_noise(h: list[float], v: f32) -> void {
    h[HT_PROCESS_VAR] = v * v
}

#: `setMeasurementNoiseScale`.
@compile
@ieee
pub fn hte_set_measurement_noise_scale(h: list[float], v: f32) -> void {
    h[HT_ACC_VAR_SCALE] = v * v
}

#: `setHoverThrustStdDev`.
@compile
@ieee
pub fn hte_set_hover_thrust_std_dev(h: list[float], v: f32) -> void {
    h[HT_STATE_VAR] = v * v
}

#: `setAccelInnovGate`.
@compile
@ieee
pub fn hte_set_gate(h: list[float], v: f32) -> void {
    h[HT_GATE] = v
}

#: `setMinHoverThrust`.
@compile
@ieee
pub fn hte_set_min(h: list[float], v: f32) -> void {
    h[HT_MIN] = _constrain(v, 0.1, 0.8)
}

#: `setMaxHoverThrust`.
@compile
@ieee
pub fn hte_set_max(h: list[float], v: f32) -> void {
    h[HT_MAX] = _constrain(v, 0.2, 0.9)
}

#: `resetAccelNoise`.
@compile
@ieee
pub fn hte_reset_accel_noise(h: list[float]) -> void {
    h[HT_ACC_VAR] = 5.0
}

#: `predict`: the state is constant, its variance grows with the process noise.
@compile
@ieee
pub fn hte_predict(h: list[float], dt: f32) -> void {
    let state_var: f32 = h[HT_STATE_VAR]
    let process_var: f32 = h[HT_PROCESS_VAR]
    h[HT_STATE_VAR] = state_var + process_var * dt * dt
    h[HT_DT] = dt
}

@ieee
fn _sign(x: f32) -> f32 {
    if x > 0.0 { return 1.0 }
    if x < 0.0 { return -1.0 }
    return 0.0
}

#: `fuseAccZ`: one vertical acceleration (up, m/s^2) and thrust (up) measurement with gating, recovery and noise learning.
@compile
@ieee
pub fn hte_fuse_acc_z(h: list[float], acc_z: f32, thrust: f32) -> void {
    let g: f32 = ONE_G
    let one: f32 = 1.0
    var hover: f32 = h[HT_HOVER]
    var state_var: f32 = h[HT_STATE_VAR]
    let acc_var: f32 = h[HT_ACC_VAR]
    let scale: f32 = h[HT_ACC_VAR_SCALE]
    let gate: f32 = h[HT_GATE]
    let dt: f32 = h[HT_DT]
    let hh: f32 = -g * thrust / (hover * hover)
    let r: f32 = acc_var * scale
    let innov_var: f32 = _max(hh * state_var * hh + r, r)
    let innov: f32 = acc_z - (g * thrust / hover - g)
    let k: f32 = state_var * hh / innov_var
    let ratio: f32 = innov * innov / (gate * gate * innov_var)
    var residual: f32 = innov
    let signed_lpf: f32 = h[HT_SIGNED_LPF]
    let large_offset: f32 = 0.2
    if ratio < 1.0 {
        let lo: f32 = h[HT_MIN]
        let hi: f32 = h[HT_MAX]
        hover = _constrain(hover + k * innov, lo, hi)
        h[HT_HOVER] = hover
        let var_lo: f32 = 1e-10
        state_var = _constrain((one - k * hh) * state_var, var_lo, one)
        h[HT_STATE_VAR] = state_var
        residual = acc_z - (g * thrust / hover - g)
    } elif fabs(signed_lpf) > large_offset {
        let process_var: f32 = h[HT_PROCESS_VAR]
        let bump: f32 = 1e3
        state_var = state_var + bump * process_var * dt * dt
        h[HT_STATE_VAR] = state_var
    }
    let signed_ratio: f32 = _sign(innov) * ratio
    let alpha: f32 = dt / (one + dt)
    let res_lpf_prev: f32 = h[HT_RES_LPF]
    let res_lpf: f32 = (one - alpha) * res_lpf_prev + alpha * residual
    h[HT_RES_LPF] = res_lpf
    h[HT_SIGNED_LPF] = (one - alpha) * signed_lpf + alpha * _constrain(signed_ratio, -1.0, 1.0)
    let two: f32 = 2.0
    let alpha_noise: f32 = dt / (two + dt)
    let res_no_bias: f32 = residual - res_lpf
    let new_acc_var: f32 = (one - alpha_noise) * acc_var +
        alpha_noise * (res_no_bias * res_no_bias + hh * state_var * hh)
    h[HT_ACC_VAR] = _constrain(new_acc_var, 1.0, 400.0)
    h[HT_INNOV] = innov
    h[HT_INNOV_VAR] = innov_var
    h[HT_RATIO] = ratio
}

@ieee
fn _fmaxf(a: f32, b: f32) -> f32 {
    if a != a { return b }
    if b != b { return a }
    return if a > b { a } else { b }
}

#: The fusion step of `MulticopterHoverThrustEstimator::Run` on the module slots: rotate the allocated thrust to the
#: earth frame, scale the measurement noise with the velocity and fuse; false when the vertical thrust is not finite.
@compile
@ieee
pub fn hte_fuse_sample(h: list[float]) -> bool {
    let tx: f32 = h[HI_THRUST]
    let ty: f32 = h[HI_THRUST + 1]
    let tz: f32 = h[HI_THRUST + 2]
    let ux: f32 = h[HI_UNALLOCATED]
    let uy: f32 = h[HI_UNALLOCATED + 1]
    let uz: f32 = h[HI_UNALLOCATED + 2]
    let vx: f32 = tx - ux
    let vy: f32 = ty - uy
    let vz: f32 = tz - uz
    let q0: f32 = h[HI_Q]
    let q1: f32 = h[HI_Q + 1]
    let q2: f32 = h[HI_Q + 2]
    let q3: f32 = h[HI_Q + 3]
    let zero: f32 = 0.0
    let a0: f32 = q0 * zero - q1 * vx - q2 * vy - q3 * vz
    let a1: f32 = q1 * zero + q0 * vx - q3 * vy + q2 * vz
    let a2: f32 = q2 * zero + q3 * vx + q0 * vy - q1 * vz
    let a3: f32 = q3 * zero - q2 * vx + q1 * vy + q0 * vz
    let n: f32 = zero + q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3
    let p0: f32 = q0 / n
    let p1: f32 = -q1 / n
    let p2: f32 = -q2 / n
    let p3: f32 = -q3 / n
    let rz: f32 = a3 * p0 - a2 * p1 + a1 * p2 + a0 * p3
    if not _finite(rz) { return false }
    let one: f32 = 1.0
    let lvx: f32 = h[HI_VX]
    let lvy: f32 = h[HI_VY]
    let lvz: f32 = h[HI_VZ]
    let az: f32 = h[HI_AZ]
    let vz_thr: f32 = h[HP_VZ_THR]
    let vxy_thr: f32 = h[HP_VXY_THR]
    let coeff_z: f32 = _fmaxf(fabs(lvz) - vz_thr + one, one)
    let vxy: f32 = sqrt(zero + lvx * lvx + lvy * lvy)
    let coeff_xy: f32 = _fmaxf(vxy - vxy_thr + one, one)
    hte_set_measurement_noise_scale(h, _fmaxf(coeff_xy, coeff_z))
    hte_fuse_acc_z(h, -az, -rz)
    return true
}

#: `(local_pos.timestamp - _timestamp_last) * 1e-6f` from the microsecond difference as float.
@compile
@ieee
pub fn hte_dt(diff_us: f32) -> f32 {
    let k: f32 = 1e-6
    return diff_us * k
}

#: The module's gates on one sample: `0.001 < dt < 1` and a finite `az`.
@compile
@ieee
pub fn hte_sample_ok(h: list[float], dt: f32) -> bool {
    let az: f32 = h[HI_AZ]
    let lo: f32 = 0.001
    return dt > lo and dt < 1.0 and _finite(az)
}

#: The estimate's validity after a fusion: variance below 0.001, and a passing test ratio until first valid.
@compile
@ieee
pub fn hte_valid(h: list[float], was_valid: bool) -> bool {
    let state_var: f32 = h[HT_STATE_VAR]
    let ratio: f32 = h[HT_RATIO]
    let limit: f32 = 0.001
    var valid = state_var < limit
    if not was_valid { valid = valid and ratio < 1.0 }
    return valid
}

@compile
@ieee
fn _above(x: f32, limit: f32) -> bool {
    return x > limit
}

#: MulticopterHoverThrustEstimator. Publish inputs with the topic methods, then call `update(now_us)` after each
#: `vehicle_local_position` (PX4 runs on that topic); the `hover_thrust_estimate` fields are the last published message.
pub class MulticopterHoverThrustEstimator {
    #: The EKF and module buffer (`HT_*`, `HI_*`, `HP_*`).
    pub var h: list[float]
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var hover_thrust: float
    pub var hover_thrust_var: float
    pub var accel_innov: float
    pub var accel_innov_var: float
    pub var accel_innov_test_ratio: float
    pub var accel_noise_var: float
    pub var valid: bool
    #: True when the last `update` published `hover_thrust_estimate`.
    pub var published: bool
    var _hover: float
    var _ht_err_init: float
    var _armed: bool
    var _landed: bool
    var _in_air: bool
    var _valid: bool
    var _valid_hysteresis: Hysteresis
    var _timestamp_last: int
    var _lpos_new: bool
    var _lpos_timestamp: int
    var _dist_bottom: float
    var _land_new: bool
    var _land_landed: bool
    var _status_new: bool
    var _arming_state: int
    var _thrust_new: bool
    var _thrust_timestamp: int
    var _cas_new: bool
    var _attitude_timestamp: int

    #: `params` overrides `HOVER_THRUST_PARAMS` by PX4 name.
    pub fn init(self, params: dict[str, float] = {}) {
        var p: dict[str, float] = {}
        for k in HOVER_THRUST_PARAMS.keys() { p[k] = HOVER_THRUST_PARAMS[k] }
        for k in params.keys() { p[k] = params[k] }
        self.h = [0.0] * HT_SIZE
        hte_init(self.h)
        self.h[HP_VZ_THR] = round32(p["HTE_VZ_THR"])
        self.h[HP_VXY_THR] = round32(p["HTE_VXY_THR"])
        self._hover = round32(p["MPC_THR_HOVER"])
        self._ht_err_init = round32(p["HTE_HT_ERR_INIT"])
        let range = round32(p["HTE_THR_RANGE"])
        hte_set_process_noise(self.h, p["HTE_HT_NOISE"])
        hte_set_gate(self.h, p["HTE_ACC_GATE"])
        hte_set_min(self.h, round32(self._hover - range))
        hte_set_max(self.h, round32(self._hover + range))
        self._reset()
        self._valid_hysteresis = Hysteresis(false)
        self._valid_hysteresis.set_hysteresis_time_from(false, 2000000)
        self._armed = false
        self._landed = false
        self._in_air = false
        self._valid = false
        self._timestamp_last = 0
        self._lpos_new = false
        self._lpos_timestamp = 0
        self._dist_bottom = 0.0
        self._land_new = false
        self._land_landed = false
        self._status_new = false
        self._arming_state = 0
        self._thrust_new = false
        self._thrust_timestamp = 0
        self._cas_new = false
        self._attitude_timestamp = 0
        self.timestamp = 0
        self.timestamp_sample = 0
        self.hover_thrust = 0.0
        self.hover_thrust_var = 0.0
        self.accel_innov = 0.0
        self.accel_innov_var = 0.0
        self.accel_innov_test_ratio = 0.0
        self.accel_noise_var = 0.0
        self.valid = false
        self.published = false
    }

    fn _reset(self) -> void {
        hte_set_hover_thrust(self.h, self._hover)
        hte_set_hover_thrust_std_dev(self.h, self._ht_err_init)
        hte_reset_accel_noise(self.h)
    }

    #: `vehicle_local_position` (NED; `az` is the vertical acceleration, positive down).
    pub fn vehicle_local_position(
        self,
        timestamp: int,
        vx: float = 0.0,
        vy: float = 0.0,
        vz: float = 0.0,
        az: float = 0.0,
        dist_bottom: float = 0.0
    ) -> void {
        self._lpos_new = true
        self._lpos_timestamp = timestamp
        self.h[HI_VX] = round32(vx)
        self.h[HI_VY] = round32(vy)
        self.h[HI_VZ] = round32(vz)
        self.h[HI_AZ] = round32(az)
        self._dist_bottom = round32(dist_bottom)
    }

    #: `vehicle_land_detected`.
    pub fn vehicle_land_detected(self, landed: bool) -> void {
        self._land_new = true
        self._land_landed = landed
    }

    #: `vehicle_status` (`arming_state` 2 is ARMING_STATE_ARMED).
    pub fn vehicle_status(self, arming_state: int) -> void {
        self._status_new = true
        self._arming_state = arming_state
    }

    #: `vehicle_thrust_setpoint` (body frame, `xyz[2]` negative up).
    pub fn vehicle_thrust_setpoint(self, timestamp: int, xyz: list[float]) -> void {
        self._thrust_new = true
        self._thrust_timestamp = timestamp
        for i in 0..3 { self.h[HI_THRUST + i] = round32(xyz[i]) }
    }

    #: `control_allocator_status`; PX4 fuses only after a new one arrived with the thrust setpoint.
    pub fn control_allocator_status(self, unallocated_thrust: list[float]) -> void {
        self._cas_new = true
        for i in 0..3 { self.h[HI_UNALLOCATED + i] = round32(unallocated_thrust[i]) }
    }

    #: `vehicle_attitude` (`q` is w, x, y, z).
    pub fn vehicle_attitude(self, timestamp: int, q: list[float]) -> void {
        self._attitude_timestamp = timestamp
        for i in 0..4 { self.h[HI_Q + i] = round32(q[i]) }
    }

    #: One `Run()` at `now_us`; true when it published `hover_thrust_estimate`.
    pub fn update(self, now_us: int) -> bool {
        self.published = false
        if self._land_new {
            self._land_new = false
            self._landed = self._land_landed
            if self._landed { self._in_air = false }
        }
        if not self._lpos_new { return false }
        self._lpos_new = false
        if not self._landed and _above(self._dist_bottom, 1.0) { self._in_air = true }
        if self._status_new {
            self._status_new = false
            self._armed = self._arming_state == ARMING_STATE_ARMED
        }
        let dt = hte_dt(diff_as_float(self._lpos_timestamp, self._timestamp_last))
        self._timestamp_last = self._lpos_timestamp
        if self._armed and self._in_air and hte_sample_ok(self.h, dt) {
            hte_predict(self.h, dt)
            var fresh = false
            if self._thrust_new {
                self._thrust_new = false
                if self._cas_new {
                    self._cas_new = false
                    fresh = elapsed_us(now_us, self._thrust_timestamp) < 20000 and
                        elapsed_us(now_us, self._attitude_timestamp) < 20000
                }
            }
            if fresh and hte_fuse_sample(self.h) {
                let valid = hte_valid(self.h, self._valid)
                self._valid_hysteresis.set_state_and_update(valid, self._lpos_timestamp)
                self._valid = self._valid_hysteresis.state
                self._publish(now_us, self._thrust_timestamp)
            }
        } else {
            self._valid_hysteresis.set_state_and_update(false, now_us)
            if not self._armed { self._reset() }
            if self._valid {
                self._publish_invalid(now_us)
                self._valid = false
            }
        }
        return self.published
    }

    fn _publish(self, now_us: int, timestamp_sample: int) -> void {
        self.timestamp = now_us
        self.timestamp_sample = timestamp_sample
        self.hover_thrust = self.h[HT_HOVER]
        self.hover_thrust_var = self.h[HT_STATE_VAR]
        self.accel_innov = self.h[HT_INNOV]
        self.accel_innov_var = self.h[HT_INNOV_VAR]
        self.accel_innov_test_ratio = self.h[HT_RATIO]
        self.accel_noise_var = self.h[HT_ACC_VAR]
        self.valid = self._valid
        self.published = true
    }

    fn _publish_invalid(self, now_us: int) -> void {
        let nan = float("nan")
        self.timestamp = now_us
        self.timestamp_sample = 0
        self.hover_thrust = nan
        self.hover_thrust_var = nan
        self.accel_innov = nan
        self.accel_innov_var = nan
        self.accel_innov_test_ratio = nan
        self.accel_noise_var = nan
        self.valid = false
        self.published = true
    }
}
