#: PX4's multicopter land detector (src/modules/land_detector: LandDetector and MulticopterLandDetector): the
#: hysteresis state machine in plain Jaithon, every float32 comparison in compiled `@ieee` code on one buffer.
from std.linalg import f32, round32
from std.math import fabs, sqrt
from jaipx4.fmath import finite as _finite, fmax as _max, fmin as _min
from jaipx4.hysteresis import Hysteresis, elapsed_us, diff_as_float

#: float32 slots: acceleration, angular velocity, specific force filters, local position, throttle, hover thrust
#: estimate, trajectory setpoint `vz`, parameters.
pub const LF_ACC: int = 0
pub const LF_GYRO: int = 3
pub const LF_FAST: int = 6
pub const LF_FAST_ALPHA: int = 9
pub const LF_SLOW: int = 10
pub const LF_SLOW_ALPHA: int = 13
pub const LF_VX: int = 14
pub const LF_VY: int = 15
pub const LF_VZ: int = 16
pub const LF_Z_DERIV: int = 17
pub const LF_EVH: int = 18
pub const LF_DIST_BOTTOM: int = 19
pub const LF_THROTTLE: int = 20
pub const LF_HOVER_THRUST: int = 21
pub const LF_VZ_SP: int = 22
pub const LF_ROT_MAX: int = 23
pub const LF_XY_VEL_MAX: int = 24
pub const LF_Z_VEL_MAX: int = 25
pub const LF_ALT_GND: int = 26
pub const LF_THR_MIN: int = 27
pub const LF_THR_HOVER: int = 28
pub const LF_MANTHR_MIN: int = 29
pub const LF_LAND_SPEED: int = 30
pub const LF_LAND_CRWL: int = 31
pub const LF_SIZE: int = 32

#: Parameters the detector reads, PX4 defaults with the 4001_gz_x500 MPC_THR_HOVER.
pub let LAND_DETECTOR_PARAMS: dict[str, float] = {
    "LNDMC_Z_VEL_MAX": 0.25,
    "LNDMC_XY_VEL_MAX": 1.5,
    "LNDMC_ROT_MAX": 20.0,
    "LNDMC_ALT_GND": 2.0,
    "LND_FLIGHT_T_HI": 0.0,
    "LND_FLIGHT_T_LO": 0.0,
    "MPC_THR_MIN": 0.12,
    "MPC_THR_HOVER": 0.6,
    "MPC_MANTHR_MIN": 0.08,
    "MPC_LAND_SPEED": 0.7,
    "MPC_LAND_CRWL": 0.3,
}

#: `takeoff_status.takeoff_state` values.
pub const TAKEOFF_STATE_DISARMED: int = 1
pub const TAKEOFF_STATE_RAMPUP: int = 4
pub const TAKEOFF_STATE_FLIGHT: int = 5

#: `LandDetector::Run` is scheduled by `vehicle_local_position` at most every 20 ms (50 Hz).
pub const LAND_DETECTOR_UPDATE_INTERVAL_US: int = 20000

const SECOND_US: int = 1000000

@ieee
fn _radians(deg: f32) -> f32 {
    let pi: f32 = 3.141592653589793
    let half_turn: f32 = 180.0
    return deg * (pi / half_turn)
}

@ieee
fn _norm2_sq(x: f32, y: f32) -> f32 {
    let zero: f32 = 0.0
    return zero + x * x + y * y
}

@ieee
fn _norm3(x: f32, y: f32, z: f32) -> f32 {
    let zero: f32 = 0.0
    return sqrt(zero + x * x + y * y + z * z)
}

#: `_update_params`: LNDMC_Z_VEL_MAX is lowered to `min(MPC_LAND_CRWL, MPC_LAND_SPEED) / 1.2`.
@compile
@ieee
pub fn ld_limit_z_vel_max(f: list[float]) -> void {
    let crawl: f32 = f[LF_LAND_CRWL]
    let land: f32 = f[LF_LAND_SPEED]
    let z_vel_max: f32 = f[LF_Z_VEL_MAX]
    let margin: f32 = 1.2
    let upper: f32 = _min(crawl, land) / margin
    if z_vel_max > upper { f[LF_Z_VEL_MAX] = upper }
}

@ieee
fn _alpha_update(f: list[float], state: int, alpha_slot: int, tau: f32, dt: f32) -> void {
    let eps: f32 = 1.1920928955078125e-07
    let den: f32 = tau + dt
    if den > eps { f[alpha_slot] = dt / den }
    let alpha: f32 = f[alpha_slot]
    for i in 0..3 {
        let s: f32 = f[state + i]
        let x: f32 = f[LF_ACC + i]
        f[state + i] = s + alpha * (x - s)
    }
}

#: The acceleration sample's movement check: reset the fast and slow specific force filters on the first sample or a
#: gap over 1 s, update both, and report a change longer than 0.3 m/s^2. `diff_us` is the sample time difference.
@compile
@ieee
pub fn ld_acceleration_moved(f: list[float], diff_us: f32, first: bool) -> bool {
    let k: f32 = 1e-6
    let dt: f32 = diff_us * k
    if first or dt > 1.0 {
        for i in 0..3 {
            let a: f32 = f[LF_ACC + i]
            f[LF_FAST + i] = a
            f[LF_SLOW + i] = a
        }
    }
    let fast_tau: f32 = 0.5
    let slow_tau: f32 = 5.0
    _alpha_update(f, LF_FAST, LF_FAST_ALPHA, fast_tau, dt)
    _alpha_update(f, LF_SLOW, LF_SLOW_ALPHA, slow_tau, dt)
    let fx: f32 = f[LF_FAST]
    let fy: f32 = f[LF_FAST + 1]
    let fz: f32 = f[LF_FAST + 2]
    let sx: f32 = f[LF_SLOW]
    let sy: f32 = f[LF_SLOW + 1]
    let sz: f32 = f[LF_SLOW + 2]
    let cx: f32 = fx - sx
    let cy: f32 = fy - sy
    let cz: f32 = fz - sz
    let zero: f32 = 0.0
    let limit: f32 = 0.3
    return zero + cx * cx + cy * cy + cz * cz > limit * limit
}

#: Angular velocity norm above 3 deg/s.
@compile
@ieee
pub fn ld_rotation_moved(f: list[float]) -> bool {
    let gx: f32 = f[LF_GYRO]
    let gy: f32 = f[LF_GYRO + 1]
    let gz: f32 = f[LF_GYRO + 2]
    let three: f32 = 3.0
    return _norm3(gx, gy, gz) > _radians(three)
}

#: Horizontal velocity longer than `max(1, 5 evh)`.
@compile
@ieee
pub fn ld_velocity_moved(f: list[float]) -> bool {
    let vx: f32 = f[LF_VX]
    let vy: f32 = f[LF_VY]
    let evh: f32 = f[LF_EVH]
    let one: f32 = 1.0
    let five: f32 = 5.0
    let limit: f32 = _max(one, five * evh)
    return _norm2_sq(vx, vy) > limit * limit
}

#: `_get_freefall_state`: specific force norm below 2 m/s^2.
@compile
@ieee
pub fn ld_freefall(f: list[float]) -> bool {
    let ax: f32 = f[LF_ACC]
    let ay: f32 = f[LF_ACC + 1]
    let az: f32 = f[LF_ACC + 2]
    return _norm3(ax, ay, az) < 2.0
}

#: Vertical movement from `vz`, else `z_deriv`, against LNDMC_Z_VEL_MAX (2.5 times wider when landed).
@compile
@ieee
pub fn ld_vertical_movement(f: list[float], landed: bool, v_z_valid: bool, z_valid: bool) -> bool {
    var limit: f32 = f[LF_Z_VEL_MAX]
    let wide: f32 = 2.5
    if landed { limit = limit * wide }
    let vz: f32 = f[LF_VZ]
    let z_deriv: f32 = f[LF_Z_DERIV]
    if v_z_valid and fabs(vz) < limit { return false }
    if z_valid and fabs(z_deriv) < limit { return false }
    return true
}

#: Horizontal velocity longer than LNDMC_XY_VEL_MAX.
@compile
@ieee
pub fn ld_horizontal_movement(f: list[float]) -> bool {
    let vx: f32 = f[LF_VX]
    let vy: f32 = f[LF_VY]
    let limit: f32 = f[LF_XY_VEL_MAX]
    return _norm2_sq(vx, vy) > limit * limit
}

#: LNDMC_ALT_GND positive and the distance to ground below it.
@compile
@ieee
pub fn ld_below_ground_effect(f: list[float]) -> bool {
    let alt_gnd: f32 = f[LF_ALT_GND]
    let dist: f32 = f[LF_DIST_BOTTOM]
    let zero: f32 = 0.0
    return alt_gnd > zero and dist < alt_gnd
}

@ieee
fn _hover_thrust(f: list[float]) -> f32 {
    let estimate: f32 = f[LF_HOVER_THRUST]
    let param: f32 = f[LF_THR_HOVER]
    return if _finite(estimate) { estimate } else { param }
}

#: Throttle at or below MPC_THR_MIN plus 30% (60% with a valid hover thrust estimate) of the range to hover.
@compile
@ieee
pub fn ld_low_throttle(f: list[float], hover_estimate_valid: bool) -> bool {
    let pct_valid: f32 = 0.6
    let pct_default: f32 = 0.3
    let pct: f32 = if hover_estimate_valid { pct_valid } else { pct_default }
    let thr_min: f32 = f[LF_THR_MIN]
    let low: f32 = thr_min + (_hover_thrust(f) - thr_min) * pct
    let throttle: f32 = f[LF_THROTTLE]
    return throttle <= low
}

#: Trajectory setpoint `vz` finite and at least 1.1 LNDMC_Z_VEL_MAX down.
@compile
@ieee
pub fn ld_descend_commanded(f: list[float]) -> bool {
    let vz_sp: f32 = f[LF_VZ_SP]
    let k: f32 = 1.1
    let z_vel_max: f32 = f[LF_Z_VEL_MAX]
    return _finite(vz_sp) and vz_sp >= k * z_vel_max
}

#: Distance to ground below 1 m.
@compile
@ieee
pub fn ld_close_to_ground(f: list[float]) -> bool {
    let dist: f32 = f[LF_DIST_BOTTOM]
    return dist < 1.0
}

#: Throttle at or below 10% of the range to hover (climb rate control) or MPC_MANTHR_MIN + 0.01.
@compile
@ieee
pub fn ld_minimum_thrust(f: list[float], climb_rate_enabled: bool) -> bool {
    var threshold: f32 = 0.0
    if climb_rate_enabled {
        let thr_min: f32 = f[LF_THR_MIN]
        let pct: f32 = 0.1
        threshold = thr_min + (_hover_thrust(f) - thr_min) * pct
    } else {
        let manual_min: f32 = f[LF_MANTHR_MIN]
        let margin: f32 = 0.01
        threshold = manual_min + margin
    }
    let throttle: f32 = f[LF_THROTTLE]
    return throttle <= threshold
}

#: Roll and pitch rate norm above LNDMC_ROT_MAX (2.5 times wider when landed).
@compile
@ieee
pub fn ld_rotational_movement(f: list[float], landed: bool) -> bool {
    let rot_max: f32 = f[LF_ROT_MAX]
    var limit: f32 = _radians(rot_max)
    let wide: f32 = 2.5
    if landed { limit = limit * wide }
    let gx: f32 = f[LF_GYRO]
    let gy: f32 = f[LF_GYRO + 1]
    return sqrt(_norm2_sq(gx, gy)) > limit
}

@compile
@ieee
fn _above(x: f32, limit: f32) -> bool {
    return x > limit
}

@compile
@ieee
fn _throttle_from_z(z: f32) -> f32 {
    return if _finite(z) { -z } else { 0.0 }
}

let _GYRO_VIBE_METRIC_MAX = round32(0.02)
let _ACCEL_VIBE_METRIC_MAX = round32(1.2)

#: MulticopterLandDetector. Publish inputs with the topic methods (uORB names and fields), call `update(now_us)` at
#: 50 Hz; the `vehicle_land_detected` fields are the last published message.
pub class MulticopterLandDetector {
    #: The float32 buffer (`LF_*`).
    pub var f: list[float]
    pub var timestamp: int
    pub var freefall: bool
    pub var ground_contact: bool
    pub var maybe_landed: bool
    pub var landed: bool
    pub var in_ground_effect: bool
    pub var in_descend: bool
    pub var has_low_throttle: bool
    pub var vertical_movement: bool
    pub var horizontal_movement: bool
    pub var rotational_movement: bool
    pub var close_to_ground_or_skipped_check: bool
    pub var at_rest: bool
    #: True when the last `update` published `vehicle_land_detected`.
    pub var published: bool
    #: Time of the takeoff being timed (0 when none) and the accumulated flight time, microseconds.
    pub var takeoff_time: int
    pub var total_flight_time: int
    var _params: dict[str, float]
    var _flight_t_hi: int
    var _flight_t_lo: int
    var _freefall_h: Hysteresis
    var _landed_h: Hysteresis
    var _maybe_landed_h: Hysteresis
    var _ground_contact_h: Hysteresis
    var _ground_effect_h: Hysteresis
    var _min_thrust_8s_h: Hysteresis
    var _d_vertical: bool
    var _d_horizontal: bool
    var _d_rotational: bool
    var _d_in_descend: bool
    var _d_low_throttle: bool
    var _d_close: bool
    var _armed: bool
    var _previous_armed: bool
    var _time_last_move: int
    var _time_last_acc_sample: int
    var _at_rest: bool
    var _hover_estimate_last_valid: int
    var _hover_estimate_valid: bool
    var _climb_rate_enabled: bool
    var _throttle_last_update: int
    var _takeoff_state: int
    var _dist_bottom_observable: bool
    var _in_descend: bool
    var _horizontal: bool
    var _below_gnd_effect: bool
    var _lpos_last_update: int
    var _lp: list[float]
    var _lp_new: bool
    var _lp_timestamp: int
    var _lp_timestamp_sample: int
    var _lp_flags: list[bool]
    var _lp_bitfield: int
    var _lp_t: int
    var _lp_t_sample: int
    var _lp_v_xy_valid: bool
    var _lp_v_z_valid: bool
    var _lp_z_valid: bool
    var _lp_dist_valid: bool
    var _lp_dead_reckoning: bool
    var _lp_sensor_bitfield: int
    var _armed_new: bool
    var _armed_value: bool
    var _acc_new: bool
    var _acc: list[float]
    var _acc_sample: int
    var _gyro_new: bool
    var _gyro: list[float]
    var _gyro_sample: int
    var _thrust_new: bool
    var _thrust_z: float
    var _mode_new: bool
    var _mode_climb: bool
    var _hte_new: bool
    var _hte_timestamp: int
    var _hte_value: float
    var _hte_valid: bool
    var _takeoff_new: bool
    var _takeoff_value: int
    var _traj_new: bool
    var _traj_vz: float
    var _imu_new: bool
    var _imu_timestamp: int
    var _imu_gyro_vibe: float
    var _imu_accel_vibe: float

    #: `params` overrides `LAND_DETECTOR_PARAMS` by PX4 name.
    pub fn init(self, params: dict[str, float] = {}) {
        var p: dict[str, float] = {}
        for k in LAND_DETECTOR_PARAMS.keys() { p[k] = LAND_DETECTOR_PARAMS[k] }
        for k in params.keys() { p[k] = params[k] }
        self._params = p
        self.f = [0.0] * LF_SIZE
        self.f[LF_HOVER_THRUST] = float("nan")
        self.timestamp = 0
        self.freefall = false
        self.ground_contact = true
        self.maybe_landed = true
        self.landed = true
        self.in_ground_effect = true
        self.in_descend = true
        self.has_low_throttle = true
        self.vertical_movement = false
        self.horizontal_movement = false
        self.rotational_movement = false
        self.close_to_ground_or_skipped_check = true
        self.at_rest = true
        self.published = false
        self.takeoff_time = 0
        self.total_flight_time = 0
        self._flight_t_hi = int(p["LND_FLIGHT_T_HI"])
        self._flight_t_lo = int(p["LND_FLIGHT_T_LO"])
        self._freefall_h = Hysteresis(false)
        self._landed_h = Hysteresis(true)
        self._maybe_landed_h = Hysteresis(true)
        self._ground_contact_h = Hysteresis(true)
        self._ground_effect_h = Hysteresis(false)
        self._min_thrust_8s_h = Hysteresis(false)
        self._min_thrust_8s_h.set_hysteresis_time_from(false, 8 * SECOND_US)
        self._freefall_h.set_hysteresis_time_from(false, 300000)
        self._d_vertical = false
        self._d_horizontal = false
        self._d_rotational = false
        self._d_in_descend = true
        self._d_low_throttle = true
        self._d_close = true
        self._armed = false
        self._previous_armed = false
        self._time_last_move = 0
        self._time_last_acc_sample = 0
        self._at_rest = true
        self._hover_estimate_last_valid = 0
        self._hover_estimate_valid = false
        self._climb_rate_enabled = false
        self._throttle_last_update = 0
        self._takeoff_state = TAKEOFF_STATE_DISARMED
        self._dist_bottom_observable = false
        self._in_descend = false
        self._horizontal = false
        self._below_gnd_effect = false
        self._lpos_last_update = 0
        self._lp = [0.0] * 6
        self._lp_new = false
        self._lp_timestamp = 0
        self._lp_timestamp_sample = 0
        self._lp_flags = [false] * 6
        self._lp_bitfield = 0
        self._lp_t = 0
        self._lp_t_sample = 0
        self._lp_v_xy_valid = false
        self._lp_v_z_valid = false
        self._lp_z_valid = false
        self._lp_dist_valid = false
        self._lp_dead_reckoning = false
        self._lp_sensor_bitfield = 0
        self._armed_new = false
        self._armed_value = false
        self._acc_new = false
        self._acc = [0.0] * 3
        self._acc_sample = 0
        self._gyro_new = false
        self._gyro = [0.0] * 3
        self._gyro_sample = 0
        self._thrust_new = false
        self._thrust_z = 0.0
        self._mode_new = false
        self._mode_climb = false
        self._hte_new = false
        self._hte_timestamp = 0
        self._hte_value = 0.0
        self._hte_valid = false
        self._takeoff_new = false
        self._takeoff_value = 0
        self._traj_new = false
        self._traj_vz = 0.0
        self._imu_new = false
        self._imu_timestamp = 0
        self._imu_gyro_vibe = 0.0
        self._imu_accel_vibe = 0.0
    }

    #: `vehicle_local_position` (NED, m and m/s).
    pub fn vehicle_local_position(
        self,
        timestamp: int,
        timestamp_sample: int = 0,
        vx: float = 0.0,
        vy: float = 0.0,
        vz: float = 0.0,
        z_deriv: float = 0.0,
        evh: float = 0.0,
        dist_bottom: float = 0.0,
        dist_bottom_sensor_bitfield: int = 0,
        z_valid: bool = false,
        v_xy_valid: bool = false,
        v_z_valid: bool = false,
        dist_bottom_valid: bool = false,
        dead_reckoning: bool = false
    ) -> void {
        self._lp_new = true
        self._lp_timestamp = timestamp
        self._lp_timestamp_sample = timestamp_sample
        self._lp[0] = round32(vx)
        self._lp[1] = round32(vy)
        self._lp[2] = round32(vz)
        self._lp[3] = round32(z_deriv)
        self._lp[4] = round32(evh)
        self._lp[5] = round32(dist_bottom)
        self._lp_bitfield = dist_bottom_sensor_bitfield
        self._lp_flags[0] = z_valid
        self._lp_flags[1] = v_xy_valid
        self._lp_flags[2] = v_z_valid
        self._lp_flags[3] = dist_bottom_valid
        self._lp_flags[4] = dead_reckoning
    }

    #: `vehicle_angular_velocity` (rad/s, body frame).
    pub fn vehicle_angular_velocity(self, timestamp_sample: int, xyz: list[float]) -> void {
        self._gyro_new = true
        self._gyro_sample = timestamp_sample
        for i in 0..3 { self._gyro[i] = round32(xyz[i]) }
    }

    #: `vehicle_acceleration` (specific force, m/s^2, body frame).
    pub fn vehicle_acceleration(self, timestamp_sample: int, xyz: list[float]) -> void {
        self._acc_new = true
        self._acc_sample = timestamp_sample
        for i in 0..3 { self._acc[i] = round32(xyz[i]) }
    }

    #: `vehicle_thrust_setpoint` (body frame; only `xyz[2]` is read).
    pub fn vehicle_thrust_setpoint(self, xyz: list[float]) -> void {
        self._thrust_new = true
        self._thrust_z = round32(xyz[2])
    }

    #: `actuator_armed`.
    pub fn actuator_armed(self, armed: bool) -> void {
        self._armed_new = true
        self._armed_value = armed
    }

    #: `vehicle_control_mode`.
    pub fn vehicle_control_mode(self, flag_control_climb_rate_enabled: bool) -> void {
        self._mode_new = true
        self._mode_climb = flag_control_climb_rate_enabled
    }

    #: `trajectory_setpoint` (only `velocity[2]` is read).
    pub fn trajectory_setpoint(self, velocity: list[float]) -> void {
        self._traj_new = true
        self._traj_vz = round32(velocity[2])
    }

    #: `takeoff_status`.
    pub fn takeoff_status(self, takeoff_state: int) -> void {
        self._takeoff_new = true
        self._takeoff_value = takeoff_state
    }

    #: `hover_thrust_estimate`.
    pub fn hover_thrust_estimate(self, timestamp: int, hover_thrust: float, valid: bool) -> void {
        self._hte_new = true
        self._hte_timestamp = timestamp
        self._hte_value = round32(hover_thrust)
        self._hte_valid = valid
    }

    #: `vehicle_imu_status` of the selected gyro.
    pub fn vehicle_imu_status(
        self,
        timestamp: int,
        gyro_vibration_metric: float,
        accel_vibration_metric: float
    ) -> void {
        self._imu_new = true
        self._imu_timestamp = timestamp
        self._imu_gyro_vibe = round32(gyro_vibration_metric)
        self._imu_accel_vibe = round32(accel_vibration_metric)
    }

    fn _update_params(self) -> void {
        let p = self._params
        self.f[LF_ROT_MAX] = round32(p["LNDMC_ROT_MAX"])
        self.f[LF_XY_VEL_MAX] = round32(p["LNDMC_XY_VEL_MAX"])
        self.f[LF_Z_VEL_MAX] = round32(p["LNDMC_Z_VEL_MAX"])
        self.f[LF_ALT_GND] = round32(p["LNDMC_ALT_GND"])
        self.f[LF_THR_MIN] = round32(p["MPC_THR_MIN"])
        self.f[LF_THR_HOVER] = round32(p["MPC_THR_HOVER"])
        self.f[LF_MANTHR_MIN] = round32(p["MPC_MANTHR_MIN"])
        self.f[LF_LAND_SPEED] = round32(p["MPC_LAND_SPEED"])
        self.f[LF_LAND_CRWL] = round32(p["MPC_LAND_CRWL"])
        ld_limit_z_vel_max(self.f)
        p["LNDMC_Z_VEL_MAX"] = self.f[LF_Z_VEL_MAX]
    }

    fn _copy_local_position(self, now_us: int) -> bool {
        if not self._lp_new { return false }
        if elapsed_us(now_us, self._lpos_last_update) < LAND_DETECTOR_UPDATE_INTERVAL_US {
            return false
        }
        self._lp_new = false
        let interval = LAND_DETECTOR_UPDATE_INTERVAL_US
        if now_us > interval {
            var t = self._lpos_last_update + interval
            if t < now_us - interval { t = now_us - interval }
            if t > now_us { t = now_us }
            self._lpos_last_update = t
        } else {
            self._lpos_last_update = now_us
        }
        self._lp_t = self._lp_timestamp
        self._lp_t_sample = self._lp_timestamp_sample
        self.f[LF_VX] = self._lp[0]
        self.f[LF_VY] = self._lp[1]
        self.f[LF_VZ] = self._lp[2]
        self.f[LF_Z_DERIV] = self._lp[3]
        self.f[LF_EVH] = self._lp[4]
        self.f[LF_DIST_BOTTOM] = self._lp[5]
        self._lp_sensor_bitfield = self._lp_bitfield
        self._lp_z_valid = self._lp_flags[0]
        self._lp_v_xy_valid = self._lp_flags[1]
        self._lp_v_z_valid = self._lp_flags[2]
        self._lp_dist_valid = self._lp_flags[3]
        self._lp_dead_reckoning = self._lp_flags[4]
        return true
    }

    fn _update_topics(self, now_us: int) -> void {
        if self._thrust_new {
            self._thrust_new = false
            self.f[LF_THROTTLE] = _throttle_from_z(self._thrust_z)
            self._throttle_last_update = now_us
        }
        if self._mode_new {
            self._mode_new = false
            self._climb_rate_enabled = self._mode_climb
        }
        if self._hte_new {
            self._hte_new = false
            if self._hte_valid {
                self.f[LF_HOVER_THRUST] = self._hte_value
                self._hover_estimate_last_valid = self._hte_timestamp
            }
        }
        if self._takeoff_new {
            self._takeoff_new = false
            self._takeoff_state = self._takeoff_value
        }
        if not self._dist_bottom_observable {
            self._dist_bottom_observable = self._lp_sensor_bitfield & 1 != 0
        }
        var detection_time = SECOND_US
        if self._dist_bottom_observable and not self._lp_dist_valid {
            detection_time = 3 * SECOND_US
        }
        self._ground_contact_h.set_hysteresis_time_from(false, detection_time // 3)
        self._landed_h.set_hysteresis_time_from(false, detection_time // 3)
        self._maybe_landed_h.set_hysteresis_time_from(false, detection_time // 3)
    }

    fn _ground_contact_state(self, now_us: int) -> bool {
        let lpos_available = elapsed_us(now_us, self._lp_t) < SECOND_US
        var vertical = true
        if lpos_available {
            vertical = ld_vertical_movement(
                self.f,
                self._landed_h.state,
                self._lp_v_z_valid,
                self._lp_z_valid
            )
        }
        self._d_vertical = self._d_vertical or vertical
        if lpos_available and self._lp_v_xy_valid {
            self._horizontal = ld_horizontal_movement(self.f)
        } else {
            self._horizontal = false
        }
        self._d_horizontal = self._d_horizontal or self._horizontal
        if lpos_available and self._lp_dist_valid {
            self._below_gnd_effect = ld_below_ground_effect(self.f)
        } else {
            self._below_gnd_effect = false
        }
        let estimate_valid = elapsed_us(now_us, self._hover_estimate_last_valid) < SECOND_US
        if not self._in_descend or estimate_valid { self._hover_estimate_valid = estimate_valid }
        let thrust_valid = elapsed_us(now_us, self._throttle_last_update) < SECOND_US
        let low_throttle = thrust_valid and ld_low_throttle(self.f, self._hover_estimate_valid)
        self._d_low_throttle = self._d_low_throttle and low_throttle
        var contact = low_throttle
        if self._climb_rate_enabled {
            if self._traj_new {
                self._traj_new = false
                self.f[LF_VZ_SP] = self._traj_vz
                self._in_descend = ld_descend_commanded(self.f)
            }
            if not self._maybe_landed_h.state and not self._landed_h.state {
                contact = contact and self._in_descend
            }
        } else {
            self._in_descend = false
        }
        self._d_in_descend = self._d_in_descend and self._in_descend
        let skip = not self._dist_bottom_observable or not self._lp_dist_valid
        let close = self._lp_dist_valid and ld_close_to_ground(self.f)
        let close_or_skipped = close or skip
        self._d_close = self._d_close and close_or_skipped
        return not self._armed or
            close_or_skipped and contact and not self._horizontal and not vertical
    }

    fn _maybe_landed_state(self, now_us: int) -> bool {
        let thrust_valid = elapsed_us(now_us, self._throttle_last_update) < SECOND_US
        let minimum_thrust = thrust_valid and ld_minimum_thrust(self.f, self._climb_rate_enabled)
        self._min_thrust_8s_h.set_state_and_update(minimum_thrust, now_us)
        let rotational = ld_rotational_movement(self.f, self._landed_h.state)
        self._d_rotational = self._d_rotational or rotational
        let vertical_estimate = elapsed_us(now_us, self._lp_t) < SECOND_US and self._lp_v_z_valid
        if not self._armed { return true }
        if not minimum_thrust or self._freefall_h.state or rotational { return false }
        if vertical_estimate { return self._ground_contact_h.state }
        return self._min_thrust_8s_h.state
    }

    fn _ground_effect_state(self) -> bool {
        return self._in_descend and not self._horizontal or
            self._below_gnd_effect and self._takeoff_state == TAKEOFF_STATE_FLIGHT or
            self._takeoff_state == TAKEOFF_STATE_RAMPUP
    }

    #: One `LandDetector::Run()` at `now_us`; true when it published `vehicle_land_detected`.
    pub fn update(self, now_us: int) -> bool {
        self.published = false
        if self.timestamp == 0 {
            self._update_params()
            self.total_flight_time = self._flight_t_hi << 32 | self._flight_t_lo & 4294967295
        }
        if self._armed_new {
            self._armed_new = false
            self._armed = self._armed_value
        }
        if self._acc_new {
            self._acc_new = false
            for i in 0..3 { self.f[LF_ACC + i] = self._acc[i] }
            let first = self._time_last_acc_sample == 0
            let diff = diff_as_float(self._acc_sample, self._time_last_acc_sample)
            self._time_last_acc_sample = self._acc_sample
            if ld_acceleration_moved(self.f, diff, first) {
                self._time_last_move = self._acc_sample
            }
        }
        if self._gyro_new {
            self._gyro_new = false
            for i in 0..3 { self.f[LF_GYRO + i] = self._gyro[i] }
            if ld_rotation_moved(self.f) { self._time_last_move = self._gyro_sample }
        }
        if self._copy_local_position(now_us) {
            if self._lp_v_xy_valid and not self._lp_dead_reckoning and ld_velocity_moved(self.f) {
                self._time_last_move = self._lp_t_sample
            }
        }
        self._update_topics(now_us)
        self._freefall_h.set_state_and_update(ld_freefall(self.f), now_us)
        self._ground_contact_h.set_state_and_update(self._ground_contact_state(now_us), now_us)
        self._maybe_landed_h.set_state_and_update(self._maybe_landed_state(now_us), now_us)
        self._landed_h.set_state_and_update(not self._armed or self._maybe_landed_h.state, now_us)
        self._ground_effect_h.set_state_and_update(self._ground_effect_state(), now_us)
        let freefall = self._freefall_h.state
        let ground_contact = self._ground_contact_h.state
        let maybe_landed = self._maybe_landed_h.state
        let landed = self._landed_h.state
        let in_ground_effect = self._ground_effect_h.state
        self._update_at_rest(now_us)
        let at_rest = landed and self._at_rest
        if elapsed_us(now_us, self.timestamp) >= SECOND_US or
            self.freefall != freefall or
            self.ground_contact != ground_contact or
            self.maybe_landed != maybe_landed or
            self.landed != landed or
            self.in_ground_effect != in_ground_effect or
            self.at_rest != at_rest {
            if not landed and self.landed and self.takeoff_time == 0 { self.takeoff_time = now_us }
            self.freefall = freefall
            self.ground_contact = ground_contact
            self.maybe_landed = maybe_landed
            self.landed = landed
            self.in_ground_effect = in_ground_effect
            self.at_rest = at_rest
            self.in_descend = self._d_in_descend
            self.has_low_throttle = self._d_low_throttle
            self.vertical_movement = self._d_vertical
            self.horizontal_movement = self._d_horizontal
            self.rotational_movement = self._d_rotational
            self.close_to_ground_or_skipped_check = self._d_close
            self.timestamp = now_us
            self.published = true
            self._d_vertical = false
            self._d_horizontal = false
            self._d_rotational = false
            self._d_in_descend = true
            self._d_low_throttle = true
            self._d_close = true
        }
        if self.takeoff_time != 0 and not self._armed and self._previous_armed {
            self.total_flight_time += now_us - self.takeoff_time
            self.takeoff_time = 0
            self._flight_t_hi = self.total_flight_time >> 32 & 4294967295
            self._flight_t_lo = self.total_flight_time & 4294967295
        }
        self._previous_armed = self._armed
        return self.published
    }

    fn _update_at_rest(self, now_us: int) -> void {
        if self._imu_new {
            self._imu_new = false
            if _above(self._imu_gyro_vibe, _GYRO_VIBE_METRIC_MAX) or
                _above(self._imu_accel_vibe, _ACCEL_VIBE_METRIC_MAX) {
                self._time_last_move = self._imu_timestamp
            }
        }
        self._at_rest = elapsed_us(now_us, self._time_last_move) > SECOND_US
    }
}
