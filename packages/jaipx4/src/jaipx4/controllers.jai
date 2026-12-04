#: PX4's multicopter control modules around the typed control core: mc_pos_control (MulticopterPositionControl
#: with TakeoffHandling, failsafe setpoints, EKF reset handling, velocity filters, tilt slew), mc_att_control
#: (MulticopterAttitudeControl) and mc_rate_control plus control_allocator (MulticopterRateControl, ControlAllocator).
from std.linalg import vec3, round32
import std.math as math
from .paramstore import ParamStore
from .loops import InnerLoop, position_buffer, attitude_buffer, radians32
from .topics import VehicleLocalPosition, VehicleAttitude, TrajectorySetpoint, VehicleConstraints, VehicleAttitudeSetpoint, VehicleControlMode, VehicleLandDetected, HoverThrustEstimate
import .outer as outer
import .inner as inner

let NAN: float = math.NAN
const ONE_G: float = 9.80665

pub const TAKEOFF_DISARMED: int = 0
pub const TAKEOFF_SPOOLUP: int = 1
pub const TAKEOFF_READY: int = 2
pub const TAKEOFF_RAMPUP: int = 3
pub const TAKEOFF_FLIGHT: int = 4

fn _finite(x: float) -> bool { return x == x and x - x == 0.0 }

fn _r(x: float) -> float { return round32(x) }

fn _wrap_pi(x: float) -> float {
    if not _finite(x) { return x }
    var v = x
    while v >= math.PI { v -= 2.0 * math.PI }
    while v < -math.PI { v += 2.0 * math.PI }
    return v
}

#: PX4 `TakeoffHandling` (src/modules/mc_pos_control/Takeoff).
pub class Takeoff {
    pub var state: int
    pub var ramp_time: float
    pub var ramp_vz_init: float
    pub var progress: float
    var spoolup_s: float
    var armed_since: int
    var spooled: bool

    pub fn init(self, spoolup_s: float, ramp_time: float, z_vel_p: float) {
        self.state = TAKEOFF_DISARMED
        self.ramp_time = ramp_time
        self.ramp_vz_init = _r(-_r(ONE_G) / max(z_vel_p, 0.01))
        self.progress = 0.0
        self.spoolup_s = spoolup_s
        self.armed_since = -1
        self.spooled = false
    }

    fn _hysteresis(self, armed: bool, now: int) -> bool {
        if not armed {
            self.armed_since = -1
            self.spooled = false
        } elif self.armed_since < 0 {
            self.armed_since = now
        }
        if armed and not self.spooled and now - self.armed_since >= int(self.spoolup_s * 1e6) {
            self.spooled = true
        }
        return self.spooled
    }

    #: `updateTakeoffState`.
    pub fn update_state(
        self,
        armed: bool,
        landed: bool,
        want_takeoff: bool,
        skip_takeoff: bool,
        now: int
    ) -> void {
        let spooled = self._hysteresis(armed, now)
        var s = self.state
        if s == TAKEOFF_DISARMED and armed { s = TAKEOFF_SPOOLUP }
        if s == TAKEOFF_SPOOLUP and spooled { s = TAKEOFF_READY }
        if s == TAKEOFF_READY and want_takeoff {
            s = TAKEOFF_RAMPUP
            self.progress = 0.0
        }
        if s == TAKEOFF_RAMPUP and self.progress >= 1.0 { s = TAKEOFF_FLIGHT }
        if s == TAKEOFF_FLIGHT and landed and self.state == TAKEOFF_FLIGHT { s = TAKEOFF_READY }
        if armed and skip_takeoff { s = TAKEOFF_FLIGHT }
        if not armed { s = TAKEOFF_DISARMED }
        self.state = s
    }

    #: `updateRamp`: the upward velocity limit during spool-up and ramp-up.
    pub fn update_ramp(self, dt: float, desired_vz: float) -> float {
        var limit = desired_vz
        if self.state < TAKEOFF_RAMPUP { limit = self.ramp_vz_init }
        if self.state == TAKEOFF_RAMPUP {
            if self.ramp_time > dt {
                self.progress = _r(self.progress + _r(dt / self.ramp_time))
            } else {
                self.progress = 1.0
            }
            if self.progress < 1.0 {
                limit = _r(
                    self.ramp_vz_init + _r(self.progress * _r(desired_vz - self.ramp_vz_init))
                )
            }
        }
        return limit
    }
}

#: PX4 `AlphaFilter` on a scalar.
class Alpha {
    pub var alpha: float
    pub var state: float

    pub fn init(self) {
        self.alpha = 1.0
        self.state = 0.0
    }

    pub fn set_cutoff(self, fs: float, fc: float) -> bool {
        if not (fs > 0.0 and fc > 0.0 and fc < fs / 2.0 and _finite(fs)) { return false }
        let dt = _r(1.0 / fs)
        let tau = _r(1.0 / _r(_r(2.0 * math.PI) * fc))
        let denom = _r(tau + dt)
        self.alpha = if denom > 1.1920929e-07 { _r(dt / denom) } else { 1.0 }
        return true
    }

    pub fn update(self, x: float) -> float {
        self.state = _r(self.state + _r(self.alpha * _r(x - self.state)))
        return self.state
    }
}

#: mc_pos_control: one `run` per vehicle_local_position; publishes `att_sp` (vehicle_attitude_setpoint).
pub class PositionControlModule {
    pub var pc: list[float]
    pub var ob: list[bool]
    pub var oo: list[float]
    pub var takeoff: Takeoff
    pub var att_sp: VehicleAttitudeSetpoint
    pub var setpoint: TrajectorySetpoint
    pub var local_pos_sp: list[float]
    pub var tilt_limit: float
    pub var published: bool
    var p: ParamStore
    var pversion: int
    var last_valid: TrajectorySetpoint
    var t_last: int
    var dt_sum: float
    var dt_n: int
    var filters_set: bool
    var vel_lp: list[Alpha]
    var veld_lp: list[Alpha]
    var time_pos_enabled: int
    var pos_enabled: bool
    var vel_limit_xy: float
    var vel_limit_up: float
    var vel_limit_down: float
    var time_vel_limit_reset: int
    var counters: list[int]
    var prev_vel: bool
    var prev_climb: bool

    pub fn init(self, p: ParamStore) {
        self.p = p
        self.pversion = -1
        self.pc = position_buffer(p.to_params())
        self.ob = [false] * outer.OB_SIZE
        self.oo = [0.0] * outer.OO_SIZE
        self.takeoff = Takeoff(
            p.get("COM_SPOOLUP_TIME"),
            p.get("MPC_TKO_RAMP_T"),
            p.get("MPC_Z_VEL_P_ACC")
        )
        self.att_sp = VehicleAttitudeSetpoint()
        self.setpoint = TrajectorySetpoint()
        self.last_valid = TrajectorySetpoint()
        self.local_pos_sp = [NAN] * 9
        self.tilt_limit = 0.0
        self.published = false
        self.t_last = 0
        self.dt_sum = 0.0
        self.dt_n = 0
        self.filters_set = false
        self.vel_lp = [Alpha(), Alpha(), Alpha()]
        self.veld_lp = [Alpha(), Alpha(), Alpha()]
        self.time_pos_enabled = 0
        self.pos_enabled = false
        self.vel_limit_xy = NAN
        self.vel_limit_up = NAN
        self.vel_limit_down = NAN
        self.time_vel_limit_reset = 0
        self.counters = [0, 0, 0, 0, 0]
        self.prev_vel = false
        self.prev_climb = false
    }

    fn _params(self) -> void {
        if self.pversion == self.p.version { return }
        self.pversion = self.p.version
        let hover = self.pc[outer.PC_HOVER]
        let integ = [
            self.pc[outer.PC_VEL_INT],
            self.pc[outer.PC_VEL_INT + 1],
            self.pc[outer.PC_VEL_INT + 2],
        ]
        let thr = [
            self.pc[outer.PC_THR_SP],
            self.pc[outer.PC_THR_SP + 1],
            self.pc[outer.PC_THR_SP + 2],
        ]
        self.pc = position_buffer(self.p.to_params())
        if self.pversion > 0 { self.pc[outer.PC_HOVER] = hover }
        for k in 0..3 {
            self.pc[outer.PC_VEL_INT + k] = integ[k]
            self.pc[outer.PC_THR_SP + k] = thr[k]
        }
        self.takeoff.ramp_time = self.p.get("MPC_TKO_RAMP_T")
        self.takeoff.spoolup_s = self.p.get("COM_SPOOLUP_TIME")
        self.filters_set = false
    }

    fn _set_filters(self) -> void {
        if self.filters_set or self.dt_n < 50 { return }
        let fs = _r(1.0 / _r(self.dt_sum / float(self.dt_n)))
        let lp = self.p.get("MPC_VEL_LP")
        let ld = self.p.get("MPC_VELD_LP")
        for k in 0..3 {
            if not (lp > 0.0 and self.vel_lp[k].set_cutoff(fs, lp)) { self.vel_lp[k].alpha = 1.0 }
            if not (ld > 0.0 and self.veld_lp[k].set_cutoff(fs, ld)) { self.veld_lp[k].alpha = 1.0 }
        }
        self.filters_set = true
    }

    fn _states(self, l: VehicleLocalPosition, dt: float) -> list[float] {
        let s: list[float] = [NAN] * 10
        if l.xy_valid and _finite(l.x) and _finite(l.y) {
            s[0] = l.x
            s[1] = l.y
        }
        if _finite(l.z) and l.z_valid { s[2] = l.z }
        let vels = [l.vx, l.vy, l.vz]
        let valid = [
            l.v_xy_valid and _finite(l.vx) and _finite(l.vy),
            l.v_xy_valid and _finite(l.vx) and _finite(l.vy),
            _finite(l.vz) and l.v_z_valid,
        ]
        for k in 0..3 {
            if valid[k] {
                let prev = self.vel_lp[k].state
                s[3 + k] = self.vel_lp[k].update(vels[k])
                s[6 + k] = self.veld_lp[k].update(_r(_r(self.vel_lp[k].state - prev) / dt))
            } else {
                self.vel_lp[k].state = 0.0
                self.veld_lp[k].state = 0.0
            }
        }
        s[9] = l.heading
        return s
    }

    fn _adjust_resets(self, l: VehicleLocalPosition) -> void {
        for sp in [self.setpoint, self.last_valid] {
            if sp.timestamp != 0 and sp.timestamp < l.timestamp {
                if l.xy_reset_counter != self.counters[0] {
                    sp.position[0] = sp.position[0] + l.delta_xy[0]
                    sp.position[1] = sp.position[1] + l.delta_xy[1]
                }
                if l.z_reset_counter != self.counters[1] { sp.position[2] = sp.position[2] + l.delta_z }
                if l.vxy_reset_counter != self.counters[2] {
                    sp.velocity[0] = sp.velocity[0] + l.delta_vxy[0]
                    sp.velocity[1] = sp.velocity[1] + l.delta_vxy[1]
                }
                if l.vz_reset_counter != self.counters[3] { sp.velocity[2] = sp.velocity[2] + l.delta_vz }
                if l.heading_reset_counter != self.counters[4] {
                    sp.yaw = _wrap_pi(sp.yaw + l.delta_heading)
                }
            }
        }
        if l.vxy_reset_counter != self.counters[2] {
            self.vel_lp[0].state = self.vel_lp[0].state + l.delta_vxy[0]
            self.vel_lp[1].state = self.vel_lp[1].state + l.delta_vxy[1]
        }
        if l.vz_reset_counter != self.counters[3] {
            self.vel_lp[2].state = self.vel_lp[2].state + l.delta_vz
        }
        self.counters = [
            l.xy_reset_counter,
            l.z_reset_counter,
            l.vxy_reset_counter,
            l.vz_reset_counter,
            l.heading_reset_counter,
        ]
    }

    fn _failsafe_setpoint(self, now: int, s: list[float]) -> TrajectorySetpoint {
        let f = TrajectorySetpoint()
        f.timestamp = now
        if _finite(s[3]) and _finite(s[4]) {
            f.velocity[0] = 0.0
            f.velocity[1] = 0.0
        } else {
            f.acceleration[0] = 0.0
            f.acceleration[1] = 0.0
            f.velocity[2] = self.p.get("MPC_LAND_SPEED")
        }
        if _finite(s[5]) {
            if not _finite(f.velocity[2]) { f.velocity[2] = 0.0 }
        } else {
            f.velocity[2] = NAN
            f.acceleration[2] = 0.3
        }
        return f
    }

    fn _load_setpoint(self, sp: TrajectorySetpoint) -> void {
        for k in 0..3 {
            self.oo[outer.OI_POS_SP + k] = sp.position[k]
            self.oo[outer.OI_VEL_SP + k] = sp.velocity[k]
            self.oo[outer.OI_ACC_SP + k] = sp.acceleration[k]
        }
        self.oo[outer.OI_YAW_SP] = sp.yaw
        self.oo[outer.OI_YAWSPEED_SP] = sp.yawspeed
    }

    fn _update(self, dt: float) -> bool {
        self.oo[outer.OI_DT] = dt
        return outer.position_update(self.pc, self.ob, self.oo)
    }

    #: One `Run()` with the latest topics; `sp_new` holds a trajectory setpoint published since the last run.
    pub fn run(
        self,
        l: VehicleLocalPosition,
        mode: VehicleControlMode,
        land: VehicleLandDetected,
        hte: HoverThrustEstimate?,
        sp_new: TrajectorySetpoint?,
        constraints: VehicleConstraints
    ) -> void {
        self._params()
        self.published = false
        let dt = min(max(_r(float(l.timestamp_sample - self.t_last) * 1e-6), 0.002), 0.04)
        self.t_last = l.timestamp_sample
        self.dt_sum += dt
        self.dt_n += 1
        self._set_filters()
        let pos_on = mode.flag_multicopter_position_control_enabled
        if not self.pos_enabled and pos_on { self.time_pos_enabled = mode.timestamp }
        if self.pos_enabled and not pos_on {
            self.setpoint = TrajectorySetpoint()
            self._load_setpoint(self.setpoint)
        }
        if self.pos_enabled != pos_on or
            self.prev_vel != mode.flag_control_velocity_enabled or
            self.prev_climb != mode.flag_control_climb_rate_enabled {
            self.vel_limit_xy = NAN
            self.vel_limit_up = NAN
            self.vel_limit_down = NAN
            self.time_vel_limit_reset = mode.timestamp
        }
        self.pos_enabled = pos_on
        self.prev_vel = mode.flag_control_velocity_enabled
        self.prev_climb = mode.flag_control_climb_rate_enabled
        if hte is not null {
            let h = hte ?? (throw ValueError("unreachable"))
            if h.valid { outer.update_hover_thrust(self.pc, self.oo, h.hover_thrust) }
        }
        let s = self._states(l, dt)
        if sp_new is not null { self.setpoint = (sp_new ?? (throw ValueError("unreachable"))).copy() }
        self._adjust_resets(l)
        let now = l.timestamp_sample
        if pos_on and self.setpoint.timestamp < self.time_pos_enabled and now > self.time_pos_enabled {
            self.setpoint = self._failsafe_setpoint(now, s)
        }
        if pos_on and self.setpoint.timestamp >= self.time_pos_enabled {
            var speed_up = constraints.speed_up
            let up_max = self.p.get("MPC_Z_VEL_MAX_UP")
            let dn_max = self.p.get("MPC_Z_VEL_MAX_DN")
            if not _finite(speed_up) or speed_up > up_max { speed_up = up_max }
            var speed_down = constraints.speed_down
            var want_takeoff = constraints.want_takeoff
            let sp = self.setpoint
            if mode.flag_control_offboard_enabled {
                let recent = mode.flag_armed and now < sp.timestamp + 1000000
                want_takeoff = recent and
                    (_finite(sp.position[2]) and sp.position[2] < s[2] or
                        _finite(sp.velocity[2]) and sp.velocity[2] < 0.0 or
                        _finite(sp.acceleration[2]) and sp.acceleration[2] < 0.0)
                speed_up = up_max
                speed_down = dn_max
            }
            let skip = self.p.get_bool("COM_THROW_EN")
            self.takeoff.update_state(mode.flag_armed, land.landed, want_takeoff, skip, now)
            let ts = self.takeoff.state
            let not_taken_off = ts < TAKEOFF_RAMPUP
            let flying = ts >= TAKEOFF_FLIGHT
            let ground_contact = flying and land.ground_contact
            self.ob[outer.OB_DECOUPLE] = self.p.get_int("MPC_ACC_DECOUPLE") != 0 or
                not_taken_off or
                ground_contact
            if not flying {
                self.pc[outer.PC_HOVER] = min(max(_r(self.p.get("MPC_THR_HOVER")), 0.1), 0.9)
            }
            var use = sp.copy()
            if ts == TAKEOFF_RAMPUP and _finite(use.velocity[2]) { use.acceleration[2] = NAN }
            if not_taken_off or ground_contact {
                use = TrajectorySetpoint()
                use.timestamp = now
                use.acceleration = [0.0, 0.0, 100.0]
                for k in 0..3 { self.pc[outer.PC_VEL_INT + k] = 0.0 }
            }
            let tilt_deg = if ts < TAKEOFF_FLIGHT {
                self.p.get("MPC_TILTMAX_LND")
            } else {
                self.p.get("MPC_TILTMAX_AIR")
            }
            let target = radians32(tilt_deg)
            let step = _r(0.2 * dt)
            self.tilt_limit = min(max(target, self.tilt_limit - step), self.tilt_limit + step)
            self.pc[outer.PC_TILT] = self.tilt_limit
            let speed_up_v = speed_up
            let speed_dn_v = if _finite(speed_down) { speed_down } else { dn_max }
            self.pc[outer.PC_THR_MIN] = if flying { _r(self.p.get("MPC_THR_MIN")) } else { 0.0 }
            self.pc[outer.PC_THR_MAX] = _r(self.p.get("MPC_THR_MAX"))
            var max_xy = self.p.get("MPC_XY_VEL_MAX")
            if _finite(l.vxy_max) { max_xy = min(max_xy, l.vxy_max) }
            var lim_up = min(speed_up_v, up_max)
            var lim_dn = max(speed_dn_v, 0.0)
            let vxy = _r(math.sqrt(s[3] * s[3] + s[4] * s[4]))
            max_xy = self._decay(0, vxy, max_xy, now, dt)
            lim_up = self._decay(1, -s[5], lim_up, now, dt)
            lim_dn = self._decay(2, s[5], lim_dn, now, dt)
            lim_up = self.takeoff.update_ramp(dt, lim_up)
            self.pc[outer.PC_LIM_VH] = max_xy
            self.pc[outer.PC_LIM_VUP] = lim_up
            self.pc[outer.PC_LIM_VDN] = lim_dn
            self._load_setpoint(use)
            var vz_state = s[5]
            if not _finite(use.position[2]) and
                _finite(use.velocity[2]) and
                abs(use.velocity[2]) > 1.1920929e-07 and
                _finite(l.z_deriv) and
                l.z_valid and
                l.v_z_valid {
                let w = min(abs(use.velocity[2]) / self.p.get("MPC_LAND_SPEED"), 1.0)
                vz_state = _r(_r(l.z_deriv * w) + _r(l.vz * _r(1.0 - w)))
            }
            if (not _finite(use.velocity[0]) or not _finite(use.velocity[1])) and
                (not _finite(use.position[0]) or not _finite(use.position[1])) {
                self.pc[outer.PC_VEL_INT] = 0.0
                self.pc[outer.PC_VEL_INT + 1] = 0.0
            }
            for k in 0..3 {
                self.oo[outer.OI_POS + k] = s[k]
                self.oo[outer.OI_VEL + k] = s[3 + k]
                self.oo[outer.OI_ACC + k] = s[6 + k]
            }
            self.oo[outer.OI_VEL + 2] = vz_state
            self.oo[outer.OI_YAW] = s[9]
            if self._update(dt) {
                self.last_valid = use.copy()
            } else {
                if now < self.last_valid.timestamp + 200000 { self._load_setpoint(self.last_valid) }
                if not self._update(dt) {
                    self._load_setpoint(self._failsafe_setpoint(now, s))
                    self.pc[outer.PC_LIM_VH] = self.p.get("MPC_XY_VEL_MAX")
                    self.pc[outer.PC_LIM_VUP] = up_max
                    self.pc[outer.PC_LIM_VDN] = dn_max
                    let _ok = self._update(dt)
                }
            }
            outer.thrust_to_attitude(self.oo)
            let a = self.att_sp
            a.timestamp = now
            let o = outer.OO_QD
            a.q_d = [self.oo[o], self.oo[o + 1], self.oo[o + 2], self.oo[o + 3]]
            a.thrust_body = [0.0, 0.0, self.oo[outer.OO_THRUST_Z]]
            a.yaw_sp_move_rate = self.oo[outer.OO_YAWSPEED_SP]
            for k in 0..3 {
                self.local_pos_sp[k] = self.oo[outer.OI_POS_SP + k]
                self.local_pos_sp[3 + k] = self.oo[outer.OO_VEL_SP + k]
                self.local_pos_sp[6 + k] = self.oo[outer.OO_ACC_SP + k]
            }
            self.published = true
        } else {
            self.takeoff.update_state(mode.flag_armed, land.landed, false, true, now)
            for k in 0..3 { self.pc[outer.PC_VEL_INT + k] = 0.0 }
        }
    }

    fn _decay(self, which: int, measured: float, limit: float, now: int, dt: float) -> float {
        var ramp = if which == 0 {
            self.vel_limit_xy
        } elif which == 1 {
            self.vel_limit_up
        } else {
            self.vel_limit_down
        }
        if _finite(ramp) {
            if now > self.time_vel_limit_reset + 1000000 { ramp = max(_r(ramp - _r(5.0 * dt)), 0.0) }
        } else {
            ramp = if _finite(measured) { max(measured, 0.0) } else { 0.0 }
        }
        if which == 0 {
            self.vel_limit_xy = ramp
        } elif which == 1 {
            self.vel_limit_up = ramp
        } else {
            self.vel_limit_down = ramp
        }
        return max(limit, ramp)
    }

    #: The current hover thrust the controller uses.
    pub fn hover_thrust(self) -> float { return self.pc[outer.PC_HOVER] }
}

#: mc_att_control: one `run` per vehicle_attitude; publishes the body rate setpoint and thrust.
pub class AttitudeControlModule {
    pub var ac: list[float]
    pub var ob: list[bool]
    pub var oo: list[float]
    pub var rates_sp: list[float]
    pub var thrust_body: list[float]
    pub var published: bool
    var last_sp: int
    var p: ParamStore
    var pversion: int

    pub fn init(self, p: ParamStore) {
        self.p = p
        self.pversion = p.version
        self.ac = attitude_buffer(p.to_params())
        self.ob = [false] * outer.OB_SIZE
        self.oo = [0.0] * outer.OO_SIZE
        self.rates_sp = [0.0, 0.0, 0.0]
        self.thrust_body = [0.0, 0.0, 0.0]
        self.published = false
        self.last_sp = 0
    }

    fn _params(self) -> void {
        if self.pversion == self.p.version { return }
        self.pversion = self.p.version
        let fresh = attitude_buffer(self.p.to_params())
        for k in 0..outer.AC_QREF { self.ac[k] = fresh[k] }
    }

    #: One `Run()`: attitude `att`, the latest attitude setpoint `sp`.
    pub fn run(self, att: VehicleAttitude, mode: VehicleControlMode, sp: VehicleAttitudeSetpoint) -> void {
        self._params()
        self.published = false
        if not mode.flag_control_attitude_enabled { return }
        if sp.timestamp > self.last_sp {
            let sdt = if self.last_sp > 0 { _r(float(sp.timestamp - self.last_sp) * 1e-6) } else { -1.0 }
            for k in 0..4 { self.oo[outer.OO_QD + k] = sp.q_d[k] }
            self.oo[outer.OO_YAWSPEED_SP] = sp.yaw_sp_move_rate
            self.oo[outer.OI_SP_DT] = sdt
            if outer.attitude_set_setpoint(self.ac, self.ob, self.oo) {
                self.thrust_body = sp.thrust_body.copy()
                self.last_sp = sp.timestamp
            }
        }
        for k in 0..4 { self.oo[outer.OI_Q + k] = att.q[k] }
        outer.attitude_update(self.ac, self.oo)
        for k in 0..3 { self.rates_sp[k] = self.oo[outer.OO_RATE_SP + k] }
        self.published = true
    }
}

#: mc_rate_control and control_allocator on each gyro FIFO sample: the inner loop and `actuator_motors`.
pub class RateControlModule {
    pub var inner_loop: InnerLoop
    pub var motors: list[float]
    pub var torque: list[float]
    pub var thrust: list[float]
    var p: ParamStore
    var pversion: int

    pub fn init(self, p: ParamStore) {
        self.p = p
        self.pversion = p.version
        self.inner_loop = InnerLoop(p.to_params(), 250.0)
        self.motors = [0.0, 0.0, 0.0, 0.0]
        self.torque = [0.0, 0.0, 0.0]
        self.thrust = [0.0, 0.0, 0.0]
    }

    #: One cycle on the gyro sample (bias removed) at `ts`; `rates_sp`/`thrust_sp` from the attitude controller.
    pub fn run(
        self,
        ts: int,
        gyro: list[float],
        rates_sp: list[float],
        thrust_sp: list[float],
        armed: bool,
        landed: bool
    ) -> void {
        let il = self.inner_loop
        il.step(
            ts,
            vec3(gyro[0], gyro[1], gyro[2]),
            vec3(rates_sp[0], rates_sp[1], rates_sp[2]),
            vec3(thrust_sp[0], thrust_sp[1], thrust_sp[2]),
            armed,
            landed
        )
        for k in 0..4 { self.motors[k] = il.io[inner.OUT_MOTORS + k] }
        for k in 0..3 {
            self.torque[k] = il.io[inner.OUT_TORQUE + k]
            self.thrust[k] = thrust_sp[k]
        }
    }

    #: Filtered body rates of the last cycle (`vehicle_angular_velocity`).
    pub fn rates(self) -> list[float] {
        let il = self.inner_loop
        return [il.io[inner.OUT_RATES], il.io[inner.OUT_RATES + 1], il.io[inner.OUT_RATES + 2]]
    }
}
