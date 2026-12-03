#: The inner and outer loops configured from PX4 parameters, as PX4's modules configure them.
#: Setup runs interpreted, rounding every float32 step and taking tan and cos from the f64 library.
from std.linalg import f32, vec3, quat, round32
import std.math as math
from .params import Params, NUM_ROTORS_MAX, NUM_ESC_OUTPUTS
import .inner as inner
import .outer as outer

const PI_F: float = 3.14159265
const TWO_PI_F: float = 6.28318531
const FLT_EPS: float = 1.1920928955078125e-07

fn _r(x: float) -> float { return round32(x) }

#: PX4 `math::radians` in float32.
pub fn radians32(deg: float) -> float { return _r(_r(deg) * _r(_r(math.PI) / 180.0)) }

fn _constrain(v: float, lo: float, hi: float) -> float {
    if v < lo { return lo }
    if v > hi { return hi }
    return v
}

fn _valid_cutoff(fs: float, fc: float) -> bool {
    return fs > 0.0 and fc > 0.0 and fc < _r(fs / 2.0) and math.is_finite(fs) and math.is_finite(fc)
}

#: PX4 `AlphaFilter::setCutoffFreq(sample_freq, cutoff)` on the block at `o`.
pub fn alpha_cutoff(b: list[float], o: int, fs: float, fc: float) -> bool {
    if not _valid_cutoff(fs, fc) { return false }
    inner.alpha_set_parameters(b, o, _r(1.0 / _r(fs)), _r(1.0 / _r(_r(TWO_PI_F) * _r(fc))))
    return true
}

#: PX4 `AlphaFilter::setCutoffFreq(cutoff)`: only the time constant.
pub fn alpha_time_constant(b: list[float], o: int, fc: float) -> void {
    b[o + inner.AF_TAU] = if fc > FLT_EPS { _r(1.0 / _r(_r(TWO_PI_F) * _r(fc))) } else { 0.0 }
}

fn _lpf_disable(b: list[float], o: int) -> void {
    for k in 0..inner.LP_SIZE { b[o + k] = 0.0 }
    b[o + inner.LP_B0] = 1.0
}

#: PX4 `LowPassFilter2p::set_cutoff_frequency` on the block at `o` (delays cleared).
pub fn lpf_cutoff(b: list[float], o: int, fs: float, fc: float) -> void {
    if not _valid_cutoff(fs, fc) {
        _lpf_disable(b, o)
        return
    }
    let pi = _r(PI_F)
    let cutoff = max(_r(fc), _r(_r(fs) * _r(0.001)))
    let fr = _r(_r(fs) / cutoff)
    let ohm = _r(math.tan(_r(pi / fr)))
    let cos4 = _r(math.cos(_r(pi / 4.0)))
    let two_cos_ohm = _r(_r(2.0 * cos4) * ohm)
    let ohm2 = _r(ohm * ohm)
    let c = _r(_r(1.0 + two_cos_ohm) + ohm2)
    let b0 = _r(ohm2 / c)
    let coef = [
        _r(_r(2.0 * _r(ohm2 - 1.0)) / c),
        _r(_r(_r(1.0 - two_cos_ohm) + ohm2) / c),
        b0,
        _r(2.0 * b0),
        b0,
    ]
    for v in coef {
        if not math.is_finite(v) {
            _lpf_disable(b, o)
            return
        }
    }
    for k in 0..5 { b[o + k] = coef[k] }
    b[o + inner.LP_D1] = 0.0
    b[o + inner.LP_D2] = 0.0
}

fn _notch_disable(b: list[float], o: int) -> void {
    for k in 0..inner.NF_SIZE { b[o + k] = 0.0 }
    b[o + inner.NF_B0] = 1.0
}

#: PX4 `NotchFilter::setParameters` on a fresh block at `o`, which then resets on its next sample.
pub fn notch_parameters(b: list[float], o: int, fs: float, freq: float, bw: float) -> void {
    if fs <= 0.0 or
        freq <= 0.0 or
        bw <= 0.0 or
        freq >= _r(fs / 2.0) or
        not math.is_finite(fs) or
        not math.is_finite(freq) or
        not math.is_finite(bw) {
        _notch_disable(b, o)
        return
    }
    let pi = _r(PI_F)
    let fmin = _r(_r(fs) * _r(0.001))
    let nf = max(_r(freq), fmin)
    let band = max(_r(bw), fmin)
    let alpha = _r(math.tan(_r(_r(pi * band) / _r(fs))))
    let beta = -_r(math.cos(_r(_r(_r(2.0 * pi) * nf) / _r(fs))))
    let a0_inv = _r(1.0 / _r(alpha + 1.0))
    let b1 = _r(_r(2.0 * beta) * a0_inv)
    let a2 = _r(_r(1.0 - alpha) * a0_inv)
    if not math.is_finite(a0_inv) or not math.is_finite(b1) or not math.is_finite(a2) {
        _notch_disable(b, o)
        return
    }
    _notch_disable(b, o)
    b[o + inner.NF_A1] = b1
    b[o + inner.NF_A2] = a2
    b[o + inner.NF_B0] = a0_inv
    b[o + inner.NF_B1] = b1
    b[o + inner.NF_B2] = a0_inv
    b[o + inner.NF_FREQ] = nf
}

#: The gyro filter buffer for a sensor at `fs` Hz: PX4 `VehicleAngularVelocity::ResetFilters`.
pub fn gyro_buffer(p: Params, fs: float) -> list[float] {
    var gy: list[float] = [0.0] * inner.GY_SIZE
    gy[inner.GY_FS] = _r(fs)
    for axis in 0..3 {
        let base = axis * inner.GY_AXIS
        lpf_cutoff(gy, base + inner.GY_LPF, fs, p.get("IMU_GYRO_CUTOFF"))
        inner.lpf_reset(gy, base + inner.GY_LPF, 0.0)
        notch_parameters(
            gy,
            base + inner.GY_NOTCH0,
            fs,
            p.get("IMU_GYRO_NF0_FRQ"),
            p.get("IMU_GYRO_NF0_BW")
        )
        notch_parameters(
            gy,
            base + inner.GY_NOTCH1,
            fs,
            p.get("IMU_GYRO_NF1_FRQ"),
            p.get("IMU_GYRO_NF1_BW")
        )
        let dcut = p.get("IMU_DGYRO_CUTOFF")
        if not (dcut > 0.0 and alpha_cutoff(gy, base + inner.GY_DTERM, fs, dcut)) {
            gy[base + inner.GY_DTERM + inner.AF_ALPHA] = 1.0
        }
    }
    return gy
}

#: The rate controller buffer: PX4 `MulticopterRateControl::parameters_updated`.
pub fn rate_buffer(p: Params) -> list[float] {
    var rc: list[float] = [0.0] * inner.RC_SIZE
    let axes = ["ROLLRATE", "PITCHRATE", "YAWRATE"]
    let limits = ["MC_RR_INT_LIM", "MC_PR_INT_LIM", "MC_YR_INT_LIM"]
    for i in 0..3 {
        let k = _r(p.get(f"MC_{axes[i]}_K"))
        rc[inner.RC_P + i] = _r(k * _r(p.get(f"MC_{axes[i]}_P")))
        rc[inner.RC_I + i] = _r(k * _r(p.get(f"MC_{axes[i]}_I")))
        rc[inner.RC_D + i] = _r(k * _r(p.get(f"MC_{axes[i]}_D")))
        rc[inner.RC_FF + i] = _r(p.get(f"MC_{axes[i]}_FF"))
        rc[inner.RC_LIM + i] = _r(p.get(limits[i]))
    }
    alpha_time_constant(rc, inner.RC_YAW, p.get("MC_YAW_TQ_CUTOFF"))
    return rc
}

#: The rotor rows `[px, py, pz, ax, ay, az, ct, km]` from the `CA_ROTOR*` parameters.
pub fn rotor_rows(p: Params) -> list[float] {
    let n = min(p.get_int("CA_ROTOR_COUNT"), NUM_ROTORS_MAX)
    var rows: list[float] = []
    for i in 0..n {
        for field in ["PX", "PY", "PZ", "AX", "AY", "AZ", "CT", "KM"] {
            rows.push(_r(p.get(f"CA_ROTOR{i}_{field}")))
        }
    }
    if rows.len() == 0 { rows.push(0.0) }
    return rows
}

#: The allocator buffer, integer and flag state for a multirotor: effectiveness, pseudo-inverse,
#: actuator limits, airmode, thrust model and the ESC output range.
pub fn allocator_state(p: Params) -> tuple[list[float], list[int], list[bool]] {
    var ca: list[float] = [0.0] * inner.CA_SIZE
    var iv: list[int] = [0] * inner.IV_SIZE
    var bv: list[bool] = [false] * inner.BV_SIZE
    let n = min(p.get_int("CA_ROTOR_COUNT"), NUM_ROTORS_MAX)
    let rev = p.get_int("CA_R_REV")
    iv[inner.IV_N] = n
    iv[inner.IV_AIRMODE] = p.get_int("MC_AIRMODE")
    iv[inner.IV_REVERSIBLE] = rev
    for i in 0..inner.NUM_ACTUATORS {
        ca[inner.CA_MIN + i] = if i < n and rev >> i & 1 == 1 { -1.0 } else { 0.0 }
        ca[inner.CA_MAX + i] = 1.0
        let k = i + 1
        let esc = if k <= NUM_ESC_OUTPUTS { k } else { NUM_ESC_OUTPUTS }
        ca[inner.CA_ESC_MIN + i] = _r(p.get(f"SIM_GZ_EC_MIN{esc}"))
        ca[inner.CA_ESC_MAX + i] = _r(p.get(f"SIM_GZ_EC_MAX{esc}"))
        ca[inner.CA_ESC_DIS + i] = _r(p.get(f"SIM_GZ_EC_DIS{esc}"))
    }
    ca[inner.CA_THR_MDL] = _r(p.get("THR_MDL_FAC"))
    var tmp: list[float] = [0.0] * inner.TMP_SIZE
    inner.configure_allocator(ca, iv, bv, rotor_rows(p), tmp)
    bv[inner.BV_ARMED] = true
    return (ca, iv, bv)
}

#: The position controller buffer: PX4 `MulticopterPositionControl` gains and limits in flight.
pub fn position_buffer(p: Params) -> list[float] {
    var pc: list[float] = [0.0] * outer.PC_SIZE
    let xy_p = _r(p.get("MPC_XY_P"))
    pc[outer.PC_POS_P] = xy_p
    pc[outer.PC_POS_P + 1] = xy_p
    pc[outer.PC_POS_P + 2] = _r(p.get("MPC_Z_P"))
    for (slot, kind) in [(outer.PC_VEL_P, "P"), (outer.PC_VEL_I, "I"), (outer.PC_VEL_D, "D")] {
        let xy = _r(p.get(f"MPC_XY_VEL_{kind}_ACC"))
        pc[slot] = xy
        pc[slot + 1] = xy
        pc[slot + 2] = _r(p.get(f"MPC_Z_VEL_{kind}_ACC"))
    }
    pc[outer.PC_LIM_VH] = _r(p.get("MPC_XY_VEL_MAX"))
    pc[outer.PC_LIM_VUP] = _r(p.get("MPC_Z_VEL_MAX_UP"))
    pc[outer.PC_LIM_VDN] = _r(p.get("MPC_Z_VEL_MAX_DN"))
    pc[outer.PC_THR_MIN] = max(_r(p.get("MPC_THR_MIN")), _r(10e-4))
    pc[outer.PC_THR_MAX] = _r(p.get("MPC_THR_MAX"))
    pc[outer.PC_XY_MARG] = _r(p.get("MPC_THR_XY_MARG"))
    pc[outer.PC_TILT] = radians32(p.get("MPC_TILTMAX_AIR"))
    pc[outer.PC_HOVER] = _constrain(_r(p.get("MPC_THR_HOVER")), _r(0.1), _r(0.9))
    return pc
}

#: The attitude controller buffer: PX4 `MulticopterAttitudeControl::parameters_updated`.
pub fn attitude_buffer(p: Params) -> list[float] {
    var ac: list[float] = [0.0] * outer.AC_SIZE
    let yaw_w = _constrain(_r(p.get("MC_YAW_WEIGHT")), 0.0, 1.0)
    ac[outer.AC_GAIN] = _r(p.get("MC_ROLL_P"))
    ac[outer.AC_GAIN + 1] = _r(p.get("MC_PITCH_P"))
    var yaw_p = _r(p.get("MC_YAW_P"))
    if yaw_w > _r(1e-4) { yaw_p = _r(yaw_p / yaw_w) }
    ac[outer.AC_GAIN + 2] = yaw_p
    ac[outer.AC_YAW_W] = yaw_w
    ac[outer.AC_RATE_LIM] = radians32(p.get("MC_ROLLRATE_MAX"))
    ac[outer.AC_RATE_LIM + 1] = radians32(p.get("MC_PITCHRATE_MAX"))
    ac[outer.AC_RATE_LIM + 2] = radians32(p.get("MC_YAWRATE_MAX"))
    let wn = max(_r(p.get("MC_REF_W_N")), _r(0.1))
    ac[outer.AC_WN] = wn
    ac[outer.AC_KQ] = _r(wn * wn)
    ac[outer.AC_FF_GAIN] = _constrain(_r(p.get("MC_REF_FF")), 0.0, 1.0)
    ac[outer.AC_FF_MAX] = max(radians32(p.get("MC_REF_FF_MAX")), 0.0)
    ac[outer.AC_QREF] = 1.0
    return ac
}

#: The inner loop (gyro filters, rate control, allocation) configured from PX4 parameters.
#:
#: ```
#: let fc = InnerLoop(x500(), 250.0)
#: fc.step(4000, vec3(0.0, 0.0, 0.0), vec3(0.1, 0.0, 0.0), vec3(0.0, 0.0, -0.6))
#: fc.motors()       # four values in [0, 1]
#: ```
pub class InnerLoop {
    pub var gy: list[float]
    pub var rc: list[float]
    pub var ca: list[float]
    pub var iv: list[int]
    pub var bv: list[bool]
    pub var io: list[float]

    pub fn init(self, p: Params, gyro_rate_hz: float) {
        self.gy = gyro_buffer(p, gyro_rate_hz)
        self.rc = rate_buffer(p)
        let (ca, iv, bv) = allocator_state(p)
        self.ca = ca
        self.iv = iv
        self.bv = bv
        self.io = [0.0] * inner.IO_SIZE
    }

    #: One cycle on a gyro sample stamped `ts_us`, with a rate setpoint (rad/s, NaN to hold the
    #: measured rate) and a body thrust setpoint (normalized, z up negative).
    pub fn step(
        self,
        ts_us: int,
        gyro: vec3,
        rate_sp: vec3,
        thrust_sp: vec3,
        armed: bool = true,
        landed: bool = false
    ) -> void {
        self.iv[inner.IV_TS] = ts_us
        self.bv[inner.BV_ARMED] = armed
        self.bv[inner.BV_LANDED] = landed
        for (k, v) in [gyro.x, gyro.y, gyro.z, rate_sp.x, rate_sp.y, rate_sp.z, thrust_sp.x, thrust_sp.y, thrust_sp.z].enumerate() {
            self.io[k] = v
        }
        inner.inner_step(self.gy, self.rc, self.ca, self.iv, self.bv, self.io)
    }

    #: Filtered angular velocity of the last cycle.
    pub fn rates(self) -> vec3 {
        return vec3(
            self.io[inner.OUT_RATES],
            self.io[inner.OUT_RATES + 1],
            self.io[inner.OUT_RATES + 2]
        )
    }

    #: Normalized torque setpoint of the last cycle.
    pub fn torque(self) -> vec3 {
        return vec3(
            self.io[inner.OUT_TORQUE],
            self.io[inner.OUT_TORQUE + 1],
            self.io[inner.OUT_TORQUE + 2]
        )
    }

    #: `actuator_motors` controls for the configured motors, in [0, 1].
    pub fn motors(self) -> list[float] {
        return [self.io[inner.OUT_MOTORS + i] for i in 0..self.iv[inner.IV_N]]
    }

    #: Output-driver values for the configured motors (ESC rad/s for the gz x500).
    pub fn esc(self) -> list[float] {
        return [self.io[inner.OUT_ESC + i] for i in 0..self.iv[inner.IV_N]]
    }
}

#: The outer loop (position control, thrust to attitude, attitude control) from PX4 parameters.
pub class OuterLoop {
    pub var pc: list[float]
    pub var ac: list[float]
    pub var ob: list[bool]
    pub var oo: list[float]

    pub fn init(self, p: Params) {
        self.pc = position_buffer(p)
        self.ac = attitude_buffer(p)
        self.ob = [false] * outer.OB_SIZE
        self.ob[outer.OB_DECOUPLE] = p.get_int("MPC_ACC_DECOUPLE") != 0
        self.oo = [0.0] * outer.OO_SIZE
    }

    #: One cycle: NED position, velocity and acceleration with heading, the trajectory setpoint
    #: (NaN components are unused), the attitude `q` and the step `dt` in seconds. Returns the
    #: body rate setpoint.
    pub fn step(
        self,
        pos: vec3,
        vel: vec3,
        acc: vec3,
        yaw: float,
        pos_sp: vec3,
        vel_sp: vec3,
        acc_sp: vec3,
        yaw_sp: float,
        yawspeed_sp: float,
        q: quat,
        dt: float
    ) -> vec3 {
        let values = [
            pos.x,
            pos.y,
            pos.z,
            vel.x,
            vel.y,
            vel.z,
            acc.x,
            acc.y,
            acc.z,
            yaw,
            pos_sp.x,
            pos_sp.y,
            pos_sp.z,
            vel_sp.x,
            vel_sp.y,
            vel_sp.z,
            acc_sp.x,
            acc_sp.y,
            acc_sp.z,
            yaw_sp,
            yawspeed_sp,
            q.w,
            q.x,
            q.y,
            q.z,
            dt,
            dt,
        ]
        for (k, v) in values.enumerate() { self.oo[k] = v }
        outer.outer_step(self.pc, self.ac, self.ob, self.oo)
        return vec3(
            self.oo[outer.OO_RATE_SP],
            self.oo[outer.OO_RATE_SP + 1],
            self.oo[outer.OO_RATE_SP + 2]
        )
    }

    #: Collective body thrust (z, negative up) of the last cycle.
    pub fn thrust_z(self) -> float { return self.oo[outer.OO_THRUST_Z] }

    #: Attitude setpoint of the last cycle.
    pub fn attitude_setpoint(self) -> quat {
        let o = outer.OO_QD
        return quat(self.oo[o + 1], self.oo[o + 2], self.oo[o + 3], self.oo[o])
    }
}
