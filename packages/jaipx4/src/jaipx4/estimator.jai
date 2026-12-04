#: JaiPX4 EKF2 handle: the buffers of `jaipx4.ekf` with PX4's EKF2 parameter names and x500 SITL defaults,
#: and the Ekf input calls (IMU, magnetometer, barometer, GNSS, airspeed, landed, at-rest, fixed-wing and transition
#: flags).
from std.linalg import round32
import .ekf as ekf
from .wmm import wmm_tables

let _F_PARAMS: dict[str, int] = {
    "EKF2_DELAY_MAX": ekf.P_DELAY_MAX,
    "EKF2_GYR_NOISE": ekf.P_GYR_NOISE,
    "EKF2_ACC_NOISE": ekf.P_ACC_NOISE,
    "EKF2_GYR_B_NOISE": ekf.P_GYR_B_NOISE,
    "EKF2_ACC_B_NOISE": ekf.P_ACC_B_NOISE,
    "EKF2_WIND_NSD": ekf.P_WIND_NSD,
    "EKF2_GBIAS_INIT": ekf.P_GBIAS_INIT,
    "EKF2_ABIAS_INIT": ekf.P_ABIAS_INIT,
    "EKF2_ANGERR_INIT": ekf.P_ANGERR_INIT,
    "EKF2_BARO_DELAY": ekf.P_BARO_DELAY,
    "EKF2_BARO_NOISE": ekf.P_BARO_NOISE,
    "EKF2_BARO_GATE": ekf.P_BARO_GATE,
    "EKF2_GND_EFF_DZ": ekf.P_GND_EFF_DZ,
    "EKF2_GND_MAX_HGT": ekf.P_GND_MAX_HGT,
    "EKF2_GPS_V_NOISE": ekf.P_GPS_V_NOISE,
    "EKF2_GPS_P_NOISE": ekf.P_GPS_P_NOISE,
    "EKF2_GPS_P_GATE": ekf.P_GPS_P_GATE,
    "EKF2_GPS_V_GATE": ekf.P_GPS_V_GATE,
    "EKF2_GSF_TAS": ekf.P_GSF_TAS,
    "EKF2_NOAID_NOISE": ekf.P_NOAID_NOISE,
    "EKF2_HDG_GATE": ekf.P_HDG_GATE,
    "EKF2_HEAD_NOISE": ekf.P_HEAD_NOISE,
    "EKF2_MAG_DELAY": ekf.P_MAG_DELAY,
    "EKF2_MAG_E_NOISE": ekf.P_MAG_E_NOISE,
    "EKF2_MAG_B_NOISE": ekf.P_MAG_B_NOISE,
    "EKF2_MAG_NOISE": ekf.P_MAG_NOISE,
    "EKF2_MAG_DECL": ekf.P_MAG_DECL,
    "EKF2_MAG_GATE": ekf.P_MAG_GATE,
    "EKF2_MAG_ACCLIM": ekf.P_MAG_ACCLIM,
    "EKF2_MAG_CHK_STR": ekf.P_MAG_CHK_STR,
    "EKF2_MAG_CHK_INC": ekf.P_MAG_CHK_INC,
    "EKF2_ABL_LIM": ekf.P_ABL_LIM,
    "EKF2_ABL_ACCLIM": ekf.P_ABL_ACCLIM,
    "EKF2_ABL_GYRLIM": ekf.P_ABL_GYRLIM,
    "EKF2_ABL_TAU": ekf.P_ABL_TAU,
    "EKF2_GYR_B_LIM": ekf.P_GYR_B_LIM,
    "EKF2_MIN_RNG": ekf.P_MIN_RNG,
    "EKF2_TERR_NOISE": ekf.P_TERR_NOISE,
    "EKF2_TERR_GRAD": ekf.P_TERR_GRAD,
    "EKF2_VEL_LIM": ekf.P_VEL_LIM,
    "EKF2_ARSP_THR": ekf.P_ARSP_THR,
    "EKF2_GRAV_NOISE": ekf.P_GRAV_NOISE,
    "EKF2_ASP_DELAY": ekf.P_ASP_DELAY,
    "EKF2_TAS_GATE": ekf.P_TAS_GATE,
    "EKF2_EAS_NOISE": ekf.P_EAS_NOISE,
    "EKF2_BETA_GATE": ekf.P_BETA_GATE,
    "EKF2_BETA_NOISE": ekf.P_BETA_NOISE,
}

let _N_PARAMS: dict[str, int] = {
    "EKF2_PREDICT_US": ekf.PN_PREDICT_US,
    "EKF2_IMU_CTRL": ekf.PN_IMU_CTRL,
    "EKF2_HGT_REF": ekf.PN_HGT_REF,
    "EKF2_BARO_CTRL": ekf.PN_BARO_CTRL,
    "EKF2_GPS_CTRL": ekf.PN_GPS_CTRL,
    "EKF2_GPS_MODE": ekf.PN_GPS_MODE,
    "EKF2_DECL_TYPE": ekf.PN_DECL_TYPE,
    "EKF2_MAG_TYPE": ekf.PN_MAG_TYPE,
    "EKF2_SYNT_MAG_Z": ekf.PN_SYNT_MAG_Z,
    "EKF2_MAG_CHECK": ekf.PN_MAG_CHECK,
    "EKF2_NOAID_TOUT": ekf.PN_NOAID_TOUT,
    "EKF2_RNG_CTRL": ekf.PN_RNG_CTRL,
    "EKF2_DRAG_CTRL": ekf.PN_DRAG_CTRL,
    "EKF2_FUSE_BETA": ekf.PN_FUSE_BETA,
}

#: EKF2 parameter defaults (src/modules/ekf2/*.yaml) with SITL's EKF2_GPS_YAW_RST, for the x500.
pub let X500_EKF2: dict[str, float] = {
    "EKF2_PREDICT_US": 10000.0,
    "EKF2_DELAY_MAX": 200.0,
    "EKF2_IMU_CTRL": 7.0,
    "EKF2_VEL_LIM": 100.0,
    "EKF2_SENS_EN": 8191.0,
    "EKF2_HGT_REF": 1.0,
    "EKF2_GYR_NOISE": 0.015,
    "EKF2_ACC_NOISE": 0.35,
    "EKF2_GYR_B_NOISE": 0.001,
    "EKF2_ACC_B_NOISE": 0.003,
    "EKF2_WIND_NSD": 0.05,
    "EKF2_GBIAS_INIT": 0.1,
    "EKF2_ABIAS_INIT": 0.2,
    "EKF2_ANGERR_INIT": 0.1,
    "EKF2_BARO_CTRL": 1.0,
    "EKF2_BARO_DELAY": 0.0,
    "EKF2_BARO_NOISE": 3.5,
    "EKF2_BARO_GATE": 5.0,
    "EKF2_GND_EFF_DZ": 4.0,
    "EKF2_GND_MAX_HGT": 0.5,
    "EKF2_GPS_CTRL": 7.0,
    "EKF2_GPS_MODE": 0.0,
    "EKF2_GPS_V_NOISE": 0.3,
    "EKF2_GPS_P_NOISE": 0.5,
    "EKF2_GPS_P_GATE": 5.0,
    "EKF2_GPS_V_GATE": 5.0,
    "EKF2_GSF_TAS": 15.0,
    "EKF2_NOAID_NOISE": 10.0,
    "EKF2_HDG_GATE": 2.6,
    "EKF2_HEAD_NOISE": 0.3,
    "EKF2_MAG_DELAY": 0.0,
    "EKF2_MAG_E_NOISE": 0.001,
    "EKF2_MAG_B_NOISE": 0.0001,
    "EKF2_MAG_NOISE": 0.05,
    "EKF2_MAG_DECL": 0.0,
    "EKF2_MAG_GATE": 3.0,
    "EKF2_DECL_TYPE": 3.0,
    "EKF2_MAG_TYPE": 0.0,
    "EKF2_MAG_ACCLIM": 0.5,
    "EKF2_SYNT_MAG_Z": 0.0,
    "EKF2_MAG_CHECK": 1.0,
    "EKF2_MAG_CHK_STR": 0.2,
    "EKF2_MAG_CHK_INC": 20.0,
    "EKF2_NOAID_TOUT": 5000000.0,
    "EKF2_ABL_LIM": 0.4,
    "EKF2_ABL_ACCLIM": 25.0,
    "EKF2_ABL_GYRLIM": 3.0,
    "EKF2_ABL_TAU": 0.5,
    "EKF2_GYR_B_LIM": 0.15,
    "EKF2_MIN_RNG": 0.01,
    "EKF2_TERR_NOISE": 5.0,
    "EKF2_TERR_GRAD": 0.5,
    "EKF2_RNG_CTRL": 1.0,
    "EKF2_ARSP_THR": 0.0,
    "EKF2_DRAG_CTRL": 0.0,
    "EKF2_GPS_YAW_RST": 0.5,
    "EKF2_ASP_DELAY": 100.0,
    "EKF2_TAS_GATE": 5.0,
    "EKF2_EAS_NOISE": 1.4,
    "EKF2_FUSE_BETA": 0.0,
    "EKF2_BETA_GATE": 5.0,
    "EKF2_BETA_NOISE": 0.3,
}

#: One EKF2 instance: `f`, `d`, `n`, `b` are the buffers `jaipx4.ekf` works on.
pub class Estimator {
    pub var f: list[float]
    pub var d: list[float]
    pub var n: list[int]
    pub var b: list[bool]

    pub fn init(self) {
        self.f = [0.0] * ekf.F_SIZE
        self.d = [0.0] * ekf.D_SIZE
        self.n = [0] * ekf.N_SIZE
        self.b = [false] * ekf.B_SIZE
        let t = wmm_tables()
        for i in 0..t.len() { self.d[ekf.D_WMM + i] = t[i] }
        self.f[ekf.P_GRAV_NOISE] = 1.0
        self.f[ekf.P_BARO_BIAS_NSD] = round32(0.13)
        self.f[ekf.P_GPS_HGT_BIAS_NSD] = round32(0.13)
        ekf.ekf_construct(self.f, self.d, self.n, self.b)
        for name in X500_EKF2.keys() { self.set_param(name, X500_EKF2[name]) }
        ekf.ekf_params_changed(self.f)
    }

    #: Set an EKF2 parameter by its PX4 name (EKF2_SENS_EN sets the sensor enable flags as EKF2.cpp does).
    pub fn set_param(self, name: str, value: float) -> void {
        if name in _F_PARAMS {
            self.f[_F_PARAMS[name]] = round32(value)
        } elif name in _N_PARAMS {
            self.n[_N_PARAMS[name]] = int(value)
        } elif name == "EKF2_SENS_EN" {
            let m = int(value)
            let bits = [0, 2, 3, 8, 9, 10, 11, 12, 4]
            for k in 0..9 { self.b[ekf.B_FC_EN + k] = m >> bits[k] & 1 == 1 }
        } elif name == "EKF2_GPS_YAW_RST" {
            self.n[ekf.PN_GNSS_YAW_WAIT] = int(value * 1.0e6)
        } elif name.starts_with("EKF2_") {
            return
        } else {
            throw ValueError(f"unknown parameter {name}")
        }
    }

    #: IMU sample: time (us), delta angle (rad), delta velocity (m/s), their periods (s), per-axis clipping.
    pub fn set_imu(
        self,
        t: int,
        da: list[float],
        dv: list[float],
        dadt: float,
        dvdt: float,
        clip: list[bool]
    ) -> void {
        self.n[ekf.N_IN + 6] = t
        for k in 0..3 {
            self.f[ekf.F_IN + 16 + k] = round32(da[k])
            self.f[ekf.F_IN + 19 + k] = round32(dv[k])
            self.b[ekf.B_IN + 4 + k] = clip[k]
        }
        self.f[ekf.F_IN + 22] = round32(dadt)
        self.f[ekf.F_IN + 23] = round32(dvdt)
        ekf.ekf_set_imu(self.f, self.d, self.n, self.b)
    }

    #: Magnetometer sample (Gauss, body frame).
    pub fn set_mag(self, t: int, m: list[float], reset: bool) -> void {
        self.n[ekf.N_IN + 6] = t
        for k in 0..3 { self.f[ekf.F_IN + 16 + k] = round32(m[k]) }
        self.b[ekf.B_IN + 4] = reset
        ekf.ekf_set_mag(self.f, self.d, self.n, self.b)
    }

    #: Barometric altitude sample (m).
    pub fn set_baro(self, t: int, hgt: float, reset: bool) -> void {
        self.n[ekf.N_IN + 6] = t
        self.f[ekf.F_IN + 16] = round32(hgt)
        self.b[ekf.B_IN + 4] = reset
        ekf.ekf_set_baro(self.f, self.d, self.n, self.b)
    }

    #: GNSS sample: floats are alt, vel N/E/D, hacc, vacc, sacc, pdop, antenna x/y/z; ints are fix type,
    #: satellites, selection count; flags are spoofed, jammed, usable, sacc passes the strict check.
    pub fn set_gps(
        self,
        t: int,
        lat: float,
        lon: float,
        fl: list[float],
        ints: list[int],
        flags: list[bool]
    ) -> void {
        self.n[ekf.N_IN + 6] = t
        self.d[ekf.D_IN] = lat
        self.d[ekf.D_IN + 1] = lon
        for k in 0..12 { self.f[ekf.F_IN + k] = round32(fl[k]) }
        for k in 0..3 { self.n[ekf.N_IN + k] = ints[k] }
        for k in 0..4 { self.b[ekf.B_IN + k] = flags[k] }
        ekf.ekf_set_gps(self.f, self.d, self.n, self.b)
    }

    #: Airspeed sample: true airspeed (m/s) and the EAS to TAS factor.
    pub fn set_airspeed(self, t: int, tas: float, eas2tas: float) -> void {
        self.n[ekf.N_IN + 6] = t
        self.f[ekf.F_IN + 16] = round32(tas)
        self.f[ekf.F_IN + 17] = round32(eas2tas)
        ekf.ekf_set_airspeed(self.f, self.d, self.n, self.b)
    }

    #: Fixed-wing flight (Ekf::set_is_fixed_wing).
    pub fn set_fixed_wing(self, v: bool) -> void {
        ekf.ekf_set_fixed_wing(self.f, self.d, self.n, self.b, v)
    }

    #: VTOL transition (Ekf::set_in_transition).
    pub fn set_in_transition(self, v: bool) -> void {
        ekf.ekf_set_in_transition(self.f, self.d, self.n, self.b, v)
    }

    #: Landed or flying (Ekf::set_in_air_status).
    pub fn set_in_air(self, v: bool) -> void {
        ekf.ekf_set_in_air(self.f, self.d, self.n, self.b, v)
    }

    #: Vehicle at rest (Ekf::set_vehicle_at_rest).
    pub fn set_at_rest(self, v: bool) -> void {
        ekf.ekf_set_at_rest(self.f, self.d, self.n, self.b, v)
    }

    #: One filter step at the delayed horizon; false when no downsampled IMU sample was ready.
    pub fn update(self) -> bool { return ekf.ekf_update(self.f, self.d, self.n, self.b) }

    #: Bit `i` of the flag block at `base` (control status, fault status or information events) as a word.
    pub fn bits(self, base: int, count: int) -> int {
        var v = 0
        for i in 0..count {
            if self.b[base + i] { v = v | 1 << i }
        }
        return v
    }
}
