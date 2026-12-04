#: PX4's EKF2 module (src/modules/ekf2/EKF2.cpp) around `jaipx4.ekf`: per IMU sample it hands the filter the new
#: airspeed, baro, GNSS and magnetometer data and the delayed system flags, runs an update and publishes local and
#: global position and attitude from the output predictor.
from std.linalg import round32
import std.math as math
import .ekf as ekf
from .estimator import Estimator
from .paramstore import ParamStore
from .sensors import SensorFrontEnd
from .topics import VehicleLocalPosition, VehicleGlobalPosition, VehicleAttitude

#: One EKF2 instance with its publications.
pub class Ekf2 {
    pub var est: Estimator
    pub var r: list[float]
    pub var lpos: VehicleLocalPosition
    pub var gpos: VehicleGlobalPosition
    pub var att: VehicleAttitude
    pub var updated: bool
    pub var gyro_bias: list[float]
    pub var accel_bias: list[float]
    pub var bias_valid: bool
    pub var updates: int
    #: `estimator_status` test ratios and bias variances (`ekf.ST_*` slots), refreshed on each filter update.
    pub var status: list[float]
    pub var status_time: int
    #: `estimator_aid_src_airspeed` and `estimator_aid_src_sideslip` (`ekf.AR_*` slots), refreshed on each filter update.
    pub var aid_airspeed: list[float]
    pub var aid_sideslip: list[float]
    var flags: list[list[any]]
    var last_flags: list[bool]
    var bias_last: list[float]
    var bias_last_ts: int
    var status_flags_last: list[bool]?
    var aspd_valid: list[float]?
    var aspd_raw: list[float]?
    var aspd_valid_last: int
    var baro_device_id: int
    var baro_calibration_count: int

    pub fn init(self, p: ParamStore) {
        self.est = Estimator()
        for i in 0..p.count() {
            let name = p.names[i]
            if name.starts_with("EKF2_") { self.est.set_param(name, p.values[i]) }
        }
        ekf.ekf_params_changed(self.est.f)
        self.r = [0.0] * ekf.R_SIZE
        self.lpos = VehicleLocalPosition()
        self.gpos = VehicleGlobalPosition()
        self.att = VehicleAttitude()
        self.updated = false
        self.gyro_bias = [0.0, 0.0, 0.0]
        self.accel_bias = [0.0, 0.0, 0.0]
        self.bias_valid = false
        self.updates = 0
        self.status = [math.NAN] * ekf.ST_SIZE
        self.status_time = 0
        self.aid_airspeed = [math.NAN] * ekf.AR_SIZE
        self.aid_sideslip = [math.NAN] * ekf.AR_SIZE
        self.aspd_valid = null
        self.aspd_raw = null
        self.aspd_valid_last = 0
        self.flags = []
        self.last_flags = [false, false, false, false, false, false]
        self.bias_last = [0.0] * 9
        self.bias_last_ts = 0
        self.status_flags_last = null
        self.baro_device_id = 0
        self.baro_calibration_count = 0
    }

    #: Queue the system flags (`UpdateSystemFlagsSample`): armed, in air, at rest, in ground effect, flying as a fixed
    #: wing (`vehicle_type`) and in VTOL transition at time `t`.
    pub fn system_flags(
        self,
        t: int,
        armed: bool,
        in_air: bool,
        at_rest: bool,
        gnd_effect: bool,
        fixed_wing: bool = false,
        in_transition: bool = false
    ) -> void {
        let cur = [armed, in_air, at_rest, gnd_effect, fixed_wing, in_transition]
        var same = self.flags.len() > 0
        for k in 0..6 {
            if cur[k] != self.last_flags[k] { same = false }
        }
        if same { return }
        self.last_flags = cur
        let entry: list[any] = [t, armed, in_air, at_rest, gnd_effect, fixed_wing, in_transition]
        self.flags.push(entry)
    }

    fn _apply_flags(self) -> void {
        let e = self.est
        let horizon = e.n[ekf.N_TDELAYED] + 10000
        var pick = -1
        for i in 0..self.flags.len() {
            let t: int = self.flags[i][0]
            if t < horizon { pick = i }
        }
        if pick < 0 { return }
        let fl = self.flags[pick]
        self.flags = self.flags.slice(pick + 1, self.flags.len())
        ekf.ekf_set_armed(e.f, e.d, e.n, e.b, fl[1])
        e.set_at_rest(fl[3])
        e.set_in_air(fl[2])
        e.set_fixed_wing(fl[5])
        e.set_in_transition(fl[6])
        if fl[4] { ekf.ekf_set_gnd_effect(e.f, e.d, e.n, e.b) }
    }

    #: An `airspeed_validated` sample: true and calibrated airspeed (m/s) and its `airspeed_source` (-1 disabled,
    #: 0 ground minus wind, 1 to 3 sensors, 4 synthetic).
    pub fn airspeed_validated(self, t: int, tas: float, cas: float, source: int) -> void {
        self.aspd_valid = [float(t), tas, cas, float(source)]
    }

    #: A raw `airspeed` sample (true and indicated airspeed, m/s), used when no `airspeed_validated` came for 3 s.
    pub fn airspeed(self, t_sample: int, tas: float, ias: float) -> void {
        self.aspd_raw = [float(t_sample), tas, ias]
    }

    #: EKF2::UpdateAirspeedSample at IMU time `now` (ASPD_SCALE_1 taken as 1); `run` calls it.
    pub fn update_airspeed(self, now: int) -> void {
        let e = self.est
        let v = self.aspd_valid
        if v is not null {
            self.aspd_valid = null
            let t = int(v[0])
            let tas = v[1]
            let cas = v[2]
            let source = int(v[3])
            if not math.is_nan(tas) and not math.is_inf(tas) and source > 0 {
                ekf.ekf_set_synthetic_airspeed(e.f, e.d, e.n, e.b, source == 4)
                var cas2tas = 1.0
                if not math.is_nan(cas) and
                    not math.is_inf(cas) and
                    round32(cas) > 1.1920928955078125e-07 {
                    cas2tas = round32(round32(tas) / round32(cas))
                }
                e.set_airspeed(t, tas, cas2tas)
            }
            self.aspd_valid_last = t
            return
        }
        let r = self.aspd_raw
        if r is null or now - self.aspd_valid_last <= 3000000 { return }
        self.aspd_raw = null
        let tas = r[1]
        let ias = r[2]
        if math.is_nan(tas) or
            math.is_inf(tas) or
            math.is_nan(ias) or
            math.is_inf(ias) or
            not ias > 0.0 {
            return
        }
        e.set_airspeed(int(r[0]), tas, round32(round32(tas) / round32(ias)))
    }

    #: One `Run()` on a new IMU sample from `s`; returns whether the filter updated (local position published).
    pub fn run(self, s: SensorFrontEnd) -> bool {
        let e = self.est
        let t = s.imu_ts
        let gdt = round32(round32(float(s.gyro_dt)) * round32(1e-6))
        let adt = round32(round32(float(s.accel_dt)) * round32(1e-6))
        let da = [
            round32(s.gyro_rad[0] * gdt),
            round32(s.gyro_rad[1] * gdt),
            round32(s.gyro_rad[2] * gdt),
        ]
        let dv = [round32(s.accel[0] * adt), round32(s.accel[1] * adt), round32(s.accel[2] * adt)]
        e.set_imu(t, da, dv, gdt, adt, s.take_clipping())
        self.update_airspeed(t)
        if s.baro_new {
            let reset = s.air_baro_device_id != self.baro_device_id or
                s.air_calibration_count != self.baro_calibration_count
            if reset {
                self.baro_device_id = s.air_baro_device_id
                self.baro_calibration_count = s.air_calibration_count
            }
            e.set_baro(s.baro_ts, s.baro_alt, reset)
        }
        if s.gps_new {
            let pdop = 0.0
            let fl: list[float] = [
                s.gps_alt,
                s.gps_vel[0],
                s.gps_vel[1],
                s.gps_vel[2],
                s.gps_eph,
                s.gps_epv,
                s.gps_sacc,
                pdop,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
            let ints: list[int] = [s.gps_fix, s.gps_nsats, s.gps_selection_count]
            let flags: list[bool] = [false, false, s.gps_usable, s.gps_sacc_strict]
            e.set_gps(s.gps_ts_sample, s.gps_lat, s.gps_lon, fl, ints, flags)
        }
        if s.mag_new { e.set_mag(s.mag_ts, s.mag, false) }
        self._apply_flags()
        let updated = e.update()
        self.updated = updated
        ekf.ekf_report(e.f, e.d, e.n, e.b, self.r)
        if updated {
            self.updates += 1
            self._publish_local(t)
            self._publish_global(t)
            self._bias()
            self._sensor_bias(s, t)
            self._status_flags(s, t)
            ekf.ekf_status_report(e.f, e.b, self.status)
            ekf.ekf_aid_report(e.f, e.d, e.n, e.b, ekf.A_ASPD, self.aid_airspeed)
            ekf.ekf_aid_report(e.f, e.d, e.n, e.b, ekf.A_BETA, self.aid_sideslip)
            self.status_time = t
        }
        self._publish_attitude(t)
        return updated
    }

    fn _longer(self, a: list[float], b: list[float], o: int, x: float) -> bool {
        var n = 0.0
        for k in 0..3 {
            let d = round32(a[o + k] - b[o + k])
            n = round32(n + round32(d * d))
        }
        return n > round32(round32(x) * round32(x))
    }

    fn _var(self, i: int) -> list[float] {
        let f = self.est.f
        return [
            f[ekf.F_P + 24 * i + i],
            f[ekf.F_P + 24 * (i + 1) + i + 1],
            f[ekf.F_P + 24 * (i + 2) + i + 2],
        ]
    }

    fn _bias_valid(self, v: list[float]) -> bool {
        let z = [0.0, 0.0, 0.0]
        return self._longer(v, z, 0, 0.0) and not self._longer(v, z, 0, 0.1)
    }

    #: EKF2::PublishSensorBias: `estimator_sensor_bias` on a change above 0.001 or after 1 s.
    fn _sensor_bias(self, s: SensorFrontEnd, t: int) -> void {
        let f = self.est.f
        var cur = [0.0] * 9
        for k in 0..3 {
            cur[k] = f[ekf.F_ST + ekf.S_GB + k]
            cur[3 + k] = f[ekf.F_ST + ekf.S_AB + k]
            cur[6 + k] = f[ekf.F_ST + ekf.S_MAGB + k]
        }
        let last = self.bias_last
        if not (self._longer(cur, last, 0, 0.001) or self._longer(cur, last, 3, 0.001) or self._longer(cur, last, 6, 0.001) or t >= self.bias_last_ts + 1000000) {
            return
        }
        self.bias_last = cur
        self.bias_last_ts = t
        s.estimator_bias(
            t,
            self.est.n[ekf.N_TDELAYED],
            s.gyro_device_id,
            s.accel_device_id,
            [cur[0], cur[1], cur[2]],
            [cur[3], cur[4], cur[5]],
            self._bias_valid(self._var(9)),
            self._bias_valid(self._var(12))
        )
    }

    #: EKF2::PublishStatusFlags for the bits the sensors module reads (in air, GNSS height, baro fault), when they
    #: change.
    fn _status_flags(self, s: SensorFrontEnd, t: int) -> void {
        let cur = [self.cs(7), self.cs(11), self.cs(43)]
        let last = self.status_flags_last
        if last is not null and last[0] == cur[0] and last[1] == cur[1] and last[2] == cur[2] {
            return
        }
        self.status_flags_last = cur
        s.estimator_flags(t, cur[0], cur[1], cur[2])
    }

    fn _publish_local(self, t: int) -> void {
        let r = self.r
        let l = self.lpos
        l.timestamp_sample = t
        l.timestamp = t
        l.x = r[ekf.R_POS]
        l.y = r[ekf.R_POS + 1]
        l.z = r[ekf.R_POS + 2]
        l.vx = r[ekf.R_VEL]
        l.vy = r[ekf.R_VEL + 1]
        l.vz = r[ekf.R_VEL + 2]
        l.z_deriv = r[ekf.R_ZDERIV]
        l.ax = r[ekf.R_ACC]
        l.ay = r[ekf.R_ACC + 1]
        l.az = r[ekf.R_ACC + 2]
        l.xy_valid = r[ekf.R_XY_VALID] != 0.0
        l.v_xy_valid = l.xy_valid
        l.z_valid = r[ekf.R_Z_VALID] != 0.0
        l.v_z_valid = r[ekf.R_VZ_VALID] != 0.0
        if r[ekf.R_ORIGIN] != 0.0 {
            l.ref_timestamp = self.est.n[ekf.N_TDELAYED]
            l.ref_lat = r[ekf.R_REF_LAT]
            l.ref_lon = r[ekf.R_REF_LON]
            l.ref_alt = r[ekf.R_REF_ALT]
            l.xy_global = true
            l.z_global = true
        } else {
            l.ref_timestamp = 0
            l.ref_lat = math.NAN
            l.ref_lon = math.NAN
            l.ref_alt = math.NAN
            l.xy_global = false
            l.z_global = false
        }
        l.heading = r[ekf.R_HEADING]
        l.unaided_heading = self.est.f[ekf.F_UNAIDED_YAW]
        l.heading_var = r[ekf.R_HDG_VAR]
        l.delta_heading = r[ekf.R_DHEADING]
        l.heading_reset_counter = int(r[ekf.R_RC + 4])
        l.heading_good_for_control = r[ekf.R_HDG_GOOD] != 0.0
        l.dist_bottom_valid = false
        l.dist_bottom = r[ekf.R_DIST_BOTTOM]
        l.eph = r[ekf.R_EPH]
        l.epv = r[ekf.R_EPV]
        l.evh = r[ekf.R_EVH]
        l.evv = r[ekf.R_EVV]
        l.delta_z = r[ekf.R_DZ]
        l.z_reset_counter = int(r[ekf.R_RC + 3])
        l.delta_vz = r[ekf.R_DVZ]
        l.vz_reset_counter = int(r[ekf.R_RC + 1])
        l.delta_xy = [r[ekf.R_DXY], r[ekf.R_DXY + 1]]
        l.xy_reset_counter = int(r[ekf.R_RC + 2])
        l.delta_vxy = [r[ekf.R_DVXY], r[ekf.R_DVXY + 1]]
        l.vxy_reset_counter = int(r[ekf.R_RC])
        l.dead_reckoning = r[ekf.R_DEAD_RECKON] != 0.0
        l.vxy_max = math.INF
        l.vz_max = math.INF
        l.hagl_min = math.INF
        l.hagl_max_z = math.INF
        l.hagl_max_xy = math.INF
    }

    fn _publish_global(self, t: int) -> void {
        let r = self.r
        let b = self.est.b
        if r[ekf.R_ORIGIN] == 0.0 or not b[ekf.B_CS + 1] { return }
        let g = self.gpos
        g.timestamp_sample = t
        g.timestamp = t
        g.lat = r[ekf.R_LAT]
        g.lon = r[ekf.R_LON]
        g.lat_lon_valid = r[ekf.R_GLOBAL_XY] != 0.0
        g.alt = r[ekf.R_ALT]
        g.alt_valid = r[ekf.R_GLOBAL_Z] != 0.0
        g.alt_ellipsoid = g.alt
        g.delta_alt = -r[ekf.R_DZ]
        g.alt_reset_counter = int(r[ekf.R_RC + 3])
        g.lat_lon_reset_counter = int(r[ekf.R_RC + 2])
        g.eph = r[ekf.R_GEPH]
        g.epv = r[ekf.R_GEPV]
        g.dead_reckoning = r[ekf.R_DEAD_RECKON] != 0.0
    }

    fn _publish_attitude(self, t: int) -> void {
        let r = self.r
        let a = self.att
        a.timestamp_sample = t
        a.timestamp = t
        a.q = [r[ekf.R_Q], r[ekf.R_Q + 1], r[ekf.R_Q + 2], r[ekf.R_Q + 3]]
        a.quat_reset_counter = int(r[ekf.R_RC + 4])
        let f = self.est.f
        let o = ekf.F_RESET_QUAT
        a.delta_q_reset = [f[o], f[o + 1], f[o + 2], f[o + 3]]
    }

    fn _bias(self) -> void {
        let f = self.est.f
        for k in 0..3 {
            self.gyro_bias[k] = f[ekf.F_ST + ekf.S_GB + k]
            self.accel_bias[k] = f[ekf.F_ST + ekf.S_AB + k]
        }
        self.bias_valid = self.est.b[ekf.B_CS]
    }

    #: Control status bit `i` (PX4's filter_control_status_u numbering).
    pub fn cs(self, i: int) -> bool { return self.est.b[ekf.B_CS + i] }
}
