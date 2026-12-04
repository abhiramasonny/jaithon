#: robot_localization's FilterBase, Ekf and Ukf: the 15-state omnidirectional motion model, with every
#: product, inverse and factorization rounded as upstream's Eigen code (see eigen.jai).
from std.math import fabs, fmod, sqrt
from .fdlibm import sin, cos, atan2
from .eigen import mm, mm_rm, mm_add, mm_sub, mv, mv_add, dot, inverse, llt_lower, transpose
from .linmath import fdiv

pub const STATE_SIZE: int = 15
pub const X: int = 0
pub const Y: int = 1
pub const Z: int = 2
pub const ROLL: int = 3
pub const PITCH: int = 4
pub const YAW: int = 5
pub const VX: int = 6
pub const VY: int = 7
pub const VZ: int = 8
pub const VROLL: int = 9
pub const VPITCH: int = 10
pub const VYAW: int = 11
pub const AX: int = 12
pub const AY: int = 13
pub const AZ: int = 14
pub const POSE_SIZE: int = 6
pub const TWIST_SIZE: int = 6
pub const M_PI: float = 3.14159265358979323846
pub const DBL_MAX: float = 1.7976931348623157e308

#: Seconds from nanoseconds the way robot_localization's filter_utilities does (a multiply by 1e-9).
pub fn to_sec(ns: int) -> float { return float(ns) * 1e-9 }

#: Seconds from nanoseconds the way rclcpp's Time::seconds and Duration::seconds do (a divide by 1e9).
pub fn seconds(ns: int) -> float { return float(ns) / 1000000000.0 }

#: rclcpp's Duration::from_seconds: truncate seconds * 1e9 toward zero.
pub fn from_seconds(s: float) -> int { return int(s * 1000000000.0) }

#: angles::normalize_angle.
pub fn normalize_angle(angle: float) -> float {
    let r = fmod(angle + M_PI, 2.0 * M_PI)
    if r <= 0.0 { return r + M_PI }
    return r - M_PI
}

#: One queued sensor measurement, robot_localization's Measurement.
pub class Measurement {
    pub var topic_name: str
    pub var measurement: list[float]
    pub var covariance: list[float]
    pub var update_vector: list[bool]
    pub var time: int
    pub var mahalanobis_thresh: float
    pub var latest_control: list[float]
    pub var latest_control_time: int

    pub fn init(
        self,
        topic_name: str,
        measurement: list[float],
        covariance: list[float],
        update_vector: list[bool],
        time: int,
        mahalanobis_thresh: float,
        latest_control: list[float],
        latest_control_time: int
    ) {
        self.topic_name = topic_name
        self.measurement = measurement
        self.covariance = covariance
        self.update_vector = update_vector
        self.time = time
        self.mahalanobis_thresh = mahalanobis_thresh
        self.latest_control = latest_control
        self.latest_control_time = latest_control_time
    }
}

fn _identity(n: int) -> list[float] {
    let m = [0.0] * (n * n)
    for i in 0..n { m[i * n + i] = 1.0 }
    return m
}

#: robot_localization's FilterBase plus the Ekf and Ukf models (`kind` "ekf" or "ukf").
pub class Filter {
    pub var kind: str
    pub var initialized: bool
    pub var state: list[float]
    pub var predicted_state: list[float]
    pub var covariance: list[float]
    pub var process_noise: list[float]
    pub var dynamic_process_noise: list[float]
    pub var transfer: list[float]
    pub var transfer_jacobian: list[float]
    pub var last_measurement_time: int
    pub var sensor_timeout: int
    pub var use_control: bool
    pub var use_dynamic_process_noise: bool
    pub var control_update_vector: list[bool]
    pub var control_timeout: int
    pub var acceleration_limits: list[float]
    pub var acceleration_gains: list[float]
    pub var deceleration_limits: list[float]
    pub var deceleration_gains: list[float]
    pub var control_acceleration: list[float]
    pub var latest_control: list[float]
    pub var latest_control_time: int
    var lambda_: float
    var state_weights: list[float]
    var covar_weights: list[float]
    var sigma_points: list[list[float]]
    var uncorrected: bool
    pub var trace: any

    pub fn init(self, kind: str = "ekf") {
        self.kind = kind
        self.initialized = false
        self.state = [0.0] * STATE_SIZE
        self.predicted_state = [0.0] * STATE_SIZE
        self.covariance = [0.0] * 225
        self.process_noise = [0.0] * 225
        self.dynamic_process_noise = [0.0] * 225
        self.transfer = _identity(STATE_SIZE)
        self.transfer_jacobian = [0.0] * 225
        self.last_measurement_time = 0
        self.sensor_timeout = 0
        self.use_control = false
        self.use_dynamic_process_noise = false
        self.control_update_vector = [false] * 6
        self.control_timeout = 0
        self.acceleration_limits = [0.0] * 6
        self.acceleration_gains = [0.0] * 6
        self.deceleration_limits = [0.0] * 6
        self.deceleration_gains = [0.0] * 6
        self.control_acceleration = [0.0] * 6
        self.latest_control = [0.0] * 6
        self.latest_control_time = 0
        self.lambda_ = 0.0
        self.state_weights = [0.0] * 31
        self.covar_weights = [0.0] * 31
        self.sigma_points = []
        for _ in 0..31 { self.sigma_points.push([0.0] * STATE_SIZE) }
        self.uncorrected = true
        self.trace = null
        self.reset()
    }

    #: FilterBase::reset.
    pub fn reset(self) -> void {
        self.initialized = false
        self.state = [0.0] * STATE_SIZE
        self.predicted_state = [0.0] * STATE_SIZE
        self.control_acceleration = [0.0] * 6
        self.transfer = _identity(STATE_SIZE)
        self.transfer_jacobian = [0.0] * 225
        let p = _identity(STATE_SIZE)
        for i in 0..225 { p[i] = p[i] * 1e-9 }
        self.covariance = p
        self.sensor_timeout = from_seconds(0.033333333)
        self.last_measurement_time = 0
        let q = [0.0] * 225
        let diag = [
            0.05,
            0.05,
            0.06,
            0.03,
            0.03,
            0.06,
            0.025,
            0.025,
            0.04,
            0.01,
            0.01,
            0.02,
            0.01,
            0.01,
            0.015,
        ]
        for i in 0..STATE_SIZE { q[i * 16] = diag[i] }
        self.process_noise = q
        self.dynamic_process_noise = q.copy()
    }

    #: Ukf::setConstants.
    pub fn set_constants(self, alpha: float, kappa: float, beta: float) -> void {
        let n = float(STATE_SIZE)
        self.lambda_ = alpha * alpha * (n + kappa) - n
        self.state_weights[0] = self.lambda_ / (n + self.lambda_)
        self.covar_weights[0] = self.state_weights[0] + (1.0 - alpha * alpha + beta)
        self.sigma_points[0] = [0.0] * STATE_SIZE
        for i in 1..31 {
            self.sigma_points[i] = [0.0] * STATE_SIZE
            self.state_weights[i] = 1.0 / (2.0 * (n + self.lambda_))
            self.covar_weights[i] = self.state_weights[i]
        }
    }

    pub fn set_process_noise(self, q: list[float]) -> void {
        self.process_noise = q.copy()
        self.dynamic_process_noise = q.copy()
    }

    pub fn set_control(self, control: list[float], time: int) -> void {
        self.latest_control = control.copy()
        self.latest_control_time = time
    }

    pub fn set_control_params(
        self,
        update_vector: list[bool],
        timeout: int,
        acceleration_limits: list[float],
        acceleration_gains: list[float],
        deceleration_limits: list[float],
        deceleration_gains: list[float]
    ) -> void {
        self.use_control = true
        self.control_update_vector = update_vector.copy()
        self.control_timeout = timeout
        self.acceleration_limits = acceleration_limits.copy()
        self.acceleration_gains = acceleration_gains.copy()
        self.deceleration_limits = deceleration_limits.copy()
        self.deceleration_gains = deceleration_gains.copy()
    }

    #: FilterBase::processMeasurement.
    pub fn process_measurement(self, m: Measurement) -> void {
        var delta = 0
        if self.initialized {
            delta = m.time - self.last_measurement_time
            if delta > 0 {
                self.predict(m.time, delta)
                if self.trace != null { self.trace(3, self, m) }
                self.predicted_state = self.state.copy()
            }
            if self.trace != null { self.trace(1, self, m) }
            self.correct(m)
            if self.trace != null { self.trace(2, self, m) }
        } else {
            for i in 0..STATE_SIZE {
                if m.update_vector[i] { self.state[i] = m.measurement[i] }
            }
            for i in 0..STATE_SIZE {
                for j in 0..STATE_SIZE {
                    if m.update_vector[i] and m.update_vector[j] {
                        self.covariance[i * 15 + j] = m.covariance[i * 15 + j]
                    }
                }
            }
            self.initialized = true
        }
        if delta >= 0 { self.last_measurement_time = m.time }
    }

    pub fn predict(self, reference_time: int, delta: int) -> void {
        if self.kind == "ukf" {
            self._ukf_predict(reference_time, delta)
        } else {
            self._ekf_predict(reference_time, delta)
        }
    }

    pub fn correct(self, m: Measurement) -> void {
        if self.kind == "ukf" { self._ukf_correct(m) } else { self._ekf_correct(m) }
    }

    fn _prepare_control(self, reference_time: int) -> void {
        self.control_acceleration = [0.0] * 6
        if not self.use_control { return }
        let timed_out = reference_time - self.latest_control_time >= self.control_timeout
        for c in 0..6 {
            if self.control_update_vector[c] {
                let control = if timed_out { 0.0 } else { self.latest_control[c] }
                self.control_acceleration[c] = _control_accel(
                    self.state[c + VX],
                    control,
                    self.acceleration_limits[c],
                    self.acceleration_gains[c],
                    self.deceleration_limits[c],
                    self.deceleration_gains[c]
                )
            }
        }
    }

    fn _wrap(self) -> void {
        self.state[ROLL] = normalize_angle(self.state[ROLL])
        self.state[PITCH] = normalize_angle(self.state[PITCH])
        self.state[YAW] = normalize_angle(self.state[YAW])
    }

    fn _dynamic_noise(self, state: list[float]) -> void {
        var sq = state[VX] * state[VX]
        for k in 1..6 { sq = sq + state[VX + k] * state[VX + k] }
        let norm = sqrt(sq)
        let v = _identity(6)
        for i in 0..6 { v[i * 7] = v[i * 7] * norm }
        let qb = [0.0] * 36
        for i in 0..6 {
            for j in 0..6 { qb[i * 6 + j] = self.process_noise[i * 15 + j] }
        }
        let r = mm(mm(v, 6, 6, qb, 6), 6, 6, transpose(v, 6, 6), 6)
        for i in 0..6 {
            for j in 0..6 { self.dynamic_process_noise[i * 15 + j] = r[i * 6 + j] }
        }
    }

    fn _set_transfer(
        self,
        f: list[float],
        sr: float,
        cr: float,
        sp: float,
        cp: float,
        sy: float,
        cy: float,
        dt: float
    ) -> void {
        let cpi = fdiv(1.0, cp)
        let tp = sp * cpi
        f[0 * 15 + 6] = cy * cp * dt
        f[0 * 15 + 7] = (cy * sp * sr - sy * cr) * dt
        f[0 * 15 + 8] = (cy * sp * cr + sy * sr) * dt
        f[0 * 15 + 12] = 0.5 * f[0 * 15 + 6] * dt
        f[0 * 15 + 13] = 0.5 * f[0 * 15 + 7] * dt
        f[0 * 15 + 14] = 0.5 * f[0 * 15 + 8] * dt
        f[1 * 15 + 6] = sy * cp * dt
        f[1 * 15 + 7] = (sy * sp * sr + cy * cr) * dt
        f[1 * 15 + 8] = (sy * sp * cr - cy * sr) * dt
        f[1 * 15 + 12] = 0.5 * f[1 * 15 + 6] * dt
        f[1 * 15 + 13] = 0.5 * f[1 * 15 + 7] * dt
        f[1 * 15 + 14] = 0.5 * f[1 * 15 + 8] * dt
        f[2 * 15 + 6] = -sp * dt
        f[2 * 15 + 7] = cp * sr * dt
        f[2 * 15 + 8] = cp * cr * dt
        f[2 * 15 + 12] = 0.5 * f[2 * 15 + 6] * dt
        f[2 * 15 + 13] = 0.5 * f[2 * 15 + 7] * dt
        f[2 * 15 + 14] = 0.5 * f[2 * 15 + 8] * dt
        f[3 * 15 + 9] = dt
        f[3 * 15 + 10] = sr * tp * dt
        f[3 * 15 + 11] = cr * tp * dt
        f[4 * 15 + 10] = cr * dt
        f[4 * 15 + 11] = -sr * dt
        f[5 * 15 + 10] = sr * cpi * dt
        f[5 * 15 + 11] = cr * cpi * dt
        f[6 * 15 + 12] = dt
        f[7 * 15 + 13] = dt
        f[8 * 15 + 14] = dt
    }

    fn _ekf_predict(self, reference_time: int, delta: int) -> void {
        let dt = to_sec(delta)
        let s = self.state
        let roll = s[ROLL]
        let pitch = s[PITCH]
        let yaw = s[YAW]
        let x_vel = s[VX]
        let y_vel = s[VY]
        let z_vel = s[VZ]
        let pitch_vel = s[VPITCH]
        let yaw_vel = s[VYAW]
        let x_acc = s[AX]
        let y_acc = s[AY]
        let z_acc = s[AZ]
        let sp = sin(pitch)
        let cp = cos(pitch)
        let cpi = fdiv(1.0, cp)
        let tp = sp * cpi
        let sr = sin(roll)
        let cr = cos(roll)
        let sy = sin(yaw)
        let cy = cos(yaw)
        self._prepare_control(reference_time)
        let f = self.transfer
        self._set_transfer(f, sr, cr, sp, cp, sy, cy, dt)
        let half = 0.5 * dt * dt
        var yc = cy * sp * cr + sy * sr
        var zc = -cy * sp * sr + sy * cr
        let dfx_dr = (yc * y_vel + zc * z_vel) * dt + (yc * y_acc + zc * z_acc) * half
        let dfr_dr = 1.0 + (cr * tp * pitch_vel - sr * tp * yaw_vel) * dt
        var xc = -cy * sp
        yc = cy * cp * sr
        zc = cy * cp * cr
        let dfx_dp = (xc * x_vel + yc * y_vel + zc * z_vel) * dt +
            (xc * x_acc + yc * y_acc + zc * z_acc) * half
        let dfr_dp = (cpi * cpi * sr * pitch_vel + cpi * cpi * cr * yaw_vel) * dt
        xc = -sy * cp
        yc = -sy * sp * sr - cy * cr
        zc = -sy * sp * cr + cy * sr
        let dfx_dy = (xc * x_vel + yc * y_vel + zc * z_vel) * dt +
            (xc * x_acc + yc * y_acc + zc * z_acc) * half
        yc = sy * sp * cr - cy * sr
        zc = -sy * sp * sr - cy * cr
        let dfy_dr = (yc * y_vel + zc * z_vel) * dt + (yc * y_acc + zc * z_acc) * half
        let dfp_dr = (-sr * pitch_vel - cr * yaw_vel) * dt
        xc = -sy * sp
        yc = sy * cp * sr
        zc = sy * cp * cr
        let dfy_dp = (xc * x_vel + yc * y_vel + zc * z_vel) * dt +
            (xc * x_acc + yc * y_acc + zc * z_acc) * half
        xc = cy * cp
        yc = cy * sp * sr - sy * cr
        zc = cy * sp * cr + sy * sr
        let dfy_dy = (xc * x_vel + yc * y_vel + zc * z_vel) * dt +
            (xc * x_acc + yc * y_acc + zc * z_acc) * half
        yc = cp * cr
        zc = -cp * sr
        let dfz_dr = (yc * y_vel + zc * z_vel) * dt + (yc * y_acc + zc * z_acc) * half
        let dfyaw_dr = (cr * cpi * pitch_vel - sr * cpi * yaw_vel) * dt
        xc = -cp
        yc = -sp * sr
        zc = -sp * cr
        let dfz_dp = (xc * x_vel + yc * y_vel + zc * z_vel) * dt +
            (xc * x_acc + yc * y_acc + zc * z_acc) * half
        let dfyaw_dp = (sr * tp * cpi * pitch_vel + cr * tp * cpi * yaw_vel) * dt
        let j = f.copy()
        j[0 * 15 + 3] = dfx_dr
        j[0 * 15 + 4] = dfx_dp
        j[0 * 15 + 5] = dfx_dy
        j[1 * 15 + 3] = dfy_dr
        j[1 * 15 + 4] = dfy_dp
        j[1 * 15 + 5] = dfy_dy
        j[2 * 15 + 3] = dfz_dr
        j[2 * 15 + 4] = dfz_dp
        j[3 * 15 + 3] = dfr_dr
        j[3 * 15 + 4] = dfr_dp
        j[4 * 15 + 3] = dfp_dr
        j[5 * 15 + 3] = dfyaw_dr
        j[5 * 15 + 4] = dfyaw_dp
        self.transfer_jacobian = j
        var q = self.process_noise
        if self.use_dynamic_process_noise {
            self._dynamic_noise(self.state)
            q = self.dynamic_process_noise
        }
        let ca = self.control_acceleration
        s[VROLL] = s[VROLL] + ca[3] * dt
        s[VPITCH] = s[VPITCH] + ca[4] * dt
        s[VYAW] = s[VYAW] + ca[5] * dt
        if self.control_update_vector[0] { s[AX] = ca[0] }
        if self.control_update_vector[1] { s[AY] = ca[1] }
        if self.control_update_vector[2] { s[AZ] = ca[2] }
        self.state = mv(f, 15, 15, s)
        self._wrap()
        let p = mm_rm(mm(j, 15, 15, self.covariance, 15), 15, 15, transpose(j, 15, 15), 15)
        for i in 0..225 { p[i] = p[i] + dt * q[i] }
        self.covariance = p
    }

    fn _subset(self, m: Measurement) -> (list[int], list[float], list[float]) {
        let idx: list[int] = []
        for i in 0..STATE_SIZE {
            if m.update_vector[i] {
                let v = m.measurement[i]
                if v == v and v != 1.0e308 * 10.0 and v != -1.0e308 * 10.0 { idx.push(i) }
            }
        }
        let n = idx.len()
        let r = [0.0] * (n * n)
        for i in 0..n {
            for k in 0..n { r[i * n + k] = m.covariance[idx[i] * 15 + idx[k]] }
            if r[i * n + i] < 0.0 { r[i * n + i] = fabs(r[i * n + i]) }
            if r[i * n + i] < 1e-9 { r[i * n + i] = 1e-9 }
        }
        let h = [0.0] * (n * 15)
        for i in 0..n { h[i * 15 + idx[i]] = 1.0 }
        return (idx, r, h)
    }

    fn _mahalanobis_ok(
        self,
        innovation: list[float],
        inv: list[float],
        n: int,
        thresh: float
    ) -> bool {
        let sq = dot(innovation, mv(inv, n, n, innovation), n)
        return not sq >= thresh * thresh
    }

    fn _ekf_correct(self, m: Measurement) -> void {
        let (idx, r, h) = self._subset(m)
        let n = idx.len()
        let z = [0.0] * n
        let xs = [0.0] * n
        for i in 0..n {
            z[i] = m.measurement[idx[i]]
            xs[i] = self.state[idx[i]]
        }
        let ht = transpose(h, n, 15)
        let pht = mm(self.covariance, 15, 15, ht, n)
        let hph = mm(h, n, 15, pht, n)
        for i in 0..n * n { hph[i] = hph[i] + r[i] }
        let inv = inverse(hph, n)
        let k = mm(pht, 15, n, inv, n)
        let innovation = [0.0] * n
        for i in 0..n {
            innovation[i] = z[i] - xs[i]
            if idx[i] == ROLL or idx[i] == PITCH or idx[i] == YAW {
                innovation[i] = normalize_angle(innovation[i])
            }
        }
        if not self._mahalanobis_ok(innovation, inv, n, m.mahalanobis_thresh) { return }
        mv_add(self.state, k, 15, n, innovation)
        let gr = _identity(15)
        mm_sub(gr, k, 15, n, h, 15)
        let p = mm_rm(mm(gr, 15, 15, self.covariance, 15), 15, 15, transpose(gr, 15, 15), 15)
        let kr = mm(k, 15, n, r, n)
        mm_add(p, kr, 15, n, transpose(k, 15, n), 15)
        self.covariance = p
        self._wrap()
    }

    fn _sigma_points(self) -> void {
        let scale = float(STATE_SIZE) + self.lambda_
        let a = [0.0] * 225
        for i in 0..225 { a[i] = scale * self.covariance[i] }
        let (l, _) = llt_lower(a, 15)
        self.sigma_points[0] = self.state.copy()
        for c in 0..15 {
            let plus = [0.0] * 15
            let minus = [0.0] * 15
            for i in 0..15 {
                plus[i] = self.state[i] + l[i * 15 + c]
                minus[i] = self.state[i] - l[i * 15 + c]
            }
            self.sigma_points[c + 1] = plus
            self.sigma_points[c + 16] = minus
        }
    }

    fn _ukf_predict(self, reference_time: int, delta: int) -> void {
        self._prepare_control(reference_time)
        self._sigma_points()
        let dt = seconds(delta)
        var rx = 0.0
        var ry = 0.0
        var px = 0.0
        var py = 0.0
        var yx = 0.0
        var yy = 0.0
        let st = [0.0] * 15
        for si in 0..31 {
            let sp = self.sigma_points[si]
            let f = self.transfer
            self._set_transfer(
                f,
                sin(sp[ROLL]),
                cos(sp[ROLL]),
                sin(sp[PITCH]),
                cos(sp[PITCH]),
                sin(sp[YAW]),
                cos(sp[YAW]),
                dt
            )
            let projected = mv(f, 15, 15, sp)
            self.sigma_points[si] = projected
            let w = self.state_weights[si]
            for i in 0..15 { st[i] = st[i] + w * projected[i] }
            rx = rx + w * cos(projected[ROLL])
            ry = ry + w * sin(projected[ROLL])
            px = px + w * cos(projected[PITCH])
            py = py + w * sin(projected[PITCH])
            yx = yx + w * cos(projected[YAW])
            yy = yy + w * sin(projected[YAW])
        }
        st[ROLL] = atan2(ry, rx)
        st[PITCH] = atan2(py, px)
        st[YAW] = atan2(yy, yx)
        self.state = st
        let p = [0.0] * 225
        for si in 0..31 {
            let d = [0.0] * 15
            let sp = self.sigma_points[si]
            for i in 0..15 { d[i] = sp[i] - st[i] }
            d[ROLL] = normalize_angle(d[ROLL])
            d[PITCH] = normalize_angle(d[PITCH])
            d[YAW] = normalize_angle(d[YAW])
            _outer_add(p, self.covar_weights[si], d, 15, d, 15)
        }
        var q = self.process_noise
        if self.use_dynamic_process_noise {
            self._dynamic_noise(self.state)
            q = self.dynamic_process_noise
        }
        for i in 0..225 { p[i] = p[i] + dt * q[i] }
        self.covariance = p
        self._wrap()
        self.uncorrected = true
    }

    fn _ukf_correct(self, m: Measurement) -> void {
        if not self.uncorrected { self._sigma_points() }
        let (idx, r, h) = self._subset(m)
        let n = idx.len()
        let z = [0.0] * n
        for i in 0..n { z[i] = m.measurement[idx[i]] }
        let pm = [0.0] * n
        let sms: list[list[float]] = []
        var rx = 0.0
        var ry = 0.0
        var px = 0.0
        var py = 0.0
        var yx = 0.0
        var yy = 0.0
        for si in 0..31 {
            let sm = mv(h, n, 15, self.sigma_points[si])
            sms.push(sm)
            let w = self.state_weights[si]
            for i in 0..n { pm[i] = pm[i] + w * sm[i] }
            for i in 0..n {
                if idx[i] == ROLL {
                    rx = rx + w * cos(sm[i])
                    ry = ry + w * sin(sm[i])
                } elif idx[i] == PITCH {
                    px = px + w * cos(sm[i])
                    py = py + w * sin(sm[i])
                } elif idx[i] == YAW {
                    yx = yx + w * cos(sm[i])
                    yy = yy + w * sin(sm[i])
                }
            }
            for i in 0..n {
                if idx[i] == ROLL {
                    pm[i] = atan2(ry, rx)
                } elif idx[i] == PITCH {
                    pm[i] = atan2(py, px)
                } elif idx[i] == YAW {
                    pm[i] = atan2(yy, yx)
                }
            }
        }
        let pmc = [0.0] * (n * n)
        let cross = [0.0] * (15 * n)
        for si in 0..31 {
            let sd = [0.0] * n
            for i in 0..n { sd[i] = sms[si][i] - pm[i] }
            let ssd = [0.0] * 15
            for i in 0..15 { ssd[i] = self.sigma_points[si][i] - self.state[i] }
            for i in 0..n {
                if idx[i] == ROLL or idx[i] == PITCH or idx[i] == YAW {
                    sd[i] = normalize_angle(sd[i])
                    ssd[i] = normalize_angle(ssd[i])
                }
            }
            _outer_add(pmc, self.covar_weights[si], sd, n, sd, n)
            _outer_add(cross, self.covar_weights[si], ssd, 15, sd, n)
        }
        let s = [0.0] * (n * n)
        for i in 0..n * n { s[i] = pmc[i] + r[i] }
        let inv = inverse(s, n)
        let k = mm(cross, 15, n, inv, n)
        let innovation = [0.0] * n
        for i in 0..n {
            innovation[i] = z[i] - pm[i]
            if idx[i] == ROLL or idx[i] == PITCH or idx[i] == YAW {
                innovation[i] = normalize_angle(innovation[i])
            }
        }
        if not self._mahalanobis_ok(innovation, inv, n, m.mahalanobis_thresh) { return }
        mv_add(self.state, k, 15, n, innovation)
        let kp = mm(k, 15, n, pmc, n)
        mm_sub(self.covariance, kp, 15, n, transpose(k, 15, n), 15)
        self._wrap()
        self.uncorrected = false
    }
}

#: `dst.noalias() += w * (a * b^T)` as Eigen rounds it: dst(i, j) + (w * a(i)) * b(j).
@compile
fn _outer_add(
    dst: list[float],
    w: float,
    a: list[float],
    na: int,
    b: list[float],
    nb: int
) -> void {
    for i in 0..na {
        let wa: float = w * a[i]
        for j in 0..nb { dst[i * nb + j] = dst[i * nb + j] + wa * b[j] }
    }
}

fn _control_accel(
    state: float,
    control: float,
    acceleration_limit: float,
    acceleration_gain: float,
    deceleration_limit: float,
    deceleration_gain: float
) -> float {
    let error = control - state
    let same_sign = fabs(error) <= fabs(control) + 0.01
    let set_point = if same_sign { control } else { 0.0 }
    let decelerating = fabs(set_point) < fabs(state)
    var limit = acceleration_limit
    var gain = acceleration_gain
    if decelerating {
        limit = deceleration_limit
        gain = deceleration_gain
    }
    let v = gain * error
    let lo = if v < -limit { -limit } else { v }
    return if limit < lo { limit } else { lo }
}
