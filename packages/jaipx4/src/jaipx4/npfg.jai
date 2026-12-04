#: JaiPX4 NPFG: PX4's nonlinear path following guidance (DirectionalGuidance), the course to airspeed-heading
#: mapping (CourseToAirspeedRefMapper) and the heading controller (AirspeedDirectionController) in float32.
#: Port of PX4 src/lib/npfg, Copyright (c) PX4 Development Team, BSD-3-Clause (see packages/jaipx4/NOTICE-PX4).
from std.linalg import f32, round32, zeros32
from std.math import fabs, sqrt
from jaipx4.fmath import fmin as _min, fmax as _max, constrain as _constrain
from jaipx4.outer import sinf, cosf, atan2f

const NPFG_EPS: f32 = 1.0e-6
const FLT_EPS: f32 = 1.1920928955078125e-07
const MIN_RADIUS: f32 = 0.5
const AIRSPEED_BUFFER: f32 = 1.5
const PI_F: f32 = 3.14159265
const PI_2_F: f32 = 1.57079632
const BIG: f32 = 3.0e38

#: DirectionalGuidance settings and state.
pub const NG_PERIOD: int = 0
pub const NG_DAMPING: int = 1
pub const NG_ADAPTED: int = 2
pub const NG_ROLL_TC: int = 3
pub const NG_SW_MULT: int = 4
pub const NG_PERIOD_SF: int = 5
pub const NG_FEAS: int = 6
pub const NG_FEAS_TRACK: int = 7
pub const NG_TEB: int = 8
pub const NG_PROXIMITY: int = 9
pub const NG_TRACK_ERR: int = 10
pub const NG_BEARING: int = 11
pub const NG_COURSE: int = 13
pub const NG_LAT_FF: int = 14

#: `guideToPath` inputs: position, ground velocity, wind, unit path tangent, closest point on path (x, y each), curvature.
pub const NI_POS: int = 15
pub const NI_GROUND_VEL: int = 17
pub const NI_WIND: int = 19
pub const NI_TANGENT: int = 21
pub const NI_PATH_POS: int = 23
pub const NI_CURVATURE: int = 25

#: AirspeedDirectionController gain.
pub const NG_P_GAIN: int = 26
pub const NG_SIZE: int = 27

#: Flag slots: period lower and upper bounds enabled.
pub const NB_PERIOD_LB: int = 0
pub const NB_PERIOD_UB: int = 1
pub const NB_SIZE: int = 2

@ieee
fn _dot(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let r: f32 = 0.0
    return r + ax * bx + ay * by
}

@ieee
fn _cross(ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    return ax * by - ay * bx
}

@ieee
fn _norm(x: f32, y: f32) -> f32 {
    return sqrt(_dot(x, y, x, y))
}

@ieee
fn _bearing_feasibility(
    wind_cross_bearing: f32,
    wind_dot_bearing: f32,
    airspeed: f32,
    wind_speed: f32
) -> f32 {
    var wcb = wind_cross_bearing
    if wind_dot_bearing < 0.0 {
        wcb = wind_speed
    } else {
        wcb = fabs(wcb)
    }
    let half: f32 = 0.5
    let buffer: f32 = AIRSPEED_BUFFER
    let s = sinf(PI_F * half * _constrain((airspeed - wcb) / buffer, 0.0, 1.0))
    return s * s
}

@ieee
fn _wind_factor(airspeed: f32, wind_speed: f32) -> f32 {
    let two: f32 = 2.0
    let one: f32 = 1.0
    if wind_speed > airspeed or airspeed < NPFG_EPS { return two }
    return two * (one - sqrt(one - _min(one, wind_speed / airspeed)))
}

@ieee
fn _period_upper_bound(
    f: list[f32],
    air_turn_rate: f32,
    wind_factor: f32,
    feas_on_track: f32
) -> f32 {
    if air_turn_rate * wind_factor > NPFG_EPS {
        let four: f32 = 4.0
        let damping: f32 = f[NG_DAMPING]
        return four * PI_F * damping / (air_turn_rate * wind_factor * feas_on_track)
    }
    return BIG * 10.0
}

@ieee
fn _period_lower_bound(
    f: list[f32],
    air_turn_rate: f32,
    wind_factor: f32,
    feas_on_track: f32
) -> f32 {
    let roll_tc: f32 = f[NG_ROLL_TC]
    let damping: f32 = f[NG_DAMPING]
    let pi: f32 = PI_F
    let period_lb: f32 = pi * roll_tc / damping
    let half: f32 = 0.5
    if air_turn_rate * wind_factor < NPFG_EPS or damping < half { return period_lb }
    let four: f32 = 4.0
    let one: f32 = 1.0
    let curved: f32 = four * pi * roll_tc * damping
    return curved * feas_on_track + (one - feas_on_track) * period_lb
}

@ieee
fn _track_proximity(look_ahead: f32) -> f32 {
    let s = sinf(look_ahead)
    return s * s
}

@ieee
fn _track_error_bound(ground_speed: f32, time_const: f32) -> f32 {
    let one: f32 = 1.0
    if ground_speed > one { return ground_speed * time_const }
    let half: f32 = 0.5
    return half * time_const * (ground_speed * ground_speed + one)
}

@ieee
fn _normalized_track_error(track_error: f32, bound: f32) -> f32 {
    return _constrain(track_error / bound, 0.0, 1.0)
}

@ieee
fn _look_ahead_angle(normalized: f32) -> f32 {
    let one: f32 = 1.0
    return PI_2_F * (normalized - one) * (normalized - one)
}

@ieee
fn _adapt_period(
    f: list[f32],
    b: list[bool],
    ground_speed: f32,
    airspeed: f32,
    wind_speed: f32,
    track_error: f32,
    curvature: f32,
    feas_on_track: f32
) -> f32 {
    var period: f32 = f[NG_PERIOD]
    let air_turn_rate = fabs(curvature * airspeed)
    let wf = _wind_factor(airspeed, wind_speed)
    let roll_tc: f32 = f[NG_ROLL_TC]
    if b[NB_PERIOD_LB] and roll_tc > NPFG_EPS {
        let sf: f32 = f[NG_PERIOD_SF]
        let damping: f32 = f[NG_DAMPING]
        let zero: f32 = 0.0
        let one: f32 = 1.0
        let lb_zero: f32 = _period_lower_bound(f, zero, wf, feas_on_track) * sf
        var lb: f32 = _period_lower_bound(f, air_turn_rate, wf, feas_on_track) * sf
        let tc: f32 = lb_zero * damping
        let bound = _track_error_bound(ground_speed, tc)
        let normalized = _normalized_track_error(track_error, bound)
        let proximity = _track_proximity(_look_ahead_angle(normalized))
        lb = lb * proximity + (one - proximity) * lb_zero
        period = _max(lb, period)
        if b[NB_PERIOD_UB] {
            let ub = _period_upper_bound(f, air_turn_rate, wf, feas_on_track)
            if ub - ub == 0.0 and period > ub {
                let adapted = _max(lb, ub)
                period = adapted * proximity + (one - proximity) * period
            }
        }
    }
    return period
}

@ieee
fn _project_airspeed(airspeed: f32, wind_cross_bearing: f32) -> f32 {
    let zero: f32 = 0.0
    return sqrt(_max(airspeed * airspeed - wind_cross_bearing * wind_cross_bearing, zero))
}

@ieee
fn _lateral_accel_ff(
    f: list[f32],
    wind_dot_upt: f32,
    wind_cross_upt: f32,
    airspeed: f32,
    track_error: f32
) -> f32 {
    let curvature: f32 = f[NI_CURVATURE]
    let tx: f32 = f[NI_TANGENT]
    let ty: f32 = f[NI_TANGENT + 1]
    let gx: f32 = f[NI_GROUND_VEL]
    let gy: f32 = f[NI_GROUND_VEL + 1]
    let one: f32 = 1.0
    let zero: f32 = 0.0
    let frame_curvature: f32 = curvature /
        _max(one - curvature * track_error, fabs(curvature) * MIN_RADIUS)
    let tangent_speed = _max(_dot(gx, gy, tx, ty), zero)
    let frame_rate: f32 = frame_curvature * tangent_speed
    let ratio: f32 = one +
        wind_dot_upt / _max(_project_airspeed(airspeed, wind_cross_upt), NPFG_EPS)
    return airspeed * ratio * frame_rate
}

#: `DirectionalGuidance::guideToPath` on the inputs in the `NI_*` slots: course setpoint in `NG_COURSE`,
#: lateral acceleration feed-forward in `NG_LAT_FF`, and every state the getters read.
@compile
@ieee
pub fn npfg_guide(f: list[f32], b: list[bool]) -> void {
    let px: f32 = f[NI_POS]
    let py: f32 = f[NI_POS + 1]
    let gx: f32 = f[NI_GROUND_VEL]
    let gy: f32 = f[NI_GROUND_VEL + 1]
    let wx: f32 = f[NI_WIND]
    let wy: f32 = f[NI_WIND + 1]
    let tx: f32 = f[NI_TANGENT]
    let ty: f32 = f[NI_TANGENT + 1]
    let cx: f32 = f[NI_PATH_POS]
    let cy: f32 = f[NI_PATH_POS + 1]
    let curvature: f32 = f[NI_CURVATURE]
    let ground_speed = _norm(gx, gy)
    let ax: f32 = gx - wx
    let ay: f32 = gy - wy
    let airspeed = _norm(ax, ay)
    let wind_speed = _norm(wx, wy)
    let dx: f32 = px - cx
    let dy: f32 = py - cy
    let track_err = _cross(tx, ty, dx, dy)
    f[NG_TRACK_ERR] = track_err
    let wind_cross_upt = _cross(wx, wy, tx, ty)
    let wind_dot_upt = _dot(wx, wy, tx, ty)
    let feas_on_track = _bearing_feasibility(wind_cross_upt, wind_dot_upt, airspeed, wind_speed)
    f[NG_FEAS_TRACK] = feas_on_track
    let track_error = fabs(track_err)
    let period = _adapt_period(
        f,
        b,
        ground_speed,
        airspeed,
        wind_speed,
        track_error,
        curvature,
        feas_on_track
    )
    f[NG_ADAPTED] = period
    let damping: f32 = f[NG_DAMPING]
    let tc: f32 = period * damping
    let bound = _track_error_bound(ground_speed, tc)
    f[NG_TEB] = bound
    let normalized = _normalized_track_error(track_error, bound)
    let look_ahead = _look_ahead_angle(normalized)
    let proximity = _track_proximity(look_ahead)
    f[NG_PROXIMITY] = proximity
    let c = cosf(look_ahead)
    let s = sinf(look_ahead)
    let zero: f32 = 0.0
    let one: f32 = 1.0
    let side: f32 = if track_err < zero { -one } else { one }
    let k: f32 = -side
    let ex: f32 = -ty * k
    let ey: f32 = tx * k
    let bx: f32 = ex * c + tx * s
    let by: f32 = ey * c + ty * s
    f[NG_BEARING] = bx
    f[NG_BEARING + 1] = by
    let wind_cross_bearing = _cross(wx, wy, bx, by)
    let wind_dot_bearing = _dot(wx, wy, bx, by)
    let feas = _bearing_feasibility(wind_cross_bearing, wind_dot_bearing, airspeed, wind_speed)
    f[NG_FEAS] = feas
    let combined: f32 = feas * feas_on_track
    let ff = _lateral_accel_ff(f, wind_dot_upt, wind_cross_upt, airspeed, track_err)
    f[NG_LAT_FF] = ff * combined * proximity
    f[NG_COURSE] = atan2f(by, bx)
}

#: `DirectionalGuidance::switchDistance`.
@compile
@ieee
pub fn npfg_switch_distance(f: list[f32], wp_radius: f32) -> f32 {
    let bound: f32 = f[NG_TEB]
    let mult: f32 = f[NG_SW_MULT]
    return _min(wp_radius, bound * mult)
}

#: `setPeriod`, `setDamping`, `setSwitchDistanceMultiplier`, `setPeriodSafetyFactor` and `setRollTimeConst`
#: with PX4's limits.
@compile
@ieee
pub fn npfg_configure(
    f: list[f32],
    period: f32,
    damping: f32,
    roll_tc: f32,
    sw_mult: f32,
    safety: f32
) -> void {
    let one: f32 = 1.0
    let tenth: f32 = 0.1
    f[NG_PERIOD] = _max(period, NPFG_EPS)
    f[NG_DAMPING] = _constrain(damping, NPFG_EPS, one)
    f[NG_ROLL_TC] = roll_tc
    f[NG_SW_MULT] = _max(sw_mult, tenth)
    f[NG_PERIOD_SF] = _max(safety, one)
}

#: `AirspeedDirectionController::setPGainFromPeriodAndDamping`.
@compile
@ieee
pub fn npfg_set_heading_gain(f: list[f32], damping: f32, period: f32) -> void {
    let four: f32 = 4.0
    f[NG_P_GAIN] = four * PI_F * damping / _max(period, FLT_EPS)
}

#: `AirspeedDirectionController::controlHeading`: lateral acceleration toward `heading_sp`.
@compile
@ieee
pub fn npfg_control_heading(f: list[f32], heading_sp: f32, heading: f32, airspeed: f32) -> f32 {
    let vx: f32 = cosf(heading) * airspeed
    let vy: f32 = sinf(heading) * airspeed
    let ux = cosf(heading_sp)
    let uy = sinf(heading_sp)
    let dot = _dot(vx, vy, ux, uy)
    let cross = _cross(vx, vy, ux, uy)
    let gain: f32 = f[NG_P_GAIN]
    if dot < 0.0 {
        let side: f32 = if cross < 0.0 { -airspeed } else { airspeed }
        return gain * side
    }
    return gain * cross
}

#: `CourseToAirspeedRefMapper::mapCourseSetpointToHeadingSetpoint`: the airspeed direction that flies `bearing`.
@compile
@ieee
pub fn npfg_course_to_heading(bearing: f32, wind_x: f32, wind_y: f32, airspeed_sp: f32) -> f32 {
    let bx = cosf(bearing)
    let by = sinf(bearing)
    let wcb = _cross(wind_x, wind_y, bx, by)
    let wdb = _dot(wind_x, wind_y, bx, by)
    let wind_speed = _norm(wind_x, wind_y)
    var ax: f32 = 0.0
    var ay: f32 = 0.0
    if fabs(wcb) < airspeed_sp and (wdb > 0.0 or wind_speed < airspeed_sp) {
        let adb = _project_airspeed(airspeed_sp, wcb)
        ax = adb * bx - wcb * by
        ay = wcb * bx + adb * by
    } else {
        let zero: f32 = 0.0
        let ws = _norm(wind_x, wind_y)
        let k = sqrt(_max(ws * ws - airspeed_sp * airspeed_sp, zero))
        let rx: f32 = bx * k - wind_x
        let ry: f32 = by * k - wind_y
        let one: f32 = 1.0
        let inv: f32 = one / _norm(rx, ry)
        ax = rx * inv * airspeed_sp
        ay = ry * inv * airspeed_sp
    }
    return atan2f(ay, ax)
}

#: `CourseToAirspeedRefMapper::getMinAirspeedForCurrentBearing`.
@compile
@ieee
pub fn npfg_min_airspeed(
    bearing: f32,
    wind_x: f32,
    wind_y: f32,
    airspeed_max: f32,
    min_ground_speed: f32
) -> f32 {
    let bx = cosf(bearing)
    let by = sinf(bearing)
    let wcb = _cross(wind_x, wind_y, bx, by)
    let wdb = _dot(wind_x, wind_y, bx, by)
    var airspeed_min: f32 = 0.0
    if min_ground_speed > wdb {
        let d: f32 = min_ground_speed - wdb
        airspeed_min = sqrt(d * d + wcb * wcb)
    }
    return _min(airspeed_min, airspeed_max)
}

#: Run guidance, the course mapping at 15 m/s and the heading controller `steps` times over recorded `guideToPath`
#: rows (11 inputs each); returns the sum of the lateral acceleration commands in float64 (the benchmark's checksum).
@compile
@ieee
pub fn npfg_run(f: list[f32], b: list[bool], inputs: list[f32], steps: int) -> float {
    var total = 0.0
    let rows = inputs.len() // 11
    let airspeed: f32 = 15.0
    for k in 0..steps {
        let r = k % rows
        for j in 0..11 { f[NI_POS + j] = inputs[r * 11 + j] }
        npfg_guide(f, b)
        let wx: f32 = f[NI_WIND]
        let wy: f32 = f[NI_WIND + 1]
        let gx: f32 = f[NI_GROUND_VEL]
        let gy: f32 = f[NI_GROUND_VEL + 1]
        let course: f32 = f[NG_COURSE]
        let heading_sp = npfg_course_to_heading(course, wx, wy, airspeed)
        let heading = atan2f(gy - wy, gx - wx)
        let cmd: float = npfg_control_heading(f, heading_sp, heading, airspeed)
        let ff: float = f[NG_LAT_FF]
        total = total + (cmd + ff)
    }
    return total
}

#: A guidance buffer with DirectionalGuidance's and AirspeedDirectionController's member defaults.
pub fn npfg_buffer() -> list[f32] {
    var f = zeros32(NG_SIZE)
    f[NG_PERIOD] = 10.0
    f[NG_DAMPING] = round32(0.7071)
    f[NG_ADAPTED] = 10.0
    f[NG_SW_MULT] = round32(0.32)
    f[NG_PERIOD_SF] = 1.5
    f[NG_FEAS] = 1.0
    f[NG_FEAS_TRACK] = 1.0
    f[NG_TEB] = round32(212.13)
    f[NG_BEARING] = 1.0
    f[NG_P_GAIN] = round32(0.8885)
    return f
}

#: PX4's NPFG guidance with its heading controller, configured like FixedWingModeManager and
#: FwLateralLongitudinalControl configure them from the `NPFG_*` parameters.
#:
#: ```
#: from jaipx4.npfg import Npfg
#: let g = Npfg()
#: g.configure(10.0, 0.7071, 0.5, 0.32, 1.5, true, true)
#: g.guide_to_path(0.0, 10.0, 15.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
#: g.course_setpoint()
#: ```
pub class Npfg {
    pub var f: list[f32]
    pub var b: list[bool]

    pub fn init(self) {
        self.f = npfg_buffer()
        self.b = [true, true]
    }

    #: Period, damping, roll time constant, switch distance multiplier, period safety factor and the bound
    #: enables, with PX4's limits; also the heading controller gain from the same period and damping.
    pub fn configure(
        self,
        period: float,
        damping: float,
        roll_tc: float,
        sw_mult: float,
        safety: float,
        lower_bound: bool,
        upper_bound: bool
    ) -> void {
        npfg_configure(self.f, period, damping, roll_tc, sw_mult, safety)
        self.b[NB_PERIOD_LB] = lower_bound
        self.b[NB_PERIOD_UB] = upper_bound
        npfg_set_heading_gain(self.f, damping, period)
    }

    #: `guideToPath`; returns the course setpoint [rad].
    pub fn guide_to_path(
        self,
        px: float,
        py: float,
        gvx: float,
        gvy: float,
        wx: float,
        wy: float,
        tx: float,
        ty: float,
        cx: float,
        cy: float,
        curvature: float
    ) -> float {
        let values = [px, py, gvx, gvy, wx, wy, tx, ty, cx, cy, curvature]
        for k in 0..11 { self.f[NI_POS + k] = round32(values[k]) }
        npfg_guide(self.f, self.b)
        return self.f[NG_COURSE]
    }

    #: `getCourseSetpoint`.
    pub fn course_setpoint(self) -> float { return self.f[NG_COURSE] }

    #: `getLateralAccelerationSetpoint`.
    pub fn lateral_acceleration(self) -> float { return self.f[NG_LAT_FF] }

    #: `switchDistance`.
    pub fn switch_distance(self, wp_radius: float) -> float {
        return npfg_switch_distance(self.f, wp_radius)
    }

    #: `AirspeedDirectionController::controlHeading`.
    pub fn control_heading(self, heading_sp: float, heading: float, airspeed: float) -> float {
        return npfg_control_heading(self.f, heading_sp, heading, airspeed)
    }
}
