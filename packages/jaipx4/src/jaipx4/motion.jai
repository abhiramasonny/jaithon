#: JaiPX4 motion planning: PX4's jerk-limited VelocitySmoothing, PositionSmoothing (with
#: TrajectoryConstraints and TrajMath), and HeadingSmoothing, in float32 over `list[f32]` blocks.
from std.linalg import f32, vec3
from std.math import fabs, sqrt, tan
from jaipx4.fmath import finite as _finite, fmin as _min, fmax as _max, constrain as _constrain
from jaipx4.fmath import nan as _nan
from jaipx4.outer import acosf, wrap_pi

const FLT_EPS: f32 = 1.1920928955078125e-07
const PI_F: f32 = 3.141592653589793

#: VelocitySmoothing block: input, limits, state (j, a, v, x), direction, initial state, phase
#: durations and local time.
pub const VS_VEL_SP: int = 0
pub const VS_MAX_JERK: int = 1
pub const VS_MAX_ACCEL: int = 2
pub const VS_MAX_VEL: int = 3
pub const VS_J: int = 4
pub const VS_A: int = 5
pub const VS_V: int = 6
pub const VS_X: int = 7
pub const VS_DIR: int = 8
pub const VS_INIT_J: int = 9
pub const VS_INIT_A: int = 10
pub const VS_INIT_V: int = 11
pub const VS_INIT_X: int = 12
pub const VS_T1: int = 13
pub const VS_T2: int = 14
pub const VS_T3: int = 15
pub const VS_TIME: int = 16
pub const VS_SIZE: int = 17

#: PositionSmoothing block: its settings, the turn speed memory and three VelocitySmoothing blocks.
pub const PS_ERR_XY: int = 0
pub const PS_ERR_Z: int = 1
pub const PS_ALT_RAD: int = 2
pub const PS_CRUISE: int = 3
pub const PS_TRAJ_P: int = 4
pub const PS_ACC_RAD: int = 5
pub const PS_SPEED_PREV: int = 6
pub const PS_TRAJ: int = 7
pub const PS_SIZE: int = 58

#: PositionSmoothing step slots: position, waypoints (previous, target, next), feed-forward
#: velocity and dt in; jerk, acceleration, velocity, position and unsmoothed velocity out.
pub const PI_POS: int = 0
pub const PI_WP: int = 3
pub const PI_FF: int = 12
pub const PI_DT: int = 15
pub const PO_JERK: int = 16
pub const PO_ACC: int = 19
pub const PO_VEL: int = 22
pub const PO_POS: int = 25
pub const PO_UNSMOOTHED: int = 28
pub const PIO_SIZE: int = 31

#: `tanf` as the crlibm reference computes it: the f64 libm `tan`, rounded once.
@compile
@ieee
pub fn tanf(x: f32) -> f32 {
    return if _finite(x) { tan(x) } else { _nan() }
}

@ieee
fn _sign(x: f32) -> f32 {
    if 0.0 < x { return 1.0 }
    if x < 0.0 { return -1.0 }
    return 0.0
}

@ieee
fn _fmaxf(a: f32, b: f32) -> f32 {
    if a != a { return b }
    if b != b { return a }
    return if a > b { a } else { b }
}

@ieee
fn _n2(x: f32, y: f32) -> f32 {
    let s: f32 = 0.0
    return sqrt(s + x * x + y * y)
}

@ieee
fn _dot(a: vec3, b: vec3) -> f32 {
    let s: f32 = 0.0
    return s + a.x * b.x + a.y * b.y + a.z * b.z
}

@ieee
fn _norm(a: vec3) -> f32 {
    return sqrt(_dot(a, a))
}

@ieee
fn _unit_or_zero(a: vec3) -> vec3 {
    let n = _norm(a)
    let eps: f32 = 1e-5
    if n > eps { return a * (1.0 / n) }
    return vec3(0.0, 0.0, 0.0)
}

@ieee
fn _load3(b: list[f32], o: int) -> vec3 {
    let x: f32 = b[o]
    let y: f32 = b[o + 1]
    let z: f32 = b[o + 2]
    return vec3(x, y, z)
}

@ieee
fn _store3(b: list[f32], o: int, v: vec3) -> void {
    b[o] = v.x
    b[o + 1] = v.y
    b[o + 2] = v.z
}

#: `VelocitySmoothing::reset`: zero jerk and the given acceleration, velocity and position.
@compile
@ieee
pub fn vs_reset(b: list[f32], o: int, accel: f32, vel: f32, pos: f32) -> void {
    b[o + VS_J] = 0.0
    b[o + VS_A] = accel
    b[o + VS_V] = vel
    b[o + VS_X] = pos
    b[o + VS_INIT_J] = 0.0
    b[o + VS_INIT_A] = accel
    b[o + VS_INIT_V] = vel
    b[o + VS_INIT_X] = pos
}

@ieee
fn _sat_t1(a0: f32, j_max: f32, t1: f32, a_max: f32) -> f32 {
    let accel_t1: f32 = a0 + j_max * t1
    var t1_new = t1
    if accel_t1 > a_max {
        t1_new = (a_max - a0) / j_max
    } elif accel_t1 < -a_max {
        t1_new = (-a_max - a0) / j_max
    }
    return t1_new
}

@ieee
fn _t1(a0: f32, v3: f32, j_max: f32, a_max: f32) -> f32 {
    let two: f32 = 2.0
    let four: f32 = 4.0
    let half: f32 = 0.5
    let delta: f32 = two * a0 * a0 + four * j_max * v3
    if delta < 0.0 { return 0.0 }
    let sd: f32 = sqrt(delta)
    let t1p: f32 = (-a0 + half * sd) / j_max
    let t1m: f32 = (-a0 - half * sd) / j_max
    let t3p: f32 = a0 / j_max + t1p
    let t3m: f32 = a0 / j_max + t1m
    var t1: f32 = 0.0
    if t1p >= 0.0 and t3p >= 0.0 {
        t1 = t1p
    } elif t1m >= 0.0 and t3m >= 0.0 {
        t1 = t1m
    }
    t1 = _sat_t1(a0, j_max, t1, a_max)
    return _max(t1, 0.0)
}

@ieee
fn _t1_total(t123: f32, a0: f32, v3: f32, j_max: f32, a_max: f32) -> f32 {
    let two: f32 = 2.0
    let four: f32 = 4.0
    let a: f32 = -j_max
    let b: f32 = j_max * t123 - a0
    let delta: f32 = t123 * t123 * j_max * j_max + two * t123 * a0 * j_max -
        a0 * a0 -
        four * j_max * v3
    if delta < 0.0 { return 0.0 }
    let sd: f32 = sqrt(delta)
    let den_inv: f32 = 1.0 / (two * a)
    let t1p = _max((-b + sd) * den_inv, 0.0)
    let t1m = _max((-b - sd) * den_inv, 0.0)
    let t3p: f32 = a0 / j_max + t1p
    let t3m: f32 = a0 / j_max + t1m
    var t1: f32 = 0.0
    if t1p >= 0.0 and t3p >= 0.0 and t1p + t3p <= t123 {
        t1 = t1p
    } elif t1m >= 0.0 and t3m >= 0.0 and t1m + t3m <= t123 {
        t1 = t1m
    }
    return _sat_t1(a0, j_max, t1, a_max)
}

@ieee
fn _t2(t1: f32, t3: f32, a0: f32, v3: f32, j_max: f32) -> f32 {
    var t2: f32 = 0.0
    let den: f32 = a0 + j_max * t1
    let half: f32 = 0.5
    let mhalf: f32 = -0.5
    if fabs(den) > FLT_EPS {
        t2 = (mhalf * t1 * t1 * j_max - t1 * t3 * j_max - t1 * a0 + half * t3 * t3 * j_max - t3 * a0 + v3) /
            den
    }
    return _max(t2, 0.0)
}

@ieee
fn _t3(t1: f32, a0: f32, j_max: f32) -> f32 {
    let t3: f32 = a0 / j_max + t1
    return _max(t3, 0.0)
}

@ieee
fn _vel_at_zero_acc(b: list[f32], o: int) -> f32 {
    let a: f32 = b[o + VS_A]
    var v: f32 = b[o + VS_V]
    if fabs(a) > FLT_EPS {
        let zero: f32 = 0.0
        let jerk: f32 = b[o + VS_MAX_JERK]
        let j: f32 = (zero - _sign(a)) * jerk
        let t: f32 = -a / j
        let half: f32 = 0.5
        v = v + a * t + half * j * t * t
    }
    return v
}

@ieee
fn _direction(b: list[f32], o: int) -> f32 {
    let vel_sp: f32 = b[o + VS_VEL_SP]
    var d = _sign(vel_sp - _vel_at_zero_acc(b, o))
    if d == 0.0 {
        let a: f32 = b[o + VS_A]
        d = _sign(a)
    }
    return d
}

@ieee
fn _durations(b: list[f32], o: int, total: f32, given: bool) -> void {
    let dir: f32 = b[o + VS_DIR]
    let jerk: f32 = b[o + VS_MAX_JERK]
    let jt1: f32 = dir * jerk
    let vel_sp: f32 = b[o + VS_VEL_SP]
    let v: f32 = b[o + VS_V]
    let a: f32 = b[o + VS_A]
    let dv: f32 = vel_sp - v
    if fabs(jt1) > FLT_EPS {
        let amax: f32 = b[o + VS_MAX_ACCEL]
        if given {
            let t1 = _t1_total(total, a, dv, jt1, amax)
            let t3 = _t3(t1, a, jt1)
            b[o + VS_T1] = t1
            b[o + VS_T3] = t3
            b[o + VS_T2] = _max(total - t1 - t3, 0.0)
        } else {
            let t1 = _t1(a, dv, jt1, amax)
            let t3 = _t3(t1, a, jt1)
            b[o + VS_T1] = t1
            b[o + VS_T3] = t3
            b[o + VS_T2] = _t2(t1, t3, a, dv, jt1)
        }
    } else {
        b[o + VS_T1] = 0.0
        b[o + VS_T2] = 0.0
        b[o + VS_T3] = 0.0
    }
}

#: `VelocitySmoothing::updateDurations`: plan T1, T2, T3 from the current state to `vel_setpoint`.
@compile
@ieee
pub fn vs_update_durations(b: list[f32], o: int, vel_setpoint: f32) -> void {
    let vmax: f32 = b[o + VS_MAX_VEL]
    b[o + VS_VEL_SP] = _constrain(vel_setpoint, -vmax, vmax)
    b[o + VS_TIME] = 0.0
    for k in 0..4 { b[o + VS_INIT_J + k] = b[o + VS_J + k] }
    b[o + VS_DIR] = _direction(b, o)
    _durations(b, o, 0.0, false)
}

@ieee
fn _eval(b: list[f32], o: int, j: f32, a0: f32, v0: f32, x0: f32, t: f32, d: f32) -> void {
    let jt: f32 = d * j
    let t2: f32 = t * t
    let t3: f32 = t2 * t
    let half: f32 = 0.5
    let sixth: f32 = 1.0 / 6.0
    b[o + VS_J] = jt
    b[o + VS_A] = a0 + jt * t
    b[o + VS_V] = v0 + a0 * t + half * jt * t2
    b[o + VS_X] = x0 + v0 * t + half * a0 * t2 + sixth * jt * t3
}

#: `VelocitySmoothing::updateTraj`: advance local time by `dt * time_stretch` along the plan.
@compile
@ieee
pub fn vs_update_traj(b: list[f32], o: int, dt: f32, time_stretch: f32) -> void {
    let lt: f32 = b[o + VS_TIME]
    let local_time: f32 = lt + dt * time_stretch
    b[o + VS_TIME] = local_time
    var rem = local_time
    let jerk: f32 = b[o + VS_MAX_JERK]
    let dir: f32 = b[o + VS_DIR]
    let zero: f32 = 0.0
    let ts1: f32 = b[o + VS_T1]
    let t1 = _min(rem, ts1)
    let ia: f32 = b[o + VS_INIT_A]
    let iv: f32 = b[o + VS_INIT_V]
    let ix: f32 = b[o + VS_INIT_X]
    _eval(b, o, jerk, ia, iv, ix, t1, dir)
    rem = rem - t1
    if rem > 0.0 {
        let ts2: f32 = b[o + VS_T2]
        let t2 = _min(rem, ts2)
        let a: f32 = b[o + VS_A]
        let v: f32 = b[o + VS_V]
        let x: f32 = b[o + VS_X]
        _eval(b, o, zero, a, v, x, t2, zero)
        rem = rem - t2
    }
    if rem > 0.0 {
        let ts3: f32 = b[o + VS_T3]
        let t3 = _min(rem, ts3)
        let a: f32 = b[o + VS_A]
        let v: f32 = b[o + VS_V]
        let x: f32 = b[o + VS_X]
        _eval(b, o, jerk, a, v, x, t3, zero - dir)
        rem = rem - t3
    }
    if rem > 0.0 {
        let v: f32 = b[o + VS_V]
        let x: f32 = b[o + VS_X]
        _eval(b, o, zero, zero, v, x, rem, zero)
    }
}

@ieee
fn _total(b: list[f32], o: int) -> f32 {
    let t1: f32 = b[o + VS_T1]
    let t2: f32 = b[o + VS_T2]
    let t3: f32 = b[o + VS_T3]
    return t1 + t2 + t3
}

#: `VelocitySmoothing::timeSynchronization` over the `n` blocks at `o`, `o + VS_SIZE`, ...:
#: the shorter plans are stretched to the longest one's total time.
@compile
@ieee
pub fn vs_time_sync(b: list[f32], o: int, n: int) -> void {
    var desired: f32 = 0.0
    var longest = 0
    for i in 0..n {
        let t = _total(b, o + i * VS_SIZE)
        if t > desired {
            desired = t
            longest = i
        }
    }
    if desired > FLT_EPS {
        for i in 0..n {
            let oi = o + i * VS_SIZE
            if i != longest and _total(b, oi) < desired { _durations(b, oi, desired, true) }
        }
    }
}

#: TrajMath `computeMaxSpeedFromDistance`.
@ieee
pub fn max_speed_from_distance(
    jerk: f32,
    accel: f32,
    braking_distance: f32,
    final_speed: f32
) -> f32 {
    let four: f32 = 4.0
    let mtwo: f32 = -2.0
    let half: f32 = 0.5
    let b: f32 = four * (accel * accel) / jerk
    let c: f32 = mtwo * accel * braking_distance - final_speed * final_speed
    let s: f32 = half * (-b + sqrt(b * b - four * c))
    return _fmaxf(s, final_speed)
}

#: TrajMath `computeMaxSpeedInWaypoint`.
@ieee
pub fn max_speed_in_waypoint(alpha: f32, accel: f32, d: f32) -> f32 {
    let two: f32 = 2.0
    let t = tanf(alpha / two)
    return sqrt(accel * d * t)
}

#: TrajectoryConstraints `computeStartXYSpeedFromWaypoints` with PositionSmoothing's limits in `b`.
@ieee
fn _start_xy_speed(
    b: list[f32],
    p: int,
    start: vec3,
    target: vec3,
    next: vec3,
    exit_speed: f32
) -> f32 {
    let xy_rad: f32 = b[p + PS_ACC_RAD]
    let acc: f32 = b[p + PS_TRAJ + VS_MAX_ACCEL]
    let jerk: f32 = b[p + PS_TRAJ + VS_MAX_JERK]
    let cruise: f32 = b[p + PS_CRUISE]
    let gain: f32 = b[p + PS_TRAJ_P]
    let dist_next = _n2(target.x - next.x, target.y - next.y)
    var at_target: f32 = 0.0
    if dist_next > 0.001 and not dist_next < xy_rad {
        let u = _unit_or_zero(vec3(target.x - start.x, target.y - start.y, 0.0))
        let w = _unit_or_zero(vec3(target.x - next.x, target.y - next.y, 0.0))
        let s: f32 = 0.0
        let cos_alpha = _constrain(s + u.x * w.x + u.y * w.y, -1.0, 1.0)
        let alpha = acosf(cos_alpha)
        let top: f32 = PI_F - FLT_EPS
        let safe = _constrain(alpha, 0.0, top)
        let turn = max_speed_in_waypoint(safe, gain * acc, xy_rad)
        at_target = _min(_min(turn, exit_speed), cruise)
    }
    let d = _n2(start.x - target.x, start.y - target.y)
    let m = max_speed_from_distance(jerk, acc, d, at_target)
    return _min(cruise, m)
}

@ieee
fn _traj_pos(b: list[f32], p: int) -> vec3 {
    let x: f32 = b[p + PS_TRAJ + VS_X]
    let y: f32 = b[p + PS_TRAJ + VS_SIZE + VS_X]
    let z: f32 = b[p + PS_TRAJ + 2 * VS_SIZE + VS_X]
    return vec3(x, y, z)
}

@ieee
fn _traj_vel(b: list[f32], p: int) -> vec3 {
    let x: f32 = b[p + PS_TRAJ + VS_V]
    let y: f32 = b[p + PS_TRAJ + VS_SIZE + VS_V]
    let z: f32 = b[p + PS_TRAJ + 2 * VS_SIZE + VS_V]
    return vec3(x, y, z)
}

@ieee
fn _max_xy_speed(b: list[f32], p: int, q: int) -> f32 {
    let tp0 = _traj_pos(b, p)
    let w1 = _load3(b, q + PI_WP + 3)
    let w2 = _load3(b, q + PI_WP + 6)
    var s: f32 = 0.0
    s = _start_xy_speed(b, p, w1, w2, w2, s)
    s = _start_xy_speed(b, p, tp0, w1, w2, s)
    return s
}

@ieee
fn _max_z_speed(b: list[f32], p: int, q: int) -> f32 {
    let tp0 = _traj_pos(b, p)
    let t = _load3(b, q + PI_WP + 3)
    let n = _load3(b, q + PI_WP + 6)
    let oz = p + PS_TRAJ + 2 * VS_SIZE
    let zacc: f32 = b[oz + VS_MAX_ACCEL]
    let zvel: f32 = b[oz + VS_MAX_VEL]
    let zjerk: f32 = b[oz + VS_MAX_JERK]
    let alt_rad: f32 = b[p + PS_ALT_RAD]
    let sp = vec3(_n2(tp0.x, tp0.y), tp0.z, 0.0)
    let tp = vec3(_n2(t.x, t.y), t.z, 0.0)
    let np = vec3(_n2(n.x, n.y), n.z, 0.0)
    var arrival: f32 = 0.0
    if fabs(t.z - n.z) > 0.001 {
        let u = _unit_or_zero(vec3(tp.x - sp.x, tp.y - sp.y, 0.0))
        let w = _unit_or_zero(vec3(tp.x - np.x, tp.y - np.y, 0.0))
        let s: f32 = 0.0
        let cos_alpha = _constrain(s + u.x * w.x + u.y * w.y, -1.0, 1.0)
        let alpha = acosf(cos_alpha)
        let top: f32 = PI_F - FLT_EPS
        let safe = _constrain(alpha, 0.0, top)
        let turn = max_speed_in_waypoint(safe, zacc, alt_rad)
        arrival = _min(turn, zvel)
    }
    let d: f32 = fabs(t.z - tp0.z)
    return _min(zvel, max_speed_from_distance(zjerk, zacc, d, arrival))
}

@ieee
fn _is_turning(b: list[f32], p: int, target: vec3) -> bool {
    let v = _traj_vel(b, p)
    let tp0 = _traj_pos(b, p)
    let u = _unit_or_zero(vec3(v.x, v.y, 0.0))
    let dx: f32 = target.x - tp0.x
    let dy: f32 = target.y - tp0.y
    let w = _unit_or_zero(vec3(dx, dy, 0.0))
    let s: f32 = 0.0
    let cos_align: f32 = s + u.x * w.x + u.y * w.y
    let r: f32 = b[p + PS_ACC_RAD]
    let fast: f32 = 0.2
    return s + v.x * v.x + v.y * v.y > fast * fast and
        cos_align < 0.98 and
        s + dx * dx + dy * dy > r * r
}

@ieee
fn _l1_point(b: list[f32], p: int, q: int) -> vec3 {
    let tp0 = _traj_pos(b, p)
    let w0 = _load3(b, q + PI_WP)
    let w1 = _load3(b, q + PI_WP + 3)
    let leg = w1 - w0
    let leg_length = _norm(leg)
    var u = vec3(0.0, 0.0, 0.0)
    if leg_length > FLT_EPS { u = leg * (1.0 / leg_length) }
    let along = _dot(tp0 - w0, u)
    if along >= leg_length { return w1 }
    let closest = w0 + u * along
    let cross = _norm(closest - tp0)
    let five: f32 = 5.0
    let r: f32 = b[p + PS_ACC_RAD]
    let l1 = _max(r, five)
    var along_err: f32 = 0.0
    if l1 > cross { along_err = sqrt(l1 * l1 - cross * cross) }
    return closest + u * along_err
}

@ieee
fn _crossing_point(b: list[f32], p: int, q: int) -> vec3 {
    let t = _load3(b, q + PI_WP + 3)
    if not _is_turning(b, p, t) { return t }
    return _l1_point(b, p, q)
}

@ieee
fn _clamp_xy(v: vec3, max_norm: f32, accuracy: f32) -> vec3 {
    let n = _n2(v.x, v.y)
    var k: f32 = 1.0
    if n > FLT_EPS { k = max_norm / n }
    if k < 1.0 {
        if max_norm < accuracy and n < accuracy { return vec3(v.x * k, v.y * k, v.z) }
        return v * k
    }
    return v
}

@ieee
fn _clamp_z(v: vec3, max_norm: f32, accuracy: f32) -> vec3 {
    let n: f32 = fabs(v.z)
    var k: f32 = 1.0
    if n > FLT_EPS { k = max_norm / n }
    if k < 1.0 {
        if max_norm < accuracy and n < accuracy { return vec3(v.x, v.y, v.z * k) }
        return v * k
    }
    return v
}

@ieee
fn _ff_add(sp: f32, add: f32) -> f32 {
    if _finite(sp) { return sp + add }
    return add
}

@ieee
fn _velocity_setpoint(b: list[f32], p: int, q: int, single: bool) -> vec3 {
    let t = _load3(b, q + PI_WP + 3)
    let xy_valid = _finite(t.x) and _finite(t.y)
    let z_valid = _finite(t.z)
    var vsp = _load3(b, q + PI_FF)
    if xy_valid and z_valid {
        let tp0 = _traj_pos(b, p)
        var cp = t
        if not single { cp = _crossing_point(b, p, q) }
        let u = _unit_or_zero(cp - tp0)
        var xy_speed = _max_xy_speed(b, p, q)
        let z_speed = _max_z_speed(b, p, q)
        if not single and _is_turning(b, p, t) {
            let prev: f32 = b[p + PS_SPEED_PREV]
            xy_speed = _min(prev, xy_speed)
        } else {
            b[p + PS_SPEED_PREV] = xy_speed
        }
        let half: f32 = 0.5
        var c = u * sqrt(xy_speed * xy_speed + z_speed * z_speed)
        c = _clamp_xy(c, xy_speed, half)
        c = _clamp_z(c, z_speed, half)
        vsp = vec3(_ff_add(vsp.x, c.x), _ff_add(vsp.y, c.y), _ff_add(vsp.z, c.z))
    } elif xy_valid {
        let tp0 = _traj_pos(b, p)
        var cp = t
        if not single { cp = _crossing_point(b, p, q) }
        let u = _unit_or_zero(vec3(cp.x - tp0.x, cp.y - tp0.y, 0.0))
        var xy_speed = _max_xy_speed(b, p, q)
        if _is_turning(b, p, t) {
            let prev: f32 = b[p + PS_SPEED_PREV]
            xy_speed = _min(prev, xy_speed)
        } else {
            b[p + PS_SPEED_PREV] = xy_speed
        }
        vsp = vec3(_ff_add(vsp.x, u.x * xy_speed), _ff_add(vsp.y, u.y * xy_speed), vsp.z)
    } elif z_valid {
        let zpos: f32 = b[p + PS_TRAJ + 2 * VS_SIZE + VS_X]
        let z_dir = _sign(t.z - zpos)
        let vz: f32 = z_dir * _max_z_speed(b, p, q)
        vsp = vec3(vsp.x, vsp.y, _ff_add(vsp.z, vz))
    }
    return vsp
}

@ieee
fn _trajectory(b: list[f32], p: int, q: int, vsp: vec3) -> void {
    if not (_finite(vsp.x) and _finite(vsp.y) and _finite(vsp.z)) { return }
    let pos = _load3(b, q + PI_POS)
    let tp = _traj_pos(b, p)
    let tv = _traj_vel(b, p)
    let dx: f32 = tp.x - pos.x
    let dy: f32 = tp.y - pos.y
    let err_xy = _n2(dx, dy)
    let s: f32 = 0.0
    let lead: f32 = s + dx * tv.x + dy * tv.y
    let max_xy: f32 = b[p + PS_ERR_XY]
    let max_z: f32 = b[p + PS_ERR_Z]
    var stretch_xy: f32 = 1.0
    let one: f32 = 1.0
    if max_xy > FLT_EPS and lead >= 0.0 { stretch_xy = one - _constrain(err_xy / max_xy, 0.0, 1.0) }
    if lead < 0.0 { stretch_xy = 1.0 }
    var stretch_z: f32 = 1.0
    let dz: f32 = tp.z - pos.z
    if max_z > FLT_EPS and dz * tv.z >= 0.0 {
        stretch_z = one - _constrain(fabs(dz) / max_z, 0.0, 1.0)
    }
    vs_update_durations(b, p + PS_TRAJ, vsp.x)
    vs_update_durations(b, p + PS_TRAJ + VS_SIZE, vsp.y)
    vs_update_durations(b, p + PS_TRAJ + 2 * VS_SIZE, vsp.z)
    vs_time_sync(b, p + PS_TRAJ, 3)
    let dt: f32 = b[q + PI_DT]
    for i in 0..3 {
        let o = p + PS_TRAJ + i * VS_SIZE
        vs_update_traj(b, o, dt, if i < 2 { stretch_xy } else { stretch_z })
        b[q + PO_JERK + i] = b[o + VS_J]
        b[q + PO_ACC + i] = b[o + VS_A]
        b[q + PO_VEL + i] = b[o + VS_V]
        b[q + PO_POS + i] = b[o + VS_X]
    }
}

#: `PositionSmoothing::generateSetpoints` for the block at `p` with the step slots at `q` (the
#: `PI_*`/`PO_*` offsets): the velocity target toward the waypoints (or only the target when
#: `single`), then one jerk-limited step. Outputs start from zero as PX4's fresh
#: setpoint struct does, and stay zero when the velocity target is not finite.
@compile
@ieee
pub fn ps_generate(b: list[f32], p: int, q: int, single: bool, force_zero: bool) -> void {
    for k in PO_JERK..PIO_SIZE { b[q + k] = 0.0 }
    if single {
        for k in 0..3 {
            b[q + PI_WP + k] = b[q + PI_WP + 3 + k]
            b[q + PI_WP + 6 + k] = b[q + PI_WP + 3 + k]
        }
    }
    var vsp = vec3(0.0, 0.0, 0.0)
    if not force_zero { vsp = _velocity_setpoint(b, p, q, single) }
    _store3(b, q + PO_UNSMOOTHED, vsp)
    _trajectory(b, p, q, vsp)
}

#: `PositionSmoothing::reset` of the block at `p`.
@ieee
pub fn ps_reset(b: list[f32], p: int, acc: vec3, vel: vec3, pos: vec3) -> void {
    vs_reset(b, p + PS_TRAJ, acc.x, vel.x, pos.x)
    vs_reset(b, p + PS_TRAJ + VS_SIZE, acc.y, vel.y, pos.y)
    vs_reset(b, p + PS_TRAJ + 2 * VS_SIZE, acc.z, vel.z, pos.z)
}

#: `PositionSmoothing::forceSetPosition`, `forceSetVelocity`, `forceSetAcceleration`: set the finite
#: components of `v` into state slot `slot` (`VS_X`, `VS_V`, `VS_A`) and its initial value.
@ieee
pub fn ps_force(b: list[f32], p: int, slot: int, v: vec3) -> void {
    if _finite(v.x) {
        b[p + PS_TRAJ + slot] = v.x
        b[p + PS_TRAJ + slot + VS_INIT_J - VS_J] = v.x
    }
    if _finite(v.y) {
        b[p + PS_TRAJ + VS_SIZE + slot] = v.y
        b[p + PS_TRAJ + VS_SIZE + slot + VS_INIT_J - VS_J] = v.y
    }
    if _finite(v.z) {
        b[p + PS_TRAJ + 2 * VS_SIZE + slot] = v.z
        b[p + PS_TRAJ + 2 * VS_SIZE + slot + VS_INIT_J - VS_J] = v.z
    }
}

#: The trajectory's current state slot `slot` (`VS_X`, `VS_V`, `VS_A`) on all three axes.
@ieee
pub fn ps_state(b: list[f32], p: int, slot: int) -> vec3 {
    let x: f32 = b[p + PS_TRAJ + slot]
    let y: f32 = b[p + PS_TRAJ + VS_SIZE + slot]
    let z: f32 = b[p + PS_TRAJ + 2 * VS_SIZE + slot]
    return vec3(x, y, z)
}

#: `HeadingSmoothing::reset`: the smoothed heading wrapped to [-pi, pi), the rate when finite.
@compile
@ieee
pub fn hs_reset(b: list[f32], o: int, heading: f32, rate: f32) -> void {
    let h = wrap_pi(heading)
    b[o + VS_V] = h
    b[o + VS_INIT_V] = h
    if _finite(rate) {
        b[o + VS_A] = rate
        b[o + VS_INIT_A] = rate
    }
}

#: `HeadingSmoothing::update`: one jerk-limited step toward `heading_setpoint` the short way round.
@compile
@ieee
pub fn hs_update(b: list[f32], o: int, heading_setpoint: f32, dt: f32) -> void {
    let h: f32 = b[o + VS_V]
    let delta = wrap_pi(heading_setpoint - h)
    vs_update_durations(b, o, delta + h)
    vs_update_traj(b, o, dt, 1.0)
    let cur: f32 = b[o + VS_V]
    let w = wrap_pi(cur)
    b[o + VS_V] = w
    b[o + VS_INIT_V] = w
}
