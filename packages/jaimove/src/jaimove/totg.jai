#: Time-Optimal Trajectory Generation (Kunz and Stilman) as MoveIt 2 implements it: waypoints joined by straight
#: segments with circular blends, phase-plane integration between switching points, then uniform resampling.
from std.math import sqrt, acos, sin, cos, tan, atan2, ceil, PI

let EPS: float = 0.000001
let DEFAULT_TIMESTEP: float = 1e-3
let BIG: float = 1.7976931348623157e308
let INF: float = 1e308 * 10.0

fn _tab(n: int, f: any) -> list[float] {
    var out: list[float] = []
    for k in 0..n { out.push(f(k)) }
    return out
}

fn _norm(v: list[float]) -> float {
    var s = 0.0
    for x in v { s += x * x }
    return sqrt(s)
}

#: A path through joint space: straight segments joined by circular blends that stay within `max_deviation`
#: of the corners, with its switching point candidates.
pub class TotgPath {
    pub let n: int
    pub var kinds: list[int]
    pub var starts: list[float]
    pub var lengths: list[float]
    pub var data: list[float]
    pub var switch_pos: list[float]
    pub var switch_disc: list[bool]
    pub var length: float

    pub fn init(self, points: list[list[float]], max_deviation: float) {
        self.n = points[0].len()
        self.kinds = []
        self.starts = []
        self.lengths = []
        self.data = []
        self.switch_pos = []
        self.switch_disc = []
        self.length = 0.0
        let n = self.n
        var start_config = points[0]
        for i in 1..points.len() {
            let p1 = points[i - 1]
            let p2 = points[i]
            if max_deviation > 0.0 and i + 1 < points.len() {
                let p3 = points[i + 1]
                let a = _tab(n, |k| 0.5 * (p1[k] + p2[k]))
                let c = _tab(n, |k| 0.5 * (p2[k] + p3[k]))
                let blend = self.circular(a, p2, c, max_deviation)
                let end_config = self.config_of(blend, 0.0)
                if _norm(_tab(n, |k| end_config[k] - start_config[k])) > 0.000001 {
                    self.linear(start_config, end_config)
                }
                self.kinds.push(1)
                self.lengths.push(blend[3 * n + 1])
                for v in blend.slice(0, 3 * n + 1) { self.data.push(v) }
                start_config = self.config_of(blend, blend[3 * n + 1])
            } else {
                self.linear(start_config, p2)
                start_config = p2
            }
        }
        for i in 0..self.kinds.len() {
            self.starts.push(self.length)
            for sp in self.local_switching_points(i) {
                self.switch_pos.push(self.length + sp)
                self.switch_disc.push(false)
            }
            self.length += self.lengths[i]
            while not self.switch_pos.is_empty() and
                self.switch_pos[self.switch_pos.len() - 1] >= self.length {
                self.switch_pos.pop()
                self.switch_disc.pop()
            }
            self.switch_pos.push(self.length)
            self.switch_disc.push(true)
        }
        self.switch_pos.pop()
        self.switch_disc.pop()
    }

    fn linear(self, a: list[float], b: list[float]) -> void {
        let n = self.n
        self.kinds.push(0)
        self.lengths.push(_norm(_tab(n, |k| b[k] - a[k])))
        for v in a { self.data.push(v) }
        for v in b { self.data.push(v) }
        for k in 0..n + 1 { self.data.push(0.0) }
    }

    fn circular(
        self,
        start: list[float],
        inter: list[float],
        end: list[float],
        max_deviation: float
    ) -> list[float] {
        let n = self.n
        let zero = [0.0] * n
        let a = _tab(n, |k| inter[k] - start[k])
        let b = _tab(n, |k| end[k] - inter[k])
        let na = _norm(a)
        let nb = _norm(b)
        if na < 0.000001 or nb < 0.000001 { return inter + zero + zero + [1.0, 0.0] }
        let sd = a.map(|v| v / na)
        let ed = b.map(|v| v / nb)
        var dot = 0.0
        for k in 0..n { dot += sd[k] * ed[k] }
        if dot > 0.999999 or dot < -0.999999 { return inter + zero + zero + [1.0, 0.0] }
        let angle = acos(dot)
        let start_distance = _norm(_tab(n, |k| start[k] - inter[k]))
        let end_distance = _norm(_tab(n, |k| end[k] - inter[k]))
        var distance = min(start_distance, end_distance)
        distance = min(distance, max_deviation * sin(0.5 * angle) / (1.0 - cos(0.5 * angle)))
        let radius = distance / tan(0.5 * angle)
        let length = angle * radius
        let diff = _tab(n, |k| ed[k] - sd[k])
        let nd = _norm(diff)
        let c = cos(0.5 * angle)
        let center = _tab(n, |k| inter[k] + diff[k] / nd * radius / c)
        let xr = _tab(n, |k| inter[k] - distance * sd[k] - center[k])
        let nx = _norm(xr)
        let x = xr.map(|v| v / nx)
        return center + x + sd + [radius, length]
    }

    fn config_of(self, blend: list[float], s: float) -> list[float] {
        let n = self.n
        let r = blend[3 * n]
        let ang = s / r
        let c = cos(ang)
        let sn = sin(ang)
        return _tab(n, |k| blend[k] + r * (blend[n + k] * c + blend[2 * n + k] * sn))
    }

    fn local_switching_points(self, i: int) -> list[float] {
        if self.kinds[i] == 0 { return [] }
        let n = self.n
        let o = i * (3 * n + 1)
        let r = self.data[o + 3 * n]
        var out: list[float] = []
        for k in 0..n {
            var ang = atan2(self.data[o + 2 * n + k], self.data[o + n + k])
            if ang < 0.0 { ang += PI }
            let sp = ang * r
            if sp < self.lengths[i] { out.push(sp) }
        }
        return out.sort()
    }

    fn segment(self, s: float) -> int {
        var i = 0
        while i + 1 < self.kinds.len() and s >= self.starts[i + 1] { i += 1 }
        return i
    }

    #: The configuration at arc length `s`.
    pub fn config(self, s: float) -> list[float] {
        let i = self.segment(s)
        let n = self.n
        let o = i * (3 * n + 1)
        var local = s - self.starts[i]
        if self.kinds[i] == 0 {
            local /= self.lengths[i]
            local = max(0.0, min(1.0, local))
            return _tab(n, |k| (1.0 - local) * self.data[o + k] + local * self.data[o + n + k])
        }
        let r = self.data[o + 3 * n]
        let ang = local / r
        let c = cos(ang)
        let sn = sin(ang)
        return _tab(
            n,
            |k| self.data[o + k] + r * (self.data[o + n + k] * c + self.data[o + 2 * n + k] * sn)
        )
    }

    #: The unit tangent at `s` into `out`.
    pub fn tangent(self, s: float, out: list[float]) -> void {
        let i = self.segment(s)
        let n = self.n
        let o = i * (3 * n + 1)
        if self.kinds[i] == 0 {
            let l = self.lengths[i]
            for k in 0..n { out[k] = (self.data[o + n + k] - self.data[o + k]) / l }
            return
        }
        let r = self.data[o + 3 * n]
        let ang = (s - self.starts[i]) / r
        let c = cos(ang)
        let sn = sin(ang)
        for k in 0..n { out[k] = -self.data[o + n + k] * sn + self.data[o + 2 * n + k] * c }
    }

    #: The curvature vector at `s` into `out`.
    pub fn curvature(self, s: float, out: list[float]) -> void {
        let i = self.segment(s)
        let n = self.n
        let o = i * (3 * n + 1)
        if self.kinds[i] == 0 {
            for k in 0..n { out[k] = 0.0 }
            return
        }
        let r = self.data[o + 3 * n]
        let ang = (s - self.starts[i]) / r
        let c = cos(ang)
        let sn = sin(ang)
        for k in 0..n {
            out[k] = -1.0 / r * (self.data[o + n + k] * c + self.data[o + 2 * n + k] * sn)
        }
    }

    #: The next switching point after `s` and whether it is a discontinuity (the path end counts as one).
    pub fn next_switching_point(self, s: float) -> (float, bool) {
        for i in 0..self.switch_pos.len() {
            if self.switch_pos[i] > s { return (self.switch_pos[i], self.switch_disc[i]) }
        }
        return (self.length, true)
    }
}

fn _div(a: float, b: float) -> float {
    if b != 0.0 { return a / b }
    if a > 0.0 { return INF }
    if a < 0.0 { return -INF }
    return 0.0
}

#: The time-optimal trajectory along a `TotgPath` under per-joint velocity and acceleration limits.
pub class TotgTrajectory {
    pub let path: TotgPath
    pub let max_velocity: list[float]
    pub let max_acceleration: list[float]
    pub var valid: bool
    pub var pos: list[float]
    pub var vel: list[float]
    pub var time: list[float]
    let step: float
    var t1: list[float]
    var t2: list[float]

    pub fn init(
        self,
        path: TotgPath,
        max_velocity: list[float],
        max_acceleration: list[float],
        time_step: float = DEFAULT_TIMESTEP
    ) {
        self.path = path
        self.max_velocity = max_velocity
        self.max_acceleration = max_acceleration
        self.valid = true
        self.pos = [0.0]
        self.vel = [0.0]
        self.time = []
        self.step = time_step
        self.t1 = [0.0] * path.n
        self.t2 = [0.0] * path.n
        var after = self.min_max_path_acceleration(0.0, 0.0, true)
        while self.valid and not self.integrate_forward(after) and self.valid {
            let (end, sp, sv, before, aft) = self.next_switching_point(self.pos[self.pos.len() - 1])
            if end { break }
            after = aft
            self.integrate_backward(sp, sv, before)
        }
        if self.valid {
            let before = self.min_max_path_acceleration(path.length, 0.0, false)
            self.integrate_backward(path.length, 0.0, before)
        }
        if self.valid {
            self.time = [0.0]
            for i in 1..self.pos.len() {
                self.time.push(
                    self.time[i - 1] +
                        (self.pos[i] - self.pos[i - 1]) / ((self.vel[i] + self.vel[i - 1]) / 2.0)
                )
            }
        }
    }

    #: Total duration in seconds.
    pub fn duration(self) -> float { return self.time[self.time.len() - 1] }

    fn min_max_path_acceleration(self, s: float, v: float, is_max: bool) -> float {
        self.path.tangent(s, self.t1)
        self.path.curvature(s, self.t2)
        let factor = if is_max { 1.0 } else { -1.0 }
        var best = BIG
        for i in 0..self.path.n {
            let d = self.t1[i]
            if d != 0.0 {
                best = min(best, self.max_acceleration[i] / (if d < 0.0 {
                    -d
                } else {
                    d
                }) - factor * self.t2[i] * v * v / d)
            }
        }
        return factor * best
    }

    fn min_max_phase_slope(self, s: float, v: float, is_max: bool) -> float {
        return _div(self.min_max_path_acceleration(s, v, is_max), v)
    }

    fn acceleration_max_path_velocity(self, s: float) -> float {
        self.path.tangent(s, self.t1)
        self.path.curvature(s, self.t2)
        let n = self.path.n
        var best = INF
        for i in 0..n {
            let di = self.t1[i]
            if di != 0.0 {
                for j in i + 1..n {
                    let dj = self.t1[j]
                    if dj != 0.0 {
                        let a = self.t2[i] / di - self.t2[j] / dj
                        if a != 0.0 {
                            best = min(
                                best,
                                sqrt(
                                    (self.max_acceleration[i] / abs(di) + self.max_acceleration[j] / abs(dj)) /
                                        abs(a)
                                )
                            )
                        }
                    }
                }
            } elif self.t2[i] != 0.0 {
                best = min(best, sqrt(self.max_acceleration[i] / abs(self.t2[i])))
            }
        }
        return best
    }

    fn velocity_max_path_velocity(self, s: float) -> float {
        self.path.tangent(s, self.t1)
        var best = BIG
        for i in 0..self.path.n {
            let d = abs(self.t1[i])
            if d != 0.0 { best = min(best, self.max_velocity[i] / d) }
        }
        return best
    }

    fn acceleration_max_path_velocity_deriv(self, s: float) -> float? {
        let hi = self.acceleration_max_path_velocity(s + EPS)
        let lo = self.acceleration_max_path_velocity(s - EPS)
        if hi == INF and lo == INF { return null }
        if hi == INF { return INF }
        if lo == INF { return -INF }
        return (hi - lo) / (2.0 * EPS)
    }

    fn slope_above(self, slope: float, d: float?) -> bool {
        return d != null and slope > (d ?? 0.0)
    }

    fn slope_below(self, slope: float, d: float?) -> bool {
        return d != null and slope < (d ?? 0.0)
    }

    fn velocity_max_path_velocity_deriv(self, s: float) -> float {
        self.path.tangent(s, self.t1)
        var best = BIG
        var active = -1
        for i in 0..self.path.n {
            let d = abs(self.t1[i])
            if d != 0.0 {
                let this = self.max_velocity[i] / d
                if this < best {
                    best = this
                    active = i
                }
            }
        }
        if active < 0 { return 0.0 }
        self.path.curvature(s, self.t2)
        let t = self.t1[active]
        return -(self.max_velocity[active] * self.t2[active]) / (t * abs(t))
    }

    fn next_switching_point(self, s: float) -> (bool, float, float, float, float) {
        var a_end = false
        var a_pos = s
        var a_vel = 0.0
        var a_before = 0.0
        var a_after = 0.0
        while true {
            let (end, p, v, b, af) = self.next_acceleration_switching_point(a_pos)
            a_end = end
            if not end {
                a_pos = p
                a_vel = v
                a_before = b
                a_after = af
            }
            if a_end or a_vel <= self.velocity_max_path_velocity(a_pos) { break }
        }
        var v_end = false
        var v_pos = s
        var v_vel = 0.0
        var v_before = 0.0
        var v_after = 0.0
        while true {
            let (end, p, v, b, af) = self.next_velocity_switching_point(v_pos)
            v_end = end
            if not end {
                v_pos = p
                v_vel = v
                v_before = b
                v_after = af
            }
            if v_end or v_pos > a_pos { break }
            if not (v_vel > self.acceleration_max_path_velocity(v_pos - EPS) or v_vel > self.acceleration_max_path_velocity(v_pos + EPS)) {
                break
            }
        }
        if a_end and v_end { return (true, 0.0, 0.0, 0.0, 0.0) }
        if not a_end and (v_end or a_pos <= v_pos) {
            return (false, a_pos, a_vel, a_before, a_after)
        }
        return (false, v_pos, v_vel, v_before, v_after)
    }

    fn next_acceleration_switching_point(self, s: float) -> (bool, float, float, float, float) {
        var sp = s
        var sv = 0.0
        var before = 0.0
        var after = 0.0
        while true {
            let (p, disc) = self.path.next_switching_point(sp)
            sp = p
            if sp > self.path.length - EPS { return (true, 0.0, 0.0, 0.0, 0.0) }
            if disc {
                let bv = self.acceleration_max_path_velocity(sp - EPS)
                let av = self.acceleration_max_path_velocity(sp + EPS)
                sv = min(bv, av)
                before = self.min_max_path_acceleration(sp - EPS, sv, false)
                after = self.min_max_path_acceleration(sp + EPS, sv, true)
                if (bv > av or self.slope_above(self.min_max_phase_slope(sp - EPS, sv, false), self.acceleration_max_path_velocity_deriv(sp - 2.0 * EPS))) and
                    (bv < av or self.slope_below(self.min_max_phase_slope(sp + EPS, sv, true), self.acceleration_max_path_velocity_deriv(sp + 2.0 * EPS))) {
                    break
                }
            } else {
                sv = self.acceleration_max_path_velocity(sp)
                before = 0.0
                after = 0.0
                if self.slope_below(0.0, self.acceleration_max_path_velocity_deriv(sp + EPS)) and
                    self.slope_above(0.0, self.acceleration_max_path_velocity_deriv(sp - EPS)) {
                    break
                }
            }
        }
        return (false, sp, sv, before, after)
    }

    fn above_velocity_curve(self, s: float) -> bool {
        return self.min_max_phase_slope(s, self.velocity_max_path_velocity(s), false) >
            self.velocity_max_path_velocity_deriv(s)
    }

    fn next_velocity_switching_point(self, s0: float) -> (bool, float, float, float, float) {
        var start = false
        var s = s0 - DEFAULT_TIMESTEP
        while true {
            s += DEFAULT_TIMESTEP
            if self.min_max_phase_slope(s, self.velocity_max_path_velocity(s), false) >=
                self.velocity_max_path_velocity_deriv(s) {
                start = true
            }
            if not ((not start or self.above_velocity_curve(s)) and s < self.path.length) { break }
        }
        if s >= self.path.length { return (true, 0.0, 0.0, 0.0, 0.0) }
        var before_s = s - DEFAULT_TIMESTEP
        var after_s = s
        while after_s - before_s > EPS {
            s = (before_s + after_s) / 2.0
            if self.above_velocity_curve(s) { before_s = s } else { after_s = s }
        }
        let before = self.min_max_path_acceleration(
            before_s,
            self.velocity_max_path_velocity(before_s),
            false
        )
        let after = self.min_max_path_acceleration(
            after_s,
            self.velocity_max_path_velocity(after_s),
            true
        )
        return (false, after_s, self.velocity_max_path_velocity(after_s), before, after)
    }

    fn integrate_forward(self, acceleration0: float) -> bool {
        var acceleration = acceleration0
        var s = self.pos[self.pos.len() - 1]
        var v = self.vel[self.vel.len() - 1]
        let sw = self.path.switch_pos
        let disc = self.path.switch_disc
        var nd = 0
        while true {
            while nd < sw.len() and (sw[nd] <= s or not disc[nd]) { nd += 1 }
            let old_s = s
            let old_v = v
            v += self.step * acceleration
            s += self.step * 0.5 * (old_v + v)
            if nd < sw.len() and s > sw[nd] {
                if s - sw[nd] < EPS { continue }
                v = old_v + (sw[nd] - old_s) * (v - old_v) / (s - old_s)
                s = sw[nd]
            }
            if s > self.path.length {
                self.pos.push(s)
                self.vel.push(v)
                return true
            } elif v < 0.0 {
                self.valid = false
                return true
            }
            if v > self.velocity_max_path_velocity(s) and not self.above_velocity_curve(old_s) {
                v = self.velocity_max_path_velocity(s)
            }
            self.pos.push(s)
            self.vel.push(v)
            acceleration = self.min_max_path_acceleration(s, v, true)
            if v == 0.0 and acceleration == 0.0 {
                self.valid = false
                return true
            }
            if v > self.acceleration_max_path_velocity(s) or v > self.velocity_max_path_velocity(s) {
                let over_s = self.pos.pop()
                let over_v = self.vel.pop()
                var before = self.pos[self.pos.len() - 1]
                var before_v = self.vel[self.vel.len() - 1]
                var after = over_s
                var after_v = over_v
                while after - before > EPS {
                    let mid = 0.5 * (before + after)
                    var mid_v = 0.5 * (before_v + after_v)
                    if mid_v > self.velocity_max_path_velocity(mid) and
                        not self.above_velocity_curve(before) {
                        mid_v = self.velocity_max_path_velocity(mid)
                    }
                    if mid_v > self.acceleration_max_path_velocity(mid) or
                        mid_v > self.velocity_max_path_velocity(mid) {
                        after = mid
                        after_v = mid_v
                    } else {
                        before = mid
                        before_v = mid_v
                    }
                }
                self.pos.push(before)
                self.vel.push(before_v)
                if self.acceleration_max_path_velocity(after) <
                    self.velocity_max_path_velocity(after) {
                    if nd < sw.len() and after > sw[nd] { return false }
                    if nd >= sw.len() { return false }
                    if self.slope_above(
                        self.min_max_phase_slope(before, before_v, true),
                        self.acceleration_max_path_velocity_deriv(before)
                    ) {
                        return false
                    }
                } else {
                    if self.min_max_phase_slope(before, before_v, false) >
                        self.velocity_max_path_velocity_deriv(before) {
                        return false
                    }
                }
            }
        }
        return true
    }

    fn integrate_backward(self, s0: float, v0: float, acceleration0: float) -> void {
        var s = s0
        var v = v0
        var acceleration = acceleration0
        var start2 = self.pos.len() - 1
        var start1 = start2 - 1
        var back_s: list[float] = []
        var back_v: list[float] = []
        var slope = 0.0
        while start1 != 0 or s >= 0.0 {
            if start1 < 0 { break }
            if self.pos[start1] <= s {
                back_s.push(s)
                back_v.push(v)
                v -= self.step * acceleration
                s -= self.step * 0.5 * (v + back_v[back_v.len() - 1])
                acceleration = self.min_max_path_acceleration(s, v, false)
                slope = _div(back_v[back_v.len() - 1] - v, back_s[back_s.len() - 1] - s)
                if v < 0.0 {
                    self.valid = false
                    return
                }
            } else {
                start1 -= 1
                start2 -= 1
                if start1 < 0 { break }
            }
            let p1 = self.pos[start1]
            let v1 = self.vel[start1]
            if self.pos[start2] == p1 { continue }
            let start_slope = (self.vel[start2] - v1) / (self.pos[start2] - p1)
            if slope == start_slope or slope == INF or slope == -INF { continue }
            let ix = (v1 - v + slope * s - start_slope * p1) / (slope - start_slope)
            if max(p1, s) - EPS <= ix and
                ix <= EPS + min(self.pos[start2], back_s[back_s.len() - 1]) {
                let iv = v1 + start_slope * (ix - p1)
                while self.pos.len() > start2 {
                    self.pos.pop()
                    self.vel.pop()
                }
                self.pos.push(ix)
                self.vel.push(iv)
                var k = back_s.len() - 1
                while k >= 0 {
                    self.pos.push(back_s[k])
                    self.vel.push(back_v[k])
                    k -= 1
                }
                return
            }
        }
        self.valid = false
    }

    fn segment_at(self, t: float) -> int {
        let last = self.time.len() - 1
        if t >= self.time[last] { return last }
        var lo = 0
        var hi = last
        while lo < hi {
            let mid = (lo + hi) // 2
            if self.time[mid] > t { hi = mid } else { lo = mid + 1 }
        }
        return lo
    }

    #: Position, velocity and acceleration at time `t`. As in MoveIt Jazzy, velocity and acceleration are taken at
    #: the end of the integration step that contains `t`.
    pub fn sample(self, t: float) -> (list[float], list[float], list[float]) {
        let i = self.segment_at(t)
        let p = i - 1
        let dt = self.time[i] - self.time[p]
        let acc = 2.0 * (self.pos[i] - self.pos[p] - dt * self.vel[p]) / (dt * dt)
        let at = t - self.time[p]
        let q = self.path.config(self.pos[p] + at * self.vel[p] + 0.5 * at * at * acc)
        let s = self.pos[p] + dt * self.vel[p] + 0.5 * dt * dt * acc
        let v = self.vel[p] + dt * acc
        let n = self.path.n
        var tan_s: list[float] = [0.0] * n
        self.path.tangent(s, tan_s)
        var tan_p: list[float] = [0.0] * n
        self.path.tangent(self.pos[p], tan_p)
        let qd = tan_s.map(|x| x * v)
        var qdd = _tab(n, |k| tan_s[k] * v - tan_p[k] * self.vel[p])
        if dt > 0.0 { qdd = qdd.map(|x| x / dt) }
        return (q, qd, qdd)
    }
}

#: TOTG of `points` (joint vectors) under `max_velocity` and `max_acceleration`, resampled every `resample_dt` as
#: MoveIt does: (times, positions, velocities, accelerations), or null when the integration fails. Points closer
#: than `min_angle_change` in every joint to the previous kept point are dropped first (the last one replaces
#: its predecessor). A 180 degree turn or a non-positive `path_tolerance` fails, as in MoveIt.
pub fn time_optimal(
    points: list[list[float]],
    max_velocity: list[float],
    max_acceleration: list[float],
    path_tolerance: float = 0.1,
    resample_dt: float = 0.1,
    min_angle_change: float = 0.001
) -> (list[float], list[list[float]], list[list[float]], list[list[float]])? {
    var kept: list[list[float]] = []
    for (i, p) in points.enumerate() {
        var diverse = i == 0
        if i > 0 {
            let last = kept[kept.len() - 1]
            for k in 0..p.len() {
                if abs(p[k] - last[k]) > min_angle_change { diverse = true }
            }
        }
        if diverse {
            kept.push(p)
        } elif i == points.len() - 1 {
            kept[kept.len() - 1] = p
        }
    }
    let n = points[0].len()
    if kept.len() == 1 { return ([0.0], [kept[0]], [[0.0] * n], [[0.0] * n]) }
    if path_tolerance <= 0.0 { return null }
    for i in 1..kept.len() - 1 {
        let a = _tab(n, |k| kept[i][k] - kept[i - 1][k])
        let b = _tab(n, |k| kept[i + 1][k] - kept[i][k])
        let na = _norm(a)
        let nb = _norm(b)
        if na > 2.220446049250313e-16 and nb > 2.220446049250313e-16 {
            var dot = 0.0
            for k in 0..n { dot += a[k] * b[k] }
            if dot / (na * nb) <= -1.0 + 1e-05 { return null }
        }
    }
    let traj = TotgTrajectory(TotgPath(kept, path_tolerance), max_velocity, max_acceleration)
    if not traj.valid { return null }
    let duration = traj.duration()
    let count = int(ceil(duration / resample_dt))
    var times: list[float] = []
    var qs: list[list[float]] = []
    var vs: list[list[float]] = []
    var accs: list[list[float]] = []
    for k in 0..count + 1 {
        let t = min(duration, float(k) * resample_dt)
        let (q, qd, qdd) = traj.sample(t)
        times.push(t)
        qs.push(q)
        vs.push(qd)
        accs.push(qdd)
    }
    return (times, qs, vs, accs)
}
