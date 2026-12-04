#: Trajectory optimization planners as MoveIt's CHOMP and STOMP pipelines: the robot as spheres against a signed
#: distance field of the world objects, CHOMP's covariant gradient descent on smoothness and obstacle cost, and
#: STOMP's noisy rollouts weighted by cost; both finish only on a path the planning scene validates.
from std.math import sqrt, exp, ceil
from std.random import Random
from std.time import monotonic_ns
from .collision.kernels import BOX, SPHERE, CYLINDER, CAPSULE, CONVEX, MESH, PLANE
from .collision.env import Body
from .linalg import solve_in_place
from .state import RobotState
from .planning import GroupSpace, PlanResult

@compile
fn _field_cost(
    links: list[float],
    sl: list[int],
    sp: list[float],
    ns: int,
    ok: list[int],
    oinv: list[float],
    od: list[float],
    no: int,
    eps: float
) -> float {
    var total: float = 0.0
    for s in 0..ns {
        let o: int = 12 * sl[s]
        let lx: float = sp[4 * s]
        let ly: float = sp[4 * s + 1]
        let lz: float = sp[4 * s + 2]
        let cx: float = links[o] * lx + links[o + 1] * ly + links[o + 2] * lz + links[o + 3]
        let cy: float = links[o + 4] * lx + links[o + 5] * ly + links[o + 6] * lz + links[o + 7]
        let cz: float = links[o + 8] * lx + links[o + 9] * ly + links[o + 10] * lz + links[o + 11]
        var dmin: float = 1.0e300
        for k in 0..no {
            let t: int = 12 * k
            let px: float = oinv[t] * cx + oinv[t + 1] * cy + oinv[t + 2] * cz + oinv[t + 3]
            let py: float = oinv[t + 4] * cx + oinv[t + 5] * cy + oinv[t + 6] * cz + oinv[t + 7]
            let pz: float = oinv[t + 8] * cx + oinv[t + 9] * cy + oinv[t + 10] * cz + oinv[t + 11]
            let a: float = od[3 * k]
            let b: float = od[3 * k + 1]
            let c: float = od[3 * k + 2]
            var d: float = 0.0
            if ok[k] == 2 {
                let qx: float = (if px < 0.0 { -px } else { px }) - a
                let qy: float = (if py < 0.0 { -py } else { py }) - b
                let qz: float = (if pz < 0.0 { -pz } else { pz }) - c
                let mx: float = if qx > 0.0 { qx } else { 0.0 }
                let my: float = if qy > 0.0 { qy } else { 0.0 }
                let mz: float = if qz > 0.0 { qz } else { 0.0 }
                var inside: float = qx
                if qy > inside { inside = qy }
                if qz > inside { inside = qz }
                if inside > 0.0 { inside = 0.0 }
                d = sqrt(mx * mx + my * my + mz * mz) + inside
            } elif ok[k] == 3 {
                let radial: float = sqrt(px * px + py * py) - a
                let axial: float = (if pz < 0.0 { -pz } else { pz }) - b
                let mr: float = if radial > 0.0 { radial } else { 0.0 }
                let ma: float = if axial > 0.0 { axial } else { 0.0 }
                var inside: float = if radial > axial { radial } else { axial }
                if inside > 0.0 { inside = 0.0 }
                d = sqrt(mr * mr + ma * ma) + inside
            } elif ok[k] == 5 {
                var z: float = pz
                if z > b { z = b }
                if z < -b { z = -b }
                d = sqrt(px * px + py * py + (pz - z) * (pz - z)) - a
            } else {
                d = sqrt(px * px + py * py + pz * pz) - a
            }
            if d < dmin { dmin = d }
        }
        let dist: float = dmin - sp[4 * s + 3]
        if dist < 0.0 {
            total += -dist + 0.5 * eps
        } elif dist < eps {
            total += (dist - eps) * (dist - eps) / (2.0 * eps)
        }
    }
    return total
}

fn _invert(m: list[float], n: int) -> list[float] {
    var out: list[float] = [0.0] * (n * n)
    for col in 0..n {
        var a = m.slice(0, n * n)
        var b: list[float] = [0.0] * n
        b[col] = 1.0
        solve_in_place(a, b, n)
        for r in 0..n { out[r * n + col] = b[r] }
    }
    return out
}

fn _cholesky(m: list[float], n: int) -> list[float] {
    var l: list[float] = [0.0] * (n * n)
    for i in 0..n {
        for j in 0..i + 1 {
            var s = m[i * n + j]
            for k in 0..j { s -= l[i * n + k] * l[j * n + k] }
            if i == j {
                l[i * n + i] = sqrt(max(s, 1e-12))
            } else {
                l[i * n + j] = s / l[j * n + j]
            }
        }
    }
    return l
}

#: The finite-difference acceleration metric R = KᵀK over `n` interior points (start and goal fixed).
pub fn smoothness_metric(n: int) -> list[float] {
    var r: list[float] = [0.0] * (n * n)
    for row in 0..n {
        let coeffs = [(row - 1, 1.0), (row, -2.0), (row + 1, 1.0)]
        for (i, ci) in coeffs {
            if i < 0 or i >= n { continue }
            for (j, cj) in coeffs {
                if j < 0 or j >= n { continue }
                r[i * n + j] += ci * cj
            }
        }
    }
    return r
}

#: The robot as spheres against the world objects' signed distance: link shapes split into spheres along their
#: longest axis, attached objects by their bounding spheres, world primitives exact (other shapes by their
#: bounding spheres). `cost(q)` is CHOMP's obstacle cost of the group at `q`.
pub class ObstacleField {
    pub let space: GroupSpace
    pub var clearance: float
    pub var sphere_link: list[int]
    pub var spheres: list[float]
    pub var kinds: list[int]
    pub var inverse_poses: list[float]
    pub var dims: list[float]
    var probe: RobotState

    pub fn init(self, space: GroupSpace, clearance: float = 0.2) {
        self.space = space
        self.clearance = clearance
        self.sphere_link = []
        self.spheres = []
        self.kinds = []
        self.inverse_poses = []
        self.dims = []
        self.probe = space.scene.current_state.copy()
        let env = space.scene.env
        let pad = env.padding
        for b in env.link_bodies {
            if b != null { self.add_link_body(b ?? (throw ValueError("body")), pad) }
        }
        for (name, b) in env.attached.items() {
            for (i, s) in b.shapes.enumerate() {
                let p = b.poses[i]
                let c = s.bound
                self.add_sphere(
                    b.link,
                    [
                        p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3],
                        p[4] * c[0] + p[5] * c[1] + p[6] * c[2] + p[7],
                        p[8] * c[0] + p[9] * c[1] + p[10] * c[2] + p[11],
                    ],
                    c[3] + pad
                )
            }
        }
        for (name, w) in env.world.items() {
            for (i, s) in w.shapes.enumerate() {
                self.add_object(s.kind, s.params, s.bound, w.poses[i])
            }
        }
    }

    fn add_sphere(self, link: int, c: list[float], r: float) -> void {
        self.sphere_link.push(link)
        for v in c { self.spheres.push(v) }
        self.spheres.push(r)
    }

    fn add_link_body(self, b: Body, pad: float) -> void {
        for (i, s) in b.shapes.enumerate() {
            let p = b.poses[i]
            var pts: list[list[float]] = []
            let raw = if s.kind == CONVEX {
                s.params.slice(1, 1 + 3 * int(s.params[0]))
            } elif s.kind == MESH {
                s.verts
            } else {
                []
            }
            if raw.is_empty() {
                let c = s.bound
                self.add_sphere(
                    b.link,
                    [
                        p[0] * c[0] + p[1] * c[1] + p[2] * c[2] + p[3],
                        p[4] * c[0] + p[5] * c[1] + p[6] * c[2] + p[7],
                        p[8] * c[0] + p[9] * c[1] + p[10] * c[2] + p[11],
                    ],
                    c[3] + pad
                )
                continue
            }
            for k in 0..raw.len() // 3 {
                let x = raw[3 * k]
                let y = raw[3 * k + 1]
                let z = raw[3 * k + 2]
                pts.push(
                    [
                        p[0] * x + p[1] * y + p[2] * z + p[3],
                        p[4] * x + p[5] * y + p[6] * z + p[7],
                        p[8] * x + p[9] * y + p[10] * z + p[11],
                    ]
                )
            }
            var lo = [1.0e300, 1.0e300, 1.0e300]
            var hi = [-1.0e300, -1.0e300, -1.0e300]
            for q in pts {
                for d in 0..3 {
                    lo[d] = min(lo[d], q[d])
                    hi[d] = max(hi[d], q[d])
                }
            }
            var axis = 0
            for d in 1..3 {
                if hi[d] - lo[d] > hi[axis] - lo[axis] { axis = d }
            }
            let length = hi[axis] - lo[axis]
            let count = max(1, min(6, int(ceil(length / 0.06))))
            var centers: list[list[float]] = []
            for c in 0..count {
                var ctr = [0, 1, 2].map(|d| (lo[d] + hi[d]) / 2.0)
                ctr[axis] = lo[axis] + length * (float(c) + 0.5) / float(count)
                centers.push(ctr)
            }
            var radii: list[float] = [0.0] * count
            for q in pts {
                var best = 0
                for c in 1..count {
                    if abs(q[axis] - centers[c][axis]) < abs(q[axis] - centers[best][axis]) {
                        best = c
                    }
                }
                let ctr = centers[best]
                let d = sqrt((q[0] - ctr[0]) ** 2 + (q[1] - ctr[1]) ** 2 + (q[2] - ctr[2]) ** 2)
                radii[best] = max(radii[best], d)
            }
            for c in 0..count { self.add_sphere(b.link, centers[c], radii[c] + pad) }
        }
    }

    fn add_object(
        self,
        kind: int,
        params: list[float],
        bound: list[float],
        pose: list[float]
    ) -> void {
        var p = pose
        if kind == BOX {
            self.kinds.push(2)
            self.dims = self.dims + [params[0], params[1], params[2]]
        } elif kind == CYLINDER {
            self.kinds.push(3)
            self.dims = self.dims + [params[0], params[1], 0.0]
        } elif kind == CAPSULE {
            self.kinds.push(5)
            self.dims = self.dims + [params[0], params[1], 0.0]
        } elif kind == SPHERE {
            self.kinds.push(1)
            self.dims = self.dims + [params[0], 0.0, 0.0]
        } elif kind == PLANE {
            return
        } else {
            self.kinds.push(1)
            self.dims = self.dims + [bound[3], 0.0, 0.0]
            let c = bound
            p = [
                1.0,
                0.0,
                0.0,
                pose[0] * c[0] + pose[1] * c[1] + pose[2] * c[2] + pose[3],
                0.0,
                1.0,
                0.0,
                pose[4] * c[0] + pose[5] * c[1] + pose[6] * c[2] + pose[7],
                0.0,
                0.0,
                1.0,
                pose[8] * c[0] + pose[9] * c[1] + pose[10] * c[2] + pose[11],
            ]
        }
        let inv = [
            p[0],
            p[4],
            p[8],
            -(p[0] * p[3] + p[4] * p[7] + p[8] * p[11]),
            p[1],
            p[5],
            p[9],
            -(p[1] * p[3] + p[5] * p[7] + p[9] * p[11]),
            p[2],
            p[6],
            p[10],
            -(p[2] * p[3] + p[6] * p[7] + p[10] * p[11]),
        ]
        for v in inv { self.inverse_poses.push(v) }
    }

    #: Obstacle cost of the group at joint values `q`.
    pub fn cost(self, q: list[float]) -> float {
        self.probe.set_group_positions(self.space.group, q)
        let links = self.probe.link_transforms()
        return _field_cost(
            links,
            self.sphere_link,
            self.spheres,
            self.sphere_link.len(),
            self.kinds,
            self.inverse_poses,
            self.dims,
            self.kinds.len(),
            self.clearance
        )
    }
}

fn _valid_path(
    space: GroupSpace,
    start: list[float],
    inner: list[list[float]],
    goal: list[float]
) -> bool {
    var prev = start
    for q in inner + [goal] {
        if not space.motion_valid(prev, q) { return false }
        prev = q
    }
    return true
}

#: CHOMP (Ratliff et al.) as MoveIt's chomp pipeline configures it: a quintic-spline start, then covariant
#: gradient steps on `smoothness_weight` times the acceleration cost plus `obstacle_weight` times the obstacle
#: cost, each step at most `joint_update_limit` per joint, until the path validates (plus a few more steps).
pub class CHOMP {
    pub let space: GroupSpace
    pub var points: int
    pub var max_iterations: int
    pub var after_free: int
    pub var smoothness_weight: float
    pub var obstacle_weight: float
    pub var learning_rate: float
    pub var joint_update_limit: float
    pub var clearance: float
    pub var iterations: int

    pub fn init(self, space: GroupSpace, points: int = 40) {
        self.space = space
        self.points = points
        self.max_iterations = 200
        self.after_free = 5
        self.smoothness_weight = 0.1
        self.obstacle_weight = 1.0
        self.learning_rate = 0.01
        self.joint_update_limit = 0.1
        self.clearance = 0.2
        self.iterations = 0
    }

    #: Optimize from `start` to `goal` within `timeout` seconds.
    pub fn solve(self, start: list[float], goal: list[float], timeout: float) -> PlanResult {
        let t0 = monotonic_ns()
        let sp = self.space
        let c0 = sp.checks
        let n = self.points
        let dim = sp.dim
        let field = ObstacleField(sp, self.clearance)
        let r = smoothness_metric(n)
        var rinv = _invert(r, n)
        var big = 0.0
        for v in rinv { big = max(big, abs(v)) }
        rinv = rinv.map(|v| v / big)
        var traj: list[list[float]] = []
        for i in 0..n {
            let t = float(i + 1) / float(n + 1)
            let s = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
            traj.push(sp.interpolate(start, goal, s))
        }
        var free_for = -1
        let h = 1e-4
        var it = 0
        while it < self.max_iterations and float(monotonic_ns() - t0) / 1e9 < timeout {
            it += 1
            var grad: list[list[float]] = []
            for i in 0..n {
                let q = traj[i]
                let c = field.cost(q)
                var g: list[float] = []
                for j in 0..dim {
                    var qh = q.slice(0, dim)
                    qh[j] += h
                    g.push(self.obstacle_weight * (field.cost(qh) - c) / h)
                }
                grad.push(g)
            }
            for j in 0..dim {
                var kq: list[float] = []
                for i in 0..n {
                    let prev = if i == 0 { start[j] } else { traj[i - 1][j] }
                    let next = if i == n - 1 { goal[j] } else { traj[i + 1][j] }
                    kq.push(prev - 2.0 * traj[i][j] + next)
                }
                for i in 0..n {
                    var sg = -2.0 * kq[i]
                    if i > 0 { sg += kq[i - 1] }
                    if i < n - 1 { sg += kq[i + 1] }
                    grad[i][j] += self.smoothness_weight * sg
                }
            }
            var step: list[list[float]] = []
            var largest = 0.0
            for i in 0..n {
                var row: list[float] = [0.0] * dim
                for k in 0..n {
                    let w = rinv[i * n + k]
                    for j in 0..dim { row[j] -= self.learning_rate * w * grad[k][j] }
                }
                for v in row { largest = max(largest, abs(v)) }
                step.push(row)
            }
            let scale = if largest > self.joint_update_limit {
                self.joint_update_limit / largest
            } else {
                1.0
            }
            for i in 0..n {
                for j in 0..dim {
                    traj[i][j] = max(sp.lower[j], min(sp.upper[j], traj[i][j] + scale * step[i][j]))
                }
            }
            if free_for >= 0 {
                free_for += 1
                if free_for >= self.after_free and _valid_path(sp, start, traj, goal) { break }
            } elif it % 5 == 0 and _valid_path(sp, start, traj, goal) {
                free_for = 0
                if self.after_free == 0 { break }
            }
        }
        self.iterations = it
        let elapsed = float(monotonic_ns() - t0) / 1e9
        if not _valid_path(sp, start, traj, goal) {
            return PlanResult(null, elapsed, sp.checks - c0)
        }
        return PlanResult([start] + traj + [goal], elapsed, sp.checks - c0)
    }
}

#: STOMP (Kalakrishnan et al.) as MoveIt's stomp pipeline configures it: `rollouts` noisy copies of the
#: trajectory per iteration, noise shaped by the inverse acceleration metric, per-timestep probabilities from the
#: exponentiated obstacle and control cost, and the smoothed probability-weighted update; stops once valid.
pub class STOMP {
    pub let space: GroupSpace
    pub var timesteps: int
    pub var iterations: int
    pub var rollouts: int
    pub var sensitivity: float
    pub var control_cost_weight: float
    pub var noise: float
    pub var used: int
    pub var rng: Random

    pub fn init(self, space: GroupSpace, seed: int = 1) {
        self.space = space
        self.timesteps = 60
        self.iterations = 40
        self.rollouts = 30
        self.sensitivity = 10.0
        self.control_cost_weight = 0.1
        self.noise = 0.2
        self.used = 0
        self.rng = Random()
        self.rng.reseed(seed)
    }

    #: Optimize from `start` to `goal` within `timeout` seconds.
    pub fn solve(self, start: list[float], goal: list[float], timeout: float) -> PlanResult {
        let t0 = monotonic_ns()
        let sp = self.space
        let c0 = sp.checks
        let n = self.timesteps - 2
        let dim = sp.dim
        let field = ObstacleField(sp, 0.05)
        let r = smoothness_metric(n)
        var rinv = _invert(r, n)
        var big = 0.0
        for v in rinv { big = max(big, abs(v)) }
        rinv = rinv.map(|v| v / big)
        let chol = _cholesky(rinv, n)
        var m: list[float] = [0.0] * (n * n)
        for col in 0..n {
            var cmax = 0.0
            for row in 0..n { cmax = max(cmax, abs(rinv[row * n + col])) }
            for row in 0..n { m[row * n + col] = rinv[row * n + col] / cmax / float(n) }
        }
        var traj: list[list[float]] = []
        for i in 0..n { traj.push(sp.interpolate(start, goal, float(i + 1) / float(n + 1))) }
        var it = 0
        var ok = _valid_path(sp, start, traj, goal)
        while not ok and it < self.iterations and float(monotonic_ns() - t0) / 1e9 < timeout {
            it += 1
            var eps: list[list[list[float]]] = []
            var costs: list[list[float]] = []
            for k in 0..self.rollouts {
                var e: list[list[float]] = []
                for i in 0..n { e.push([0.0] * dim) }
                for j in 0..dim {
                    var z: list[float] = []
                    for i in 0..n { z.push(self.rng.gauss(0.0, 1.0)) }
                    for i in 0..n {
                        var s = 0.0
                        for c in 0..i + 1 { s += chol[i * n + c] * z[c] }
                        e[i][j] = self.noise * s
                    }
                }
                var sc: list[float] = []
                for i in 0..n {
                    var q: list[float] = []
                    for j in 0..dim {
                        q.push(max(sp.lower[j], min(sp.upper[j], traj[i][j] + e[i][j])))
                    }
                    var ctrl = 0.0
                    for j in 0..dim { ctrl += e[i][j] * e[i][j] }
                    sc.push(field.cost(q) + self.control_cost_weight * 0.5 * ctrl)
                }
                eps.push(e)
                costs.push(sc)
            }
            var delta: list[list[float]] = []
            for i in 0..n {
                var lo = 1.0e300
                var hi = -1.0e300
                for k in 0..self.rollouts {
                    lo = min(lo, costs[k][i])
                    hi = max(hi, costs[k][i])
                }
                var ws: list[float] = []
                var total = 0.0
                for k in 0..self.rollouts {
                    let w = if hi - lo > 1e-12 {
                        exp(-self.sensitivity * (costs[k][i] - lo) / (hi - lo))
                    } else {
                        1.0
                    }
                    ws.push(w)
                    total += w
                }
                var d: list[float] = [0.0] * dim
                for k in 0..self.rollouts {
                    for j in 0..dim { d[j] += ws[k] / total * eps[k][i][j] }
                }
                delta.push(d)
            }
            for i in 0..n {
                for j in 0..dim {
                    var s = 0.0
                    for c in 0..n { s += m[i * n + c] * delta[c][j] }
                    traj[i][j] = max(sp.lower[j], min(sp.upper[j], traj[i][j] + float(n) * s))
                }
            }
            ok = _valid_path(sp, start, traj, goal)
        }
        self.used = it
        let elapsed = float(monotonic_ns() - t0) / 1e9
        if not ok { return PlanResult(null, elapsed, sp.checks - c0) }
        return PlanResult([start] + traj + [goal], elapsed, sp.checks - c0)
    }
}
