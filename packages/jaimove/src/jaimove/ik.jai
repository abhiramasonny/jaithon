#: Inverse kinematics of a group's chain: TRAC-IK's scheme, a joint-limited Newton-Raphson (KDL's
#: `ChainIkSolverPos_TL`) and a box-constrained sequential quadratic solve of the pose error, interleaved under
#: one time budget with random restarts within the limits. Modes as TRAC-IK: Speed returns the first solution,
#: Distance the one closest to the seed, Manip1 the most manipulable, found within the budget.
from std.math import sqrt
from std.random import Random
from std.time import monotonic_ns
from .model import RobotModel, JointModelGroup, ModelError
from .state import RobotState, pose_error
from .linalg import damped_step, solve_in_place

let _PI = 3.14159265358979323846

pub let SPEED = "Speed"
pub let DISTANCE = "Distance"
pub let MANIP1 = "Manip1"

#: An IK solver for `group` with tip link `tip` (default the group's tip).
pub class IKSolver {
    pub let model: RobotModel
    pub let group: JointModelGroup
    pub let tip: str
    pub var mode: str
    pub var timeout: float
    pub var epsilon: float
    pub var rng: Random
    pub var lo: list[float]
    pub var hi: list[float]
    pub var wraps: list[bool]
    pub var stats: dict[str, int]
    var state: RobotState
    var n: int
    var jac: list[float]
    var work: list[float]
    var dq: list[float]
    var free: list[int]

    pub fn init(
        self,
        model: RobotModel,
        group: JointModelGroup,
        tip: str = "",
        mode: str = SPEED,
        timeout: float = 0.005,
        epsilon: float = 1e-5,
        seed: int = 42
    ) {
        self.model = model
        self.group = group
        self.tip = if tip == "" { group.tip() } else { tip }
        self.mode = mode
        self.timeout = timeout
        self.epsilon = epsilon
        self.rng = Random()
        self.rng.reseed(seed)
        self.state = RobotState(model)
        self.n = group.variable_indices.len()
        self.lo = group.variable_indices.map(|v| model.variable_bounds[v].min_position)
        self.hi = group.variable_indices.map(|v| model.variable_bounds[v].max_position)
        self.wraps = group.variable_indices.map(|v| not model.variable_bounds[v].position_bounded)
        self.jac = [0.0] * (6 * self.n)
        self.work = [0.0] * 42
        self.dq = [0.0] * self.n
        self.free = [1] * self.n
        self.stats = {"kdl": 0, "sqp": 0, "restarts": 0}
    }

    #: Use `state`'s other variables (everything outside the group) when solving.
    pub fn set_reference_state(self, state: RobotState) -> void { self.state = state.copy() }

    fn error_at(self, q: list[float], target: list[float]) -> list[float] {
        self.state.set_group_positions(self.group, q)
        let links = self.state.link_transforms()
        return pose_error(links, 12 * self.model.link_index[self.tip], target, 0)
    }

    fn fill_jacobian(self, q: list[float]) -> void {
        self.state.set_group_positions(self.group, q)
        let j = self.state.jacobian(self.group, self.tip)
        for r in 0..6 {
            for c in 0..self.n { self.jac[r * self.n + c] = j[r][c] }
        }
    }

    fn done(self, e: list[float]) -> bool {
        for v in e {
            if v > self.epsilon or v < -self.epsilon { return false }
        }
        return true
    }

    fn norm(self, e: list[float]) -> float {
        var s = 0.0
        for v in e { s += v * v }
        return sqrt(s)
    }

    fn clamp(self, q: list[float]) -> list[float] {
        var out: list[float] = []
        for i in 0..self.n {
            var x = q[i]
            if self.wraps[i] {
                while x > _PI { x -= 2.0 * _PI }
                while x < -_PI { x += 2.0 * _PI }
            } else {
                x = max(self.lo[i], min(self.hi[i], x))
            }
            out.push(x)
        }
        return out
    }

    fn random_q(self) -> list[float] {
        var out: list[float] = []
        for i in 0..self.n { out.push(self.rng.float_range(self.lo[i], self.hi[i])) }
        return out
    }

    #: One joint-limited Newton-Raphson step from `q` towards `target`.
    fn kdl_step(self, q: list[float], e: list[float]) -> list[float] {
        self.fill_jacobian(q)
        for i in 0..self.n { self.free[i] = 1 }
        if not damped_step(self.jac, self.n, e, 1e-12, self.free, self.dq, self.work) {
            return self.random_q()
        }
        var next: list[float] = []
        for i in 0..self.n { next.push(q[i] + self.dq[i]) }
        return self.clamp(next)
    }

    #: One box-constrained damped Gauss-Newton (SQP) step with damping `mu`: variables pushed against a bound
    #: by the step are fixed there and the step is solved again on the rest.
    fn sqp_step(self, q: list[float], e: list[float], mu: float) -> list[float] {
        self.fill_jacobian(q)
        for i in 0..self.n { self.free[i] = 1 }
        var next = q
        for round in 0..self.n + 1 {
            if not damped_step(self.jac, self.n, e, mu, self.free, self.dq, self.work) { return q }
            var hit = false
            next = []
            for i in 0..self.n {
                var x = q[i] + self.dq[i]
                if not self.wraps[i] and self.free[i] != 0 and (x < self.lo[i] or x > self.hi[i]) {
                    self.free[i] = 0
                    hit = true
                }
                if not self.wraps[i] { x = max(self.lo[i], min(self.hi[i], x)) }
                next.push(x)
            }
            if not hit { break }
        }
        return self.clamp(next)
    }

    fn manipulability(self, q: list[float]) -> float {
        self.fill_jacobian(q)
        var a: list[float] = [0.0] * 36
        for r in 0..6 {
            for c in 0..6 {
                var s = 0.0
                for k in 0..self.n { s += self.jac[r * self.n + k] * self.jac[c * self.n + k] }
                a[r * 6 + c] = s
            }
        }
        var det = 1.0
        for col in 0..6 {
            var p = col
            for r in col + 1..6 {
                if abs(a[r * 6 + col]) > abs(a[p * 6 + col]) { p = r }
            }
            if abs(a[p * 6 + col]) < 1e-300 { return 0.0 }
            if p != col {
                for c in 0..6 {
                    let t = a[col * 6 + c]
                    a[col * 6 + c] = a[p * 6 + c]
                    a[p * 6 + c] = t
                }
                det = -det
            }
            det *= a[col * 6 + col]
            for r in col + 1..6 {
                let f = a[r * 6 + col] / a[col * 6 + col]
                for c in col..6 { a[r * 6 + c] -= f * a[col * 6 + c] }
            }
        }
        return sqrt(abs(det))
    }

    fn score(self, q: list[float], seed: list[float]) -> float {
        if self.mode == MANIP1 { return -self.manipulability(q) }
        var d = 0.0
        for i in 0..self.n {
            let x = q[i] - seed[i]
            d += x * x
        }
        return d
    }

    #: Joint values of the group putting `tip` at `target` (12-float pose in the model frame), starting from
    #: `seed`; null when nothing is found within the time budget.
    pub fn solve(self, target: list[float], seed: list[float]) -> list[float]? {
        let deadline = monotonic_ns() + int(self.timeout * 1e9)
        var qa = self.clamp(seed)
        var qb = qa
        var ea = self.error_at(qa, target)
        var eb = ea
        var best_a = self.norm(ea)
        var best_b = best_a
        var stall_a = 0
        var stall_b = 0
        var mu = 1e-3
        var found: list[float]? = null
        var found_score = 0.0
        var first = true
        while first or monotonic_ns() < deadline {
            first = false
            for (which, q, e) in [(0, qa, ea), (1, qb, eb)] {
                if self.done(e) {
                    if self.mode == SPEED { return q }
                    let s = self.score(q, seed)
                    if found == null or s < found_score {
                        found = q
                        found_score = s
                    }
                    if which == 0 {
                        qa = self.random_q()
                        ea = self.error_at(qa, target)
                        best_a = self.norm(ea)
                    } else {
                        qb = self.random_q()
                        eb = self.error_at(qb, target)
                        best_b = self.norm(eb)
                    }
                    self.stats["restarts"] += 1
                }
            }
            let na = self.kdl_step(qa, ea)
            let nea = self.error_at(na, target)
            self.stats["kdl"] += 1
            if self.norm(nea) < best_a * (1.0 - 1e-6) {
                best_a = self.norm(nea)
                stall_a = 0
            } else {
                stall_a += 1
            }
            qa = na
            ea = nea
            if stall_a > 3 {
                qa = self.random_q()
                ea = self.error_at(qa, target)
                best_a = self.norm(ea)
                stall_a = 0
                self.stats["restarts"] += 1
            }
            let nb = self.sqp_step(qb, eb, mu)
            let neb = self.error_at(nb, target)
            self.stats["sqp"] += 1
            if self.norm(neb) < self.norm(eb) {
                qb = nb
                eb = neb
                mu = max(mu * 0.3, 1e-9)
                if self.norm(eb) < best_b * (1.0 - 1e-6) {
                    best_b = self.norm(eb)
                    stall_b = 0
                } else {
                    stall_b += 1
                }
            } else {
                mu = mu * 10.0
                stall_b += 1
            }
            if stall_b > 8 or mu > 1e6 {
                qb = self.random_q()
                eb = self.error_at(qb, target)
                best_b = self.norm(eb)
                mu = 1e-3
                stall_b = 0
                self.stats["restarts"] += 1
            }
        }
        for (q, e) in [(qa, ea), (qb, eb)] {
            if self.done(e) {
                let s = self.score(q, seed)
                if found == null or s < found_score {
                    found = q
                    found_score = s
                }
            }
        }
        return found
    }
}
