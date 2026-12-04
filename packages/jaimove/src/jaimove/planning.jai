#: Sampling-based planning as MoveIt's OMPL interface does it: the group's joint space with MoveIt's L1 metric,
#: state validity from the planning scene, discrete motion checks at `longest_valid_segment_fraction` of the
#: space extent, RRTConnect and PRM*, OMPL's path simplifier and waypoint interpolation.
from std.math import sqrt, log, ceil, floor
from std.random import Random
from std.time import monotonic_ns
from .model import JointModelGroup
from .state import RobotState
from .planning_scene import PlanningScene

let _PI: float = 3.141592653589793
let _E: float = 2.718281828459045

@compile
fn _nearest(nodes: list[float], count: int, dim: int, q: list[float], wrap: list[int]) -> int {
    var best: int = -1
    var best_d: float = 1.0e300
    for i in 0..count {
        var d: float = 0.0
        let o: int = i * dim
        for k in 0..dim {
            var x: float = nodes[o + k] - q[k]
            if wrap[k] == 1 {
                while x > 3.141592653589793 { x -= 6.283185307179586 }
                while x < -3.141592653589793 { x += 6.283185307179586 }
            }
            if x < 0.0 { x = -x }
            d += x
            if d >= best_d { break }
        }
        if d < best_d {
            best_d = d
            best = i
        }
    }
    return best
}

#: The joint space of a group in a scene: bounds, MoveIt's distance, interpolation, sampling and validity.
pub class GroupSpace {
    pub let scene: PlanningScene
    pub let group: JointModelGroup
    pub let dim: int
    pub var lower: list[float]
    pub var upper: list[float]
    pub var wrap: list[int]
    pub var extent: float
    pub var longest_valid_segment: float
    pub var checks: int
    var probe: RobotState

    pub fn init(
        self,
        scene: PlanningScene,
        group: JointModelGroup,
        start: RobotState? = null,
        longest_valid_segment_fraction: float = 0.005
    ) {
        self.scene = scene
        self.group = group
        self.dim = group.variable_indices.len()
        self.lower = []
        self.upper = []
        self.wrap = []
        self.extent = 0.0
        for v in group.variable_indices {
            let b = scene.model.variable_bounds[v]
            let continuous = not b.position_bounded and
                b.min_position == -_PI and
                b.max_position == _PI
            self.lower.push(b.min_position)
            self.upper.push(b.max_position)
            self.wrap.push(if continuous { 1 } else { 0 })
            self.extent += if continuous { _PI } else { b.max_position - b.min_position }
        }
        self.longest_valid_segment = longest_valid_segment_fraction * self.extent
        self.checks = 0
        self.probe = (start ?? scene.current_state).copy()
    }

    #: MoveIt's distance (sum of absolute joint differences).
    pub fn distance(self, a: list[float], b: list[float]) -> float {
        var d = 0.0
        for k in 0..self.dim {
            var x = b[k] - a[k]
            if self.wrap[k] == 1 {
                while x > _PI { x -= 2.0 * _PI }
                while x < -_PI { x += 2.0 * _PI }
            }
            d += abs(x)
        }
        return d
    }

    #: The state `t` of the way from `a` to `b`.
    pub fn interpolate(self, a: list[float], b: list[float], t: float) -> list[float] {
        var out: list[float] = []
        for k in 0..self.dim {
            var x = b[k] - a[k]
            if self.wrap[k] == 1 {
                while x > _PI { x -= 2.0 * _PI }
                while x < -_PI { x += 2.0 * _PI }
                var y = a[k] + x * t
                while y > _PI { y -= 2.0 * _PI }
                while y < -_PI { y += 2.0 * _PI }
                out.push(y)
            } else {
                out.push(a[k] + x * t)
            }
        }
        return out
    }

    #: A uniform sample within the bounds.
    pub fn sample(self, rng: Random) -> list[float] {
        var out: list[float] = []
        for k in 0..self.dim { out.push(rng.uniform(self.lower[k], self.upper[k])) }
        return out
    }

    #: Whether `q` is within bounds and collision free.
    pub fn valid(self, q: list[float]) -> bool {
        for k in 0..self.dim {
            if self.wrap[k] == 0 and (q[k] < self.lower[k] or q[k] > self.upper[k]) { return false }
        }
        self.checks += 1
        self.probe.set_group_positions(self.group, q)
        return not self.scene.is_state_colliding(self.probe)
    }

    #: OMPL's DiscreteMotionValidator: `b` valid and every intermediate state at the valid-segment resolution
    #: valid, checked in bisection order. `a` is assumed valid.
    pub fn motion_valid(self, a: list[float], b: list[float]) -> bool {
        if not self.valid(b) { return false }
        let nd = int(ceil(self.distance(a, b) / self.longest_valid_segment))
        if nd < 2 { return true }
        var queue: list[(int, int)] = [(1, nd - 1)]
        var head = 0
        while head < queue.len() {
            let (lo, hi) = queue[head]
            head += 1
            let mid = (lo + hi) // 2
            if not self.valid(self.interpolate(a, b, float(mid) / float(nd))) { return false }
            if lo < mid { queue.push((lo, mid - 1)) }
            if mid < hi { queue.push((mid + 1, hi)) }
        }
        return true
    }

    #: Length of a path under the space's distance.
    pub fn path_length(self, path: list[list[float]]) -> float {
        var total = 0.0
        for i in 1..path.len() { total += self.distance(path[i - 1], path[i]) }
        return total
    }
}

class _Tree {
    pub var nodes: list[float]
    pub var parent: list[int]
    pub var count: int

    pub fn init(self) {
        self.nodes = []
        self.parent = []
        self.count = 0
    }

    pub fn add(self, q: list[float], parent: int) -> int {
        for v in q { self.nodes.push(v) }
        self.parent.push(parent)
        self.count += 1
        return self.count - 1
    }

    pub fn state(self, i: int, dim: int) -> list[float] {
        return self.nodes.slice(i * dim, i * dim + dim)
    }
}

#: A planner's answer: the path (joint vectors) or null, the time spent and the number of validity checks.
pub class PlanResult {
    pub var path: list[list[float]]?
    pub var time: float
    pub var checks: int

    pub fn init(self, path: list[list[float]]?, time: float, checks: int) {
        self.path = path
        self.time = time
        self.checks = checks
    }
}

let TRAPPED: int = 0
let ADVANCED: int = 1
let REACHED: int = 2

#: OMPL's RRTConnect: two trees grown toward random samples and greedily connected; `range` 0 means
#: 0.2 of the space extent, as OMPL sets it.
pub class RRTConnect {
    pub let space: GroupSpace
    pub var range: float
    pub var rng: Random

    pub fn init(self, space: GroupSpace, range: float = 0.0, seed: int = 1) {
        self.space = space
        self.range = if range > 0.0 { range } else { 0.2 * space.extent }
        self.rng = Random()
        self.rng.reseed(seed)
    }

    fn grow(self, tree: _Tree, from_start: bool, target: list[float]) -> (int, int) {
        let sp = self.space
        let near = _nearest(tree.nodes, tree.count, sp.dim, target, sp.wrap)
        let nq = tree.state(near, sp.dim)
        let d = sp.distance(nq, target)
        var q = target
        var reach = true
        if d > self.range {
            q = sp.interpolate(nq, target, self.range / d)
            reach = false
        }
        let ok = if from_start {
            sp.motion_valid(nq, q)
        } else {
            sp.valid(q) and sp.motion_valid(q, nq)
        }
        if not ok { return (TRAPPED, -1) }
        let idx = tree.add(q, near)
        return (if reach { REACHED } else { ADVANCED }, idx)
    }

    fn trace(self, tree: _Tree, i: int) -> list[list[float]] {
        var out: list[list[float]] = []
        var k = i
        while k >= 0 {
            out.push(tree.state(k, self.space.dim))
            k = tree.parent[k]
        }
        return out
    }

    #: Plan from `start` to `goal` within `timeout` seconds.
    pub fn solve(self, start: list[float], goal: list[float], timeout: float) -> PlanResult {
        let sp = self.space
        let t0 = monotonic_ns()
        let c0 = sp.checks
        let ta = _Tree()
        let tb = _Tree()
        ta.add(start, -1)
        tb.add(goal, -1)
        var start_tree = true
        if sp.distance(start, goal) < 1e-12 or sp.motion_valid(start, goal) {
            return PlanResult([start, goal], float(monotonic_ns() - t0) / 1e9, sp.checks - c0)
        }
        while float(monotonic_ns() - t0) / 1e9 < timeout {
            let tree = if start_tree { ta } else { tb }
            let other = if start_tree { tb } else { ta }
            let from_start = start_tree
            start_tree = not start_tree
            var target = sp.sample(self.rng)
            let (gs, added) = self.grow(tree, from_start, target)
            if gs == TRAPPED { continue }
            if gs != REACHED { target = tree.state(added, sp.dim) }
            var gsc = ADVANCED
            var last = -1
            while gsc == ADVANCED {
                let (r, i) = self.grow(other, not from_start, target)
                gsc = r
                last = i
            }
            if gsc == REACHED {
                let a = self.trace(tree, added)
                let b = self.trace(other, last)
                var path: list[list[float]] = []
                let sa = if from_start { a } else { b }
                let sb = if from_start { b } else { a }
                var k = sa.len() - 1
                while k >= 0 {
                    path.push(sa[k])
                    k -= 1
                }
                for (j, q) in sb.enumerate() {
                    if j > 0 { path.push(q) }
                }
                return PlanResult(path, float(monotonic_ns() - t0) / 1e9, sp.checks - c0)
            }
        }
        return PlanResult(null, float(monotonic_ns() - t0) / 1e9, sp.checks - c0)
    }
}

#: OMPL's PRM* (Karaman and Frazzoli): a roadmap grown by uniform samples, each joined to its k* nearest
#: neighbours (k* = e (1 + 1/d) log n), searched with A* until the time runs out, keeping the best path.
pub class PRMstar {
    pub let space: GroupSpace
    pub var rng: Random
    pub var nodes: list[float]
    pub var edges: list[list[int]]
    pub var costs: list[list[float]]
    pub var count: int

    pub fn init(self, space: GroupSpace, seed: int = 1) {
        self.space = space
        self.rng = Random()
        self.rng.reseed(seed)
        self.nodes = []
        self.edges = []
        self.costs = []
        self.count = 0
    }

    fn k_nearest(self, q: list[float], k: int) -> list[int] {
        let sp = self.space
        var ids: list[int] = []
        var ds: list[float] = []
        for i in 0..self.count {
            ids.push(i)
            ds.push(sp.distance(self.nodes.slice(i * sp.dim, i * sp.dim + sp.dim), q))
        }
        let order = ids.sort(key: |i| ds[i])
        return order.slice(0, min(k, order.len()))
    }

    fn add(self, q: list[float]) -> int {
        let sp = self.space
        let n = self.count + 1
        let k = int(ceil(_E * (1.0 + 1.0 / float(sp.dim)) * log(float(n))))
        let near = self.k_nearest(q, k)
        let me = self.count
        for v in q { self.nodes.push(v) }
        self.edges.push([])
        self.costs.push([])
        self.count += 1
        for j in near {
            let qj = self.nodes.slice(j * sp.dim, j * sp.dim + sp.dim)
            if sp.motion_valid(qj, q) {
                let c = sp.distance(qj, q)
                self.edges[me].push(j)
                self.costs[me].push(c)
                self.edges[j].push(me)
                self.costs[j].push(c)
            }
        }
        return me
    }

    fn search(self, s: int, g: int) -> list[int]? {
        let sp = self.space
        let gq = self.nodes.slice(g * sp.dim, g * sp.dim + sp.dim)
        var dist: list[float] = [1.0e300] * self.count
        var prev: list[int] = [-1] * self.count
        var closed: list[bool] = [false] * self.count
        var open: list[int] = [s]
        dist[s] = 0.0
        while not open.is_empty() {
            var bi = 0
            var bf = 1.0e300
            for (i, u) in open.enumerate() {
                let f = dist[u] + sp.distance(self.nodes.slice(u * sp.dim, u * sp.dim + sp.dim), gq)
                if f < bf {
                    bf = f
                    bi = i
                }
            }
            let u = open[bi]
            open[bi] = open[open.len() - 1]
            open.pop()
            if u == g {
                var path: list[int] = []
                var k = g
                while k >= 0 {
                    path.push(k)
                    k = prev[k]
                }
                return path.reverse()
            }
            if closed[u] { continue }
            closed[u] = true
            for (i, v) in self.edges[u].enumerate() {
                let nd = dist[u] + self.costs[u][i]
                if nd < dist[v] {
                    if dist[v] == 1.0e300 { open.push(v) }
                    dist[v] = nd
                    prev[v] = u
                }
            }
        }
        return null
    }

    #: Plan from `start` to `goal`, growing the roadmap for the whole `timeout` (as OMPL's PRM* does) and
    #: returning the shortest roadmap path found.
    pub fn solve(self, start: list[float], goal: list[float], timeout: float) -> PlanResult {
        let sp = self.space
        let t0 = monotonic_ns()
        let c0 = sp.checks
        let s = self.add(start)
        let g = self.add(goal)
        var best: list[int]? = null
        var checked = 0
        while float(monotonic_ns() - t0) / 1e9 < timeout {
            let q = sp.sample(self.rng)
            if sp.valid(q) { self.add(q) }
            if self.count - checked >= 10 {
                checked = self.count
                let p = self.search(s, g)
                if p != null { best = p }
            }
        }
        let p = self.search(s, g)
        if p != null { best = p }
        if best == null {
            return PlanResult(null, float(monotonic_ns() - t0) / 1e9, sp.checks - c0)
        }
        let ids = best ?? []
        return PlanResult(
            ids.map(|i| self.nodes.slice(i * sp.dim, i * sp.dim + sp.dim)),
            float(monotonic_ns() - t0) / 1e9,
            sp.checks - c0
        )
    }
}

#: OMPL's PathSimplifier: random vertex reduction, collapsing close vertices, shortcuts, and B-spline smoothing,
#: each step kept only when the path stays valid.
pub class PathSimplifier {
    pub let space: GroupSpace
    pub var rng: Random

    pub fn init(self, space: GroupSpace, seed: int = 7) {
        self.space = space
        self.rng = Random()
        self.rng.reseed(seed)
    }

    #: OMPL `reduceVertices`: try to connect random vertex pairs directly.
    pub fn reduce_vertices(
        self,
        path: list[list[float]],
        max_steps: int = 0,
        max_empty_steps: int = 0,
        range_ratio: float = 0.33
    ) -> (list[list[float]], bool) {
        var p = path
        if p.len() < 3 { return (p, false) }
        let steps = if max_steps == 0 { p.len() } else { max_steps }
        let empty = if max_empty_steps == 0 { p.len() } else { max_empty_steps }
        var n_empty = 0
        var result = false
        var i = 0
        while i < steps and n_empty < empty {
            i += 1
            let count = p.len()
            let max_n = count - 1
            let range = 1 + int(floor(0.5 + float(count) * range_ratio))
            let p1 = self.rng.int_range(0, max_n + 1)
            let p2 = self.rng.int_range(max(p1 - range, 0), min(max_n, p1 + range) + 1)
            if abs(p1 - p2) < 2 {
                n_empty += 1
                continue
            }
            let a = min(p1, p2)
            let b = max(p1, p2)
            if self.space.motion_valid(p[a], p[b]) {
                p = p.slice(0, a + 1) + p.slice(b, p.len())
                n_empty = 0
                result = true
            } else {
                n_empty += 1
            }
        }
        return (p, result)
    }

    #: OMPL `collapseCloseVertices`: connect vertex pairs that are close in the space.
    pub fn collapse_close_vertices(self, path: list[list[float]]) -> (list[list[float]], bool) {
        var p = path
        if p.len() < 3 { return (p, false) }
        var result = false
        var dists: list[float] = []
        var changed = true
        var steps = 0
        while changed and steps < p.len() {
            changed = false
            steps += 1
            var best_d = 1.0e300
            var bi = -1
            var bj = -1
            for i in 0..p.len() {
                for j in i + 2..p.len() {
                    let d = self.space.distance(p[i], p[j])
                    if d < best_d and
                        d < self.space.distance(p[i], p[i + 1]) + self.space.distance(p[j - 1], p[j]) {
                        best_d = d
                        bi = i
                        bj = j
                    }
                }
            }
            if bi >= 0 and self.space.motion_valid(p[bi], p[bj]) {
                p = p.slice(0, bi + 1) + p.slice(bj, p.len())
                changed = true
                result = true
            }
        }
        return (p, result)
    }

    #: OMPL `shortcutPath`: join random points on two segments when that shortens the path.
    pub fn shortcut(
        self,
        path: list[list[float]],
        max_steps: int = 0,
        max_empty_steps: int = 0,
        range_ratio: float = 0.33,
        snap_to_vertex: float = 0.005
    ) -> (list[list[float]], bool) {
        var p = path
        if p.len() < 3 { return (p, false) }
        let sp = self.space
        let steps = if max_steps == 0 { p.len() } else { max_steps }
        let empty = if max_empty_steps == 0 { p.len() } else { max_empty_steps }
        var result = false
        var n_empty = 0
        var i = 0
        while i < steps and n_empty < empty {
            i += 1
            var cum: list[float] = [0.0]
            for k in 1..p.len() { cum.push(cum[k - 1] + sp.distance(p[k - 1], p[k])) }
            let total = cum[cum.len() - 1]
            let threshold = total * snap_to_vertex
            let rd = range_ratio * total
            let t0 = self.rng.uniform(0.0, total)
            let t1 = self.rng.uniform(max(0.0, t0 - rd), min(t0 + rd, total))
            let ta = min(t0, t1)
            let tb = max(t0, t1)
            if tb - ta < threshold {
                n_empty += 1
                continue
            }
            var ia = 0
            while ia + 1 < cum.len() - 1 and cum[ia + 1] < ta { ia += 1 }
            var ib = ia
            while ib + 1 < cum.len() - 1 and cum[ib + 1] < tb { ib += 1 }
            if ia == ib {
                n_empty += 1
                continue
            }
            let la = cum[ia + 1] - cum[ia]
            let lb = cum[ib + 1] - cum[ib]
            let qa = if la > 0.0 {
                sp.interpolate(p[ia], p[ia + 1], (ta - cum[ia]) / la)
            } else {
                p[ia]
            }
            let qb = if lb > 0.0 {
                sp.interpolate(p[ib], p[ib + 1], (tb - cum[ib]) / lb)
            } else {
                p[ib]
            }
            let old = cum[ib + 1] - ta - (cum[ib + 1] - tb)
            if sp.distance(qa, qb) >= old - 1e-12 {
                n_empty += 1
                continue
            }
            if sp.motion_valid(qa, qb) {
                p = p.slice(0, ia + 1) + [qa, qb] + p.slice(ib + 1, p.len())
                result = true
                n_empty = 0
            } else {
                n_empty += 1
            }
        }
        return (p, result)
    }

    #: OMPL `smoothBSpline`: subdivide and pull vertices toward their neighbours' midpoints while valid.
    pub fn smooth_bspline(
        self,
        path: list[list[float]],
        max_steps: int = 3,
        min_change: float = 0.0
    ) -> list[list[float]] {
        var p = path
        if p.len() < 3 { return p }
        let sp = self.space
        for s in 0..max_steps {
            var q: list[list[float]] = [p[0]]
            for i in 1..p.len() {
                q.push(sp.interpolate(p[i - 1], p[i], 0.5))
                q.push(p[i])
            }
            p = q
            var u = 2
            while u < p.len() - 1 {
                if sp.distance(p[u - 1], p[u + 1]) > min_change {
                    let t1 = sp.interpolate(p[u - 1], p[u], 0.5)
                    let t2 = sp.interpolate(p[u], p[u + 1], 0.5)
                    let mid = sp.interpolate(t1, t2, 0.5)
                    if sp.motion_valid(p[u - 1], mid) and sp.motion_valid(mid, p[u + 1]) {
                        p[u] = mid
                    }
                }
                u += 2
            }
            var r: list[list[float]] = [p[0]]
            for i in 1..p.len() {
                if sp.distance(r[r.len() - 1], p[i]) > 1e-9 { r.push(p[i]) }
            }
            p = r
        }
        return p
    }

    #: OMPL `simplify`: vertex reduction, collapse, up to five rounds of reduction and shortcutting, then B-spline
    #: smoothing; stops when `timeout` seconds have passed.
    pub fn simplify(self, path: list[list[float]], timeout: float) -> list[list[float]] {
        let t0 = monotonic_ns()
        let left = || timeout - float(monotonic_ns() - t0) / 1e9
        var (p, more) = self.reduce_vertices(path)
        if left() > 0.0 {
            let (c, _) = self.collapse_close_vertices(p)
            p = c
        }
        var times = 0
        while more and left() > 0.0 and times < 5 {
            times += 1
            let (r, m) = self.reduce_vertices(p)
            p = r
            more = m
        }
        times = 0
        var again = true
        while again and left() > 0.0 and times < 5 {
            times += 1
            let (s, m) = self.shortcut(p)
            p = s
            again = m
        }
        if left() > 0.0 { p = self.smooth_bspline(p, 3, self.space.path_length(p) / 100.0) }
        return p
    }
}

#: MoveIt's `interpolateSolution`: resample `path` to max(round(length / max_segment), min_count) states, spread
#: over the segments by length as OMPL's `PathGeometric::interpolate(count)` does.
pub fn interpolate_path(
    space: GroupSpace,
    path: list[list[float]],
    max_segment: float = 0.0,
    min_count: int = 2
) -> list[list[float]] {
    if path.len() < 2 { return path }
    let seg = if max_segment > 0.0 { max_segment } else { space.extent / 100.0 }
    let length = space.path_length(path)
    let count = max(int(floor(0.5 + length / seg)), min_count)
    if count <= path.len() { return path }
    let n1 = path.len() - 1
    var lengths: list[float] = []
    for i in 0..n1 { lengths.push(space.distance(path[i], path[i + 1])) }
    var counts: list[int] = [0] * n1
    var added = 0
    for i in 0..n1 {
        let ns = if length > 0.0 {
            int(floor(0.5 + float(count - path.len()) * lengths[i] / length))
        } else {
            0
        }
        counts[i] = ns
        added += ns
    }
    var j = 0
    while added < count - path.len() {
        counts[j % n1] += 1
        added += 1
        j += 1
    }
    while added > count - path.len() {
        if counts[j % n1] > 0 {
            counts[j % n1] -= 1
            added -= 1
        }
        j += 1
    }
    var out: list[list[float]] = []
    for i in 0..n1 {
        out.push(path[i])
        let ns = counts[i]
        for k in 1..ns + 1 {
            out.push(space.interpolate(path[i], path[i + 1], float(k) / float(ns + 1)))
        }
    }
    out.push(path[n1])
    return out
}
