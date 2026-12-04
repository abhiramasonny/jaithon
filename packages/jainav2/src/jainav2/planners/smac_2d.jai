#: nav2_smac_planner AStarAlgorithm<Node2D> and Node2D: 8-connected A* over the costmap with float32 costs. Node data
#: lives in flat arrays indexed by cell; the open list is a binary heap with libstdc++'s push_heap/pop_heap sequence
#: (entries ordered by float32 cost only) so equal-cost ties resolve exactly as in std::priority_queue.
from std.math import sqrt
from std.time import monotonic_ns
from ..core import PlannerCancelled

const FLT_MAX: float = 3.4028234663852886e38

@compile
fn k_f32(x: float) -> float {
    return __prim__.f32_round(x)
}

@compile
fn k_hpush(hk: list[float], hv: list[int], n: int, key: float, v: int) -> void {
    var hole: int = n
    var parent: int = (hole - 1) // 2
    while hole > 0 and hk[parent] > key {
        hk[hole] = hk[parent]
        hv[hole] = hv[parent]
        hole = parent
        parent = (hole - 1) // 2
    }
    hk[hole] = key
    hv[hole] = v
}

#: Pops the top entry of an n-entry heap and returns its node.
@compile
fn k_hpop(hk: list[float], hv: list[int], n: int) -> int {
    let top: int = hv[0]
    let len: int = n - 1
    let vkey: float = hk[len]
    let vval: int = hv[len]
    var hole: int = 0
    var child: int = 0
    while child < (len - 1) // 2 {
        child = 2 * (child + 1)
        if hk[child] > hk[child - 1] { child = child - 1 }
        hk[hole] = hk[child]
        hv[hole] = hv[child]
        hole = child
    }
    if len % 2 == 0 and child == (len - 2) // 2 {
        child = 2 * (child + 1)
        hk[hole] = hk[child - 1]
        hv[hole] = hv[child - 1]
        hole = child - 1
    }
    var parent: int = (hole - 1) // 2
    while hole > 0 and hk[parent] > vkey {
        hk[hole] = hk[parent]
        hv[hole] = hv[parent]
        hole = parent
        parent = (hole - 1) // 2
    }
    hk[hole] = vkey
    hv[hole] = vval
    return top
}

@compile
fn k_off(i: int, nx: int) -> int {
    if i == 0 { return -1 }
    if i == 1 { return 1 }
    if i == 2 { return -nx }
    if i == 3 { return nx }
    if i == 4 { return -nx - 1 }
    if i == 5 { return -nx + 1 }
    if i == 6 { return nx - 1 }
    return nx + 1
}

#: Node2D::getTraversalCost for a move of (dx, dy) cells into a cell of cost `cell`.
@compile
fn k_trav(cell: float, mult: float, diagonal: int) -> float {
    let norm: float = k_f32(cell / 252.0)
    let m: float = k_f32(mult * norm)
    let v: float = 1.0 + m
    if diagonal == 1 { return k_f32(1.4142135381698608 * v) }
    return k_f32(v)
}

#: Node2D::getHeuristicCost from cell (x, y) to the continuous goal (gx, gy).
@compile
fn k_heur(x: int, y: int, gx: float, gy: float) -> float {
    let dx: float = k_f32(gx - float(x))
    let dy: float = k_f32(gy - float(y))
    return k_f32(sqrt(k_f32(k_f32(dx * dx) + k_f32(dy * dy))))
}

#: Seed the start node (cost 0, queued with key 0) and mark start and goal as touched.
@compile
pub fn k_smac2d_seed(
    acc: list[float],
    hk: list[float],
    hv: list[int],
    touched: list[int],
    st: list[int],
    start: int,
    goal: int
) -> void {
    acc[start] = 0.0
    hk[0] = 0.0
    hv[0] = start
    touched[0] = start
    touched[1] = goal
    st[0] = 1
    st[1] = 0
    st[2] = 0
    st[3] = 0
    st[4] = -1
    st[5] = 2
}

#: Whether the goal cell is free (Node2D::isNodeValid on the goal); caches its cost like the node does.
@compile
pub fn k_smac2d_goal_valid(
    cm: list[int],
    cc: list[float],
    flags: list[int],
    goal: int,
    allow_unknown: int
) -> int {
    let c: int = cm[goal]
    cc[goal] = float(c)
    var coll: int = 0
    if c >= 253 and not (c == 255 and allow_unknown == 1) { coll = 1 }
    flags[goal] = flags[goal] % 2 + 2 * coll
    return 1 - coll
}

#: The search loop. `st` = [heap_n, iterations, approach_iterations, best_node, last_check, touched_n]; `fs` =
#: [best_h, tolerance, goal_x, goal_y, cost_multiplier]; `ints` = [nx, ny, goal, max_iterations,
#: max_on_approach, interval, allow_unknown, heap_cap]. flags: bit 0 visited, bit 1 in collision.
#: Returns 1 goal visited, 3 approach limit reached, 5 search exhausted, 2 needs a cancel/time check, 4 heap full.
@compile
pub fn k_smac2d(
    cm: list[int],
    cc: list[float],
    acc: list[float],
    parent: list[int],
    flags: list[int],
    hk: list[float],
    hv: list[int],
    touched: list[int],
    st: list[int],
    fs: list[float],
    ints: list[int]
) -> int {
    let nx: int = ints[0]
    let ny: int = ints[1]
    let n: int = nx * ny
    let goal: int = ints[2]
    let max_it: int = ints[3]
    let max_app: int = ints[4]
    let interval: int = ints[5]
    let allow_unknown: int = ints[6]
    let cap: int = ints[7]
    let tol: float = fs[1]
    let gx: float = fs[2]
    let gy: float = fs[3]
    let mult: float = fs[4]
    while st[1] < max_it and st[0] > 0 {
        if st[1] % interval == 0 and st[4] != st[1] {
            st[4] = st[1]
            return 2
        }
        if st[0] + 8 > cap { return 4 }
        let cur: int = k_hpop(hk, hv, st[0])
        st[0] -= 1
        if flags[cur] % 2 == 1 { continue }
        st[1] += 1
        flags[cur] = flags[cur] + 1
        if cur == goal { return 1 }
        if fs[0] < tol {
            st[2] += 1
            if st[2] >= max_app { return 3 }
        }
        let cx: int = cur % nx
        let cy: int = cur // nx
        for i in 0..8 {
            let idx: int = cur + k_off(i, nx)
            if idx < 0 or idx >= n { continue }
            let ix: int = idx % nx
            let iy: int = idx // nx
            var ddx: int = cx - ix
            if ddx < 0 { ddx = -ddx }
            var ddy: int = cy - iy
            if ddy < 0 { ddy = -ddy }
            if ddx > 1 or ddy > 1 { continue }
            if cc[idx] < 0.0 {
                let c: int = cm[idx]
                cc[idx] = float(c)
                if c >= 253 and not (c == 255 and allow_unknown == 1) {
                    flags[idx] = flags[idx] + 2
                }
                touched[st[5]] = idx
                st[5] += 1
            }
            if flags[idx] >= 2 or flags[idx] % 2 == 1 { continue }
            var diag: int = 0
            if ddx + ddy == 2 { diag = 1 }
            let g: float = k_f32(acc[cur] + k_trav(cc[idx], mult, diag))
            if g < acc[idx] {
                acc[idx] = g
                parent[idx] = cur
                let h: float = k_heur(ix, iy, gx, gy)
                if h < fs[0] {
                    fs[0] = h
                    st[3] = idx
                }
                k_hpush(hk, hv, st[0], k_f32(g + h), idx)
                st[0] += 1
            }
        }
    }
    return 5
}

#: Reset the touched nodes.
@compile
pub fn k_smac2d_reset(
    cc: list[float],
    acc: list[float],
    parent: list[int],
    flags: list[int],
    touched: list[int],
    n: int
) -> void {
    for i in 0..n {
        let c: int = touched[i]
        cc[c] = -1.0
        acc[c] = 3.4028234663852886e38
        parent[c] = -1
        flags[c] = 0
    }
}

#: Node2D::backtracePath: cells from `node` back to the start, or 0 when the node has no parent.
@compile
pub fn k_smac2d_backtrace(parent: list[int], node: int, out: list[int]) -> int {
    if parent[node] == -1 { return 0 }
    var n: int = 0
    var cur: int = node
    while parent[cur] != -1 {
        out[n] = cur
        n += 1
        cur = parent[cur]
    }
    out[n] = cur
    return n + 1
}

fn _round_f32(x: float) -> float { return __prim__.f32_round(x) }

#: AStarAlgorithm<Node2D>: the host side around the kernels (graph reuse, cancel and time checks).
pub class AStar2D {
    pub var cost_penalty: float
    pub var allow_unknown: bool
    pub var max_iterations: int
    pub var max_on_approach: int
    pub var interval: int
    pub var max_planning_time: float
    pub var costmap: any
    pub var nx: int
    pub var ny: int
    pub var start: int
    pub var goal: int
    pub var goal_x: float
    pub var goal_y: float
    pub var cc: list[float]
    pub var acc: list[float]
    pub var parent: list[int]
    pub var flags: list[int]
    pub var hk: list[float]
    pub var hv: list[int]
    pub var touched: list[int]
    pub var out: list[int]
    pub var st: list[int]
    pub var fs: list[float]
    pub var iterations: int
    var _dirty: int

    pub fn init(self, cost_penalty: float) {
        self.cost_penalty = _round_f32(cost_penalty)
        self.allow_unknown = true
        self.max_iterations = 1000000
        self.max_on_approach = 1000
        self.interval = 5000
        self.max_planning_time = 2.0
        self.costmap = null
        self.nx = 0
        self.ny = 0
        self.start = 0
        self.goal = 0
        self.goal_x = 0.0
        self.goal_y = 0.0
        self.cc = []
        self.acc = []
        self.parent = []
        self.flags = []
        self.hk = []
        self.hv = []
        self.touched = []
        self.out = []
        self.st = [0, 0, 0, 0, -1, 0]
        self.fs = [FLT_MAX, 0.0, 0.0, 0.0, 0.0]
        self.iterations = 0
        self._dirty = 0
    }

    pub fn initialize(
        self,
        allow_unknown: bool,
        max_iterations: int,
        max_on_approach: int,
        interval: int,
        max_planning_time: float
    ) -> void {
        self.allow_unknown = allow_unknown
        self.max_iterations = max_iterations
        self.max_on_approach = max_on_approach
        self.interval = interval
        self.max_planning_time = max_planning_time
    }

    #: setCollisionChecker: bind a costmap, size the node arrays and drop the previous graph.
    pub fn set_costmap(self, costmap: any) -> void {
        self.costmap = costmap
        k_smac2d_reset(self.cc, self.acc, self.parent, self.flags, self.touched, self._dirty)
        self._dirty = 0
        if costmap.size_x == self.nx and
            costmap.size_y == self.ny and
            self.cc.len() == self.nx * self.ny {
            return
        }
        self.nx = costmap.size_x
        self.ny = costmap.size_y
        let n = self.nx * self.ny
        self.cc = __prim__.list_filled(n, -1.0)
        self.acc = __prim__.list_filled(n, FLT_MAX)
        self.parent = __prim__.list_filled(n, -1)
        self.flags = __prim__.list_filled(n, 0)
        self.touched = __prim__.list_filled(n + 4, 0)
        self.out = __prim__.list_filled(n + 2, 0)
        self.hk = __prim__.list_filled(4096, 0.0)
        self.hv = __prim__.list_filled(4096, 0)
    }

    pub fn set_start(self, mx: float, my: float) -> void {
        self.start = int(my) * self.nx + int(mx)
    }

    pub fn set_goal(self, mx: float, my: float) -> void {
        self.goal = int(my) * self.nx + int(mx)
        self.goal_x = mx
        self.goal_y = my
    }

    #: createPath: the cells from the goal (or the closest node within tolerance) back to the start, or null.
    #: Throws GoalOccupied when the tolerance is tiny and the goal cell is lethal; `cancel` may throw.
    pub fn create_path(self, tolerance: float, cancel: any, on_goal_occupied: any) -> list[int]? {
        let t0 = monotonic_ns()
        let tol = _round_f32(tolerance)
        if tol < 0.001 {
            if k_smac2d_goal_valid(self.costmap.costmap, self.cc, self.flags, self.goal, if self.allow_unknown {
                1
            } else {
                0
            }) == 0 {
                on_goal_occupied()
            }
        }
        k_smac2d_seed(self.acc, self.hk, self.hv, self.touched, self.st, self.start, self.goal)
        self.fs[0] = FLT_MAX
        self.fs[1] = tol
        self.fs[2] = self.goal_x
        self.fs[3] = self.goal_y
        self.fs[4] = self.cost_penalty
        self.st[3] = 0
        let interval = if self.interval > 0 { self.interval } else { 1 << 62 }
        var r = 2
        while true {
            let ints = [self.nx, self.ny, self.goal, self.max_iterations, self.max_on_approach, interval, if self.allow_unknown {
                1
            } else {
                0
            }, self.hk.len()]
            r = k_smac2d(
                self.costmap.costmap,
                self.cc,
                self.acc,
                self.parent,
                self.flags,
                self.hk,
                self.hv,
                self.touched,
                self.st,
                self.fs,
                ints
            )
            self.iterations = self.st[1]
            self._dirty = self.st[5]
            if r == 4 {
                let grow = self.hk.len()
                for _i in 0..grow {
                    self.hk.push(0.0)
                    self.hv.push(0)
                }
                continue
            }
            if r != 2 { break }
            if cancel is not null and cancel() { throw PlannerCancelled("Planner was cancelled") }
            if float(monotonic_ns() - t0) / 1e9 >= self.max_planning_time { return null }
        }
        var node = self.goal
        if r == 3 { node = self.st[3] }
        if r == 5 {
            if self.fs[0] < tol { node = self.st[3] } else { return null }
        }
        let n = k_smac2d_backtrace(self.parent, node, self.out)
        if n == 0 { return null }
        var cells: list[int] = []
        for i in 0..n { cells.push(self.out[i]) }
        return cells
    }
}
