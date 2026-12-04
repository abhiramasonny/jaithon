#: nav2_theta_star_planner::ThetaStar: any-angle A* with line-of-sight parent resets. Node data lives in flat
#: arrays indexed by cell; the open list is a binary heap with libstdc++'s push_heap/pop_heap sequence so ties
#: break exactly as std::priority_queue does. Arithmetic keeps the arm64 fused multiply-adds of Nav2 1.3.14.
from std.math import sqrt
from ..util.fmath import fma
from ..core import PlannerCancelled

const INF_COST: float = 1.7976931348623157e308

@compile
fn k_heap_push(heap: list[int], f: list[float], n: int, v: int) -> void {
    var hole: int = n
    var parent: int = (hole - 1) // 2
    while hole > 0 and f[heap[parent]] > f[v] {
        heap[hole] = heap[parent]
        hole = parent
        parent = (hole - 1) // 2
    }
    heap[hole] = v
}

@compile
fn k_heap_pop(heap: list[int], f: list[float], n: int) -> int {
    let top: int = heap[0]
    let len: int = n - 1
    let value: int = heap[len]
    var hole: int = 0
    var child: int = 0
    while child < (len - 1) // 2 {
        child = 2 * (child + 1)
        if f[heap[child]] > f[heap[child - 1]] { child = child - 1 }
        heap[hole] = heap[child]
        hole = child
    }
    if len % 2 == 0 and child == (len - 2) // 2 {
        child = 2 * (child + 1)
        heap[hole] = heap[child - 1]
        hole = child - 1
    }
    var parent: int = (hole - 1) // 2
    while hole > 0 and f[heap[parent]] > f[value] {
        heap[hole] = heap[parent]
        hole = parent
        parent = (hole - 1) // 2
    }
    heap[hole] = value
    return top
}

#: Per-raw-cost tables: [0, 256) the scaled cost 26 + 0.9 * raw, [256, 512) the line of sight traversal cost to add
#: (-1 when unsafe), [512, 768) the neighbor traversal cost (-1 when unsafe by the raw test).
@compile
pub fn k_theta_tables(tbl: list[float], w_trav: float, allow_unknown: int) -> void {
    for raw in 0..256 {
        let c: float = fma(0.9, float(raw), 26.0)
        tbl[raw] = c
        var los: float = -1.0
        if raw == 255 and allow_unknown == 1 or c <= 252.0 {
            var u: float = c
            if raw == 255 { u = 253.0 }
            los = w_trav * u * u / 252.0 / 252.0
        }
        tbl[256 + raw] = los
        var nb: float = -1.0
        if raw == 255 and allow_unknown == 1 or raw <= 252 { nb = w_trav * c * c / 252.0 / 252.0 }
        tbl[512 + raw] = nb
    }
}

@compile
fn k_euc(w: float, d: float, g: float, pw2: int) -> float {
    if pw2 == 1 { return w * d + g }
    return fma(w, d, g)
}

#: Bresenham line of sight from (x0, y0) to (x1, y1); the traversal cost goes to acc[0]. 0 if blocked.
@compile
fn k_safe_cost(cm: list[int], tbl: list[float], i: int) -> float {
    return tbl[256 + cm[i]]
}

@compile
fn k_los(
    cm: list[int],
    tbl: list[float],
    nx: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    acc: list[float]
) -> int {
    var cost: float = 0.0
    var dy: int = y1 - y0
    if dy < 0 { dy = -dy }
    var dx: int = x1 - x0
    if dx < 0 { dx = -dx }
    var f: int = 0
    var sx: int = -1
    if x1 > x0 { sx = 1 }
    var sy: int = -1
    if y1 > y0 { sy = 1 }
    let ux: int = (sx - 1) // 2
    let uy: int = (sy - 1) // 2
    var cx: int = x0
    var cy: int = y0
    if dx >= dy {
        while cx != x1 {
            f += dy
            if f >= dx {
                let a: float = k_safe_cost(cm, tbl, (cy + uy) * nx + cx + ux)
                if a < 0.0 { return 0 }
                cost += a
                cy += sy
                f -= dx
            }
            if f != 0 {
                let a: float = k_safe_cost(cm, tbl, (cy + uy) * nx + cx + ux)
                if a < 0.0 { return 0 }
                cost += a
            }
            if dy == 0 {
                let a: float = k_safe_cost(cm, tbl, cy * nx + cx + ux)
                if a < 0.0 {
                    let b: float = k_safe_cost(cm, tbl, (cy - 1) * nx + cx + ux)
                    if b < 0.0 { return 0 }
                    cost += b
                } else {
                    cost += a
                }
            }
            cx += sx
        }
    } else {
        while cy != y1 {
            f = f + dx
            if f >= dy {
                let a: float = k_safe_cost(cm, tbl, (cy + uy) * nx + cx + ux)
                if a < 0.0 { return 0 }
                cost += a
                cx += sx
                f -= dy
            }
            if f != 0 {
                let a: float = k_safe_cost(cm, tbl, (cy + uy) * nx + cx + ux)
                if a < 0.0 { return 0 }
                cost += a
            }
            if dx == 0 {
                let a: float = k_safe_cost(cm, tbl, (cy + uy) * nx + cx)
                if a < 0.0 {
                    let b: float = k_safe_cost(cm, tbl, (cy + uy) * nx + cx - 1)
                    if b < 0.0 { return 0 }
                    cost += b
                } else {
                    cost += a
                }
            }
            cy += sy
        }
    }
    acc[0] = cost
    return 1
}

@compile
fn k_dist(ax: int, ay: int, bx: int, by: int) -> float {
    let dx: int = ax - bx
    let dy: int = ay - by
    return sqrt(float(dx * dx + dy * dy))
}

@compile
fn k_mvx(i: int) -> int {
    if i == 2 or i == 4 or i == 6 { return 1 }
    if i == 3 or i == 5 or i == 7 { return -1 }
    return 0
}

@compile
fn k_mvy(i: int) -> int {
    if i == 0 or i == 5 or i == 6 { return 1 }
    if i == 1 or i == 4 or i == 7 { return -1 }
    return 0
}

#: generatePath's search loop. `st` = [heap_len, nodes_opened, touched_n, pending_cell]; `params` = [w_trav,
#: w_euc, w_heur]; `ints` = [nx, ny, src_x, src_y, dst_x, dst_y, corners, allow_unknown, interval, euc_weight_is_power_of_two].
#: Returns 1 when the goal was popped, 0 when the open list emptied, 2 to ask for a cancel check.
@compile
pub fn k_theta_star(
    cm: list[int],
    g: list[float],
    h: list[float],
    f: list[float],
    parent: list[int],
    inq: list[int],
    heap: list[int],
    touched: list[int],
    st: list[int],
    params: list[float],
    ints: list[int],
    acc: list[float],
    tbl: list[float]
) -> int {
    let nx: int = ints[0]
    let ny: int = ints[1]
    let dst_x: int = ints[4]
    let dst_y: int = ints[5]
    let corners: int = ints[6]
    let allow_unknown: int = ints[7]
    let interval: int = ints[8]
    let pw2: int = ints[9]
    let w_euc: float = params[1]
    let w_heur: float = params[2]
    let dst: int = dst_y * nx + dst_x
    var resumed: int = st[3]
    while st[0] > 0 or resumed >= 0 {
        var cur: int = 0
        if resumed >= 0 {
            cur = resumed
            resumed = -1
            st[3] = -1
        } else {
            cur = k_heap_pop(heap, f, st[0])
            st[0] -= 1
            st[1] += 1
            if st[1] % interval == 0 {
                st[3] = cur
                return 2
            }
        }
        if cur == dst { return 1 }
        let cx: int = cur % nx
        let cy: int = cur // nx
        inq[cur] = 0
        let mp: int = parent[parent[cur]]
        let mpx: int = mp % nx
        let mpy: int = mp // nx
        if k_los(cm, tbl, nx, cx, cy, mpx, mpy, acc) == 1 {
            let gc: float = k_euc(w_euc, k_dist(cx, cy, mpx, mpy), g[mp], pw2) + acc[0]
            if gc < g[cur] {
                parent[cur] = mp
                g[cur] = gc
                f[cur] = gc + h[cur]
            }
        }
        for i in 0..corners {
            let mx: int = cx + k_mvx(i)
            let my: int = cy + k_mvy(i)
            if mx < 0 or mx >= nx or my < 0 or my >= ny { continue }
            let m: int = my * nx + mx
            let trav: float = tbl[512 + cm[m]]
            if trav < 0.0 { continue }
            let gcost: float = k_euc(w_euc, k_dist(cx, cy, mx, my), g[cur], pw2) + trav
            if f[m] == INF_COST and g[m] == INF_COST and h[m] == INF_COST {
                touched[st[2]] = m
                st[2] += 1
            }
            let hcost: float = w_heur * k_dist(mx, my, dst_x, dst_y)
            let cal: float = gcost + hcost
            if f[m] > cal {
                g[m] = gcost
                h[m] = hcost
                f[m] = cal
                parent[m] = cur
                if inq[m] == 0 {
                    inq[m] = 1
                    k_heap_push(heap, f, st[0], m)
                    st[0] += 1
                }
            }
        }
    }
    return 0
}

#: Seed the source node: g = traversal cost, h = heuristic, its own parent, queued.
@compile
pub fn k_theta_seed(
    cm: list[int],
    g: list[float],
    h: list[float],
    f: list[float],
    parent: list[int],
    inq: list[int],
    heap: list[int],
    touched: list[int],
    st: list[int],
    params: list[float],
    ints: list[int],
    tbl: list[float]
) -> void {
    let nx: int = ints[0]
    let s: int = ints[3] * nx + ints[2]
    let c: float = tbl[cm[s]]
    let gc: float = params[0] * c * c / 252.0 / 252.0
    let hc: float = params[2] * k_dist(ints[2], ints[3], ints[4], ints[5])
    g[s] = gc
    h[s] = hc
    f[s] = gc + hc
    parent[s] = s
    inq[s] = 1
    heap[0] = s
    touched[0] = s
    st[0] = 1
    st[1] = 0
    st[2] = 1
    st[3] = -1
}

#: Reset the nodes the last search touched.
@compile
pub fn k_theta_reset(
    g: list[float],
    h: list[float],
    f: list[float],
    parent: list[int],
    inq: list[int],
    touched: list[int],
    n: int
) -> void {
    for i in 0..n {
        let c: int = touched[i]
        g[c] = 1.7976931348623157e308
        h[c] = 1.7976931348623157e308
        f[c] = 1.7976931348623157e308
        parent[c] = -1
        inq[c] = 0
    }
}

#: backtrace: the parent chain from the goal, goal first, written to `out` (the goal appears twice, as in Nav2);
#: returns its length.
@compile
pub fn k_theta_chain(parent: list[int], dst: int, out: list[int]) -> int {
    var n: int = 0
    var cur: int = dst
    while true {
        out[n] = cur
        n += 1
        if n > 1 { cur = parent[cur] }
        if parent[cur] == cur { break }
    }
    out[n] = cur
    return n + 1
}

fn _power_of_two(w: float) -> int {
    if w <= 0.0 { return 0 }
    var x = w
    while x >= 2.0 { x = x / 2.0 }
    while x < 1.0 { x = x * 2.0 }
    return if x == 1.0 { 1 } else { 0 }
}

pub class ThetaStar {
    pub var nx: int
    pub var ny: int
    pub var g: list[float]
    pub var h: list[float]
    pub var f: list[float]
    pub var parent: list[int]
    pub var inq: list[int]
    pub var heap: list[int]
    pub var touched: list[int]
    pub var chain: list[int]
    pub var st: list[int]
    pub var acc: list[float]
    pub var tbl: list[float]
    pub var costmap: any
    pub var w_traversal_cost: float
    pub var w_euc_cost: float
    pub var w_heuristic_cost: float
    pub var how_many_corners: int
    pub var allow_unknown: bool
    pub var terminal_checking_interval: int
    pub var src: list[int]
    pub var dst: list[int]
    pub var nodes_opened: int
    var _dirty: int

    pub fn init(self) {
        self.nx = 0
        self.ny = 0
        self.g = []
        self.h = []
        self.f = []
        self.parent = []
        self.inq = []
        self.heap = []
        self.touched = []
        self.chain = []
        self.st = [0, 0, 0, -1]
        self.acc = [0.0]
        self.tbl = __prim__.list_filled(768, 0.0)
        self.costmap = null
        self.w_traversal_cost = 1.0
        self.w_euc_cost = 2.0
        self.w_heuristic_cost = 1.0
        self.how_many_corners = 8
        self.allow_unknown = true
        self.terminal_checking_interval = 5000
        self.src = [0, 0]
        self.dst = [0, 0]
        self.nodes_opened = 0
        self._dirty = 0
    }

    fn _size(self) -> void {
        let c = self.costmap
        if c.size_x == self.nx and c.size_y == self.ny and self.g.len() == c.size_x * c.size_y {
            return
        }
        self.nx = c.size_x
        self.ny = c.size_y
        let n = self.nx * self.ny
        self.g = __prim__.list_filled(n, INF_COST)
        self.h = __prim__.list_filled(n, INF_COST)
        self.f = __prim__.list_filled(n, INF_COST)
        self.parent = __prim__.list_filled(n, -1)
        self.inq = __prim__.list_filled(n, 0)
        self.heap = __prim__.list_filled(n * 8 + 8, 0)
        self.touched = __prim__.list_filled(n + 1, 0)
        self.chain = __prim__.list_filled(n + 2, 0)
        self._dirty = 0
    }

    pub fn is_safe_raw(self, cx: int, cy: int) -> bool {
        let v = self.costmap.get_cost(cx, cy)
        return v == 255 and self.allow_unknown or v <= 252
    }

    pub fn set_start_and_goal(self, sx: int, sy: int, dx: int, dy: int) -> void {
        self.src = [sx, sy]
        self.dst = [dx, dy]
    }

    pub fn is_unsafe_to_plan(self) -> bool {
        return not self.is_safe_raw(self.src[0], self.src[1]) or
            not self.is_safe_raw(self.dst[0], self.dst[1])
    }

    pub fn clear_start(self) -> void { self.costmap.set_cost(self.src[0], self.src[1], 0) }

    #: generatePath: the cells of the path from start to goal (goal repeated once at the end), or null if none.
    #: `cancel` is polled every terminal_checking_interval opened nodes and may throw.
    pub fn generate_path(self, cancel: any) -> list[int]? {
        self._size()
        k_theta_reset(self.g, self.h, self.f, self.parent, self.inq, self.touched, self._dirty)
        let params = [self.w_traversal_cost, self.w_euc_cost, self.w_heuristic_cost]
        let interval = if self.terminal_checking_interval > 0 {
            self.terminal_checking_interval
        } else {
            1 << 62
        }
        let pw2 = _power_of_two(self.w_euc_cost)
        let ints = [self.nx, self.ny, self.src[0], self.src[1], self.dst[0], self.dst[1], self.how_many_corners, if self.allow_unknown {
            1
        } else {
            0
        }, interval, pw2]
        k_theta_tables(self.tbl, self.w_traversal_cost, if self.allow_unknown { 1 } else { 0 })
        let cm = self.costmap.costmap
        k_theta_seed(
            cm,
            self.g,
            self.h,
            self.f,
            self.parent,
            self.inq,
            self.heap,
            self.touched,
            self.st,
            params,
            ints,
            self.tbl
        )
        var r = 2
        while r == 2 {
            r = k_theta_star(
                cm,
                self.g,
                self.h,
                self.f,
                self.parent,
                self.inq,
                self.heap,
                self.touched,
                self.st,
                params,
                ints,
                self.acc,
                self.tbl
            )
            self.nodes_opened = self.st[1]
            if r == 2 and cancel is not null and cancel() {
                self._dirty = self.st[2]
                self.st[3] = -1
                throw PlannerCancelled("Planner was canceled")
            }
        }
        self._dirty = self.st[2]
        if r == 0 { return null }
        let n = k_theta_chain(self.parent, self.dst[1] * self.nx + self.dst[0], self.chain)
        var out: list[int] = []
        var i = n - 1
        while i >= 0 {
            out.push(self.chain[i])
            i -= 1
        }
        return out
    }
}
