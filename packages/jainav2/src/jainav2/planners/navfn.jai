#: nav2_navfn_planner::NavFn: the wavefront (Dijkstra or A*) potential over the costmap and gradient descent path
#: extraction. Arithmetic follows the arm64 build of Nav2 1.3.14 operation by operation: float32 storage, the
#: quadratic in double with one fused multiply-add, and fused single-precision updates.
from std.math import floor
from ..util.fmath import fma, hypot

pub let COST_UNKNOWN_ROS: int = 255
pub let COST_OBS: int = 254
pub let COST_OBS_ROS: int = 253
pub let COST_NEUTRAL: int = 50
pub let POT_HIGH: float = 1.0e10
pub let PRIORITYBUFSIZE: int = 10000
const INVSQRT2: float = 0.707106781

#: costarr from Costmap2D costs (isROS mode): fma(v, 0.8, 50) truncated, lethal/inscribed as obstacles.
@compile
pub fn k_set_costmap(cmap: list[int], costarr: list[int], n: int, allow_unknown: int) -> void {
    for i in 0..n {
        var c: int = 254
        let v: int = cmap[i]
        if v < 253 {
            var w: int = int(fma(float(v), 0.8, 50.0))
            if w >= 254 { w = 253 }
            c = w
        } elif v == 255 and allow_unknown == 1 {
            c = 253
        }
        costarr[i] = c
    }
}

#: setupNavFn(true) plus the propagation loop. `pb` holds three priority buffers of PRIORITYBUFSIZE.
#: `astar` selects updateCellAstar and its curT start. Returns the cycles used; potarr is filled in place.
@compile
pub fn k_navfn(
    costarr: list[int],
    potarr: list[float],
    pending: list[int],
    gradx: list[float],
    grady: list[float],
    pb: list[int],
    nx: int,
    ny: int,
    goal_x: int,
    goal_y: int,
    start_x: int,
    start_y: int,
    cycles: int,
    at_start: int,
    astar: int
) -> int {
    let ns: int = nx * ny
    let pbs: int = 10000
    for i in 0..ns {
        potarr[i] = 1.0e10
        gradx[i] = 0.0
        grady[i] = 0.0
        pending[i] = 0
    }
    for i in 0..nx {
        costarr[i] = 254
        costarr[(ny - 1) * nx + i] = 254
    }
    for i in 0..ny {
        costarr[i * nx] = 254
        costarr[i * nx + nx - 1] = 254
    }
    var cur_t: float = 254.0
    var cur_off: int = 0
    var next_off: int = pbs
    var over_off: int = 2 * pbs
    var cur_pe: int = 0
    var next_pe: int = 0
    var over_pe: int = 0
    let k: int = goal_x + goal_y * nx
    potarr[k] = 0.0
    for q in 0..4 {
        var n: int = k + 1
        if q == 1 { n = k - 1 }
        if q == 2 { n = k - nx }
        if q == 3 { n = k + nx }
        if n >= 0 and n < ns and pending[n] == 0 and costarr[n] < 254 and cur_pe < pbs {
            pb[cur_off + cur_pe] = n
            cur_pe += 1
            pending[n] = 1
        }
    }
    let start_cell: int = start_y * nx + start_x
    if astar == 1 {
        let d0: float = __prim__.f32_round(
            hypot(float(goal_x - start_x), float(goal_y - start_y)) * 50.0
        )
        cur_t = __prim__.f32_round(d0 + cur_t)
    }
    var cycle: int = 0
    while cycle < cycles {
        if cur_pe == 0 and next_pe == 0 { break }
        for i in 0..cur_pe { pending[pb[cur_off + i]] = 0 }
        for i in 0..cur_pe {
            let n: int = pb[cur_off + i]
            let l: float = potarr[n - 1]
            let r: float = potarr[n + 1]
            let u: float = potarr[n - nx]
            let d: float = potarr[n + nx]
            var tc: float = r
            if l < r { tc = l }
            var ta: float = d
            if u < d { ta = u }
            if costarr[n] < 254 {
                let hf: float = float(costarr[n])
                var dc: float = __prim__.f32_round(tc - ta)
                if dc < 0.0 {
                    dc = -dc
                    ta = tc
                }
                var pot: float = 0.0
                if dc >= hf {
                    pot = __prim__.f32_round(ta + hf)
                } else {
                    let div: float = __prim__.f32_round(dc / hf)
                    let a: float = div * -0.2301
                    let b: float = div * 0.5307
                    let v: float = __prim__.f32_round(fma(div, a, b) + 0.7040)
                    pot = __prim__.f32_round(hf * v + ta)
                }
                if pot < potarr[n] {
                    let le: float = __prim__.f32_round(0.707106781 * float(costarr[n - 1]))
                    let re: float = __prim__.f32_round(0.707106781 * float(costarr[n + 1]))
                    let ue: float = __prim__.f32_round(0.707106781 * float(costarr[n - nx]))
                    let de: float = __prim__.f32_round(0.707106781 * float(costarr[n + nx]))
                    potarr[n] = pot
                    var key: float = pot
                    if astar == 1 {
                        let x: int = n % nx
                        let y: int = n // nx
                        let dist: float = __prim__.f32_round(
                            hypot(float(x - start_x), float(y - start_y)) * 50.0
                        )
                        key = __prim__.f32_round(pot + dist)
                    }
                    for q in 0..4 {
                        var m: int = n - 1
                        var nv: float = l
                        var e: float = le
                        if q == 1 {
                            m = n + 1
                            nv = r
                            e = re
                        } elif q == 2 {
                            m = n - nx
                            nv = u
                            e = ue
                        } elif q == 3 {
                            m = n + nx
                            nv = d
                            e = de
                        }
                        if nv > __prim__.f32_round(key + e) {
                            if m >= 0 and m < ns and pending[m] == 0 and costarr[m] < 254 {
                                if key < cur_t {
                                    if next_pe < pbs {
                                        pb[next_off + next_pe] = m
                                        next_pe += 1
                                        pending[m] = 1
                                    }
                                } else {
                                    if over_pe < pbs {
                                        pb[over_off + over_pe] = m
                                        over_pe += 1
                                        pending[m] = 1
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur_pe = next_pe
        next_pe = 0
        let t1: int = cur_off
        cur_off = next_off
        next_off = t1
        if cur_pe == 0 {
            cur_t = __prim__.f32_round(cur_t + 100.0)
            cur_pe = over_pe
            over_pe = 0
            let t2: int = cur_off
            cur_off = over_off
            over_off = t2
        }
        if at_start == 1 or astar == 1 {
            if potarr[start_cell] < 1.0e10 { break }
        }
        cycle += 1
    }
    return cycle
}

#: NavFn::gradCell (float32): the normalized potential gradient at n, cached in gradx/grady.
@compile
pub fn k_grad_cell(
    potarr: list[float],
    gradx: list[float],
    grady: list[float],
    n: int,
    nx: int,
    ns: int
) -> float {
    if __prim__.f32_round(gradx[n] + grady[n]) > 0.0 { return 1.0 }
    if n < nx or n > ns - nx { return 0.0 }
    let cv: float = potarr[n]
    var dx: float = 0.0
    var dy: float = 0.0
    if cv >= 1.0e10 {
        if potarr[n - 1] < 1.0e10 {
            dx = -254.0
        } elif potarr[n + 1] < 1.0e10 {
            dx = 254.0
        }
        if potarr[n - nx] < 1.0e10 {
            dy = -254.0
        } elif potarr[n + nx] < 1.0e10 {
            dy = 254.0
        }
    } else {
        if potarr[n - 1] < 1.0e10 {
            dx = __prim__.f32_round(dx + __prim__.f32_round(potarr[n - 1] - cv))
        }
        if potarr[n + 1] < 1.0e10 {
            dx = __prim__.f32_round(dx + __prim__.f32_round(cv - potarr[n + 1]))
        }
        if potarr[n - nx] < 1.0e10 {
            dy = __prim__.f32_round(dy + __prim__.f32_round(potarr[n - nx] - cv))
        }
        if potarr[n + nx] < 1.0e10 {
            dy = __prim__.f32_round(dy + __prim__.f32_round(cv - potarr[n + nx]))
        }
    }
    var norm: float = __prim__.f32_round(hypot(dx, dy))
    if norm > 0.0 {
        norm = __prim__.f32_round(1.0 / norm)
        gradx[n] = __prim__.f32_round(norm * dx)
        grady[n] = __prim__.f32_round(norm * dy)
    }
    return norm
}

fn _roundf(x: float) -> float {
    if x >= 0.0 { return floor(x + 0.5) }
    return -floor(-x + 0.5)
}

#: C's (int) of a float on arm64 (fcvtzs saturates).
@compile
pub fn k_sat(x: float) -> int {
    if x >= 2147483647.0 { return 2147483647 }
    if x <= -2147483648.0 { return -2147483648 }
    return int(x)
}

#: NavFn::calcPath: gradient descent from st to the goal; returns the path cells (float32 x, y).
@compile
pub fn k_calc_path(
    potarr: list[float],
    gradx: list[float],
    grady: list[float],
    nx: int,
    ny: int,
    goal_x: int,
    goal_y: int,
    st_x: int,
    st_y: int,
    n: int,
    pathx: list[float],
    pathy: list[float]
) -> int {
    let ns: int = nx * ny
    var stc: int = st_y * nx + st_x
    var dx: float = 0.0
    var dy: float = 0.0
    var npath: int = 0
    for _i in 0..n {
        var rdx: float = floor(dx + 0.5)
        if dx < 0.0 { rdx = -floor(-dx + 0.5) }
        var rdy: float = floor(dy + 0.5)
        if dy < 0.0 { rdy = -floor(-dy + 0.5) }
        var nearest: int = stc + int(rdx) + int(__prim__.f32_round(float(nx) * rdy))
        if nearest > nx * ny - 1 { nearest = nx * ny - 1 }
        if nearest < 0 { nearest = 0 }
        if potarr[nearest] < 50.0 {
            pathx[npath] = float(goal_x)
            pathy[npath] = float(goal_y)
            return npath + 1
        }
        if stc < nx or stc > ns - nx { return 0 }
        pathx[npath] = __prim__.f32_round(float(stc % nx) + dx)
        pathy[npath] = __prim__.f32_round(float(stc // nx) + dy)
        npath += 1
        var osc: int = 0
        if npath > 2 and
            pathx[npath - 1] == pathx[npath - 3] and
            pathy[npath - 1] == pathy[npath - 3] {
            osc = 1
        }
        let stcnx: int = stc + nx
        let stcpx: int = stc - nx
        if potarr[stc] >= 1.0e10 or
            potarr[stc + 1] >= 1.0e10 or
            potarr[stc - 1] >= 1.0e10 or
            potarr[stcnx] >= 1.0e10 or
            potarr[stcnx + 1] >= 1.0e10 or
            potarr[stcnx - 1] >= 1.0e10 or
            potarr[stcpx] >= 1.0e10 or
            potarr[stcpx + 1] >= 1.0e10 or
            potarr[stcpx - 1] >= 1.0e10 or
            osc == 1 {
            var minc: int = stc
            var minp: int = k_sat(potarr[stc])
            var sti: int = stcpx - 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            sti += 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            sti += 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            sti = stc - 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            sti = stc + 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            sti = stcnx - 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            sti += 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            sti += 1
            if potarr[sti] < __prim__.f32_round(float(minp)) {
                minp = k_sat(potarr[sti])
                minc = sti
            }
            stc = minc
            dx = 0.0
            dy = 0.0
            if potarr[stc] >= 1.0e10 { return 0 }
        } else {
            k_grad_cell(potarr, gradx, grady, stc, nx, ns)
            k_grad_cell(potarr, gradx, grady, stc + 1, nx, ns)
            k_grad_cell(potarr, gradx, grady, stcnx, nx, ns)
            k_grad_cell(potarr, gradx, grady, stcnx + 1, nx, ns)
            let omx: float = 1.0 - dx
            let omy: float = 1.0 - dy
            let x1: float = __prim__.f32_round(
                fma(omx, gradx[stc], __prim__.f32_round(dx * gradx[stc + 1]))
            )
            let x2: float = __prim__.f32_round(
                fma(omx, gradx[stcnx], __prim__.f32_round(dx * gradx[stcnx + 1]))
            )
            let x: float = __prim__.f32_round(fma(omy, x1, __prim__.f32_round(dy * x2)))
            let y1: float = __prim__.f32_round(
                fma(omx, grady[stc], __prim__.f32_round(dx * grady[stc + 1]))
            )
            let y2: float = __prim__.f32_round(
                fma(omx, grady[stcnx], __prim__.f32_round(dx * grady[stcnx + 1]))
            )
            let y: float = __prim__.f32_round(fma(omy, y1, __prim__.f32_round(dy * y2)))
            if x == 0.0 and y == 0.0 { return 0 }
            let ss: float = __prim__.f32_round(0.5 / __prim__.f32_round(hypot(x, y)))
            dx = __prim__.f32_round(x * ss + dx)
            dy = __prim__.f32_round(y * ss + dy)
            if dx > 1.0 {
                stc += 1
                dx = __prim__.f32_round(dx - 1.0)
            }
            if dx < -1.0 {
                stc -= 1
                dx = __prim__.f32_round(dx + 1.0)
            }
            if dy > 1.0 {
                stc += nx
                dy = __prim__.f32_round(dy - 1.0)
            }
            if dy < -1.0 {
                stc -= nx
                dy = __prim__.f32_round(dy + 1.0)
            }
        }
    }
    return 0
}

pub class NavFn {
    pub var nx: int
    pub var ny: int
    pub var ns: int
    pub var costarr: list[int]
    pub var potarr: list[float]
    pub var pending: list[int]
    pub var gradx: list[float]
    pub var grady: list[float]
    pub var pb: list[int]
    pub var goal: list[int]
    pub var start: list[int]
    pub var pathx: list[float]
    pub var pathy: list[float]
    pub var npath: int
    pub var last_path_cost: float
    pub var cycles_used: int

    pub fn init(self, xs: int, ys: int) {
        self.nx = 0
        self.ny = 0
        self.ns = 0
        self.costarr = []
        self.potarr = []
        self.pending = []
        self.gradx = []
        self.grady = []
        self.pb = __prim__.list_filled(3 * PRIORITYBUFSIZE, 0)
        self.goal = [0, 0]
        self.start = [0, 0]
        self.pathx = []
        self.pathy = []
        self.npath = 0
        self.last_path_cost = 0.0
        self.cycles_used = 0
        self.set_nav_arr(xs, ys)
    }

    #: Size the arrays for an xs by ys grid (kept when the size is unchanged: every run reinitializes them).
    pub fn set_nav_arr(self, xs: int, ys: int) -> void {
        if xs == self.nx and ys == self.ny and self.costarr.len() == xs * ys { return }
        self.nx = xs
        self.ny = ys
        self.ns = xs * ys
        self.costarr = __prim__.list_filled(self.ns, 0)
        self.potarr = __prim__.list_filled(self.ns, 0.0)
        self.pending = __prim__.list_filled(self.ns, 0)
        self.gradx = __prim__.list_filled(self.ns, 0.0)
        self.grady = __prim__.list_filled(self.ns, 0.0)
    }

    pub fn set_goal(self, g: list[int]) -> void { self.goal = [g[0], g[1]] }

    pub fn set_start(self, g: list[int]) -> void { self.start = [g[0], g[1]] }

    pub fn set_costmap(self, cmap: list[int], allow_unknown: bool) -> void {
        k_set_costmap(cmap, self.costarr, self.ns, if allow_unknown { 1 } else { 0 })
    }

    fn _run(self, at_start: bool, astar: bool) -> bool {
        let cycles = max(self.nx * self.ny // 20, self.nx + self.ny)
        self.cycles_used = k_navfn(self.costarr, self.potarr, self.pending, self.gradx, self.grady, self.pb, self.nx, self.ny, self.goal[0], self.goal[1], self.start[0], self.start[1], cycles, if at_start {
            1
        } else {
            0
        }, if astar {
            1
        } else {
            0
        })
        if astar {
            self.last_path_cost = self.potarr[self.start[1] * self.nx + self.start[0]]
            return self.potarr[self.start[1] * self.nx + self.start[0]] < POT_HIGH
        }
        return self.cycles_used < cycles
    }

    pub fn calc_nav_fn_dijkstra(self, at_start: bool = false) -> bool {
        return self._run(at_start, false)
    }

    pub fn calc_nav_fn_astar(self) -> bool { return self._run(true, true) }

    pub fn calc_path(self, n: int) -> int {
        if self.pathx.len() < n {
            self.pathx = __prim__.list_filled(n, 0.0)
            self.pathy = __prim__.list_filled(n, 0.0)
        }
        self.npath = k_calc_path(
            self.potarr,
            self.gradx,
            self.grady,
            self.nx,
            self.ny,
            self.goal[0],
            self.goal[1],
            self.start[0],
            self.start[1],
            n,
            self.pathx,
            self.pathy
        )
        return self.npath
    }

    pub fn get_last_path_cost(self) -> float { return self.last_path_cost }
}
