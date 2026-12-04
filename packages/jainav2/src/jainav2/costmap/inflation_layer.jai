#: nav2_costmap_2d::InflationLayer: exponential decay of cost around lethal cells, spread in Nav2's integer
#: distance-bucket order. Buckets are linked lists in a flat pool; entries left in passed buckets carry over to the
#: next update exactly as Nav2's vectors do.
from std.math import exp
from ..util.fmath import hypot
from jairos import SetParametersResult, ParameterType
from .costmap_2d import Costmap2D, LETHAL_OBSTACLE, INSCRIBED_INFLATED_OBSTACLE, NO_INFORMATION, FREE_SPACE
from .layers import Layer, Bounds, DBL_MAX

#: Run one inflation pass. Pool arrays hold (x, y, src_x, src_y, next) per entry; `head`/`tail` per bucket.
#: Returns the pool size used, or -1 when `cap` is too small.
@compile
fn k_inflate(
    m: list[int],
    size_x: int,
    size_y: int,
    seen: list[int],
    px: list[int],
    py: list[int],
    psx: list[int],
    psy: list[int],
    pnext: list[int],
    count0: int,
    cap: int,
    head: list[int],
    tail: list[int],
    nbins: int,
    costs: list[int],
    dists: list[float],
    cache_length: int,
    dm: list[int],
    dm_size: int,
    cir: int,
    min_i0: int,
    min_j0: int,
    max_i0: int,
    max_j0: int,
    base_min_i: int,
    base_min_j: int,
    base_max_i: int,
    base_max_j: int,
    inflate_unknown: int,
    inflate_around_unknown: int
) -> int {
    var n: int = count0
    for i in 0..size_x * size_y { seen[i] = 0 }
    for j in min_j0..max_j0 {
        for i in min_i0..max_i0 {
            let c: int = m[j * size_x + i]
            if c == 254 or inflate_around_unknown == 1 and c == 255 {
                if n >= cap { return -1 }
                px[n] = i
                py[n] = j
                psx[n] = i
                psy[n] = j
                pnext[n] = -1
                if tail[0] < 0 { head[0] = n } else { pnext[tail[0]] = n }
                tail[0] = n
                n += 1
            }
        }
    }
    let r: int = cir + 2
    for b in 0..nbins {
        var e: int = head[b]
        while e >= 0 {
            let mx: int = px[e]
            let my: int = py[e]
            let sx: int = psx[e]
            let sy: int = psy[e]
            let index: int = my * size_x + mx
            if seen[index] == 0 {
                seen[index] = 1
                var dx: int = mx - sx
                if dx < 0 { dx = -dx }
                var dy: int = my - sy
                if dy < 0 { dy = -dy }
                let cost: int = costs[dx * cache_length + dy]
                let old: int = m[index]
                if mx >= base_min_i and my >= base_min_j and mx < base_max_i and my < base_max_j {
                    var take: int = 0
                    if old == 255 {
                        if inflate_unknown == 1 {
                            if cost > 0 { take = 1 }
                        } else {
                            if cost >= 253 { take = 1 }
                        }
                    }
                    if take == 1 {
                        m[index] = cost
                    } elif cost > old {
                        m[index] = cost
                    }
                }
                for k in 0..4 {
                    var nx: int = mx
                    var ny: int = my
                    var ok: int = 0
                    if k == 0 and mx > 0 {
                        nx = mx - 1
                        ok = 1
                    } elif k == 1 and my > 0 {
                        ny = my - 1
                        ok = 1
                    } elif k == 2 and mx < size_x - 1 {
                        nx = mx + 1
                        ok = 1
                    } elif k == 3 and my < size_y - 1 {
                        ny = my + 1
                        ok = 1
                    }
                    if ok == 1 {
                        let ni: int = ny * size_x + nx
                        if seen[ni] == 0 {
                            var ddx: int = nx - sx
                            if ddx < 0 { ddx = -ddx }
                            var ddy: int = ny - sy
                            if ddy < 0 { ddy = -ddy }
                            if dists[ddx * cache_length + ddy] <= float(cir) {
                                let lvl: int = dm[(nx - sx + r) * dm_size + (ny - sy + r)]
                                if n >= cap { return -1 }
                                px[n] = nx
                                py[n] = ny
                                psx[n] = sx
                                psy[n] = sy
                                pnext[n] = -1
                                if tail[lvl] < 0 { head[lvl] = n } else { pnext[tail[lvl]] = n }
                                tail[lvl] = n
                                n += 1
                            }
                        }
                    }
                }
            }
            e = pnext[e]
        }
        head[b] = -1
        tail[b] = -1
    }
    return n
}

pub class InflationLayer extends Layer {
    pub var inflation_radius: float
    pub var inscribed_radius: float
    pub var cost_scaling_factor: float
    pub var inflate_unknown: bool
    pub var inflate_around_unknown: bool
    pub var cell_inflation_radius: int
    pub var cached_cell_inflation_radius: int
    pub var resolution: float
    pub var cache_length: int
    pub var last_min_x: float
    pub var last_min_y: float
    pub var last_max_x: float
    pub var last_max_y: float
    pub var need_reinflation: bool
    pub var cached_costs: list[int]
    pub var cached_distances: list[float]
    pub var distance_matrix: list[int]
    pub var dm_size: int
    pub var nbins: int
    pub var dyn_params_handler: any
    var _seen: list[int]
    var _leftover: list[int]

    pub fn init(self) {
        super.init()
        self.inflation_radius = 0.0
        self.inscribed_radius = 0.0
        self.cost_scaling_factor = 0.0
        self.inflate_unknown = false
        self.inflate_around_unknown = false
        self.cell_inflation_radius = 0
        self.cached_cell_inflation_radius = 0
        self.resolution = 0.0
        self.cache_length = 0
        self.last_min_x = -DBL_MAX
        self.last_min_y = -DBL_MAX
        self.last_max_x = DBL_MAX
        self.last_max_y = DBL_MAX
        self.need_reinflation = false
        self.cached_costs = []
        self.cached_distances = []
        self.distance_matrix = []
        self.dm_size = 0
        self.nbins = 0
        self.dyn_params_handler = null
        self._seen = []
        self._leftover = []
    }

    pub fn on_initialize(self) -> void {
        self.declare_parameter("enabled", true)
        self.declare_parameter("inflation_radius", 0.55)
        self.declare_parameter("cost_scaling_factor", 10.0)
        self.declare_parameter("inflate_unknown", false)
        self.declare_parameter("inflate_around_unknown", false)
        self.enabled = self.param("enabled")
        self.inflation_radius = self.param("inflation_radius")
        self.cost_scaling_factor = self.param("cost_scaling_factor")
        self.inflate_unknown = self.param("inflate_unknown")
        self.inflate_around_unknown = self.param("inflate_around_unknown")
        self.dyn_params_handler = self.node.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
        self.current = true
        self._seen = []
        self.cached_distances = []
        self.cached_costs = []
        self.need_reinflation = false
        self.cell_inflation_radius = self.cell_distance(self.inflation_radius)
        self.match_size()
    }

    pub fn cell_distance(self, d: float) -> int {
        return self.layered_costmap.get_costmap().cell_distance(d)
    }

    pub fn is_clearable(self) -> bool { return false }

    pub fn reset(self) -> void { self.match_size() }

    pub fn match_size(self) -> void {
        let c: Costmap2D = self.layered_costmap.get_costmap()
        self.resolution = c.resolution
        self.cell_inflation_radius = self.cell_distance(self.inflation_radius)
        self.compute_caches()
        self._seen = __prim__.list_filled(c.size_x * c.size_y, 0)
    }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if self.need_reinflation {
            self.last_min_x = DBL_MAX
            self.last_min_y = DBL_MAX
            self.last_max_x = -DBL_MAX
            self.last_max_y = -DBL_MAX
            b.min_x = -DBL_MAX
            b.min_y = -DBL_MAX
            b.max_x = DBL_MAX
            b.max_y = DBL_MAX
            self.need_reinflation = false
        } else {
            let tmin_x = self.last_min_x
            let tmin_y = self.last_min_y
            let tmax_x = self.last_max_x
            let tmax_y = self.last_max_y
            self.last_min_x = b.min_x
            self.last_min_y = b.min_y
            self.last_max_x = b.max_x
            self.last_max_y = b.max_y
            b.min_x = min(tmin_x, b.min_x) - self.inflation_radius
            b.min_y = min(tmin_y, b.min_y) - self.inflation_radius
            b.max_x = max(tmax_x, b.max_x) + self.inflation_radius
            b.max_y = max(tmax_y, b.max_y) + self.inflation_radius
        }
    }

    pub fn on_footprint_changed(self) -> void {
        self.inscribed_radius = self.layered_costmap.get_inscribed_radius()
        self.cell_inflation_radius = self.cell_distance(self.inflation_radius)
        self.compute_caches()
        self.need_reinflation = true
        if self.inflation_radius < self.inscribed_radius {
            self.logger.error(
                f"The configured inflation radius ({self.inflation_radius:.3f}) is smaller than the computed inscribed radius ({self.inscribed_radius:.3f}) of your footprint, it is highly recommended to set inflation radius to be at least as big as the inscribed radius to avoid collisions"
            )
        }
    }

    pub fn compute_cost(self, distance: float) -> int {
        if distance == 0.0 { return LETHAL_OBSTACLE }
        if distance * self.resolution <= self.inscribed_radius {
            return INSCRIBED_INFLATED_OBSTACLE
        }
        let factor = exp(
            -1.0 *
                self.cost_scaling_factor *
                (distance * self.resolution - self.inscribed_radius)
        )
        return int(float(INSCRIBED_INFLATED_OBSTACLE - 1) * factor)
    }

    pub fn compute_caches(self) -> void {
        if self.cell_inflation_radius == 0 { return }
        let cl = self.cell_inflation_radius + 2
        self.cache_length = cl
        if self.cell_inflation_radius != self.cached_cell_inflation_radius {
            self.cached_distances = __prim__.list_filled(cl * cl, 0.0)
            for i in 0..cl {
                for j in 0..cl { self.cached_distances[i * cl + j] = hypot(float(i), float(j)) }
            }
            self.cached_cell_inflation_radius = self.cell_inflation_radius
        }
        self.cached_costs = __prim__.list_filled(cl * cl, 0)
        for i in 0..cl * cl { self.cached_costs[i] = self.compute_cost(self.cached_distances[i]) }
        let max_dist = self.generate_integer_distances()
        self.nbins = max_dist + 1
        self._leftover = []
    }

    pub fn generate_integer_distances(self) -> int {
        let r = self.cell_inflation_radius + 2
        let size = r * 2 + 1
        var by_d2: dict[int, bool] = {}
        for y in -r..=r {
            for x in -r..=r {
                if x * x + y * y <= r * r { by_d2[x * x + y * y] = true }
            }
        }
        let levels = sorted(by_d2.keys())
        var level_of: dict[int, int] = {}
        for (i, d2) in levels.enumerate() { level_of[d2] = i }
        self.distance_matrix = __prim__.list_filled(size * size, 0)
        for y in -r..=r {
            for x in -r..=r {
                if x * x + y * y <= r * r {
                    self.distance_matrix[(x + r) * size + (y + r)] = level_of[x * x + y * y]
                }
            }
        }
        self.dm_size = size
        return levels.len() - 1
    }

    pub fn update_costs(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        if not self.enabled or self.cell_inflation_radius == 0 { return }
        let sx = master.size_x
        let sy = master.size_y
        if self._seen.len() != sx * sy {
            self.logger.warn("InflationLayer::updateCosts(): seen_ vector size is wrong")
            self._seen = __prim__.list_filled(sx * sy, 0)
        }
        let cir = self.cell_inflation_radius
        let mi = max(0, min_i - cir)
        let mj = max(0, min_j - cir)
        let xi = min(sx, max_i + cir)
        let xj = min(sy, max_j + cir)
        var cap = max(1024, 8 * (xi - mi) * (xj - mj) + self._leftover.len() // 4 + 64)
        loop {
            var px: list[int] = __prim__.list_filled(cap, 0)
            var py: list[int] = __prim__.list_filled(cap, 0)
            var psx: list[int] = __prim__.list_filled(cap, 0)
            var psy: list[int] = __prim__.list_filled(cap, 0)
            var pnext: list[int] = __prim__.list_filled(cap, -1)
            var head: list[int] = __prim__.list_filled(self.nbins, -1)
            var tail: list[int] = __prim__.list_filled(self.nbins, -1)
            var n = 0
            var k = 0
            while k < self._leftover.len() {
                let b = self._leftover[k]
                px[n] = self._leftover[k + 1]
                py[n] = self._leftover[k + 2]
                psx[n] = self._leftover[k + 3]
                psy[n] = self._leftover[k + 4]
                if tail[b] < 0 { head[b] = n } else { pnext[tail[b]] = n }
                tail[b] = n
                n += 1
                k += 5
            }
            let used = k_inflate(master.costmap, sx, sy, self._seen, px, py, psx, psy, pnext, n, cap, head, tail, self.nbins, self.cached_costs, self.cached_distances, self.cache_length, self.distance_matrix, self.dm_size, cir, mi, mj, xi, xj, min_i, min_j, max_i, max_j, if self.inflate_unknown {
                1
            } else {
                0
            }, if self.inflate_around_unknown {
                1
            } else {
                0
            })
            if used < 0 {
                cap *= 2
                continue
            }
            var left: list[int] = []
            for b in 0..self.nbins {
                var e = head[b]
                while e >= 0 {
                    left.push(b)
                    left.push(px[e])
                    left.push(py[e])
                    left.push(psx[e])
                    left.push(psy[e])
                    e = pnext[e]
                }
            }
            if left.len() > 0 {
                self.logger.fatal("The inflation list must be empty at the beginning of inflation")
            }
            self._leftover = left
            break
        }
        self.current = true
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        let n = self.name + "."
        var recompute = false
        for p in parameters {
            let pname: str = p.name
            if p.type_ == ParameterType.DOUBLE {
                if pname == n + "inflation_radius" and self.inflation_radius != p.value {
                    self.inflation_radius = p.value
                    self.need_reinflation = true
                    recompute = true
                } elif pname == n + "cost_scaling_factor" and self.cost_scaling_factor != p.value {
                    self.cost_scaling_factor = p.value
                    self.need_reinflation = true
                    recompute = true
                }
            } elif p.type_ == ParameterType.BOOL {
                if pname == n + "enabled" and self.enabled != p.value {
                    self.enabled = p.value
                    self.need_reinflation = true
                    self.current = false
                } elif pname == n + "inflate_unknown" and self.inflate_unknown != p.value {
                    self.inflate_unknown = p.value
                    self.need_reinflation = true
                } elif pname == n + "inflate_around_unknown" and
                    self.inflate_around_unknown != p.value {
                    self.inflate_around_unknown = p.value
                    self.need_reinflation = true
                }
            }
        }
        if recompute { self.match_size() }
        return SetParametersResult(successful: true)
    }
}
