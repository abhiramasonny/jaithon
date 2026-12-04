#: nav2_costmap_2d Layer, CostmapLayer (combination methods, extra bounds) and LayeredCostmap (bounds pass,
#: cost pass, filters over the primary costmap). Bounds travel in a mutable `Bounds` instead of four pointers.
from jairos.log import get_logger, Logger
from jairos.msg.geometry_msgs import Point
from .costmap_2d import Costmap2D, NO_INFORMATION, INSCRIBED_INFLATED_OBSTACLE
from .footprint import calculate_min_and_max_distances

pub let DBL_MAX: float = 1.7976931348623157e308

pub enum CombinationMethod { Overwrite, Max, MaxWithoutUnknownOverwrite }

#: The four bounds Nav2 passes as double pointers through updateBounds.
pub class Bounds {
    pub var min_x: float
    pub var min_y: float
    pub var max_x: float
    pub var max_y: float

    pub fn init(
        self,
        min_x: float = DBL_MAX,
        min_y: float = DBL_MAX,
        max_x: float = -DBL_MAX,
        max_y: float = -DBL_MAX
    ) {
        self.min_x = min_x
        self.min_y = min_y
        self.max_x = max_x
        self.max_y = max_y
    }

    pub fn copy(self) -> Bounds { return Bounds(self.min_x, self.min_y, self.max_x, self.max_y) }
}

@compile
fn k_update_max(
    m: list[int],
    c: list[int],
    span: int,
    min_i: int,
    min_j: int,
    max_i: int,
    max_j: int,
    unknown_overwrite: int
) -> void {
    for j in min_j..max_j {
        var it: int = j * span + min_i
        for _i in min_i..max_i {
            let v: int = c[it]
            if v != 255 {
                let old: int = m[it]
                if unknown_overwrite == 1 {
                    if old == 255 or old < v { m[it] = v }
                } else {
                    if old != 255 and old < v { m[it] = v }
                }
            }
            it += 1
        }
    }
}

@compile
fn k_update_overwrite(
    m: list[int],
    c: list[int],
    span: int,
    min_i: int,
    min_j: int,
    max_i: int,
    max_j: int,
    true_overwrite: int
) -> void {
    for j in min_j..max_j {
        var it: int = span * j + min_i
        for _i in min_i..max_i {
            if true_overwrite == 1 or c[it] != 255 { m[it] = c[it] }
            it += 1
        }
    }
}

@compile
fn k_update_addition(
    m: list[int],
    c: list[int],
    span: int,
    min_i: int,
    min_j: int,
    max_i: int,
    max_j: int
) -> void {
    for j in min_j..max_j {
        var it: int = j * span + min_i
        for _i in min_i..max_i {
            let v: int = c[it]
            if v != 255 {
                let old: int = m[it]
                if old == 255 {
                    m[it] = v
                } else {
                    let s: int = old + v
                    if s >= 253 { m[it] = 252 } else { m[it] = s }
                }
            }
            it += 1
        }
    }
}

#: Base of every costmap plugin. Subclasses override `on_initialize`, `update_bounds`, `update_costs`, `reset`, ...
pub class Layer {
    pub var layered_costmap: any
    pub var name: str
    pub var tf: any
    pub var node: any
    pub var current: bool
    pub var enabled: bool
    pub var local_params: list[str]
    pub var logger: Logger
    pub var clock: any

    pub fn init(self) {
        self.layered_costmap = null
        self.name = ""
        self.tf = null
        self.node = null
        self.current = false
        self.enabled = false
        self.local_params = []
        self.logger = get_logger("nav2_costmap_2d")
        self.clock = null
    }

    #: Attach to `parent` (a LayeredCostmap) under `name`, with `tf` (a tf2 Buffer) and the costmap's `node`.
    pub fn initialize(
        self,
        parent: any,
        name: str,
        tf: any,
        node: any,
        callback_group: any = null
    ) -> void {
        self.layered_costmap = parent
        self.name = name
        self.tf = tf
        self.node = node
        if node is not null {
            self.logger = node.get_logger()
            self.clock = node.get_clock()
        }
        self.on_initialize()
    }

    pub fn on_initialize(self) -> void { }

    pub fn deactivate(self) -> void { }

    pub fn activate(self) -> void { }

    pub fn reset(self) -> void { }

    pub fn is_clearable(self) -> bool { return false }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
    }

    pub fn update_costs(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
    }

    pub fn match_size(self) -> void { }

    pub fn on_footprint_changed(self) -> void { }

    pub fn is_current(self) -> bool { return self.current }

    pub fn is_enabled(self) -> bool { return self.enabled }

    pub fn get_name(self) -> str { return self.name }

    pub fn get_footprint(self) -> list[Point] { return self.layered_costmap.get_footprint() }

    pub fn get_full_name(self, param: str) -> str { return self.name + "." + param }

    #: Declare `<layer>.<param>` on the node with `value` unless it is declared already.
    pub fn declare_parameter(self, param: str, value: any) -> void {
        if self.node is null { throw RuntimeError("Failed to lock node") }
        self.local_params.push(param)
        let full = self.get_full_name(param)
        if not self.node.has_parameter(full) { self.node.declare_parameter(full, value) }
    }

    pub fn has_parameter(self, param: str) -> bool {
        return self.node.has_parameter(self.get_full_name(param))
    }

    #: The value of `<layer>.<param>`.
    pub fn param(self, param: str) -> any {
        return self.node.get_parameter(self.get_full_name(param)).value
    }
}

#: A Layer that keeps its own Costmap2D and merges it into the master grid.
pub class CostmapLayer extends Layer {
    pub var grid: Costmap2D
    pub var has_extra_bounds: bool
    pub var extra_min_x: float
    pub var extra_max_x: float
    pub var extra_min_y: float
    pub var extra_max_y: float

    pub fn init(self) {
        super.init()
        self.grid = Costmap2D()
        self.has_extra_bounds = false
        self.extra_min_x = 1e6
        self.extra_max_x = -1e6
        self.extra_min_y = 1e6
        self.extra_max_y = -1e6
    }

    pub fn is_discretized(self) -> bool { return true }

    pub fn match_size(self) -> void {
        let master: Costmap2D? = self.layered_costmap.get_costmap()
        if master is null {
            get_logger("nav2_costmap_2d").warn(
                "Cannot match size for layer, master costmap is not initialized yet."
            )
            return
        }
        let m = master ?? (throw ValueError("master"))
        self.grid.resize_map(m.size_x, m.size_y, m.resolution, m.origin_x, m.origin_y)
    }

    pub fn clear_area(
        self,
        start_x: int,
        start_y: int,
        end_x: int,
        end_y: int,
        invert: bool
    ) -> void {
        self.current = false
        let g = self.grid.costmap
        for x in 0..self.grid.size_x {
            let xrange = x > start_x and x < end_x
            for y in 0..self.grid.size_y {
                if (xrange and y > start_y and y < end_y) == invert { continue }
                g[y * self.grid.size_x + x] = NO_INFORMATION
            }
        }
    }

    pub fn add_extra_bounds(self, mx0: float, my0: float, mx1: float, my1: float) -> void {
        self.extra_min_x = min(mx0, self.extra_min_x)
        self.extra_max_x = max(mx1, self.extra_max_x)
        self.extra_min_y = min(my0, self.extra_min_y)
        self.extra_max_y = max(my1, self.extra_max_y)
        self.has_extra_bounds = true
    }

    pub fn use_extra_bounds(self, b: Bounds) -> void {
        if not self.has_extra_bounds { return }
        b.min_x = min(self.extra_min_x, b.min_x)
        b.min_y = min(self.extra_min_y, b.min_y)
        b.max_x = max(self.extra_max_x, b.max_x)
        b.max_y = max(self.extra_max_y, b.max_y)
        self.extra_min_x = 1e6
        self.extra_min_y = 1e6
        self.extra_max_x = -1e6
        self.extra_max_y = -1e6
        self.has_extra_bounds = false
    }

    pub fn touch(self, x: float, y: float, b: Bounds) -> void {
        b.min_x = min(x, b.min_x)
        b.min_y = min(y, b.min_y)
        b.max_x = max(x, b.max_x)
        b.max_y = max(y, b.max_y)
    }

    pub fn update_with_max(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        if not self.enabled { return }
        k_update_max(
            master.costmap,
            self.grid.costmap,
            master.size_x,
            min_i,
            min_j,
            max_i,
            max_j,
            1
        )
    }

    pub fn update_with_max_without_unknown_overwrite(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        if not self.enabled { return }
        k_update_max(
            master.costmap,
            self.grid.costmap,
            master.size_x,
            min_i,
            min_j,
            max_i,
            max_j,
            0
        )
    }

    pub fn update_with_true_overwrite(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        if not self.enabled { return }
        k_update_overwrite(
            master.costmap,
            self.grid.costmap,
            master.size_x,
            min_i,
            min_j,
            max_i,
            max_j,
            1
        )
    }

    pub fn update_with_overwrite(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        if not self.enabled { return }
        k_update_overwrite(
            master.costmap,
            self.grid.costmap,
            master.size_x,
            min_i,
            min_j,
            max_i,
            max_j,
            0
        )
    }

    pub fn update_with_addition(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        if not self.enabled { return }
        k_update_addition(
            master.costmap,
            self.grid.costmap,
            master.size_x,
            min_i,
            min_j,
            max_i,
            max_j
        )
    }

    pub fn combination_method_from_int(self, value: int) -> CombinationMethod {
        if value == 0 { return CombinationMethod.Overwrite }
        if value == 1 { return CombinationMethod.Max }
        if value == 2 { return CombinationMethod.MaxWithoutUnknownOverwrite }
        self.logger.warn(
            f"Param combination_method: {value}. Possible values are  0 (Overwrite) or 1 (Maximum) or 2 (Maximum without overwriting the master's NO_INFORMATION values).The default value 1 will be used"
        )
        return CombinationMethod.Max
    }

    #: Merge this layer's grid into `master` with `method`.
    pub fn combine(
        self,
        method: CombinationMethod,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        match method {
            CombinationMethod.Overwrite => self.update_with_overwrite(
                master,
                min_i,
                min_j,
                max_i,
                max_j
            ),
            CombinationMethod.Max => self.update_with_max(master, min_i, min_j, max_i, max_j),
            CombinationMethod.MaxWithoutUnknownOverwrite => self.update_with_max_without_unknown_overwrite(
                master,
                min_i,
                min_j,
                max_i,
                max_j
            ),
        }
    }
}

pub class LayeredCostmap {
    pub var primary: Costmap2D
    pub var combined: Costmap2D
    pub var global_frame: str
    pub var rolling_window: bool
    pub var current: bool
    pub var minx: float
    pub var miny: float
    pub var maxx: float
    pub var maxy: float
    pub var bx0: int
    pub var bxn: int
    pub var by0: int
    pub var byn: int
    pub var plugins: list[any]
    pub var filters: list[any]
    pub var initialized: bool
    pub var size_locked: bool
    pub var circumscribed_radius: float
    pub var inscribed_radius: float
    pub var footprint: list[Point]
    var _oob_logged: float

    pub fn init(self, global_frame: str, rolling_window: bool, track_unknown: bool) {
        self.primary = Costmap2D()
        self.combined = Costmap2D()
        self.global_frame = global_frame
        self.rolling_window = rolling_window
        self.current = false
        self.minx = 0.0
        self.miny = 0.0
        self.maxx = 0.0
        self.maxy = 0.0
        self.bx0 = 0
        self.bxn = 0
        self.by0 = 0
        self.byn = 0
        self.plugins = []
        self.filters = []
        self.initialized = false
        self.size_locked = false
        self.circumscribed_radius = 1.0
        self.inscribed_radius = 0.1
        self.footprint = []
        self._oob_logged = -1e18
        let dv = if track_unknown { 255 } else { 0 }
        self.primary.default_value = dv
        self.combined.default_value = dv
    }

    pub fn add_plugin(self, plugin: any) -> void { self.plugins.push(plugin) }

    pub fn add_filter(self, filter: any) -> void { self.filters.push(filter) }

    pub fn get_costmap(self) -> Costmap2D { return self.combined }

    pub fn get_global_frame_id(self) -> str { return self.global_frame }

    pub fn is_rolling(self) -> bool { return self.rolling_window }

    pub fn is_tracking_unknown(self) -> bool {
        return self.combined.default_value == NO_INFORMATION
    }

    pub fn is_size_locked(self) -> bool { return self.size_locked }

    pub fn is_initialized(self) -> bool { return self.initialized }

    pub fn get_footprint(self) -> list[Point] { return self.footprint }

    pub fn get_circumscribed_radius(self) -> float { return self.circumscribed_radius }

    pub fn get_inscribed_radius(self) -> float { return self.inscribed_radius }

    pub fn get_bounds(self) -> (int, int, int, int) {
        return (self.bx0, self.bxn, self.by0, self.byn)
    }

    pub fn resize_map(
        self,
        size_x: int,
        size_y: int,
        resolution: float,
        origin_x: float,
        origin_y: float,
        size_locked: bool = false
    ) -> void {
        self.size_locked = size_locked
        self.primary.resize_map(size_x, size_y, resolution, origin_x, origin_y)
        self.combined.resize_map(size_x, size_y, resolution, origin_x, origin_y)
        for p in self.plugins { p.match_size() }
        for f in self.filters { f.match_size() }
    }

    pub fn is_out_of_bounds(self, x: float, y: float) -> bool {
        return self.combined.world_to_map(x, y) is null
    }

    fn _bounds_pass(
        self,
        layers: list[any],
        rx: float,
        ry: float,
        ryaw: float,
        b: Bounds,
        what: str
    ) -> void {
        for p in layers {
            let prev = b.copy()
            p.update_bounds(rx, ry, ryaw, b)
            if b.min_x > prev.min_x or
                b.min_y > prev.min_y or
                b.max_x < prev.max_x or
                b.max_y < prev.max_y {
                get_logger("nav2_costmap_2d").warn(
                    f"Illegal bounds change, was [tl: ({prev.min_x:.6f}, {prev.min_y:.6f}), br: ({prev.max_x:.6f}, {prev.max_y:.6f})], but is now [tl: ({b.min_x:.6f}, {b.min_y:.6f}), br: ({b.max_x:.6f}, {b.max_y:.6f})]. The offending {what} is {p.get_name()}"
                )
            }
        }
    }

    #: One update cycle around the robot pose: move a rolling window, collect bounds, then reset and repaint them.
    pub fn update_map(self, robot_x: float, robot_y: float, robot_yaw: float) -> void {
        if self.rolling_window {
            let nx = robot_x - self.combined.get_size_in_meters_x() / 2.0
            let ny = robot_y - self.combined.get_size_in_meters_y() / 2.0
            self.primary.update_origin(nx, ny)
            self.combined.update_origin(nx, ny)
        }
        if self.is_out_of_bounds(robot_x, robot_y) {
            get_logger("nav2_costmap_2d").warn("Robot is out of bounds of the costmap")
        }
        if self.plugins.len() == 0 and self.filters.len() == 0 { return }
        let b = Bounds()
        self._bounds_pass(self.plugins, robot_x, robot_y, robot_yaw, b, "layer")
        self._bounds_pass(self.filters, robot_x, robot_y, robot_yaw, b, "filter")
        self.minx = b.min_x
        self.miny = b.min_y
        self.maxx = b.max_x
        self.maxy = b.max_y
        let (x0a, y0a) = self.combined.world_to_map_enforce_bounds(b.min_x, b.min_y)
        let (xna, yna) = self.combined.world_to_map_enforce_bounds(b.max_x, b.max_y)
        let x0 = max(0, x0a)
        let xn = min(self.combined.size_x, xna + 1)
        let y0 = max(0, y0a)
        let yn = min(self.combined.size_y, yna + 1)
        if xn < x0 or yn < y0 { return }
        if self.filters.len() == 0 {
            self.combined.reset_map(x0, y0, xn, yn)
            for p in self.plugins { p.update_costs(self.combined, x0, y0, xn, yn) }
        } else {
            self.primary.reset_map(x0, y0, xn, yn)
            for p in self.plugins { p.update_costs(self.primary, x0, y0, xn, yn) }
            if not self.combined.copy_window(self.primary, x0, y0, xn, yn, x0, y0) {
                throw RuntimeError("Can not copy costmap")
            }
            for f in self.filters { f.update_costs(self.combined, x0, y0, xn, yn) }
        }
        self.bx0 = x0
        self.bxn = xn
        self.by0 = y0
        self.byn = yn
        self.initialized = true
    }

    pub fn is_current(self) -> bool {
        var c = true
        for p in self.plugins { c = c and (p.is_current() or not p.is_enabled()) }
        for f in self.filters { c = c and (f.is_current() or not f.is_enabled()) }
        self.current = c
        return c
    }

    pub fn set_footprint(self, spec: list[Point]) -> void {
        let (inscribed, circumscribed) = calculate_min_and_max_distances(spec)
        self.footprint = spec
        self.inscribed_radius = inscribed
        self.circumscribed_radius = circumscribed
        for p in self.plugins { p.on_footprint_changed() }
        for f in self.filters { f.on_footprint_changed() }
    }
}
