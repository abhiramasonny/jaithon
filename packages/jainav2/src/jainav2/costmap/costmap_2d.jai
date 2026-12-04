#: nav2_costmap_2d::Costmap2D: a 2D grid of 0..255 costs over a world rectangle, with Nav2's world/map conversions,
#: window copies, origin shifts, Bresenham raytracing and convex polygon filling (unsigned-int quirks included).
from std.math import ceil, floor
from jairos.msg.nav_msgs import OccupancyGrid
from jairos.msg.geometry_msgs import Point
from std.io import write_file
from ..util.fmath import fma, hypot

pub let NO_INFORMATION: int = 255
pub let LETHAL_OBSTACLE: int = 254
pub let INSCRIBED_INFLATED_OBSTACLE: int = 253
pub let MAX_NON_OBSTACLE: int = 252
pub let FREE_SPACE: int = 0

const UINT_MAX: int = 4294967295

#: A map cell (mx, my).
pub class MapLocation {
    pub var x: int
    pub var y: int

    pub fn init(self, x: int, y: int) {
        self.x = x
        self.y = y
    }
}

@compile
pub fn k_fill(a: list[int], start: int, n: int, v: int) -> void {
    for i in start..start + n { a[i] = v }
}

@compile
pub fn k_copy_region(
    src: list[int],
    sx0: int,
    sy0: int,
    src_size_x: int,
    dst: list[int],
    dx0: int,
    dy0: int,
    dst_size_x: int,
    region_x: int,
    region_y: int
) -> void {
    for y in 0..region_y {
        let s: int = (sy0 + y) * src_size_x + sx0
        let d: int = (dy0 + y) * dst_size_x + dx0
        for x in 0..region_x { dst[d + x] = src[s + x] }
    }
}

#: C's `(int)x` for a double: truncation toward zero.
pub fn trunc_int(x: float) -> int { return int(x) }

#: Every cell a Bresenham line from (x0, y0) to (x1, y1) visits, as Costmap2D::raytraceLine walks it, as offsets.
@compile
pub fn k_raytrace(
    out: list[int],
    size_x: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    max_length: int,
    min_length: int
) -> int {
    let dx_full: int = x1 - x0
    let dy_full: int = y1 - y0
    let dist: float = hypot(float(dx_full), float(dy_full))
    if dist < float(min_length) { return 0 }
    var min_x0: int = x0
    var min_y0: int = y0
    if dist > 0.0 {
        min_x0 = int(float(x0) + float(dx_full) / dist * float(min_length))
        min_y0 = int(float(y0) + float(dy_full) / dist * float(min_length))
    }
    var offset: int = min_y0 * size_x + min_x0
    let dx: int = x1 - min_x0
    let dy: int = y1 - min_y0
    var abs_dx: int = dx
    if abs_dx < 0 { abs_dx = -abs_dx }
    var abs_dy: int = dy
    if abs_dy < 0 { abs_dy = -abs_dy }
    var offset_dx: int = -1
    if dx > 0 { offset_dx = 1 }
    var offset_dy: int = -size_x
    if dy > 0 { offset_dy = size_x }
    var scale: float = 1.0
    if dist != 0.0 {
        scale = float(max_length) / dist
        if scale > 1.0 { scale = 1.0 }
    }
    var abs_da: int = abs_dx
    var abs_db: int = abs_dy
    var offset_a: int = offset_dx
    var offset_b: int = offset_dy
    if abs_dx < abs_dy {
        abs_da = abs_dy
        abs_db = abs_dx
        offset_a = offset_dy
        offset_b = offset_dx
    }
    var error_b: int = abs_da // 2
    let ml: int = int(scale * float(abs_da))
    var end: int = abs_da
    if ml < end { end = ml }
    var n: int = 0
    for _i in 0..end {
        out[n] = offset
        n += 1
        offset += offset_a
        error_b += abs_db
        if error_b >= abs_da {
            offset += offset_b
            error_b -= abs_da
        }
    }
    out[n] = offset
    return n + 1
}

#: Like `k_raytrace` but writing `value` into `grid` at each visited cell (Costmap2D::MarkCell).
@compile
pub fn k_raytrace_mark(
    grid: list[int],
    size_x: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    max_length: int,
    min_length: int,
    value: int
) -> void {
    let dx_full: int = x1 - x0
    let dy_full: int = y1 - y0
    let dist: float = hypot(float(dx_full), float(dy_full))
    if dist < float(min_length) { return }
    var min_x0: int = x0
    var min_y0: int = y0
    if dist > 0.0 {
        min_x0 = int(float(x0) + float(dx_full) / dist * float(min_length))
        min_y0 = int(float(y0) + float(dy_full) / dist * float(min_length))
    }
    var offset: int = min_y0 * size_x + min_x0
    let dx: int = x1 - min_x0
    let dy: int = y1 - min_y0
    var abs_dx: int = dx
    if abs_dx < 0 { abs_dx = -abs_dx }
    var abs_dy: int = dy
    if abs_dy < 0 { abs_dy = -abs_dy }
    var offset_dx: int = -1
    if dx > 0 { offset_dx = 1 }
    var offset_dy: int = -size_x
    if dy > 0 { offset_dy = size_x }
    var scale: float = 1.0
    if dist != 0.0 {
        scale = float(max_length) / dist
        if scale > 1.0 { scale = 1.0 }
    }
    var abs_da: int = abs_dx
    var abs_db: int = abs_dy
    var offset_a: int = offset_dx
    var offset_b: int = offset_dy
    if abs_dx < abs_dy {
        abs_da = abs_dy
        abs_db = abs_dx
        offset_a = offset_dy
        offset_b = offset_dx
    }
    var error_b: int = abs_da // 2
    let ml: int = int(scale * float(abs_da))
    var end: int = abs_da
    if ml < end { end = ml }
    for _i in 0..end {
        grid[offset] = value
        offset += offset_a
        error_b += abs_db
        if error_b >= abs_da {
            offset += offset_b
            error_b -= abs_da
        }
    }
    grid[offset] = value
}

pub class Costmap2D {
    pub var size_x: int
    pub var size_y: int
    pub var resolution: float
    pub var origin_x: float
    pub var origin_y: float
    pub var costmap: list[int]
    pub var default_value: int

    pub fn init(
        self,
        cells_size_x: int = 0,
        cells_size_y: int = 0,
        resolution: float = 0.0,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        default_value: int = 0
    ) {
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.default_value = default_value
        self.size_x = cells_size_x
        self.size_y = cells_size_y
        self.costmap = __prim__.list_filled(cells_size_x * cells_size_y, default_value)
    }

    #: A costmap from an OccupancyGrid: unknown is NO_INFORMATION, 0..100 scales to 0..254 (Nav2 rounding).
    pub static fn from_occupancy_grid(map: OccupancyGrid) -> Costmap2D {
        let c = Costmap2D(
            map.info.width,
            map.info.height,
            map.info.resolution,
            map.info.origin.position.x,
            map.info.origin.position.y,
            FREE_SPACE
        )
        let n = c.size_x * c.size_y
        for i in 0..n {
            let d = map.data[i]
            c.costmap[i] = if d == -1 {
                NO_INFORMATION
            } else {
                int(floor(float(d) * 254.0 / 100.0 + 0.5))
            }
        }
        return c
    }

    pub fn init_maps(self, size_x: int, size_y: int) -> void {
        self.size_x = size_x
        self.size_y = size_y
        self.costmap = __prim__.list_filled(size_x * size_y, 0)
    }

    pub fn resize_map(
        self,
        size_x: int,
        size_y: int,
        resolution: float,
        origin_x: float,
        origin_y: float
    ) -> void {
        self.resolution = resolution
        self.origin_x = origin_x
        self.origin_y = origin_y
        self.init_maps(size_x, size_y)
        self.reset_maps()
    }

    pub fn reset_maps(self) -> void {
        k_fill(self.costmap, 0, self.size_x * self.size_y, self.default_value)
    }

    pub fn reset_map(self, x0: int, y0: int, xn: int, yn: int) -> void {
        self.reset_map_to_value(x0, y0, xn, yn, self.default_value)
    }

    pub fn reset_map_to_value(self, x0: int, y0: int, xn: int, yn: int, value: int) -> void {
        let len = xn - x0
        var y = y0 * self.size_x + x0
        let stop = yn * self.size_x + x0
        while y < stop {
            k_fill(self.costmap, y, len, value)
            y += self.size_x
        }
    }

    #: Copy the window of `map` starting at world (win_origin_x, win_origin_y) of the given size into this costmap.
    pub fn copy_costmap_window(
        self,
        map: Costmap2D,
        win_origin_x: float,
        win_origin_y: float,
        win_size_x: float,
        win_size_y: float
    ) -> bool {
        if self is map { return false }
        self.costmap = []
        let ll = map.world_to_map(win_origin_x, win_origin_y)
        let ur = map.world_to_map(win_origin_x + win_size_x, win_origin_y + win_size_y)
        if ll is null or ur is null { return false }
        let (llx, lly) = ll ?? (0, 0)
        let (urx, ury) = ur ?? (0, 0)
        self.resolution = map.resolution
        self.origin_x = win_origin_x
        self.origin_y = win_origin_y
        self.init_maps(urx - llx, ury - lly)
        k_copy_region(
            map.costmap,
            llx,
            lly,
            map.size_x,
            self.costmap,
            0,
            0,
            self.size_x,
            self.size_x,
            self.size_y
        )
        return true
    }

    #: Copy cells [sx0, sxn) x [sy0, syn) of `source` to (dx0, dy0) here; false when either window is out of range.
    pub fn copy_window(
        self,
        source: Costmap2D,
        sx0: int,
        sy0: int,
        sxn: int,
        syn: int,
        dx0: int,
        dy0: int
    ) -> bool {
        let sz_x = sxn - sx0
        let sz_y = syn - sy0
        if sxn > source.size_x or syn > source.size_y { return false }
        if dx0 + sz_x > self.size_x or dy0 + sz_y > self.size_y { return false }
        k_copy_region(
            source.costmap,
            sx0,
            sy0,
            source.size_x,
            self.costmap,
            dx0,
            dy0,
            self.size_x,
            sz_x,
            sz_y
        )
        return true
    }

    #: Deep copy (Costmap2D's assignment operator).
    pub fn assign(self, map: Costmap2D) -> void {
        self.size_x = map.size_x
        self.size_y = map.size_y
        self.resolution = map.resolution
        self.origin_x = map.origin_x
        self.origin_y = map.origin_y
        self.default_value = map.default_value
        self.costmap = map.costmap[:]
    }

    pub fn clone(self) -> Costmap2D {
        let c = Costmap2D()
        c.assign(self)
        return c
    }

    pub fn cell_distance(self, world_dist: float) -> int {
        let cells = ceil(world_dist / self.resolution)
        return if cells > 0.0 { int(cells) } else { 0 }
    }

    pub fn get_char_map(self) -> list[int] { return self.costmap }

    pub fn get_cost(self, mx: int, my: int) -> int { return self.costmap[my * self.size_x + mx] }

    pub fn get_cost_index(self, index: int) -> int { return self.costmap[index] }

    pub fn set_cost(self, mx: int, my: int, cost: int) -> void {
        self.costmap[my * self.size_x + mx] = cost
    }

    pub fn get_index(self, mx: int, my: int) -> int { return my * self.size_x + mx }

    pub fn index_to_cells(self, index: int) -> (int, int) {
        let my = index // self.size_x
        return (index - my * self.size_x, my)
    }

    pub fn map_to_world(self, mx: int, my: int) -> (float, float) {
        return (
            self.origin_x + (float(mx) + 0.5) * self.resolution,
            self.origin_y + (float(my) + 0.5) * self.resolution
        )
    }

    #: (mx, my) for a world point, or null outside the map.
    pub fn world_to_map(self, wx: float, wy: float) -> (int, int)? {
        if wx < self.origin_x or wy < self.origin_y { return null }
        let mx = int((wx - self.origin_x) / self.resolution)
        let my = int((wy - self.origin_y) / self.resolution)
        if mx < self.size_x and my < self.size_y { return (mx, my) }
        return null
    }

    #: Continuous map coordinates as float32 (worldToMapContinuous), or null outside.
    pub fn world_to_map_continuous(self, wx: float, wy: float) -> (float, float)? {
        if wx < self.origin_x or wy < self.origin_y { return null }
        let mx = __prim__.f32_round((wx - self.origin_x) / self.resolution)
        let my = __prim__.f32_round((wy - self.origin_y) / self.resolution)
        if mx < float(self.size_x) and my < float(self.size_y) { return (mx, my) }
        return null
    }

    pub fn world_to_map_no_bounds(self, wx: float, wy: float) -> (int, int) {
        return (
            int((wx - self.origin_x) / self.resolution),
            int((wy - self.origin_y) / self.resolution)
        )
    }

    pub fn world_to_map_enforce_bounds(self, wx: float, wy: float) -> (int, int) {
        var mx = 0
        var my = 0
        if wx < self.origin_x {
            mx = 0
        } elif wx > self.resolution * float(self.size_x) + self.origin_x {
            mx = self.size_x - 1
        } else {
            mx = int((wx - self.origin_x) / self.resolution)
        }
        if wy < self.origin_y {
            my = 0
        } elif wy > self.resolution * float(self.size_y) + self.origin_y {
            my = self.size_y - 1
        } else {
            my = int((wy - self.origin_y) / self.resolution)
        }
        return (mx, my)
    }

    #: Move the origin, keeping the overlapping cells and resetting the rest (rolling windows).
    pub fn update_origin(self, new_origin_x: float, new_origin_y: float) -> void {
        let cell_ox = int((new_origin_x - self.origin_x) / self.resolution)
        let cell_oy = int((new_origin_y - self.origin_y) / self.resolution)
        let new_grid_ox = fma(float(cell_ox), self.resolution, self.origin_x)
        let new_grid_oy = fma(float(cell_oy), self.resolution, self.origin_y)
        let sx = self.size_x
        let sy = self.size_y
        let llx = min(max(cell_ox, 0), sx)
        let lly = min(max(cell_oy, 0), sy)
        let urx = min(max(cell_ox + sx, 0), sx)
        let ury = min(max(cell_oy + sy, 0), sy)
        let csx = urx - llx
        let csy = ury - lly
        var local: list[int] = __prim__.list_filled(csx * csy, 0)
        k_copy_region(self.costmap, llx, lly, self.size_x, local, 0, 0, csx, csx, csy)
        self.reset_maps()
        self.origin_x = new_grid_ox
        self.origin_y = new_grid_oy
        k_copy_region(
            local,
            0,
            0,
            csx,
            self.costmap,
            llx - cell_ox,
            lly - cell_oy,
            self.size_x,
            csx,
            csy
        )
    }

    #: Cells visited from (x0, y0) to (x1, y1) by raytraceLine, as offsets.
    pub fn raytrace_offsets(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        max_length: int = 4294967295,
        min_length: int = 0
    ) -> list[int] {
        let n = max(abs(x1 - x0), abs(y1 - y0)) + 2
        var buf: list[int] = __prim__.list_filled(n, 0)
        let k = k_raytrace(buf, self.size_x, x0, y0, x1, y1, max_length, min_length)
        return buf[:k]
    }

    #: raytraceLine with MarkCell(value).
    pub fn raytrace_mark(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        value: int,
        max_length: int = 4294967295,
        min_length: int = 0
    ) -> void {
        k_raytrace_mark(self.costmap, self.size_x, x0, y0, x1, y1, max_length, min_length, value)
    }

    pub fn set_convex_polygon_cost(self, polygon: list[Point], cost_value: int) -> bool {
        var map_polygon: list[MapLocation] = []
        for p in polygon {
            let m = self.world_to_map(p.x, p.y)
            if m is null { return false }
            let (mx, my) = m ?? (0, 0)
            map_polygon.push(MapLocation(mx, my))
        }
        var cells: list[MapLocation] = []
        self.convex_fill_cells(map_polygon, cells)
        for c in cells { self.costmap[c.y * self.size_x + c.x] = cost_value }
        return true
    }

    pub fn polygon_outline_cells(
        self,
        polygon: list[MapLocation],
        cells: list[MapLocation]
    ) -> void {
        for i in 0..polygon.len() - 1 {
            for off in self.raytrace_offsets(polygon[i].x, polygon[i].y, polygon[i + 1].x, polygon[i + 1].y) {
                let (x, y) = self.index_to_cells(off)
                cells.push(MapLocation(x, y))
            }
        }
        if polygon.len() > 0 {
            let last = polygon.len() - 1
            for off in self.raytrace_offsets(polygon[last].x, polygon[last].y, polygon[0].x, polygon[0].y) {
                let (x, y) = self.index_to_cells(off)
                cells.push(MapLocation(x, y))
            }
        }
    }

    pub fn convex_fill_cells(self, polygon: list[MapLocation], cells: list[MapLocation]) -> void {
        if polygon.len() < 3 { return }
        self.polygon_outline_cells(polygon, cells)
        var i = 0
        while i < cells.len() - 1 {
            if cells[i].x > cells[i + 1].x {
                let swap = cells[i]
                cells[i] = cells[i + 1]
                cells[i + 1] = swap
                if i > 0 { i -= 1 }
            } else {
                i += 1
            }
        }
        i = 0
        var min_pt = cells[0]
        var max_pt = cells[0]
        let min_x = cells[0].x
        let max_x = cells[cells.len() - 1].x
        for x in min_x..=max_x {
            if i >= cells.len() - 1 { break }
            if cells[i].y < cells[i + 1].y {
                min_pt = cells[i]
                max_pt = cells[i + 1]
            } else {
                min_pt = cells[i + 1]
                max_pt = cells[i]
            }
            i += 2
            while i < cells.len() and cells[i].x == x {
                if cells[i].y < min_pt.y {
                    min_pt = cells[i]
                } elif cells[i].y > max_pt.y {
                    max_pt = cells[i]
                }
                i += 1
            }
            for y in min_pt.y..=max_pt.y { cells.push(MapLocation(x, y)) }
        }
    }

    pub fn get_size_in_meters_x(self) -> float {
        return (float(self.size_x) - 1.0 + 0.5) * self.resolution
    }

    pub fn get_size_in_meters_y(self) -> float {
        return (float(self.size_y) - 1.0 + 0.5) * self.resolution
    }

    #: Write the costs as an ASCII PGM (P2), row 0 first, as Costmap2D::saveMap does.
    pub fn save_map(self, file_name: str) -> bool {
        var lines = [f"P2\n{self.size_x}\n{self.size_y}\n255"]
        for iy in 0..self.size_y {
            var row = ""
            for ix in 0..self.size_x { row = row + f"{self.get_cost(ix, iy)} " }
            lines.push(row)
        }
        write_file(file_name, "\n".join(lines) + "\n")
        return true
    }
}
