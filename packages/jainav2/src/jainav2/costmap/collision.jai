#: nav2_util::LineIterator and nav2_costmap_2d::FootprintCollisionChecker: footprint cost on a Costmap2D as the
#: max cell cost along the footprint's edges, lethal as soon as an edge touches a lethal cell or leaves the map.
from std.math import cos, sin
from jairos.msg.geometry_msgs import Point
from .costmap_2d import Costmap2D, LETHAL_OBSTACLE

#: Max cost on the Bresenham line (LineIterator) from (x0, y0) to (x1, y1); 254 stops early.
@compile
pub fn k_line_cost(grid: list[int], size_x: int, x0: int, y0: int, x1: int, y1: int) -> float {
    var dx: int = x1 - x0
    if dx < 0 { dx = -dx }
    var dy: int = y1 - y0
    if dy < 0 { dy = -dy }
    var xinc1: int = 1
    var xinc2: int = 1
    var yinc1: int = 1
    var yinc2: int = 1
    if x1 < x0 {
        xinc1 = -1
        xinc2 = -1
    }
    if y1 < y0 {
        yinc1 = -1
        yinc2 = -1
    }
    var den: int = 0
    var num: int = 0
    var numadd: int = 0
    var numpixels: int = 0
    if dx >= dy {
        xinc1 = 0
        yinc2 = 0
        den = dx
        num = dx // 2
        numadd = dy
        numpixels = dx
    } else {
        xinc2 = 0
        yinc1 = 0
        den = dy
        num = dy // 2
        numadd = dx
        numpixels = dy
    }
    var x: int = x0
    var y: int = y0
    var line_cost: float = 0.0
    for _p in 0..numpixels + 1 {
        let c: float = float(grid[y * size_x + x])
        if c == 254.0 { return c }
        if line_cost < c { line_cost = c }
        num += numadd
        if num >= den {
            num -= den
            x += xinc1
            y += yinc1
        }
        x += xinc2
        y += yinc2
    }
    return line_cost
}

#: Cells of LineIterator from (x0, y0) to (x1, y1), as (x, y) pairs.
pub fn line_cells(x0: int, y0: int, x1: int, y1: int) -> list[(int, int)] {
    let dx = abs(x1 - x0)
    let dy = abs(y1 - y0)
    var xinc1 = if x1 >= x0 { 1 } else { -1 }
    var xinc2 = xinc1
    var yinc1 = if y1 >= y0 { 1 } else { -1 }
    var yinc2 = yinc1
    var den = 0
    var num = 0
    var numadd = 0
    var numpixels = 0
    if dx >= dy {
        xinc1 = 0
        yinc2 = 0
        den = dx
        num = dx // 2
        numadd = dy
        numpixels = dx
    } else {
        xinc2 = 0
        yinc1 = 0
        den = dy
        num = dy // 2
        numadd = dx
        numpixels = dy
    }
    var x = x0
    var y = y0
    var out: list[(int, int)] = []
    for _p in 0..numpixels + 1 {
        out.push((x, y))
        num += numadd
        if num >= den {
            num -= den
            x += xinc1
            y += yinc1
        }
        x += xinc2
        y += yinc2
    }
    return out
}

pub class FootprintCollisionChecker {
    pub var costmap: Costmap2D?

    pub fn init(self, costmap: Costmap2D? = null) { self.costmap = costmap }

    pub fn set_costmap(self, costmap: Costmap2D) -> void { self.costmap = costmap }

    pub fn line_cost(self, x0: int, x1: int, y0: int, y1: int) -> float {
        let c = self.costmap ?? (throw RuntimeError("no costmap"))
        return k_line_cost(c.costmap, c.size_x, x0, y0, x1, y1)
    }

    pub fn point_cost(self, x: int, y: int) -> float {
        let c = self.costmap ?? (throw RuntimeError("no costmap"))
        return float(c.get_cost(x, y))
    }

    #: Max cost along the closed footprint polygon (254 when a vertex is off the map).
    pub fn footprint_cost(self, footprint: list[Point]) -> float {
        let c = self.costmap ?? (throw RuntimeError("no costmap"))
        let first = c.world_to_map(footprint[0].x, footprint[0].y)
        if first is null { return float(LETHAL_OBSTACLE) }
        var (x0, y0) = first ?? (0, 0)
        let xstart = x0
        let ystart = y0
        var x1 = 0
        var y1 = 0
        var cost = 0.0
        for i in 0..footprint.len() - 1 {
            let nxt = c.world_to_map(footprint[i + 1].x, footprint[i + 1].y)
            if nxt is null { return float(LETHAL_OBSTACLE) }
            let (a, b) = nxt ?? (0, 0)
            x1 = a
            y1 = b
            cost = max(k_line_cost(c.costmap, c.size_x, x0, y0, x1, y1), cost)
            x0 = x1
            y0 = y1
            if cost == float(LETHAL_OBSTACLE) { return cost }
        }
        return max(k_line_cost(c.costmap, c.size_x, xstart, ystart, x1, y1), cost)
    }

    pub fn footprint_cost_at_pose(
        self,
        x: float,
        y: float,
        theta: float,
        footprint: list[Point]
    ) -> float {
        let ct = cos(theta)
        let st = sin(theta)
        var oriented: list[Point] = []
        for p in footprint {
            oriented.push(Point(x: x + (p.x * ct - p.y * st), y: y + (p.x * st + p.y * ct), z: 0.0))
        }
        return self.footprint_cost(oriented)
    }
}
