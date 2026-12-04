#: nav2_costmap_2d footprint helpers and costmap_math, plus nav2_util's parseVVF footprint-string parser.
from std.math import sqrt, cos, sin, hypot, PI
from jairos.msg.geometry_msgs import Point, Point32, Polygon, PolygonStamped
from jairos.log import get_logger

pub fn sign0(x: float) -> float { return if x < 0.0 { -1.0 } elif x > 0.0 { 1.0 } else { 0.0 } }

pub fn distance(x0: float, y0: float, x1: float, y1: float) -> float {
    return hypot(x1 - x0, y1 - y0)
}

pub fn distance_to_line(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float {
    let a = px - x0
    let b = py - y0
    let c = x1 - x0
    let d = y1 - y0
    let dot = a * c + b * d
    let len_sq = c * c + d * d
    let param = dot / len_sq
    var xx = 0.0
    var yy = 0.0
    if param < 0.0 {
        xx = x0
        yy = y0
    } elif param > 1.0 {
        xx = x1
        yy = y1
    } else {
        xx = x0 + param * c
        yy = y0 + param * d
    }
    return distance(px, py, xx, yy)
}

#: (inscribed radius, circumscribed radius) of a footprint around the origin.
pub fn calculate_min_and_max_distances(footprint: list[Point]) -> (float, float) {
    var min_dist = 1.7976931348623157e308
    var max_dist = 0.0
    if footprint.len() <= 2 { return (min_dist, max_dist) }
    for i in 0..footprint.len() - 1 {
        let vd = distance(0.0, 0.0, footprint[i].x, footprint[i].y)
        let ed = distance_to_line(
            0.0,
            0.0,
            footprint[i].x,
            footprint[i].y,
            footprint[i + 1].x,
            footprint[i + 1].y
        )
        min_dist = min(min_dist, min(vd, ed))
        max_dist = max(max_dist, max(vd, ed))
    }
    let last = footprint[footprint.len() - 1]
    let vd = distance(0.0, 0.0, last.x, last.y)
    let ed = distance_to_line(0.0, 0.0, last.x, last.y, footprint[0].x, footprint[0].y)
    min_dist = min(min_dist, min(vd, ed))
    max_dist = max(max_dist, max(vd, ed))
    return (min_dist, max_dist)
}

pub fn to_point32(p: Point) -> Point32 {
    return Point32(
        x: __prim__.f32_round(p.x),
        y: __prim__.f32_round(p.y),
        z: __prim__.f32_round(p.z)
    )
}

pub fn to_point(p: Point32) -> Point { return Point(x: p.x, y: p.y, z: p.z) }

pub fn to_polygon(pts: list[Point]) -> Polygon {
    return Polygon(points: pts.map(|p| to_point32(p)))
}

pub fn to_point_vector(polygon: Polygon) -> list[Point] {
    return polygon.points.map(|p| to_point(p))
}

#: The footprint rotated by `theta` and moved to (x, y).
pub fn transform_footprint(x: float, y: float, theta: float, spec: list[Point]) -> list[Point] {
    let c = cos(theta)
    let s = sin(theta)
    return spec.map(|p| Point(x: x + (p.x * c - p.y * s), y: y + (p.x * s + p.y * c), z: 0.0))
}

#: The same as a PolygonStamped's points (float32).
pub fn transform_footprint_polygon(x: float, y: float, theta: float, spec: list[Point]) -> Polygon {
    return to_polygon(transform_footprint(x, y, theta, spec))
}

pub fn pad_footprint(footprint: list[Point], padding: float) -> void {
    for p in footprint {
        p.x += sign0(p.x) * padding
        p.y += sign0(p.y) * padding
    }
}

#: A 16-gon approximating a circle of `radius`.
pub fn make_footprint_from_radius(radius: float) -> list[Point] {
    var pts: list[Point] = []
    let n = 16
    for i in 0..n {
        let angle = float(i) * 2.0 * PI / float(n)
        pts.push(Point(x: cos(angle) * radius, y: sin(angle) * radius, z: 0.0))
    }
    return pts
}

#: nav2_util::parseVVF: "[[x, y], [x, y]]" into float32 rows; (rows, error text or "").
pub fn parse_vvf(input: str) -> (list[list[float]], str) {
    var result: list[list[float]] = []
    var depth = 0
    var current: list[float] = []
    var i = 0
    let n = input.len()
    while i < n {
        let ch = input[i]
        if ch == "[" {
            depth += 1
            if depth > 2 { return (result, "Array depth greater than 2") }
            i += 1
            current = []
        } elif ch == "]" {
            depth -= 1
            if depth < 0 { return (result, "More close ] than open [") }
            i += 1
            if depth == 1 { result.push(current) }
        } elif ch == "," or ch == " " or ch == "\t" {
            i += 1
        } else {
            if depth != 2 { return (result, f"Numbers at depth other than 2. Char was '{ch}'.") }
            var j = i
            while j < n and not ["[", "]", ",", " ", "\t"].contains(input[j]) { j += 1 }
            let v = input[i:j].to_float()
            if v is null { return (result, "Unterminated vector string.") }
            current.push(__prim__.f32_round(v ?? 0.0))
            i = j
        }
    }
    if depth != 0 { return (result, "Unterminated vector string.") }
    return (result, "")
}

#: The footprint a parameter string describes, or null (with Nav2's error logs) when it is malformed.
pub fn make_footprint_from_string(s: str) -> list[Point]? {
    let log = get_logger("nav2_costmap_2d")
    let (vvf, error) = parse_vvf(s)
    if error != "" {
        log.error(f"Error parsing footprint parameter: '{error}'")
        log.error(f"  Footprint string was '{s}'.")
        return null
    }
    if vvf.len() < 3 {
        log.error(
            "You must specify at least three points for the robot footprint, reverting to previous footprint."
        )
        return null
    }
    var fp: list[Point] = []
    for row in vvf {
        if row.len() != 2 {
            log.error(
                f"Points in the footprint specification must be pairs of numbers. Found a point with {row.len()} numbers."
            )
            return null
        }
        fp.push(Point(x: row[0], y: row[1], z: 0.0))
    }
    return fp
}
