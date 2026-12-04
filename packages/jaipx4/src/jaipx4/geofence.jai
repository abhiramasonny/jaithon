#: PX4's navigator geofence (geofence.cpp, lib/geofence/geofence_utils.cpp): GF_MAX_HOR_DIST/GF_MAX_VER_DIST around
#: Home, inclusion and exclusion polygons and circles from fence storage, and the mission path checks.
import std.math as math
import .ieee as ie
import .navgeo as geo
from .nav_items import NAV_CMD_FENCE_RETURN_POINT, NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION, NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION
from .nav_items import NAV_CMD_FENCE_CIRCLE_INCLUSION, NAV_CMD_FENCE_CIRCLE_EXCLUSION, NAV_FRAME_GLOBAL, NAV_FRAME_GLOBAL_INT
from .nav_items import NAV_FRAME_GLOBAL_RELATIVE_ALT, NAV_FRAME_GLOBAL_RELATIVE_ALT_INT
from .topics import GF_ACTION_NONE, GF_ACTION_RTL

pub const GF_STATUS_LOADING: int = 0
pub const GF_STATUS_READY: int = 1
pub const GF_STATUS_FAILED: int = 2
pub const MAX_PATH_CHECKS: int = 32
const K_MAX_HEADING_FACTOR: float = 1.09
const K_MAX_PIECE_BOW: float = 2.0
const K_MAX_PATH_PIECES: int = 255
const K_HALF_PI: float = 1.5707963267948966
const FLT_EPSILON: float = 1.1920928955078125e-07
const LOAD_LOADED: int = 0
const LOAD_READ_FAILED: int = 1
const LOAD_INVALID: int = 2

#: `mission_fence_point_s`: `vertex_count` for polygon vertices, `circle_radius` for circles.
pub class FencePoint {
    pub var lat: float
    pub var lon: float
    pub var alt: float
    pub var vertex_count: int
    pub var circle_radius: float
    pub var nav_cmd: int
    pub var frame: int

    pub fn init(self, nav_cmd: int = 0, lat: float = 0.0, lon: float = 0.0, frame: int = 0) {
        self.lat = lat
        self.lon = lon
        self.alt = 0.0
        self.vertex_count = 0
        self.circle_radius = 0.0
        self.nav_cmd = nav_cmd
        self.frame = frame
    }
}

#: One loaded fence area (`PolygonInfo`).
pub class PolygonInfo {
    pub var fence_type: int
    pub var dataman_index: int
    pub var vertex_count: int
    pub var circle_radius: float

    pub fn init(self) {
        self.fence_type = 0
        self.dataman_index = 0
        self.vertex_count = 0
        self.circle_radius = 0.0
    }
}

#: `Geofence::PathCheck`: a straight path from `start` to `end` (lat, lon degrees), with an optional circle at the end.
pub class PathCheck {
    pub var start_lat: float
    pub var start_lon: float
    pub var end_lat: float
    pub var end_lon: float
    pub var end_radius: float

    pub fn init(
        self,
        start_lat: float,
        start_lon: float,
        end_lat: float,
        end_lon: float,
        end_radius: float = 0.0
    ) {
        self.start_lat = start_lat
        self.start_lon = start_lon
        self.end_lat = end_lat
        self.end_lon = end_lon
        self.end_radius = end_radius
    }
}

fn _sq(x: float) -> float { return x * x }

#: geofence_utils::segmentsIntersectInclusive on (lat, lon) pairs; contact counts.
pub fn segments_intersect_inclusive(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    cx: float,
    cy: float,
    dx: float,
    dy: float
) -> bool {
    if ie.lt(ie.fmax(ax, bx), ie.fmin(cx, dx)) or ie.lt(ie.fmax(cx, dx), ie.fmin(ax, bx)) {
        return false
    }
    if ie.lt(ie.fmax(ay, by), ie.fmin(cy, dy)) or ie.lt(ie.fmax(cy, dy), ie.fmin(ay, by)) {
        return false
    }
    let abx = bx - ax
    let aby = by - ay
    let cdx = dx - cx
    let cdy = dy - cy
    let side_c = abx * (cy - ay) - aby * (cx - ax)
    let side_d = abx * (dy - ay) - aby * (dx - ax)
    let side_a = cdx * (ay - cy) - cdy * (ax - cx)
    let side_b = cdx * (by - cy) - cdy * (bx - cx)
    let first = ie.le(side_c, 0.0) and ie.ge(side_d, 0.0) or
        ie.ge(side_c, 0.0) and ie.le(side_d, 0.0)
    let second = ie.le(side_a, 0.0) and ie.ge(side_b, 0.0) or
        ie.ge(side_a, 0.0) and ie.le(side_b, 0.0)
    return first and second
}

#: geofence_utils::pointToSegmentDistanceSquared.
pub fn point_to_segment_distance_squared(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float
) -> float {
    let dx = bx - ax
    let dy = by - ay
    let tx = px - ax
    let ty = py - ay
    let length_squared = dx * dx + dy * dy
    let along = tx * dx + ty * dy
    if ie.le(along, 0.0) { return tx * tx + ty * ty }
    if ie.ge(along, length_squared) { return _sq(px - bx) + _sq(py - by) }
    let cross = tx * dy - ty * dx
    return cross * cross / length_squared
}

fn _path_pieces(path: PathCheck) -> int {
    let distance = geo.get_distance_to_next_waypoint(
        path.start_lat,
        path.start_lon,
        path.end_lat,
        path.end_lon
    )
    let half_angle = distance / (2.0 * geo.RADIUS_OF_EARTH)
    let max_lat = geo.radians(ie.fmax(math.fabs(path.start_lat), math.fabs(path.end_lat))) +
        half_angle
    if not ie.finite(max_lat) or ie.ge(max_lat, K_HALF_PI) { return 0 }
    let length_bound = 2.0 * geo.RADIUS_OF_EARTH * math.tan(half_angle)
    let bow = K_MAX_HEADING_FACTOR * length_bound * length_bound * math.tan(max_lat) /
        (8.0 * geo.RADIUS_OF_EARTH)
    let pieces = math.ceil(ie.sqrt(bow / K_MAX_PIECE_BOW))
    if not ie.finite(pieces) or ie.gt(pieces, float(K_MAX_PATH_PIECES)) { return 0 }
    return int(ie.fmax(pieces, 1.0))
}

fn _edge_longitude_shift(start_lon: float, end_lon: float, reference_lon: float) -> float {
    return 360.0 * math.round((0.5 * (start_lon + end_lon) - reference_lon) / 360.0)
}

fn _path_touches_edge(
    path: PathCheck,
    pieces: int,
    es_lat: float,
    es_lon: float,
    ee_lat: float,
    ee_lon: float
) -> bool {
    var end_lon = path.end_lon
    if ie.gt(math.fabs(end_lon - path.start_lon), 180.0) {
        end_lon += if ie.lt(end_lon, path.start_lon) { 360.0 } else { -360.0 }
    }
    let shift = _edge_longitude_shift(es_lon, ee_lon, 0.5 * (path.start_lon + end_lon))
    let s_lon = es_lon - shift
    let e_lon = ee_lon - shift
    if pieces == 1 {
        return segments_intersect_inclusive(
            path.start_lat,
            path.start_lon,
            path.end_lat,
            end_lon,
            es_lat,
            s_lon,
            ee_lat,
            e_lon
        )
    }
    let margin_lat = geo.degrees(float(pieces * pieces) * K_MAX_PIECE_BOW / geo.RADIUS_OF_EARTH)
    if ie.lt(ie.fmax(path.start_lat, path.end_lat) + margin_lat, ie.fmin(es_lat, ee_lat)) or
        ie.gt(ie.fmin(path.start_lat, path.end_lat) - margin_lat, ie.fmax(es_lat, ee_lat)) or
        ie.lt(ie.fmax(path.start_lon, end_lon), ie.fmin(s_lon, e_lon)) or
        ie.gt(ie.fmin(path.start_lon, end_lon), ie.fmax(s_lon, e_lon)) {
        return false
    }
    let la0 = geo.radians(path.start_lat)
    let lo0 = geo.radians(path.start_lon)
    let la1 = geo.radians(path.end_lat)
    let lo1 = geo.radians(end_lon)
    let u0 = [math.cos(la0) * math.cos(lo0), math.cos(la0) * math.sin(lo0), math.sin(la0)]
    let u1 = [math.cos(la1) * math.cos(lo1), math.cos(la1) * math.sin(lo1), math.sin(la1)]
    var p_lat = path.start_lat
    var p_lon = path.start_lon
    for k in 1..pieces + 1 {
        var n_lat = path.end_lat
        var n_lon = end_lon
        if k < pieces {
            let t = float(k) / float(pieces)
            let x = u0[0] * (1.0 - t) + u1[0] * t
            let y = u0[1] * (1.0 - t) + u1[1] * t
            let z = u0[2] * (1.0 - t) + u1[2] * t
            let lon = geo.degrees(math.atan2(y, x))
            n_lat = geo.degrees(math.atan2(z, ie.sqrt(x * x + y * y)))
            n_lon = path.start_lon + geo.wrap(lon - path.start_lon, -180.0, 180.0)
        }
        if segments_intersect_inclusive(p_lat, p_lon, n_lat, n_lon, es_lat, s_lon, ee_lat, e_lon) {
            return true
        }
        p_lat = n_lat
        p_lon = n_lon
    }
    return false
}

fn _circle_touches_edge(
    path: PathCheck,
    es_lat: float,
    es_lon: float,
    ee_lat: float,
    ee_lon: float
) -> bool {
    let radius = path.end_radius
    let north_scale = geo.radians(1.0) * geo.RADIUS_OF_EARTH
    let east_scale = north_scale *
        math.cos(ie.fmin(geo.radians(math.fabs(path.end_lat)) + radius / geo.RADIUS_OF_EARTH, K_HALF_PI))
    let shift = _edge_longitude_shift(es_lon, ee_lon, path.end_lon)
    let ax = (es_lat - path.end_lat) * north_scale
    let ay = (es_lon - shift - path.end_lon) * east_scale
    let bx = (ee_lat - path.end_lat) * north_scale
    let by = (ee_lon - shift - path.end_lon) * east_scale
    return ie.le(point_to_segment_distance_squared(0.0, 0.0, ax, ay, bx, by), radius * radius)
}

fn _global_frame(frame: int) -> bool {
    return frame == NAV_FRAME_GLOBAL or
        frame == NAV_FRAME_GLOBAL_INT or
        frame == NAV_FRAME_GLOBAL_RELATIVE_ALT or
        frame == NAV_FRAME_GLOBAL_RELATIVE_ALT_INT
}

#: The geofence; `nav` is the owning Navigator (params, Home, position, messages). Fence storage is read synchronously.
pub class Geofence {
    pub var nav: any
    pub var polygons: list[PolygonInfo]
    pub var points: list[FencePoint]
    pub var opaque_id: int
    pub var status_geofence_id: int
    pub var status: int
    pub var fence_loaded: bool
    pub var path_check_ready: bool
    pub var altitude_min: float
    pub var altitude_max: float
    pub var geofence_updated: bool
    var initiate_fence_updated: bool
    var projection: geo.MapProjection

    pub fn init(self, nav: any) {
        self.nav = nav
        self.polygons = []
        self.points = []
        self.opaque_id = 0
        self.status_geofence_id = 0
        self.status = GF_STATUS_LOADING
        self.fence_loaded = false
        self.path_check_ready = false
        self.altitude_min = 0.0
        self.altitude_max = 0.0
        self.geofence_updated = false
        self.initiate_fence_updated = false
        self.projection = geo.MapProjection()
        self.update_fence()
    }

    #: GF_ACTION.
    pub fn get_geofence_action(self) -> int { return self.nav.params.get_int("GF_ACTION") }

    #: GF_SOURCE.
    pub fn get_source(self) -> int { return self.nav.params.get_int("GF_SOURCE") }

    #: Request a reload of the fence storage on the next `run`.
    pub fn update_fence(self) -> void {
        self.initiate_fence_updated = true
        self.path_check_ready = false
    }

    #: Whether a requested reload has not finished yet.
    pub fn is_fence_update_pending(self) -> bool { return self.initiate_fence_updated }

    #: Whether path checks may run.
    pub fn is_ready_for_path_checks(self) -> bool { return self.path_check_ready }

    #: True when no fence areas are loaded.
    pub fn is_empty(self) -> bool { return not self.fence_loaded or self.polygons.len() == 0 }

    #: Load the fence storage if a reload was requested (`Geofence::run`, completed in one call).
    pub fn run(self) -> void {
        if not self.initiate_fence_updated { return }
        self.initiate_fence_updated = false
        self.path_check_ready = false
        self.status = GF_STATUS_LOADING
        let stored_id: int = self.nav.fence_id
        let stored: list[FencePoint] = self.nav.fence_points
        if not self.fence_loaded or self.opaque_id != stored_id or self.points.len() != stored.len() {
            self.opaque_id = stored_id
            self.points = stored
            self.fence_loaded = false
            self.finish_fence_update(self.load_polygons())
        } else {
            self.fence_loaded = true
            self.path_check_ready = true
            self.publish_status(GF_STATUS_READY)
        }
    }

    fn publish_status(self, status: int) -> void {
        self.status = status
        self.status_geofence_id = self.opaque_id
    }

    fn finish_fence_update(self, result: int) -> void {
        let success = result == LOAD_LOADED
        self.fence_loaded = success
        self.path_check_ready = success and not self.initiate_fence_updated
        self.publish_status(if success { GF_STATUS_READY } else { GF_STATUS_FAILED })
        self.geofence_updated = true
    }

    fn report_invalid_fence(self, index: int) -> void {
        self.nav.mavlink_log(2, f"Geofence item {index + 1} invalid, fence is not active")
    }

    fn fence_point_valid(self, p: FencePoint) -> bool {
        if not ie.finite(p.lat) or
            not ie.finite(p.lon) or
            ie.gt(math.fabs(p.lat), 90.0) or
            ie.gt(math.fabs(p.lon), 180.0) {
            return false
        }
        return _global_frame(p.frame)
    }

    fn validate_fence_area(self, index: int, first: FencePoint) -> int {
        let is_circle = first.nav_cmd == NAV_CMD_FENCE_CIRCLE_INCLUSION or
            first.nav_cmd == NAV_CMD_FENCE_CIRCLE_EXCLUSION
        let vertex_count = first.vertex_count
        if not self.fence_point_valid(first) or
            is_circle and not (ie.finite(first.circle_radius) and ie.gt(first.circle_radius, 0.0)) or
            not is_circle and (vertex_count < 3 or index + vertex_count > self.points.len()) {
            self.report_invalid_fence(index)
            return LOAD_INVALID
        }
        if is_circle { return LOAD_LOADED }
        var previous_lon = first.lon
        for v in 1..vertex_count + 1 {
            var lon = first.lon
            if v < vertex_count {
                let vertex = self.points[index + v]
                if not self.fence_point_valid(vertex) or
                    vertex.nav_cmd != first.nav_cmd or
                    vertex.vertex_count != first.vertex_count {
                    self.report_invalid_fence(index + v)
                    return LOAD_INVALID
                }
                lon = vertex.lon
            }
            if ie.gt(math.fabs(lon - previous_lon), 180.0) {
                self.report_invalid_fence(index + v % vertex_count)
                return LOAD_INVALID
            }
            previous_lon = lon
        }
        return LOAD_LOADED
    }

    fn load_polygons(self) -> int {
        self.polygons = []
        var seq = 0
        while seq < self.points.len() {
            let p = self.points[seq]
            let c = p.nav_cmd
            if c == NAV_CMD_FENCE_RETURN_POINT {
                seq += 1
            } elif c == NAV_CMD_FENCE_CIRCLE_INCLUSION or
                c == NAV_CMD_FENCE_CIRCLE_EXCLUSION or
                c == NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION or
                c == NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION {
                let validity = self.validate_fence_area(seq, p)
                if validity != LOAD_LOADED {
                    self.polygons = []
                    return validity
                }
                let poly = PolygonInfo()
                poly.dataman_index = seq
                poly.fence_type = c
                if c == NAV_CMD_FENCE_CIRCLE_INCLUSION or c == NAV_CMD_FENCE_CIRCLE_EXCLUSION {
                    poly.circle_radius = p.circle_radius
                    seq += 1
                } else {
                    poly.vertex_count = p.vertex_count
                    seq += poly.vertex_count
                }
                let home_ok = self.check_home_requirements(poly)
                let pos_ok = self.check_current_position_requirements(poly)
                if home_ok and pos_ok { self.polygons.push(poly) }
            } else {
                seq += 1
            }
        }
        return LOAD_LOADED
    }

    fn check_home_requirements(self, poly: PolygonInfo) -> bool {
        var ok = true
        if self.nav.home_global_position_valid() {
            let h = self.nav.home
            ok = self.check_point_against_polygon_circle(poly, h.lat, h.lon, h.alt)
        }
        if not ok { self.nav.mavlink_log(2, "Geofence invalid, doesn't contain Home position") }
        return ok
    }

    fn check_current_position_requirements(self, poly: PolygonInfo) -> bool {
        var ok = true
        if self.get_geofence_action() != GF_ACTION_NONE and not self.nav.land_detected.landed {
            let g = self.nav.gpos
            ok = self.check_point_against_polygon_circle(poly, g.lat, g.lon, g.alt)
        }
        if not ok {
            self.nav.mavlink_log(2, "Geofence invalid, doesn't contain current vehicle position")
        }
        return ok
    }

    #: Inside every limit and area.
    pub fn check_point_against_all_geofences(
        self,
        lat: float,
        lon: float,
        altitude: float
    ) -> bool {
        return self.is_closer_than_max_dist_to_home(lat, lon, altitude) and
            self.is_below_max_altitude(altitude) and
            self.is_inside_polygon_or_circle(lat, lon, altitude)
    }

    #: GF_MAX_HOR_DIST around a valid Home.
    pub fn is_closer_than_max_dist_to_home(self, lat: float, lon: float, altitude: float) -> bool {
        let max_dist = self.nav.params.get("GF_MAX_HOR_DIST")
        if ie.gt(max_dist, FLT_EPSILON) and self.nav.home_global_position_valid() {
            let h = self.nav.home
            let (_d, dist_xy, _dz) = geo.get_distance_to_point_global_wgs84(
                lat,
                lon,
                altitude,
                h.lat,
                h.lon,
                h.alt
            )
            return ie.lt(dist_xy, max_dist)
        }
        return true
    }

    #: GF_MAX_VER_DIST above a valid Home altitude.
    pub fn is_below_max_altitude(self, altitude: float) -> bool {
        let max_ver = self.nav.params.get("GF_MAX_VER_DIST")
        if ie.gt(max_ver, FLT_EPSILON) and self.nav.home_alt_valid() {
            return ie.lt(altitude - self.nav.home.alt, max_ver)
        }
        return true
    }

    #: The fence file's altitude band (only set by a fence file).
    pub fn is_within_altitude_band(self, altitude: float) -> bool {
        if not self.is_empty() and ie.gt(self.altitude_max, self.altitude_min) {
            return not (ie.gt(altitude, self.altitude_max) or ie.lt(altitude, self.altitude_min))
        }
        return true
    }

    #: Inside every inclusion area and outside every exclusion area.
    pub fn is_inside_polygon_or_circle(self, lat: float, lon: float, altitude: float) -> bool {
        if self.is_empty() { return true }
        if not self.is_within_altitude_band(altitude) { return false }
        var ok = true
        for poly in self.polygons {
            ok = self.check_point_against_polygon_circle(poly, lat, lon, altitude) and ok
        }
        return ok
    }

    fn check_point_against_polygon_circle(
        self,
        poly: PolygonInfo,
        lat: float,
        lon: float,
        altitude: float
    ) -> bool {
        let t = poly.fence_type
        if t == NAV_CMD_FENCE_CIRCLE_INCLUSION { return self.inside_circle(poly, lat, lon) }
        if t == NAV_CMD_FENCE_CIRCLE_EXCLUSION { return not self.inside_circle(poly, lat, lon) }
        if t == NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION {
            return self.inside_polygon(poly, lat, lon)
        }
        if t == NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION {
            return not self.inside_polygon(poly, lat, lon)
        }
        return true
    }

    fn inside_polygon(self, poly: PolygonInfo, lat: float, lon: float) -> bool {
        var c = false
        var j = poly.vertex_count - 1
        for i in 0..poly.vertex_count {
            let vi = self.points[poly.dataman_index + i]
            let vj = self.points[poly.dataman_index + j]
            if not _global_frame(vi.frame) { return c }
            if ie.ge(vi.lon, lon) != ie.ge(vj.lon, lon) {
                if ie.le(lat, (vj.lat - vi.lat) * (lon - vi.lon) / (vj.lon - vi.lon) + vi.lat) {
                    c = not c
                }
            }
            j = i
        }
        return c
    }

    fn inside_circle(self, poly: PolygonInfo, lat: float, lon: float) -> bool {
        let cp = self.points[poly.dataman_index]
        if not _global_frame(cp.frame) { return false }
        if not self.projection.initialized {
            self.projection.init_reference(lat, lon, self.nav.now)
        }
        let (x1, y1) = self.projection.project(lat, lon)
        let (x2, y2) = self.projection.project(cp.lat, cp.lon)
        let dx = x1 - x2
        let dy = y1 - y2
        return ie.lt(dx * dx + dy * dy, cp.circle_radius * cp.circle_radius)
    }

    #: Whether a mission needs a valid Home (`isHomeRequired`).
    pub fn is_home_required(self) -> bool {
        let p = self.nav.params
        return ie.gt(p.get("GF_MAX_HOR_DIST"), FLT_EPSILON) or
            ie.gt(p.get("GF_MAX_VER_DIST"), FLT_EPSILON) or
            self.get_geofence_action() == GF_ACTION_RTL
    }

    #: `checkPathBatch`: per path, whether it stays clear of every fence edge and keeps its end circle inside.
    #: Null when the batch cannot be checked.
    pub fn check_path_batch(self, paths: list[PathCheck]) -> list[bool]? {
        if paths.len() == 0 or paths.len() > MAX_PATH_CHECKS or not self.path_check_ready {
            return null
        }
        return self.check_paths(paths)
    }

    fn check_paths(self, paths: list[PathCheck]) -> list[bool]? {
        let results: list[bool] = [false] * paths.len()
        let max_home_distance = if self.nav.home_global_position_valid() {
            self.nav.params.get("GF_MAX_HOR_DIST")
        } else {
            0.0
        }
        let home = self.nav.home
        for i in 0..paths.len() {
            let p = paths[i]
            if not ie.finite(p.start_lat) or
                not ie.finite(p.start_lon) or
                not ie.finite(p.end_lat) or
                not ie.finite(p.end_lon) or
                not ie.ge(p.end_radius, 0.0) or
                ie.gt(math.fabs(p.start_lat), 90.0) or
                ie.gt(math.fabs(p.end_lat), 90.0) or
                ie.gt(math.fabs(p.start_lon), 180.0) or
                ie.gt(math.fabs(p.end_lon), 180.0) {
                return null
            }
            results[i] = ie.le(p.end_radius, 0.0) or
                ie.le(max_home_distance, FLT_EPSILON) or
                ie.lt(geo.get_distance_to_next_waypoint(home.lat, home.lon, p.end_lat, p.end_lon) + p.end_radius, max_home_distance)
        }
        var pieces: list[int] = []
        for poly in self.polygons {
            let t = poly.fence_type
            if t == NAV_CMD_FENCE_CIRCLE_INCLUSION or t == NAV_CMD_FENCE_CIRCLE_EXCLUSION {
                if not self.check_circle_paths(poly, paths, results) { return null }
            } elif t == NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION or
                t == NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION {
                if pieces.len() == 0 {
                    for p in paths {
                        let n = _path_pieces(p)
                        if n == 0 { return null }
                        pieces.push(n)
                    }
                }
                self.check_polygon_paths(poly, paths, pieces, results)
            } else {
                return null
            }
        }
        return results
    }

    fn check_polygon_paths(
        self,
        poly: PolygonInfo,
        paths: list[PathCheck],
        pieces: list[int],
        results: list[bool]
    ) -> void {
        let first = self.points[poly.dataman_index]
        var prev_lat = first.lat
        var prev_lon = first.lon
        for v in 1..poly.vertex_count + 1 {
            var next_lat = first.lat
            var next_lon = first.lon
            if v < poly.vertex_count {
                let pt = self.points[poly.dataman_index + v]
                next_lat = pt.lat
                next_lon = pt.lon
            }
            for i in 0..paths.len() {
                if results[i] {
                    let p = paths[i]
                    if _path_touches_edge(p, pieces[i], prev_lat, prev_lon, next_lat, next_lon) or
                        ie.gt(p.end_radius, 0.0) and _circle_touches_edge(p, prev_lat, prev_lon, next_lat, next_lon) {
                        results[i] = false
                    }
                }
            }
            prev_lat = next_lat
            prev_lon = next_lon
        }
    }

    fn check_circle_paths(
        self,
        poly: PolygonInfo,
        paths: list[PathCheck],
        results: list[bool]
    ) -> bool {
        let cp = self.points[poly.dataman_index]
        if not self.projection.initialized {
            self.projection.init_reference(paths[0].start_lat, paths[0].start_lon, self.nav.now)
        }
        let (cx, cy) = self.projection.project(cp.lat, cp.lon)
        let radius = cp.circle_radius
        let radius_squared = radius * radius
        for i in 0..paths.len() {
            if not results[i] { continue }
            let p = paths[i]
            let (sx, sy) = self.projection.project(p.start_lat, p.start_lon)
            let (ex, ey) = self.projection.project(p.end_lat, p.end_lon)
            if not ie.finite(cx) or
                not ie.finite(cy) or
                not ie.finite(sx) or
                not ie.finite(sy) or
                not ie.finite(ex) or
                not ie.finite(ey) {
                return false
            }
            let a2 = _sq(sx - cx) + _sq(sy - cy)
            let b2 = _sq(ex - cx) + _sq(ey - cy)
            let start_inside = ie.lt(a2, radius_squared)
            let end_inside = ie.lt(b2, radius_squared)
            if poly.fence_type == NAV_CMD_FENCE_CIRCLE_INCLUSION {
                let remaining = radius - p.end_radius
                results[i] = start_inside and
                    end_inside and
                    ie.lt(a2, radius_squared) and
                    ie.gt(remaining, 0.0) and
                    ie.lt(b2, remaining * remaining)
            } elif start_inside or end_inside {
                results[i] = false
            } else {
                let d2 = point_to_segment_distance_squared(cx, cy, sx, sy, ex, ey)
                let clearance = radius + p.end_radius
                results[i] = ie.gt(d2, radius_squared) and ie.gt(b2, clearance * clearance)
            }
        }
        return true
    }
}
