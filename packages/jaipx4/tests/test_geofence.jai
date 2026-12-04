#: The navigator geofence: fence loading and point checks, the geofence_utils primitives, mission path rejection and a
#: polygon breach in flight. Expected values come from PX4's GeofenceTest and GeofenceUtilsTest where named.
from std.test import assert_eq, assert_true, assert_false, assert_near
import std.math as math
import jaipx4.navgeo as geo
from jaipx4.paramstore import ParamStore
from jaipx4.navigator import Navigator
from jaipx4.geofence import FencePoint, segments_intersect_inclusive, point_to_segment_distance_squared
from jaipx4.nav_items import NAV_CMD_FENCE_CIRCLE_EXCLUSION, NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION, NAV_FRAME_GLOBAL
from jaipx4.topics import VehicleStatus, VehicleGlobalPosition, VehicleLocalPosition, HomePosition, VehicleLandDetected
from jaipx4.topics import MissionItem, ARMING_STATE_ARMED

const REF_LAT: float = 47.0
const REF_LON: float = 8.0

fn offset_point(command: int, north: float, east: float) -> FencePoint {
    let (lat, lon) = geo.add_vector_to_global_position(REF_LAT, REF_LON, north, east)
    return FencePoint(command, lat, lon, NAV_FRAME_GLOBAL)
}

class Rig {
    pub var nav: Navigator
    pub var now: int
    pub var status: VehicleStatus
    pub var gpos: VehicleGlobalPosition
    pub var home: HomePosition
    pub var land: VehicleLandDetected
    pub var lpos: VehicleLocalPosition

    pub fn init(self) {
        self.nav = Navigator(ParamStore())
        self.now = 1000000
        self.status = VehicleStatus()
        self.gpos = VehicleGlobalPosition()
        self.gpos.lat = REF_LAT
        self.gpos.lon = REF_LON
        self.gpos.alt = 500.0
        self.home = HomePosition()
        self.home.lat = REF_LAT
        self.home.lon = REF_LON
        self.home.alt = 500.0
        self.home.valid_alt = true
        self.home.valid_hpos = true
        self.home.update_count = 1
        self.land = VehicleLandDetected()
        self.lpos = VehicleLocalPosition()
    }

    pub fn step(self) -> void {
        self.now += 50000
        self.status.timestamp = self.now
        self.gpos.timestamp = self.now
        let _t = self.nav.run(self.now, self.status, self.gpos, self.lpos, self.home, self.land, [])
    }

    pub fn said(self, text: str) -> bool {
        for (_s, t) in self.nav.message_log {
            if t == text { return true }
        }
        return false
    }
}

#: GeofenceTest.CircleAndPolygonLoadInEitherOrder: a 300 m x 200 m inclusion rectangle and a 20 m exclusion circle 75 m
#: east of its centre load in either order; the centre passes, the circle centre and a point 250 m east fail.
fn test_circle_and_polygon_load_in_either_order() -> void {
    for circle_first in [true, false] {
        let r = Rig()
        r.land.landed = true
        let circle = offset_point(NAV_CMD_FENCE_CIRCLE_EXCLUSION, 0.0, 75.0)
        circle.circle_radius = 20.0
        var polygon = [
            offset_point(NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION, -100.0, -150.0),
            offset_point(NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION, 100.0, -150.0),
            offset_point(NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION, 100.0, 150.0),
            offset_point(NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION, -100.0, 150.0),
        ]
        for v in polygon { v.vertex_count = 4 }
        var points: list[FencePoint] = []
        if circle_first { points.push(circle) }
        for v in polygon { points.push(v) }
        if not circle_first { points.push(circle) }
        r.nav.fence_points = points
        r.nav.fence_id = if circle_first { 1 } else { 2 }
        r.nav.geofence.update_fence()
        r.nav.geofence.run()
        let fence = r.nav.geofence
        assert_eq(fence.status, 1)
        assert_eq(fence.polygons.len(), 2)
        let poly = fence.polygons[if circle_first { 1 } else { 0 }]
        assert_eq(poly.fence_type, NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION)
        assert_eq(poly.vertex_count, 4)
        assert_eq(poly.dataman_index, if circle_first { 1 } else { 0 })
        let circ = fence.polygons[if circle_first { 0 } else { 1 }]
        assert_eq(circ.fence_type, NAV_CMD_FENCE_CIRCLE_EXCLUSION)
        assert_eq(circ.dataman_index, if circle_first { 0 } else { 4 })
        assert_near(circ.circle_radius, 20.0, 0.0)
        let (out_lat, out_lon) = geo.add_vector_to_global_position(REF_LAT, REF_LON, 0.0, 250.0)
        assert_true(fence.check_point_against_all_geofences(REF_LAT, REF_LON, 500.0))
        assert_false(fence.check_point_against_all_geofences(circle.lat, circle.lon, 500.0))
        assert_false(fence.check_point_against_all_geofences(out_lat, out_lon, 500.0))
    }
}

#: GeofenceUtilsTest kSegmentIntersectionCases (each in all four endpoint orders and both segment orders).
fn test_segments_intersect_inclusive() -> void {
    let cases: list[tuple[list[float], bool]] = [
        ([0.0, 0.0, 4.0, 4.0, 0.0, 4.0, 4.0, 0.0], true),
        (
            [-4.0, -4.0, 0.0, 0.0, -4.0, 0.0, 0.0, -4.0],
            true
        ),
        ([0.0, 0.0, 4.0, 0.0, 4.0, 0.0, 4.0, 4.0], true),
        ([0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 2.0, 4.0], true),
        ([0.0, 0.0, 4.0, 0.0, 2.0, 0.0, 6.0, 0.0], true),
        ([0.0, 0.0, 4.0, 4.0, 1.0, 1.0, 3.0, 3.0], true),
        ([0.0, 0.0, 4.0, 4.0, 0.0, 0.0, 4.0, 4.0], true),
        ([0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0], true),
        (
            [0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0],
            false
        ),
        (
            [0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 3.0],
            false
        ),
        (
            [0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
            false
        ),
        (
            [0.0, 0.0, 4.0, 4.0, 0.0, 1.0, 3.0, 4.0],
            false
        ),
        (
            [0.0, 0.0, 2.0, 2.0, 0.0, 1.0, 1.0, 3.0],
            false
        ),
        (
            [0.0, 0.0, 4.0, 0.0, 5.0, 0.0, 3.0, 2.0],
            false
        ),
        ([2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 4.0, 4.0], true),
        ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0, 4.0], true),
        (
            [5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 4.0, 4.0],
            false
        ),
        (
            [1.0, 2.0, 1.0, 2.0, 0.0, 0.0, 4.0, 4.0],
            false
        ),
        ([1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0], true),
        (
            [1.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0, 1.0],
            false
        ),
        (
            [
                47.0,
                8.0,
                47.0000002,
                8.0,
                47.0000001,
                7.9999999,
                47.0000001,
                8.0000001,
            ],
            true
        ),
        (
            [
                47.0,
                8.0,
                47.0000001,
                8.0,
                47.0000002,
                8.0,
                47.0000003,
                8.0,
            ],
            false
        ),
        (
            [
                47.0,
                8.0,
                47.0,
                9.0,
                46.9999999,
                8.0,
                47.0000001,
                9.0,
            ],
            true
        ),
    ]
    for (p, expected) in cases {
        for rab in [false, true] {
            for rcd in [false, true] {
                let ax = if rab { p[2] } else { p[0] }
                let ay = if rab { p[3] } else { p[1] }
                let bx = if rab { p[0] } else { p[2] }
                let by = if rab { p[1] } else { p[3] }
                let cx = if rcd { p[6] } else { p[4] }
                let cy = if rcd { p[7] } else { p[5] }
                let dx = if rcd { p[4] } else { p[6] }
                let dy = if rcd { p[5] } else { p[7] }
                assert_eq(segments_intersect_inclusive(ax, ay, bx, by, cx, cy, dx, dy), expected)
                assert_eq(segments_intersect_inclusive(cx, cy, dx, dy, ax, ay, bx, by), expected)
            }
        }
    }
}

#: GeofenceUtilsTest kPointSegmentDistanceCases (both segment directions).
fn test_point_to_segment_distance_squared() -> void {
    let cases: list[list[float]] = [
        [-2.0, 3.0, 0.0, 0.0, 4.0, 0.0, 13.0],
        [6.0, 3.0, 0.0, 0.0, 4.0, 0.0, 13.0],
        [0.0, 3.0, 0.0, 0.0, 4.0, 0.0, 9.0],
        [2.0, 3.0, 0.0, 0.0, 4.0, 0.0, 9.0],
        [2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0],
        [12.0, 13.0, 10.0, 10.0, 14.0, 10.0, 9.0],
        [-1.0, -2.0, -4.0, -4.0, -4.0, 0.0, 9.0],
        [2.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        [3.0, 4.0, 1.0, 1.0, 1.0, 1.0, 13.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        [0.0, 0.0, -30.0, 85.0, 86.0, -2.0, 2500.0],
        [0.0, 0.0, -8030.0, 6085.0, 318.0, -176.0, 2500.0],
    ]
    for c in cases {
        assert_near(
            point_to_segment_distance_squared(c[0], c[1], c[2], c[3], c[4], c[5]),
            c[6],
            1e-9 * (c[6] + 1.0)
        )
        assert_near(
            point_to_segment_distance_squared(c[0], c[1], c[4], c[5], c[2], c[3]),
            c[6],
            1e-9 * (c[6] + 1.0)
        )
    }
}

fn fence_item(command: int, north: float, east: float, p1: float) -> MissionItem {
    let m = MissionItem()
    m.frame = 5
    m.command = command
    let (lat, lon) = geo.add_vector_to_global_position(REF_LAT, REF_LON, north, east)
    m.x = int(math.round(lat * 1e7))
    m.y = int(math.round(lon * 1e7))
    m.param1 = p1
    return m
}

fn mission_wp(seq: int, north: float, east: float) -> MissionItem {
    let m = MissionItem()
    m.seq = seq
    m.frame = 6
    m.command = 16
    let (lat, lon) = geo.add_vector_to_global_position(REF_LAT, REF_LON, north, east)
    m.x = int(math.round(lat * 1e7))
    m.y = int(math.round(lon * 1e7))
    m.z = 10.0
    m.param4 = math.NAN
    return m
}

fn square_fence(r: Rig) -> void {
    let fence = [
        fence_item(5001, -50.0, -50.0, 4.0),
        fence_item(5001, 50.0, -50.0, 4.0),
        fence_item(5001, 50.0, 50.0, 4.0),
        fence_item(5001, -50.0, 50.0, 4.0),
    ]
    assert_eq(r.nav.set_geofence(fence), 0)
}

#: mission_feasibility_checker.cpp with path checks: a mission whose waypoints are inside a 100 m square inclusion
#: fence but whose leg leaves it fails with "Geofence breach on path to waypoint 3" (only the first position gets the
#: full point check); a first waypoint outside fails with "Geofence violation for waypoint 1".
fn test_mission_rejected_by_fence() -> void {
    let r = Rig()
    r.land.landed = true
    square_fence(r)
    r.step()
    let _a = r.nav.set_mission(
        [mission_wp(0, 0.0, 0.0), mission_wp(1, 40.0, 40.0), mission_wp(2, 40.0, -40.0)]
    )
    r.step()
    r.step()
    assert_true(r.nav.mission_result.valid)
    let _b = r.nav.set_mission(
        [
            mission_wp(0, 0.0, 0.0),
            mission_wp(1, 40.0, 40.0),
            mission_wp(2, -40.0, 120.0),
            mission_wp(3, -40.0, 40.0),
        ]
    )
    r.step()
    r.step()
    assert_false(r.nav.mission_result.valid)
    assert_true(r.said("Geofence breach on path to waypoint 3"))
    let _c = r.nav.set_mission([mission_wp(0, 100.0, 0.0), mission_wp(1, 40.0, 40.0)])
    r.step()
    r.step()
    assert_false(r.nav.mission_result.valid)
    assert_true(r.said("Geofence violation for waypoint 1"))
}

#: A polygon breach in flight: geofence_breach_check sets geofence_custom_fence_triggered once the position leaves the
#: inclusion square, and clears it on return (no loiter latch with GF_ACTION 1).
fn test_polygon_breach_detected() -> void {
    let r = Rig()
    let _p = r.nav.params.set("GF_ACTION", 1.0)
    r.land.landed = true
    square_fence(r)
    r.step()
    assert_eq(r.nav.geofence.polygons.len(), 1)
    r.land.landed = false
    r.status.arming_state = ARMING_STATE_ARMED
    for _k in 0..5 { r.step() }
    assert_false(r.nav.geofence_result.geofence_custom_fence_triggered)
    let (lat, lon) = geo.add_vector_to_global_position(REF_LAT, REF_LON, 0.0, 60.0)
    r.gpos.lat = lat
    r.gpos.lon = lon
    for _k in 0..5 { r.step() }
    assert_true(r.nav.geofence_result.geofence_custom_fence_triggered)
    assert_false(r.nav.geofence_result.geofence_max_dist_triggered)
    assert_eq(r.nav.geofence_result.geofence_action, 1)
    r.gpos.lat = REF_LAT
    r.gpos.lon = REF_LON
    for _k in 0..5 { r.step() }
    assert_false(r.nav.geofence_result.geofence_custom_fence_triggered)
}
