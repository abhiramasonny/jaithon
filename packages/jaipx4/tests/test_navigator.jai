#: The navigator on scripted vehicle states: takeoff, a square mission, loiter at mission end, RTL, feasibility and
#: DO_REPOSITION. Expected values follow the PX4 sources each test names (src/modules/navigator at the fork's HEAD).
from std.test import assert_eq, assert_true, assert_false, assert_near
import std.math as math
import jaipx4.navgeo as geo
from jaipx4.paramstore import ParamStore
from jaipx4.navigator import Navigator
from jaipx4.nav_items import MAV_MISSION_ACCEPTED, MAV_MISSION_UNSUPPORTED, MAV_MISSION_ERROR
from jaipx4.topics import VehicleStatus, VehicleGlobalPosition, VehicleLocalPosition, HomePosition, VehicleLandDetected
from jaipx4.topics import VehicleCommand, MissionItem, PositionSetpointTriplet
from jaipx4.topics import NAV_AUTO_MISSION, NAV_AUTO_LOITER, NAV_AUTO_RTL, NAV_AUTO_TAKEOFF, ARMING_STATE_ARMED
from jaipx4.topics import SETPOINT_TYPE_POSITION, SETPOINT_TYPE_LOITER, SETPOINT_TYPE_TAKEOFF, SETPOINT_TYPE_LAND
from jaipx4.topics import SETPOINT_TYPE_IDLE

const HOME_LAT: float = 47.397742
const HOME_LON: float = 8.545594
const HOME_ALT: float = 488.0

#: A scripted vehicle: topics the navigator reads, moved by the test, one `step` per 50 ms navigator cycle.
class Sim {
    pub var nav: Navigator
    pub var params: ParamStore
    pub var now: int
    pub var status: VehicleStatus
    pub var gpos: VehicleGlobalPosition
    pub var lpos: VehicleLocalPosition
    pub var home: HomePosition
    pub var land: VehicleLandDetected
    pub var commands: list[VehicleCommand]
    pub var messages: list[tuple[int, str]]

    pub fn init(self) {
        self.params = ParamStore()
        self.nav = Navigator(self.params)
        self.now = 1000000
        self.status = VehicleStatus()
        self.status.nav_state = NAV_AUTO_LOITER
        self.gpos = VehicleGlobalPosition()
        self.gpos.lat = HOME_LAT
        self.gpos.lon = HOME_LON
        self.gpos.alt = HOME_ALT
        self.gpos.lat_lon_valid = true
        self.gpos.alt_valid = true
        self.lpos = VehicleLocalPosition()
        self.lpos.xy_global = true
        self.lpos.heading_good_for_control = true
        self.home = HomePosition()
        self.home.lat = HOME_LAT
        self.home.lon = HOME_LON
        self.home.alt = HOME_ALT
        self.home.valid_alt = true
        self.home.valid_hpos = true
        self.home.update_count = 1
        self.land = VehicleLandDetected()
        self.commands = []
        self.messages = []
    }

    #: One 50 ms cycle; returns the triplet.
    pub fn step(self) -> PositionSetpointTriplet {
        self.now += 50000
        self.status.timestamp = self.now
        self.gpos.timestamp = self.now
        let cmds = self.commands
        self.commands = []
        let t = self.nav.run(
            self.now,
            self.status,
            self.gpos,
            self.lpos,
            self.home,
            self.land,
            cmds
        )
        for m in self.nav.messages { self.messages.push(m) }
        return t
    }

    pub fn arm_flying(self) -> void {
        self.status.arming_state = ARMING_STATE_ARMED
        self.status.takeoff_time = 1
        self.land.landed = false
        self.land.maybe_landed = false
        self.land.ground_contact = false
    }

    #: Put the vehicle `north`/`east` metres from Home at `alt_rel` metres above it.
    pub fn place(self, north: float, east: float, alt_rel: float) -> void {
        let (lat, lon) = geo.add_vector_to_global_position(HOME_LAT, HOME_LON, north, east)
        self.gpos.lat = lat
        self.gpos.lon = lon
        self.gpos.alt = HOME_ALT + alt_rel
    }

    pub fn said(self, severity: int, text: str) -> bool {
        for (s, t) in self.messages {
            if s == severity and t == text { return true }
        }
        return false
    }
}

fn wp(
    seq: int,
    command: int,
    north: float,
    east: float,
    alt: float,
    p2: float = 0.0
) -> MissionItem {
    let m = MissionItem()
    m.seq = seq
    m.frame = 6
    m.command = command
    let (lat, lon) = geo.add_vector_to_global_position(HOME_LAT, HOME_LON, north, east)
    m.x = int(math.round(lat * 1e7))
    m.y = int(math.round(lon * 1e7))
    m.z = alt
    m.param2 = p2
    m.param4 = math.NAN
    return m
}

fn latlon(north: float, east: float) -> tuple[float, float] {
    let (lat, lon) = geo.add_vector_to_global_position(HOME_LAT, HOME_LON, north, east)
    return (float(int(math.round(lat * 1e7))) * 1e-7, float(int(math.round(lon * 1e7))) * 1e-7)
}

fn square_mission(with_land: bool) -> list[MissionItem] {
    var items = [
        wp(0, 16, 0.0, 0.0, 5.0, 1.0),
        wp(1, 16, 10.0, 0.0, 5.0, 1.0),
        wp(2, 16, 10.0, 10.0, 5.0, 1.0),
        wp(3, 16, 0.0, 10.0, 5.0, 1.0),
    ]
    if with_land { items.push(wp(4, 21, 5.0, 5.0, 0.0)) }
    return items
}

#: Takeoff mode, default altitude: takeoff.cpp set_takeoff_position (MIS_TAKEOFF_ALT 2.5 above the current altitude,
#: "Using default takeoff altitude"), mission_block.cpp reached check (above alt minus NAV_MC_ALT_RAD), then a loiter
#: at the takeoff setpoint and mode_completed.
fn test_takeoff_default_altitude() -> void {
    let s = Sim()
    s.status.arming_state = ARMING_STATE_ARMED
    s.status.nav_state = NAV_AUTO_TAKEOFF
    var t = s.step()
    assert_true(s.said(6, "Using default takeoff altitude: 2.5 m"))
    assert_eq(t.current.type_, SETPOINT_TYPE_TAKEOFF)
    assert_true(t.current.valid)
    assert_false(t.previous.valid)
    assert_false(t.next.valid)
    assert_near(t.current.alt, 490.5, 1e-9)
    assert_near(t.current.lat, HOME_LAT, 1e-12)
    assert_near(t.current.acceptance_radius, 10.0, 1e-9)
    assert_true(math.is_nan(t.current.yaw))
    s.land.landed = false
    s.land.maybe_landed = false
    s.gpos.alt = 489.6
    t = s.step()
    assert_false(s.nav.mission_result.finished)
    s.gpos.alt = 489.8
    t = s.step()
    assert_true(s.nav.mission_result.finished)
    assert_eq(t.current.type_, SETPOINT_TYPE_LOITER)
    assert_near(t.current.alt, 490.5, 1e-9)
    assert_eq(s.nav.modes_completed.len(), 1)
    assert_eq(s.nav.modes_completed[0].nav_state, NAV_AUTO_TAKEOFF)
}

#: Takeoff mode after VEHICLE_CMD_NAV_TAKEOFF: navigator_main.cpp fills the takeoff triplet from param5-7 and Takeoff
#: uses param7 as the AMSL target without the default-altitude message.
fn test_takeoff_commanded_altitude() -> void {
    let s = Sim()
    s.status.arming_state = ARMING_STATE_ARMED
    s.commands.push(
        VehicleCommand(22, [math.NAN, math.NAN, math.NAN, math.NAN, math.NAN, math.NAN, 498.0])
    )
    let _a = s.step()
    s.status.nav_state = NAV_AUTO_TAKEOFF
    let t = s.step()
    assert_false(s.said(6, "Using default takeoff altitude: 2.5 m"))
    assert_eq(t.current.type_, SETPOINT_TYPE_TAKEOFF)
    assert_near(t.current.alt, 498.0, 1e-9)
    assert_near(t.current.lat, HOME_LAT, 1e-12)
    assert_false(s.nav.takeoff_triplet.current.valid)
}

fn start_mission(s: Sim, with_land: bool) -> void {
    assert_eq(s.nav.set_mission(square_mission(with_land)), MAV_MISSION_ACCEPTED)
    let _a = s.step()
    let _b = s.step()
    assert_true(s.nav.mission_result.valid)
    s.status.arming_state = ARMING_STATE_ARMED
    s.status.nav_state = NAV_AUTO_MISSION
}

fn assert_wp(sp: any, north: float, east: float, alt: float, kind: int) -> void {
    let (lat, lon) = latlon(north, east)
    assert_true(sp.valid)
    assert_eq(sp.type_, kind)
    assert_near(sp.lat, lat, 1e-12)
    assert_near(sp.lon, lon, 1e-12)
    assert_near(sp.alt, alt, 1e-6)
}

#: The square mission with a land item: mission.cpp handleTakeoff inserts a CLIMB work item ("Climb to 5.0 meters above
#: home", TAKEOFF at the current position, not reported as reached), then each waypoint becomes current with the
#: previous and next position items (setActiveMissionItems), the item's 1 m acceptance radius, seq_reached and
#: seq_current advance (set_mission_item_reached / set_mission_result), the land item within NAV_ACC_RAD of the last
#: waypoint needs no MOVE_TO_LAND, and landing ends with "Mission finished, landed" and finished (the IDLE end item
#: is not a position item, so mission_item_to_position_setpoint leaves the LAND setpoint in place).
fn test_square_mission_with_land() -> void {
    let s = Sim()
    start_mission(s, true)
    var t = s.step()
    assert_true(s.said(6, "Executing Mission"))
    assert_true(s.said(6, "Climb to 5.0 meters above home"))
    assert_eq(t.current.type_, SETPOINT_TYPE_TAKEOFF)
    assert_near(t.current.alt, 493.0, 1e-6)
    assert_near(t.current.lat, HOME_LAT, 1e-12)
    assert_wp(t.next, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_eq(s.nav.mission_result.seq_current, 0)
    assert_eq(s.nav.mission_result.seq_total, 5)
    s.arm_flying()
    s.place(0.0, 0.0, 4.3)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, -1)
    assert_wp(t.current, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_near(t.current.acceptance_radius, 1.0, 1e-9)
    assert_eq(t.previous.type_, SETPOINT_TYPE_TAKEOFF)
    assert_wp(t.next, 10.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(0.0, 0.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 0)
    assert_eq(s.nav.mission_result.seq_current, 1)
    assert_wp(t.previous, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.current, 10.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.next, 10.0, 10.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(8.8, 0.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_current, 1)
    s.place(9.5, 0.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 1)
    assert_wp(t.current, 10.0, 10.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.next, 0.0, 10.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(10.0, 10.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 2)
    assert_wp(t.current, 0.0, 10.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.next, 5.0, 5.0, 488.0, SETPOINT_TYPE_LAND)
    s.place(0.0, 10.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 3)
    assert_eq(s.nav.mission_result.seq_current, 4)
    assert_wp(t.previous, 0.0, 10.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.current, 5.0, 5.0, 488.0, SETPOINT_TYPE_LAND)
    assert_false(t.next.valid)
    assert_false(s.nav.mission_result.finished)
    s.place(5.0, 5.0, 0.0)
    s.land.landed = true
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 4)
    assert_true(s.nav.mission_result.finished)
    assert_true(s.said(6, "Mission finished, landed"))
    assert_wp(t.current, 5.0, 5.0, 488.0, SETPOINT_TYPE_LAND)
    assert_eq(s.nav.modes_completed.len(), 1)
    assert_eq(s.nav.modes_completed[0].nav_state, NAV_AUTO_MISSION)
}

#: Without a land item, advance_mission ends with "Mission finished, loitering" and setEndOfMissionItems loiters at the
#: last position setpoint (mission_base.cpp).
fn test_mission_end_loiters_without_land() -> void {
    let s = Sim()
    start_mission(s, false)
    let _a = s.step()
    s.arm_flying()
    s.place(0.0, 0.0, 5.0)
    let _b = s.step()
    for (n, e) in [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)] {
        s.place(n, e, 5.0)
        let _c = s.step()
    }
    s.place(0.0, 10.0, 5.0)
    let t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 3)
    assert_true(s.nav.mission_result.finished)
    assert_true(s.said(6, "Mission finished, loitering"))
    assert_wp(t.current, 0.0, 10.0, 493.0, SETPOINT_TYPE_LOITER)
    assert_false(t.previous.valid)
    assert_false(t.next.valid)
}

#: RTL_TYPE 0 from 100 m out at 10 m (rtl.cpp computeReturnAltitude: beyond RTL_MIN_DIST the cone gives
#: RTL_RETURN_ALT 30 above Home; rtl_direct.cpp: CLIMBING on a LOITER_TO_ALT whose setpoint starts at the current
#: altitude, MOVE_TO_LOITER over Home, then with RTL_LAND_DELAY 0 straight to LAND, IDLE once landed).
fn test_rtl_from_distance() -> void {
    let s = Sim()
    s.arm_flying()
    s.place(100.0, 0.0, 10.0)
    let _a = s.step()
    s.status.nav_state = NAV_AUTO_RTL
    var t = s.step()
    assert_true(s.said(6, "Return: start return at 518 m (30 m above destination)"))
    assert_eq(t.current.type_, SETPOINT_TYPE_LOITER)
    assert_near(t.current.alt, 498.0, 1e-6)
    t = s.step()
    assert_near(t.current.alt, 518.0, 1e-6)
    s.place(100.0, 0.0, 29.5)
    t = s.step()
    assert_wp(t.current, 0.0, 0.0, 518.0, SETPOINT_TYPE_POSITION)
    assert_true(t.previous.valid)
    assert_eq(t.previous.type_, SETPOINT_TYPE_LOITER)
    s.place(5.0, 0.0, 30.0)
    t = s.step()
    assert_true(s.said(6, "Return: land at destination"))
    assert_eq(t.current.type_, SETPOINT_TYPE_LAND)
    assert_near(t.current.alt, 488.0, 1e-6)
    assert_near(t.current.lat, HOME_LAT, 1e-12)
    assert_true(s.nav.rtl.is_landing())
    s.land.landed = true
    t = s.step()
    assert_eq(s.nav.modes_completed.len(), 1)
    assert_eq(s.nav.modes_completed[0].nav_state, NAV_AUTO_RTL)
}

#: With RTL_LAND_DELAY 2 s rtl_direct.cpp runs LOITER_DOWN to RTL_DESCEND_ALT (next setpoint LAND at Home),
#: LOITER_HOLD for the delay, MOVE_TO_LAND_HOVER, then LAND.
fn test_rtl_descend_and_land_delay() -> void {
    let s = Sim()
    let _p = s.params.set("RTL_LAND_DELAY", 2.0)
    s.arm_flying()
    s.place(100.0, 0.0, 40.0)
    let _a = s.step()
    s.status.nav_state = NAV_AUTO_RTL
    var t = s.step()
    assert_true(s.said(6, "Return: start return at 528 m (40 m above destination)"))
    assert_wp(t.current, 0.0, 0.0, 528.0, SETPOINT_TYPE_POSITION)
    s.place(0.0, 0.0, 40.0)
    t = s.step()
    assert_eq(t.current.type_, SETPOINT_TYPE_LOITER)
    assert_near(t.current.alt, 528.0, 1e-6)
    assert_true(t.next.valid)
    assert_eq(t.next.type_, SETPOINT_TYPE_LAND)
    t = s.step()
    assert_near(t.current.alt, 498.0, 1e-6)
    s.place(0.0, 0.0, 10.0)
    t = s.step()
    assert_eq(t.current.type_, SETPOINT_TYPE_LOITER)
    assert_near(t.current.alt, 498.0, 1e-6)
    let hold_start = s.now
    var steps = 0
    while t.current.type_ == SETPOINT_TYPE_LOITER and steps < 100 {
        t = s.step()
        steps += 1
    }
    assert_near(float(s.now - hold_start), 2100000.0, 50001.0)
    assert_wp(t.current, 0.0, 0.0, 498.0, SETPOINT_TYPE_POSITION)
    t = s.step()
    assert_eq(t.current.type_, SETPOINT_TYPE_LAND)
    assert_near(t.current.alt, 488.0, 1e-6)
}

#: MIS_DIST_1WP only warns: FeasibilityChecker::doCommonChecks ignores checkHorizontalDistanceToFirstWaypoint's
#: result (and FeasibilityCheckerTest.check_dist_first_waypoint expects a pass at 501 m with a 500 m limit).
fn test_feasibility_first_waypoint_far_only_warns() -> void {
    let s = Sim()
    let _p = s.params.set("MIS_DIST_1WP", 100.0)
    assert_eq(s.nav.set_mission([wp(0, 16, 200.0, 0.0, 5.0)]), MAV_MISSION_ACCEPTED)
    let _a = s.step()
    let _b = s.step()
    assert_true(s.said(2, "First waypoint far away from home: 199m. Correct mission loaded?"))
    assert_true(s.nav.mission_result.valid)
}

#: MIS_TKO_LAND_REQ 1 without a takeoff item (FeasibilityChecker::checkTakeoffLandAvailable and
#: FeasibilityCheckerTest.check_takeoff_land_requirements).
fn test_feasibility_takeoff_required() -> void {
    let s = Sim()
    let _p = s.params.set("MIS_TKO_LAND_REQ", 1.0)
    let _r = s.nav.set_mission(square_mission(true))
    let _a = s.step()
    let _b = s.step()
    assert_true(s.said(2, "Mission rejected: Takeoff waypoint required."))
    assert_false(s.nav.mission_result.valid)
    assert_true(s.nav.mission_result.warning)
}

#: Invalid items: an unknown command is refused by the mission manager's parser (MAV_MISSION_UNSUPPORTED), a fence
#: item in a mission with MAV_MISSION_ERROR (mavlink_mission.cpp), a landing first item while landed and a takeoff
#: after a waypoint by FeasibilityChecker (FeasibilityCheckerTest.mission_item_validity, check_takeoff).
fn test_feasibility_invalid_commands() -> void {
    let s = Sim()
    assert_eq(s.nav.set_mission([wp(0, 999, 0.0, 0.0, 5.0)]), MAV_MISSION_UNSUPPORTED)
    assert_eq(s.nav.set_mission([wp(0, 5003, 0.0, 0.0, 5.0)]), MAV_MISSION_ERROR)
    let _r = s.nav.set_mission([wp(0, 21, 0.0, 0.0, 0.0)])
    let _a = s.step()
    let _b = s.step()
    assert_true(s.said(2, "Mission rejected: starts with landing"))
    assert_false(s.nav.mission_result.valid)
    let _r2 = s.nav.set_mission([wp(0, 16, 0.0, 0.0, 5.0), wp(1, 22, 0.0, 0.0, 5.0)])
    let _c = s.step()
    assert_true(s.said(2, "Mission rejected: takeoff not first waypoint item"))
    assert_false(s.nav.mission_result.valid)
}

#: DO_REPOSITION in Hold (navigator_main.cpp fills the reposition triplet, loiter.cpp applies it within 500 ms):
#: current becomes a LOITER at the target with NAV_ACC_RAD, previous the vehicle position, next invalid.
fn test_do_reposition() -> void {
    let s = Sim()
    s.arm_flying()
    s.place(0.0, 0.0, 10.0)
    let _a = s.step()
    let _b = s.step()
    let (lat, lon) = geo.add_vector_to_global_position(HOME_LAT, HOME_LON, 50.0, 20.0)
    s.commands.push(VehicleCommand(192, [-1.0, 1.0, 0.0, math.NAN, lat, lon, 505.0]))
    let t = s.step()
    assert_true(t.current.valid)
    assert_eq(t.current.type_, SETPOINT_TYPE_LOITER)
    assert_near(t.current.lat, lat, 1e-12)
    assert_near(t.current.lon, lon, 1e-12)
    assert_near(t.current.alt, 505.0, 1e-9)
    assert_near(t.current.acceptance_radius, 10.0, 1e-9)
    assert_near(t.current.cruising_speed, -1.0, 1e-9)
    assert_near(t.previous.lat, HOME_LAT, 1e-12)
    assert_near(t.previous.alt, 498.0, 1e-9)
    assert_false(t.next.valid)
    assert_false(s.nav.reposition_triplet.current.valid)
}

#: DO_SET_MISSION_CURRENT (navigator_main.cpp: ACCEPTED in range, FAILED out of range, DENIED for a non-boolean
#: param2) and DO_CHANGE_SPEED, which navigator acknowledges and applies to the cruising speed.
fn test_mission_current_and_speed_commands() -> void {
    let s = Sim()
    let _r = s.nav.set_mission(square_mission(true))
    let _a = s.step()
    let _b = s.step()
    s.commands.push(VehicleCommand(224, [2.0, 0.0]))
    s.commands.push(VehicleCommand(224, [9.0, 0.0]))
    s.commands.push(VehicleCommand(224, [1.0, 0.5]))
    s.commands.push(VehicleCommand(178, [1.0, 3.0, -1.0]))
    let _c = s.step()
    let acks = s.nav.acks
    assert_eq(acks.len(), 4)
    assert_eq(acks[0].result, 0)
    assert_eq(acks[1].result, 4)
    assert_eq(acks[2].result, 2)
    assert_eq(acks[3].result, 0)
    assert_eq(s.nav.mission.mission.current_seq, 2)
    assert_near(s.nav.get_cruising_speed(), 3.0, 1e-9)
}

#: A GF_MAX_HOR_DIST breach with GF_ACTION 2 (navigator_main.cpp geofence_breach_check every 200 ms with a fresh
#: global position): max_dist triggered, the action reported, and a loiter reposition that Hold flies at once. The
#: vehicle is still within NAV_ACC_RAD plus NAV_LOITER_RAD of its earlier hold point, so is_established_on_loiter keeps
#: that centre and only the altitude is the breach position's.
fn test_geofence_max_distance_breach() -> void {
    let s = Sim()
    let _p = s.params.set("GF_MAX_HOR_DIST", 50.0)
    s.arm_flying()
    s.place(40.0, 0.0, 10.0)
    for _k in 0..5 { let _a = s.step() }
    assert_false(s.nav.geofence_result.geofence_max_dist_triggered)
    s.place(60.0, 0.0, 10.0)
    var t = s.step()
    for _k in 0..4 {
        if not s.nav.geofence_result.geofence_max_dist_triggered { t = s.step() }
    }
    let r = s.nav.geofence_result
    assert_true(r.geofence_max_dist_triggered)
    assert_false(r.geofence_max_alt_triggered)
    assert_false(r.geofence_custom_fence_triggered)
    assert_eq(r.geofence_action, 2)
    t = s.step()
    let (hold_lat, _hold_lon) = geo.add_vector_to_global_position(HOME_LAT, HOME_LON, 40.0, 0.0)
    assert_eq(t.current.type_, SETPOINT_TYPE_LOITER)
    assert_near(t.current.lat, hold_lat, 1e-12)
    assert_near(t.current.alt, 498.0, 1e-9)
    assert_near(t.current.loiter_radius, 80.0, 1e-9)
}

fn upload(s: Sim, items: list[MissionItem]) -> void {
    assert_eq(s.nav.set_mission(items), MAV_MISSION_ACCEPTED)
    let _a = s.step()
    let _b = s.step()
    assert_true(s.nav.mission_result.valid)
}

#: A land item 40 m away with a 90 deg yaw: mission_base.cpp handleLanding first inserts MOVE_TO_LAND (a position
#: setpoint over the land point at the held altitude and the LAND item next; previous is reset, then restored to the
#: old current because the restore check reads the old work item type), then ALIGN_TO_LAND at the
#: commanded yaw, accepted within MIS_YAW_ERR (mission_block.cpp, test_mission_block_yaw.cpp
#: HeadingIsAcceptedWhenReached), then the LAND setpoint.
fn test_mission_move_to_land_and_align() -> void {
    let s = Sim()
    let land = wp(1, 21, 40.0, 0.0, 0.0)
    land.param4 = 90.0
    upload(s, [wp(0, 16, 0.0, 0.0, 5.0), land])
    s.arm_flying()
    s.place(0.0, 0.0, 5.0)
    s.status.nav_state = NAV_AUTO_MISSION
    var t = s.step()
    assert_false(s.said(6, "Climb to 5.0 meters above home"))
    assert_wp(t.current, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    t = s.step()
    assert_true(s.nav.triplet_published)
    assert_eq(s.nav.mission_result.seq_reached, 0)
    assert_wp(t.current, 40.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.previous, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.next, 40.0, 0.0, 488.0, SETPOINT_TYPE_LAND)
    assert_true(math.is_nan(t.current.yaw))
    s.place(40.0, 0.0, 5.0)
    s.lpos.heading = 0.0
    t = s.step()
    assert_true(s.nav.triplet_published)
    assert_wp(t.current, 40.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_near(t.current.yaw, 1.5707963267948966, 1e-9)
    let _c = s.step()
    assert_eq(s.nav.mission.work_item_type, 3)
    s.lpos.heading = 1.55
    t = s.step()
    assert_true(s.nav.triplet_published)
    assert_wp(t.current, 40.0, 0.0, 488.0, SETPOINT_TYPE_LAND)
    assert_near(t.current.yaw, 1.5707963267948966, 1e-9)
}

#: MIS_YAW_TMT: a heading not reached within 10 s of the item being commanded is given up unless forced
#: (mission_block.cpp; test_mission_block_yaw.cpp ContinuesWithoutHeadingAfterTimeout).
fn test_mission_yaw_timeout() -> void {
    let s = Sim()
    let w0 = wp(0, 16, 0.0, 0.0, 5.0)
    w0.param4 = 90.0
    upload(s, [w0, wp(1, 16, 20.0, 0.0, 5.0)])
    s.arm_flying()
    s.place(0.0, 0.0, 5.0)
    s.lpos.heading = 0.0
    s.status.nav_state = NAV_AUTO_MISSION
    var t = s.step()
    let start = s.now
    var steps = 0
    while s.nav.mission_result.seq_reached != 0 and steps < 400 {
        t = s.step()
        steps += 1
    }
    assert_eq(s.nav.mission_result.seq_reached, 0)
    let waited = s.now - start
    assert_true(waited > 10000000 and waited <= 10150000)
    assert_wp(t.current, 20.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
}

#: An explicit takeoff item and a 2 s hold: the CLIMB work item turns the takeoff into a waypoint without reporting it
#: (mission.cpp handleTakeoff), a waypoint with a hold time invalidates next for braking (setActiveMissionItems) and is
#: reported only after param1 seconds inside the acceptance radius (get_time_inside).
fn test_mission_takeoff_item_and_hold_time() -> void {
    let s = Sim()
    let hold = wp(1, 16, 10.0, 0.0, 5.0)
    hold.param1 = 2.0
    upload(s, [wp(0, 22, 0.0, 0.0, 5.0), hold, wp(2, 16, 20.0, 0.0, 5.0)])
    s.status.arming_state = ARMING_STATE_ARMED
    s.status.nav_state = NAV_AUTO_MISSION
    var t = s.step()
    assert_true(s.said(6, "Climb to 5.0 meters above home"))
    assert_eq(t.current.type_, SETPOINT_TYPE_TAKEOFF)
    s.arm_flying()
    s.place(0.0, 0.0, 4.5)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, -1)
    assert_wp(t.current, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(0.0, 0.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 0)
    assert_wp(t.current, 10.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_false(t.next.valid)
    s.place(10.0, 0.0, 5.0)
    let start = s.now
    while s.nav.mission_result.seq_reached != 1 and s.now - start < 5000000 { t = s.step() }
    assert_true(s.now - start >= 2000000 and s.now - start <= 2150000)
    assert_wp(t.current, 20.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
}

fn jump_item(seq: int, target: float, repeat: float) -> MissionItem {
    let m = MissionItem()
    m.seq = seq
    m.frame = 2
    m.command = 177
    m.param1 = target
    m.param2 = repeat
    return m
}

#: DO_JUMP repeat 1 (mission_base.cpp getNonJumpItem): next looks through the active jump, the jump is counted with
#: item_do_jump_changed/remaining in mission_result, the second pass skips it, and the counter resets at mission end.
fn test_mission_do_jump() -> void {
    let s = Sim()
    upload(
        s,
        [
            wp(0, 16, 0.0, 0.0, 5.0),
            wp(1, 16, 20.0, 0.0, 5.0),
            jump_item(2, 0.0, 1.0),
            wp(3, 16, 40.0, 0.0, 5.0),
        ]
    )
    s.arm_flying()
    s.place(0.0, 0.0, 5.0)
    s.status.nav_state = NAV_AUTO_MISSION
    var t = s.step()
    t = s.step()
    assert_wp(t.current, 20.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    assert_wp(t.next, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(20.0, 0.0, 5.0)
    t = s.step()
    let r = s.nav.mission_result
    assert_true(r.item_do_jump_changed)
    assert_eq(r.item_changed_index, 2)
    assert_eq(r.item_do_jump_remaining, 0)
    assert_eq(r.seq_current, 0)
    assert_eq(s.nav.mission_store[2].do_jump_current_count, 1)
    assert_wp(t.current, 0.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(0.0, 0.0, 5.0)
    t = s.step()
    assert_wp(t.next, 40.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(20.0, 0.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_current, 3)
    assert_wp(t.current, 40.0, 0.0, 493.0, SETPOINT_TYPE_POSITION)
    s.place(40.0, 0.0, 5.0)
    t = s.step()
    assert_true(s.nav.mission_result.finished)
    assert_eq(s.nav.mission_store[2].do_jump_current_count, 0)
}

#: Land mode (land.cpp): a LAND setpoint at the multicopter braking point (Navigator::preproject_stop_point with
#: MPC_ACC_HOR 3 and MPC_JERK_AUTO: v (v / 2a + 0.6)) at altitude 0, finished and mode_completed once landed.
fn test_land_mode() -> void {
    let s = Sim()
    s.arm_flying()
    s.place(0.0, 0.0, 10.0)
    s.lpos.vx = 2.0
    s.status.nav_state = 18
    var t = s.step()
    let (lat, lon) = geo.waypoint_from_heading_and_distance(
        s.gpos.lat,
        s.gpos.lon,
        0.0,
        2.0 * (2.0 / 6.0 + 0.6)
    )
    assert_eq(t.current.type_, SETPOINT_TYPE_LAND)
    assert_near(t.current.lat, lat, 1e-12)
    assert_near(t.current.lon, lon, 1e-12)
    assert_near(t.current.alt, 0.0, 0.0)
    assert_false(s.nav.mission_result.finished)
    s.land.landed = true
    t = s.step()
    assert_true(s.nav.mission_result.finished)
    assert_eq(s.nav.modes_completed[0].nav_state, 18)
}

#: Hold entered in flight (loiter.cpp set_loiter_position): a multicopter loiters at its braking point at the current
#: altitude with NAV_LOITER_RAD and NAV_ACC_RAD, previous and next invalid.
fn test_hold_at_braking_point() -> void {
    let s = Sim()
    s.arm_flying()
    s.place(0.0, 0.0, 10.0)
    s.lpos.vy = 3.0
    let t = s.step()
    let (lat, lon) = geo.waypoint_from_heading_and_distance(
        s.gpos.lat,
        s.gpos.lon,
        math.atan2(3.0, 0.0),
        3.0 * (3.0 / 6.0 + 0.6)
    )
    assert_eq(t.current.type_, SETPOINT_TYPE_LOITER)
    assert_near(t.current.lat, lat, 1e-12)
    assert_near(t.current.lon, lon, 1e-12)
    assert_near(t.current.alt, 498.0, 1e-9)
    assert_near(t.current.loiter_radius, 80.0, 1e-9)
    assert_near(t.current.acceptance_radius, 10.0, 1e-9)
    assert_false(t.previous.valid)
    assert_false(t.next.valid)
}

fn rtl_item(seq: int) -> MissionItem {
    let m = MissionItem()
    m.seq = seq
    m.frame = 2
    m.command = 20
    return m
}

#: A mission ending in NAV_RETURN_TO_LAUNCH (MAV_FRAME_MISSION, x = y = z = 0, QGroundControl's plan): the item is
#: issued as a vehicle_command 20 and completes at once (mission_block.cpp), the mission ends loitering, and once the
#: commander switches to Return, RTL_TYPE 0 flies to Home and lands (rtl_direct.cpp).
fn test_mission_ending_in_rtl_item() -> void {
    let s = Sim()
    upload(s, [wp(0, 22, 0.0, 0.0, 5.0), wp(1, 16, 20.0, 0.0, 5.0, 1.0), rtl_item(2)])
    s.status.arming_state = ARMING_STATE_ARMED
    s.status.nav_state = NAV_AUTO_MISSION
    var t = s.step()
    s.arm_flying()
    s.place(0.0, 0.0, 5.0)
    t = s.step()
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 0)
    s.place(20.0, 0.0, 5.0)
    t = s.step()
    assert_eq(s.nav.mission_result.seq_reached, 1)
    var rtl_cmd = false
    for c in s.nav.commands_out {
        if c.command == 20 { rtl_cmd = true }
    }
    assert_true(rtl_cmd)
    for _k in 0..3 { t = s.step() }
    assert_true(s.nav.mission_result.finished)
    s.status.nav_state = NAV_AUTO_RTL
    t = s.step()
    assert_true(s.said(6, "Return: start return at 518 m (30 m above destination)"))
    for _k in 0..3 { t = s.step() }
    s.place(20.0, 0.0, 30.0)
    t = s.step()
    t = s.step()
    assert_wp(t.current, 0.0, 0.0, 518.0, SETPOINT_TYPE_POSITION)
    s.place(0.0, 0.0, 30.0)
    t = s.step()
    assert_eq(t.current.type_, SETPOINT_TYPE_LAND)
    s.land.landed = true
    t = s.step()
    assert_eq(s.nav.modes_completed[0].nav_state, NAV_AUTO_RTL)
}
