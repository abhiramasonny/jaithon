#: PX4's navigator module (navigator_main.cpp): picks the mode for vehicle_status.nav_state, handles vehicle
#: commands, checks the geofence, and publishes the position setpoint triplet and mission_result.
import std.math as math
import .ieee as ie
import .navgeo as geo
from .paramstore import ParamStore
from .mission_block import zero_command, zero_setpoint, FLT_EPSILON, DBL_EPSILON, VTOL_STATE_MC
from .nav_items import NavItem, parse_mission_item, crc32_for_mission_item, MAV_MISSION_ACCEPTED, MAV_MISSION_ERROR
from .nav_items import NAV_CMD_LAND, NAV_CMD_VTOL_LAND, NAV_CMD_DO_LAND_START, NAV_CMD_RALLY_POINT, NAV_CMD_DO_VTOL_TRANSITION
from .nav_items import NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION, NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION
from .nav_items import NAV_CMD_FENCE_CIRCLE_INCLUSION, NAV_CMD_FENCE_CIRCLE_EXCLUSION, NAV_CMD_IMAGE_START_CAPTURE
from .nav_items import NAV_CMD_IMAGE_STOP_CAPTURE, NAV_CMD_SET_CAMERA_MODE, NAV_CMD_SET_CAMERA_SOURCE, NAV_CMD_VIDEO_START_CAPTURE
from .nav_items import NAV_CMD_VIDEO_STOP_CAPTURE, NAV_CMD_DO_DIGICAM_CONTROL, NAV_CMD_DO_TRIGGER_CONTROL
from .nav_items import NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW, NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE
from .geofence import Geofence, FencePoint
from .mission import MissionMode
from .nav_modes import Takeoff, Loiter, Land
from .rtl import Rtl
from .topics import MissionItem, Mission, MissionResult, PositionSetpoint, PositionSetpointTriplet, VehicleCommand
from .topics import VehicleCommandAck, ModeCompleted, GeofenceResult, NavigatorMissionItem, VehicleRoi, VehicleStatus
from .topics import VehicleGlobalPosition, VehicleLocalPosition, HomePosition, VehicleLandDetected
from .topics import NAV_AUTO_MISSION, NAV_AUTO_LOITER, NAV_AUTO_RTL, NAV_AUTO_TAKEOFF, NAV_AUTO_LAND, NAV_DESCEND
from .topics import ARMING_STATE_ARMED, SETPOINT_TYPE_IDLE, SETPOINT_TYPE_LOITER, SETPOINT_TYPE_TAKEOFF
from .topics import VEHICLE_TYPE_ROTARY_WING, VEHICLE_TYPE_FIXED_WING, GF_ACTION_NONE, GF_ACTION_WARN, GF_ACTION_LOITER
from .topics import VEHICLE_CMD_RESULT_ACCEPTED, VEHICLE_CMD_RESULT_DENIED, VEHICLE_CMD_RESULT_FAILED
from .topics import VEHICLE_CMD_RESULT_CANCELLED, ROI_NONE, ROI_WPNEXT, ROI_LOCATION, TAKEOFF_STATE_UNINITIALIZED

pub const VEHICLE_CMD_NAV_TAKEOFF: int = 22
pub const VEHICLE_CMD_NAV_ROI: int = 80
pub const VEHICLE_CMD_DO_CHANGE_SPEED: int = 178
pub const VEHICLE_CMD_DO_CHANGE_ALTITUDE: int = 186
pub const VEHICLE_CMD_DO_LAND_START: int = 189
pub const VEHICLE_CMD_DO_GO_AROUND: int = 191
pub const VEHICLE_CMD_DO_REPOSITION: int = 192
pub const VEHICLE_CMD_DO_SET_ROI_LOCATION: int = 195
pub const VEHICLE_CMD_DO_SET_ROI_WPNEXT_OFFSET: int = 196
pub const VEHICLE_CMD_DO_SET_ROI_NONE: int = 197
pub const VEHICLE_CMD_DO_SET_ROI: int = 201
pub const VEHICLE_CMD_DO_AUTOTUNE_ENABLE: int = 212
pub const VEHICLE_CMD_DO_SET_MISSION_CURRENT: int = 224
pub const VEHICLE_CMD_MISSION_START: int = 300
pub const VEHICLE_CMD_DO_VTOL_TRANSITION: int = 3000
pub const VEHICLE_CMD_GUIDED_CHANGE_HEADING: int = 43002
const ORB_QUEUE_LENGTH: int = 8
const GEOFENCE_CHECK_INTERVAL_US: int = 200000
const GIMBAL_MANAGER_FLAGS_NEUTRAL: float = 8.0
const DEG_TO_RAD: float = 0.017453292519943295

#: The navigator: call `run` on every global position update (about 20 Hz) with the latest topics.
pub class Navigator {
    pub var params: ParamStore
    pub var now: int
    pub var status: VehicleStatus
    pub var gpos: VehicleGlobalPosition
    pub var lpos: VehicleLocalPosition
    pub var home: HomePosition
    pub var land_detected: VehicleLandDetected
    pub var takeoff_state: int
    pub var pos_sp_triplet: PositionSetpointTriplet
    pub var reposition_triplet: PositionSetpointTriplet
    pub var takeoff_triplet: PositionSetpointTriplet
    pub var mission_result_state: MissionResult
    pub var geofence_result: GeofenceResult
    pub var vroi: VehicleRoi
    pub var navigator_mission_item: NavigatorMissionItem
    pub var mission_topic: Mission
    pub var mission_generation: int
    pub var mission_store: list[NavItem]
    pub var mission_raw: list[MissionItem]
    pub var fence_points: list[FencePoint]
    pub var fence_raw: list[MissionItem]
    pub var fence_id: int
    pub var rally_store: list[NavItem]
    pub var rally_raw: list[MissionItem]
    pub var rally_id: int
    pub var geofence: Geofence
    pub var mission: MissionMode
    pub var loiter: Loiter
    pub var rtl: Rtl
    pub var takeoff: Takeoff
    pub var land: Land
    pub var modes: list[any]
    pub var navigation_mode: any
    pub var commands_out: list[VehicleCommand]
    pub var acks: list[VehicleCommandAck]
    pub var messages: list[tuple[int, str]]
    pub var message_log: list[tuple[int, str]]
    pub var modes_completed: list[ModeCompleted]
    pub var triplet_published: bool
    pub var triplet: PositionSetpointTriplet
    pub var mission_result_published: bool
    pub var mission_result: MissionResult
    pub var hagl_failure_nav_state: int
    var cmd_queue: list[VehicleCommand]
    var wait_for_vehicle_status_timestamp: int
    var pos_sp_triplet_updated: bool
    var mission_result_updated: bool
    var pos_sp_triplet_published_invalid_once: bool
    var cruising_speed_current_mode: float
    var mission_throttle: float
    var is_capturing_images: bool
    var gimbal_neutral_activation_time: int
    var last_geofence_check: int
    var time_loitering_after_gf_breach: int
    var geofence_reposition_sent: bool
    var seen_mission_generation: int
    var seen_geofence_id: int

    pub fn init(self, params: ParamStore) {
        self.params = params
        self.now = 0
        self.status = VehicleStatus()
        self.gpos = VehicleGlobalPosition()
        self.lpos = VehicleLocalPosition()
        self.home = HomePosition()
        self.land_detected = VehicleLandDetected()
        self.takeoff_state = TAKEOFF_STATE_UNINITIALIZED
        self.pos_sp_triplet = PositionSetpointTriplet()
        self.reposition_triplet = PositionSetpointTriplet()
        self.takeoff_triplet = PositionSetpointTriplet()
        for t in [self.pos_sp_triplet, self.reposition_triplet, self.takeoff_triplet] {
            t.previous = zero_setpoint()
            t.current = zero_setpoint()
            t.next = zero_setpoint()
        }
        self.mission_result_state = MissionResult()
        self.mission_result_state.seq_reached = 0
        self.geofence_result = GeofenceResult()
        self.vroi = VehicleRoi()
        self.navigator_mission_item = NavigatorMissionItem()
        self.mission_topic = Mission()
        self.mission_generation = 0
        self.mission_store = []
        self.mission_raw = []
        self.fence_points = []
        self.fence_raw = []
        self.fence_id = 0
        self.rally_store = []
        self.rally_raw = []
        self.rally_id = 0
        self.commands_out = []
        self.acks = []
        self.messages = []
        self.message_log = []
        self.modes_completed = []
        self.triplet_published = false
        self.triplet = PositionSetpointTriplet()
        self.mission_result_published = false
        self.mission_result = MissionResult()
        self.hagl_failure_nav_state = -1
        self.cmd_queue = []
        self.wait_for_vehicle_status_timestamp = 0
        self.pos_sp_triplet_updated = false
        self.mission_result_updated = false
        self.pos_sp_triplet_published_invalid_once = false
        self.cruising_speed_current_mode = -1.0
        self.mission_throttle = math.NAN
        self.is_capturing_images = false
        self.gimbal_neutral_activation_time = -1
        self.last_geofence_check = 0
        self.time_loitering_after_gf_breach = 0
        self.geofence_reposition_sent = false
        self.seen_mission_generation = 0
        self.seen_geofence_id = 0
        self.navigation_mode = null
        self.geofence = Geofence(self)
        self.mission = MissionMode(self)
        self.loiter = Loiter(self)
        self.rtl = Rtl(self)
        self.takeoff = Takeoff(self)
        self.land = Land(self)
        self.modes = [self.mission, self.loiter, self.rtl, self.takeoff, self.land]
        self.mission.initialize()
        self.loiter.initialize()
        self.takeoff.initialize()
        self.land.initialize()
        self.reset_triplets()
        self.reset_position_setpoint(self.reposition_triplet.previous)
        self.reset_position_setpoint(self.reposition_triplet.current)
        self.reset_position_setpoint(self.reposition_triplet.next)
    }

    #: Messages the mission manager would publish: replace the mission (`MISSION_ITEM_INT` list), returning the
    #: MAV_MISSION result. The navigator sees it on its next `run`.
    pub fn set_mission(self, items: list[MissionItem]) -> int {
        var parsed: list[NavItem] = []
        var crc = 0
        var land_start = -1
        var land_index = -1
        var current_seq = -1
        for k in 0..items.len() {
            let m = items[k]
            let (res, item) = parse_mission_item(m)
            if res != MAV_MISSION_ACCEPTED { return res }
            crc = crc32_for_mission_item(m, crc)
            let c = item.nav_cmd
            if c == NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION or
                c == NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION or
                c == NAV_CMD_FENCE_CIRCLE_INCLUSION or
                c == NAV_CMD_FENCE_CIRCLE_EXCLUSION or
                c == NAV_CMD_RALLY_POINT {
                return MAV_MISSION_ERROR
            }
            if c == NAV_CMD_DO_LAND_START and land_start == -1 { land_start = k }
            if (c == NAV_CMD_VTOL_LAND or c == NAV_CMD_LAND) and land_index == -1 {
                land_index = k
                if land_start == -1 { land_start = land_index }
            }
            if m.current != 0 { current_seq = k }
            parsed.push(item)
        }
        self.mission_store = parsed
        self.mission_raw = items.copy()
        let t = self.mission_topic.copy()
        t.timestamp = self.now
        t.count = parsed.len()
        t.current_seq = current_seq
        t.mission_id = crc
        t.land_start_index = land_start
        t.land_index = land_index
        t.mission_dataman_id = 1 - self.mission_topic.mission_dataman_id
        self.publish_mission(t)
        return MAV_MISSION_ACCEPTED
    }

    #: Remove the mission (`MISSION_CLEAR_ALL`).
    pub fn clear_mission(self) -> void {
        self.mission_store = []
        self.mission_raw = []
        let t = self.mission_topic.copy()
        t.timestamp = self.now
        t.count = 0
        t.current_seq = 0
        t.mission_id = 0
        t.land_start_index = -1
        t.land_index = -1
        self.publish_mission(t)
    }

    #: The stored mission as uploaded.
    pub fn mission_items(self) -> list[MissionItem] { return self.mission_raw }

    #: `MISSION_SET_CURRENT`: move the stored mission's cursor; false when out of range.
    pub fn set_current(self, seq: int) -> bool {
        if seq < 0 or seq >= self.mission_topic.count { return false }
        let t = self.mission_topic.copy()
        t.timestamp = self.now
        t.current_seq = seq
        self.publish_mission(t)
        return true
    }

    #: Replace the geofence (polygon vertices and circles as MISSION_ITEM_INT), returning the MAV_MISSION result.
    pub fn set_geofence(self, items: list[MissionItem]) -> int {
        var points: list[FencePoint] = []
        var crc = 0
        for m in items {
            let (res, item) = parse_mission_item(m)
            if res != MAV_MISSION_ACCEPTED { return res }
            crc = crc32_for_mission_item(m, crc)
            let p = FencePoint(item.nav_cmd, item.lat, item.lon, item.frame)
            p.alt = item.altitude
            if item.nav_cmd == NAV_CMD_FENCE_POLYGON_VERTEX_INCLUSION or
                item.nav_cmd == NAV_CMD_FENCE_POLYGON_VERTEX_EXCLUSION {
                p.vertex_count = item.do_jump_current_count
                if p.vertex_count < 3 { return MAV_MISSION_ERROR }
            } else {
                p.circle_radius = item.time_inside
            }
            points.push(p)
        }
        self.fence_points = points
        self.fence_raw = items.copy()
        self.fence_id = crc
        let t = self.mission_topic.copy()
        t.timestamp = self.now
        t.geofence_id = crc
        self.publish_mission(t)
        return MAV_MISSION_ACCEPTED
    }

    #: Remove the geofence.
    pub fn clear_geofence(self) -> int { return self.set_geofence([]) }

    #: The stored geofence as uploaded.
    pub fn geofence_items(self) -> list[MissionItem] { return self.fence_raw }

    #: Replace the rally points, returning the MAV_MISSION result.
    pub fn set_rally_points(self, items: list[MissionItem]) -> int {
        var parsed: list[NavItem] = []
        var crc = 0
        for m in items {
            let (res, item) = parse_mission_item(m)
            if res != MAV_MISSION_ACCEPTED { return res }
            crc = crc32_for_mission_item(m, crc)
            parsed.push(item)
        }
        self.rally_store = parsed
        self.rally_raw = items.copy()
        self.rally_id = crc
        let t = self.mission_topic.copy()
        t.timestamp = self.now
        t.safe_points_id = crc
        self.publish_mission(t)
        return MAV_MISSION_ACCEPTED
    }

    #: The stored rally points as uploaded.
    pub fn rally_points(self) -> list[MissionItem] { return self.rally_raw }

    #: Publish the mission topic (from the mission manager or from Mission mode moving its cursor).
    pub fn publish_mission(self, m: Mission) -> void {
        self.mission_topic = m
        self.mission_generation += 1
    }

    #: One navigator cycle at `now_us` with the latest topics and the vehicle commands published since the last cycle.
    pub fn run(
        self,
        now_us: int,
        status: VehicleStatus,
        gpos: VehicleGlobalPosition,
        lpos: VehicleLocalPosition,
        home: HomePosition,
        land_detected: VehicleLandDetected,
        commands_in: list[VehicleCommand]
    ) -> PositionSetpointTriplet {
        self.now = now_us
        self.commands_out = []
        self.acks = []
        self.messages = []
        self.modes_completed = []
        self.triplet_published = false
        self.mission_result_published = false
        self.status = status
        self.lpos = lpos
        self.gpos = gpos
        self.home = home
        self.land_detected = land_detected
        self.mission.command_timeout = self.params.get("MIS_COMMAND_TOUT")
        if self.mission_generation != self.seen_mission_generation {
            self.seen_mission_generation = self.mission_generation
            if self.mission_topic.timestamp == 0 { self.mission_topic.timestamp = now_us }
            if self.mission_topic.geofence_id != self.seen_geofence_id {
                self.seen_geofence_id = self.mission_topic.geofence_id
                self.geofence.update_fence()
            }
        }
        for c in commands_in { self.cmd_queue.push(c) }
        var handled = 0
        while self.wait_for_vehicle_status_timestamp == 0 and
            self.cmd_queue.len() > 0 and
            handled < ORB_QUEUE_LENGTH {
            handled += 1
            let cmd = self.cmd_queue[0]
            self.cmd_queue.remove_at(0)
            self.handle_command(cmd)
        }
        self.geofence_breach_check()
        var new_mode: any = null
        let ns = status.nav_state
        if ns == NAV_AUTO_MISSION {
            self.pos_sp_triplet_published_invalid_once = false
            new_mode = self.mission
        } elif ns == NAV_AUTO_LOITER {
            self.pos_sp_triplet_published_invalid_once = false
            new_mode = self.loiter
        } elif ns == NAV_AUTO_RTL {
            if self.navigation_mode is self.mission and self.mission.is_landing() {
                new_mode = self.mission
            } else {
                self.pos_sp_triplet_published_invalid_once = false
                new_mode = self.rtl
            }
        } elif ns == NAV_AUTO_TAKEOFF {
            self.pos_sp_triplet_published_invalid_once = false
            new_mode = self.takeoff
        } elif ns == NAV_AUTO_LAND {
            self.pos_sp_triplet_published_invalid_once = false
            new_mode = self.land
        }
        if status.arming_state != ARMING_STATE_ARMED { new_mode = null }
        if ns == NAV_DESCEND and
            status.is_vtol and
            status.vehicle_type == VEHICLE_TYPE_FIXED_WING and
            self.force_vtol() {
            let cmd = zero_command(NAV_CMD_DO_VTOL_TRANSITION)
            cmd.param1 = float(VTOL_STATE_MC)
            self.publish_vehicle_command(cmd)
            self.mavlink_log(6, "Transition to hover mode and descend.")
        }
        self.navigation_mode = new_mode
        if self.wait_for_vehicle_status_timestamp != 0 and
            status.timestamp > self.wait_for_vehicle_status_timestamp {
            self.wait_for_vehicle_status_timestamp = 0
        }
        for m in self.modes { m.run(new_mode is m) }
        if new_mode is null and not self.pos_sp_triplet_published_invalid_once {
            self.pos_sp_triplet_published_invalid_once = true
            self.reset_triplets()
        }
        if self.pos_sp_triplet_updated { self.publish_position_setpoint_triplet() }
        if self.mission_result_updated { self.publish_mission_result() }
        self.neutralize_gimbal_if_control_activated()
        self.geofence.run()
        return self.triplet
    }

    fn handle_command(self, cmd: VehicleCommand) -> void {
        let armed = self.status.arming_state == ARMING_STATE_ARMED
        let c = cmd.command
        let change_mode_bit = ie.finite(cmd.param2) and
            ie.ge(cmd.param2, 0.0) and
            int(cmd.param2) & 1 != 0
        if c == VEHICLE_CMD_DO_GO_AROUND {
            self.publish_vehicle_command_ack(cmd, VEHICLE_CMD_RESULT_ACCEPTED)
        } elif c == VEHICLE_CMD_DO_REPOSITION and
            armed and
            (change_mode_bit or self.status.nav_state == NAV_AUTO_LOITER) {
            self.handle_reposition(cmd)
        } elif c == VEHICLE_CMD_DO_CHANGE_ALTITUDE and
            armed and
            self.status.nav_state == NAV_AUTO_LOITER {
            self.handle_change_altitude(cmd)
        } elif c == VEHICLE_CMD_GUIDED_CHANGE_HEADING and armed {
            self.publish_vehicle_command_ack(cmd, VEHICLE_CMD_RESULT_DENIED)
        } elif c == VEHICLE_CMD_NAV_TAKEOFF {
            self.handle_takeoff(cmd)
        } elif c == VEHICLE_CMD_DO_LAND_START {
            var result = VEHICLE_CMD_RESULT_ACCEPTED
            if self.mission.get_land_start_available() {
                let start = zero_command(VEHICLE_CMD_MISSION_START)
                start.param1 = float(self.mission.get_land_start_index())
                self.publish_vehicle_command(start)
            } else {
                result = VEHICLE_CMD_RESULT_CANCELLED
            }
            self.publish_vehicle_command_ack(cmd, result)
        } elif c == VEHICLE_CMD_DO_SET_MISSION_CURRENT {
            var result = VEHICLE_CMD_RESULT_DENIED
            let p2_valid = ie.finite(cmd.param2) and
                (ie.lt(math.fabs(cmd.param2), FLT_EPSILON) or ie.lt(math.fabs(cmd.param2 - 1.0), FLT_EPSILON))
            if ie.finite(cmd.param1) and ie.ge(cmd.param1, -1.0) and p2_valid {
                let reset_jumps = ie.gt(cmd.param2, 0.5)
                result = if self.mission.set_current_mission_index(int(cmd.param1), reset_jumps) {
                    VEHICLE_CMD_RESULT_ACCEPTED
                } else {
                    VEHICLE_CMD_RESULT_FAILED
                }
            }
            self.publish_vehicle_command_ack(cmd, result)
        } elif c == VEHICLE_CMD_MISSION_START {
            if self.mission_result_state.valid and ie.finite(cmd.param1) and ie.ge(cmd.param1, 0.0) {
                let _ok = self.mission.set_current_mission_index(int(cmd.param1), false)
            }
        } elif c == VEHICLE_CMD_DO_CHANGE_SPEED {
            if ie.gt(cmd.param2, FLT_EPSILON) {
                self.set_cruising_speed(cmd.param2)
            } else {
                self.reset_cruising_speed()
                if ie.gt(cmd.param3, FLT_EPSILON) {
                    self.set_cruising_throttle(cmd.param3 / 100.0)
                } else {
                    self.set_cruising_throttle(math.NAN)
                }
            }
            self.publish_vehicle_command_ack(cmd, VEHICLE_CMD_RESULT_ACCEPTED)
        } elif c == VEHICLE_CMD_DO_SET_ROI or
            c == VEHICLE_CMD_NAV_ROI or
            c == VEHICLE_CMD_DO_SET_ROI_LOCATION or
            c == VEHICLE_CMD_DO_SET_ROI_WPNEXT_OFFSET or
            c == VEHICLE_CMD_DO_SET_ROI_NONE {
            let roi = VehicleRoi()
            if c == VEHICLE_CMD_DO_SET_ROI or c == VEHICLE_CMD_NAV_ROI {
                roi.mode = if ie.finite(cmd.param1) { int(cmd.param1) } else { 0 }
            } elif c == VEHICLE_CMD_DO_SET_ROI_LOCATION {
                roi.mode = ROI_LOCATION
                roi.lat = cmd.param5
                roi.lon = cmd.param6
                roi.alt = cmd.param7
            } elif c == VEHICLE_CMD_DO_SET_ROI_WPNEXT_OFFSET {
                roi.mode = ROI_WPNEXT
                roi.pitch_offset = cmd.param5 * DEG_TO_RAD
                roi.roll_offset = cmd.param6 * DEG_TO_RAD
                roi.yaw_offset = cmd.param7 * DEG_TO_RAD
            }
            roi.timestamp = self.now
            self.vroi = roi
            self.publish_vehicle_command_ack(cmd, VEHICLE_CMD_RESULT_ACCEPTED)
        } elif c == VEHICLE_CMD_DO_VTOL_TRANSITION {
            self.reset_cruising_speed()
            self.set_cruising_throttle(math.NAN)
        } elif c == VEHICLE_CMD_DO_AUTOTUNE_ENABLE {
            if ie.gt(math.fabs(cmd.param1 - 1.0), FLT_EPSILON) {
                self.message(
                    4,
                    "Provided autotune command is not supported. To enable autotune in mission, set param1 to 1"
                )
            } elif ie.gt(math.fabs(cmd.param2), FLT_EPSILON) {
                self.message(
                    6,
                    "Autotune axis selection not supported through Mission. Use FW_AT_AXES to set axes for fixed-wing vehicles"
                )
            }
        }
    }

    fn handle_reposition(self, cmd: VehicleCommand) -> void {
        self.wait_for_vehicle_status_timestamp = self.now
        let g = self.gpos
        let has_pos = ie.finite(cmd.param5) and ie.finite(cmd.param6)
        let lat = if has_pos { cmd.param5 } else { g.lat }
        let lon = if has_pos { cmd.param6 } else { g.lon }
        let alt = if ie.finite(cmd.param7) { cmd.param7 } else { g.alt }
        if not self.geofence_allows_position(lat, lon, alt) {
            self.mavlink_log(2, "Reposition is outside geofence")
            return
        }
        let rep = self.reposition_triplet
        let curr = self.pos_sp_triplet.current
        rep.previous.yaw = self.lpos.heading
        rep.previous.lat = g.lat
        rep.previous.lon = g.lon
        rep.previous.alt = g.alt
        rep.current.type_ = SETPOINT_TYPE_LOITER
        var only_alt_change = false
        if ie.le(cmd.param1, 0.0) or not ie.finite(cmd.param1) {
            rep.current.cruising_speed = if self.navigation_mode is self.loiter {
                self.get_cruising_speed()
            } else {
                -1.0
            }
        } else {
            rep.current.cruising_speed = cmd.param1
        }
        rep.current.cruising_throttle = self.get_cruising_throttle()
        rep.current.acceptance_radius = self.get_acceptance_radius()
        rep.current.yaw = if ie.finite(cmd.param4) { cmd.param4 } else { math.NAN }
        if has_pos {
            rep.current.lat = cmd.param5
            rep.current.lon = cmd.param6
            rep.current.alt = if ie.finite(cmd.param7) { cmd.param7 } else { g.alt }
        } elif ie.finite(cmd.param7) or ie.finite(cmd.param4) {
            rep.current.lat = if ie.finite(curr.lat) { curr.lat } else { g.lat }
            rep.current.lon = if ie.finite(curr.lon) { curr.lon } else { g.lon }
            if ie.finite(cmd.param7) {
                rep.current.alt = cmd.param7
                only_alt_change = true
            } else {
                rep.current.alt = g.alt
            }
        } else {
            rep.current.alt = g.alt
            if self.is_established_on_loiter(curr) {
                rep.current.lat = curr.lat
                rep.current.lon = curr.lon
                rep.current.loiter_radius = curr.loiter_radius
                rep.current.loiter_pattern = curr.loiter_pattern
                rep.current.loiter_direction_counter_clockwise = curr.loiter_direction_counter_clockwise
            } elif self.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING and
                self.pos_sp_triplet.current.type_ != SETPOINT_TYPE_TAKEOFF {
                rep.current.loiter_pattern = 0
                let (plat, plon) = self.preproject_stop_point()
                rep.current.lat = plat
                rep.current.lon = plon
            } else {
                rep.current.loiter_pattern = 0
                rep.current.lat = g.lat
                rep.current.lon = g.lon
            }
        }
        if only_alt_change {
            rep.current.loiter_radius = if ie.finite(curr.loiter_radius) and ie.gt(curr.loiter_radius, FLT_EPSILON) {
                curr.loiter_radius
            } else {
                self.get_default_loiter_rad()
            }
            let minor_ok = ie.finite(curr.loiter_minor_radius) and
                ie.gt(math.fabs(curr.loiter_minor_radius), FLT_EPSILON)
            rep.current.loiter_minor_radius = if minor_ok {
                curr.loiter_minor_radius
            } else {
                math.NAN
            }
            rep.current.loiter_orientation = if ie.finite(curr.loiter_orientation) and minor_ok {
                curr.loiter_orientation
            } else {
                0.0
            }
            rep.current.loiter_pattern = if curr.loiter_pattern > 0 {
                curr.loiter_pattern
            } else {
                0
            }
            rep.current.loiter_direction_counter_clockwise = curr.loiter_direction_counter_clockwise
        }
        rep.previous.timestamp = self.now
        rep.current.valid = true
        rep.current.timestamp = self.now
        rep.next.valid = false
        self.time_loitering_after_gf_breach = 0
    }

    fn handle_change_altitude(self, cmd: VehicleCommand) -> void {
        let g = self.gpos
        let alt = if ie.finite(cmd.param1) { cmd.param1 } else { g.alt }
        self.wait_for_vehicle_status_timestamp = self.now
        if not self.geofence_allows_position(g.lat, g.lon, alt) {
            self.mavlink_log(2, "Altitude change is outside geofence")
            return
        }
        let rep = self.reposition_triplet
        let curr = self.pos_sp_triplet.current
        rep.previous.yaw = self.lpos.heading
        rep.previous.lat = g.lat
        rep.previous.lon = g.lon
        rep.previous.alt = g.alt
        rep.current.type_ = SETPOINT_TYPE_LOITER
        rep.current.cruising_speed = if self.navigation_mode is self.loiter {
            self.get_cruising_speed()
        } else {
            -1.0
        }
        rep.current.cruising_throttle = self.get_cruising_throttle()
        rep.current.acceptance_radius = self.get_acceptance_radius()
        rep.current.yaw = math.NAN
        rep.current.lat = if ie.finite(curr.lat) { curr.lat } else { g.lat }
        rep.current.lon = if ie.finite(curr.lon) { curr.lon } else { g.lon }
        rep.current.alt = alt
        rep.current.loiter_radius = if ie.finite(curr.loiter_radius) and ie.gt(curr.loiter_radius, FLT_EPSILON) {
            curr.loiter_radius
        } else {
            self.get_default_loiter_rad()
        }
        rep.current.loiter_direction_counter_clockwise = curr.loiter_direction_counter_clockwise
        rep.previous.timestamp = self.now
        rep.current.valid = true
        rep.current.timestamp = self.now
        rep.next.valid = false
        self.time_loitering_after_gf_breach = 0
    }

    fn handle_takeoff(self, cmd: VehicleCommand) -> void {
        let rep = self.takeoff_triplet
        let g = self.gpos
        rep.previous.yaw = self.lpos.heading
        rep.previous.lat = g.lat
        rep.previous.lon = g.lon
        rep.previous.alt = g.alt
        rep.current.loiter_radius = self.get_default_loiter_rad()
        rep.current.loiter_direction_counter_clockwise = self.get_default_loiter_ccw()
        rep.current.type_ = SETPOINT_TYPE_TAKEOFF
        rep.current.cruising_speed = -1.0
        if self.home_global_position_valid() {
            rep.previous.valid = true
            rep.previous.timestamp = self.now
        } else {
            rep.previous.valid = false
        }
        rep.current.yaw = math.NAN
        let pos_valid = ie.finite(cmd.param5) and
            ie.finite(cmd.param6) and
            (ie.gt(math.fabs(cmd.param5), DBL_EPSILON) or ie.gt(math.fabs(cmd.param6), DBL_EPSILON))
        if pos_valid {
            rep.current.lat = cmd.param5
            rep.current.lon = cmd.param6
        } else {
            rep.current.lat = g.lat
            rep.current.lon = g.lon
        }
        rep.current.alt = cmd.param7
        rep.current.valid = true
        rep.current.timestamp = self.now
        rep.next.valid = false
        self.takeoff.loiter_lat = cmd.param5
        self.takeoff.loiter_lon = cmd.param6
        self.takeoff.loiter_altitude_msl = cmd.param7
        self.takeoff.hold_course = math.NAN
    }

    fn geofence_breach_check(self) -> void {
        let now = self.now
        if self.status.nav_state != NAV_AUTO_LOITER and
            now - self.time_loitering_after_gf_breach > 100000 {
            self.time_loitering_after_gf_breach = 0
        }
        if now - self.last_geofence_check <= GEOFENCE_CHECK_INTERVAL_US { return }
        let g = self.gpos
        let gpos_valid = g.timestamp > 0 and now - g.timestamp < 1000000
        if not gpos_valid { return }
        let r = self.geofence_result
        let fence = self.geofence
        let max_dist = not fence.is_closer_than_max_dist_to_home(g.lat, g.lon, g.alt)
        let max_alt = not fence.is_below_max_altitude(g.alt)
        let custom = not fence.is_inside_polygon_or_circle(g.lat, g.lon, g.alt)
        if self.time_loitering_after_gf_breach > 0 {
            r.geofence_max_dist_triggered = r.geofence_max_dist_triggered or max_dist
            r.geofence_max_alt_triggered = r.geofence_max_alt_triggered or max_alt
            r.geofence_custom_fence_triggered = r.geofence_custom_fence_triggered or custom
        } else {
            r.geofence_max_dist_triggered = max_dist
            r.geofence_max_alt_triggered = max_alt
            r.geofence_custom_fence_triggered = custom
        }
        self.last_geofence_check = now
        r.timestamp = now
        r.geofence_action = fence.get_geofence_action()
        let breach = r.geofence_max_dist_triggered or
            r.geofence_max_alt_triggered or
            r.geofence_custom_fence_triggered
        if breach {
            if not self.geofence_reposition_sent and
                self.status.arming_state == ARMING_STATE_ARMED and
                fence.get_geofence_action() == GF_ACTION_LOITER {
                let current = self.pos_sp_triplet.current
                var c_lat = g.lat
                var c_lon = g.lon
                if self.is_established_on_loiter(current) {
                    c_lat = current.lat
                    c_lon = current.lon
                }
                let rep = self.reposition_triplet.current
                rep.timestamp = now
                rep.yaw = math.NAN
                rep.lat = c_lat
                rep.lon = c_lon
                rep.alt = g.alt
                rep.valid = true
                rep.loiter_radius = self.get_default_loiter_rad()
                rep.type_ = SETPOINT_TYPE_LOITER
                rep.cruising_throttle = self.get_cruising_throttle()
                rep.acceptance_radius = self.get_acceptance_radius()
                rep.cruising_speed = self.get_cruising_speed()
                self.geofence_reposition_sent = true
                self.time_loitering_after_gf_breach = now
            }
        } else {
            self.geofence_reposition_sent = false
        }
    }

    fn geofence_allows_position(self, lat: float, lon: float, alt: float) -> bool {
        let action = self.geofence.get_geofence_action()
        if action != GF_ACTION_NONE and action != GF_ACTION_WARN {
            if ie.finite(lat) and ie.finite(lon) and ie.finite(alt) {
                return self.geofence.check_point_against_all_geofences(lat, lon, alt)
            }
        }
        return true
    }

    fn publish_position_setpoint_triplet(self) -> void {
        self.pos_sp_triplet.timestamp = self.now
        let p = PositionSetpointTriplet()
        p.timestamp = self.pos_sp_triplet.timestamp
        p.previous = self.pos_sp_triplet.previous.copy()
        p.current = self.pos_sp_triplet.current.copy()
        p.next = self.pos_sp_triplet.next.copy()
        self.triplet = p
        self.triplet_published = true
        self.pos_sp_triplet_updated = false
    }

    fn publish_mission_result(self) -> void {
        let r = self.mission_result_state
        r.timestamp = self.now
        let p = MissionResult()
        p.timestamp = r.timestamp
        p.mission_id = r.mission_id
        p.geofence_id = r.geofence_id
        p.home_position_counter = r.home_position_counter
        p.seq_reached = r.seq_reached
        p.seq_current = r.seq_current
        p.seq_total = r.seq_total
        p.valid = r.valid
        p.warning = r.warning
        p.finished = r.finished
        p.failure = r.failure
        p.item_do_jump_changed = r.item_do_jump_changed
        p.item_changed_index = r.item_changed_index
        p.item_do_jump_remaining = r.item_do_jump_remaining
        p.execution_mode = r.execution_mode
        self.mission_result = p
        self.mission_result_published = true
        r.item_do_jump_changed = false
        r.item_changed_index = 0
        r.item_do_jump_remaining = 0
        self.mission_result_updated = false
    }

    #: Mark the triplet for publication at the end of the cycle.
    pub fn set_position_setpoint_triplet_updated(self) -> void {
        self.pos_sp_triplet_updated = true
    }

    #: Mark mission_result for publication at the end of the cycle.
    pub fn set_mission_result_updated(self) -> void { self.mission_result_updated = true }

    #: A user-visible message (`mavlink_log_*`, MAV_SEVERITY: 2 critical, 4 warning, 6 info).
    pub fn mavlink_log(self, severity: int, text: str) -> void { self.message(severity, text) }

    fn message(self, severity: int, text: str) -> void {
        self.messages.push((severity, text))
        self.message_log.push((severity, text))
    }

    #: Publish a vehicle_command (also delivered back to this navigator's command queue, as uORB does).
    pub fn publish_vehicle_command(self, cmd: VehicleCommand) -> void {
        cmd.timestamp = self.now
        cmd.source_system = self.status.system_id
        cmd.source_component = self.status.component_id
        cmd.target_system = self.status.system_id
        cmd.confirmation = 0
        cmd.from_external = false
        let c = cmd.command
        if c == NAV_CMD_IMAGE_START_CAPTURE {
            if ie.finite(cmd.param3) and int(cmd.param3) == 1 {
                cmd.command = NAV_CMD_DO_DIGICAM_CONTROL
                cmd.param1 = 0.0
                cmd.param2 = 0.0
                cmd.param3 = 0.0
                cmd.param4 = 0.0
                cmd.param5 = 1.0
                cmd.param6 = 0.0
                cmd.param7 = 0.0
            } else {
                self.is_capturing_images = true
            }
            cmd.target_component = self.camera_component(cmd.param1)
        } elif c == NAV_CMD_IMAGE_STOP_CAPTURE {
            self.is_capturing_images = false
            cmd.target_component = self.camera_component(cmd.param1)
        } elif c == NAV_CMD_SET_CAMERA_MODE or c == NAV_CMD_SET_CAMERA_SOURCE {
            cmd.target_component = self.camera_component(cmd.param1)
        } elif c == NAV_CMD_VIDEO_START_CAPTURE or c == NAV_CMD_VIDEO_STOP_CAPTURE {
            cmd.target_component = 100
        } else {
            cmd.target_component = 0
        }
        self.commands_out.push(cmd)
        self.cmd_queue.push(cmd)
    }

    fn camera_component(self, p1: float) -> int {
        let id = if ie.finite(p1) { int(p1) } else { 0 }
        return if id > 0 and id < 256 { id } else { 100 }
    }

    fn publish_vehicle_command_ack(self, cmd: VehicleCommand, result: int) -> void {
        let ack = VehicleCommandAck(cmd.command, result)
        ack.timestamp = self.now
        ack.target_system = cmd.source_system
        ack.target_component = cmd.source_component
        self.acks.push(ack)
    }

    #: A mode reports that it finished (mode_completed).
    pub fn mode_completed(self, nav_state: int) -> void {
        let m = ModeCompleted(nav_state, 0)
        m.timestamp = self.now
        self.modes_completed.push(m)
    }

    #: Reset the three setpoints to invalid idle ones.
    pub fn reset_triplets(self) -> void {
        self.reset_position_setpoint(self.pos_sp_triplet.previous)
        self.reset_position_setpoint(self.pos_sp_triplet.current)
        self.reset_position_setpoint(self.pos_sp_triplet.next)
        self.pos_sp_triplet_updated = true
    }

    #: `reset_position_setpoint`: zeroed, then NaN position and yaw, defaults for radii and speeds, invalid idle.
    pub fn reset_position_setpoint(self, sp: PositionSetpoint) -> void {
        let z = zero_setpoint()
        z.timestamp = self.now
        z.lat = math.NAN
        z.lon = math.NAN
        z.yaw = math.NAN
        z.loiter_radius = self.get_default_loiter_rad()
        z.acceptance_radius = self.get_default_acceptance_radius()
        z.cruising_speed = self.get_cruising_speed()
        z.cruising_throttle = self.get_cruising_throttle()
        z.valid = false
        z.type_ = SETPOINT_TYPE_IDLE
        z.loiter_direction_counter_clockwise = false
        sp.timestamp = z.timestamp
        sp.valid = z.valid
        sp.type_ = z.type_
        sp.vx = 0.0
        sp.vy = 0.0
        sp.vz = 0.0
        sp.lat = z.lat
        sp.lon = z.lon
        sp.alt = 0.0
        sp.yaw = z.yaw
        sp.loiter_radius = z.loiter_radius
        sp.loiter_minor_radius = 0.0
        sp.loiter_direction_counter_clockwise = false
        sp.loiter_orientation = 0.0
        sp.loiter_pattern = 0
        sp.acceptance_radius = z.acceptance_radius
        sp.alt_acceptance_radius = 0.0
        sp.cruising_speed = z.cruising_speed
        sp.gliding_enabled = false
        sp.cruising_throttle = z.cruising_throttle
    }

    pub fn get_default_loiter_rad(self) -> float {
        return math.fabs(self.params.get("NAV_LOITER_RAD"))
    }

    pub fn get_default_loiter_ccw(self) -> bool {
        return ie.lt(self.params.get("NAV_LOITER_RAD"), -FLT_EPSILON)
    }

    pub fn get_default_acceptance_radius(self) -> float { return self.params.get("NAV_ACC_RAD") }

    #: NAV_ACC_RAD (multicopter).
    pub fn get_acceptance_radius(self) -> float { return self.get_default_acceptance_radius() }

    #: NAV_MC_ALT_RAD, or the current setpoint's own altitude acceptance radius.
    pub fn get_altitude_acceptance_radius(self) -> float {
        let curr = self.pos_sp_triplet.current
        if self.status.vehicle_type == VEHICLE_TYPE_FIXED_WING {
            if ie.finite(curr.alt_acceptance_radius) and
                ie.gt(curr.alt_acceptance_radius, FLT_EPSILON) {
                return curr.alt_acceptance_radius
            }
            return self.params.get("NAV_FW_ALT_RAD")
        }
        var r: float = self.params.get("NAV_MC_ALT_RAD")
        if ie.finite(curr.alt_acceptance_radius) and ie.gt(curr.alt_acceptance_radius, FLT_EPSILON) {
            r = curr.alt_acceptance_radius
        }
        return r
    }

    pub fn get_cruising_speed(self) -> float { return self.cruising_speed_current_mode }

    pub fn set_cruising_speed(self, v: float) -> void { self.cruising_speed_current_mode = v }

    pub fn reset_cruising_speed(self) -> void { self.cruising_speed_current_mode = -1.0 }

    pub fn get_cruising_throttle(self) -> float {
        return if ie.gt(self.mission_throttle, FLT_EPSILON) {
            self.mission_throttle
        } else {
            math.NAN
        }
    }

    pub fn set_cruising_throttle(self, throttle: float) -> void { self.mission_throttle = throttle }

    pub fn get_loiter_min_alt(self) -> int { return int(self.params.get("NAV_MIN_LTR_ALT")) }

    pub fn get_yaw_timeout(self) -> float { return self.params.get("MIS_YAW_TMT") }

    pub fn get_yaw_threshold(self) -> float { return geo.radians(self.params.get("MIS_YAW_ERR")) }

    pub fn home_alt_valid(self) -> bool { return self.home.valid_alt }

    pub fn home_global_position_valid(self) -> bool {
        return self.home.valid_alt and self.home.valid_hpos
    }

    pub fn force_vtol(self) -> bool {
        return self.status.is_vtol and
            self.status.vehicle_type == VEHICLE_TYPE_FIXED_WING and
            self.params.get_int("NAV_FORCE_VT") != 0
    }

    pub fn front_transition_inhibited(self) -> bool { return false }

    pub fn status_in_transition_to_fw(self) -> bool { return false }

    pub fn reset_vroi(self) -> void { self.vroi = VehicleRoi() }

    #: Whether `sp` is a valid circular loiter the vehicle is on (within acceptance plus its radius).
    pub fn is_established_on_loiter(self, sp: PositionSetpoint) -> bool {
        if not sp.valid or sp.type_ != SETPOINT_TYPE_LOITER or sp.loiter_pattern != 0 {
            return false
        }
        let d = geo.get_distance_to_next_waypoint(sp.lat, sp.lon, self.gpos.lat, self.gpos.lon)
        return ie.le(d, self.get_acceptance_radius() + math.fabs(sp.loiter_radius))
    }

    #: Where a multicopter stops when braking now (MPC_JERK_AUTO, MPC_ACC_HOR), as `(lat, lon)`.
    pub fn preproject_stop_point(self) -> tuple[float, float] {
        let vx: float = self.lpos.vx
        let vy: float = self.lpos.vy
        let course = math.atan2(vy, vx)
        let v = ie.sqrt(vx * vx + vy * vy)
        let jerk: float = self.params.get("MPC_JERK_AUTO")
        let acc: float = self.params.get("MPC_ACC_HOR")
        let braking = v * (v / (2.0 * acc) + 0.6 * jerk / jerk)
        return geo.waypoint_from_heading_and_distance(self.gpos.lat, self.gpos.lon, course, braking)
    }

    pub fn set_mission_failure_heading_timeout(self) -> void {
        if not self.mission_result_state.failure {
            self.mission_result_state.failure = true
            self.set_mission_result_updated()
            self.mavlink_log(2, "unable to reach heading within timeout")
        }
    }

    pub fn trigger_hagl_failsafe(self, nav_state: int) -> void {
        self.hagl_failure_nav_state = nav_state
    }

    pub fn acquire_gimbal_control(self) -> void {
        let cmd = zero_command(NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE)
        cmd.param1 = float(self.status.system_id)
        cmd.param2 = float(self.status.component_id)
        cmd.param3 = -1.0
        cmd.param4 = -1.0
        self.publish_vehicle_command(cmd)
    }

    fn release_gimbal_control(self) -> void {
        let cmd = zero_command(NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE)
        cmd.param1 = -3.0
        cmd.param2 = -3.0
        cmd.param3 = -1.0
        cmd.param4 = -1.0
        self.publish_vehicle_command(cmd)
    }

    fn set_gimbal_neutral(self) -> void {
        let cmd = zero_command(NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW)
        cmd.param1 = math.NAN
        cmd.param2 = math.NAN
        cmd.param3 = math.NAN
        cmd.param4 = math.NAN
        cmd.param5 = GIMBAL_MANAGER_FLAGS_NEUTRAL
        self.publish_vehicle_command(cmd)
    }

    #: Arm the 250 ms timer after which the gimbal is set neutral.
    pub fn activate_set_gimbal_neutral_timer(self, timestamp: int) -> void {
        if self.gimbal_neutral_activation_time < 0 {
            self.gimbal_neutral_activation_time = timestamp
        }
    }

    fn neutralize_gimbal_if_control_activated(self) -> void {
        if self.gimbal_neutral_activation_time >= 0 and
            self.now > self.gimbal_neutral_activation_time + 250000 {
            self.acquire_gimbal_control()
            self.set_gimbal_neutral()
            self.release_gimbal_control()
            self.gimbal_neutral_activation_time = -1
        }
    }

    pub fn stop_capturing_images(self) -> void {
        if self.is_capturing_images {
            let cmd = zero_command(NAV_CMD_IMAGE_STOP_CAPTURE)
            self.publish_vehicle_command(cmd)
        }
    }

    pub fn disable_camera_trigger(self) -> void {
        let cmd = zero_command(NAV_CMD_DO_TRIGGER_CONTROL)
        cmd.param1 = -1.0
        cmd.param3 = 1.0
        self.publish_vehicle_command(cmd)
    }
}
