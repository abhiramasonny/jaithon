#: PX4's NavigatorMode and MissionBlock (navigator_mode.cpp, mission_block.cpp): mode activation, the reached and
#: completed logic of the current mission item, and mission items to position setpoints. `nav` is the Navigator.
import std.math as math
import .ieee as ie
import .navgeo as geo
from .nav_items import NavItem, item_contains_position, ORIGIN_ONBOARD
from .nav_items import NAV_CMD_IDLE, NAV_CMD_WAYPOINT, NAV_CMD_LOITER_UNLIMITED, NAV_CMD_LOITER_TIME_LIMIT, NAV_CMD_RETURN_TO_LAUNCH
from .nav_items import NAV_CMD_LAND, NAV_CMD_TAKEOFF, NAV_CMD_LOITER_TO_ALT, NAV_CMD_VTOL_TAKEOFF, NAV_CMD_VTOL_LAND, NAV_CMD_DELAY
from .nav_items import NAV_CMD_DO_JUMP, NAV_CMD_DO_CHANGE_SPEED, NAV_CMD_DO_SET_HOME, NAV_CMD_DO_SET_ACTUATOR, NAV_CMD_DO_LAND_START
from .nav_items import NAV_CMD_DO_SET_ROI_LOCATION, NAV_CMD_DO_SET_ROI_WPNEXT_OFFSET, NAV_CMD_DO_SET_ROI_NONE, NAV_CMD_DO_SET_ROI
from .nav_items import NAV_CMD_DO_CONTROL_VIDEO, NAV_CMD_DO_DIGICAM_CONTROL, NAV_CMD_DO_MOUNT_CONFIGURE, NAV_CMD_DO_MOUNT_CONTROL
from .nav_items import NAV_CMD_DO_SET_CAM_TRIGG_DIST, NAV_CMD_DO_GRIPPER, NAV_CMD_DO_AUTOTUNE_ENABLE, NAV_CMD_DO_SET_CAM_TRIGG_INTERVAL
from .nav_items import NAV_CMD_OBLIQUE_SURVEY, NAV_CMD_COMPONENT_ARM_DISARM, NAV_CMD_SET_CAMERA_MODE, NAV_CMD_SET_CAMERA_ZOOM
from .nav_items import NAV_CMD_SET_CAMERA_FOCUS, NAV_CMD_SET_CAMERA_SOURCE, NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
from .nav_items import NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE, NAV_CMD_IMAGE_START_CAPTURE, NAV_CMD_IMAGE_STOP_CAPTURE
from .nav_items import NAV_CMD_DO_TRIGGER_CONTROL, NAV_CMD_VIDEO_START_CAPTURE, NAV_CMD_VIDEO_STOP_CAPTURE, NAV_CMD_DO_VTOL_TRANSITION
from .nav_items import NAV_CMD_CONDITION_GATE, NAV_CMD_DO_WINCH
from .topics import PositionSetpoint, VehicleCommand, NavigatorMissionItem, NAV_AUTO_MISSION, VEHICLE_TYPE_ROTARY_WING
from .topics import SETPOINT_TYPE_POSITION, SETPOINT_TYPE_LOITER, SETPOINT_TYPE_TAKEOFF, SETPOINT_TYPE_LAND, SETPOINT_TYPE_IDLE
from .topics import ARMING_STATE_ARMED, TAKEOFF_STATE_FLIGHT

pub const FLT_EPSILON: float = 1.1920928955078125e-07
pub const FLT_MAX: float = 3.4028234663852886e+38
pub const DBL_EPSILON: float = 2.220446049250313e-16
pub const VTOL_STATE_MC: int = 3
pub const VTOL_STATE_FW: int = 4

let _INSTANT_COMMANDS: list[int] = [
    NAV_CMD_DO_SET_ACTUATOR,
    NAV_CMD_DO_LAND_START,
    NAV_CMD_DO_TRIGGER_CONTROL,
    NAV_CMD_DO_DIGICAM_CONTROL,
    NAV_CMD_IMAGE_START_CAPTURE,
    NAV_CMD_IMAGE_STOP_CAPTURE,
    NAV_CMD_VIDEO_START_CAPTURE,
    NAV_CMD_VIDEO_STOP_CAPTURE,
    NAV_CMD_DO_CONTROL_VIDEO,
    NAV_CMD_DO_MOUNT_CONFIGURE,
    NAV_CMD_DO_MOUNT_CONTROL,
    NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
    NAV_CMD_COMPONENT_ARM_DISARM,
    NAV_CMD_DO_AUTOTUNE_ENABLE,
    NAV_CMD_DO_SET_ROI,
    NAV_CMD_DO_SET_ROI_LOCATION,
    NAV_CMD_DO_SET_ROI_WPNEXT_OFFSET,
    NAV_CMD_DO_SET_ROI_NONE,
    NAV_CMD_DO_SET_CAM_TRIGG_DIST,
    NAV_CMD_OBLIQUE_SURVEY,
    NAV_CMD_DO_SET_CAM_TRIGG_INTERVAL,
    NAV_CMD_SET_CAMERA_MODE,
    NAV_CMD_SET_CAMERA_SOURCE,
    NAV_CMD_SET_CAMERA_ZOOM,
    NAV_CMD_SET_CAMERA_FOCUS,
    NAV_CMD_DO_CHANGE_SPEED,
    NAV_CMD_DO_SET_HOME,
    NAV_CMD_RETURN_TO_LAUNCH,
    NAV_CMD_DO_JUMP,
]

#: A vehicle_command zero-initialised as `vehicle_command_s{}` is.
pub fn zero_command(command: int) -> VehicleCommand {
    return VehicleCommand(command, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
}

#: A position setpoint zero-initialised as `position_setpoint_s{}` is.
pub fn zero_setpoint() -> PositionSetpoint {
    let sp = PositionSetpoint()
    sp.vx = 0.0
    sp.vy = 0.0
    sp.vz = 0.0
    sp.lat = 0.0
    sp.lon = 0.0
    sp.alt = 0.0
    sp.yaw = 0.0
    sp.loiter_radius = 0.0
    sp.loiter_minor_radius = 0.0
    sp.acceptance_radius = 0.0
    sp.alt_acceptance_radius = 0.0
    sp.cruising_speed = 0.0
    sp.cruising_throttle = 0.0
    return sp
}

#: Copy every field of `src` into `dst` (C struct assignment).
pub fn assign_setpoint(dst: PositionSetpoint, src: PositionSetpoint) -> void {
    dst.timestamp = src.timestamp
    dst.valid = src.valid
    dst.type_ = src.type_
    dst.vx = src.vx
    dst.vy = src.vy
    dst.vz = src.vz
    dst.lat = src.lat
    dst.lon = src.lon
    dst.alt = src.alt
    dst.yaw = src.yaw
    dst.loiter_radius = src.loiter_radius
    dst.loiter_minor_radius = src.loiter_minor_radius
    dst.loiter_direction_counter_clockwise = src.loiter_direction_counter_clockwise
    dst.loiter_orientation = src.loiter_orientation
    dst.loiter_pattern = src.loiter_pattern
    dst.acceptance_radius = src.acceptance_radius
    dst.alt_acceptance_radius = src.alt_acceptance_radius
    dst.cruising_speed = src.cruising_speed
    dst.gliding_enabled = src.gliding_enabled
    dst.cruising_throttle = src.cruising_throttle
}

#: `|loiter_radius|` when finite and non-zero, else NAV_LOITER_RAD.
pub fn loiter_radius_abs(nav: any, item: NavItem) -> float {
    if ie.finite(item.loiter_radius) and ie.gt(math.fabs(item.loiter_radius), FLT_EPSILON) {
        return math.fabs(item.loiter_radius)
    }
    return nav.get_default_loiter_rad()
}

#: `MissionBlock::get_absolute_altitude_for_item`.
pub fn absolute_altitude_for_item(item: NavItem, home_alt: float) -> float {
    return if item.altitude_is_relative { item.altitude + home_alt } else { item.altitude }
}

#: NavigatorMode: activation bookkeeping shared by every navigator mode.
pub class NavigatorMode {
    pub var nav: any
    pub var state_id: int
    pub var active: bool

    pub fn init(self, nav: any, state_id: int) {
        self.nav = nav
        self.state_id = state_id
        self.active = false
    }

    #: One navigator cycle, active or not.
    pub fn run(self, active: bool) -> void {
        if active {
            if not self.active {
                self.on_activation()
            } else {
                self.on_active()
                self.update_failsafe_checks()
            }
        } else {
            if self.active {
                self.on_inactivation()
            } else {
                self.on_inactive()
            }
        }
        self.active = active
    }

    pub fn is_active(self) -> bool { return self.active }

    pub fn on_inactive(self) -> void { }

    pub fn on_activation(self) -> void { self.nav.pos_sp_triplet.current.valid = false }

    pub fn on_inactivation(self) -> void { }

    pub fn on_active(self) -> void { }

    pub fn update_failsafe_checks(self) -> void { }
}

#: MissionBlock: one mission item in flight.
pub class MissionBlock extends NavigatorMode {
    pub var mission_item: NavItem
    pub var waypoint_position_reached: bool
    pub var waypoint_yaw_reached: bool
    pub var time_wp_reached: int
    pub var time_item_started: int
    pub var timestamp_command_timeout: int
    pub var command_timeout: float

    pub fn init(self, nav: any, state_id: int) {
        super.init(nav, state_id)
        self.mission_item = NavItem()
        self.waypoint_position_reached = false
        self.waypoint_yaw_reached = false
        self.time_wp_reached = 0
        self.time_item_started = 0
        self.timestamp_command_timeout = 0
        self.command_timeout = 0.0
    }

    #: `MissionBlock::initialize`.
    pub fn initialize(self) -> void {
        let m = self.mission_item
        m.lat = math.NAN
        m.lon = math.NAN
        m.yaw = math.NAN
        m.loiter_radius = self.nav.get_default_loiter_rad()
        m.acceptance_radius = self.nav.get_acceptance_radius()
        m.time_inside = 0.0
        m.autocontinue = true
        m.origin = ORIGIN_ONBOARD
    }

    pub fn update_failsafe_checks(self) -> void { self.update_max_hagl_failsafe() }

    #: Absolute altitude of `item` against Home.
    pub fn abs_alt(self, item: NavItem) -> float {
        return absolute_altitude_for_item(item, self.nav.home.alt)
    }

    #: Whether the current mission item is reached (position, heading, loiter time) or its command completed.
    pub fn is_mission_item_reached_or_completed(self) -> bool {
        let nav = self.nav
        let now: int = nav.now
        let item = self.mission_item
        let status = nav.status
        let mc = status.vehicle_type == VEHICLE_TYPE_ROTARY_WING
        if self.time_item_started == 0 { self.time_item_started = now }
        let c = item.nav_cmd
        if c in _INSTANT_COMMANDS { return true }
        if c == NAV_CMD_LAND or c == NAV_CMD_VTOL_LAND { return nav.land_detected.landed }
        if c == NAV_CMD_IDLE or c == NAV_CMD_LOITER_UNLIMITED { return false }
        if c == NAV_CMD_DO_VTOL_TRANSITION {
            let mode = if ie.finite(item.time_inside) { int(item.time_inside) } else { 0 }
            if mode == 3 { return mc }
            if mode == 4 { return not mc or nav.front_transition_inhibited() }
            return false
        }
        if c == NAV_CMD_VTOL_TAKEOFF and not mc and status.vehicle_type == 2 { return true }
        if c == NAV_CMD_DELAY {
            self.waypoint_position_reached = true
            self.waypoint_yaw_reached = true
            if self.time_wp_reached == 0 { self.time_wp_reached = now }
        }
        if c == NAV_CMD_DO_WINCH or
            c == NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW or
            c == NAV_CMD_DO_GRIPPER {
            return now > self.timestamp_command_timeout + int(self.command_timeout * 1000000.0)
        }
        let gpos = nav.gpos
        if not nav.land_detected.landed and not self.waypoint_position_reached {
            let alt_amsl = self.abs_alt(item)
            let loiter_rad = loiter_radius_abs(nav, item)
            let (dist0, dxy0, dz0) = geo.get_distance_to_point_global_wgs84(
                item.lat,
                item.lon,
                alt_amsl,
                gpos.lat,
                gpos.lon,
                gpos.alt
            )
            var dist = dist0
            var dist_xy = dxy0
            var dist_z = dz0
            if (c == NAV_CMD_TAKEOFF or c == NAV_CMD_VTOL_TAKEOFF) and mc {
                let takeoff_alt = if item.altitude_is_relative {
                    item.altitude
                } else {
                    item.altitude - nav.home.alt
                }
                var alt_acc = nav.get_altitude_acceptance_radius()
                if ie.gt(takeoff_alt, 0.0) and ie.lt(takeoff_alt, alt_acc) {
                    alt_acc = takeoff_alt / 2.0
                }
                if ie.gt(gpos.alt, alt_amsl - alt_acc) { self.waypoint_position_reached = true }
            } elif c == NAV_CMD_TAKEOFF {
                if ie.ge(dist, 0.0) and
                    ie.le(dist, nav.get_acceptance_radius()) and
                    ie.le(dist_z, nav.get_altitude_acceptance_radius()) {
                    self.waypoint_position_reached = true
                }
            } elif c == NAV_CMD_LOITER_TO_ALT {
                let curr = nav.pos_sp_triplet.current
                if ie.ge(math.fabs(curr.alt - alt_amsl), FLT_EPSILON) {
                    let (d1, dxy1, dz1) = geo.get_distance_to_point_global_wgs84(
                        item.lat,
                        item.lon,
                        curr.alt,
                        gpos.lat,
                        gpos.lon,
                        gpos.alt
                    )
                    if ie.ge(d1, 0.0) and
                        ie.le(dxy1, nav.get_acceptance_radius() + loiter_rad) and
                        ie.le(dz1, nav.get_altitude_acceptance_radius()) {
                        curr.alt = alt_amsl
                        curr.type_ = SETPOINT_TYPE_LOITER
                        nav.set_position_setpoint_triplet_updated()
                    }
                } elif ie.ge(dist, 0.0) and
                    ie.le(dist_xy, nav.get_acceptance_radius() + loiter_rad) and
                    ie.le(dist_z, nav.get_altitude_acceptance_radius()) {
                    self.waypoint_position_reached = true
                }
            } elif c == NAV_CMD_CONDITION_GATE {
                let curr = nav.pos_sp_triplet.current
                if curr.valid {
                    let proj = geo.MapProjection()
                    proj.init_reference(item.lat, item.lon)
                    let (gx, gy) = proj.project(curr.lat, curr.lon)
                    let (vx, vy) = proj.project(gpos.lat, gpos.lon)
                    let n = ie.sqrt(gx * gx + gy * gy)
                    if ie.ge(vx * gx / n + vy * gy / n, 0.0) {
                        self.waypoint_position_reached = true
                        self.waypoint_yaw_reached = true
                        self.time_wp_reached = now
                    }
                }
            } else {
                var acceptance_radius = nav.get_acceptance_radius()
                if mc and
                    ie.finite(item.acceptance_radius) and
                    ie.gt(item.acceptance_radius, FLT_EPSILON) {
                    acceptance_radius = item.acceptance_radius
                }
                let alt_acc_rad = nav.get_altitude_acceptance_radius()
                if ie.ge(dist_xy, 0.0) and
                    ie.le(dist_xy, acceptance_radius) and
                    ie.le(dist_z, alt_acc_rad) {
                    self.waypoint_position_reached = true
                }
            }
            if self.waypoint_position_reached { self.time_wp_reached = now }
            if not mc { self.waypoint_yaw_reached = true }
        }
        if self.waypoint_position_reached and not self.waypoint_yaw_reached {
            let lpos = nav.lpos
            if mc and ie.finite(item.yaw) and lpos.heading_good_for_control {
                let yaw_err = geo.wrap_pi(item.yaw - lpos.heading)
                let yaw_timeout: float = nav.get_yaw_timeout()
                let timed_out = ie.ge(yaw_timeout, 0.0) and
                    now > self.time_item_started + int(yaw_timeout * 1000000.0)
                if ie.lt(math.fabs(yaw_err), nav.get_yaw_threshold()) or
                    status.is_vtol and not item.force_heading {
                    self.waypoint_yaw_reached = true
                } elif timed_out {
                    if not item.force_heading {
                        self.waypoint_yaw_reached = true
                    } elif status.nav_state == NAV_AUTO_MISSION {
                        nav.set_mission_failure_heading_timeout()
                    }
                }
            } else {
                self.waypoint_yaw_reached = true
            }
        }
        if self.waypoint_position_reached and self.waypoint_yaw_reached {
            let time_inside = self.get_time_inside(item)
            let time_inside_reached = ie.lt(time_inside, FLT_EPSILON) or
                now >= int(time_inside * 1000000.0) + self.time_wp_reached
            if time_inside_reached {
                let curr = nav.pos_sp_triplet.current
                let next = nav.pos_sp_triplet.next
                let range = geo.get_distance_to_next_waypoint(
                    curr.lat,
                    curr.lon,
                    next.lat,
                    next.lon
                )
                if item.loiter_exit_xtrack and
                    next.valid and
                    ie.finite(range) and
                    (c == NAV_CMD_LOITER_TIME_LIMIT or c == NAV_CMD_LOITER_TO_ALT) {
                    var bearing = geo.get_bearing_to_next_waypoint(
                        curr.lat,
                        curr.lon,
                        next.lat,
                        next.lon
                    )
                    let inner_angle = math.acos(ie.fmin(math.fabs(curr.loiter_radius / range), 1.0))
                    bearing = if curr.loiter_direction_counter_clockwise {
                        bearing + inner_angle
                    } else {
                        bearing - inner_angle
                    }
                    curr.type_ = SETPOINT_TYPE_POSITION
                    let (lat, lon) = geo.waypoint_from_heading_and_distance(
                        curr.lat,
                        curr.lon,
                        bearing,
                        math.fabs(curr.loiter_radius)
                    )
                    curr.lat = lat
                    curr.lon = lon
                }
                return true
            }
        }
        return false
    }

    #: Clear the reached flags for a new item.
    pub fn reset_mission_item_reached(self) -> void {
        self.waypoint_position_reached = false
        self.waypoint_yaw_reached = false
        self.time_wp_reached = 0
        self.time_item_started = 0
    }

    #: Publish a non-position mission item as a vehicle_command.
    pub fn issue_command(self, item: NavItem) -> void {
        if item_contains_position(item) or
            item.nav_cmd == NAV_CMD_CONDITION_GATE or
            item.nav_cmd == NAV_CMD_DO_LAND_START {
            return
        }
        let to_fw = item.nav_cmd == NAV_CMD_DO_VTOL_TRANSITION and
            ie.finite(item.time_inside) and
            int(item.time_inside) == VTOL_STATE_FW
        if to_fw and self.nav.front_transition_inhibited() { return }
        if item.nav_cmd == NAV_CMD_DO_MOUNT_CONTROL { self.nav.acquire_gimbal_control() }
        let cmd = zero_command(item.nav_cmd)
        cmd.param1 = item.param(0)
        cmd.param2 = item.param(1)
        cmd.param3 = item.param(2)
        cmd.param4 = item.param(3)
        cmd.param5 = item.param(4)
        cmd.param6 = item.param(5)
        cmd.param7 = item.param(6)
        if item.nav_cmd == NAV_CMD_DO_SET_ROI_LOCATION {
            cmd.param5 = item.lat
            cmd.param6 = item.lon
            if item.altitude_is_relative { cmd.param7 = item.altitude + self.nav.home.alt }
        }
        self.nav.publish_vehicle_command(cmd)
        if self.item_has_timeout(item) { self.timestamp_command_timeout = self.nav.now }
    }

    #: Hold time at the item (s): waypoints (multicopter), timed loiters and delays.
    pub fn get_time_inside(self, item: NavItem) -> float {
        if item.nav_cmd == NAV_CMD_WAYPOINT and self.nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING or
            item.nav_cmd == NAV_CMD_LOITER_TIME_LIMIT or
            item.nav_cmd == NAV_CMD_DELAY {
            return ie.fmax(item.time_inside, 0.0)
        }
        return 0.0
    }

    pub fn item_has_timeout(self, item: NavItem) -> bool {
        return item.nav_cmd == NAV_CMD_DO_WINCH or
            item.nav_cmd == NAV_CMD_DO_GRIPPER or
            item.nav_cmd == NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
    }

    #: Convert a position item into `sp`; false (and `sp` untouched) for other items.
    pub fn mission_item_to_position_setpoint(self, item: NavItem, sp: PositionSetpoint) -> bool {
        if not item_contains_position(item) { return false }
        let nav = self.nav
        sp.lat = item.lat
        sp.lon = item.lon
        sp.alt = self.abs_alt(item)
        sp.yaw = item.yaw
        sp.loiter_radius = if ie.gt(math.fabs(item.loiter_radius), FLT_EPSILON) {
            math.fabs(item.loiter_radius)
        } else {
            nav.get_default_loiter_rad()
        }
        sp.loiter_direction_counter_clockwise = ie.lt(item.loiter_radius, 0.0)
        sp.acceptance_radius = if ie.gt(item.acceptance_radius, FLT_EPSILON) and ie.finite(item.acceptance_radius) {
            item.acceptance_radius
        } else {
            nav.get_default_acceptance_radius()
        }
        sp.alt_acceptance_radius = math.NAN
        sp.cruising_speed = nav.get_cruising_speed()
        sp.cruising_throttle = nav.get_cruising_throttle()
        sp.gliding_enabled = ie.lt(nav.get_cruising_throttle(), FLT_EPSILON)
        let c = item.nav_cmd
        if c == NAV_CMD_IDLE {
            sp.type_ = SETPOINT_TYPE_IDLE
        } elif c == NAV_CMD_TAKEOFF or c == NAV_CMD_VTOL_TAKEOFF {
            var already_flying = nav.status.arming_state == ARMING_STATE_ARMED and
                not nav.land_detected.landed and
                not nav.land_detected.maybe_landed
            if nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING {
                already_flying = already_flying and nav.takeoff_state == TAKEOFF_STATE_FLIGHT
            }
            if already_flying {
                sp.type_ = SETPOINT_TYPE_POSITION
            } else {
                sp.type_ = SETPOINT_TYPE_TAKEOFF
                sp.yaw = math.NAN
            }
        } elif c == NAV_CMD_LAND or c == NAV_CMD_VTOL_LAND {
            sp.type_ = SETPOINT_TYPE_LAND
        } elif c == NAV_CMD_LOITER_TO_ALT {
            sp.alt = nav.gpos.alt
            sp.type_ = SETPOINT_TYPE_LOITER
        } elif c == NAV_CMD_LOITER_TIME_LIMIT or c == NAV_CMD_LOITER_UNLIMITED {
            sp.type_ = SETPOINT_TYPE_LOITER
        } else {
            sp.type_ = SETPOINT_TYPE_POSITION
        }
        sp.valid = true
        sp.timestamp = nav.now
        return true
    }

    pub fn set_loiter_item_common_fields(self, item: NavItem) -> void {
        item.nav_cmd = NAV_CMD_LOITER_UNLIMITED
        item.altitude_is_relative = false
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.yaw = math.NAN
        item.time_inside = 0.0
        item.autocontinue = false
        item.origin = ORIGIN_ONBOARD
    }

    pub fn set_loiter_item_from_current_position_setpoint(
        self,
        item: NavItem,
        ref: PositionSetpoint
    ) -> void {
        self.set_loiter_item_common_fields(item)
        item.lat = ref.lat
        item.lon = ref.lon
        item.altitude = ref.alt
        item.loiter_radius = if ref.loiter_direction_counter_clockwise {
            -ref.loiter_radius
        } else {
            ref.loiter_radius
        }
        item.yaw = ref.yaw
    }

    fn loiter_altitude_amsl(self) -> float {
        var alt: float = self.nav.gpos.alt
        let min_alt = float(self.nav.get_loiter_min_alt())
        if ie.gt(min_alt, FLT_EPSILON) { alt = ie.fmax(alt, self.nav.home.alt + min_alt) }
        return alt
    }

    pub fn set_loiter_item_from_current_position(self, item: NavItem) -> void {
        self.set_loiter_item_common_fields(item)
        item.lat = self.nav.gpos.lat
        item.lon = self.nav.gpos.lon
        item.altitude = self.loiter_altitude_amsl()
        item.loiter_radius = self.nav.get_default_loiter_rad()
        item.yaw = math.NAN
    }

    pub fn set_loiter_item_from_current_position_with_braking(self, item: NavItem) -> void {
        self.set_loiter_item_common_fields(item)
        let (lat, lon) = self.nav.preproject_stop_point()
        item.lat = lat
        item.lon = lon
        item.altitude = self.loiter_altitude_amsl()
        item.loiter_radius = self.nav.get_default_loiter_rad()
        item.yaw = math.NAN
    }

    pub fn set_loiter_from_last_link(self, item: NavItem) -> void {
        self.set_loiter_item_common_fields(item)
        let g = self.nav.gpos
        item.lat = g.lat
        item.lon = g.lon
        item.altitude = g.alt
        item.yaw = math.NAN
    }

    pub fn set_takeoff_item(self, item: NavItem, abs_altitude: float) -> void {
        item.nav_cmd = NAV_CMD_TAKEOFF
        item.lat = self.nav.gpos.lat
        item.lon = self.nav.gpos.lon
        item.yaw = math.NAN
        item.altitude = abs_altitude
        item.altitude_is_relative = false
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.loiter_radius = self.nav.get_default_loiter_rad()
        item.autocontinue = false
        item.origin = ORIGIN_ONBOARD
    }

    pub fn set_land_item(self, item: NavItem) -> void {
        if self.nav.force_vtol() {
            let cmd = zero_command(NAV_CMD_DO_VTOL_TRANSITION)
            cmd.param1 = float(VTOL_STATE_MC)
            self.nav.publish_vehicle_command(cmd)
        }
        item.nav_cmd = NAV_CMD_LAND
        if self.nav.lpos.xy_global {
            item.lat = self.nav.gpos.lat
            item.lon = self.nav.gpos.lon
        } else {
            item.lat = math.NAN
            item.lon = math.NAN
        }
        item.yaw = math.NAN
        item.altitude = 0.0
        item.altitude_is_relative = false
        item.loiter_radius = self.nav.get_default_loiter_rad()
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.time_inside = 0.0
        item.autocontinue = true
        item.origin = ORIGIN_ONBOARD
    }

    pub fn set_idle_item(self, item: NavItem) -> void {
        item.nav_cmd = NAV_CMD_IDLE
        item.lat = self.nav.home.lat
        item.lon = self.nav.home.lon
        item.altitude_is_relative = false
        item.altitude = self.nav.home.alt
        item.yaw = math.NAN
        item.loiter_radius = self.nav.get_default_loiter_rad()
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.time_inside = 0.0
        item.autocontinue = true
        item.origin = ORIGIN_ONBOARD
    }

    pub fn set_vtol_transition_item(self, item: NavItem, new_mode: int) -> void {
        item.nav_cmd = NAV_CMD_DO_VTOL_TRANSITION
        item.time_inside = float(new_mode)
        item.acceptance_radius = 0.0
        item.autocontinue = true
    }

    pub fn set_loiter_to_alt_mission_item(
        self,
        item: NavItem,
        lat: float,
        lon: float,
        alt: float,
        yaw: float,
        loiter_radius: float
    ) -> void {
        item.nav_cmd = NAV_CMD_LOITER_TO_ALT
        item.lat = lat
        item.lon = lon
        item.altitude = alt
        item.altitude_is_relative = false
        item.yaw = yaw
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.time_inside = 0.0
        item.autocontinue = true
        item.origin = ORIGIN_ONBOARD
        item.loiter_radius = loiter_radius
    }

    pub fn set_loiter_hold_mission_item(
        self,
        item: NavItem,
        lat: float,
        lon: float,
        alt: float,
        loiter_time: float,
        loiter_radius: float
    ) -> void {
        let autocontinue = ie.gt(loiter_time, -FLT_EPSILON)
        item.nav_cmd = if autocontinue {
            NAV_CMD_LOITER_TIME_LIMIT
        } else {
            NAV_CMD_LOITER_UNLIMITED
        }
        item.lat = lat
        item.lon = lon
        item.altitude = alt
        item.altitude_is_relative = false
        item.yaw = math.NAN
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.time_inside = ie.fmax(loiter_time, 0.0)
        item.autocontinue = autocontinue
        item.origin = ORIGIN_ONBOARD
        item.loiter_radius = loiter_radius
    }

    pub fn set_move_to_position_mission_item(
        self,
        item: NavItem,
        lat: float,
        lon: float,
        alt: float,
        yaw: float
    ) -> void {
        item.nav_cmd = NAV_CMD_WAYPOINT
        item.lat = lat
        item.lon = lon
        item.altitude = alt
        item.altitude_is_relative = false
        item.autocontinue = true
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.time_inside = 0.0
        item.origin = ORIGIN_ONBOARD
        item.yaw = yaw
    }

    pub fn set_land_mission_item(
        self,
        item: NavItem,
        lat: float,
        lon: float,
        alt: float,
        yaw: float
    ) -> void {
        item.nav_cmd = NAV_CMD_LAND
        item.lat = lat
        item.lon = lon
        item.altitude = alt
        item.yaw = yaw
        item.acceptance_radius = self.nav.get_acceptance_radius()
        item.time_inside = 0.0
        item.autocontinue = true
        item.origin = ORIGIN_ONBOARD
    }

    #: NAV_MIN_GND_DIST: stop a commanded descent near terrain and hold the current altitude.
    pub fn update_alt_to_avoid_terrain_collision(self, item: NavItem) -> void {
        let nav = self.nav
        let min_gnd: float = nav.params.get("NAV_MIN_GND_DIST")
        let lpos = nav.lpos
        if ie.gt(min_gnd, FLT_EPSILON) and
            self.mission_item.nav_cmd != NAV_CMD_LAND and
            self.mission_item.nav_cmd != NAV_CMD_VTOL_LAND and
            item_contains_position(item) and
            lpos.dist_bottom_valid and
            ie.lt(lpos.dist_bottom, min_gnd) and
            ie.gt(lpos.vz, FLT_EPSILON) and
            ie.gt(nav.gpos.alt - self.abs_alt(item), 2.0) {
            nav.mavlink_log(2, "Terrain collision risk, descent is stopped")
            nav.pos_sp_triplet.current.alt = nav.gpos.alt
            nav.set_position_setpoint_triplet_updated()
            self.mission_item.altitude = nav.gpos.alt
            self.mission_item.altitude_is_relative = false
        }
    }

    fn update_max_hagl_failsafe(self) -> void {
        let nav = self.nav
        let target_alt: float = nav.pos_sp_triplet.current.alt
        let max_alt = ie.fmin(nav.lpos.hagl_max_z, nav.lpos.hagl_max_xy)
        let gpos = nav.gpos
        if not nav.status_in_transition_to_fw() and
            gpos.terrain_alt_valid and
            ie.gt(target_alt - gpos.terrain_alt, max_alt) {
            nav.mavlink_log(6, "Target altitude higher than max HAGL")
            nav.trigger_hagl_failsafe(self.state_id)
            self.set_loiter_item_from_current_position(self.mission_item)
            self.mission_item_to_position_setpoint(self.mission_item, nav.pos_sp_triplet.current)
            nav.set_position_setpoint_triplet_updated()
        }
    }

    #: navigator_mission_item for logging, `sequence_current` as given.
    pub fn navigator_mission_item(self, sequence_current: int) -> NavigatorMissionItem {
        let m = self.mission_item
        let n = NavigatorMissionItem()
        n.timestamp = self.nav.now
        n.sequence_current = sequence_current
        n.nav_cmd = m.nav_cmd
        n.latitude = m.lat
        n.longitude = m.lon
        n.altitude = m.altitude
        n.time_inside = self.get_time_inside(m)
        n.acceptance_radius = m.acceptance_radius
        n.loiter_radius = m.loiter_radius
        n.yaw = m.yaw
        n.frame = m.frame
        n.origin = m.origin
        n.loiter_exit_xtrack = m.loiter_exit_xtrack
        n.force_heading = m.force_heading
        n.altitude_is_relative = m.altitude_is_relative
        n.autocontinue = m.autocontinue
        n.vtol_back_transition = m.vtol_back_transition
        return n
    }
}
