#: PX4's mission feasibility checks (MissionFeasibility/FeasibilityChecker.cpp, mission_feasibility_checker.cpp):
#: item validity, takeoff and landing rules, MIS_DIST_1WP, DO_JUMP targets and the geofence path check.
import std.math as math
import .ieee as ie
import .navgeo as geo
from .nav_items import NavItem, item_contains_position
from .nav_items import NAV_CMD_IDLE, NAV_CMD_WAYPOINT, NAV_CMD_LOITER_UNLIMITED, NAV_CMD_LOITER_TIME_LIMIT, NAV_CMD_RETURN_TO_LAUNCH
from .nav_items import NAV_CMD_LAND, NAV_CMD_TAKEOFF, NAV_CMD_LOITER_TO_ALT, NAV_CMD_VTOL_TAKEOFF, NAV_CMD_VTOL_LAND, NAV_CMD_DELAY
from .nav_items import NAV_CMD_CONDITION_GATE, NAV_CMD_DO_WINCH, NAV_CMD_DO_GRIPPER, NAV_CMD_DO_AUTOTUNE_ENABLE, NAV_CMD_DO_JUMP
from .nav_items import NAV_CMD_DO_CHANGE_SPEED, NAV_CMD_DO_SET_HOME, NAV_CMD_DO_LAND_START, NAV_CMD_DO_TRIGGER_CONTROL
from .nav_items import NAV_CMD_DO_DIGICAM_CONTROL, NAV_CMD_COMPONENT_ARM_DISARM, NAV_CMD_IMAGE_START_CAPTURE
from .nav_items import NAV_CMD_IMAGE_STOP_CAPTURE, NAV_CMD_VIDEO_START_CAPTURE, NAV_CMD_VIDEO_STOP_CAPTURE, NAV_CMD_DO_CONTROL_VIDEO
from .nav_items import NAV_CMD_DO_MOUNT_CONFIGURE, NAV_CMD_DO_MOUNT_CONTROL, NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
from .nav_items import NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE, NAV_CMD_DO_SET_ACTUATOR, NAV_CMD_DO_SET_ROI, NAV_CMD_DO_SET_ROI_LOCATION
from .nav_items import NAV_CMD_DO_SET_ROI_WPNEXT_OFFSET, NAV_CMD_DO_SET_ROI_NONE, NAV_CMD_DO_SET_CAM_TRIGG_DIST, NAV_CMD_OBLIQUE_SURVEY
from .nav_items import NAV_CMD_DO_SET_CAM_TRIGG_INTERVAL, NAV_CMD_SET_CAMERA_MODE, NAV_CMD_SET_CAMERA_SOURCE, NAV_CMD_SET_CAMERA_ZOOM
from .nav_items import NAV_CMD_SET_CAMERA_FOCUS, NAV_CMD_DO_VTOL_TRANSITION
from .geofence import PathCheck, MAX_PATH_CHECKS
from .topics import VEHICLE_TYPE_ROTARY_WING, VEHICLE_TYPE_FIXED_WING

const FLT_EPSILON: float = 1.1920928955078125e-07
const VT_ROTARY: int = 0
const VT_FIXED: int = 1
const VT_VTOL: int = 2
const VT_OTHER: int = 3
const JUMP_POSITION: int = 0
const JUMP_JUMP: int = 1

let _SUPPORTED: list[int] = [
    NAV_CMD_IDLE,
    NAV_CMD_WAYPOINT,
    NAV_CMD_LOITER_UNLIMITED,
    NAV_CMD_LOITER_TIME_LIMIT,
    NAV_CMD_RETURN_TO_LAUNCH,
    NAV_CMD_LAND,
    NAV_CMD_TAKEOFF,
    NAV_CMD_LOITER_TO_ALT,
    NAV_CMD_VTOL_TAKEOFF,
    NAV_CMD_VTOL_LAND,
    NAV_CMD_DELAY,
    NAV_CMD_CONDITION_GATE,
    NAV_CMD_DO_WINCH,
    NAV_CMD_DO_GRIPPER,
    NAV_CMD_DO_AUTOTUNE_ENABLE,
    NAV_CMD_DO_JUMP,
    NAV_CMD_DO_CHANGE_SPEED,
    NAV_CMD_DO_SET_HOME,
    NAV_CMD_DO_LAND_START,
    NAV_CMD_DO_TRIGGER_CONTROL,
    NAV_CMD_DO_DIGICAM_CONTROL,
    NAV_CMD_COMPONENT_ARM_DISARM,
    NAV_CMD_IMAGE_START_CAPTURE,
    NAV_CMD_IMAGE_STOP_CAPTURE,
    NAV_CMD_VIDEO_START_CAPTURE,
    NAV_CMD_VIDEO_STOP_CAPTURE,
    NAV_CMD_DO_CONTROL_VIDEO,
    NAV_CMD_DO_MOUNT_CONFIGURE,
    NAV_CMD_DO_MOUNT_CONTROL,
    NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
    NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
    NAV_CMD_DO_SET_ACTUATOR,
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
    NAV_CMD_DO_VTOL_TRANSITION,
]

let _NOT_POSITION_FOR_TAKEOFF: list[int] = [
    NAV_CMD_IDLE,
    NAV_CMD_DELAY,
    NAV_CMD_DO_JUMP,
    NAV_CMD_DO_CHANGE_SPEED,
    NAV_CMD_DO_SET_HOME,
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
    NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW,
    NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE,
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
    NAV_CMD_DO_VTOL_TRANSITION,
]

#: FeasibilityChecker: per-item checks run in mission order; `nav` supplies params, Home, status and messages.
pub class FeasibilityChecker {
    pub var nav: any
    pub var mission_validity_failed: bool
    pub var takeoff_failed: bool
    pub var land_pattern_validity_failed: bool
    pub var distance_between_waypoints_failed: bool
    pub var fixed_wing_land_approach_failed: bool
    pub var takeoff_land_available_failed: bool
    pub var items_fit_to_vehicle_type_failed: bool
    var is_landed: bool
    var home_alt_msl: float
    var home_lat: float
    var home_lon: float
    var vehicle_type: int
    var dist_1wp: float
    var takeoff_land_req: int
    var found_item_with_position: bool
    var has_vtol_takeoff: bool
    var has_takeoff: bool
    var landing_valid: bool
    var do_land_start_index: int
    var landing_approach_index: int
    var first_waypoint_found: bool
    var last_lat: float
    var last_lon: float
    var last_cmd: int

    pub fn init(self, nav: any) {
        self.nav = nav
        self.is_landed = false
        self.home_alt_msl = math.NAN
        self.home_lat = math.NAN
        self.home_lon = math.NAN
        self.vehicle_type = VT_ROTARY
        self.dist_1wp = 0.0
        self.takeoff_land_req = 0
        self.reset()
    }

    #: Clear the per-mission state.
    pub fn reset(self) -> void {
        self.mission_validity_failed = false
        self.takeoff_failed = false
        self.land_pattern_validity_failed = false
        self.distance_between_waypoints_failed = false
        self.fixed_wing_land_approach_failed = false
        self.takeoff_land_available_failed = false
        self.items_fit_to_vehicle_type_failed = false
        self.found_item_with_position = false
        self.has_vtol_takeoff = false
        self.has_takeoff = false
        self.landing_valid = false
        self.do_land_start_index = -1
        self.landing_approach_index = -1
        self.first_waypoint_found = false
        self.last_lat = math.NAN
        self.last_lon = math.NAN
        self.last_cmd = -1
    }

    #: Whether any check failed.
    pub fn some_check_failed(self) -> bool {
        return self.mission_validity_failed or
            self.takeoff_failed or
            self.land_pattern_validity_failed or
            self.distance_between_waypoints_failed or
            self.fixed_wing_land_approach_failed or
            self.takeoff_land_available_failed or
            self.items_fit_to_vehicle_type_failed
    }

    fn update_data(self) -> void {
        let nav = self.nav
        let home = nav.home
        self.home_lat = if home.valid_hpos { home.lat } else { math.NAN }
        self.home_lon = if home.valid_hpos { home.lon } else { math.NAN }
        self.home_alt_msl = if home.valid_alt { home.alt } else { math.NAN }
        let status = nav.status
        if status.is_vtol {
            self.vehicle_type = VT_VTOL
        } elif status.vehicle_type == VEHICLE_TYPE_ROTARY_WING {
            self.vehicle_type = VT_ROTARY
        } elif status.vehicle_type == VEHICLE_TYPE_FIXED_WING {
            self.vehicle_type = VT_FIXED
        } else {
            self.vehicle_type = VT_OTHER
        }
        self.is_landed = nav.land_detected.landed
        self.dist_1wp = nav.params.get("MIS_DIST_1WP")
        self.takeoff_land_req = nav.params.get_int("MIS_TKO_LAND_REQ")
    }

    fn log(self, text: str) -> void { self.nav.mavlink_log(2, text) }

    #: Check one item; false when the item itself is invalid (the remaining checks are then skipped).
    pub fn process_next_item(self, item: NavItem, current_index: int, total_count: int) -> bool {
        if current_index == 0 {
            self.reset()
            self.update_data()
        }
        if not self.mission_validity_failed {
            self.mission_validity_failed = not self.check_mission_item_validity(item, current_index)
        }
        if self.mission_validity_failed { return false }
        if not self.distance_between_waypoints_failed {
            self.distance_between_waypoints_failed = not self.check_distances_between_waypoints(item)
        }
        if not self.first_waypoint_found {
            let _r = self.check_horizontal_distance_to_first_waypoint(item)
        }
        if not self.takeoff_failed { self.takeoff_failed = not self.check_takeoff(item) }
        if not self.items_fit_to_vehicle_type_failed {
            self.items_fit_to_vehicle_type_failed = not self.check_items_fit_to_vehicle_type(item)
        }
        if self.vehicle_type == VT_VTOL or self.vehicle_type == VT_FIXED {
            if not self.land_pattern_validity_failed {
                self.land_pattern_validity_failed = not self.check_land_pattern_validity(item, current_index, total_count - 1)
            }
        } elif self.vehicle_type == VT_ROTARY {
            self.landing_valid = self.landing_valid or item.nav_cmd == NAV_CMD_LAND
        }
        if current_index == total_count - 1 {
            self.takeoff_land_available_failed = not self.check_takeoff_land_available()
        }
        return true
    }

    fn check_mission_item_validity(self, item: NavItem, current_index: int) -> bool {
        if item.altitude_is_relative and
            not ie.finite(self.home_alt_msl) and
            item_contains_position(item) {
            self.log(f"Mission rejected: No home pos, WP {current_index + 1} uses rel alt")
            return false
        }
        if not item.nav_cmd in _SUPPORTED {
            self.log(f"Mission rejected: item {current_index + 1}: unsupported cmd: {item.nav_cmd}")
            return false
        }
        if item.nav_cmd == NAV_CMD_DO_JUMP and
            (item.do_jump_mission_index < 0 or item.do_jump_mission_index >= current_index) {
            self.log(f"Mission rejected: DO_JUMP {current_index + 1} must target an earlier item")
            return false
        }
        if current_index == 0 and item.nav_cmd == NAV_CMD_LAND and self.is_landed {
            self.log("Mission rejected: starts with landing")
            return false
        }
        return true
    }

    fn check_takeoff(self, item: NavItem) -> bool {
        if item.nav_cmd == NAV_CMD_TAKEOFF or item.nav_cmd == NAV_CMD_VTOL_TAKEOFF {
            let takeoff_alt = if item.altitude_is_relative {
                item.altitude
            } else {
                item.altitude - self.home_alt_msl
            }
            if ie.lt(takeoff_alt, FLT_EPSILON) {
                self.log("Mission rejected: Takeoff altitude below home altitude!")
                return false
            }
            if not self.has_vtol_takeoff {
                self.has_vtol_takeoff = item.nav_cmd == NAV_CMD_VTOL_TAKEOFF
            }
            self.has_takeoff = true
            if self.found_item_with_position {
                self.log("Mission rejected: takeoff not first waypoint item")
                return false
            }
        }
        if not self.found_item_with_position {
            self.found_item_with_position = not item.nav_cmd in _NOT_POSITION_FOR_TAKEOFF
        }
        return true
    }

    fn check_land_pattern_validity(
        self,
        item: NavItem,
        current_index: int,
        last_index: int
    ) -> bool {
        if item.nav_cmd == NAV_CMD_DO_LAND_START {
            if self.do_land_start_index >= 0 {
                self.log("Mission rejected: more than one land start.")
                return false
            }
            self.do_land_start_index = current_index
        }
        let land_start_found = self.do_land_start_index >= 0
        if item.nav_cmd == NAV_CMD_LAND or item.nav_cmd == NAV_CMD_VTOL_LAND {
            if current_index > 0 {
                self.landing_approach_index = current_index - 1
            } else {
                self.log("Mission rejected: starts with land waypoint.")
                return false
            }
        } elif item.nav_cmd == NAV_CMD_RETURN_TO_LAUNCH {
            if land_start_found and self.do_land_start_index < current_index {
                self.log("Mission rejected: land start item before Return item is not possible.")
                return false
            }
        }
        if current_index == last_index and
            land_start_found and
            self.do_land_start_index > self.landing_approach_index {
            self.log("Mission rejected: invalid land start.")
            return false
        }
        self.landing_valid = self.landing_approach_index >= 0
        return true
    }

    fn both_or_neither(self) -> bool {
        let result = self.has_takeoff == self.landing_valid
        if not result and self.has_takeoff {
            self.log("Mission rejected: Add Landing item or remove Takeoff.")
        } elif not result and self.landing_valid {
            self.log("Mission rejected: Add Takeoff item or remove Landing.")
        }
        return result
    }

    fn check_takeoff_land_available(self) -> bool {
        let req = self.takeoff_land_req
        if req == 1 {
            if not self.has_takeoff { self.log("Mission rejected: Takeoff waypoint required.") }
            return self.has_takeoff
        }
        if req == 2 {
            if not self.landing_valid {
                self.log("Mission rejected: Landing waypoint/pattern required.")
            }
            return self.landing_valid
        }
        if req == 3 {
            let ok = self.has_takeoff and self.landing_valid
            if not ok { self.log("Mission rejected: Takeoff or Landing item missing.") }
            return ok
        }
        if req == 4 { return self.both_or_neither() }
        if req == 5 {
            if self.is_landed { return self.both_or_neither() }
            if not self.landing_valid {
                self.log("Mission rejected: Landing waypoint/pattern required.")
            }
            return self.landing_valid
        }
        return true
    }

    fn check_horizontal_distance_to_first_waypoint(self, item: NavItem) -> bool {
        if ie.gt(self.dist_1wp, FLT_EPSILON) and
            ie.finite(self.home_lat) and
            ie.finite(self.home_lon) and
            item_contains_position(item) {
            self.first_waypoint_found = true
            let d = geo.get_distance_to_next_waypoint(
                item.lat,
                item.lon,
                self.home_lat,
                self.home_lon
            )
            if ie.lt(d, self.dist_1wp) { return true }
            self.log(f"First waypoint far away from home: {int(d)}m. Correct mission loaded?")
            return false
        }
        return true
    }

    fn check_distances_between_waypoints(self, item: NavItem) -> bool {
        if not item_contains_position(item) { return true }
        if ie.finite(self.last_lat) and ie.finite(self.last_lon) {
            let d = geo.get_distance_to_next_waypoint(
                item.lat,
                item.lon,
                self.last_lat,
                self.last_lon
            )
            if ie.lt(d, 0.05) and
                (item.nav_cmd == NAV_CMD_CONDITION_GATE or self.last_cmd == NAV_CMD_CONDITION_GATE) {
                self.log(f"Distance between waypoint and gate too close: {int(d)} meters")
                return false
            }
        }
        self.last_lat = item.lat
        self.last_lon = item.lon
        self.last_cmd = item.nav_cmd
        return true
    }

    fn check_items_fit_to_vehicle_type(self, item: NavItem) -> bool {
        let c = item.nav_cmd
        if self.vehicle_type != VT_VTOL and
            (c == NAV_CMD_VTOL_TAKEOFF or c == NAV_CMD_VTOL_LAND or c == NAV_CMD_DO_VTOL_TRANSITION) {
            self.log("Mission rejected: Mission contains VTOL items but vehicle is not a VTOL")
            return false
        }
        return true
    }
}

class PathBatch {
    pub var paths: list[PathCheck]
    pub var is_jump: list[bool]
    pub var indices: list[int]

    pub fn init(self) {
        self.paths = []
        self.is_jump = []
        self.indices = []
    }
}

#: MissionFeasibilityChecker: the whole-mission check run when a mission is uploaded or rechecked.
pub class MissionFeasibilityChecker {
    pub var nav: any
    pub var checker: FeasibilityChecker

    pub fn init(self, nav: any) {
        self.nav = nav
        self.checker = FeasibilityChecker(nav)
    }

    #: `checkMissionFeasible` over the stored items; sets mission_result.warning.
    pub fn check_mission_feasible(self, items: list[NavItem]) -> bool {
        let nav = self.nav
        nav.mission_result_state.warning = false
        let home_valid: bool = nav.home_global_position_valid()
        if items.len() <= 0 { return false }
        if not nav.home_alt_valid() {
            nav.mavlink_log(6, "Not yet ready for mission, no position lock.")
            return false
        }
        var failed = false
        for i in 0..items.len() {
            let item = items[i]
            if not self.checker.process_next_item(item, i, items.len()) {
                failed = true
                break
            }
            if item.nav_cmd == NAV_CMD_DO_JUMP and not self.check_jump_target(items, item, i) {
                failed = true
                break
            }
        }
        failed = failed or self.checker.some_check_failed()
        failed = failed or not self.check_mission_against_geofence(items, nav.home.alt, home_valid)
        nav.mission_result_state.warning = failed
        return not failed
    }

    fn find_jump_target(
        self,
        items: list[NavItem],
        target_index: int,
        jump_index: int
    ) -> tuple[int, int] {
        var i = target_index
        while i >= 0 and i < jump_index {
            let item = items[i]
            if item.nav_cmd == NAV_CMD_DO_JUMP { return (JUMP_JUMP, i) }
            if item_contains_position(item) { return (JUMP_POSITION, i) }
            i += 1
        }
        return (JUMP_JUMP, i)
    }

    fn check_jump_target(self, items: list[NavItem], jump: NavItem, jump_index: int) -> bool {
        let (kind, _i) = self.find_jump_target(items, jump.do_jump_mission_index, jump_index)
        if kind == JUMP_POSITION { return true }
        self.nav.mavlink_log(
            2,
            f"Mission rejected: DO_JUMP {jump_index + 1} target reaches a DO_JUMP before a waypoint"
        )
        return false
    }

    fn add_path(self, batch: PathBatch, path: PathCheck, index: int, is_jump: bool) -> bool {
        batch.paths.push(path)
        batch.is_jump.push(is_jump)
        batch.indices.push(index)
        return batch.paths.len() < MAX_PATH_CHECKS or self.check_batch(batch)
    }

    fn check_batch(self, batch: PathBatch) -> bool {
        if batch.paths.len() == 0 { return true }
        let results = self.nav.geofence.check_path_batch(batch.paths)
        if results is null {
            self.nav.mavlink_log(2, "Mission rejected: geofence path check unavailable")
            return false
        }
        let r: list[bool] = results ?? []
        for i in 0..batch.paths.len() {
            if not r[i] {
                let waypoint = batch.indices[i] + 1
                if ie.gt(batch.paths[i].end_radius, 0.0) {
                    self.nav.mavlink_log(
                        2,
                        f"Geofence breach by loiter circle of waypoint {waypoint}"
                    )
                } elif batch.is_jump[i] {
                    self.nav.mavlink_log(2, f"Geofence breach on DO_JUMP {waypoint} path")
                } else {
                    self.nav.mavlink_log(2, f"Geofence breach on path to waypoint {waypoint}")
                }
                return false
            }
        }
        batch.paths = []
        batch.is_jump = []
        batch.indices = []
        return true
    }

    fn check_mission_against_geofence(
        self,
        items: list[NavItem],
        home_alt: float,
        home_valid: bool
    ) -> bool {
        let nav = self.nav
        let fence = nav.geofence
        if fence.is_home_required() and not home_valid {
            nav.mavlink_log(2, "Geofence requires valid home position")
            return false
        }
        if not fence.is_ready_for_path_checks() {
            nav.mavlink_log(2, "Mission rejected: geofence path check unavailable")
            return false
        }
        let circling = nav.status.is_vtol or nav.status.vehicle_type == VEHICLE_TYPE_FIXED_WING
        let batch = PathBatch()
        var prev_lat = 0.0
        var prev_lon = 0.0
        var have_previous = false
        var end_loiter_radius = 0.0
        var end_loiter_item = 0
        var failure = 0
        var failed_item = 0
        for i in 0..items.len() {
            let item = items[i]
            if item.nav_cmd == NAV_CMD_DO_JUMP {
                if item.do_jump_repeat_count == 0 or not have_previous { continue }
                let (kind, idx) = self.find_jump_target(items, item.do_jump_mission_index, i)
                if kind == JUMP_POSITION {
                    let t = items[idx]
                    if not self.add_path(batch, PathCheck(prev_lat, prev_lon, t.lat, t.lon, 0.0), i, true) {
                        return false
                    }
                }
                continue
            }
            if not item_contains_position(item) { continue }
            if item.altitude_is_relative and not home_valid {
                failure = 2
                failed_item = i
                break
            }
            let altitude = if item.altitude_is_relative {
                item.altitude + home_alt
            } else {
                item.altitude
            }
            var point_valid = ie.finite(item.lat) and
                ie.finite(item.lon) and
                ie.finite(altitude) and
                ie.le(math.fabs(item.lat), 90.0) and
                ie.le(math.fabs(item.lon), 180.0)
            if point_valid {
                if not have_previous {
                    point_valid = fence.check_point_against_all_geofences(
                        item.lat,
                        item.lon,
                        altitude
                    )
                } else {
                    point_valid = fence.is_closer_than_max_dist_to_home(item.lat, item.lon, altitude) and
                        fence.is_below_max_altitude(altitude) and
                        fence.is_within_altitude_band(altitude)
                }
            }
            if not point_valid {
                failure = 3
                failed_item = i
                break
            }
            if not have_previous {
                prev_lat = item.lat
                prev_lon = item.lon
                have_previous = true
            }
            if not self.add_path(batch, PathCheck(prev_lat, prev_lon, item.lat, item.lon, 0.0), i, false) {
                return false
            }
            prev_lat = item.lat
            prev_lon = item.lon
            end_loiter_radius = 0.0
            if not circling or item.nav_cmd == NAV_CMD_LAND or item.nav_cmd == NAV_CMD_VTOL_LAND {
                continue
            }
            let radius = if ie.gt(math.fabs(item.loiter_radius), FLT_EPSILON) {
                math.fabs(item.loiter_radius)
            } else {
                nav.get_default_loiter_rad()
            }
            if item.nav_cmd == NAV_CMD_LOITER_UNLIMITED or
                item.nav_cmd == NAV_CMD_LOITER_TIME_LIMIT or
                item.nav_cmd == NAV_CMD_LOITER_TO_ALT {
                if not self.add_path(batch, PathCheck(item.lat, item.lon, item.lat, item.lon, radius), i, false) {
                    return false
                }
            } else {
                end_loiter_radius = radius
                end_loiter_item = i
            }
        }
        if failure == 0 and not ie.le(end_loiter_radius, 0.0) {
            if not self.add_path(batch, PathCheck(prev_lat, prev_lon, prev_lat, prev_lon, end_loiter_radius), end_loiter_item, false) {
                return false
            }
        }
        if not self.check_batch(batch) { return false }
        if failure == 2 {
            nav.mavlink_log(2, "Geofence requires valid home position")
            return false
        }
        if failure == 3 {
            nav.mavlink_log(2, f"Geofence violation for waypoint {failed_item + 1}")
            return false
        }
        return true
    }
}
