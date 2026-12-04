#: PX4's Mission mode (mission_base.cpp and mission.cpp): mission storage state, feasibility verdicts, the current
#: item and its takeoff, climb and landing work items, DO_JUMP traversal, mission_result, end of mission behaviour.
import std.math as math
import .ieee as ie
import .navgeo as geo
from .mission_block import MissionBlock, zero_setpoint, assign_setpoint, absolute_altitude_for_item, loiter_radius_abs
from .mission_block import FLT_EPSILON, DBL_EPSILON, FLT_MAX, VTOL_STATE_MC, VTOL_STATE_FW
from .nav_items import NavItem, item_contains_position
from .nav_items import NAV_CMD_IDLE, NAV_CMD_WAYPOINT, NAV_CMD_LAND, NAV_CMD_TAKEOFF, NAV_CMD_LOITER_TO_ALT, NAV_CMD_VTOL_TAKEOFF
from .nav_items import NAV_CMD_VTOL_LAND, NAV_CMD_DELAY, NAV_CMD_DO_JUMP, NAV_CMD_DO_CHANGE_SPEED, NAV_CMD_DO_VTOL_TRANSITION
from .nav_items import NAV_CMD_CONDITION_GATE, NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE, NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW
from .nav_items import NAV_CMD_SET_CAMERA_MODE, NAV_CMD_DO_SET_CAM_TRIGG_DIST, NAV_CMD_DO_TRIGGER_CONTROL, NAV_CMD_IMAGE_START_CAPTURE
from .nav_items import NAV_CMD_IMAGE_STOP_CAPTURE
from .feasibility import MissionFeasibilityChecker
from .geofence import GF_STATUS_READY
from .topics import Mission, PositionSetpoint, NAV_AUTO_MISSION, VEHICLE_TYPE_ROTARY_WING, VEHICLE_TYPE_FIXED_WING
from .topics import ARMING_STATE_ARMED, ROI_NONE, ROI_LOCATION, ROI_WPNEXT

pub const WORK_ITEM_TYPE_DEFAULT: int = 0
pub const WORK_ITEM_TYPE_CLIMB: int = 1
pub const WORK_ITEM_TYPE_MOVE_TO_LAND: int = 2
pub const WORK_ITEM_TYPE_ALIGN_TO_LAND: int = 3
pub const WORK_ITEM_TYPE_ALIGN_HEADING: int = 4
pub const WORK_ITEM_TYPE_TRANSITION_AFTER_TAKEOFF: int = 5
pub const WORK_ITEM_TYPE_MOVE_TO_LAND_AFTER_TRANSITION: int = 6
pub const WORK_ITEM_TYPE_PRECISION_LAND: int = 7
pub const MISSION_TYPE_NONE: int = 0
pub const MISSION_TYPE_MISSION: int = 1
const CHECK_UNCHECKED: int = 0
const CHECK_DEFERRED: int = 1
const CHECK_COMPLETE: int = 2
const MAX_JUMP_ITERATION: int = 10
const FOLLOW: int = 0
const IGNORE_JUMPS: int = 1

#: `position_setpoint_equal`.
pub fn position_setpoint_equal(p1: PositionSetpoint, p2: PositionSetpoint) -> bool {
    return p1.valid == p2.valid and
        p1.type_ == p2.type_ and
        ie.lt(math.fabs(p1.vx - p2.vx), FLT_EPSILON) and
        ie.lt(math.fabs(p1.vy - p2.vy), FLT_EPSILON) and
        ie.lt(math.fabs(p1.vz - p2.vz), FLT_EPSILON) and
        ie.lt(math.fabs(p1.lat - p2.lat), DBL_EPSILON) and
        ie.lt(math.fabs(p1.lon - p2.lon), DBL_EPSILON) and
        ie.lt(math.fabs(p1.alt - p2.alt), FLT_EPSILON) and
        (ie.lt(math.fabs(p1.yaw - p2.yaw), FLT_EPSILON) or not ie.finite(p1.yaw) and not ie.finite(p2.yaw)) and
        ie.lt(math.fabs(p1.loiter_radius - p2.loiter_radius), FLT_EPSILON) and
        p1.loiter_direction_counter_clockwise == p2.loiter_direction_counter_clockwise and
        ie.lt(math.fabs(p1.acceptance_radius - p2.acceptance_radius), FLT_EPSILON) and
        ie.lt(math.fabs(p1.cruising_speed - p2.cruising_speed), FLT_EPSILON) and
        (ie.lt(math.fabs(p1.cruising_throttle - p2.cruising_throttle), FLT_EPSILON) or not ie.finite(p1.cruising_throttle) and not ie.finite(p2.cruising_throttle))
}

#: Mission mode (MissionBase with Mission's overrides).
pub class MissionMode extends MissionBlock {
    pub var mission: Mission
    pub var work_item_type: int
    pub var mission_type: int
    pub var is_current_planned_mission_item_valid: bool
    pub var mission_has_been_activated: bool
    pub var mission_check_state: int
    pub var system_disarmed_while_inactive: bool
    pub var mission_init_climb_altitude_amsl: float
    pub var inactivation_index: int
    pub var mission_activation_index: int
    pub var home_update_counter: int
    pub var align_heading_necessary: bool
    pub var feasibility: MissionFeasibilityChecker
    var mission_generation: int
    var last_gimbal_configure_item: NavItem
    var last_gimbal_control_item: NavItem
    var last_camera_mode_item: NavItem
    var last_camera_trigger_item: NavItem
    var last_speed_change_item: NavItem

    pub fn init(self, nav: any) {
        super.init(nav, NAV_AUTO_MISSION)
        self.mission = Mission()
        self.work_item_type = WORK_ITEM_TYPE_DEFAULT
        self.mission_type = MISSION_TYPE_NONE
        self.is_current_planned_mission_item_valid = false
        self.mission_has_been_activated = false
        self.mission_check_state = CHECK_UNCHECKED
        self.system_disarmed_while_inactive = false
        self.mission_init_climb_altitude_amsl = math.NAN
        self.inactivation_index = -1
        self.mission_activation_index = -1
        self.home_update_counter = 0
        self.align_heading_necessary = false
        self.feasibility = MissionFeasibilityChecker(nav)
        self.mission_generation = 0
        self.last_gimbal_configure_item = NavItem()
        self.last_gimbal_control_item = NavItem()
        self.last_camera_mode_item = NavItem()
        self.last_camera_trigger_item = NavItem()
        self.last_speed_change_item = NavItem()
    }

    fn update_mavlink_mission(self) -> void {
        let nav = self.nav
        if nav.mission_generation == self.mission_generation { return }
        self.mission_generation = nav.mission_generation
        let new_mission: Mission = nav.mission_topic.copy()
        let items_changed = new_mission.mission_id != self.mission.mission_id
        let geofence_changed = new_mission.geofence_id != self.mission.geofence_id
        let data_changed = items_changed or
            new_mission.mission_dataman_id != self.mission.mission_dataman_id or
            new_mission.current_seq != self.mission.current_seq
        if new_mission.current_seq < 0 {
            let s = self.mission.current_seq
            new_mission.current_seq = if s < 0 {
                0
            } elif s > new_mission.count - 1 {
                new_mission.count - 1
            } else {
                s
            }
        }
        self.mission = new_mission
        if items_changed {
            self.mission_check_state = CHECK_UNCHECKED
            self.check_mission_valid(false)
        } elif geofence_changed and self.mission_check_state == CHECK_COMPLETE {
            self.mission_check_state = CHECK_UNCHECKED
        }
        if data_changed {
            if self.is_active() {
                self.mission_has_been_activated = true
                nav.reset_triplets()
                self.update_mission()
                self.set_mission_items()
            } elif items_changed {
                self.mission_has_been_activated = false
            }
            self.inactivation_index = -1
        }
        self.is_current_planned_mission_item_valid = self.is_mission_valid()
    }

    fn recheck_after_home_update_on_ground(self) -> void {
        let nav = self.nav
        let status = nav.status
        let on_ground_before_first_takeoff = status.takeoff_time == 0 and nav.land_detected.landed
        if status.arming_state == ARMING_STATE_ARMED and
            on_ground_before_first_takeoff and
            self.mission_check_state == CHECK_COMPLETE and
            nav.mission_result_state.home_position_counter != nav.home.update_count {
            self.mission_check_state = CHECK_UNCHECKED
        }
    }

    pub fn on_inactive(self) -> void {
        self.recheck_after_home_update_on_ground()
        self.update_mavlink_mission()
        if self.mission_check_state != CHECK_COMPLETE {
            self.check_mission_valid(false)
            self.is_current_planned_mission_item_valid = self.is_mission_valid()
        }
        if self.nav.status.arming_state != ARMING_STATE_ARMED {
            self.system_disarmed_while_inactive = true
        }
    }

    pub fn on_inactivation(self) -> void {
        let nav = self.nav
        nav.disable_camera_trigger()
        nav.stop_capturing_images()
        if not nav.land_detected.landed { nav.activate_set_gimbal_neutral_timer(nav.now) }
        self.work_item_type = WORK_ITEM_TYPE_DEFAULT
        nav.mission_result_state.seq_reached = -1
        self.mission_type = MISSION_TYPE_NONE
        self.inactivation_index = self.mission.current_seq
    }

    pub fn on_activation(self) -> void {
        let nav = self.nav
        self.check_mission_valid(true)
        nav.reset_triplets()
        self.check_mission_restart()
        self.mission_has_been_activated = true
        self.system_disarmed_while_inactive = false
        self.update_mission()
        if self.mission.current_seq > 0 {
            self.reset_item_cache()
            self.update_cached_items_up_to_index(self.mission.current_seq - 1)
        }
        var resume_on_previous = false
        if self.inactivation_index > 0 and self.camera_was_triggering() {
            let found = self.get_previous_position_items(self.inactivation_index, 1, FOLLOW)
            if found.len() == 1 {
                self.set_mission_index(found[0])
                self.align_heading_necessary = true
                resume_on_previous = true
            }
        }
        if not resume_on_previous { self.replay_cached_speed_change_items() }
        self.check_climb_required(self.mission.current_seq)
        self.set_mission_items()
        self.mission_activation_index = self.mission.current_seq
        self.inactivation_index = -1
        nav.reset_cruising_speed()
    }

    pub fn on_active(self) -> void {
        let nav = self.nav
        self.recheck_after_home_update_on_ground()
        self.update_mavlink_mission()
        self.update_mission_alt_after_home_changed()
        if self.mission_check_state != CHECK_COMPLETE {
            self.check_mission_valid(false)
            self.is_current_planned_mission_item_valid = self.is_mission_valid()
            if self.mission_check_state == CHECK_COMPLETE {
                self.update_mission()
                self.set_mission_items()
            }
        }
        if self.align_heading_necessary and self.is_mission_item_reached_or_completed() {
            let found = self.get_next_position_items(self.mission.current_seq + 1, 1, FOLLOW)
            if found.len() == 1 and not ie.finite(self.mission_item.yaw) {
                let next = self.load_item(found[0])
                if next is not null {
                    let n: NavItem = next ?? NavItem()
                    self.mission_item.yaw = geo.wrap_pi(
                        geo.get_bearing_to_next_waypoint(
                            self.mission_item.lat,
                            self.mission_item.lon,
                            n.lat,
                            n.lon
                        )
                    )
                    self.mission_item.force_heading = true
                }
            }
            self.mission_item_to_position_setpoint(self.mission_item, nav.pos_sp_triplet.current)
            self.reset_mission_item_reached()
            nav.set_position_setpoint_triplet_updated()
            self.align_heading_necessary = false
        }
        self.replay_cached_camera_mode_items()
        if self.work_item_type != WORK_ITEM_TYPE_CLIMB { self.replay_cached_gimbal_items() }
        if self.mission.current_seq > self.mission_activation_index {
            if self.camera_was_triggering() { self.replay_cached_trigger_items() }
            self.replay_cached_speed_change_items()
        }
        if self.mission_type != MISSION_TYPE_NONE and self.is_mission_item_reached_or_completed() {
            if self.work_item_type != WORK_ITEM_TYPE_CLIMB { self.set_mission_item_reached() }
            if self.mission_item.autocontinue {
                self.advance_mission()
                self.set_mission_items()
            }
        }
        let c = self.mission_item.nav_cmd
        if nav.params.get_int("MIS_MNT_YAW_CTL") == 0 and
            nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING and
            nav.vroi.mode != ROI_NONE and
            not (c == NAV_CMD_TAKEOFF or c == NAV_CMD_VTOL_TAKEOFF or c == NAV_CMD_DO_VTOL_TRANSITION or c == NAV_CMD_LAND or c == NAV_CMD_VTOL_LAND or self.work_item_type == WORK_ITEM_TYPE_ALIGN_TO_LAND or self.work_item_type == WORK_ITEM_TYPE_ALIGN_HEADING) {
            self.heading_sp_update()
        }
        self.update_alt_to_avoid_terrain_collision(self.mission_item)
    }

    fn has_mission_land_start(self) -> bool {
        return self.mission.land_start_index >= 0 and
            self.mission.land_index >= 0 and
            self.is_mission_valid()
    }

    #: Whether the vehicle is in the mission's landing sequence.
    pub fn is_landing(self) -> bool {
        let nav = self.nav
        let m = self.mission
        if self.has_mission_land_start() and
            m.current_seq > m.land_start_index and
            m.current_seq <= m.land_index {
            let found = self.get_next_position_items(m.land_start_index + 1, 1, FOLLOW)
            var on_landing_stage = found.len() > 0 and m.current_seq > found[0]
            if found.len() > 0 and
                m.current_seq == found[0] and
                self.mission_item.nav_cmd == NAV_CMD_LOITER_TO_ALT {
                let d = geo.get_distance_to_next_waypoint(
                    self.mission_item.lat,
                    self.mission_item.lon,
                    nav.gpos.lat,
                    nav.gpos.lon
                )
                on_landing_stage = ie.le(
                    d,
                    nav.get_acceptance_radius() +
                        loiter_radius_abs(nav, self.mission_item)
                )
            }
            return nav.mission_result_state.valid and on_landing_stage
        }
        return false
    }

    fn update_mission(self) -> void {
        let nav = self.nav
        if self.mission.count == 0 or
            not self.is_current_planned_mission_item_valid or
            not self.is_mission_valid() {
            if nav.land_detected.landed {
                nav.mavlink_log(2, "No valid mission available, refusing takeoff")
            } else {
                nav.mavlink_log(2, "No valid mission available, loitering")
            }
            self.mission_type = MISSION_TYPE_NONE
        } else {
            if self.mission_type == MISSION_TYPE_NONE { nav.mavlink_log(6, "Executing Mission") }
            self.mission_type = MISSION_TYPE_MISSION
        }
        nav.reset_vroi()
        if nav.mission_result_state.valid {
            if nav.land_detected.landed or self.work_item_type == WORK_ITEM_TYPE_CLIMB {
                self.check_climb_required(self.mission.current_seq)
            }
            self.work_item_type = WORK_ITEM_TYPE_DEFAULT
            nav.mission_result_state.failure = false
            nav.mission_result_state.seq_reached = -1
            nav.mission_result_state.seq_total = self.mission.count
        }
        if self.mission.current_seq == 0 { self.reset_item_cache() }
        self.set_mission_result()
    }

    fn advance_mission(self) -> void {
        let nav = self.nav
        if self.work_item_type != WORK_ITEM_TYPE_DEFAULT { return }
        if self.mission_type == MISSION_TYPE_MISSION {
            self.is_current_planned_mission_item_valid = self.go_to_next_item(FOLLOW)
            if not self.is_current_planned_mission_item_valid {
                if nav.land_detected.landed {
                    nav.mavlink_log(6, "Mission finished, landed")
                } else {
                    nav.mavlink_log(6, "Mission finished, loitering")
                }
                if self.mission.current_seq + 1 == self.mission.count {
                    self.reset_mission_jump_counter()
                }
            }
        }
    }

    fn set_mission_items(self) -> void {
        var end_of_mission = false
        if self.is_current_planned_mission_item_valid and
            self.mission_type == MISSION_TYPE_MISSION and
            self.is_mission_valid() {
            if self.load_current_mission_item() {
                if self.nav.force_vtol() and self.mission_item.nav_cmd == NAV_CMD_LAND {
                    self.mission_item.nav_cmd = NAV_CMD_VTOL_LAND
                }
                self.set_active_mission_items()
            } else {
                end_of_mission = true
            }
        } else {
            end_of_mission = true
        }
        if end_of_mission {
            self.set_end_of_mission_items()
            self.nav.mode_completed(self.state_id)
        }
    }

    fn load_current_mission_item(self) -> bool {
        let (ok, index, item) = self.get_non_jump_item(
            self.mission.current_seq,
            FOLLOW,
            false,
            false
        )
        if not ok {
            self.nav.mavlink_log(2, "Mission item could not be set.")
            return false
        }
        self.set_mission_index(index)
        self.mission_item = item
        return true
    }

    fn set_end_of_mission_items(self) -> void {
        let nav = self.nav
        let t = nav.pos_sp_triplet
        if nav.land_detected.landed {
            self.mission_item.nav_cmd = NAV_CMD_IDLE
        } elif t.current.valid and (t.current.type_ == 2 or t.current.type_ == 0) {
            self.set_loiter_item_from_current_position_setpoint(self.mission_item, t.current.copy())
        } else {
            self.set_loiter_item_from_current_position(self.mission_item)
        }
        t.previous.valid = false
        self.mission_item_to_position_setpoint(self.mission_item, t.current)
        t.next.valid = false
        nav.mission_result_state.finished = true
        nav.set_mission_result_updated()
        self.publish_navigator_mission_item()
        nav.set_position_setpoint_triplet_updated()
        self.mission_type = MISSION_TYPE_NONE
    }

    fn set_mission_item_reached(self) -> void {
        self.nav.mission_result_state.seq_reached = self.mission.current_seq
        self.nav.set_mission_result_updated()
        self.reset_mission_item_reached()
    }

    fn set_mission_result(self) -> void {
        let r = self.nav.mission_result_state
        r.finished = false
        r.seq_current = if self.mission.current_seq > 0 { self.mission.current_seq } else { 0 }
        self.nav.set_mission_result_updated()
    }

    fn do_need_move_to_item(self) -> bool {
        let d = geo.get_distance_to_next_waypoint(
            self.mission_item.lat,
            self.mission_item.lon,
            self.nav.gpos.lat,
            self.nav.gpos.lon
        )
        return ie.gt(d, self.nav.get_acceptance_radius())
    }

    fn do_need_move_to_takeoff(self) -> bool {
        if self.nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING and
            self.mission_item.nav_cmd == NAV_CMD_VTOL_TAKEOFF {
            return self.do_need_move_to_item()
        }
        return false
    }

    fn check_mission_restart(self) -> void {
        if self.system_disarmed_while_inactive and
            self.mission_has_been_activated and
            self.mission.count > 0 and
            self.mission.current_seq + 1 == self.mission.count {
            self.set_mission_index(0)
            self.inactivation_index = -1
            self.is_current_planned_mission_item_valid = self.is_mission_valid()
            self.reset_mission_jump_counter()
            self.nav.reset_cruising_speed()
            self.nav.reset_vroi()
        }
    }

    #: `check_mission_valid`: run the feasibility check when its inputs changed and navigation and fence are ready.
    pub fn check_mission_valid(self, forced: bool) -> void {
        let nav = self.nav
        let result = nav.mission_result_state
        let fence = nav.geofence
        let mission_changed = result.mission_id != self.mission.mission_id
        if mission_changed and result.valid {
            result.valid = false
            nav.set_mission_result_updated()
        }
        if fence.is_fence_update_pending() {
            if forced { self.mission_check_state = CHECK_DEFERRED }
            return
        }
        let fence_ready: bool = fence.is_ready_for_path_checks()
        if not forced {
            let navigation_ready = nav.home_global_position_valid() and nav.gpos.timestamp != 0
            let fence_mismatch = fence_ready and
                (fence.status_geofence_id != self.mission.geofence_id or fence.status != GF_STATUS_READY)
            if not navigation_ready or fence_mismatch { return }
        }
        let inputs_changed = mission_changed or
            result.geofence_id != self.mission.geofence_id or
            result.home_position_counter != nav.home.update_count
        if forced or
            self.mission_check_state == CHECK_DEFERRED or
            inputs_changed or
            not fence_ready and result.valid {
            result.mission_id = self.mission.mission_id
            result.geofence_id = self.mission.geofence_id
            result.home_position_counter = nav.home.update_count
            result.valid = self.feasibility.check_mission_feasible(self.stored_items())
            result.seq_total = self.mission.count
            result.seq_reached = -1
            result.failure = false
            self.set_mission_result()
        }
        self.mission_check_state = CHECK_COMPLETE
    }

    fn stored_items(self) -> list[NavItem] {
        let store: list[NavItem] = self.nav.mission_store
        var items: list[NavItem] = []
        for i in 0..self.mission.count {
            if i < store.len() { items.push(store[i]) }
        }
        return items
    }

    fn heading_sp_update(self) -> void {
        let nav = self.nav
        let t = nav.pos_sp_triplet
        if not t.current.valid { return }
        let from_lat: float = nav.gpos.lat
        let from_lon: float = nav.gpos.lon
        var to_lat = from_lat
        var to_lon = from_lon
        var yaw_offset = 0.0
        let roi = nav.vroi
        if roi.mode == ROI_LOCATION {
            to_lat = roi.lat
            to_lon = roi.lon
        } elif roi.mode == ROI_WPNEXT {
            to_lat = t.current.lat
            to_lon = t.current.lon
            yaw_offset = roi.yaw_offset
        } else {
            return
        }
        let d = geo.get_distance_to_next_waypoint(from_lat, from_lon, to_lat, to_lon)
        if ie.gt(d, nav.get_acceptance_radius()) {
            self.mission_item.yaw = geo.wrap_pi(
                geo.get_bearing_to_next_waypoint(from_lat, from_lon, to_lat, to_lon) +
                    yaw_offset
            )
            t.current.yaw = self.mission_item.yaw
        } elif not ie.finite(t.current.yaw) {
            self.mission_item.yaw = math.NAN
            t.current.yaw = math.NAN
        }
        self.publish_navigator_mission_item()
        nav.set_position_setpoint_triplet_updated()
    }

    fn publish_navigator_mission_item(self) -> void {
        self.nav.navigator_mission_item = self.navigator_mission_item(self.mission.current_seq)
    }

    #: `isMissionValid`: index in range, mission published and checked valid.
    pub fn is_mission_valid(self) -> bool {
        let m = self.mission
        let r = self.nav.mission_result_state
        return (m.current_seq < m.count or m.count == 0 and m.current_seq <= 0) and
            m.timestamp != 0 and
            r.mission_id == m.mission_id and
            r.valid
    }

    fn load_item(self, index: int) -> NavItem? {
        let store: list[NavItem] = self.nav.mission_store
        if index >= 0 and index < self.mission.count and index < store.len() {
            return store[index].copy()
        }
        return null
    }

    fn write_item(self, index: int, item: NavItem) -> bool {
        let store: list[NavItem] = self.nav.mission_store
        if index < 0 or index >= store.len() { return false }
        store[index] = item.copy()
        return true
    }

    #: `getNonJumpItem`: `(ok, index, item)` of the first non-jump item from `index`, following active DO_JUMPs.
    fn get_non_jump_item(
        self,
        index: int,
        traversal: int,
        write_jumps: bool,
        backward: bool
    ) -> tuple[bool, int, NavItem] {
        if index >= self.mission.count or index < 0 { return (false, index, NavItem()) }
        var new_index = index
        var item = NavItem()
        for _k in 0..MAX_JUMP_ITERATION {
            if new_index >= self.mission.count or new_index < 0 { return (false, index, NavItem()) }
            let loaded = self.load_item(new_index)
            if loaded is null {
                self.nav.mavlink_log(2, "Waypoint could not be read.")
                return (false, index, NavItem())
            }
            item = loaded ?? NavItem()
            if item.nav_cmd != NAV_CMD_DO_JUMP { break }
            if item.do_jump_mission_index >= self.mission.count or item.do_jump_mission_index < 0 {
                return (false, index, NavItem())
            }
            let jump_active = item.do_jump_current_count < item.do_jump_repeat_count and
                traversal == FOLLOW
            var follow_jump = jump_active
            if jump_active and write_jumps {
                item.do_jump_current_count += 1
                if self.write_item(new_index, item) {
                    self.report_do_jump_mission_changed(
                        new_index,
                        item.do_jump_repeat_count - item.do_jump_current_count
                    )
                } else {
                    self.nav.mavlink_log(
                        2,
                        "DO JUMP could not be saved, continuing without the jump."
                    )
                    follow_jump = false
                }
            }
            if follow_jump {
                new_index = item.do_jump_mission_index
            } elif backward {
                new_index -= 1
            } else {
                new_index += 1
            }
        }
        if item.nav_cmd == NAV_CMD_DO_JUMP { return (false, index, NavItem()) }
        return (true, new_index, item)
    }

    fn report_do_jump_mission_changed(self, index: int, remaining: int) -> void {
        let r = self.nav.mission_result_state
        r.item_do_jump_changed = true
        r.item_changed_index = index
        r.item_do_jump_remaining = remaining
        self.nav.set_mission_result_updated()
    }

    fn go_to_item(self, index: int, traversal: int, backward: bool) -> bool {
        let (ok, new_index, _item) = self.get_non_jump_item(index, traversal, true, backward)
        if ok { self.set_mission_index(new_index) }
        return ok
    }

    fn go_to_next_item(self, traversal: int) -> bool {
        if self.mission.current_seq + 1 >= self.mission.count { return false }
        return self.go_to_item(self.mission.current_seq + 1, traversal, false)
    }

    fn go_to_previous_item(self, traversal: int) -> bool {
        if self.mission.current_seq <= 0 { return false }
        return self.go_to_item(self.mission.current_seq - 1, traversal, true)
    }

    #: `setMissionIndex`: move the cursor and publish the mission topic.
    pub fn set_mission_index(self, index: int) -> void {
        if index != self.mission.current_seq {
            self.mission.current_seq = index
            self.mission.timestamp = self.nav.now
            self.nav.publish_mission(self.mission.copy())
        }
    }

    fn load_traversal_item(
        self,
        index: int,
        traversal: int,
        backward: bool
    ) -> tuple[bool, int, NavItem] {
        if traversal == FOLLOW { return self.get_non_jump_item(index, FOLLOW, false, backward) }
        let loaded = self.load_item(index)
        if loaded is null { return (false, index, NavItem()) }
        return (true, index, loaded ?? NavItem())
    }

    fn find_next_position_index(self, start_index: int, traversal: int) -> int {
        var index = start_index
        while index < self.mission.count {
            let (ok, traversed, item) = self.load_traversal_item(index, traversal, false)
            if not ok { return -1 }
            if item_contains_position(item) { return traversed }
            index = traversed + 1
        }
        return -1
    }

    fn find_previous_position_index(self, start_index: int, traversal: int) -> int {
        var index = start_index - 1
        while index >= 0 {
            let (ok, traversed, item) = self.load_traversal_item(index, traversal, true)
            if not ok { return -1 }
            if item_contains_position(item) { return traversed }
            index = traversed - 1
        }
        return -1
    }

    fn get_previous_position_items(
        self,
        start_index: int,
        max_items: int,
        traversal: int
    ) -> list[int] {
        var found: list[int] = []
        var search = start_index
        for _k in 0..max_items {
            if search < 0 { break }
            let p = self.find_previous_position_index(search, traversal)
            if p < 0 { break }
            found.push(p)
            search = p
        }
        return found
    }

    fn get_next_position_items(
        self,
        start_index: int,
        max_items: int,
        traversal: int
    ) -> list[int] {
        var found: list[int] = []
        var search = start_index
        for _k in 0..max_items {
            if search >= self.mission.count { break }
            let n = self.find_next_position_index(search, traversal)
            if n < 0 { break }
            found.push(n)
            search = n + 1
        }
        return found
    }

    fn reset_mission_jump_counter(self) -> void {
        for i in 0..self.mission.count {
            let loaded = self.load_item(i)
            if loaded is null {
                self.nav.mavlink_log(2, "Mission could not reset jump count.")
                break
            }
            let item: NavItem = loaded ?? NavItem()
            if item.nav_cmd == NAV_CMD_DO_JUMP {
                item.do_jump_current_count = 0
                if not self.write_item(i, item) { break }
            }
        }
    }

    fn cache_item(self, item: NavItem) -> void {
        let c = item.nav_cmd
        if c == NAV_CMD_DO_GIMBAL_MANAGER_CONFIGURE {
            self.last_gimbal_configure_item = item.copy()
        } elif c == NAV_CMD_DO_GIMBAL_MANAGER_PITCHYAW {
            self.last_gimbal_control_item = item.copy()
        } elif c == NAV_CMD_SET_CAMERA_MODE {
            self.last_camera_mode_item = item.copy()
        } elif c == NAV_CMD_DO_SET_CAM_TRIGG_DIST or
            c == NAV_CMD_DO_TRIGGER_CONTROL or
            c == NAV_CMD_IMAGE_START_CAPTURE or
            c == NAV_CMD_IMAGE_STOP_CAPTURE {
            self.last_camera_trigger_item = item.copy()
        } elif c == NAV_CMD_DO_CHANGE_SPEED {
            self.last_speed_change_item = item.copy()
        } elif c == NAV_CMD_DO_VTOL_TRANSITION {
            self.last_speed_change_item = NavItem()
        }
    }

    fn replay_cached_gimbal_items(self) -> void {
        if self.last_gimbal_configure_item.nav_cmd > 0 {
            self.issue_command(self.last_gimbal_configure_item)
            self.last_gimbal_configure_item = NavItem()
        }
        if self.last_gimbal_control_item.nav_cmd > 0 {
            self.issue_command(self.last_gimbal_control_item)
            self.last_gimbal_control_item = NavItem()
        }
    }

    fn replay_cached_camera_mode_items(self) -> void {
        if self.last_camera_mode_item.nav_cmd > 0 {
            self.issue_command(self.last_camera_mode_item)
            self.last_camera_mode_item = NavItem()
        }
    }

    fn replay_cached_trigger_items(self) -> void {
        if self.last_camera_trigger_item.nav_cmd > 0 {
            self.issue_command(self.last_camera_trigger_item)
            self.last_camera_trigger_item = NavItem()
        }
    }

    fn replay_cached_speed_change_items(self) -> void {
        if self.last_speed_change_item.nav_cmd == NAV_CMD_DO_CHANGE_SPEED {
            self.issue_command(self.last_speed_change_item)
            self.last_speed_change_item = NavItem()
        }
    }

    fn reset_item_cache(self) -> void {
        self.last_gimbal_configure_item = NavItem()
        self.last_gimbal_control_item = NavItem()
        self.last_camera_mode_item = NavItem()
        self.last_camera_trigger_item = NavItem()
    }

    fn camera_was_triggering(self) -> bool {
        let t = self.last_camera_trigger_item
        return t.nav_cmd == NAV_CMD_DO_TRIGGER_CONTROL and ie.finite(t.time_inside) and int(math.round(t.time_inside)) == 1 or
            t.nav_cmd == NAV_CMD_IMAGE_START_CAPTURE or
            t.nav_cmd == NAV_CMD_DO_SET_CAM_TRIGG_DIST and ie.gt(t.time_inside, FLT_EPSILON)
    }

    fn update_cached_items_up_to_index(self, end_index: int) -> void {
        for i in 0..end_index + 1 {
            let loaded = self.load_item(i)
            if loaded is not null { self.cache_item(loaded ?? NavItem()) }
        }
    }

    fn check_climb_required(self, index: int) -> void {
        let nav = self.nav
        let found = self.get_next_position_items(index, 1, FOLLOW)
        if found.len() > 0 {
            self.mission_init_climb_altitude_amsl = math.NAN
            let loaded = self.load_item(found[0])
            let item: NavItem = loaded ?? NavItem()
            let fw_takeoff = item.nav_cmd == NAV_CMD_TAKEOFF and
                nav.status.vehicle_type == VEHICLE_TYPE_FIXED_WING
            if loaded is not null and not fw_takeoff {
                let alt = absolute_altitude_for_item(item, nav.home.alt)
                if ie.gt(alt - nav.gpos.alt, nav.get_altitude_acceptance_radius()) {
                    self.mission_init_climb_altitude_amsl = alt
                }
            }
        }
    }

    fn update_mission_alt_after_home_changed(self) -> void {
        let nav = self.nav
        if nav.home.update_count > self.home_update_counter {
            if item_contains_position(self.mission_item) {
                let t = nav.pos_sp_triplet
                let diff = self.abs_alt(self.mission_item) - t.current.alt
                if t.previous.valid and ie.finite(t.previous.alt) { t.previous.alt += diff }
                t.current.alt += diff
                if t.next.valid and ie.finite(t.next.alt) { t.next.alt += diff }
                nav.set_position_setpoint_triplet_updated()
            }
            self.home_update_counter = nav.home.update_count
        }
    }

    #: `Mission::set_current_mission_index` (DO_SET_MISSION_CURRENT, MISSION_START): false when rejected.
    pub fn set_current_mission_index(self, index: int, reset_jump_counters: bool) -> bool {
        let nav = self.nav
        if not nav.mission_result_state.valid or self.mission.count == 0 { return false }
        if index != -1 and (index < 0 or index >= self.mission.count) { return false }
        if index == -1 or index == self.mission.current_seq {
            if reset_jump_counters {
                self.reset_mission_jump_counter()
                self.is_current_planned_mission_item_valid = self.is_mission_valid()
                if self.is_active() {
                    self.update_mission()
                    self.set_mission_items()
                }
            }
            return true
        }
        if not self.go_to_item(index, FOLLOW, false) { return false }
        if reset_jump_counters { self.reset_mission_jump_counter() }
        self.is_current_planned_mission_item_valid = true
        if self.mission.current_seq == 0 { self.reset_item_cache() }
        if self.is_active() {
            nav.reset_triplets()
            self.update_mission()
            self.set_mission_items()
        }
        self.inactivation_index = -1
        return true
    }

    #: Index of the land start marker (DO_LAND_START or the first land item), -1 without one.
    pub fn get_land_start_index(self) -> int { return self.mission.land_start_index }

    #: Whether a planned landing is available.
    pub fn get_land_start_available(self) -> bool { return self.has_mission_land_start() }

    fn set_active_mission_items(self) -> void {
        let nav = self.nav
        let found = self.get_next_position_items(self.mission.current_seq + 1, 2, FOLLOW)
        var next_items: list[NavItem] = []
        for idx in found {
            let loaded = self.load_item(idx)
            if loaded is null { break }
            next_items.push(loaded ?? NavItem())
        }
        var new_work_item_type = WORK_ITEM_TYPE_DEFAULT
        let t = nav.pos_sp_triplet
        let current_copy = t.current.copy()
        let c0 = self.mission_item.nav_cmd
        if (c0 == NAV_CMD_VTOL_TAKEOFF or c0 == NAV_CMD_TAKEOFF) and
            self.work_item_type == WORK_ITEM_TYPE_DEFAULT and
            nav.status.vehicle_type == VEHICLE_TYPE_FIXED_WING and
            not nav.land_detected.landed {
            if self.go_to_next_item(FOLLOW) {
                if not self.load_current_mission_item() {
                    self.set_end_of_mission_items()
                    return
                }
            } else {
                self.set_end_of_mission_items()
                return
            }
        }
        if item_contains_position(self.mission_item) {
            new_work_item_type = self.handle_takeoff(new_work_item_type, next_items)
            new_work_item_type = self.handle_landing(new_work_item_type, next_items)
            if new_work_item_type != WORK_ITEM_TYPE_PRECISION_LAND {
                self.mission_item_to_position_setpoint(self.mission_item, t.current)
            }
            let fw_on_mission_landing = nav.status.vehicle_type == VEHICLE_TYPE_FIXED_WING and
                self.is_landing() and
                self.mission_item.nav_cmd == NAV_CMD_WAYPOINT
            let mc_landing_after_transition = nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING and
                nav.status.is_vtol and
                (new_work_item_type == WORK_ITEM_TYPE_MOVE_TO_LAND or new_work_item_type == WORK_ITEM_TYPE_ALIGN_TO_LAND)
            if fw_on_mission_landing or mc_landing_after_transition {
                t.current.alt_acceptance_radius = FLT_MAX
            }
            let brake_for_hold = nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING and
                (ie.gt(self.get_time_inside(self.mission_item), FLT_EPSILON) or self.item_has_timeout(self.mission_item))
            if self.mission_item.autocontinue and not brake_for_hold {
                if next_items.len() >= 1 {
                    self.mission_item_to_position_setpoint(next_items[0], t.next)
                } else {
                    t.next.valid = false
                }
            } else {
                t.next.valid = false
            }
        } elif self.mission_item.nav_cmd == NAV_CMD_CONDITION_GATE {
            if next_items.len() > 0 {
                self.mission_item_to_position_setpoint(next_items[0], t.current)
            }
            if next_items.len() >= 2 {
                self.mission_item_to_position_setpoint(next_items[1], t.next)
            } else {
                t.next.valid = false
            }
        } elif self.mission_item.nav_cmd == NAV_CMD_DELAY {
            t.next.valid = false
        } else {
            new_work_item_type = self.handle_vtol_transition(new_work_item_type, next_items)
        }
        if self.work_item_type != WORK_ITEM_TYPE_MOVE_TO_LAND and
            self.work_item_type != WORK_ITEM_TYPE_ALIGN_TO_LAND and
            not position_setpoint_equal(t.current, current_copy) {
            t.previous = current_copy
        }
        self.issue_command(self.mission_item)
        self.work_item_type = new_work_item_type
        self.reset_mission_item_reached()
        if self.mission_type == MISSION_TYPE_MISSION { self.set_mission_result() }
        self.publish_navigator_mission_item()
        nav.set_position_setpoint_triplet_updated()
    }

    fn handle_takeoff(self, work_type: int, next_items: list[NavItem]) -> int {
        let nav = self.nav
        var new_type = work_type
        let mc = nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING
        let item = self.mission_item
        if ie.finite(self.mission_init_climb_altitude_amsl) and
            self.work_item_type == WORK_ITEM_TYPE_DEFAULT {
            new_type = WORK_ITEM_TYPE_CLIMB
            let next = item.copy()
            next.nav_cmd = NAV_CMD_WAYPOINT
            next_items.clear()
            next_items.push(next)
            let above_home = self.mission_init_climb_altitude_amsl - nav.home.alt
            nav.mavlink_log(6, f"Climb to {above_home:.1f} meters above home")
            item.nav_cmd = if nav.land_detected.landed {
                NAV_CMD_TAKEOFF
            } else {
                NAV_CMD_LOITER_TO_ALT
            }
            item.lat = nav.gpos.lat
            item.lon = nav.gpos.lon
            item.yaw = math.NAN
            item.altitude = self.mission_init_climb_altitude_amsl
            item.altitude_is_relative = false
            item.autocontinue = true
            item.time_inside = 0.0
            self.mission_init_climb_altitude_amsl = math.NAN
        } elif item.nav_cmd == NAV_CMD_TAKEOFF and
            self.work_item_type == WORK_ITEM_TYPE_DEFAULT and
            mc {
            item.nav_cmd = NAV_CMD_WAYPOINT
            item.yaw = math.NAN
        } elif item.nav_cmd == NAV_CMD_VTOL_TAKEOFF and
            self.work_item_type == WORK_ITEM_TYPE_DEFAULT {
            new_type = WORK_ITEM_TYPE_CLIMB
            item.yaw = math.NAN
        }
        if (item.nav_cmd == NAV_CMD_TAKEOFF or item.nav_cmd == NAV_CMD_VTOL_TAKEOFF and nav.front_transition_inhibited()) and
            self.work_item_type == WORK_ITEM_TYPE_CLIMB {
            item.nav_cmd = NAV_CMD_WAYPOINT
            item.yaw = math.NAN
        }
        if item.nav_cmd == NAV_CMD_VTOL_TAKEOFF and
            self.work_item_type == WORK_ITEM_TYPE_CLIMB and
            mc and
            not nav.land_detected.landed {
            item.yaw = geo.get_bearing_to_next_waypoint(
                nav.gpos.lat,
                nav.gpos.lon,
                item.lat,
                item.lon
            )
            item.force_heading = true
            new_type = WORK_ITEM_TYPE_ALIGN_HEADING
            item.lat = nav.gpos.lat
            item.lon = nav.gpos.lon
        }
        if item.nav_cmd == NAV_CMD_VTOL_TAKEOFF and
            self.work_item_type == WORK_ITEM_TYPE_ALIGN_HEADING and
            mc and
            not nav.land_detected.landed {
            if self.do_need_move_to_takeoff() { new_type = WORK_ITEM_TYPE_TRANSITION_AFTER_TAKEOFF }
            self.set_vtol_transition_item(item, VTOL_STATE_FW)
            item.yaw = math.NAN
            nav.pos_sp_triplet.current.type_ = 0
        }
        if item.nav_cmd == NAV_CMD_VTOL_TAKEOFF and
            self.work_item_type == WORK_ITEM_TYPE_TRANSITION_AFTER_TAKEOFF {
            new_type = WORK_ITEM_TYPE_DEFAULT
            item.nav_cmd = NAV_CMD_WAYPOINT
            item.autocontinue = true
            item.time_inside = 0.0
        }
        return new_type
    }

    fn handle_landing(self, work_type: int, next_items: list[NavItem]) -> int {
        let nav = self.nav
        var new_type = work_type
        let t = nav.pos_sp_triplet
        let item = self.mission_item
        let landed: bool = nav.land_detected.landed
        let mc = nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING
        let needs_to_land = not landed and
            (item.nav_cmd == NAV_CMD_VTOL_LAND or item.nav_cmd == NAV_CMD_LAND)
        let needs_vtol_landing = nav.status.is_vtol and
            nav.status.vehicle_type == VEHICLE_TYPE_FIXED_WING and
            item.nav_cmd == NAV_CMD_VTOL_LAND and
            not landed
        let starts_landing = self.work_item_type == WORK_ITEM_TYPE_DEFAULT or
            self.work_item_type == WORK_ITEM_TYPE_CLIMB
        var altitude: float = nav.gpos.alt
        if t.current.valid and (t.current.type_ == 0 or self.work_item_type == WORK_ITEM_TYPE_CLIMB) {
            altitude = t.current.alt
        }
        if needs_vtol_landing {
            if starts_landing {
                new_type = WORK_ITEM_TYPE_MOVE_TO_LAND
                next_items.clear()
                next_items.push(item.copy())
                item.altitude = altitude
                item.altitude_is_relative = false
                item.nav_cmd = NAV_CMD_WAYPOINT
                item.autocontinue = true
                item.time_inside = 0.0
                item.vtol_back_transition = true
                item.yaw = math.NAN
                nav.reset_position_setpoint(t.previous)
            }
            if self.work_item_type == WORK_ITEM_TYPE_MOVE_TO_LAND {
                self.set_vtol_transition_item(item, VTOL_STATE_MC)
                new_type = WORK_ITEM_TYPE_MOVE_TO_LAND_AFTER_TRANSITION
            }
        } elif needs_to_land {
            if mc and
                self.do_need_move_to_item() and
                (starts_landing or self.work_item_type == WORK_ITEM_TYPE_MOVE_TO_LAND_AFTER_TRANSITION) {
                new_type = WORK_ITEM_TYPE_MOVE_TO_LAND
                next_items.clear()
                next_items.push(item.copy())
                item.altitude = altitude
                item.altitude_is_relative = false
                item.nav_cmd = NAV_CMD_WAYPOINT
                item.autocontinue = true
                item.yaw = math.NAN
                item.time_inside = 0.0
                item.acceptance_radius = nav.get_acceptance_radius()
                nav.reset_position_setpoint(t.previous)
                nav.activate_set_gimbal_neutral_timer(nav.now)
            } elif mc and
                not self.do_need_move_to_item() and
                ie.finite(item.yaw) and
                item.do_jump_current_count == 0 and
                (starts_landing or self.work_item_type == WORK_ITEM_TYPE_MOVE_TO_LAND or self.work_item_type == WORK_ITEM_TYPE_MOVE_TO_LAND_AFTER_TRANSITION) {
                new_type = WORK_ITEM_TYPE_ALIGN_TO_LAND
                next_items.clear()
                next_items.push(item.copy())
                item.altitude = altitude
                item.altitude_is_relative = false
                item.nav_cmd = NAV_CMD_WAYPOINT
                item.autocontinue = true
                item.time_inside = 0.0
                item.acceptance_radius = nav.get_acceptance_radius()
                nav.reset_position_setpoint(t.previous)
                nav.activate_set_gimbal_neutral_timer(nav.now)
            }
        }
        return new_type
    }

    fn handle_vtol_transition(self, work_type: int, next_items: list[NavItem]) -> int {
        let nav = self.nav
        var new_type = work_type
        let t = nav.pos_sp_triplet
        if self.mission_item.nav_cmd == NAV_CMD_DO_VTOL_TRANSITION and
            self.work_item_type == WORK_ITEM_TYPE_DEFAULT and
            new_type == WORK_ITEM_TYPE_DEFAULT and
            nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING and
            not nav.land_detected.landed and
            next_items.len() > 0 and
            not nav.front_transition_inhibited() {
            new_type = WORK_ITEM_TYPE_ALIGN_HEADING
            let item = self.mission_item
            item.nav_cmd = NAV_CMD_WAYPOINT
            if t.current.valid and t.current.type_ == 0 {
                item.lat = t.current.lat
                item.lon = t.current.lon
                item.altitude = t.current.alt
            } else {
                item.lat = nav.gpos.lat
                item.lon = nav.gpos.lon
                item.altitude = nav.gpos.alt
            }
            item.altitude_is_relative = false
            item.autocontinue = true
            item.time_inside = 0.0
            item.yaw = geo.get_bearing_to_next_waypoint(
                nav.gpos.lat,
                nav.gpos.lon,
                next_items[0].lat,
                next_items[0].lon
            )
            item.force_heading = true
            self.mission_item_to_position_setpoint(item, t.current)
        }
        if self.work_item_type == WORK_ITEM_TYPE_ALIGN_HEADING and
            new_type == WORK_ITEM_TYPE_DEFAULT {
            t.previous = t.current.copy()
            t.current.type_ = 0
        }
        return new_type
    }
}
