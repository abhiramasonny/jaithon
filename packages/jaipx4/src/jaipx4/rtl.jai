#: PX4's Return mode for RTL_TYPE 0 (rtl.cpp, rtl_direct.cpp): Home or the closest rally point, the RTL_RETURN_ALT and
#: RTL_CONE_ANG return altitude, and the climb, return, descend, hold and land state machine.
import std.math as math
import .ieee as ie
import .navgeo as geo
from .mission_block import NavigatorMode, MissionBlock, FLT_EPSILON, FLT_MAX, VTOL_STATE_MC
from .nav_items import NavItem, item_contains_position, NAV_CMD_RALLY_POINT, NAV_FRAME_GLOBAL, NAV_FRAME_GLOBAL_INT
from .nav_items import NAV_FRAME_GLOBAL_RELATIVE_ALT, NAV_FRAME_GLOBAL_RELATIVE_ALT_INT
from .topics import RtlStatus, NAV_AUTO_RTL, VEHICLE_TYPE_ROTARY_WING, VEHICLE_TYPE_FIXED_WING, VEHICLE_TYPE_ROVER
from .topics import SETPOINT_TYPE_LAND, RTL_STATUS_TYPE_DIRECT_SAFE_POINT

pub const RTL_STATE_CLIMBING: int = 0
pub const RTL_STATE_AVOID_GEOFENCE: int = 1
pub const RTL_STATE_MOVE_TO_LOITER: int = 2
pub const RTL_STATE_LOITER_DOWN: int = 3
pub const RTL_STATE_LOITER_HOLD: int = 4
pub const RTL_STATE_MOVE_TO_LAND: int = 5
pub const RTL_STATE_TRANSITION_TO_MC: int = 6
pub const RTL_STATE_MOVE_TO_LAND_HOVER: int = 7
pub const RTL_STATE_LAND: int = 8
pub const RTL_STATE_IDLE: int = 9
const MIN_DIST_THRESHOLD: float = 2.0
const LAND_APPROACH_ASSOCIATION_DISTANCE: float = 10.0
const RTL_REPLAN_INTERVAL: int = 2000000
const NO_SAFE_POINT: int = 255

#: RtlDirect: fly straight to the destination at the return altitude and land there.
pub class RtlDirect extends MissionBlock {
    pub var rtl_state: int
    pub var rtl_alt: float
    pub var enforce_rtl_alt: bool
    pub var dest_lat: float
    pub var dest_lon: float
    pub var dest_alt: float
    pub var dest_yaw: float
    pub var destination_is_current_position: bool
    pub var force_heading: bool
    pub var approach_lat: float
    pub var approach_lon: float
    pub var approach_height: float
    pub var approach_loiter_radius: float
    var setpoint_on_activation: any

    pub fn init(self, nav: any) {
        super.init(nav, NAV_AUTO_RTL)
        self.rtl_state = RTL_STATE_IDLE
        self.rtl_alt = 0.0
        self.enforce_rtl_alt = false
        self.dest_lat = math.NAN
        self.dest_lon = math.NAN
        self.dest_alt = math.NAN
        self.dest_yaw = math.NAN
        self.destination_is_current_position = false
        self.force_heading = false
        self.approach_lat = math.NAN
        self.approach_lon = math.NAN
        self.approach_height = math.NAN
        self.approach_loiter_radius = math.NAN
        self.setpoint_on_activation = null
    }

    pub fn on_inactivation(self) -> void { self.rtl_state = RTL_STATE_IDLE }

    pub fn on_activation(self) -> void {
        let nav = self.nav
        self.rtl_state = self.get_activation_state()
        self.setpoint_on_activation = nav.pos_sp_triplet.current.copy()
        nav.reset_triplets()
        nav.reset_cruising_speed()
        nav.set_cruising_throttle(math.NAN)
        self.set_rtl_item()
        let alt = int(math.ceil(self.rtl_alt))
        let above = int(math.ceil(self.rtl_alt - self.dest_alt))
        nav.mavlink_log(6, f"Return: start return at {alt} m ({above} m above destination)")
    }

    pub fn on_active(self) -> void {
        let nav = self.nav
        if self.rtl_state != RTL_STATE_IDLE and self.is_mission_item_reached_or_completed() {
            self.update_rtl_state()
            self.set_rtl_item()
        }
        if self.rtl_state != RTL_STATE_IDLE and self.rtl_state != RTL_STATE_LAND {
            self.update_alt_to_avoid_terrain_collision(self.mission_item)
        }
        if self.rtl_state == RTL_STATE_IDLE { nav.mode_completed(self.state_id) }
    }

    #: Set the destination and landing approach while inactive (`setRtlPosition`).
    pub fn set_rtl_position(
        self,
        lat: float,
        lon: float,
        alt: float,
        yaw: float,
        approach_lat: float,
        approach_lon: float,
        is_current_position: bool
    ) -> void {
        if self.is_active() { return }
        self.dest_lat = lat
        self.dest_lon = lon
        self.dest_alt = alt
        self.dest_yaw = yaw
        self.destination_is_current_position = is_current_position
        self.force_heading = false
        self.approach_lat = approach_lat
        self.approach_lon = approach_lon
        self.approach_height = math.NAN
        self.approach_loiter_radius = math.NAN
        self.sanitize_land_approach()
        let d = geo.get_distance_to_next_waypoint(
            self.approach_lat,
            self.approach_lon,
            self.dest_lat,
            self.dest_lon
        )
        if ie.gt(d, self.nav.get_acceptance_radius()) { self.force_heading = true }
    }

    fn sanitize_land_approach(self) -> void {
        let p = self.nav.params
        if not ie.finite(self.approach_lat) or not ie.finite(self.approach_lon) {
            self.approach_lat = self.dest_lat
            self.approach_lon = self.dest_lon
        }
        if not ie.finite(self.approach_height) {
            self.approach_height = self.dest_alt + p.get("RTL_DESCEND_ALT")
        }
        if not ie.finite(self.approach_loiter_radius) or
            ie.le(math.fabs(self.approach_loiter_radius), FLT_EPSILON) {
            self.approach_loiter_radius = p.get("RTL_LOITER_RAD")
        }
    }

    fn land_delay(self) -> float {
        let s = self.nav.status
        if self.destination_is_current_position and
            not s.is_vtol and
            s.vehicle_type == VEHICLE_TYPE_FIXED_WING {
            return -1.0
        }
        return self.nav.params.get("RTL_LAND_DELAY")
    }

    #: Landing phase (`isLanding`).
    pub fn is_landing(self) -> bool {
        return self.rtl_state != RTL_STATE_IDLE and self.rtl_state >= RTL_STATE_LOITER_DOWN
    }

    fn get_activation_state(self) -> int {
        let nav = self.nav
        if nav.status.vehicle_type == VEHICLE_TYPE_ROVER { return RTL_STATE_LAND }
        if nav.land_detected.landed { return RTL_STATE_IDLE }
        if ie.lt(nav.gpos.alt, self.rtl_alt) or self.enforce_rtl_alt { return RTL_STATE_CLIMBING }
        return RTL_STATE_MOVE_TO_LOITER
    }

    fn update_rtl_state(self) -> void {
        let s = self.nav.status
        let wait = ie.gt(math.fabs(self.nav.params.get("RTL_LAND_DELAY")), FLT_EPSILON)
        let mc = s.vehicle_type == VEHICLE_TYPE_ROTARY_WING
        let st = self.rtl_state
        var new_state = RTL_STATE_IDLE
        if st == RTL_STATE_CLIMBING or st == RTL_STATE_AVOID_GEOFENCE {
            new_state = RTL_STATE_MOVE_TO_LOITER
        } elif st == RTL_STATE_MOVE_TO_LOITER {
            new_state = if not mc or wait { RTL_STATE_LOITER_DOWN } else { RTL_STATE_LAND }
        } elif st == RTL_STATE_LOITER_DOWN {
            new_state = RTL_STATE_LOITER_HOLD
        } elif st == RTL_STATE_LOITER_HOLD {
            new_state = if s.is_vtol and s.vehicle_type == VEHICLE_TYPE_FIXED_WING {
                RTL_STATE_MOVE_TO_LAND
            } else {
                RTL_STATE_MOVE_TO_LAND_HOVER
            }
        } elif st == RTL_STATE_MOVE_TO_LAND {
            new_state = RTL_STATE_TRANSITION_TO_MC
        } elif st == RTL_STATE_TRANSITION_TO_MC {
            new_state = RTL_STATE_MOVE_TO_LAND_HOVER
        } elif st == RTL_STATE_MOVE_TO_LAND_HOVER {
            new_state = RTL_STATE_LAND
        }
        self.rtl_state = new_state
    }

    fn set_rtl_item(self) -> void {
        let nav = self.nav
        let t = nav.pos_sp_triplet
        let gpos = nav.gpos
        let wv_en = nav.params.get_int("WV_EN") != 0
        let destination_dist = geo.get_distance_to_next_waypoint(
            self.dest_lat,
            self.dest_lon,
            gpos.lat,
            gpos.lon
        )
        let loiter_altitude = ie.fmin(self.approach_height, self.rtl_alt)
        let is_close = ie.lt(destination_dist, nav.params.get("RTL_MIN_DIST"))
        let force_exit_course = self.force_heading and
            nav.status.vehicle_type != VEHICLE_TYPE_ROTARY_WING
        let item = self.mission_item
        item.force_heading = false
        var alt_acc = math.NAN
        let st = self.rtl_state
        if st == RTL_STATE_CLIMBING {
            var c_lat: float = gpos.lat
            var c_lon: float = gpos.lon
            var radius: float = nav.get_default_loiter_rad()
            let prev = self.setpoint_on_activation
            if prev is not null and nav.is_established_on_loiter(prev) {
                c_lat = prev.lat
                c_lon = prev.lon
                radius = if prev.loiter_direction_counter_clockwise {
                    -prev.loiter_radius
                } else {
                    prev.loiter_radius
                }
            }
            let yaw = if wv_en { math.NAN } else { nav.lpos.heading }
            self.set_loiter_to_alt_mission_item(item, c_lat, c_lon, self.rtl_alt, yaw, radius)
        } elif st == RTL_STATE_MOVE_TO_LOITER {
            t.previous = t.current.copy()
            if nav.status.vehicle_type == VEHICLE_TYPE_FIXED_WING {
                self.set_loiter_hold_mission_item(
                    item,
                    self.approach_lat,
                    self.approach_lon,
                    self.rtl_alt,
                    0.0,
                    self.approach_loiter_radius
                )
            } else {
                let yaw = if is_close and not wv_en { self.dest_yaw } else { math.NAN }
                self.set_move_to_position_mission_item(
                    item,
                    self.approach_lat,
                    self.approach_lon,
                    self.rtl_alt,
                    yaw
                )
            }
        } elif st == RTL_STATE_LOITER_DOWN {
            let yaw = if not wv_en { self.dest_yaw } else { math.NAN }
            self.set_loiter_to_alt_mission_item(
                item,
                self.approach_lat,
                self.approach_lon,
                loiter_altitude,
                yaw,
                self.approach_loiter_radius
            )
            t.next.valid = true
            t.next.lat = self.dest_lat
            t.next.lon = self.dest_lon
            t.next.type_ = SETPOINT_TYPE_LAND
            if force_exit_course { item.force_heading = true }
            t.previous.valid = false
        } elif st == RTL_STATE_LOITER_HOLD {
            self.set_loiter_hold_mission_item(
                item,
                self.approach_lat,
                self.approach_lon,
                loiter_altitude,
                self.land_delay(),
                self.approach_loiter_radius
            )
            if ie.lt(self.land_delay(), -FLT_EPSILON) {
                nav.mavlink_log(6, "Return: completed, loitering")
            } else {
                alt_acc = FLT_MAX
                if force_exit_course { item.force_heading = true }
            }
        } elif st == RTL_STATE_MOVE_TO_LAND {
            self.set_move_to_position_mission_item(
                item,
                self.dest_lat,
                self.dest_lon,
                loiter_altitude,
                math.NAN
            )
            item.vtol_back_transition = true
            t.previous.lat = self.approach_lat
            t.previous.lon = self.approach_lon
            t.previous.alt = self.abs_alt(item)
            t.previous.valid = true
        } elif st == RTL_STATE_TRANSITION_TO_MC {
            self.set_vtol_transition_item(item, VTOL_STATE_MC)
        } elif st == RTL_STATE_MOVE_TO_LAND_HOVER {
            let yaw = if not wv_en { self.dest_yaw } else { math.NAN }
            alt_acc = FLT_MAX
            self.set_move_to_position_mission_item(
                item,
                self.dest_lat,
                self.dest_lon,
                loiter_altitude,
                yaw
            )
            nav.reset_position_setpoint(t.previous)
        } elif st == RTL_STATE_LAND {
            let yaw = if not wv_en { self.dest_yaw } else { math.NAN }
            self.set_land_mission_item(item, self.dest_lat, self.dest_lon, self.dest_alt, yaw)
            item.do_jump_current_count = nav.params.get_int("RTL_PLD_MD")
            nav.mavlink_log(6, "Return: land at destination")
        } elif st == RTL_STATE_IDLE {
            self.set_idle_item(item)
        }
        self.reset_mission_item_reached()
        if not item_contains_position(item) {
            self.issue_command(item)
        } elif self.mission_item_to_position_setpoint(item, t.current) {
            t.current.alt_acceptance_radius = alt_acc
            nav.set_position_setpoint_triplet_updated()
        }
        nav.navigator_mission_item = self.navigator_mission_item(self.rtl_state)
    }
}

#: RTL mode: picks the destination (RTL_TYPE 0 behaviour for every type) and runs RtlDirect.
pub class Rtl extends NavigatorMode {
    pub var rtl_direct: RtlDirect
    pub var rtl_type: int
    pub var enforce_rtl_alt: bool
    pub var rtl_status: RtlStatus
    var destination_check_time: int

    pub fn init(self, nav: any) {
        super.init(nav, NAV_AUTO_RTL)
        self.rtl_direct = RtlDirect(nav)
        self.rtl_direct.initialize()
        self.rtl_type = 0
        self.enforce_rtl_alt = false
        self.rtl_status = RtlStatus()
        self.destination_check_time = 0
    }

    pub fn on_inactive(self) -> void {
        self.rtl_direct.run(false)
        let now: int = self.nav.now
        if now - self.destination_check_time > RTL_REPLAN_INTERVAL {
            self.destination_check_time = now
            self.set_rtl_type_and_destination()
        }
    }

    pub fn on_inactivation(self) -> void { self.rtl_direct.run(false) }

    pub fn on_activation(self) -> void {
        self.set_rtl_type_and_destination()
        self.rtl_direct.enforce_rtl_alt = self.enforce_rtl_alt
        self.rtl_direct.run(true)
        self.nav.activate_set_gimbal_neutral_timer(self.nav.now)
    }

    pub fn on_active(self) -> void {
        self.rtl_direct.run(true)
        let now: int = self.nav.now
        if now - self.destination_check_time > RTL_REPLAN_INTERVAL {
            self.destination_check_time = now
        }
    }

    #: Landing phase of the return.
    pub fn is_landing(self) -> bool { return self.rtl_direct.is_landing() }

    #: Choose Home or the closest rally point and set the return altitude (`setRtlTypeAndDestination`).
    pub fn set_rtl_type_and_destination(self) -> void {
        let nav = self.nav
        let home = nav.home
        var lat: float = home.lat
        var lon: float = home.lon
        var alt: float = home.alt
        var yaw: float = home.yaw
        let gpos = nav.gpos
        let min_dist = geo.get_distance_to_next_waypoint(gpos.lat, gpos.lon, lat, lon)
        let (sp_index, sp_lat, sp_lon, sp_alt) = self.find_closest_safe_point(min_dist, true)
        if sp_index != NO_SAFE_POINT {
            lat = sp_lat
            lon = sp_lon
            alt = sp_alt
            yaw = math.NAN
        }
        let rtl_alt = self.compute_return_altitude(lat, lon, alt)
        self.rtl_direct.rtl_alt = rtl_alt
        self.rtl_direct.set_rtl_position(lat, lon, alt, yaw, lat, lon, false)
        self.rtl_type = RTL_STATUS_TYPE_DIRECT_SAFE_POINT
        let s = RtlStatus()
        s.timestamp = nav.now
        s.safe_points_id = nav.rally_id
        s.rtl_type = self.rtl_type
        s.safe_point_index = sp_index
        self.rtl_status = s
    }

    fn find_closest_safe_point(
        self,
        min_dist_in: float,
        skip_near_home: bool
    ) -> tuple[int, float, float, float] {
        let nav = self.nav
        let home = nav.home
        var min_dist = min_dist_in
        var best = NO_SAFE_POINT
        var b_lat = math.NAN
        var b_lon = math.NAN
        var b_alt = math.NAN
        let points: list[NavItem] = nav.rally_store
        for i in 0..points.len() {
            let p = points[i]
            if p.nav_cmd != NAV_CMD_RALLY_POINT { continue }
            var alt = p.altitude
            if p.frame == NAV_FRAME_GLOBAL_RELATIVE_ALT or
                p.frame == NAV_FRAME_GLOBAL_RELATIVE_ALT_INT {
                if not ie.finite(home.alt) { continue }
                alt = p.altitude + home.alt
            } elif p.frame != NAV_FRAME_GLOBAL and p.frame != NAV_FRAME_GLOBAL_INT {
                continue
            }
            if not (ie.finite(p.lat) and ie.finite(p.lon) and ie.finite(alt)) { continue }
            let far_from_home = ie.gt(
                geo.get_distance_to_next_waypoint(
                    home.lat,
                    home.lon,
                    p.lat,
                    p.lon
                ),
                LAND_APPROACH_ASSOCIATION_DISTANCE
            )
            if far_from_home or not skip_near_home {
                let d = geo.get_distance_to_next_waypoint(nav.gpos.lat, nav.gpos.lon, p.lat, p.lon)
                if ie.lt(d + MIN_DIST_THRESHOLD, min_dist) {
                    min_dist = d
                    best = i
                    b_lat = p.lat
                    b_lon = p.lon
                    b_alt = alt
                }
            }
        }
        return (best, b_lat, b_lon, b_alt)
    }

    #: `computeReturnAltitude` (AMSL) for a destination.
    pub fn compute_return_altitude(self, lat: float, lon: float, alt: float) -> float {
        let nav = self.nav
        let p = nav.params
        let gpos_alt: float = nav.gpos.alt
        let cone: int = p.get_int("RTL_CONE_ANG")
        let return_alt: float = p.get("RTL_RETURN_ALT")
        if cone > 0 and nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING {
            let nav_acc_rad: float = p.get("NAV_ACC_RAD")
            let dist = geo.get_distance_to_next_waypoint(nav.gpos.lat, nav.gpos.lon, lat, lon)
            let min_outside = alt + 2.0 * nav_acc_rad
            let max_return = alt + return_alt
            var ret = max_return
            if ie.le(dist, nav_acc_rad) {
                ret = alt + 2.0 * dist
            } else {
                if ie.le(dist, p.get("RTL_MIN_DIST")) {
                    let half_angle = geo.radians(ie.constrain(float(cone), 1.0, 89.0))
                    ret = ie.fmin(dist / math.tan(half_angle) + alt, ret)
                }
                ret = ie.fmax(ret, min_outside)
            }
            return ie.constrain(ret, gpos_alt, max_return)
        }
        return ie.fmax(gpos_alt, alt + return_alt)
    }
}
