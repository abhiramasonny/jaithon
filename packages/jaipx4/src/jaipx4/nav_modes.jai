#: PX4's Takeoff, Loiter and Land navigator modes (takeoff.cpp, loiter.cpp, land.cpp), multicopter paths.
import std.math as math
import .ieee as ie
import .navgeo as geo
from .mission_block import MissionBlock, zero_setpoint, assign_setpoint, FLT_EPSILON
from .nav_items import NAV_CMD_IDLE
from .topics import PositionSetpointTriplet, NAV_AUTO_TAKEOFF, NAV_AUTO_LOITER, NAV_AUTO_LAND, VEHICLE_TYPE_ROTARY_WING
from .topics import ARMING_STATE_ARMED, SETPOINT_TYPE_IDLE, SETPOINT_TYPE_LOITER, ROI_LOCATION

const LOITER_TYPE_ORBIT: int = 0

#: Zero a triplet in place (`memset(rep, 0, sizeof(*rep))`).
pub fn zero_triplet(t: PositionSetpointTriplet) -> void {
    t.timestamp = 0
    t.previous = zero_setpoint()
    t.current = zero_setpoint()
    t.next = zero_setpoint()
}

#: Takeoff mode: climb to the commanded altitude or MIS_TAKEOFF_ALT above the current one, then hold there.
pub class Takeoff extends MissionBlock {
    pub var loiter_lat: float
    pub var loiter_lon: float
    pub var loiter_altitude_msl: float
    pub var hold_course: float

    pub fn init(self, nav: any) {
        super.init(nav, NAV_AUTO_TAKEOFF)
        self.loiter_lat = math.NAN
        self.loiter_lon = math.NAN
        self.loiter_altitude_msl = math.NAN
        self.hold_course = math.NAN
    }

    pub fn on_activation(self) -> void {
        self.nav.reset_triplets()
        self.set_takeoff_position()
        self.nav.reset_cruising_speed()
    }

    pub fn on_inactivation(self) -> void { self.hold_course = math.NAN }

    pub fn on_active(self) -> void {
        let nav = self.nav
        let rep: PositionSetpointTriplet = nav.takeoff_triplet
        if rep.current.valid {
            self.set_takeoff_position()
        } elif self.is_mission_item_reached_or_completed() and not nav.mission_result_state.finished {
            nav.mission_result_state.finished = true
            nav.set_mission_result_updated()
            let current = nav.pos_sp_triplet.current
            if nav.land_detected.landed {
                self.mission_item.nav_cmd = NAV_CMD_IDLE
            } elif current.valid and nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING {
                self.set_loiter_item_from_current_position_setpoint(self.mission_item, current)
            }
            self.mission_item_to_position_setpoint(self.mission_item, nav.pos_sp_triplet.current)
            nav.set_position_setpoint_triplet_updated()
        }
        if nav.mission_result_state.finished { nav.mode_completed(self.state_id) }
    }

    fn set_takeoff_position(self) -> void {
        let nav = self.nav
        let rep: PositionSetpointTriplet = nav.takeoff_triplet
        var takeoff_altitude_amsl = 0.0
        if rep.current.valid and ie.finite(rep.current.alt) {
            takeoff_altitude_amsl = rep.current.alt
        } else {
            let mis_takeoff_alt: float = nav.params.get("MIS_TAKEOFF_ALT")
            takeoff_altitude_amsl = nav.gpos.alt + mis_takeoff_alt
            nav.mavlink_log(6, f"Using default takeoff altitude: {mis_takeoff_alt:.1f} m")
        }
        if ie.lt(takeoff_altitude_amsl, nav.gpos.alt) {
            takeoff_altitude_amsl = nav.gpos.alt
            nav.mavlink_log(2, "Already higher than takeoff altitude")
        }
        if not ie.finite(self.loiter_altitude_msl) {
            self.loiter_altitude_msl = takeoff_altitude_amsl
            let min_alt = float(nav.get_loiter_min_alt())
            if ie.gt(min_alt, FLT_EPSILON) {
                self.loiter_altitude_msl = ie.fmax(
                    self.loiter_altitude_msl,
                    takeoff_altitude_amsl + min_alt
                )
            }
        }
        self.set_takeoff_item(self.mission_item, takeoff_altitude_amsl)
        nav.mission_result_state.finished = false
        nav.set_mission_result_updated()
        self.reset_mission_item_reached()
        let t = nav.pos_sp_triplet
        self.mission_item_to_position_setpoint(self.mission_item, t.current)
        t.previous.valid = false
        t.next.valid = false
        if rep.current.valid {
            if ie.finite(rep.current.yaw) { t.current.yaw = rep.current.yaw }
            t.current.lat = rep.current.lat
            t.current.lon = rep.current.lon
            zero_triplet(rep)
        }
        nav.set_position_setpoint_triplet_updated()
    }
}

#: Loiter (Hold) mode: hold at the braking point, continue an established orbit, or fly a reposition target.
pub class Loiter extends MissionBlock {
    pub var reposition_yaw_timestamp: int
    pub var loiter_at_last_link_position_executed: bool

    pub fn init(self, nav: any) {
        super.init(nav, NAV_AUTO_LOITER)
        self.reposition_yaw_timestamp = 0
        self.loiter_at_last_link_position_executed = false
    }

    fn reposition_pending(self) -> bool {
        let rep = self.nav.reposition_triplet.current
        return rep.valid and self.nav.now - rep.timestamp < 500000
    }

    pub fn on_activation(self) -> void {
        let previous = self.nav.pos_sp_triplet.current.copy()
        self.nav.reset_triplets()
        self.reposition_yaw_timestamp = 0
        if self.reposition_pending() {
            self.reposition()
        } else {
            self.set_loiter_position(previous)
        }
        self.nav.reset_cruising_speed()
    }

    pub fn on_active(self) -> void {
        let nav = self.nav
        if self.reposition_pending() { self.reposition() }
        if nav.params.get_int("NAV_LTR_LAST_DL") != 0 and
            nav.status.failsafe and
            nav.status.gcs_connection_lost {
            if not self.loiter_at_last_link_position_executed {
                self.set_loiter_position(nav.pos_sp_triplet.current.copy())
                self.loiter_at_last_link_position_executed = true
            }
        } else {
            self.loiter_at_last_link_position_executed = false
        }
        self.update_heading_to_roi()
    }

    pub fn on_inactive(self) -> void { self.loiter_at_last_link_position_executed = false }

    fn update_heading_to_roi(self) -> void {
        let nav = self.nav
        let roi = nav.vroi
        if nav.params.get_int("MIS_MNT_YAW_CTL") != 0 or
            nav.status.vehicle_type != VEHICLE_TYPE_ROTARY_WING or
            nav.land_detected.landed or
            roi.mode != ROI_LOCATION {
            return
        }
        let current = nav.pos_sp_triplet.current
        if not current.valid or current.type_ == SETPOINT_TYPE_IDLE { return }
        if self.reposition_yaw_timestamp > roi.timestamp { return }
        let lat: float = nav.gpos.lat
        let lon: float = nav.gpos.lon
        if ie.le(
            geo.get_distance_to_next_waypoint(lat, lon, roi.lat, roi.lon),
            nav.get_acceptance_radius()
        ) {
            return
        }
        current.yaw = geo.get_bearing_to_next_waypoint(lat, lon, roi.lat, roi.lon)
        nav.set_position_setpoint_triplet_updated()
    }

    fn set_loiter_position(self, ref: any) -> void {
        let nav = self.nav
        if nav.status.arming_state != ARMING_STATE_ARMED and nav.land_detected.landed {
            nav.pos_sp_triplet.current.type_ = SETPOINT_TYPE_IDLE
            nav.set_position_setpoint_triplet_updated()
            return
        }
        if nav.land_detected.landed {
            self.mission_item.nav_cmd = NAV_CMD_IDLE
        } else {
            var on_loiter = false
            if ref.valid and
                ref.type_ == SETPOINT_TYPE_LOITER and
                ref.loiter_pattern == LOITER_TYPE_ORBIT {
                let d = geo.get_distance_to_next_waypoint(
                    ref.lat,
                    ref.lon,
                    nav.gpos.lat,
                    nav.gpos.lon
                )
                on_loiter = ie.le(d, nav.get_acceptance_radius() + ref.loiter_radius)
            }
            if nav.status.failsafe and
                nav.status.gcs_connection_lost and
                nav.params.get_int("NAV_LTR_LAST_DL") != 0 {
                self.set_loiter_from_last_link(self.mission_item)
            } elif on_loiter {
                self.set_loiter_item_from_current_position_setpoint(self.mission_item, ref)
            } elif nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING {
                self.set_loiter_item_from_current_position_with_braking(self.mission_item)
            } else {
                self.set_loiter_item_from_current_position(self.mission_item)
            }
        }
        let t = nav.pos_sp_triplet
        t.previous.valid = false
        self.mission_item_to_position_setpoint(self.mission_item, t.current)
        t.next.valid = false
        nav.set_position_setpoint_triplet_updated()
    }

    fn reposition(self) -> void {
        let nav = self.nav
        if nav.status.arming_state != ARMING_STATE_ARMED { return }
        let rep: PositionSetpointTriplet = nav.reposition_triplet
        if rep.current.valid {
            self.reposition_yaw_timestamp = if ie.finite(rep.current.yaw) {
                rep.current.timestamp
            } else {
                0
            }
            let t = nav.pos_sp_triplet
            t.previous.yaw = nav.lpos.heading
            t.previous.lat = nav.gpos.lat
            t.previous.lon = nav.gpos.lon
            t.previous.alt = nav.gpos.alt
            assign_setpoint(t.current, rep.current)
            t.next.valid = false
            nav.set_position_setpoint_triplet_updated()
            nav.reset_position_setpoint(rep.previous)
            nav.reset_position_setpoint(rep.current)
            nav.reset_position_setpoint(rep.next)
        }
    }
}

#: Land mode: descend at the braking point and report completion once landed.
pub class Land extends MissionBlock {
    pub fn init(self, nav: any) { super.init(nav, NAV_AUTO_LAND) }

    pub fn on_activation(self) -> void {
        let nav = self.nav
        nav.reset_triplets()
        self.set_land_item(self.mission_item)
        nav.mission_result_state.finished = false
        nav.set_mission_result_updated()
        self.reset_mission_item_reached()
        if nav.status.vehicle_type == VEHICLE_TYPE_ROTARY_WING and nav.lpos.xy_global {
            let (lat, lon) = nav.preproject_stop_point()
            self.mission_item.lat = lat
            self.mission_item.lon = lon
        }
        let t = nav.pos_sp_triplet
        self.mission_item_to_position_setpoint(self.mission_item, t.current)
        t.previous.valid = false
        t.next.valid = false
        nav.set_position_setpoint_triplet_updated()
        nav.reset_cruising_speed()
        nav.activate_set_gimbal_neutral_timer(nav.now)
    }

    pub fn on_active(self) -> void {
        let nav = self.nav
        if nav.land_detected.landed {
            nav.mission_result_state.finished = true
            nav.set_mission_result_updated()
            self.set_idle_item(self.mission_item)
            self.mission_item_to_position_setpoint(self.mission_item, nav.pos_sp_triplet.current)
            nav.set_position_setpoint_triplet_updated()
        }
        if nav.mission_result_state.finished { nav.mode_completed(self.state_id) }
    }
}
