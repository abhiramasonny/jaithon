#: The uORB messages the JaiPX4 flight stack passes between modules, with PX4's field names (msg/*.msg).
#: Each module reads the latest instance it was given; `timestamp` (us) marks a new publication.
import std.math as math

pub let NAN: float = math.NAN

#: vehicle_local_position (NED, metres, the EKF's local origin).
pub class VehicleLocalPosition {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var xy_valid: bool
    pub var z_valid: bool
    pub var v_xy_valid: bool
    pub var v_z_valid: bool
    pub var x: float
    pub var y: float
    pub var z: float
    pub var delta_xy: list[float]
    pub var xy_reset_counter: int
    pub var delta_z: float
    pub var z_reset_counter: int
    pub var vx: float
    pub var vy: float
    pub var vz: float
    pub var z_deriv: float
    pub var delta_vxy: list[float]
    pub var vxy_reset_counter: int
    pub var delta_vz: float
    pub var vz_reset_counter: int
    pub var ax: float
    pub var ay: float
    pub var az: float
    pub var heading: float
    pub var heading_var: float
    pub var delta_heading: float
    pub var heading_reset_counter: int
    pub var heading_good_for_control: bool
    pub var unaided_heading: float
    pub var tilt_var: float
    pub var dist_bottom_var: float
    pub var delta_dist_bottom: float
    pub var dist_bottom_reset_counter: int
    pub var dist_bottom_sensor_bitfield: int
    pub var xy_global: bool
    pub var z_global: bool
    pub var ref_timestamp: int
    pub var ref_lat: float
    pub var ref_lon: float
    pub var ref_alt: float
    pub var dist_bottom: float
    pub var dist_bottom_valid: bool
    pub var eph: float
    pub var epv: float
    pub var evh: float
    pub var evv: float
    pub var dead_reckoning: bool
    pub var vxy_max: float
    pub var vz_max: float
    pub var hagl_min: float
    pub var hagl_max_z: float
    pub var hagl_max_xy: float

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.xy_valid = false
        self.z_valid = false
        self.v_xy_valid = false
        self.v_z_valid = false
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.delta_xy = [0.0, 0.0]
        self.xy_reset_counter = 0
        self.delta_z = 0.0
        self.z_reset_counter = 0
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.z_deriv = 0.0
        self.delta_vxy = [0.0, 0.0]
        self.vxy_reset_counter = 0
        self.delta_vz = 0.0
        self.vz_reset_counter = 0
        self.ax = 0.0
        self.ay = 0.0
        self.az = 0.0
        self.heading = 0.0
        self.heading_var = 0.0
        self.delta_heading = 0.0
        self.heading_reset_counter = 0
        self.heading_good_for_control = false
        self.unaided_heading = NAN
        self.tilt_var = 0.0
        self.dist_bottom_var = 0.0
        self.delta_dist_bottom = 0.0
        self.dist_bottom_reset_counter = 0
        self.dist_bottom_sensor_bitfield = 0
        self.xy_global = false
        self.z_global = false
        self.ref_timestamp = 0
        self.ref_lat = NAN
        self.ref_lon = NAN
        self.ref_alt = NAN
        self.dist_bottom = 0.0
        self.dist_bottom_valid = false
        self.eph = 0.0
        self.epv = 0.0
        self.evh = 0.0
        self.evv = 0.0
        self.dead_reckoning = false
        self.vxy_max = math.INF
        self.vz_max = math.INF
        self.hagl_min = math.INF
        self.hagl_max_z = math.INF
        self.hagl_max_xy = math.INF
    }
}

#: vehicle_global_position (WGS84 degrees, AMSL metres).
pub class VehicleGlobalPosition {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var lat: float
    pub var lon: float
    pub var alt: float
    pub var alt_ellipsoid: float
    pub var lat_lon_valid: bool
    pub var alt_valid: bool
    pub var delta_alt: float
    pub var lat_lon_reset_counter: int
    pub var alt_reset_counter: int
    pub var eph: float
    pub var epv: float
    pub var terrain_alt: float
    pub var terrain_alt_valid: bool
    pub var dead_reckoning: bool

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.lat = 0.0
        self.lon = 0.0
        self.alt = 0.0
        self.alt_ellipsoid = 0.0
        self.lat_lon_valid = false
        self.alt_valid = false
        self.delta_alt = 0.0
        self.lat_lon_reset_counter = 0
        self.alt_reset_counter = 0
        self.eph = 0.0
        self.epv = 0.0
        self.terrain_alt = NAN
        self.terrain_alt_valid = false
        self.dead_reckoning = false
    }
}

#: vehicle_attitude (w-first Hamilton quaternion, body FRD to NED).
pub class VehicleAttitude {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var q: list[float]
    pub var delta_q_reset: list[float]
    pub var quat_reset_counter: int

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.q = [1.0, 0.0, 0.0, 0.0]
        self.delta_q_reset = [1.0, 0.0, 0.0, 0.0]
        self.quat_reset_counter = 0
    }
}

#: trajectory_setpoint: NaN components are unused.
pub class TrajectorySetpoint {
    pub var timestamp: int
    pub var position: list[float]
    pub var velocity: list[float]
    pub var acceleration: list[float]
    pub var jerk: list[float]
    pub var yaw: float
    pub var yawspeed: float

    pub fn init(self) {
        self.timestamp = 0
        self.position = [NAN, NAN, NAN]
        self.velocity = [NAN, NAN, NAN]
        self.acceleration = [NAN, NAN, NAN]
        self.jerk = [NAN, NAN, NAN]
        self.yaw = NAN
        self.yawspeed = NAN
    }

    pub fn copy(self) -> TrajectorySetpoint {
        let t = TrajectorySetpoint()
        t.timestamp = self.timestamp
        t.position = self.position.copy()
        t.velocity = self.velocity.copy()
        t.acceleration = self.acceleration.copy()
        t.jerk = self.jerk.copy()
        t.yaw = self.yaw
        t.yawspeed = self.yawspeed
        return t
    }
}

#: vehicle_constraints.
pub class VehicleConstraints {
    pub var timestamp: int
    pub var speed_up: float
    pub var speed_down: float
    pub var want_takeoff: bool

    pub fn init(self) {
        self.timestamp = 0
        self.speed_up = NAN
        self.speed_down = NAN
        self.want_takeoff = false
    }
}

#: vehicle_attitude_setpoint.
pub class VehicleAttitudeSetpoint {
    pub var timestamp: int
    pub var yaw_sp_move_rate: float
    pub var q_d: list[float]
    pub var thrust_body: list[float]

    pub fn init(self) {
        self.timestamp = 0
        self.yaw_sp_move_rate = NAN
        self.q_d = [1.0, 0.0, 0.0, 0.0]
        self.thrust_body = [0.0, 0.0, 0.0]
    }
}

#: vehicle_land_detected.
pub class VehicleLandDetected {
    pub var timestamp: int
    pub var alt_max: float
    pub var freefall: bool
    pub var ground_contact: bool
    pub var maybe_landed: bool
    pub var landed: bool
    pub var in_ground_effect: bool
    pub var in_descend: bool
    pub var has_low_throttle: bool
    pub var vertical_movement: bool
    pub var horizontal_movement: bool
    pub var rotational_movement: bool
    pub var close_to_ground_or_skipped_check: bool
    pub var at_rest: bool

    pub fn init(self) {
        self.timestamp = 0
        self.alt_max = -1.0
        self.freefall = false
        self.ground_contact = true
        self.maybe_landed = true
        self.landed = true
        self.in_ground_effect = true
        self.in_descend = false
        self.has_low_throttle = false
        self.vertical_movement = false
        self.horizontal_movement = false
        self.rotational_movement = false
        self.close_to_ground_or_skipped_check = true
        self.at_rest = true
    }
}

#: vehicle_control_mode: which controllers run, from the navigation state.
pub class VehicleControlMode {
    pub var timestamp: int
    pub var flag_armed: bool
    pub var flag_multicopter_position_control_enabled: bool
    pub var flag_control_manual_enabled: bool
    pub var flag_control_auto_enabled: bool
    pub var flag_control_offboard_enabled: bool
    pub var flag_control_position_enabled: bool
    pub var flag_control_velocity_enabled: bool
    pub var flag_control_altitude_enabled: bool
    pub var flag_control_climb_rate_enabled: bool
    pub var flag_control_acceleration_enabled: bool
    pub var flag_control_attitude_enabled: bool
    pub var flag_control_rates_enabled: bool
    pub var flag_control_allocation_enabled: bool
    pub var flag_control_termination_enabled: bool

    pub fn init(self) {
        self.timestamp = 0
        self.flag_armed = false
        self.flag_multicopter_position_control_enabled = false
        self.flag_control_manual_enabled = false
        self.flag_control_auto_enabled = false
        self.flag_control_offboard_enabled = false
        self.flag_control_position_enabled = false
        self.flag_control_velocity_enabled = false
        self.flag_control_altitude_enabled = false
        self.flag_control_climb_rate_enabled = false
        self.flag_control_acceleration_enabled = false
        self.flag_control_attitude_enabled = false
        self.flag_control_rates_enabled = false
        self.flag_control_allocation_enabled = true
        self.flag_control_termination_enabled = false
    }
}

#: hover_thrust_estimate.
pub class HoverThrustEstimate {
    pub var timestamp: int
    pub var timestamp_sample: int
    pub var hover_thrust: float
    pub var hover_thrust_var: float
    pub var accel_innov: float
    pub var accel_innov_var: float
    pub var accel_innov_test_ratio: float
    pub var accel_noise_var: float
    pub var valid: bool

    pub fn init(self) {
        self.timestamp = 0
        self.timestamp_sample = 0
        self.hover_thrust = NAN
        self.hover_thrust_var = NAN
        self.accel_innov = NAN
        self.accel_innov_var = NAN
        self.accel_innov_test_ratio = NAN
        self.accel_noise_var = NAN
        self.valid = false
    }
}

#: home_position.
pub class HomePosition {
    pub var timestamp: int
    pub var lat: float
    pub var lon: float
    pub var alt: float
    pub var x: float
    pub var y: float
    pub var z: float
    pub var yaw: float
    pub var valid_alt: bool
    pub var valid_hpos: bool
    pub var valid_lpos: bool
    pub var manual_home: bool
    pub var update_count: int

    pub fn init(self) {
        self.timestamp = 0
        self.lat = 0.0
        self.lon = 0.0
        self.alt = 0.0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0
        self.valid_alt = false
        self.valid_hpos = false
        self.valid_lpos = false
        self.manual_home = false
        self.update_count = 0
    }
}

#: position_setpoint (one entry of the navigator's triplet).
pub class PositionSetpoint {
    pub var timestamp: int
    pub var valid: bool
    pub var type_: int
    pub var vx: float
    pub var vy: float
    pub var vz: float
    pub var lat: float
    pub var lon: float
    pub var alt: float
    pub var yaw: float
    pub var loiter_radius: float
    pub var loiter_minor_radius: float
    pub var loiter_direction_counter_clockwise: bool
    pub var loiter_orientation: float
    pub var loiter_pattern: int
    pub var acceptance_radius: float
    pub var alt_acceptance_radius: float
    pub var cruising_speed: float
    pub var gliding_enabled: bool
    pub var cruising_throttle: float

    pub fn init(self) {
        self.timestamp = 0
        self.valid = false
        self.type_ = SETPOINT_TYPE_POSITION
        self.vx = NAN
        self.vy = NAN
        self.vz = NAN
        self.lat = NAN
        self.lon = NAN
        self.alt = NAN
        self.yaw = NAN
        self.loiter_radius = NAN
        self.loiter_minor_radius = NAN
        self.loiter_direction_counter_clockwise = false
        self.loiter_orientation = 0.0
        self.loiter_pattern = 0
        self.acceptance_radius = NAN
        self.alt_acceptance_radius = NAN
        self.cruising_speed = NAN
        self.gliding_enabled = false
        self.cruising_throttle = NAN
    }

    pub fn copy(self) -> PositionSetpoint {
        let p = PositionSetpoint()
        p.timestamp = self.timestamp
        p.valid = self.valid
        p.type_ = self.type_
        p.vx = self.vx
        p.vy = self.vy
        p.vz = self.vz
        p.lat = self.lat
        p.lon = self.lon
        p.alt = self.alt
        p.yaw = self.yaw
        p.loiter_radius = self.loiter_radius
        p.loiter_minor_radius = self.loiter_minor_radius
        p.loiter_direction_counter_clockwise = self.loiter_direction_counter_clockwise
        p.loiter_orientation = self.loiter_orientation
        p.loiter_pattern = self.loiter_pattern
        p.acceptance_radius = self.acceptance_radius
        p.alt_acceptance_radius = self.alt_acceptance_radius
        p.cruising_speed = self.cruising_speed
        p.gliding_enabled = self.gliding_enabled
        p.cruising_throttle = self.cruising_throttle
        return p
    }
}

pub const SETPOINT_TYPE_POSITION: int = 0
pub const SETPOINT_TYPE_VELOCITY: int = 1
pub const SETPOINT_TYPE_LOITER: int = 2
pub const SETPOINT_TYPE_TAKEOFF: int = 3
pub const SETPOINT_TYPE_LAND: int = 4
pub const SETPOINT_TYPE_IDLE: int = 5

#: position_setpoint_triplet.
pub class PositionSetpointTriplet {
    pub var timestamp: int
    pub var previous: PositionSetpoint
    pub var current: PositionSetpoint
    pub var next: PositionSetpoint

    pub fn init(self) {
        self.timestamp = 0
        self.previous = PositionSetpoint()
        self.current = PositionSetpoint()
        self.next = PositionSetpoint()
    }
}

#: vehicle_command (MAVLink COMMAND_LONG/INT and internal commands).
pub class VehicleCommand {
    pub var timestamp: int
    pub var param1: float
    pub var param2: float
    pub var param3: float
    pub var param4: float
    pub var param5: float
    pub var param6: float
    pub var param7: float
    pub var command: int
    pub var target_system: int
    pub var target_component: int
    pub var source_system: int
    pub var source_component: int
    pub var confirmation: int
    pub var from_external: bool

    pub fn init(self, command: int = 0, params: list[float] = []) {
        self.timestamp = 0
        let p: list[float] = [NAN] * 7
        for k in 0..min(params.len(), 7) { p[k] = params[k] }
        self.param1 = p[0]
        self.param2 = p[1]
        self.param3 = p[2]
        self.param4 = p[3]
        self.param5 = p[4]
        self.param6 = p[5]
        self.param7 = p[6]
        self.command = command
        self.target_system = 1
        self.target_component = 1
        self.source_system = 1
        self.source_component = 1
        self.confirmation = 0
        self.from_external = false
    }
}

pub const ARMING_STATE_DISARMED: int = 1
pub const ARMING_STATE_ARMED: int = 2

pub const NAV_MANUAL: int = 0
pub const NAV_ALTCTL: int = 1
pub const NAV_POSCTL: int = 2
pub const NAV_AUTO_MISSION: int = 3
pub const NAV_AUTO_LOITER: int = 4
pub const NAV_AUTO_RTL: int = 5
pub const NAV_ACRO: int = 10
pub const NAV_DESCEND: int = 12
pub const NAV_TERMINATION: int = 13
pub const NAV_OFFBOARD: int = 14
pub const NAV_STAB: int = 15
pub const NAV_AUTO_TAKEOFF: int = 17
pub const NAV_AUTO_LAND: int = 18
pub const NAV_AUTO_FOLLOW_TARGET: int = 19
pub const NAV_AUTO_PRECLAND: int = 20
pub const NAV_ORBIT: int = 21

#: vehicle_status (the commander's state).
pub class VehicleStatus {
    pub var timestamp: int
    pub var armed_time: int
    pub var takeoff_time: int
    pub var arming_state: int
    pub var latest_arming_reason: int
    pub var latest_disarming_reason: int
    pub var nav_state_timestamp: int
    pub var nav_state_user_intention: int
    pub var nav_state: int
    pub var executor_in_charge: int
    pub var valid_nav_states_mask: int
    pub var can_set_nav_states_mask: int
    pub var failure_detector_status: int
    pub var hil_state: int
    pub var vehicle_type: int
    pub var failsafe: bool
    pub var failsafe_and_user_took_over: bool
    pub var failsafe_defer_state: int
    pub var gcs_connection_lost: bool
    pub var gcs_connection_lost_counter: int
    pub var high_latency_data_link_lost: bool
    pub var is_vtol: bool
    pub var rc_signal_lost: bool
    pub var system_type: int
    pub var system_id: int
    pub var component_id: int
    pub var safety_button_available: bool
    pub var safety_off: bool
    pub var pre_flight_checks_pass: bool

    pub fn init(self) {
        self.timestamp = 0
        self.armed_time = 0
        self.takeoff_time = 0
        self.arming_state = ARMING_STATE_DISARMED
        self.latest_arming_reason = 0
        self.latest_disarming_reason = 0
        self.nav_state_timestamp = 0
        self.nav_state_user_intention = NAV_AUTO_LOITER
        self.nav_state = NAV_AUTO_LOITER
        self.executor_in_charge = 0
        self.valid_nav_states_mask = 0
        self.can_set_nav_states_mask = 0
        self.failure_detector_status = 0
        self.hil_state = 0
        self.vehicle_type = 1
        self.failsafe = false
        self.failsafe_and_user_took_over = false
        self.failsafe_defer_state = 0
        self.gcs_connection_lost = false
        self.gcs_connection_lost_counter = 0
        self.high_latency_data_link_lost = false
        self.is_vtol = false
        self.rc_signal_lost = true
        self.system_type = 2
        self.system_id = 1
        self.component_id = 1
        self.safety_button_available = false
        self.safety_off = true
        self.pre_flight_checks_pass = false
    }

    #: True when armed.
    pub fn armed(self) -> bool { return self.arming_state == ARMING_STATE_ARMED }
}

#: One stored mission item as MAVLink carries it (`MISSION_ITEM_INT`): command, frame, params, position.
pub class MissionItem {
    pub var seq: int
    pub var frame: int
    pub var command: int
    pub var current: int
    pub var autocontinue: int
    pub var param1: float
    pub var param2: float
    pub var param3: float
    pub var param4: float
    pub var x: int
    pub var y: int
    pub var z: float
    pub var mission_type: int

    pub fn init(self) {
        self.seq = 0
        self.frame = 0
        self.command = 0
        self.current = 0
        self.autocontinue = 1
        self.param1 = 0.0
        self.param2 = 0.0
        self.param3 = 0.0
        self.param4 = 0.0
        self.x = 0
        self.y = 0
        self.z = 0.0
        self.mission_type = 0
    }
}

#: mission_result (navigator to commander and MAVLink).
pub class MissionResult {
    pub var timestamp: int
    pub var mission_id: int
    pub var geofence_id: int
    pub var home_position_counter: int
    pub var seq_reached: int
    pub var seq_current: int
    pub var seq_total: int
    pub var valid: bool
    pub var warning: bool
    pub var finished: bool
    pub var failure: bool
    pub var item_do_jump_changed: bool
    pub var item_changed_index: int
    pub var item_do_jump_remaining: int
    pub var execution_mode: int

    pub fn init(self) {
        self.timestamp = 0
        self.mission_id = 0
        self.geofence_id = 0
        self.home_position_counter = 0
        self.seq_reached = -1
        self.seq_current = 0
        self.seq_total = 0
        self.valid = false
        self.warning = false
        self.finished = false
        self.failure = false
        self.item_do_jump_changed = false
        self.item_changed_index = 0
        self.item_do_jump_remaining = 0
        self.execution_mode = 0
    }
}
