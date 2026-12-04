#: JaiPX4 multicopter auto trajectories: uORB-shaped messages and `AutoTrajectory`, which runs PX4's
#: FlightModeManager task choice with FlightTaskAuto and FlightTaskDescend at the local-position rate.
import std.math as math
from std.linalg import f32, zeros32
import .auto as auto
import .manual as manual
from .takeoff import Takeoff

let _NAN = math.NAN

#: PX4 main's defaults for the parameters the auto task, the descend task and takeoff read.
let AUTO_DEFAULTS: dict[str, float] = {
    "MPC_XY_CRUISE": 5.0,
    "NAV_MC_ALT_RAD": 0.8,
    "MPC_YAW_MODE": 0.0,
    "MPC_YAWRAUTO_ACC": 20.0,
    "MPC_YAWRAUTO_MAX": 60.0,
    "MIS_YAW_ERR": 12.0,
    "MPC_ACC_HOR": 3.0,
    "MPC_ACC_UP_MAX": 4.0,
    "MPC_ACC_DOWN_MAX": 3.0,
    "MPC_JERK_AUTO": 4.0,
    "MPC_XY_TRAJ_P": 0.5,
    "MPC_XY_ERR_MAX": 2.0,
    "MPC_Z_ERR_MAX": 1.0,
    "MPC_LAND_SPEED": 0.7,
    "MPC_LAND_CRWL": 0.3,
    "MPC_LAND_ALT1": 10.0,
    "MPC_LAND_ALT2": 5.0,
    "MPC_LAND_ALT3": 1.0,
    "MPC_LAND_RADIUS": -1.0,
    "MPC_AUTO_NUDGING": 0.0,
    "MPC_Z_V_AUTO_UP": 3.0,
    "MPC_Z_V_AUTO_DN": 1.5,
    "MPC_TKO_SPEED": 1.5,
    "MPC_TKO_RAMP_T": 3.0,
    "MPC_XY_VEL_MAX": 12.0,
    "MPC_Z_VEL_MAX_DN": 1.5,
    "MPC_Z_VEL_MAX_UP": 3.0,
    "MPC_Z_VEL_P_ACC": 4.0,
    "COM_SPOOLUP_TIME": 1.0,
    "WV_EN": 0.0,
    "CP_DIST": -1.0,
    "MPC_POS_MODE": 4.0,
    "MAN_DEADZONE": 0.1,
    "MPC_MAN_TILT_MAX": 35.0,
    "MC_MAN_TILT_TAU": 0.0,
    "MPC_MAN_Y_MAX": 150.0,
    "MPC_MAN_Y_TAU": 0.08,
    "MPC_HOLD_MAX_Z": 0.6,
    "MPC_HOLD_MAX_XY": 0.8,
    "MPC_ALT_MODE": 2.0,
    "MPC_Z_P": 1.0,
    "MPC_JERK_MAX": 8.0,
    "MPC_VEL_MANUAL": 10.0,
    "MPC_VEL_MAN_SIDE": -1.0,
    "MPC_VEL_MAN_BACK": -1.0,
}

let _MANUAL_SLOTS: dict[str, int] = {
    "MAN_DEADZONE": manual.P_DEADZONE,
    "MPC_MAN_TILT_MAX": manual.P_MAN_TILT_MAX,
    "MC_MAN_TILT_TAU": manual.P_MAN_TILT_TAU,
    "MPC_MAN_Y_MAX": manual.P_MAN_Y_MAX,
    "MPC_MAN_Y_TAU": manual.P_MAN_Y_TAU,
    "MPC_HOLD_MAX_Z": manual.P_HOLD_MAX_Z,
    "MPC_HOLD_MAX_XY": manual.P_HOLD_MAX_XY,
    "MPC_Z_P": manual.P_Z_P,
    "MPC_JERK_MAX": manual.P_JERK_MAX,
    "MPC_VEL_MANUAL": manual.P_VEL_MANUAL,
    "MPC_VEL_MAN_SIDE": manual.P_VEL_MAN_SIDE,
    "MPC_VEL_MAN_BACK": manual.P_VEL_MAN_BACK,
    "MPC_LAND_ALT1": manual.P_LAND_ALT1_RAW,
}

let _SLOTS: dict[str, int] = {
    "MPC_XY_CRUISE": auto.P_XY_CRUISE,
    "NAV_MC_ALT_RAD": auto.P_NAV_MC_ALT_RAD,
    "MPC_YAWRAUTO_ACC": auto.P_YAWRAUTO_ACC,
    "MPC_YAWRAUTO_MAX": auto.P_YAWRAUTO_MAX,
    "MIS_YAW_ERR": auto.P_MIS_YAW_ERR,
    "MPC_ACC_HOR": auto.P_ACC_HOR,
    "MPC_ACC_UP_MAX": auto.P_ACC_UP_MAX,
    "MPC_ACC_DOWN_MAX": auto.P_ACC_DOWN_MAX,
    "MPC_JERK_AUTO": auto.P_JERK_AUTO,
    "MPC_XY_TRAJ_P": auto.P_XY_TRAJ_P,
    "MPC_XY_ERR_MAX": auto.P_XY_ERR_MAX,
    "MPC_Z_ERR_MAX": auto.P_Z_ERR_MAX,
    "MPC_LAND_SPEED": auto.P_LAND_SPEED,
    "MPC_LAND_CRWL": auto.P_LAND_CRWL,
    "MPC_LAND_ALT1": auto.P_LAND_ALT1,
    "MPC_LAND_ALT2": auto.P_LAND_ALT2,
    "MPC_LAND_ALT3": auto.P_LAND_ALT3,
    "MPC_Z_V_AUTO_UP": auto.P_Z_V_AUTO_UP,
    "MPC_Z_V_AUTO_DN": auto.P_Z_V_AUTO_DN,
    "MPC_TKO_SPEED": auto.P_TKO_SPEED,
    "MPC_TKO_RAMP_T": auto.P_TKO_RAMP_T,
    "MPC_XY_VEL_MAX": auto.P_XY_VEL_MAX,
    "MPC_Z_VEL_MAX_DN": auto.P_Z_VEL_MAX_DN,
    "MPC_Z_VEL_MAX_UP": auto.P_Z_VEL_MAX_UP,
}

#: `AUTO_DEFAULTS` with `params` applied; names the auto task does not read are ignored.
pub fn auto_params(params: dict[str, float]) -> dict[str, float] {
    let p = AUTO_DEFAULTS.copy()
    for name in params.keys() {
        if name in p { p[name] = params[name] }
    }
    return p
}

#: `position_setpoint`: one waypoint of the triplet (`type` is `type_`, a Jaithon keyword). `yaw`, `course`, `cruising_speed` and
#: `cruising_throttle` start as NaN (unset), the way navigator resets them.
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
    pub var course: float
    pub var cruising_speed: float
    pub var gliding_enabled: bool
    pub var cruising_throttle: float

    pub fn init(self) {
        self.timestamp = 0
        self.valid = false
        self.type_ = auto.SETPOINT_TYPE_POSITION
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.lat = 0.0
        self.lon = 0.0
        self.alt = 0.0
        self.yaw = _NAN
        self.loiter_radius = 0.0
        self.loiter_minor_radius = 0.0
        self.loiter_direction_counter_clockwise = false
        self.loiter_orientation = 0.0
        self.loiter_pattern = 0
        self.acceptance_radius = 0.0
        self.alt_acceptance_radius = 0.0
        self.course = _NAN
        self.cruising_speed = _NAN
        self.gliding_enabled = false
        self.cruising_throttle = _NAN
    }
}

#: `position_setpoint_triplet`: navigator's previous, current and next waypoints.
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

#: `vehicle_local_position` (NED, metres, radians), zero-initialised like a uORB message.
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
    pub var unaided_heading: float
    pub var delta_heading: float
    pub var heading_reset_counter: int
    pub var heading_good_for_control: bool
    pub var tilt_var: float
    pub var xy_global: bool
    pub var z_global: bool
    pub var ref_timestamp: int
    pub var ref_lat: float
    pub var ref_lon: float
    pub var ref_alt: float
    pub var dist_bottom_valid: bool
    pub var dist_bottom: float
    pub var dist_bottom_var: float
    pub var delta_dist_bottom: float
    pub var dist_bottom_reset_counter: int
    pub var dist_bottom_sensor_bitfield: int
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
        self.unaided_heading = 0.0
        self.delta_heading = 0.0
        self.heading_reset_counter = 0
        self.heading_good_for_control = false
        self.tilt_var = 0.0
        self.xy_global = false
        self.z_global = false
        self.ref_timestamp = 0
        self.ref_lat = 0.0
        self.ref_lon = 0.0
        self.ref_alt = 0.0
        self.dist_bottom_valid = false
        self.dist_bottom = 0.0
        self.dist_bottom_var = 0.0
        self.delta_dist_bottom = 0.0
        self.dist_bottom_reset_counter = 0
        self.dist_bottom_sensor_bitfield = 0
        self.eph = 0.0
        self.epv = 0.0
        self.evh = 0.0
        self.evv = 0.0
        self.dead_reckoning = false
        self.vxy_max = 0.0
        self.vz_max = 0.0
        self.hagl_min = 0.0
        self.hagl_max_z = 0.0
        self.hagl_max_xy = 0.0
    }
}

#: `home_position`.
pub class HomePosition {
    pub var timestamp: int
    pub var lat: float
    pub var lon: float
    pub var alt: float
    pub var x: float
    pub var y: float
    pub var z: float
    pub var roll: float
    pub var pitch: float
    pub var yaw: float
    pub var valid_alt: bool
    pub var valid_hpos: bool
    pub var valid_lpos: bool
    pub var valid_attitude: bool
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
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.valid_alt = false
        self.valid_hpos = false
        self.valid_lpos = false
        self.valid_attitude = false
        self.manual_home = false
        self.update_count = 0
    }
}

#: `trajectory_setpoint`: NaN components are unconstrained.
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
        self.position = [_NAN, _NAN, _NAN]
        self.velocity = [_NAN, _NAN, _NAN]
        self.acceleration = [_NAN, _NAN, _NAN]
        self.jerk = [_NAN, _NAN, _NAN]
        self.yaw = _NAN
        self.yawspeed = _NAN
    }
}

#: `vehicle_constraints`.
pub class VehicleConstraints {
    pub var timestamp: int
    pub var speed_up: float
    pub var speed_down: float
    pub var want_takeoff: bool

    pub fn init(self) {
        self.timestamp = 0
        self.speed_up = _NAN
        self.speed_down = _NAN
        self.want_takeoff = false
    }
}

#: PX4's takeoff handling configured from `COM_SPOOLUP_TIME`, `MPC_TKO_RAMP_T` and `MPC_Z_VEL_P_ACC`.
pub fn takeoff_from_params(params: dict[str, float]) -> Takeoff {
    let p = auto_params(params)
    return Takeoff(p["COM_SPOOLUP_TIME"], p["MPC_TKO_RAMP_T"], p["MPC_Z_VEL_P_ACC"])
}

#: PX4's multicopter setpoint generation for the auto nav states: FlightModeManager runs
#: FlightTaskAuto in AUTO_MISSION, AUTO_LOITER, AUTO_RTL, AUTO_TAKEOFF, AUTO_LAND, AUTO_PRECLAND,
#: GUIDED_COURSE and AUTO_VTOL_TAKEOFF, and FlightTaskDescend in DESCEND or when the auto task cannot
#: start (PX4 tries the manual position and altitude tasks first; those are not ported). Other nav
#: states run no task (NaN setpoint). Call `update` on every `vehicle_local_position` with the last
#: `takeoff_status.takeoff_state`; `local_pos.timestamp` older than 500 ms invalidates the state.
#:
#: ```
#: let traj = AutoTrajectory({"MPC_XY_CRUISE": 5.0})
#: let (sp, con) = traj.update(now_us, 3, triplet, local_pos, home, tk.state())
#: ```
pub class AutoTrajectory {
    pub var f: list[f32]
    pub var d: list[float]
    pub var iv: list[int]
    pub var b: list[bool]

    pub fn init(self, params: dict[str, float] = {}) {
        let p = auto_params(params)
        if p["MPC_AUTO_NUDGING"] != 0.0 or p["WV_EN"] != 0.0 or p["CP_DIST"] > 0.0 {
            throw ValueError(
                "AutoTrajectory: stick nudging (MPC_AUTO_NUDGING), weathervane (WV_EN) and collision prevention (CP_DIST) are not ported"
            )
        }
        self.f = zeros32(auto.F_SIZE)
        self.d = [0.0] * auto.D_SIZE
        self.iv = [0] * auto.I_SIZE
        self.b = [false] * auto.B_SIZE
        for name in _SLOTS.keys() { self.f[_SLOTS[name]] = p[name] }
        if p["MPC_LAND_ALT1"] < p["MPC_LAND_ALT2"] { self.f[auto.P_LAND_ALT1] = p["MPC_LAND_ALT2"] }
        self.iv[auto.I_YAW_MODE] = int(p["MPC_YAW_MODE"])
        self.iv[auto.I_TASK] = auto.TASK_NONE
        self.iv[auto.I_GEAR_OUT] = auto.GEAR_KEEP
        for name in _MANUAL_SLOTS.keys() { self.f[_MANUAL_SLOTS[name]] = p[name] }
        self.iv[manual.I_POS_MODE] = int(p["MPC_POS_MODE"])
        self.iv[manual.I_ALT_MODE] = int(p["MPC_ALT_MODE"])
        self.iv[manual.I_LPSP_TS] = -1
        manual.man_init_params(self.f)
        for k in 0..4 { self.f[manual.F_STICKS + k] = _NAN }
    }

    #: The latest `manual_control_setpoint`; `generation` counts its publications (0: never published).
    pub fn set_manual_control(
        self,
        timestamp: int,
        roll: float,
        pitch: float,
        yaw: float,
        throttle: float,
        valid: bool,
        generation: int
    ) -> void {
        let f = self.f
        f[manual.F_STICKS] = roll
        f[manual.F_STICKS + 1] = pitch
        f[manual.F_STICKS + 2] = yaw
        f[manual.F_STICKS + 3] = throttle
        self.b[manual.B_STICK_VALID] = valid
        self.iv[manual.I_STICK_GEN] = generation
    }

    #: The latest `failsafe_flags` publication (number `generation`) and its `manual_control_signal_lost`.
    pub fn set_failsafe_flags(self, generation: int, manual_control_signal_lost: bool) -> void {
        self.iv[manual.I_FS_GEN] = generation
        self.b[manual.B_FS_LOST] = manual_control_signal_lost
    }

    #: The latest `vehicle_local_position_setpoint` velocity (the velocity controller's feedback).
    pub fn set_lpos_setpoint(self, timestamp: int, vx: float, vy: float, vz: float) -> void {
        self.iv[manual.I_LPSP_TS] = timestamp
        self.f[manual.F_LPSP_V] = vx
        self.f[manual.F_LPSP_V + 1] = vy
        self.f[manual.F_LPSP_V + 2] = vz
    }

    #: The latest `takeoff_status` publication (number `generation`) and its `tilt_limit` (rad).
    pub fn set_takeoff_status(self, generation: int, tilt_limit: float) -> void {
        self.iv[manual.I_TKO_GEN] = generation
        self.f[manual.F_TILT_LIMIT] = tilt_limit
    }

    #: One cycle at `now_us` for `nav_state`; returns the published setpoint and constraints.
    pub fn update(
        self,
        now_us: int,
        nav_state: int,
        triplet: PositionSetpointTriplet,
        local_pos: VehicleLocalPosition,
        home: HomePosition,
        takeoff_state: int
    ) -> tuple[TrajectorySetpoint, VehicleConstraints] {
        let f = self.f
        let d = self.d
        let iv = self.iv
        let b = self.b
        iv[auto.I_NOW] = now_us
        iv[auto.I_NAV_STATE] = nav_state
        iv[auto.I_TAKEOFF_STATE] = takeoff_state
        let lp = local_pos
        iv[auto.I_TIMESTAMP] = lp.timestamp
        iv[auto.I_REF_TIMESTAMP] = lp.ref_timestamp
        iv[auto.I_XY_RESET] = lp.xy_reset_counter
        iv[auto.I_VXY_RESET] = lp.vxy_reset_counter
        iv[auto.I_Z_RESET] = lp.z_reset_counter
        iv[auto.I_HAGL_RESET] = lp.dist_bottom_reset_counter
        iv[auto.I_VZ_RESET] = lp.vz_reset_counter
        iv[auto.I_HEADING_RESET] = lp.heading_reset_counter
        b[auto.B_XY_VALID] = lp.xy_valid
        b[auto.B_Z_VALID] = lp.z_valid
        b[auto.B_V_XY_VALID] = lp.v_xy_valid
        b[auto.B_V_Z_VALID] = lp.v_z_valid
        b[auto.B_HEADING_GOOD] = lp.heading_good_for_control
        b[auto.B_DIST_BOTTOM_VALID] = lp.dist_bottom_valid
        b[auto.B_XY_GLOBAL] = lp.xy_global
        b[auto.B_Z_GLOBAL] = lp.z_global
        f[auto.F_X] = lp.x
        f[auto.F_X + 1] = lp.y
        f[auto.F_X + 2] = lp.z
        f[auto.F_VX] = lp.vx
        f[auto.F_VX + 1] = lp.vy
        f[auto.F_VX + 2] = lp.vz
        f[auto.F_AX] = lp.ax
        f[auto.F_AX + 1] = lp.ay
        f[auto.F_AX + 2] = lp.az
        f[auto.F_HEADING] = lp.heading
        f[auto.F_DELTA_XY] = lp.delta_xy[0]
        f[auto.F_DELTA_XY + 1] = lp.delta_xy[1]
        f[auto.F_DELTA_Z] = lp.delta_z
        f[auto.F_DELTA_VXY] = lp.delta_vxy[0]
        f[auto.F_DELTA_VXY + 1] = lp.delta_vxy[1]
        f[auto.F_DELTA_VZ] = lp.delta_vz
        f[auto.F_DELTA_HEADING] = lp.delta_heading
        f[auto.F_DELTA_DIST_BOTTOM] = lp.delta_dist_bottom
        f[auto.F_DIST_BOTTOM] = lp.dist_bottom
        f[auto.F_REF_ALT] = lp.ref_alt
        f[manual.F_UNAIDED] = lp.unaided_heading
        f[manual.F_HAGL_MIN] = lp.hagl_min
        f[manual.F_HAGL_MAX_Z] = lp.hagl_max_z
        f[manual.F_HAGL_MAX_XY] = lp.hagl_max_xy
        f[manual.F_VXY_MAX] = lp.vxy_max
        d[auto.D_REF_LAT] = lp.ref_lat
        d[auto.D_REF_LON] = lp.ref_lon
        f[auto.F_HOME] = home.x
        f[auto.F_HOME + 1] = home.y
        f[auto.F_HOME + 2] = home.z
        b[auto.B_HOME_VALID_ALT] = home.valid_alt
        b[auto.B_HOME_VALID_LPOS] = home.valid_lpos
        let sps = [triplet.previous, triplet.current, triplet.next]
        for k in 0..3 {
            let sp = sps[k]
            let o = auto.F_SP + k * auto.SP_F_SIZE
            f[o + auto.SP_ALT] = sp.alt
            f[o + auto.SP_YAW] = sp.yaw
            f[o + auto.SP_ACCEPT] = sp.acceptance_radius
            f[o + auto.SP_CRUISE] = sp.cruising_speed
            d[auto.D_SP_LAT + 2 * k] = sp.lat
            d[auto.D_SP_LON + 2 * k] = sp.lon
            iv[auto.I_SP_TYPE + k] = sp.type_
            b[auto.B_SP_VALID + k] = sp.valid
        }
        iv[auto.I_CUR_TIMESTAMP] = triplet.current.timestamp
        auto.manager_step(f, d, iv, b)
        let sp = TrajectorySetpoint()
        sp.timestamp = now_us
        for k in 0..3 {
            sp.position[k] = f[auto.O_POSITION + k]
            sp.velocity[k] = f[auto.O_VELOCITY + k]
            sp.acceleration[k] = f[auto.O_ACCELERATION + k]
            sp.jerk[k] = f[auto.O_JERK + k]
        }
        sp.yaw = f[auto.O_YAW]
        sp.yawspeed = f[auto.O_YAWSPEED]
        let con = VehicleConstraints()
        con.timestamp = now_us
        con.speed_up = f[auto.O_SPEED_UP]
        con.speed_down = f[auto.O_SPEED_DOWN]
        con.want_takeoff = b[auto.B_WANT_TAKEOFF_OUT]
        return (sp, con)
    }

    #: The running task: `auto.TASK_NONE`, `auto.TASK_AUTO` or `auto.TASK_DESCEND`.
    pub fn task(self) -> int { return self.iv[auto.I_TASK] }

    #: The task's `landing_gear` request of the last cycle (`auto.GEAR_UP`, `GEAR_DOWN`, `GEAR_KEEP`).
    pub fn landing_gear(self) -> int { return self.iv[auto.I_GEAR_OUT] }
}
