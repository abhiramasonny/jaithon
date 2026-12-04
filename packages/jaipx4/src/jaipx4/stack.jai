#: The JaiPX4 flight stack in lockstep: one `step` per simulator sensor frame runs PX4's modules in the order the
#: SITL work queues run them: the rate loop and allocation on the gyro, then the sensors path and EKF2, on each new
#: local position the land detector, hover thrust estimator, FlightModeManager (50 Hz), navigator (20 Hz) and
#: position control, the attitude controller on each attitude, and the commander every 10 ms.
import std.math as math
from std.time import monotonic_ns
import .ieee as ie
from .paramstore import ParamStore
from .sensors import SensorFrontEnd
from .ekf2 import Ekf2
import .ekf as ekf
from .controllers import PositionControlModule, AttitudeControlModule, RateControlModule
from .land_detector import MulticopterLandDetector
from .hover_thrust import MulticopterHoverThrustEstimator
from .commander import Commander, CommanderInputs, CommandAck
from .battery import BatterySimulator
from .navigator import Navigator
from .manual_control import ManualControl, ManualControlSetpoint
from .trajectory import AutoTrajectory
import .auto as auto
from .failure_injection import Config, FailureInjectionManager, FailureInjectionTopic, VEHICLE_CMD_INJECT_FAILURE
from .topics import TrajectorySetpoint, VehicleConstraints, VehicleControlMode, VehicleLandDetected, HoverThrustEstimate, VehicleAttitudeSetpoint, VehicleCommand, PositionSetpointTriplet, MissionResult, MissionItem, NAV_OFFBOARD

const ONE_G: float = 9.80665

#: uORB SubscriptionInterval::copy: the last update advances by the interval, kept within one interval of now.
fn _interval_advance(last: int, interval: int, now: int) -> int {
    if now <= interval { return now }
    let next = last + interval
    if next < now - interval { return now - interval }
    if next > now { return now }
    return next
}

fn _param_dict(p: ParamStore) -> dict[str, float] {
    let out: dict[str, float] = {}
    for i in 0..p.count() { out[p.names[i]] = p.values[i] }
    return out
}

#: Every module and topic of one vehicle.
pub class FlightStack {
    pub var params: ParamStore
    pub var sensors: SensorFrontEnd
    pub var ekf2: Ekf2
    pub var pos: PositionControlModule
    pub var att: AttitudeControlModule
    pub var rate: RateControlModule
    pub var land_detector: MulticopterLandDetector
    pub var hte_module: MulticopterHoverThrustEstimator
    pub var commander: Commander
    pub var battery_sim: BatterySimulator
    pub var navigator: Navigator
    pub var manual: ManualControl
    pub var flight_task: AutoTrajectory
    pub var land: VehicleLandDetected
    pub var hte: HoverThrustEstimate
    pub var trajectory: TrajectorySetpoint
    pub var constraints: VehicleConstraints
    pub var att_sp: VehicleAttitudeSetpoint
    pub var triplet: PositionSetpointTriplet
    pub var mission_result: MissionResult
    #: The `failure_injection` topic and its manager (null unless SYS_FAILURE_EN was set at start).
    pub var failure_topic: FailureInjectionTopic
    pub var failure_manager: FailureInjectionManager?
    pub var now: int
    pub var motors: list[float]
    pub var thrust_sp: list[float]
    pub var commands: list[VehicleCommand]
    pub var command_log: list[VehicleCommand]
    pub var acks: list[CommandAck]
    pub var messages: list[tuple[int, str]]
    pub var offboard_time: int
    pub var offboard_flags: list[bool]
    pub var gcs_heartbeat_time: int
    pub var lpos_updated: bool
    pub var status_published: bool
    #: The module running now (for error reports).
    pub var stage: str
    var cinp: CommanderInputs
    var trajectory_new: bool
    var hte_new: bool
    var next_commander: int
    var last_fmm: int
    var last_nav: int
    var nav_mission_seen: int
    #: When set, wall nanoseconds per stage of `estimate_and_control` accumulate in `profile_ns`.
    pub var profile: bool
    pub var profile_ns: dict[str, int]
    var stage_t: int
    var nav_commands: list[VehicleCommand]
    var manual_gen: int
    var manual_sticks: list[float]
    var acro_gen: int
    var acro_sp: list[float]
    var tko_gen: int
    var tko_state: int
    var tko_tilt: float
    var hte_att_new: bool
    var pversion: int

    pub fn init(self, params: ParamStore) {
        self.params = params
        self.pversion = params.version
        let pd = _param_dict(params)
        self.sensors = SensorFrontEnd(
            params.get("SENS_BARO_RATE"),
            params.get("SENS_MAG_RATE"),
            params.get_int("SENS_GNSS0_DELAY"),
            params
        )
        self.sensors.qnh_pa = params.get("SENS_BARO_QNH") * 100.0
        self.failure_topic = FailureInjectionTopic()
        self.failure_manager = if params.get_int("SYS_FAILURE_EN") == 1 {
            FailureInjectionManager(params, self.failure_topic)
        } else {
            null
        }
        self.sensors.attach_failure_injection(self.failure_topic, params)
        self.ekf2 = Ekf2(params)
        self.pos = PositionControlModule(params)
        self.att = AttitudeControlModule(params)
        self.rate = RateControlModule(params)
        self.land_detector = MulticopterLandDetector(pd)
        self.hte_module = MulticopterHoverThrustEstimator(pd)
        self.commander = Commander(params)
        self.battery_sim = BatterySimulator(params)
        self.commander.failure_config = Config(self.failure_topic)
        self.navigator = Navigator(params)
        self.manual = ManualControl(params)
        self.flight_task = AutoTrajectory(pd)
        self.land = VehicleLandDetected()
        self.hte = HoverThrustEstimate()
        self.trajectory = TrajectorySetpoint()
        self.constraints = VehicleConstraints()
        self.att_sp = VehicleAttitudeSetpoint()
        self.triplet = PositionSetpointTriplet()
        self.mission_result = MissionResult()
        self.now = 0
        self.motors = [0.0, 0.0, 0.0, 0.0]
        self.thrust_sp = [0.0, 0.0, 0.0]
        self.commands = []
        self.command_log = []
        self.acks = []
        self.messages = []
        self.offboard_time = 0
        self.offboard_flags = [false, false, false, false, false]
        self.gcs_heartbeat_time = 0
        self.lpos_updated = false
        self.status_published = false
        self.stage = ""
        self.cinp = CommanderInputs()
        self.trajectory_new = false
        self.hte_new = false
        self.next_commander = 0
        self.last_fmm = -1000000
        self.last_nav = -1000000
        self.nav_mission_seen = -1
        self.profile = false
        self.profile_ns = {}
        self.stage_t = 0
        self.nav_commands = []
        self.manual_gen = 0
        self.manual_sticks = [0.0, 0.0, 0.0, 0.0]
        self.acro_gen = 0
        self.acro_sp = [0.0, 0.0, 0.0, 0.0]
        self.tko_gen = 0
        self.tko_state = 0
        self.tko_tilt = 0.0
        self.hte_att_new = false
    }

    #: True when armed.
    pub fn armed(self) -> bool { return self.commander.armed() }

    #: Queue a vehicle command (from MAVLink or a module) for the commander and the navigator; the failure injection
    #: manager handles MAV_CMD_INJECT_FAILURE at once (its own work item in PX4).
    pub fn command(self, cmd: VehicleCommand) -> void {
        cmd.timestamp = self.now
        self.commands.push(cmd)
        self.nav_commands.push(cmd)
        self.command_log.push(cmd)
        let fm = self.failure_manager
        if fm is not null and cmd.command == VEHICLE_CMD_INJECT_FAILURE {
            fm.run(self.now, [cmd])
            for (c, r) in fm.acks { self.acks.push(CommandAck(c, r, 0, 0)) }
            for m in fm.messages { self.messages.push(m) }
            fm.acks = []
            fm.messages = []
        }
    }

    #: An offboard trajectory setpoint with its control flags (position, velocity, acceleration, attitude, rates).
    pub fn offboard_setpoint(self, sp: TrajectorySetpoint, flags: list[bool]) -> void {
        self.offboard_time = self.now
        self.offboard_flags = flags
        if self.commander.status.nav_state == NAV_OFFBOARD {
            sp.timestamp = self.now
            self.trajectory = sp
            self.trajectory_new = true
        }
    }

    #: A ground station heartbeat at `now`.
    pub fn gcs_heartbeat(self, now: int) -> void { self.gcs_heartbeat_time = now }

    #: A `manual_control_input` sample (MAVLink MANUAL_CONTROL on link `instance`); manual_control runs at once when
    #: it is the chosen input, otherwise on its next 200 ms timeout run.
    pub fn manual_control_input(self, m: ManualControlSetpoint, instance: int) -> void {
        if self.manual.input(instance, m) { self._manual_control(self.now) }
    }

    fn _manual_control(self, now: int) -> void {
        let mc = self.manual
        mc.armed = self.armed()
        mc.process(now)
        for a in mc.take_actions() { self.cinp.actions.push(a) }
        if mc.generation == self.manual_gen { return }
        self.manual_gen = mc.generation
        let s = mc.setpoint
        self.cinp.manual = s
        self.cinp.manual_updated = true
        self.manual_sticks = [s.roll, s.pitch, s.yaw, s.throttle]
        self.flight_task.set_manual_control(
            s.timestamp,
            s.roll,
            s.pitch,
            s.yaw,
            s.throttle,
            s.valid,
            mc.generation
        )
    }

    #: The rate loop on each new `vehicle_angular_velocity` sample: rate control and allocation.
    pub fn rate_loop(self) -> void {
        let s = self.sensors
        let landed = self.land.maybe_landed or self.land.landed
        let mode = self.commander.control_mode
        var rsp = self.att.rates_sp
        self.thrust_sp = if mode.flag_control_rates_enabled {
            self.att.thrust_body
        } else {
            [0.0, 0.0, 0.0]
        }
        if mode.flag_control_manual_enabled and not mode.flag_control_attitude_enabled {
            if s.rates_new and self.acro_gen != self.manual_gen {
                self.acro_gen = self.manual_gen
                self.acro_sp = self.att.acro(self.manual_sticks)
            }
            rsp = [self.acro_sp[0], self.acro_sp[1], self.acro_sp[2]]
            self.thrust_sp = [0.0, 0.0, self.acro_sp[3]]
        }
        if s.rates_new {
            self.rate.run_filtered(
                s.rates_ts,
                s.rates,
                s.rates_derivative,
                rsp,
                self.thrust_sp,
                self.armed(),
                landed
            )
        }
        self.motors = if self.armed() and not self.commander.kill {
            self.rate.motors.copy()
        } else {
            [0.0, 0.0, 0.0, 0.0]
        }
    }

    fn _land_and_hte(self) -> void {
        let l = self.ekf2.lpos
        let t = l.timestamp
        let ld = self.land_detector
        ld.vehicle_local_position(
            t,
            l.timestamp_sample,
            l.vx,
            l.vy,
            l.vz,
            l.z_deriv,
            l.evh,
            l.dist_bottom,
            0,
            l.z_valid,
            l.v_xy_valid,
            l.v_z_valid,
            l.dist_bottom_valid,
            l.dead_reckoning
        )
        ld.vehicle_angular_velocity(self.sensors.rates_ts, self.sensors.rates)
        ld.vehicle_acceleration(self.sensors.accel_filtered_ts, self.sensors.accel_filtered)
        ld.vehicle_thrust_setpoint(self.thrust_sp)
        ld.actuator_armed(self.armed())
        ld.vehicle_control_mode(self.commander.control_mode.flag_control_climb_rate_enabled)
        ld.trajectory_setpoint(self.trajectory.velocity)
        ld.takeoff_status(self.pos.takeoff.state())
        if self.hte.timestamp != 0 {
            ld.hover_thrust_estimate(self.hte.timestamp, self.hte.hover_thrust, self.hte.valid)
        }
        if ld.update(self.now) {
            let o = self.land
            o.timestamp = self.now
            o.freefall = ld.freefall
            o.ground_contact = ld.ground_contact
            o.maybe_landed = ld.maybe_landed
            o.landed = ld.landed
            o.in_ground_effect = ld.in_ground_effect
            o.in_descend = ld.in_descend
            o.has_low_throttle = ld.has_low_throttle
            o.vertical_movement = ld.vertical_movement
            o.horizontal_movement = ld.horizontal_movement
            o.rotational_movement = ld.rotational_movement
            o.close_to_ground_or_skipped_check = ld.close_to_ground_or_skipped_check
            o.at_rest = ld.at_rest
        }
        let h = self.hte_module
        h.vehicle_local_position(t, l.vx, l.vy, l.vz, l.az, l.dist_bottom)
        h.vehicle_land_detected(self.land.landed)
        h.vehicle_status(self.commander.status.arming_state)
        h.vehicle_thrust_setpoint(self.sensors.gyro_fifo_ts, self.thrust_sp)
        h.control_allocator_status([0.0, 0.0, 0.0])
        h.vehicle_attitude(self.ekf2.att.timestamp, self.ekf2.att.q)
        let _u = h.update(self.now)
        if h.published {
            let o = self.hte
            o.timestamp = h.timestamp
            o.timestamp_sample = h.timestamp_sample
            o.hover_thrust = h.hover_thrust
            o.hover_thrust_var = h.hover_thrust_var
            o.accel_innov = h.accel_innov
            o.accel_innov_var = h.accel_innov_var
            o.accel_innov_test_ratio = h.accel_innov_test_ratio
            o.accel_noise_var = h.accel_noise_var
            o.valid = h.valid
            self.hte_new = true
            self.hte_att_new = true
        }
    }

    fn _navigator(self) -> void {
        let n = self.navigator
        n.takeoff_state = self.pos.takeoff.state()
        let cmds = self.nav_commands
        self.nav_commands = []
        self.nav_mission_seen = n.mission_generation
        let _t = n.run(
            self.now,
            self.commander.status,
            self.ekf2.gpos,
            self.ekf2.lpos,
            self.commander.home,
            self.land,
            cmds
        )
        self.triplet = n.triplet
        self.mission_result = n.mission_result
        for c in n.commands_out {
            c.timestamp = self.now
            self.commands.push(c)
            self.command_log.push(c)
        }
        for a in n.acks {
            self.acks.push(CommandAck(a.command, a.result, a.target_system, a.target_component))
        }
        for m in n.messages { self.messages.push(m) }
    }

    fn _flight_task(self) -> void {
        let nav = self.commander.status.nav_state
        let tr: any = self.triplet
        let lp: any = self.ekf2.lpos
        let home: any = self.commander.home
        let (sp, con) = self.flight_task.update(
            self.now,
            nav,
            tr,
            lp,
            home,
            self.pos.takeoff.state()
        )
        if self.flight_task.task() == auto.TASK_NONE { return }
        let out = TrajectorySetpoint()
        out.timestamp = sp.timestamp
        out.position = sp.position
        out.velocity = sp.velocity
        out.acceleration = sp.acceleration
        out.jerk = sp.jerk
        out.yaw = sp.yaw
        out.yawspeed = sp.yawspeed
        self.trajectory = out
        self.trajectory_new = true
        let c = VehicleConstraints()
        c.timestamp = con.timestamp
        c.speed_up = con.speed_up
        c.speed_down = con.speed_down
        c.want_takeoff = con.want_takeoff
        self.constraints = c
    }

    fn _takeoff_status(self) -> void {
        let state = self.pos.takeoff.state()
        let tilt = self.pos.tilt_limit
        if state != self.tko_state or abs(tilt - self.tko_tilt) > 1.1920928955078125e-07 {
            self.tko_state = state
            self.tko_tilt = tilt
            self.tko_gen += 1
            self.flight_task.set_takeoff_status(self.tko_gen, tilt)
        }
    }

    fn _commander(self) -> void {
        let ci = self.cinp
        let e = self.ekf2
        ci.lpos = e.lpos
        ci.gpos = e.gpos
        ci.att = e.att
        ci.rates_time = self.sensors.gyro_fifo_ts
        ci.land = self.land
        ci.mission = self.mission_result
        let s = self.sensors
        if s.gps_ts > 0 {
            ci.gnss_time = s.gps_ts
            ci.gnss_lat = s.gps_lat
            ci.gnss_lon = s.gps_lon
            ci.gnss_alt = s.gps_alt
            ci.gnss_eph = s.gps_eph
            ci.gnss_epv = s.gps_epv
            ci.gnss_sacc = s.gps_sacc
            ci.gnss_fix = s.gps_fix
        }
        ci.ekf_tilt_align = e.cs(0)
        ci.ekf_yaw_align = e.cs(1)
        ci.gcs_heartbeat_time = self.gcs_heartbeat_time
        ci.offboard_time = self.offboard_time
        ci.offboard = self.offboard_flags
        let gf = self.navigator.geofence_result
        ci.geofence_breached = gf.geofence_max_dist_triggered or
            gf.geofence_max_alt_triggered or
            gf.geofence_custom_fence_triggered
        ci.gf_max_dist = gf.geofence_max_dist_triggered
        ci.gf_max_alt = gf.geofence_max_alt_triggered
        ci.gf_custom = gf.geofence_custom_fence_triggered
        ci.mission_failure = self.mission_result.failure
        self._health_inputs()
        let cmds = self.commands
        self.commands = []
        self.status_published = self.commander.run(self.now, ci, cmds)
        ci.manual_updated = false
        ci.actions = []
        self.flight_task.set_failsafe_flags(
            self.commander.flags.timestamp,
            self.commander.flags.manual_control_signal_lost
        )
        if self.status_published {
            let st = self.commander.status
            self.att.vehicle_status(self.armed(), st.armed_time, self.now)
        }
        for a in self.commander.take_acks() { self.acks.push(a) }
        for m in self.commander.take_messages() { self.messages.push(m) }
        self.sensors.set_vehicle_state(self.armed(), not self.land.landed, self.land.at_rest)
    }

    fn _health_inputs(self) -> void {
        let s = self.sensors
        let e = self.ekf2
        let h = self.cinp.health
        h.accel_device_id = s.accel_device_id
        h.accel_timestamp = s.accel_timestamp
        h.gyro_device_id = s.gyro_device_id
        h.gyro_timestamp = s.gyro_timestamp
        h.mag_device_id = s.mag_device_id
        h.mag_timestamp = s.mag_timestamp
        h.baro_device_id = s.baro_device_id
        h.baro_timestamp = s.baro_timestamp
        h.imu_status_time = s.accel_timestamp
        h.accel_inconsistency = s.accel_inconsistency
        h.gyro_inconsistency = s.gyro_inconsistency
        h.mag_preflight_time = s.mag_timestamp
        h.mag_inconsistency_angle = s.mag_inconsistency_angle
        h.est_time = e.status_time
        h.est_accel_id = s.accel_device_id
        h.est_gyro_id = s.gyro_device_id
        h.est_mag_id = s.mag_device_id
        h.est_baro_id = s.baro_device_id
        let st = e.status
        h.ratio_hdg = st[ekf.ST_HDG]
        h.ratio_vel_xy = st[ekf.ST_VEL_XY]
        h.ratio_vel_z = st[ekf.ST_VEL_Z]
        h.ratio_pos_xy = st[ekf.ST_POS_XY]
        h.ratio_hgt = st[ekf.ST_HGT]
        h.mag_field_disturbed = e.cs(16)
        h.cs_gnss_pos = e.cs(2)
        h.cs_mag_fault = e.cs(18)
        h.cs_gnss_yaw_fault = e.cs(27)
        h.cs_yaw_align = e.cs(1)
        h.cs_inertial_dr = e.cs(29)
        h.cs_wind_dr = e.cs(30)
        h.gnss_failed_checks = s.gps_strict_fail
        h.bias_time = e.status_time
        for k in 0..3 {
            h.gyro_bias[k] = e.gyro_bias[k]
            h.accel_bias[k] = e.accel_bias[k]
            h.gyro_bias_var[k] = st[ekf.ST_GB_VAR + k]
            h.accel_bias_var[k] = st[ekf.ST_AB_VAR + k]
        }
        h.esc_count = 4
        h.manual_control_valid = self.manual.setpoint.valid
        h.manual_control_time = self.manual.setpoint.timestamp
        self.cinp.att_sp = self.att_sp
        let fd = self.cinp.fd
        fd.lpos_sp_z = self.pos.local_pos_sp[2]
        fd.lpos_sp_vz = self.pos.local_pos_sp[5]
        fd.lpos_sp_time = self.att_sp.timestamp
    }

    #: Everything downstream of the gyro for this sensor frame at `now`.
    pub fn estimate_and_control(self, now: int) -> void {
        self._stage("glue")
        self.now = now
        if now >= self.manual.next_run {
            self._stage("manual_control")
            self._manual_control(now)
            self._stage("glue")
        }
        self.lpos_updated = false
        let s = self.sensors
        if s.imu_new {
            let e = self.ekf2
            e.system_flags(
                s.imu_ts,
                self.armed(),
                not self.land.landed,
                self.land.at_rest,
                self.land.in_ground_effect
            )
            self._stage("ekf2")
            if e.run(s) {
                self.lpos_updated = true
                self._stage("land_detector_hte")
                self._land_and_hte()
                if now - self.last_nav >= 50000 {
                    self.last_nav = _interval_advance(self.last_nav, 50000, now)
                    self._stage("navigator")
                    self._navigator()
                }
                if now - self.last_fmm >= 20000 {
                    self.last_fmm = _interval_advance(self.last_fmm, 20000, now)
                    self._stage("flight_task")
                    self._flight_task()
                }
                let hte: HoverThrustEstimate? = if self.hte_new { self.hte } else { null }
                let sp: TrajectorySetpoint? = if self.trajectory_new {
                    self.trajectory
                } else {
                    null
                }
                self.hte_new = false
                self.trajectory_new = false
                self._stage("mc_pos_control")
                self.pos.run(
                    e.lpos,
                    self.commander.control_mode,
                    self.land,
                    hte,
                    sp,
                    self.constraints
                )
                if self.pos.published {
                    self.att_sp = self.pos.att_sp
                    let v = self.pos.local_pos_sp
                    self.flight_task.set_lpos_setpoint(now, v[3], v[4], v[5])
                }
                self._takeoff_status()
            }
            self._stage("mc_att_control")
            if self.hte_att_new {
                self.hte_att_new = false
                self.att.hover_thrust_estimate(self.hte.hover_thrust, self.hte.valid)
            }
            self.att.run(
                now,
                e.att,
                self.commander.control_mode,
                self.att_sp,
                self.manual_sticks,
                self.land.landed,
                e.lpos.unaided_heading
            )
            let g = self.att.generated
            if g is not null { self.att_sp = g }
        }
        if self.battery_sim.due(now) {
            self._stage("battery_simulator")
            self.battery_sim.run(now, self.armed())
            let b = self.battery_sim.status()
            if b is not null {
                self.commander.set_battery(
                    b.timestamp,
                    b.voltage_v,
                    b.remaining,
                    b.connected,
                    b.warning,
                    b.faults,
                    b.time_remaining_s
                )
            }
        }
        if now >= self.next_commander {
            self.next_commander = now + 10000
            self._stage("commander")
            self._commander()
            if self.status_published and self.ekf2.lpos.timestamp > 0 {
                self.last_nav = _interval_advance(self.last_nav, 50000, now)
                self._stage("navigator")
                self._navigator()
            }
        }
        var wakes = 0
        while self.navigator.mission_generation != self.nav_mission_seen and
            self.ekf2.lpos.timestamp > 0 and
            wakes < 8 {
            wakes += 1
            self.last_nav = _interval_advance(self.last_nav, 50000, now)
            self._stage("navigator")
            self._navigator()
        }
        self._stage("")
    }

    #: Enter stage `name` (for error reports); with `profile` the time since the last switch goes to the old stage.
    fn _stage(self, name: str) -> void {
        if self.profile {
            let t = monotonic_ns()
            if self.stage != "" {
                self.profile_ns[self.stage] = (self.profile_ns.get(self.stage) ?? 0) + t -
                    self.stage_t
            }
            self.stage_t = t
        }
        self.stage = name
    }

    #: Messages (severity, text) queued for MAVLink since the last call, cleared.
    pub fn take_messages(self) -> list[tuple[int, str]] {
        let m = self.messages
        self.messages = []
        return m
    }

    #: Command acknowledgements queued since the last call, cleared.
    pub fn take_acks(self) -> list[CommandAck] {
        let a = self.acks
        self.acks = []
        return a
    }
}
