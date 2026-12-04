#: PX4's logger for the JaiPX4 flight stack: a `.ulg` with PX4's topic and field names (pyulog, Flight Review and
#: jaiZebo's compare tool read it), every parameter, and logged messages; topics are written when they change.
from .ulog import ULogWriter
from .stack import FlightStack
from .topics import PositionSetpoint, VehicleCommand
from .failsafe import FailsafeFlags
from .ulog_formats import FORMATS

fn _sp(p: PositionSetpoint) -> dict[str, any] {
    return {
        "timestamp": p.timestamp,
        "lat": p.lat,
        "lon": p.lon,
        "vx": p.vx,
        "vy": p.vy,
        "vz": p.vz,
        "alt": p.alt,
        "yaw": p.yaw,
        "loiter_radius": p.loiter_radius,
        "acceptance_radius": p.acceptance_radius,
        "alt_acceptance_radius": p.alt_acceptance_radius,
        "cruising_speed": p.cruising_speed,
        "cruising_throttle": p.cruising_throttle,
        "valid": p.valid,
        "type": p.type_,
    }
}

fn _failsafe_fields(f: FailsafeFlags) -> dict[str, any] {
    let out: dict[str, any] = {"timestamp": f.timestamp, "battery_warning": f.battery_warning}
    let masks = f.masks()
    let bits = f.bool_bits()
    var mi = 0
    var bi = 0
    for field in FORMATS["failsafe_flags"] {
        let parts = field.split(" ")
        let name = parts[1]
        if parts[0] == "uint32_t" {
            out[name] = masks[mi]
            mi += 1
        } elif parts[0] == "bool" {
            out[name] = bits >> bi & 1 == 1
            bi += 1
        }
    }
    return out
}

#: The log of one flight.
pub class FlightLog {
    pub var path: str
    var w: ULogWriter
    var ids: dict[str, int]
    var last: dict[str, int]
    var commands_logged: int

    pub fn init(self, path: str, stack: FlightStack, start_us: int) {
        self.path = path
        self.w = ULogWriter(path, start_us)
        let w = self.w
        w.info("sys_name", "JaiPX4")
        w.info("ver_hw", "PX4_SITL")
        w.info("ver_sw", "jaipx4")
        w.info("sys_os_name", "Darwin")
        w.info("sys_toolchain", "Jaithon")
        w.info("sys_mcu", "jaiZebo x500")
        let p = stack.params
        for i in 0..p.count() {
            w.param(p.names[i], if p.is_int[i] {
                int(p.values[i])
            } else {
                p.values[i]
            }, p.is_int[i])
        }
        self.ids = {}
        self.last = {}
        self.commands_logged = 0
    }

    fn _id(self, topic: str) -> int {
        let i = self.ids.get(topic)
        if i is not null { return i }
        let made = self.w.subscribe(topic, 0)
        self.ids[topic] = made
        return made
    }

    fn _put(self, topic: str, ts: int, interval: int, fields: dict[str, any]) -> void {
        let last = self.last.get(topic) ?? -1
        if ts == last or ts < last + interval { return }
        self.last[topic] = ts
        self.w.write_fields(self._id(topic), fields)
    }

    #: A logged message (`L`) at `ts` with PX4's level digit.
    pub fn message(self, severity: int, text: str, ts: int) -> void {
        self.w.log(severity, text, ts)
    }

    #: Log what changed in `s` this step, plus the simulator's ground truth `truth` (NED pos, vel, quaternion).
    pub fn step(self, s: FlightStack, truth: list[float]) -> void {
        let now = s.now
        let e = s.ekf2
        let l = e.lpos
        if s.lpos_updated {
            self._put(
                "vehicle_local_position",
                l.timestamp,
                0,
                {
                    "timestamp": l.timestamp,
                    "timestamp_sample": l.timestamp_sample,
                    "ref_timestamp": l.ref_timestamp,
                    "ref_lat": l.ref_lat,
                    "ref_lon": l.ref_lon,
                    "x": l.x,
                    "y": l.y,
                    "z": l.z,
                    "delta_xy": l.delta_xy,
                    "delta_z": l.delta_z,
                    "vx": l.vx,
                    "vy": l.vy,
                    "vz": l.vz,
                    "z_deriv": l.z_deriv,
                    "delta_vxy": l.delta_vxy,
                    "delta_vz": l.delta_vz,
                    "ax": l.ax,
                    "ay": l.ay,
                    "az": l.az,
                    "heading": l.heading,
                    "delta_heading": l.delta_heading,
                    "ref_alt": l.ref_alt,
                    "dist_bottom": l.dist_bottom,
                    "eph": l.eph,
                    "epv": l.epv,
                    "evh": l.evh,
                    "evv": l.evv,
                    "vxy_max": l.vxy_max,
                    "vz_max": l.vz_max,
                    "hagl_min": l.hagl_min,
                    "hagl_max_z": l.hagl_max_z,
                    "hagl_max_xy": l.hagl_max_xy,
                    "xy_valid": l.xy_valid,
                    "z_valid": l.z_valid,
                    "v_xy_valid": l.v_xy_valid,
                    "v_z_valid": l.v_z_valid,
                    "xy_reset_counter": l.xy_reset_counter,
                    "z_reset_counter": l.z_reset_counter,
                    "vxy_reset_counter": l.vxy_reset_counter,
                    "vz_reset_counter": l.vz_reset_counter,
                    "heading_reset_counter": l.heading_reset_counter,
                    "heading_good_for_control": l.heading_good_for_control,
                    "xy_global": l.xy_global,
                    "z_global": l.z_global,
                    "dead_reckoning": l.dead_reckoning,
                }
            )
            let g = e.gpos
            if g.timestamp == l.timestamp {
                self._put(
                    "vehicle_global_position",
                    g.timestamp,
                    0,
                    {
                        "timestamp": g.timestamp,
                        "timestamp_sample": g.timestamp_sample,
                        "lat": g.lat,
                        "lon": g.lon,
                        "alt": g.alt,
                        "alt_ellipsoid": g.alt_ellipsoid,
                        "delta_alt": g.delta_alt,
                        "eph": g.eph,
                        "epv": g.epv,
                        "lat_lon_valid": g.lat_lon_valid,
                        "alt_valid": g.alt_valid,
                        "lat_lon_reset_counter": g.lat_lon_reset_counter,
                        "alt_reset_counter": g.alt_reset_counter,
                        "dead_reckoning": g.dead_reckoning,
                    }
                )
            }
            self._put(
                "vehicle_local_position_groundtruth",
                now,
                20000,
                {
                    "timestamp": now,
                    "timestamp_sample": now,
                    "x": truth[0],
                    "y": truth[1],
                    "z": truth[2],
                    "vx": truth[3],
                    "vy": truth[4],
                    "vz": truth[5],
                    "xy_valid": true,
                    "z_valid": true,
                    "v_xy_valid": true,
                    "v_z_valid": true,
                }
            )
        }
        let a = e.att
        self._put(
            "vehicle_attitude",
            a.timestamp,
            10000,
            {
                "timestamp": a.timestamp,
                "timestamp_sample": a.timestamp_sample,
                "q": a.q,
                "delta_q_reset": a.delta_q_reset,
                "quat_reset_counter": a.quat_reset_counter,
            }
        )
        self._put(
            "vehicle_attitude_groundtruth",
            now,
            10000,
            {
                "timestamp": now,
                "timestamp_sample": now,
                "q": [truth[6], truth[7], truth[8], truth[9]],
            }
        )
        let sn = s.sensors
        if sn.imu_new {
            self._put(
                "sensor_combined",
                sn.imu_ts,
                20000,
                {
                    "timestamp": sn.imu_ts,
                    "gyro_rad": sn.gyro_rad,
                    "gyro_integral_dt": sn.gyro_dt,
                    "accelerometer_m_s2": sn.accel,
                    "accelerometer_integral_dt": sn.accel_dt,
                }
            )
        }
        self._put(
            "actuator_motors",
            now,
            20000,
            {
                "timestamp": now,
                "timestamp_sample": sn.gyro_fifo_ts,
                "control": [
                    s.motors[0],
                    s.motors[1],
                    s.motors[2],
                    s.motors[3],
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
            }
        )
        let r = s.rate
        self._put(
            "vehicle_angular_velocity",
            sn.gyro_fifo_ts,
            10000,
            {"timestamp": sn.gyro_fifo_ts, "timestamp_sample": sn.gyro_fifo_ts, "xyz": r.rates()}
        )
        self._put(
            "vehicle_rates_setpoint",
            now,
            20000,
            {
                "timestamp": now,
                "roll": s.att.rates_sp[0],
                "pitch": s.att.rates_sp[1],
                "yaw": s.att.rates_sp[2],
                "thrust_body": s.thrust_sp,
            }
        )
        self._put(
            "vehicle_thrust_setpoint",
            now,
            20000,
            {"timestamp": now, "timestamp_sample": now, "xyz": s.thrust_sp}
        )
        self._put(
            "vehicle_torque_setpoint",
            now,
            20000,
            {"timestamp": now, "timestamp_sample": now, "xyz": r.torque}
        )
        let sp = s.att_sp
        self._put(
            "vehicle_attitude_setpoint",
            sp.timestamp,
            0,
            {
                "timestamp": sp.timestamp,
                "yaw_sp_move_rate": sp.yaw_sp_move_rate,
                "q_d": sp.q_d,
                "thrust_body": sp.thrust_body,
            }
        )
        let t = s.trajectory
        self._put(
            "trajectory_setpoint",
            t.timestamp,
            0,
            {
                "timestamp": t.timestamp,
                "position": t.position,
                "velocity": t.velocity,
                "acceleration": t.acceleration,
                "jerk": t.jerk,
                "yaw": t.yaw,
                "yawspeed": t.yawspeed,
            }
        )
        let c = s.constraints
        self._put(
            "vehicle_constraints",
            c.timestamp,
            0,
            {
                "timestamp": c.timestamp,
                "speed_up": c.speed_up,
                "speed_down": c.speed_down,
                "want_takeoff": c.want_takeoff,
            }
        )
        let h = s.hte
        self._put(
            "hover_thrust_estimate",
            h.timestamp,
            0,
            {
                "timestamp": h.timestamp,
                "timestamp_sample": h.timestamp_sample,
                "hover_thrust": h.hover_thrust,
                "hover_thrust_var": h.hover_thrust_var,
                "accel_innov": h.accel_innov,
                "accel_innov_var": h.accel_innov_var,
                "accel_innov_test_ratio": h.accel_innov_test_ratio,
                "accel_noise_var": h.accel_noise_var,
                "valid": h.valid,
            }
        )
        let ld = s.land
        self._put(
            "vehicle_land_detected",
            ld.timestamp,
            0,
            {
                "timestamp": ld.timestamp,
                "freefall": ld.freefall,
                "ground_contact": ld.ground_contact,
                "maybe_landed": ld.maybe_landed,
                "landed": ld.landed,
                "in_ground_effect": ld.in_ground_effect,
                "in_descend": ld.in_descend,
                "has_low_throttle": ld.has_low_throttle,
                "vertical_movement": ld.vertical_movement,
                "horizontal_movement": ld.horizontal_movement,
                "rotational_movement": ld.rotational_movement,
                "close_to_ground_or_skipped_check": ld.close_to_ground_or_skipped_check,
                "at_rest": ld.at_rest,
            }
        )
        let cm = s.commander
        let st = cm.status
        if cm.flags.timestamp > 0 {
            self._put("failsafe_flags", cm.flags.timestamp, 0, _failsafe_fields(cm.flags))
        }
        if s.status_published {
            self._put(
                "vehicle_status",
                st.timestamp,
                0,
                {
                    "timestamp": st.timestamp,
                    "armed_time": st.armed_time,
                    "takeoff_time": st.takeoff_time,
                    "nav_state_timestamp": st.nav_state_timestamp,
                    "system_id": st.system_id,
                    "arming_state": st.arming_state,
                    "latest_arming_reason": st.latest_arming_reason,
                    "latest_disarming_reason": st.latest_disarming_reason,
                    "nav_state_user_intention": st.nav_state_user_intention,
                    "nav_state": st.nav_state,
                    "nav_state_display": st.nav_state,
                    "vehicle_type": st.vehicle_type,
                    "failsafe": st.failsafe,
                    "failsafe_and_user_took_over": st.failsafe_and_user_took_over,
                    "gcs_connection_lost": st.gcs_connection_lost,
                    "gcs_connection_lost_counter": st.gcs_connection_lost_counter,
                    "system_type": st.system_type,
                    "component_id": st.component_id,
                    "safety_off": st.safety_off,
                    "pre_flight_checks_pass": st.pre_flight_checks_pass,
                }
            )
            let m = cm.control_mode
            self._put(
                "vehicle_control_mode",
                m.timestamp,
                0,
                {
                    "timestamp": m.timestamp,
                    "flag_armed": m.flag_armed,
                    "flag_multicopter_position_control_enabled": m.flag_multicopter_position_control_enabled,
                    "flag_control_manual_enabled": m.flag_control_manual_enabled,
                    "flag_control_auto_enabled": m.flag_control_auto_enabled,
                    "flag_control_offboard_enabled": m.flag_control_offboard_enabled,
                    "flag_control_position_enabled": m.flag_control_position_enabled,
                    "flag_control_velocity_enabled": m.flag_control_velocity_enabled,
                    "flag_control_altitude_enabled": m.flag_control_altitude_enabled,
                    "flag_control_climb_rate_enabled": m.flag_control_climb_rate_enabled,
                    "flag_control_attitude_enabled": m.flag_control_attitude_enabled,
                    "flag_control_rates_enabled": m.flag_control_rates_enabled,
                    "flag_control_allocation_enabled": m.flag_control_allocation_enabled,
                }
            )
            self._put(
                "actuator_armed",
                st.timestamp,
                0,
                {
                    "timestamp": st.timestamp,
                    "armed": st.armed(),
                    "ready_to_arm": st.pre_flight_checks_pass or st.armed(),
                }
            )
        }
        let bat = s.battery_sim.status()
        if bat is not null {
            self._put(
                "battery_status",
                bat.timestamp,
                200000,
                {
                    "timestamp": bat.timestamp,
                    "voltage_v": bat.voltage_v,
                    "current_a": bat.current_a,
                    "remaining": bat.remaining,
                    "scale": bat.scale,
                    "connected": bat.connected,
                    "cell_count": bat.cell_count,
                    "warning": bat.warning,
                    "faults": bat.faults,
                    "id": bat.id,
                }
            )
        }
        let hm = cm.home
        self._put(
            "home_position",
            hm.timestamp,
            0,
            {
                "timestamp": hm.timestamp,
                "lat": hm.lat,
                "lon": hm.lon,
                "alt": hm.alt,
                "x": hm.x,
                "y": hm.y,
                "z": hm.z,
                "yaw": hm.yaw,
                "update_count": hm.update_count,
                "valid_alt": hm.valid_alt,
                "valid_hpos": hm.valid_hpos,
                "valid_lpos": hm.valid_lpos,
                "manual_home": hm.manual_home,
            }
        )
        let tr = s.triplet
        self._put(
            "position_setpoint_triplet",
            tr.timestamp,
            0,
            {
                "timestamp": tr.timestamp,
                "previous": _sp(tr.previous),
                "current": _sp(tr.current),
                "next": _sp(tr.next),
            }
        )
        let mr = s.mission_result
        self._put(
            "mission_result",
            mr.timestamp,
            0,
            {
                "timestamp": mr.timestamp,
                "seq_reached": mr.seq_reached,
                "seq_current": mr.seq_current,
                "seq_total": mr.seq_total,
                "valid": mr.valid,
                "warning": mr.warning,
                "finished": mr.finished,
                "failure": mr.failure,
            }
        )
        self._put(
            "takeoff_status",
            now,
            100000,
            {
                "timestamp": now,
                "tilt_limit": s.pos.tilt_limit,
                "takeoff_state": s.pos.takeoff.state(),
            }
        )
        while self.commands_logged < s.command_log.len() {
            let cmd: VehicleCommand = s.command_log[self.commands_logged]
            self.commands_logged += 1
            self.w.write_fields(
                self._id("vehicle_command"),
                {
                    "timestamp": cmd.timestamp,
                    "param1": cmd.param1,
                    "param2": cmd.param2,
                    "param3": cmd.param3,
                    "param4": cmd.param4,
                    "param5": cmd.param5,
                    "param6": cmd.param6,
                    "param7": cmd.param7,
                    "command": cmd.command,
                    "target_system": cmd.target_system,
                    "target_component": cmd.target_component,
                    "source_system": cmd.source_system,
                    "source_component": cmd.source_component,
                    "confirmation": cmd.confirmation,
                    "from_external": cmd.from_external,
                }
            )
        }
    }

    #: Flush and close the file.
    pub fn close(self) -> void { self.w.close() }
}
