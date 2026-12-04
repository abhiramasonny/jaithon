#: JaiPX4 SITL on jaiZebo, no PX4 binary: each 4 ms step feeds the x500's sensor frames through the flight stack,
#: drives its motors with the stack's outputs, and serves MAVLink (GCS link on UDP 18570 to 14550, onboard link
#: 14580 to 14540) and the ULog, all in sim time. Runs as fast as it can, or paced to real time for QGroundControl.
import std.math as math
import std.os as os
from std.time import monotonic_ns, sleep_until_ns
from jaizebo.sim import Sim
import jaizebo.mavlink as zmav
import jaizebo.sensors as zsensors
import .hil_frames as hil
import .mavlink as mav
from .mavlink import Message
from .mavlink_link import MavlinkLink, Vehicle, MODE_NORMAL, MODE_ONBOARD, FIRMWARE_VERSION
from .paramstore import ParamStore
from .stack import FlightStack
from .flightlog import FlightLog
from .metadata import install
from std.datetime import datetime
from .commander import custom_mode
from .manual_control import from_mavlink
#: The parts of `Sitl.step` that `profile` times.
pub let PROFILE_PARTS: list[str] = [
    "sensors",
    "rate_loop",
    "estimate_and_control",
    "sim",
    "mavlink",
    "log",
]

from .topics import VehicleCommand, MissionItem, TrajectorySetpoint, NAV_AUTO_TAKEOFF, NAV_AUTO_LAND, NAV_DESCEND, NAV_AUTO_RTL

fn _euler(q: list[float]) -> list[float] {
    let w = q[0]
    let x = q[1]
    let y = q[2]
    let z = q[3]
    let roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    let sp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    let pitch = math.asin(sp)
    let yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return [roll, pitch, yaw]
}

fn _nz(x: float) -> float { return if x == x { x } else { 0.0 } }

#: The `Vehicle` the MAVLink links talk to: telemetry from the stack's topics, commands and missions into it.
pub class StackVehicle extends Vehicle {
    pub var stack: FlightStack
    pub var ping_seq: int
    #: Advertise MAV_PROTOCOL_CAPABILITY_FTP (set when the links serve files).
    pub var ftp: bool

    pub fn init(self, stack: FlightStack) {
        self.stack = stack
        self.ping_seq = 0
        self.ftp = false
    }

    pub fn now(self) -> int { return self.stack.now }

    pub fn params(self) -> ParamStore { return self.stack.params }

    pub fn command(self, cmd: VehicleCommand) -> void { self.stack.command(cmd) }

    pub fn gcs_heartbeat(self, now: int) -> void { self.stack.gcs_heartbeat(now) }

    pub fn mission_items(self, mission_type: int) -> list[MissionItem] {
        let n = self.stack.navigator
        if mission_type == 1 { return n.geofence_items() }
        if mission_type == 2 { return n.rally_points() }
        return n.mission_items()
    }

    pub fn store_mission(self, mission_type: int, items: list[MissionItem], current: int) -> int {
        let n = self.stack.navigator
        if mission_type == 1 { return n.set_geofence(items) }
        if mission_type == 2 { return n.set_rally_points(items) }
        let r = n.set_mission(items)
        if r == 0 and current >= 0 { let _c = n.set_current(current) }
        return r
    }

    pub fn set_mission_current(self, seq: int) -> bool {
        return self.stack.navigator.set_current(seq)
    }

    pub fn mission_seq_current(self) -> int { return self.stack.mission_result.seq_current }

    pub fn mission_seq_reached(self) -> int { return self.stack.mission_result.seq_reached }

    pub fn mission_finished(self) -> bool { return self.stack.mission_result.finished }

    pub fn mission_state(self) -> list[int] {
        let r = self.stack.mission_result
        let nav = self.stack.commander.status.nav_state
        if r.seq_total == 0 { return [1, 0] }
        if r.finished { return [5, 0] }
        if nav == 3 { return [3, 1] }
        if r.seq_current > 0 { return [4, 0] }
        return [2, 0]
    }

    pub fn manual_control(self, m: Message, instance: int) -> void {
        let s = self.stack
        let mc = from_mavlink(
            s.now,
            m.int_of("x"),
            m.int_of("y"),
            m.int_of("z"),
            m.int_of("r"),
            m.int_of("buttons"),
            instance,
            m.sysid,
            m.compid
        )
        s.manual_control_input(mc, instance)
    }

    pub fn offboard(self, m: Message) -> void {
        if m.name != "SET_POSITION_TARGET_LOCAL_NED" { return }
        if m.int_of("coordinate_frame") != 1 { return }
        let mask = m.int_of("type_mask")
        let nan = math.NAN
        let sp = TrajectorySetpoint()
        let ignore_pos = mask & 0x7 == 0x7
        let ignore_vel = mask & 0x38 == 0x38
        let ignore_acc = mask & 0x1C0 == 0x1C0
        if not ignore_pos { sp.position = [m.float_of("x"), m.float_of("y"), m.float_of("z")] }
        if not ignore_vel { sp.velocity = [m.float_of("vx"), m.float_of("vy"), m.float_of("vz")] }
        if not ignore_acc {
            sp.acceleration = [m.float_of("afx"), m.float_of("afy"), m.float_of("afz")]
        }
        sp.yaw = if mask & 0x400 == 0 { m.float_of("yaw") } else { nan }
        sp.yawspeed = if mask & 0x800 == 0 { m.float_of("yaw_rate") } else { nan }
        self.stack.offboard_setpoint(
            sp,
            [
                not ignore_pos,
                not ignore_vel and ignore_pos,
                not ignore_acc and ignore_pos and ignore_vel,
                false,
                false,
            ]
        )
    }

    fn _base_mode(self) -> int {
        let m = self.stack.commander.control_mode
        var base = 1
        if m.flag_control_manual_enabled { base = base | 64 }
        if m.flag_control_attitude_enabled { base = base | 16 }
        if m.flag_control_position_enabled { base = base | 8 }
        if m.flag_control_auto_enabled { base = base | 4 | 16 | 8 }
        if self.stack.armed() { base = base | 128 }
        return base
    }

    fn _landed_state(self) -> int {
        let s = self.stack
        if s.land.landed { return 1 }
        let nav = s.commander.status.nav_state
        if nav == NAV_AUTO_TAKEOFF { return 3 }
        if nav == NAV_AUTO_LAND or nav == NAV_DESCEND { return 4 }
        return 2
    }

    pub fn telemetry(self, name: str) -> dict[str, any]? {
        let s = self.stack
        let now = s.now
        let ms = now // 1000
        let e = s.ekf2
        let l = e.lpos
        let st = s.commander.status
        let home = s.commander.home
        if name == "HEARTBEAT" {
            let state = if st.failsafe { 5 } elif s.armed() { 4 } else { 3 }
            return {
                "custom_mode": custom_mode(st.nav_state),
                "type": s.params.get_int("MAV_TYPE"),
                "autopilot": 12,
                "base_mode": self._base_mode(),
                "system_status": state,
                "mavlink_version": 3,
            }
        }
        if name == "SYS_STATUS" {
            let sensors = 0x1 |
                0x2 |
                0x4 |
                0x8 |
                0x20 |
                0x400 |
                0x800 |
                0x1000 |
                0x8000 |
                0x200000 |
                0x2000000
            return {"onboard_control_sensors_present": sensors, "onboard_control_sensors_enabled": sensors, "onboard_control_sensors_health": if st.pre_flight_checks_pass or s.armed() {
                sensors
            } else {
                sensors & ~0x200000
            }, "load": 100, "voltage_battery": int(s.commander.battery_voltage * 1000.0), "current_battery": -1, "battery_remaining": int(s.commander.battery_remaining * 100.0)}
        }
        if name == "EXTENDED_SYS_STATE" {
            return {"vtol_state": 0, "landed_state": self._landed_state()}
        }
        if name == "ATTITUDE" or name == "ATTITUDE_QUATERNION" {
            if e.att.timestamp == 0 { return null }
            let r = s.rate.rates()
            if name == "ATTITUDE" {
                let eu = _euler(e.att.q)
                return {
                    "time_boot_ms": ms,
                    "roll": eu[0],
                    "pitch": eu[1],
                    "yaw": eu[2],
                    "rollspeed": r[0],
                    "pitchspeed": r[1],
                    "yawspeed": r[2],
                }
            }
            let q = e.att.q
            return {
                "time_boot_ms": ms,
                "q1": q[0],
                "q2": q[1],
                "q3": q[2],
                "q4": q[3],
                "rollspeed": r[0],
                "pitchspeed": r[1],
                "yawspeed": r[2],
            }
        }
        if name == "LOCAL_POSITION_NED" {
            if l.timestamp == 0 { return null }
            return {
                "time_boot_ms": ms,
                "x": l.x,
                "y": l.y,
                "z": l.z,
                "vx": l.vx,
                "vy": l.vy,
                "vz": l.vz,
            }
        }
        if name == "GLOBAL_POSITION_INT" {
            let g = e.gpos
            if g.timestamp == 0 { return null }
            let rel = if home.valid_alt { g.alt - home.alt } else { -l.z }
            var hdg = math.degrees(l.heading)
            if hdg < 0.0 { hdg += 360.0 }
            return {
                "time_boot_ms": ms,
                "lat": int(math.round(g.lat * 1e7)),
                "lon": int(math.round(g.lon * 1e7)),
                "alt": int(math.round(g.alt * 1000.0)),
                "relative_alt": int(math.round(rel * 1000.0)),
                "vx": int(math.round(l.vx * 100.0)),
                "vy": int(math.round(l.vy * 100.0)),
                "vz": int(math.round(l.vz * 100.0)),
                "hdg": int(math.round(hdg * 100.0)) % 36000,
            }
        }
        if name == "POSITION_TARGET_LOCAL_NED" {
            let p = s.pos.local_pos_sp
            return {
                "time_boot_ms": ms,
                "coordinate_frame": 1,
                "type_mask": 0,
                "x": _nz(p[0]),
                "y": _nz(p[1]),
                "z": _nz(p[2]),
                "vx": _nz(p[3]),
                "vy": _nz(p[4]),
                "vz": _nz(p[5]),
                "afx": _nz(p[6]),
                "afy": _nz(p[7]),
                "afz": _nz(p[8]),
                "yaw": _nz(s.trajectory.yaw),
                "yaw_rate": _nz(s.trajectory.yawspeed),
            }
        }
        if name == "ATTITUDE_TARGET" {
            let a = s.att_sp
            return {
                "time_boot_ms": ms,
                "q": a.q_d,
                "body_roll_rate": s.att.rates_sp[0],
                "body_pitch_rate": s.att.rates_sp[1],
                "body_yaw_rate": s.att.rates_sp[2],
                "thrust": -a.thrust_body[2],
                "type_mask": 0,
            }
        }
        if name == "SERVO_OUTPUT_RAW" {
            let m = s.motors
            return {
                "time_usec": now & 0xFFFFFFFF,
                "port": 0,
                "servo1_raw": int(1000.0 + 1000.0 * m[0]),
                "servo2_raw": int(1000.0 + 1000.0 * m[1]),
                "servo3_raw": int(1000.0 + 1000.0 * m[2]),
                "servo4_raw": int(1000.0 + 1000.0 * m[3]),
            }
        }
        if name == "GPS_RAW_INT" {
            let g = s.sensors
            if g.gps_ts == 0 { return null }
            let vel = math.sqrt(g.gps_vel[0] * g.gps_vel[0] + g.gps_vel[1] * g.gps_vel[1])
            var cog = math.degrees(math.atan2(g.gps_vel[1], g.gps_vel[0]))
            if cog < 0.0 { cog += 360.0 }
            return {
                "time_usec": g.gps_ts,
                "fix_type": g.gps_fix,
                "lat": int(math.round(g.gps_lat * 1e7)),
                "lon": int(math.round(g.gps_lon * 1e7)),
                "alt": int(math.round(g.gps_alt * 1000.0)),
                "eph": int(g.gps_eph * 100.0),
                "epv": int(g.gps_epv * 100.0),
                "vel": int(vel * 100.0),
                "cog": int(cog * 100.0),
                "satellites_visible": g.gps_nsats,
                "alt_ellipsoid": int(math.round(g.gps_alt * 1000.0)),
                "h_acc": int(g.gps_eph * 1000.0),
                "v_acc": int(g.gps_epv * 1000.0),
                "vel_acc": int(g.gps_sacc * 1000.0),
            }
        }
        if name == "VFR_HUD" {
            let g = e.gpos
            let speed = math.sqrt(l.vx * l.vx + l.vy * l.vy)
            var hdg = math.degrees(l.heading)
            if hdg < 0.0 { hdg += 360.0 }
            let thr = -s.thrust_sp[2]
            return {
                "airspeed": speed,
                "groundspeed": speed,
                "heading": int(hdg),
                "throttle": int(max(0.0, min(1.0, thr)) * 100.0),
                "alt": g.alt,
                "climb": -l.vz,
            }
        }
        if name == "ALTITUDE" {
            let g = e.gpos
            if g.timestamp == 0 { return null }
            let rel = if home.valid_alt { g.alt - home.alt } else { -l.z }
            return {
                "time_usec": now,
                "altitude_monotonic": s.sensors.baro_alt,
                "altitude_amsl": g.alt,
                "altitude_local": -l.z,
                "altitude_relative": rel,
                "altitude_terrain": math.NAN,
                "bottom_clearance": l.dist_bottom,
            }
        }
        if name == "HOME_POSITION" {
            if not home.valid_hpos { return null }
            let y = _nz(home.yaw)
            return {
                "latitude": int(math.round(home.lat * 1e7)),
                "longitude": int(math.round(home.lon * 1e7)),
                "altitude": int(math.round(home.alt * 1000.0)),
                "x": home.x,
                "y": home.y,
                "z": home.z,
                "q": [math.cos(y / 2.0), 0.0, 0.0, math.sin(y / 2.0)],
                "time_usec": home.timestamp,
            }
        }
        if name == "GPS_GLOBAL_ORIGIN" {
            if not l.xy_global { return null }
            return {
                "latitude": int(math.round(l.ref_lat * 1e7)),
                "longitude": int(math.round(l.ref_lon * 1e7)),
                "altitude": int(math.round(l.ref_alt * 1000.0)),
                "time_usec": l.ref_timestamp,
            }
        }
        if name == "BATTERY_STATUS" {
            let cell = int(s.commander.battery_voltage / 4.0 * 1000.0)
            return {
                "current_consumed": -1,
                "energy_consumed": -1,
                "temperature": 32767,
                "voltages": [cell, cell, cell, cell, 65535, 65535, 65535, 65535, 65535, 65535],
                "current_battery": -1,
                "id": 0,
                "battery_function": 1,
                "type": 3,
                "battery_remaining": int(s.commander.battery_remaining * 100.0),
            }
        }
        if name == "ESTIMATOR_STATUS" {
            var flags = 0
            if l.v_xy_valid { flags = flags | 2 }
            if l.v_z_valid { flags = flags | 4 }
            if l.xy_valid { flags = flags | 8 }
            if e.gpos.lat_lon_valid { flags = flags | 16 }
            if l.z_valid { flags = flags | 32 | 64 }
            if e.cs(0) { flags = flags | 1 }
            return {
                "time_usec": now,
                "flags": flags,
                "pos_horiz_accuracy": l.eph,
                "pos_vert_accuracy": l.epv,
            }
        }
        if name == "VIBRATION" { return {"time_usec": now} }
        if name == "PING" {
            self.ping_seq += 1
            return {
                "time_usec": now,
                "seq": self.ping_seq,
                "target_system": 0,
                "target_component": 0,
            }
        }
        if name == "HIGHRES_IMU" {
            let sn = s.sensors
            return {
                "time_usec": sn.imu_ts,
                "xacc": sn.accel[0],
                "yacc": sn.accel[1],
                "zacc": sn.accel[2],
                "xgyro": sn.gyro_rad[0],
                "ygyro": sn.gyro_rad[1],
                "zgyro": sn.gyro_rad[2],
                "abs_pressure": sn.baro_pressure / 100.0,
                "pressure_alt": sn.baro_alt,
                "temperature": sn.baro_temp,
                "fields_updated": 0x1FFF,
            }
        }
        if name == "AUTOPILOT_VERSION" {
            return {"capabilities": 2 | 4 | 8 | 16 | 64 | 128 | 2048 | 8192 | 16384 | 32768 | (if self.ftp {
                32
            } else {
                0
            }), "flight_sw_version": FIRMWARE_VERSION, "middleware_sw_version": FIRMWARE_VERSION, "uid": 1}
        }
        if name == "PROTOCOL_VERSION" {
            return {"version": 200, "min_version": 100, "max_version": 200}
        }
        return null
    }
}

#: One JaiPX4 vehicle flying the jaiZebo x500.
pub class Sitl {
    pub var sim: Sim
    pub var stack: FlightStack
    pub var links: list[MavlinkLink]
    pub var log: FlightLog?
    pub var logger_at: int
    pub var logging: bool
    pub var log_path: str
    pub var steps: int
    #: MAVLink receive every this many steps (a socket poll costs more than a step on a loaded machine).
    pub var io_every: int
    pub var root: str
    #: Wall nanoseconds per part of `step` (PROFILE_PARTS) when `profile` is set.
    pub var profile: bool
    pub var profile_ns: list[int]
    var parser: zmav.Parser
    #: Whole frames from the simulator are decoded directly until one is not a single unsigned v2 frame.
    var direct: bool
    var vehicle: StackVehicle

    #: `sim` settled on the ground, `params` for the stack, the GCS link (`gcs_local` to `gcs_remote`) and the
    #: onboard link (`onboard_local` to `onboard_remote`; 0 disables it), and the log path (empty disables logging).
    #: With a `root` (PX4's SITL working directory) the links serve it over MAVLink FTP with component metadata and
    #: the log protocol, and an empty log path logs to `root/fs/log/<date>/<time>.ulg` as PX4 does.
    pub fn init(
        self,
        sim: Sim,
        params: ParamStore,
        gcs_local: int = 18570,
        gcs_remote: int = 14550,
        onboard_local: int = 14580,
        onboard_remote: int = 14540,
        log_path: str = "",
        root: str = ""
    ) {
        self.sim = sim
        self.stack = FlightStack(params)
        self.vehicle = StackVehicle(self.stack)
        self.links = [MavlinkLink(self.vehicle, gcs_local, gcs_remote, MODE_NORMAL)]
        if onboard_local >= 0 and onboard_remote > 0 {
            self.links.push(MavlinkLink(self.vehicle, onboard_local, onboard_remote, MODE_ONBOARD))
            self.links[1].instance = 1
        }
        self.root = root
        if root != "" {
            let meta = install(root)
            for link in self.links { link.enable_files(root, meta) }
            self.vehicle.ftp = true
        }
        self.parser = zmav.Parser()
        self.direct = true
        self.log = null
        self.log_path = log_path
        self.logger_at = 5100000
        self.logging = false
        self.steps = 0
        self.io_every = 5
        self.profile = false
        self.profile_ns = [0] * PROFILE_PARTS.len()
    }

    fn _lap(self, part: int, t: int) -> int {
        let u = monotonic_ns()
        self.profile_ns[part] += u - t
        return u
    }

    fn _sensors(self) -> void {
        let s = self.stack.sensors
        s.clear()
        for f in self.sim.messages(false) {
            if self.direct {
                let id = hil.frame_id(f)
                if id == zmav.HIL_SENSOR {
                    let v = hil.unpack(id, f)
                    let k = hil.SENSOR_FIELDS
                    s.hil_sensor(
                        v[k[0]],
                        [v[k[1]], v[k[2]], v[k[3]]],
                        [v[k[4]], v[k[5]], v[k[6]]],
                        [v[k[7]], v[k[8]], v[k[9]]],
                        v[k[10]],
                        v[k[11]],
                        v[k[12]]
                    )
                    continue
                } elif id == zmav.HIL_GPS {
                    let v = hil.unpack(id, f)
                    let k = hil.GPS_FIELDS
                    s.hil_gps(
                        self.sim.time_us,
                        v[k[0]],
                        v[k[1]],
                        v[k[2]],
                        v[k[3]],
                        v[k[4]],
                        v[k[5]],
                        v[k[6]],
                        v[k[7]],
                        v[k[8]],
                        v[k[9]]
                    )
                    continue
                } elif id >= 0 {
                    continue
                }
                self.direct = false
            }
            for msg in self.parser.feed(f) {
                let v = msg.values
                if msg.msgid == zmav.HIL_SENSOR {
                    s.hil_sensor(
                        v["time_usec"],
                        [v["xacc"], v["yacc"], v["zacc"]],
                        [v["xgyro"], v["ygyro"], v["zgyro"]],
                        [v["xmag"], v["ymag"], v["zmag"]],
                        v["abs_pressure"],
                        v["temperature"],
                        v["fields_updated"]
                    )
                } elif msg.msgid == zmav.HIL_GPS {
                    s.hil_gps(
                        self.sim.time_us,
                        v["lat"],
                        v["lon"],
                        v["alt"],
                        v["eph"],
                        v["epv"],
                        v["vn"],
                        v["ve"],
                        v["vd"],
                        v["fix_type"],
                        v["satellites_visible"]
                    )
                }
            }
        }
    }

    fn _truth(self) -> list[float] {
        let st = self.sim.state
        let p = zsensors.sensor_position(st)
        let v = zsensors.sensor_velocity(st)
        let r = zsensors.rotation(st)
        let q = _quat_frd_ned(r)
        return [p[1], p[0], -p[2], v[1], v[0], -v[2], q[0], q[1], q[2], q[3]]
    }

    #: One 4 ms step: sensors, rate loop, motors, estimator and control, physics, MAVLink, log.
    pub fn step(self) -> void {
        let now = self.sim.time_us
        let prof = self.profile
        var t = if prof { monotonic_ns() } else { 0 }
        self._sensors()
        if prof { t = self._lap(0, t) }
        let st = self.stack
        st.rate_loop()
        if prof { t = self._lap(1, t) }
        st.sensors.update_failure_config()
        self.sim.set_controls(st.motors, st.armed())
        st.estimate_and_control(now)
        if prof { t = self._lap(2, t) }
        self.sim.step()
        if prof { t = self._lap(3, t) }
        self.steps += 1
        if not self.logging and now >= self.logger_at {
            self.logging = true
            var text = "[logger] (logging disabled)"
            if self.log_path == "" and self.root != "" {
                let t = datetime.now()
                let dir = f"{self.root}/fs/log/{t.strftime("%Y-%m-%d")}"
                __prim__.io_mkdir(dir, true)
                self.log_path = f"{dir}/{t.strftime("%H_%M_%S")}.ulg"
            }
            if self.log_path != "" {
                self.log = FlightLog(self.log_path, st, now)
                text = f"[logger] {self.log_path}"
            }
            st.messages.push((6, text + "\t"))
        }
        if self.steps % self.io_every == 0 {
            for link in self.links { link.receive() }
        }
        let msgs = st.take_messages()
        let acks = st.take_acks()
        for link in self.links {
            for (sev, text) in msgs { link.statustext(sev, text) }
            for a in acks { link.ack(a.command, a.result, a.target_system, a.target_component) }
            link.update(now)
        }
        if prof { t = self._lap(4, t) }
        let lg = self.log
        if lg is not null {
            for (sev, text) in msgs { lg.message(sev, text, now) }
            lg.step(st, self._truth())
        }
        if prof { t = self._lap(5, t) }
    }

    #: Close the links and the log.
    pub fn close(self) -> void {
        for link in self.links { link.close() }
        let lg = self.log
        if lg is not null { lg.close() }
    }
}

fn _quat_frd_ned(r: list[float]) -> list[float] {
    let m00 = r[3]
    let m01 = -r[4]
    let m02 = -r[5]
    let m10 = r[0]
    let m11 = -r[1]
    let m12 = -r[2]
    let m20 = -r[6]
    let m21 = r[7]
    let m22 = r[8]
    let tr = m00 + m11 + m22
    if tr > 0.0 {
        let k = 0.5 / math.sqrt(tr + 1.0)
        return [0.25 / k, (m21 - m12) * k, (m02 - m20) * k, (m10 - m01) * k]
    }
    if m00 > m11 and m00 > m22 {
        let k = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        return [(m21 - m12) / k, 0.25 * k, (m01 + m10) / k, (m02 + m20) / k]
    }
    if m11 > m22 {
        let k = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        return [(m02 - m20) / k, (m01 + m10) / k, 0.25 * k, (m12 + m21) / k]
    }
    let k = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
    return [(m10 - m01) / k, (m02 + m20) / k, (m12 + m21) / k, 0.25 * k]
}
