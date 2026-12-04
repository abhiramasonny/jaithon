#: A ground station on UDP that plays QGroundControl's protocol role for the scenarios: heartbeats, telemetry,
#: commands with acknowledgements, mission upload, parameters and offboard setpoints, timed in the vehicle's clock.
import std.math as math
from std.net import UdpSocket
import .mavlink as mav
from .mavlink import Message

pub const MAV_CMD_ARM: int = 400
pub const MAV_CMD_TAKEOFF: int = 22
pub const MAV_CMD_LAND: int = 21
pub const MAV_CMD_RTL: int = 20
pub const MAV_CMD_SET_MODE: int = 176
pub const MAV_CMD_WAYPOINT: int = 16
pub const AUTO_LOITER: int = 4 << 16 | 3 << 24
pub const AUTO_MISSION: int = 4 << 16 | 4 << 24
pub const AUTO_TAKEOFF: int = 4 << 16 | 2 << 24
pub const OFFBOARD: int = 6 << 16

#: The ground station: the last telemetry heard and the transfer and command state.
pub class Gcs {
    pub var time_ms: int
    pub var armed: bool
    pub var custom_mode: int
    pub var landed_state: int
    pub var lat: int
    pub var lon: int
    pub var alt_mm: int
    pub var position: list[float]
    pub var attitude: list[float]
    pub var acks: dict[int, int]
    pub var log: list[str]
    pub var track: list[list[float]]
    pub var heard: bool
    pub var logging: bool
    pub var params: dict[str, float]
    pub var param_count: int
    pub var mission_requested: int
    pub var mission_acked: int
    pub var home: list[float]
    pub var statustexts: list[str]
    pub var received: dict[str, int]
    var sock: UdpSocket
    var parser: mav.Parser
    var peer_host: str
    var peer_port: int
    var seq: int
    var last_heartbeat_ms: int
    var last_track_ms: int
    var mission: list[list[any]]
    var mission_type: int

    pub var sysid: int
    #: When set nothing is sent (a lost uplink); telemetry is still read.
    pub var silent: bool

    pub fn init(self, port: int = 14550, sysid: int = 1) {
        self.sysid = sysid
        self.silent = false
        self.sock = UdpSocket()
        self.sock.bind("127.0.0.1", port)
        self.parser = mav.Parser()
        self.peer_host = ""
        self.peer_port = 0
        self.seq = 0
        self.time_ms = 0
        self.armed = false
        self.custom_mode = 0
        self.landed_state = 0
        self.lat = 0
        self.lon = 0
        self.alt_mm = 0
        self.position = [0.0] * 6
        self.attitude = [0.0] * 3
        self.acks = {}
        self.log = []
        self.track = []
        self.mission = []
        self.mission_type = 0
        self.mission_requested = -1
        self.mission_acked = -1
        self.heard = false
        self.logging = false
        self.params = {}
        self.param_count = -1
        self.home = []
        self.statustexts = []
        self.received = {}
        self.last_heartbeat_ms = -1000
        self.last_track_ms = -1
    }

    #: The UDP port this ground station listens on.
    pub fn port(self) -> int { return self.sock.local_addr()[1] }

    #: Send message `name` to the vehicle (once it has been heard).
    pub fn send(self, name: str, fields: dict[str, any]) -> void {
        if self.peer_port == 0 or self.silent { return }
        let frame = mav.encode(name, fields, self.seq, 255, 190)
        self.seq = self.seq + 1 & 0xFF
        let _n = self.sock.send_to(frame, self.peer_host, self.peer_port)
    }

    #: `COMMAND_LONG` to the autopilot (missing params are 0).
    pub fn command(self, cmd: int, params: list[float]) -> void {
        let p: list[float] = [0.0] * 7
        for k in 0..min(params.len(), 7) { p[k] = params[k] }
        self.acks.remove(cmd)
        self.send(
            "COMMAND_LONG",
            {
                "param1": p[0],
                "param2": p[1],
                "param3": p[2],
                "param4": p[3],
                "param5": p[4],
                "param6": p[5],
                "param7": p[6],
                "command": cmd,
                "target_system": self.sysid,
                "target_component": 1,
                "confirmation": 0,
            }
        )
    }

    fn _note(self, text: str) -> void {
        let line = f"[{self.time_ms / 1000.0:.3f}] {text}"
        self.log.push(line)
        print(line)
    }

    fn _send_item(self, seq: int) -> void {
        if seq < 0 or seq >= self.mission.len() { return }
        let it = self.mission[seq]
        let p2: float = it[4]
        let frame: int = if it.len() > 5 { it[5] } else { 6 }
        self.send(
            "MISSION_ITEM_INT",
            {
                "param1": 0.0,
                "param2": p2,
                "param3": 0.0,
                "param4": math.NAN,
                "x": it[1],
                "y": it[2],
                "z": it[3],
                "seq": seq,
                "command": it[0],
                "target_system": self.sysid,
                "target_component": 1,
                "frame": frame,
                "current": 0,
                "autocontinue": 1,
                "mission_type": self.mission_type,
            }
        )
    }

    fn _handle(self, m: Message) -> void {
        if m.sysid != self.sysid { return }
        self.received[m.name] = (self.received.get(m.name) ?? 0) + 1
        let n = m.name
        if n == "HEARTBEAT" and m.compid == 1 {
            let armed = m.int_of("base_mode") & 128 != 0
            let mode = m.int_of("custom_mode")
            if armed != self.armed { self._note(if armed { "armed" } else { "disarmed" }) }
            if mode != self.custom_mode {
                self._note(f"mode {(mode >> 16) & 0xFF}.{(mode >> 24) & 0xFF}")
            }
            self.armed = armed
            self.custom_mode = mode
        } elif n == "ATTITUDE" {
            self.time_ms = m.int_of("time_boot_ms")
            self.attitude = [m.float_of("roll"), m.float_of("pitch"), m.float_of("yaw")]
        } elif n == "LOCAL_POSITION_NED" {
            self.time_ms = m.int_of("time_boot_ms")
            self.position = [
                m.float_of("x"),
                m.float_of("y"),
                m.float_of("z"),
                m.float_of("vx"),
                m.float_of("vy"),
                m.float_of("vz"),
            ]
            if self.time_ms - self.last_track_ms >= 20 {
                self.last_track_ms = self.time_ms
                let p = self.position
                let a = self.attitude
                self.track.push(
                    [self.time_ms / 1000.0, p[0], p[1], p[2], p[3], p[4], p[5], a[0], a[1], a[2]]
                )
            }
        } elif n == "GLOBAL_POSITION_INT" {
            self.lat = m.int_of("lat")
            self.lon = m.int_of("lon")
            self.alt_mm = m.int_of("alt")
        } elif n == "HOME_POSITION" {
            self.home = [
                float(m.int_of("latitude")),
                float(m.int_of("longitude")),
                float(m.int_of("altitude")),
            ]
        } elif n == "EXTENDED_SYS_STATE" {
            self.landed_state = m.int_of("landed_state")
        } elif n == "COMMAND_ACK" {
            self.acks[m.int_of("command")] = m.int_of("result")
        } elif n == "STATUSTEXT" {
            let text: str = m.get("text")
            if text.starts_with("[logger]") { self.logging = true }
            self.statustexts.push(text)
            self._note(f"px4: {text}")
        } elif n == "MISSION_REQUEST_INT" or n == "MISSION_REQUEST" {
            let seq = m.int_of("seq")
            self.mission_requested = seq
            self._send_item(seq)
        } elif n == "PARAM_VALUE" {
            let name: str = m.get("param_id")
            let kind = m.int_of("param_type")
            self.param_count = m.int_of("param_count")
            if kind == 9 {
                self.params[name] = m.float_of("param_value")
            } else {
                let raw: list[any] = __prim__.bytes_unpack("i", m.payload.slice(0, 4), 0, 0)
                self.params[name] = float(raw[0])
            }
        } elif n == "MISSION_ACK" {
            self.mission_acked = m.int_of("type")
            self._note(f"mission ack {self.mission_acked}")
        }
    }

    #: Read every datagram waiting within `timeout` seconds and send the 1 Hz heartbeat (vehicle time).
    pub fn poll(self, timeout: float = 0.0) -> void {
        var wait = timeout
        loop {
            let got = self.sock.try_recv_from(65535, wait)
            if got is null { break }
            let (data, host, port) = got
            if self.peer_port == 0 {
                self.peer_host = host
                self.peer_port = port
                self.heard = true
            }
            for m in self.parser.feed(data) { self._handle(m) }
            wait = 0.0
        }
        if self.peer_port != 0 and self.time_ms - self.last_heartbeat_ms >= 1000 {
            self.last_heartbeat_ms = self.time_ms
            self.send(
                "HEARTBEAT",
                {
                    "custom_mode": 0,
                    "type": 6,
                    "autopilot": 8,
                    "base_mode": 0,
                    "system_status": 4,
                    "mavlink_version": 3,
                }
            )
        }
    }

    #: Set parameter `name`; `integer` sends MAV_PARAM_TYPE_INT32 bytewise, else REAL32.
    pub fn set_param(self, name: str, value: float, integer: bool) -> void {
        self.params.remove(name)
        var v = value
        if integer {
            let raw: list[any] = __prim__.bytes_unpack(
                "f",
                __prim__.bytes_pack(0, "i", [int(value)]),
                0,
                0
            )
            v = raw[0]
        }
        self.send("PARAM_SET", {"param_value": v, "target_system": self.sysid, "target_component": 1, "param_id": name, "param_type": if integer {
            6
        } else {
            9
        }})
    }

    #: Start uploading `items` (`[command, lat_e7, lon_e7, rel_alt, acceptance_radius]`); the vehicle requests each.
    pub fn upload(self, items: list[list[any]], mission_type: int = 0) -> void {
        self.mission = items
        self.mission_type = mission_type
        self.mission_requested = -1
        self.mission_acked = -1
        self.send(
            "MISSION_COUNT",
            {
                "count": items.len(),
                "target_system": self.sysid,
                "target_component": 1,
                "mission_type": mission_type,
            }
        )
    }

    #: Offboard position setpoint in local NED with heading `yaw` (SET_POSITION_TARGET_LOCAL_NED, type mask 0xBF8).
    pub fn offboard_position(self, x: float, y: float, z: float, yaw: float) -> void {
        self.send(
            "SET_POSITION_TARGET_LOCAL_NED",
            {
                "time_boot_ms": self.time_ms,
                "target_system": self.sysid,
                "target_component": 1,
                "coordinate_frame": 1,
                "type_mask": 0x9F8,
                "x": x,
                "y": y,
                "z": z,
                "yaw": yaw,
            }
        )
    }

    #: A MANUAL_CONTROL joystick sample as QGroundControl sends it: `x` pitch, `y` roll, `r` yaw in [-1000, 1000],
    #: `z` throttle in [0, 1000] (500 centred).
    pub fn manual_control(self, x: int, y: int, z: int, r: int, buttons: int = 0) -> void {
        self.send(
            "MANUAL_CONTROL",
            {"target": self.sysid, "x": x, "y": y, "z": z, "r": r, "buttons": buttons}
        )
    }

    #: Offboard velocity setpoint in local NED with heading `yaw` (type mask ignores position and acceleration).
    pub fn offboard_velocity(self, vx: float, vy: float, vz: float, yaw: float) -> void {
        self.send(
            "SET_POSITION_TARGET_LOCAL_NED",
            {
                "time_boot_ms": self.time_ms,
                "target_system": self.sysid,
                "target_component": 1,
                "coordinate_frame": 1,
                "type_mask": 0x9C7,
                "vx": vx,
                "vy": vy,
                "vz": vz,
                "yaw": yaw,
            }
        )
    }

    #: Close the UDP socket.
    pub fn close(self) -> void { self.sock.close() }
}

#: QGroundControl's plan for the protocol check: a takeoff item to 5 m, three waypoints of a 10 m square at 5 m
#: (acceptance from NAV_ACC_RAD, as QGC leaves param2 at 0) and Return to launch, which QGC sends in the mission frame.
pub fn qgc_plan(home_lat: int, home_lon: int) -> list[list[any]] {
    let sq = square_mission(home_lat, home_lon, 10.0, 5.0, 1.0)
    let takeoff: list[any] = [MAV_CMD_TAKEOFF, home_lat, home_lon, 5.0, 0.0, 6]
    let out: list[list[any]] = [takeoff]
    for k in 0..3 { out.push(sq[k]) }
    let rtl: list[any] = [MAV_CMD_RTL, 0, 0, 0.0, 0.0, 2]
    out.push(rtl)
    return out
}

#: `[command, lat_e7, lon_e7, rel_alt, acceptance]` items for a square of `side` metres at `alt`, then a landing.
pub fn square_mission(
    home_lat: int,
    home_lon: int,
    side: float,
    alt: float,
    acceptance: float = 1.0
) -> list[list[any]] {
    let lat0 = home_lat / 1e7
    let corners = [[side, 0.0], [side, side], [0.0, side], [0.0, 0.0]]
    let out: list[list[any]] = []
    for c in corners {
        let lat = lat0 + math.degrees(c[0] / 6371000.0)
        let lon = home_lon / 1e7 + math.degrees(c[1] / (6371000.0 * math.cos(math.radians(lat0))))
        let item: list[any] = [
            MAV_CMD_WAYPOINT,
            int(math.round(lat * 1e7)),
            int(math.round(lon * 1e7)),
            alt,
            acceptance,
        ]
        out.push(item)
    }
    let land: list[any] = [MAV_CMD_LAND, home_lat, home_lon, 0.0, 0.0]
    out.push(land)
    return out
}
