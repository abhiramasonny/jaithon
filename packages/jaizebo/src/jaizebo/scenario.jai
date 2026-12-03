#: The scenario driver: talks to PX4 as a ground station on UDP 127.0.0.1:14550 and flies arm,
#: takeoff to 5 m, a 20 s hover, a square waypoint mission and a landing, timed in PX4 (sim) time.
import std.math as math
from std.net import UdpSocket
from std.time import monotonic_ns
import .mavlink as mav
from .mavlink import Message, Parser

pub const MAV_CMD_ARM: int = 400
pub const MAV_CMD_TAKEOFF: int = 22
pub const MAV_CMD_SET_MODE: int = 176
pub const MAV_CMD_WAYPOINT: int = 16
pub const MAV_CMD_LAND: int = 21
pub const AUTO_LOITER: int = 4 << 16 | 3 << 24
pub const AUTO_MISSION: int = 4 << 16 | 4 << 24
#: Waypoint acceptance radius (m); PX4's `NAV_ACC_RAD` default of 10 m would cut every corner.
pub const ACCEPTANCE_RADIUS: float = 1.0

#: A ground-station link to one PX4 instance plus everything the scenario has heard from it.
pub class Gcs {
    pub var time_ms: int
    pub var armed: bool
    pub var custom_mode: int
    pub var landed_state: int
    pub var lat: int
    pub var lon: int
    pub var home_lat: int
    pub var home_lon: int
    pub var position: list[float]
    pub var attitude: list[float]
    pub var acks: dict[int, int]
    pub var log: list[str]
    pub var track: list[list[float]]
    pub var mission_requested: int
    pub var mission_acked: int
    pub var heard: bool
    pub var logging: bool
    pub var params: dict[str, float]
    var sock: UdpSocket
    var parser: Parser
    var peer_host: str
    var peer_port: int
    var seq: int
    var last_heartbeat_ms: int
    var last_track_ms: int
    var mission: list[list[any]]

    pub fn init(self, port: int = 14550) {
        self.sock = UdpSocket()
        self.sock.bind("127.0.0.1", port)
        self.parser = Parser()
        self.peer_host = ""
        self.peer_port = 0
        self.seq = 0
        self.time_ms = 0
        self.armed = false
        self.custom_mode = 0
        self.landed_state = 0
        self.lat = 0
        self.lon = 0
        self.home_lat = 0
        self.home_lon = 0
        self.position = [0.0] * 6
        self.attitude = [0.0] * 3
        self.acks = {}
        self.log = []
        self.track = []
        self.mission = []
        self.mission_requested = -1
        self.mission_acked = -1
        self.heard = false
        self.logging = false
        self.params = {}
        self.last_heartbeat_ms = -1000
        self.last_track_ms = -1
    }

    #: Send one message to PX4 (after PX4 has been heard from).
    pub fn send(self, msgid: int, values: list[any]) -> void {
        if self.peer_port == 0 { return }
        let frame = mav.encode(msgid, values, self.seq, 255, 190)
        self.seq = self.seq + 1 & 0xFF
        let _n = self.sock.send_to(frame, self.peer_host, self.peer_port)
    }

    #: `COMMAND_LONG` to the autopilot.
    pub fn command(self, cmd: int, params: list[float]) -> void {
        let p: list[float] = [0.0] * 7
        for k in 0..min(params.len(), 7) { p[k] = params[k] }
        let values: list[any] = [p[0], p[1], p[2], p[3], p[4], p[5], p[6], cmd, 1, 1, 0]
        self.acks.remove(cmd)
        self.send(mav.COMMAND_LONG, values)
    }

    fn _note(self, text: str) -> void {
        self.log.push(f"[{self.time_ms / 1000.0:.3f}] {text}")
        print(f"[{self.time_ms / 1000.0:.3f}] {text}")
    }

    fn _send_item(self, seq: int) -> void {
        if seq < 0 or seq >= self.mission.len() { return }
        let it = self.mission[seq]
        let values: list[any] = [
            0.0,
            ACCEPTANCE_RADIUS,
            0.0,
            math.NAN,
            it[1],
            it[2],
            it[3],
            seq,
            it[0],
            1,
            1,
            6,
            0,
            1,
            0,
        ]
        self.send(mav.MISSION_ITEM_INT, values)
    }

    fn _handle(self, m: Message) -> void {
        if m.sysid != 1 { return }
        let v = m.values
        if m.msgid == mav.HEARTBEAT and m.compid == 1 {
            let base: int = v["base_mode"]
            let armed = base & 128 != 0
            let mode: int = v["custom_mode"]
            if armed != self.armed { self._note(if armed { "armed" } else { "disarmed" }) }
            if mode != self.custom_mode {
                self._note(f"mode {(mode >> 16) & 0xFF}.{(mode >> 24) & 0xFF}")
            }
            self.armed = armed
            self.custom_mode = mode
        } elif m.msgid == mav.ATTITUDE {
            self.time_ms = v["time_boot_ms"]
            self.attitude = [v["roll"], v["pitch"], v["yaw"]]
        } elif m.msgid == mav.LOCAL_POSITION_NED {
            self.time_ms = v["time_boot_ms"]
            self.position = [v["x"], v["y"], v["z"], v["vx"], v["vy"], v["vz"]]
            if self.time_ms - self.last_track_ms >= 20 {
                self.last_track_ms = self.time_ms
                let p = self.position
                let a = self.attitude
                self.track.push(
                    [self.time_ms / 1000.0, p[0], p[1], p[2], p[3], p[4], p[5], a[0], a[1], a[2]]
                )
            }
        } elif m.msgid == mav.GLOBAL_POSITION_INT {
            self.lat = v["lat"]
            self.lon = v["lon"]
        } elif m.msgid == mav.EXTENDED_SYS_STATE {
            self.landed_state = v["landed_state"]
        } elif m.msgid == mav.COMMAND_ACK {
            let cmd: int = v["command"]
            self.acks[cmd] = v["result"]
        } elif m.msgid == mav.STATUSTEXT {
            let raw: bytes = v["text"]
            let chars = raw.to_list()
            var text = ""
            for c in chars {
                if c == 0 { break }
                text += __prim__.str_from_codepoint(c)
            }
            if text.starts_with("[logger]") { self.logging = true }
            self._note(f"px4: {text}")
        } elif m.msgid == mav.MISSION_REQUEST_INT or m.msgid == mav.MISSION_REQUEST {
            let seq: int = v["seq"]
            self.mission_requested = seq
            self._send_item(seq)
        } elif m.msgid == mav.PARAM_VALUE {
            let raw: bytes = v["param_id"]
            var name = ""
            for c in raw.to_list() {
                if c == 0 { break }
                name += __prim__.str_from_codepoint(c)
            }
            let kind: int = v["param_type"]
            let as_int: list[any] = __prim__.bytes_unpack("i", m.payload, 0, 0)
            let value: float = if kind == 6 { float(as_int[0]) } else { v["param_value"] }
            self.params[name] = value
        } elif m.msgid == mav.MISSION_ACK {
            self.mission_acked = v["type"]
            self._note(f"mission ack {self.mission_acked}")
        }
    }

    #: Read every datagram waiting within `timeout` seconds and send the 1 Hz heartbeat (sim time).
    pub fn poll(self, timeout: float = 0.0) -> void {
        var wait = timeout
        loop {
            let got = self.sock.try_recv_from(65535, wait)
            if got is null { break }
            let (data, host, port) = got ?? (throw ValueError("unreachable"))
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
            self.send(mav.HEARTBEAT, [0, 6, 8, 0, 4, 3])
        }
    }

    #: Set PX4 parameter `name`; `integer` selects `MAV_PARAM_TYPE_INT32`, else `REAL32`.
    pub fn set_param(self, name: str, value: float, integer: bool) -> void {
        if self.peer_port == 0 { return }
        let id: list[int] = [0] * 16
        for (k, c) in name.to_bytes().to_list().enumerate() { id[k] = c }
        let fmt = if integer { "iBB16BB" } else { "fBB16BB" }
        let values: list[any] = [if integer {
            int(value)
        } else {
            value
        }, 1, 1, id, if integer {
            6
        } else {
            9
        }]
        self.params.remove(name)
        let frame = mav.frame(
            mav.PARAM_SET,
            __prim__.bytes_pack(0, fmt, values),
            self.seq,
            255,
            190
        )
        self.seq = self.seq + 1 & 0xFF
        let _n = self.sock.send_to(frame, self.peer_host, self.peer_port)
    }

    #: Start uploading `items` (`[command, lat_e7, lon_e7, rel_alt]`); PX4 then requests each one.
    pub fn upload(self, items: list[list[any]]) -> void {
        self.mission = items
        self.mission_requested = -1
        self.mission_acked = -1
        self.send(mav.MISSION_COUNT, [items.len(), 1, 1, 0, 0])
    }

    #: Close the UDP socket.
    pub fn close(self) -> void { self.sock.close() }
}

#: `[command, lat_e7, lon_e7, rel_alt]` items for a square of `side` metres at `alt`, then a landing at home.
pub fn square_mission(home_lat: int, home_lon: int, side: float, alt: float) -> list[list[any]] {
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
        ]
        out.push(item)
    }
    let land: list[any] = [MAV_CMD_LAND, home_lat, home_lon, 0.0]
    out.push(land)
    return out
}

#: Runs the scenario against PX4, advancing the simulator through `pump` (one call per sim step for
#: jaiZebo, a short wall-clock wait for gz) and recording phase times in PX4 milliseconds.
pub class Scenario {
    pub var gcs: Gcs
    pub var pump: fn() -> void
    pub var events: dict[str, int]
    pub var ok: bool

    pub fn init(self, gcs: Gcs, pump: fn() -> void) {
        self.gcs = gcs
        self.pump = pump
        self.events = {}
        self.ok = false
    }

    fn _until(self, done: fn() -> bool, seconds: float, what: str) -> bool {
        let start = self.gcs.time_ms
        let wall = monotonic_ns()
        while not done() {
            self.pump()
            self.gcs.poll()
            if self.gcs.heard and self.gcs.time_ms - start > int(seconds * 1000.0) {
                print(f"timeout waiting for {what}")
                return false
            }
            if (monotonic_ns() - wall) / 1e9 > seconds * 20.0 + 120.0 {
                print(f"wall-clock timeout waiting for {what}")
                return false
            }
        }
        return true
    }

    fn _wait(self, seconds: float) -> void {
        let until = self.gcs.time_ms + int(seconds * 1000.0)
        let g = self.gcs
        let _ok = self._until(|| g.time_ms >= until, seconds + 5.0, "a pause")
    }

    fn _mark(self, name: str) -> void {
        self.events[name] = self.gcs.time_ms
        print(f"[{self.gcs.time_ms / 1000.0:.3f}] == {name}")
    }

    fn _command(self, cmd: int, params: list[float], what: str, attempts: int = 30) -> bool {
        let g = self.gcs
        for _k in 0..attempts {
            g.command(cmd, params)
            let start = g.time_ms
            let _got = self._until(|| g.acks.contains(cmd) or g.time_ms - start > 1000, 5.0, what)
            if g.acks.get(cmd) == 0 { return true }
            self._wait(1.0)
        }
        print(f"{what} was refused")
        return false
    }

    #: Set each `(name, value, integer)` and wait until PX4 reports it back; PX4 saves them, so they
    #: hold on the next boot even where a startup script would set a different default.
    pub fn prime(self, params: list[tuple[str, float, bool]]) -> bool {
        let g = self.gcs
        if not self._until(|| g.heard and g.logging, 300.0, "PX4") { return false }
        for (name, value, integer) in params {
            var done = false
            for _k in 0..10 {
                g.set_param(name, value, integer)
                let start = g.time_ms
                let _got = self._until(
                    || g.params.contains(name) or g.time_ms - start > 1000,
                    5.0,
                    name
                )
                if g.params.get(name) == value {
                    done = true
                    break
                }
            }
            if not done {
                print(f"PX4 did not take {name} = {value}")
                return false
            }
            print(f"{name} = {value}")
        }
        self._wait(2.0)
        return true
    }

    #: Fly the whole scenario; true when the vehicle landed and disarmed.
    pub fn run(self, side: float = 10.0, hover_seconds: float = 20.0) -> bool {
        let g = self.gcs
        if not self._until(|| g.heard and g.lat != 0 and g.logging, 300.0, "PX4") { return false }
        self._mark("logging")
        self._wait(15.0)
        g.home_lat = g.lat
        g.home_lon = g.lon
        g.upload(square_mission(g.home_lat, g.home_lon, side, 5.0))
        if not self._until(|| g.mission_acked >= 0, 30.0, "mission upload") { return false }
        if g.mission_acked != 0 { return false }
        self._mark("ready")
        if not self._command(MAV_CMD_ARM, [1.0], "arming") { return false }
        self._mark("armed")
        if not self._command(MAV_CMD_TAKEOFF, [0.0, 0.0, 0.0, math.NAN, math.NAN, math.NAN, math.NAN], "takeoff", 3) {
            return false
        }
        self._mark("takeoff")
        if not self._until(|| g.custom_mode == AUTO_LOITER and g.position[2] < -4.0, 60.0, "takeoff to finish") {
            return false
        }
        self._mark("hover")
        self._wait(hover_seconds)
        if not self._command(MAV_CMD_SET_MODE, [1.0, 4.0, 4.0], "mission start", 3) { return false }
        self._mark("mission")
        if not self._until(|| not g.armed, 300.0, "landing") { return false }
        self._mark("landed")
        self._wait(2.0)
        self.ok = true
        return true
    }

    #: The recorded trajectory as CSV: time (s), NED position and velocity, roll, pitch, yaw.
    pub fn track_csv(self) -> str {
        var lines: list[str] = ["t,x,y,z,vx,vy,vz,roll,pitch,yaw"]
        for r in self.gcs.track { lines.push(",".join([f"{x}" for x in r])) }
        return "\n".join(lines) + "\n"
    }
}
