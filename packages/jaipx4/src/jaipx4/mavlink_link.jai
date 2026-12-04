#: One PX4 MAVLink instance over UDP (src/modules/mavlink): heartbeat and the mode's telemetry streams, the
#: parameter protocol with `_HASH_CHECK`, the mission protocol for missions, fences and rally points with retries
#: and timeouts, COMMAND_LONG/INT with acknowledgements, SET_MODE, offboard setpoints, TIMESYNC, PING and STATUSTEXT.
import std.math as math
from std.net import UdpSocket
import .mavlink as mav
import .ieee as ie
from .mavlink import Message
from .paramstore import ParamStore, crc32part
from .topics import VehicleCommand, MissionItem
from .ftp import MavlinkFtp
from .log_handler import LogHandler
from .metadata import Metadata

pub const MODE_NORMAL: int = 0
pub const MODE_ONBOARD: int = 2

pub const MAV_TYPE_QUADROTOR: int = 2
pub const MAV_AUTOPILOT_PX4: int = 12
pub const FIRMWARE_VERSION: int = 1 << 24 | 18 << 16

const MISSION_TIMEOUT: int = 5000000
const MISSION_RETRY: int = 250000
let MAX_COUNT: list[int] = [2000, 64, 8]

const HEARTBEAT_TIMEOUT_US: int = 2500000
const WPM_IDLE: int = 0
const WPM_SENDLIST: int = 1
const WPM_GETLIST: int = 2

pub const MISSION_ACCEPTED: int = 0
pub const MISSION_ERROR: int = 1
pub const MISSION_NO_SPACE: int = 4
pub const MISSION_INVALID: int = 5
pub const MISSION_INVALID_SEQUENCE: int = 13
pub const MISSION_DENIED: int = 14
pub const MISSION_OPERATION_CANCELLED: int = 15

#: Streams of `mavlink_main.cpp`'s normal mode plus the SITL GCS link's extra 50 Hz streams, and of onboard mode.
pub let NORMAL_STREAMS: list[tuple[str, float]] = [
    ("ALTITUDE", 1.0),
    ("ATTITUDE", 50.0),
    ("ATTITUDE_QUATERNION", 50.0),
    ("ATTITUDE_TARGET", 50.0),
    ("BATTERY_STATUS", 0.5),
    ("ESTIMATOR_STATUS", 0.5),
    ("EXTENDED_SYS_STATE", 1.0),
    ("GLOBAL_POSITION_INT", 50.0),
    ("GPS_GLOBAL_ORIGIN", 1.0),
    ("GPS_RAW_INT", 5.0),
    ("HOME_POSITION", 0.5),
    ("LOCAL_POSITION_NED", 50.0),
    ("PING", 0.1),
    ("POSITION_TARGET_LOCAL_NED", 50.0),
    ("SERVO_OUTPUT_RAW_0", 50.0),
    ("SYS_STATUS", 1.0),
    ("VFR_HUD", 4.0),
    ("VIBRATION", 0.1),
]

pub let ONBOARD_STREAMS: list[tuple[str, float]] = [
    ("TIMESYNC", 10.0),
    ("HIGHRES_IMU", 50.0),
    ("LOCAL_POSITION_NED", 30.0),
    ("ATTITUDE", 100.0),
    ("ALTITUDE", 10.0),
    ("ATTITUDE_QUATERNION", 50.0),
    ("ATTITUDE_TARGET", 10.0),
    ("BATTERY_STATUS", 0.5),
    ("ESTIMATOR_STATUS", 1.0),
    ("EXTENDED_SYS_STATE", 5.0),
    ("GLOBAL_POSITION_INT", 50.0),
    ("GPS_GLOBAL_ORIGIN", 1.0),
    ("GPS_RAW_INT", 5.0),
    ("HOME_POSITION", 0.5),
    ("SYS_STATUS", 5.0),
    ("VFR_HUD", 10.0),
]

#: What the link reads from and hands to the vehicle; the SITL runner implements it over a FlightStack.
pub class Vehicle {
    pub fn now(self) -> int { return 0 }

    pub fn params(self) -> ParamStore { throw ValueError("not implemented") }

    #: Field values for stream or message `name`, or null when it has nothing to send.
    pub fn telemetry(self, name: str) -> dict[str, any]? { return null }

    pub fn command(self, cmd: VehicleCommand) -> void { }

    pub fn mission_items(self, mission_type: int) -> list[MissionItem] { return [] }

    #: Store a received list; returns the MAV_MISSION_RESULT.
    pub fn store_mission(self, mission_type: int, items: list[MissionItem], current: int) -> int {
        return 0
    }

    pub fn set_mission_current(self, seq: int) -> bool { return false }

    pub fn mission_seq_current(self) -> int { return 0 }

    pub fn mission_seq_reached(self) -> int { return -1 }

    pub fn mission_finished(self) -> bool { return false }

    pub fn mission_state(self) -> list[int] { return [0, 0] }

    pub fn gcs_heartbeat(self, now: int) -> void { }

    pub fn offboard(self, msg: Message) -> void { }

    #: MANUAL_CONTROL from link `instance` (MavlinkReceiver::handle_message_manual_control).
    pub fn manual_control(self, msg: Message, instance: int) -> void { }
}

class Stream {
    pub var name: str
    pub var interval: int
    pub var last: int

    pub fn init(self, name: str, rate: float) {
        self.name = name
        self.interval = if rate > 0.0 { int(1e6 / rate) } else { -1 }
        self.last = -1
    }
}

#: One link: binds `local_port` on `host` and talks to the last peer heard, `remote_port` until then.
pub class MavlinkLink {
    pub var local_port: int
    pub var remote_host: str
    pub var remote_port: int
    pub var mode: int
    pub var sysid: int
    #: The MAVLink instance number (the `manual_control_setpoint` data source offset).
    pub var instance: int
    pub var compid: int
    pub var received: int
    pub var sent: int
    pub var gcs_seen: bool
    pub var crc: list[int]
    var hb_gcs: int
    var hb_checked: int
    var tstatus_gcs: bool
    var tstatus_time: int
    var tstatus_updated: bool
    var sock: UdpSocket
    var parser: mav.Parser
    var seq: int
    var vehicle: Vehicle
    var streams: list[Stream]
    var last_heartbeat: int
    var param_cursor: int
    var param_pending: list[int]
    var hash_pending: bool
    var wpm_state: int
    var wpm_type: int
    var wpm_seq: int
    var wpm_count: int
    var wpm_sys: int
    var wpm_comp: int
    var wpm_last_recv: int
    var wpm_last_sent: int
    var wpm_items: list[MissionItem]
    var wpm_current: int
    var wpm_crc: int
    var wpm_int: bool
    var last_current: int
    var last_reached: int
    var last_finished: bool
    var reached_sent: int
    var slow_last: int
    var statustext_id: int
    var command_peers: dict[int, list[int]]
    var ftp: MavlinkFtp?
    var logs: LogHandler?
    var metadata: Metadata?
    var files_last: int

    pub fn init(
        self,
        vehicle: Vehicle,
        local_port: int,
        remote_port: int,
        mode: int = MODE_NORMAL,
        host: str = "127.0.0.1"
    ) {
        self.vehicle = vehicle
        self.sock = UdpSocket()
        self.sock.bind(host, local_port)
        self.local_port = self.sock.local_addr()[1]
        self.remote_host = host
        self.remote_port = remote_port
        self.mode = mode
        self.sysid = 1
        self.instance = 0
        self.compid = 1
        self.received = 0
        self.sent = 0
        self.gcs_seen = false
        self.hb_gcs = 0
        self.hb_checked = 0
        self.tstatus_gcs = false
        self.tstatus_time = 0
        self.tstatus_updated = false
        self.crc = [0, 0, 0]
        self.parser = mav.Parser()
        self.seq = 0
        self.streams = []
        let table = if mode == MODE_ONBOARD { ONBOARD_STREAMS } else { NORMAL_STREAMS }
        for (name, rate) in table { self.streams.push(Stream(name, rate)) }
        self.last_heartbeat = -1000000
        self.param_cursor = -1
        self.param_pending = []
        self.hash_pending = false
        self.wpm_state = WPM_IDLE
        self.wpm_type = 0
        self.wpm_seq = 0
        self.wpm_count = 0
        self.wpm_sys = 0
        self.wpm_comp = 0
        self.wpm_last_recv = 0
        self.wpm_last_sent = 0
        self.wpm_items = []
        self.wpm_current = -1
        self.wpm_crc = 0
        self.wpm_int = true
        self.last_current = -1
        self.last_reached = -1
        self.last_finished = false
        self.reached_sent = 0
        self.slow_last = 0
        self.statustext_id = 0
        self.command_peers = {}
        self.ftp = null
        self.logs = null
        self.metadata = null
        self.files_last = -1000000
    }

    #: Serve MAVLink FTP and the log protocol from the SITL working directory `root`, and COMPONENT_METADATA.
    pub fn enable_files(self, root: str, metadata: Metadata?) -> void {
        self.ftp = MavlinkFtp(root, self.vehicle.params(), self.sysid, self.compid)
        self.logs = LogHandler(root, self.sysid, self.compid)
        self.metadata = metadata
    }

    #: Send message `name` with `fields` to the peer.
    pub fn send(self, name: str, fields: dict[str, any]) -> void {
        let frame = mav.encode(name, fields, self.seq, self.sysid, self.compid)
        self.seq = self.seq + 1 & 0xFF
        let _n = self.sock.send_to(frame, self.remote_host, self.remote_port)
        self.sent += 1
    }

    #: STATUSTEXT, split into 50-character chunks as PX4's mavlink_log does.
    pub fn statustext(self, severity: int, text: str) -> void {
        if text.len() <= 50 {
            self.send("STATUSTEXT", {"severity": severity, "text": text, "id": 0, "chunk_seq": 0})
            return
        }
        self.statustext_id = self.statustext_id % 65535 + 1
        var chunk = 0
        var i = 0
        while i < text.len() {
            let end = min(i + 50, text.len())
            self.send(
                "STATUSTEXT",
                {
                    "severity": severity,
                    "text": text[i:end],
                    "id": self.statustext_id,
                    "chunk_seq": chunk,
                }
            )
            chunk += 1
            i = end
        }
    }

    #: MavlinkReceiver::CheckHeartbeats: every half timeout (or forced by a heartbeat) the GCS counts as present when
    #: its last heartbeat is within HEARTBEAT_TIMEOUT_US; telemetry_status then carries that to the commander.
    fn _check_heartbeats(self, t: int, force: bool) -> void {
        if t <= HEARTBEAT_TIMEOUT_US { return }
        if t >= self.hb_checked + HEARTBEAT_TIMEOUT_US / 2 or force {
            self.tstatus_gcs = t <= HEARTBEAT_TIMEOUT_US + self.hb_gcs
            self.tstatus_updated = true
            self.hb_checked = t
        }
    }

    #: COMMAND_ACK to whoever sent `command`.
    pub fn ack(self, command: int, result: int, target_system: int, target_component: int) -> void {
        self.send(
            "COMMAND_ACK",
            {
                "command": command,
                "result": result,
                "target_system": target_system,
                "target_component": target_component,
            }
        )
    }

    #: Read every waiting datagram and handle its messages.
    pub fn receive(self) -> void {
        loop {
            let got = self.sock.try_recv_from(65535, 0.0)
            if got is null { return }
            let (data, host, port) = got
            self.remote_host = host
            self.remote_port = port
            for m in self.parser.feed(data) {
                self.received += 1
                self._handle(m)
            }
        }
    }

    #: Send the heartbeat, due streams, queued parameters and mission protocol retries at sim time `now`.
    pub fn update(self, now: int) -> void {
        self._check_heartbeats(now, false)
        if now - self.tstatus_time >= 1000000 or self.tstatus_updated {
            self.tstatus_time = now
            self.tstatus_updated = false
            if self.tstatus_gcs { self.vehicle.gcs_heartbeat(now) }
        }
        if now - self.last_heartbeat >= 1000000 {
            self.last_heartbeat = now
            let hb = self.vehicle.telemetry("HEARTBEAT")
            if hb is not null { self.send("HEARTBEAT", hb) }
        }
        for s in self.streams {
            if s.interval <= 0 { continue }
            if s.last >= 0 and now - s.last < s.interval { continue }
            s.last = if s.last < 0 {
                now
            } else {
                s.last + s.interval * ((now - s.last) // s.interval)
            }
            let name = if s.name == "SERVO_OUTPUT_RAW_0" { "SERVO_OUTPUT_RAW" } else { s.name }
            if name == "TIMESYNC" {
                self.send(
                    "TIMESYNC",
                    {"tc1": 0, "ts1": now * 1000, "target_system": 0, "target_component": 0}
                )
                continue
            }
            let fields = self.vehicle.telemetry(name)
            if fields is not null { self.send(name, fields) }
        }
        self._params_out()
        self._mission_out(now)
        if now - self.files_last > 10000 {
            self.files_last = now
            self._files_out(now)
        }
    }

    fn _files_out(self, now: int) -> void {
        let ftp = self.ftp
        if ftp is not null {
            for fields in ftp.send(now) { self.send("FILE_TRANSFER_PROTOCOL", fields) }
        }
        let logs = self.logs
        if logs is not null {
            for (name, fields) in logs.send() { self.send(name, fields) }
        }
    }

    #: Cap every stream at `hz` (headless scenario runs, where nobody reads 50 Hz telemetry).
    pub fn cap_rates(self, hz: float) -> void {
        let min_interval = int(1e6 / hz)
        for s in self.streams {
            if s.interval > 0 and s.interval < min_interval { s.interval = min_interval }
        }
    }

    #: Close the socket.
    pub fn close(self) -> void { self.sock.close() }

    fn _targets_us(self, m: Message) -> bool {
        let ts = m.int_of("target_system")
        let tc = m.int_of("target_component")
        return (ts == self.sysid or ts == 0) and (tc == self.compid or tc == 0)
    }

    fn _handle(self, m: Message) -> void {
        let n = m.name
        if n == "HEARTBEAT" {
            if m.int_of("type") == 6 {
                self.gcs_seen = true
                self.hb_gcs = self.vehicle.now()
                self._check_heartbeats(self.hb_gcs, true)
            }
        } elif n == "PARAM_REQUEST_LIST" {
            if self._targets_us(m) {
                self.param_cursor = 0
                self.hash_pending = false
            }
        } elif n == "PARAM_REQUEST_READ" {
            if self._targets_us(m) { self._param_read(m) }
        } elif n == "PARAM_SET" {
            if self._targets_us(m) { self._param_set(m) }
        } elif n == "COMMAND_LONG" or n == "COMMAND_INT" {
            self._command(m)
        } elif n == "SET_MODE" {
            let cmd = VehicleCommand(
                176,
                [
                    float(m.int_of("base_mode")),
                    float(m.int_of("custom_mode") >> 16 & 0xFF),
                    float(m.int_of("custom_mode") >> 24 & 0xFF),
                ]
            )
            cmd.target_system = m.int_of("target_system")
            cmd.target_component = 1
            cmd.source_system = m.sysid
            cmd.source_component = m.compid
            cmd.from_external = true
            self.vehicle.command(cmd)
        } elif n == "MISSION_COUNT" {
            self._mission_count(m)
        } elif n == "MISSION_ITEM_INT" or n == "MISSION_ITEM" {
            self._mission_item(m)
        } elif n == "MISSION_REQUEST_LIST" {
            self._mission_request_list(m)
        } elif n == "MISSION_REQUEST_INT" or n == "MISSION_REQUEST" {
            self._mission_request(m)
        } elif n == "MISSION_ACK" {
            self._mission_ack(m)
        } elif n == "MISSION_CLEAR_ALL" {
            self._mission_clear(m)
        } elif n == "MISSION_SET_CURRENT" {
            if self._targets_us(m) {
                if self.wpm_state != WPM_IDLE {
                    self.statustext(2, "WPM: IGN WP CURR CMD: Busy\t")
                } elif not self.vehicle.set_mission_current(m.int_of("seq")) {
                    self.statustext(2, "WPM: WP CURR CMD: Not in list\t")
                }
            }
        } elif n == "TIMESYNC" {
            if m.int_of("tc1") == 0 {
                self.send(
                    "TIMESYNC",
                    {
                        "tc1": self.vehicle.now() * 1000,
                        "ts1": m.get("ts1"),
                        "target_system": m.sysid,
                        "target_component": m.compid,
                    }
                )
            }
        } elif n == "PING" {
            if m.int_of("target_system") == 0 and m.int_of("target_component") == 0 {
                self.send(
                    "PING",
                    {
                        "time_usec": m.get("time_usec"),
                        "seq": m.get("seq"),
                        "target_system": m.sysid,
                        "target_component": m.compid,
                    }
                )
            }
        } elif n == "MANUAL_CONTROL" {
            let target = m.int_of("target")
            if target == 0 or target == self.sysid { self.vehicle.manual_control(m, self.instance) }
        } elif n == "SET_POSITION_TARGET_LOCAL_NED" or
            n == "SET_POSITION_TARGET_GLOBAL_INT" or
            n == "SET_ATTITUDE_TARGET" {
            if self._targets_us(m) { self.vehicle.offboard(m) }
        } elif n == "FILE_TRANSFER_PROTOCOL" {
            let ftp = self.ftp
            if ftp is not null {
                let replies = ftp.handle(
                    m.int_of("target_system"),
                    m.int_of("target_component"),
                    m.get("payload"),
                    m.sysid,
                    m.compid,
                    self.vehicle.now()
                )
                for fields in replies { self.send("FILE_TRANSFER_PROTOCOL", fields) }
            }
        } elif n.starts_with("LOG_") {
            let logs = self.logs
            if logs is not null { logs.handle(n, m.values) }
        }
    }

    fn _command(self, m: Message) -> void {
        let ts = m.int_of("target_system")
        let tc = m.int_of("target_component")
        if ts != self.sysid and ts != 0 { return }
        let c = m.int_of("command")
        let is_int = m.name == "COMMAND_INT"
        let p5 = if is_int { float(m.int_of("x")) / 1e7 } else { m.float_of("param5") }
        let p6 = if is_int { float(m.int_of("y")) / 1e7 } else { m.float_of("param6") }
        let p7 = if is_int { m.float_of("z") } else { m.float_of("param7") }
        let params = [
            m.float_of("param1"),
            m.float_of("param2"),
            m.float_of("param3"),
            m.float_of("param4"),
            p5,
            p6,
            p7,
        ]
        if c == 512 {
            self._request_message(int(params[0]), params, m)
            return
        }
        if c == 520 {
            self.ack(c, 0, m.sysid, m.compid)
            self._send_message_by_id(148)
            return
        }
        if c == 519 {
            self.ack(c, 0, m.sysid, m.compid)
            self._send_message_by_id(300)
            return
        }
        if c == 511 {
            let id = int(params[0])
            let interval = params[1]
            let s = mav.SPECS.get(id)
            var ok = s is not null
            if ok {
                let name = (s ?? (throw ValueError("unreachable"))).name
                var found = false
                for st in self.streams {
                    if st.name == name {
                        st.interval = if interval < 0.0 {
                            -1
                        } elif interval == 0.0 {
                            st.interval
                        } else {
                            int(interval)
                        }
                        found = true
                    }
                }
                if not found and interval > 0.0 {
                    let st = Stream(name, 1e6 / interval)
                    self.streams.push(st)
                }
            }
            self.ack(c, if ok { 0 } else { 2 }, m.sysid, m.compid)
            return
        }
        if c == 410 {
            self.ack(c, 0, m.sysid, m.compid)
            self._send_message_by_id(242)
            return
        }
        if tc != self.compid and tc != 0 {
            return
        }
        if c == 420 and not self.vehicle.params().get_bool("SYS_FAILURE_EN") {
            self.ack(c, 2, m.sysid, m.compid)
            return
        }
        let cmd = VehicleCommand(c, params)
        cmd.target_system = ts
        cmd.target_component = tc
        cmd.source_system = m.sysid
        cmd.source_component = m.compid
        cmd.confirmation = m.int_of("confirmation")
        cmd.from_external = true
        self.command_peers[c] = [m.sysid, m.compid]
        self.vehicle.command(cmd)
    }

    fn _request_message(self, id: int, params: list[float], m: Message) -> void {
        let meta = self.metadata
        if (id == 397 or id == 395) and meta is not null {
            let boot = self.vehicle.now() // 1000
            if id == 397 {
                self.send(
                    "COMPONENT_METADATA",
                    {"time_boot_ms": boot, "file_crc": meta.crc, "uri": meta.uri}
                )
            } else {
                self.send(
                    "COMPONENT_INFORMATION",
                    {
                        "time_boot_ms": boot,
                        "general_metadata_file_crc": meta.crc,
                        "general_metadata_uri": meta.uri,
                    }
                )
            }
            self.ack(512, 0, m.sysid, m.compid)
            return
        }
        let supported = [0, 1, 24, 30, 31, 32, 33, 49, 74, 105, 111, 141, 147, 148, 242, 245, 300]
        if id in supported and self._send_message_by_id(id) {
            self.ack(512, 0, m.sysid, m.compid)
        } else {
            self.ack(512, 3, m.sysid, m.compid)
        }
    }

    fn _send_message_by_id(self, id: int) -> bool {
        let s = mav.SPECS.get(id)
        if s is null { return false }
        let fields = self.vehicle.telemetry(s.name)
        if fields is null { return false }
        self.send(s.name, fields)
        return true
    }

    fn _param_value(self, i: int) -> void {
        let p = self.vehicle.params()
        let is_int = p.is_int[i]
        let v = p.values[i]
        let fields: dict[str, any] = {"param_id": p.names[i], "param_count": p.count(), "param_index": i, "param_type": if is_int {
            6
        } else {
            9
        }}
        if is_int {
            let raw: list[any] = __prim__.bytes_unpack(
                "f",
                __prim__.bytes_pack(0, "i", [int(v)]),
                0,
                0
            )
            fields["param_value"] = raw[0]
        } else {
            fields["param_value"] = v
        }
        self.send("PARAM_VALUE", fields)
    }

    fn _hash_value(self) -> void {
        let h = self.vehicle.params().hash()
        let raw: list[any] = __prim__.bytes_unpack("f", __prim__.bytes_pack(0, "I", [h]), 0, 0)
        self.send(
            "PARAM_VALUE",
            {
                "param_id": "_HASH_CHECK",
                "param_value": raw[0],
                "param_type": 6,
                "param_count": self.vehicle.params().count(),
                "param_index": -1 & 0xFFFF,
            }
        )
    }

    fn _params_out(self) -> void {
        var budget = 40
        while self.param_pending.len() > 0 and budget > 0 {
            let i = self.param_pending[0]
            self.param_pending = self.param_pending.slice(1, self.param_pending.len())
            self._param_value(i)
            budget -= 1
        }
        if self.param_cursor >= 0 {
            let p = self.vehicle.params()
            while budget > 0 and self.param_cursor < p.count() {
                self._param_value(self.param_cursor)
                self.param_cursor += 1
                budget -= 1
            }
            if self.param_cursor >= p.count() {
                self.param_cursor = -1
                if p.has("MAV_HASH_CHK_EN") and p.get_bool("MAV_HASH_CHK_EN") {
                    self.hash_pending = true
                }
            }
        }
        if self.hash_pending and budget > 0 {
            self.hash_pending = false
            self._hash_value()
        }
    }

    fn _param_read(self, m: Message) -> void {
        let p = self.vehicle.params()
        let index = m.int_of("param_index")
        let name: str = m.get("param_id")
        if index == 0xFFFF or index < 0 or index >= 32768 {
            if name == "_HASH_CHECK" {
                self._hash_value()
                return
            }
            let i = p.find(name)
            if i >= 0 {
                self.param_pending.push(i)
            } else {
                self.statustext(2, f"[pm] unknown param: {name}")
            }
        } elif index < p.count() {
            self.param_pending.push(index)
        }
    }

    fn _param_set(self, m: Message) -> void {
        let p = self.vehicle.params()
        let name: str = m.get("param_id")
        if name == "_HASH_CHECK" {
            self.statustext(2, "Param _HASH_CHECK is read only")
            return
        }
        let i = p.find(name)
        if i < 0 {
            self.statustext(2, f"[pm] unknown param: {name}")
            return
        }
        let kind = m.int_of("param_type")
        var v = m.float_of("param_value")
        if kind != 9 {
            let head = m.payload.slice(0, min(4, m.payload.len()))
            let word = head.concat(bytes([0] * (4 - head.len())))
            let raw: list[any] = __prim__.bytes_unpack("i", word, 0, 0)
            v = float(raw[0])
        }
        let _changed = p.set_index(i, v)
        self.param_pending.push(i)
    }

    fn _mission_ack_send(
        self,
        sys: int,
        comp: int,
        result: int,
        mission_type: int,
        opaque: int = 0
    ) -> void {
        self.send(
            "MISSION_ACK",
            {
                "target_system": sys,
                "target_component": comp,
                "type": result,
                "mission_type": mission_type,
                "opaque_id": opaque,
            }
        )
    }

    fn _mission_request_send(self, seq: int) -> void {
        self.wpm_last_sent = self.vehicle.now()
        self.send(
            "MISSION_REQUEST_INT",
            {
                "target_system": self.wpm_sys,
                "target_component": self.wpm_comp,
                "seq": seq,
                "mission_type": self.wpm_type,
            }
        )
    }

    fn _mission_count_send(self) -> void {
        self.wpm_last_sent = self.vehicle.now()
        self.send(
            "MISSION_COUNT",
            {
                "target_system": self.wpm_sys,
                "target_component": self.wpm_comp,
                "count": self.wpm_count,
                "mission_type": self.wpm_type,
                "opaque_id": self.crc[min(self.wpm_type, 2)],
            }
        )
    }

    fn _idle(self) -> void {
        self.wpm_state = WPM_IDLE
        self.wpm_last_sent = 0
        self.wpm_last_recv = 0
    }

    fn _mission_count(self, m: Message) -> void {
        if not self._targets_us(m) { return }
        let mt = m.int_of("mission_type")
        let count = m.int_of("count")
        if self.wpm_state == WPM_IDLE {
            self.wpm_last_recv = self.vehicle.now()
            self.wpm_sys = m.sysid
            self.wpm_comp = m.compid
            self.wpm_type = mt
            self.wpm_crc = 0
            if mt > 2 {
                self._mission_ack_send(m.sysid, m.compid, MISSION_INVALID, mt)
                return
            }
            if count > MAX_COUNT[mt] {
                self._mission_ack_send(m.sysid, m.compid, MISSION_NO_SPACE, mt)
                return
            }
            if count == 0 {
                let r = self.vehicle.store_mission(mt, [], -1)
                self.crc[mt] = 0
                self._mission_ack_send(m.sysid, m.compid, r, mt)
                return
            }
            self.wpm_state = WPM_GETLIST
            self.wpm_seq = 0
            self.wpm_count = count
            self.wpm_current = -1
            self.wpm_items = []
        } elif self.wpm_state == WPM_GETLIST {
            if m.sysid != self.wpm_sys or m.compid != self.wpm_comp {
                self._mission_ack_send(m.sysid, m.compid, MISSION_ERROR, mt)
                return
            }
            self.wpm_last_recv = self.vehicle.now()
            if self.wpm_seq != 0 {
                self.statustext(2, "WPM: REJ. CMD: Busy\t")
                self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, mt)
                return
            }
        } else {
            self.statustext(2, "WPM: IGN MISSION_COUNT: Busy\t")
            self._mission_ack_send(m.sysid, m.compid, MISSION_ERROR, mt)
            return
        }
        self._mission_request_send(self.wpm_seq)
    }

    fn _item_from(self, m: Message) -> MissionItem {
        let it = MissionItem()
        it.seq = m.int_of("seq")
        it.frame = m.int_of("frame")
        it.command = m.int_of("command")
        it.current = m.int_of("current")
        it.autocontinue = m.int_of("autocontinue")
        it.param1 = m.float_of("param1")
        it.param2 = m.float_of("param2")
        it.param3 = m.float_of("param3")
        it.param4 = m.float_of("param4")
        if m.name == "MISSION_ITEM_INT" {
            it.x = m.int_of("x")
            it.y = m.int_of("y")
        } else {
            it.x = int(math.round(m.float_of("x") * 1e7))
            it.y = int(math.round(m.float_of("y") * 1e7))
        }
        it.z = m.float_of("z")
        it.mission_type = m.int_of("mission_type")
        return it
    }

    fn _item_crc(self, it: MissionItem, prev: int) -> int {
        let fx: list[any] = __prim__.bytes_unpack("f", __prim__.bytes_pack(0, "i", [it.x]), 0, 0)
        let fy: list[any] = __prim__.bytes_unpack("f", __prim__.bytes_pack(0, "i", [it.y]), 0, 0)
        let values: list[any] = [
            it.frame,
            it.command,
            it.autocontinue,
            it.param1,
            it.param2,
            it.param3,
            it.param4,
            fx[0],
            fy[0],
            it.z,
        ]
        let raw = __prim__.bytes_pack(0, "BHBfffffff", values)
        return crc32part(raw.to_list(), prev)
    }

    fn _mission_item(self, m: Message) -> void {
        if not self._targets_us(m) { return }
        if m.sysid != self.wpm_sys or m.compid != self.wpm_comp {
            self.statustext(2, "REJ. MIS ITEM: partner id mismatch\t")
            return
        }
        let mt = m.int_of("mission_type")
        if mt != self.wpm_type {
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, mt)
            if self.wpm_state == WPM_GETLIST { self._idle() }
            return
        }
        let seq = m.int_of("seq")
        if self.wpm_state == WPM_GETLIST {
            self.wpm_last_recv = self.vehicle.now()
            if seq != self.wpm_seq { return }
        } elif self.wpm_state == WPM_IDLE {
            if self.wpm_seq == self.wpm_count and self.wpm_seq == seq + 1 {
                self._mission_ack_send(
                    self.wpm_sys,
                    self.wpm_comp,
                    MISSION_ACCEPTED,
                    mt,
                    self.wpm_crc
                )
            } else {
                self.statustext(2, "IGN MISSION_ITEM: No transfer\t")
                self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, mt)
            }
            return
        } else {
            self.statustext(2, "IGN MISSION_ITEM: Busy\t")
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, mt)
            return
        }
        let it = self._item_from(m)
        let frame_ok = it.frame == 0 or
            it.frame == 2 or
            it.frame == 3 or
            it.frame == 5 or
            it.frame == 6 or
            it.frame == 10 or
            it.frame == 11 or
            it.frame == 1
        if not frame_ok {
            self.statustext(2, "IGN MISSION_ITEM: Invalid item\t")
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, 1, mt)
            self._idle()
            return
        }
        let fence_cmd = it.command >= 5001 and it.command <= 5004 or it.command == 5100
        if mt == 0 and fence_cmd {
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, mt)
            self._idle()
            return
        }
        if mt == 1 and (it.command == 5001 or it.command == 5002) and it.param1 < 3.0 {
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, mt)
            self._idle()
            return
        }
        self.wpm_crc = self._item_crc(it, self.wpm_crc)
        self.wpm_items.push(it)
        if it.current != 0 { self.wpm_current = seq }
        self.wpm_seq = seq + 1
        if self.wpm_seq == self.wpm_count {
            let r = self.vehicle.store_mission(mt, self.wpm_items, self.wpm_current)
            if r == MISSION_ACCEPTED { self.crc[mt] = self.wpm_crc }
            self._idle()
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, r, mt, if r == 0 {
                self.wpm_crc
            } else {
                0
            })
        } else {
            self._mission_request_send(self.wpm_seq)
        }
    }

    fn _mission_request_list(self, m: Message) -> void {
        if not self._targets_us(m) { return }
        let mt = m.int_of("mission_type")
        let items = self.vehicle.mission_items(mt)
        let done = self.wpm_state == WPM_SENDLIST and self.wpm_seq == items.len()
        if done { self._idle() }
        if self.wpm_state != WPM_IDLE and
            (self.wpm_state != WPM_SENDLIST or self.wpm_type != mt or m.sysid != self.wpm_sys or m.compid != self.wpm_comp) {
            self.statustext(6, "Mission download request ignored, already active\t")
            return
        }
        self.wpm_last_recv = self.vehicle.now()
        self.wpm_state = WPM_SENDLIST
        self.wpm_type = mt
        self.wpm_seq = 0
        self.wpm_count = items.len()
        self.wpm_sys = m.sysid
        self.wpm_comp = m.compid
        self.wpm_int = true
        self._mission_count_send()
    }

    fn _mission_request(self, m: Message) -> void {
        if not self._targets_us(m) { return }
        if m.sysid != self.wpm_sys or m.compid != self.wpm_comp {
            self.statustext(2, "WPM: REJ. CMD: partner id mismatch\t")
            return
        }
        if self.wpm_state != WPM_SENDLIST {
            if self.wpm_state != WPM_IDLE { self.statustext(2, "WPM: REJ. CMD: Busy\t") }
            return
        }
        if m.int_of("mission_type") != self.wpm_type { return }
        self.wpm_last_recv = self.vehicle.now()
        let seq = m.int_of("seq")
        let items = self.vehicle.mission_items(self.wpm_type)
        if seq == self.wpm_seq and self.wpm_seq < self.wpm_count {
            self.wpm_seq += 1
        } elif seq == self.wpm_seq - 1 {
        } elif seq < self.wpm_count and seq < items.len() {
            return
        } else {
            self._idle()
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, self.wpm_type)
            self.statustext(2, "WPM: REJ. CMD: Req. WP was unexpected\t")
            return
        }
        if seq < items.len() {
            let it = items[seq]
            let int_mode = m.name == "MISSION_REQUEST_INT"
            let current = if self.wpm_type == 0 and seq == self.vehicle.mission_seq_current() {
                1
            } else {
                0
            }
            let fields: dict[str, any] = {
                "target_system": self.wpm_sys,
                "target_component": self.wpm_comp,
                "seq": seq,
                "frame": it.frame,
                "command": it.command,
                "current": current,
                "autocontinue": it.autocontinue,
                "param1": it.param1,
                "param2": it.param2,
                "param3": it.param3,
                "param4": it.param4,
                "z": it.z,
                "mission_type": self.wpm_type,
            }
            if int_mode {
                fields["x"] = it.x
                fields["y"] = it.y
                self.send("MISSION_ITEM_INT", fields)
            } else {
                fields["x"] = float(it.x) / 1e7
                fields["y"] = float(it.y) / 1e7
                self.send("MISSION_ITEM", fields)
            }
            self.wpm_last_sent = self.vehicle.now()
        } else {
            self._idle()
            self._mission_ack_send(self.wpm_sys, self.wpm_comp, MISSION_ERROR, self.wpm_type)
            self.statustext(2, "WPM: REJ. CMD: Req. WP was unexpected\t")
        }
    }

    fn _mission_ack(self, m: Message) -> void {
        if not self._targets_us(m) { return }
        if m.sysid != self.wpm_sys or m.compid != self.wpm_comp {
            self.statustext(2, "REJ. WP CMD: partner id mismatch\t")
            return
        }
        let t = m.int_of("type")
        if self.wpm_state == WPM_SENDLIST and self.wpm_type == m.int_of("mission_type") {
            self.wpm_last_recv = self.vehicle.now()
            self._idle()
        } elif self.wpm_state == WPM_GETLIST {
            if t == MISSION_OPERATION_CANCELLED {
                self._idle()
            } elif t != MISSION_ACCEPTED and self.wpm_type == m.int_of("mission_type") {
                self._idle()
            }
        }
    }

    fn _mission_clear(self, m: Message) -> void {
        if not self._targets_us(m) { return }
        if self.wpm_state != WPM_IDLE {
            self.statustext(2, "WPM: IGN CLEAR CMD: Busy\t")
            return
        }
        let mt = m.int_of("mission_type")
        var result = MISSION_ACCEPTED
        if mt == 255 {
            for k in 0..3 {
                let r = self.vehicle.store_mission(k, [], -1)
                self.crc[k] = 0
                if r != 0 { result = r }
            }
        } elif mt <= 2 {
            result = self.vehicle.store_mission(mt, [], -1)
            self.crc[mt] = 0
        } else {
            result = MISSION_INVALID
        }
        self._mission_ack_send(m.sysid, m.compid, result, mt)
    }

    fn _mission_current_send(self) -> void {
        let st = self.vehicle.mission_state()
        let total = self.vehicle.mission_items(0).len()
        self.send("MISSION_CURRENT", {"seq": self.last_current, "total": if total > 0 {
            total
        } else {
            65535
        }, "mission_state": st[0], "mission_mode": st[1], "mission_id": self.crc[0], "fence_id": self.crc[1], "rally_points_id": self.crc[2]})
    }

    fn _mission_out(self, now: int) -> void {
        let cur = self.vehicle.mission_seq_current()
        let reached = self.vehicle.mission_seq_reached()
        let finished = self.vehicle.mission_finished()
        let total = self.vehicle.mission_items(0).len()
        var send_current = false
        if cur != self.last_current {
            self.last_current = cur
            if total > 0 and cur < total { send_current = true }
        }
        if finished != self.last_finished {
            self.last_finished = finished
            send_current = true
        }
        if send_current { self._mission_current_send() }
        if reached != self.last_reached {
            self.last_reached = reached
            self.reached_sent = 0
            if total > 0 and reached >= 0 { self.send("MISSION_ITEM_REACHED", {"seq": reached}) }
        } elif now - self.slow_last >= 1000000 {
            self.slow_last = now
            self._mission_current_send()
            if total > 0 and self.last_reached >= 0 and self.reached_sent < 10 {
                self.send("MISSION_ITEM_REACHED", {"seq": self.last_reached})
                self.reached_sent += 1
            }
        }
        if self.wpm_state != WPM_IDLE and
            self.wpm_last_recv > 0 and
            now - self.wpm_last_recv > MISSION_TIMEOUT {
            self.statustext(2, "Mission sync timeout\t")
            self._idle()
        } elif self.wpm_state == WPM_GETLIST and
            self.wpm_last_sent > 0 and
            now - self.wpm_last_sent > MISSION_RETRY {
            self._mission_request_send(self.wpm_seq)
        } elif self.wpm_state == WPM_SENDLIST and
            self.wpm_last_sent > 0 and
            now - self.wpm_last_sent > MISSION_RETRY and
            self.wpm_seq == 0 {
            self._mission_count_send()
        }
    }
}
