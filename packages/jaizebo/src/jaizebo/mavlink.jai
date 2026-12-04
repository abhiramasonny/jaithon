#: MAVLink v2 framing, X.25 checksums and the message set jaiZebo and its scenario driver use.
#: Payloads are packed in wire order (largest fields first) and truncated like the reference C library.

#: Wire layout of one message: id, CRC_EXTRA, pack format and field names in wire order.
pub class Spec {
    pub var id: int
    pub var name: str
    pub var crc_extra: int
    pub var fmt: str
    pub var fields: list[str]
    pub var size: int

    pub fn init(self, id: int, name: str, crc_extra: int, fmt: str, fields: list[str], size: int) {
        self.id = id
        self.name = name
        self.crc_extra = crc_extra
        self.fmt = fmt
        self.fields = fields
        self.size = size
    }
}

pub const HEARTBEAT: int = 0
pub const PARAM_VALUE: int = 22
pub const PARAM_SET: int = 23
pub const ATTITUDE: int = 30
pub const LOCAL_POSITION_NED: int = 32
pub const GLOBAL_POSITION_INT: int = 33
pub const MISSION_REQUEST: int = 40
pub const MISSION_CURRENT: int = 42
pub const MISSION_COUNT: int = 44
pub const MISSION_CLEAR_ALL: int = 45
pub const MISSION_ITEM_REACHED: int = 46
pub const MISSION_ACK: int = 47
pub const MISSION_REQUEST_INT: int = 51
pub const MISSION_ITEM_INT: int = 73
pub const COMMAND_LONG: int = 76
pub const COMMAND_ACK: int = 77
pub const SET_ATTITUDE_TARGET: int = 82
pub const SET_POSITION_TARGET_LOCAL_NED: int = 84
pub const HIL_ACTUATOR_CONTROLS: int = 93
pub const HIL_SENSOR: int = 107
pub const HIL_GPS: int = 113
pub const HIL_STATE_QUATERNION: int = 115
pub const EXTENDED_SYS_STATE: int = 245
pub const STATUSTEXT: int = 253

fn _specs() -> dict[int, Spec] {
    let all = [
        Spec(
            22,
            "PARAM_VALUE",
            220,
            "fHH16BB",
            ["param_value", "param_count", "param_index", "param_id", "param_type"],
            25
        ),
        Spec(
            23,
            "PARAM_SET",
            168,
            "fBB16BB",
            ["param_value", "target_system", "target_component", "param_id", "param_type"],
            23
        ),
        Spec(
            0,
            "HEARTBEAT",
            50,
            "IBBBBB",
            [
                "custom_mode",
                "type",
                "autopilot",
                "base_mode",
                "system_status",
                "mavlink_version",
            ],
            9
        ),
        Spec(
            30,
            "ATTITUDE",
            39,
            "Iffffff",
            [
                "time_boot_ms",
                "roll",
                "pitch",
                "yaw",
                "rollspeed",
                "pitchspeed",
                "yawspeed",
            ],
            28
        ),
        Spec(
            32,
            "LOCAL_POSITION_NED",
            185,
            "Iffffff",
            ["time_boot_ms", "x", "y", "z", "vx", "vy", "vz"],
            28
        ),
        Spec(
            33,
            "GLOBAL_POSITION_INT",
            104,
            "IiiiihhhH",
            ["time_boot_ms", "lat", "lon", "alt", "relative_alt", "vx", "vy", "vz", "hdg"],
            28
        ),
        Spec(
            40,
            "MISSION_REQUEST",
            230,
            "HBBB",
            ["seq", "target_system", "target_component", "mission_type"],
            5
        ),
        Spec(
            42,
            "MISSION_CURRENT",
            28,
            "HHBB",
            ["seq", "total", "mission_state", "mission_mode"],
            6
        ),
        Spec(
            44,
            "MISSION_COUNT",
            221,
            "HBBBI",
            ["count", "target_system", "target_component", "mission_type", "opaque_id"],
            9
        ),
        Spec(
            45,
            "MISSION_CLEAR_ALL",
            232,
            "BBB",
            ["target_system", "target_component", "mission_type"],
            3
        ),
        Spec(46, "MISSION_ITEM_REACHED", 11, "H", ["seq"], 2),
        Spec(
            47,
            "MISSION_ACK",
            153,
            "BBBBI",
            ["target_system", "target_component", "type", "mission_type", "opaque_id"],
            8
        ),
        Spec(
            51,
            "MISSION_REQUEST_INT",
            196,
            "HBBB",
            ["seq", "target_system", "target_component", "mission_type"],
            5
        ),
        Spec(
            73,
            "MISSION_ITEM_INT",
            38,
            "ffffiifHHBBBBBB",
            [
                "param1",
                "param2",
                "param3",
                "param4",
                "x",
                "y",
                "z",
                "seq",
                "command",
                "target_system",
                "target_component",
                "frame",
                "current",
                "autocontinue",
                "mission_type",
            ],
            38
        ),
        Spec(
            76,
            "COMMAND_LONG",
            152,
            "fffffffHBBB",
            [
                "param1",
                "param2",
                "param3",
                "param4",
                "param5",
                "param6",
                "param7",
                "command",
                "target_system",
                "target_component",
                "confirmation",
            ],
            33
        ),
        Spec(
            77,
            "COMMAND_ACK",
            143,
            "HBBiBB",
            [
                "command",
                "result",
                "progress",
                "result_param2",
                "target_system",
                "target_component",
            ],
            10
        ),
        Spec(
            82,
            "SET_ATTITUDE_TARGET",
            49,
            "I4fffffBBB",
            [
                "time_boot_ms",
                "q",
                "body_roll_rate",
                "body_pitch_rate",
                "body_yaw_rate",
                "thrust",
                "target_system",
                "target_component",
                "type_mask",
            ],
            39
        ),
        Spec(
            84,
            "SET_POSITION_TARGET_LOCAL_NED",
            143,
            "IfffffffffffHBBB",
            [
                "time_boot_ms",
                "x",
                "y",
                "z",
                "vx",
                "vy",
                "vz",
                "afx",
                "afy",
                "afz",
                "yaw",
                "yaw_rate",
                "type_mask",
                "target_system",
                "target_component",
                "coordinate_frame",
            ],
            53
        ),
        Spec(
            93,
            "HIL_ACTUATOR_CONTROLS",
            47,
            "QQ16fB",
            ["time_usec", "flags", "controls", "mode"],
            81
        ),
        Spec(
            107,
            "HIL_SENSOR",
            108,
            "QfffffffffffffIB",
            [
                "time_usec",
                "xacc",
                "yacc",
                "zacc",
                "xgyro",
                "ygyro",
                "zgyro",
                "xmag",
                "ymag",
                "zmag",
                "abs_pressure",
                "diff_pressure",
                "pressure_alt",
                "temperature",
                "fields_updated",
                "id",
            ],
            65
        ),
        Spec(
            113,
            "HIL_GPS",
            124,
            "QiiiHHHhhhHBBBH",
            [
                "time_usec",
                "lat",
                "lon",
                "alt",
                "eph",
                "epv",
                "vel",
                "vn",
                "ve",
                "vd",
                "cog",
                "fix_type",
                "satellites_visible",
                "id",
                "yaw",
            ],
            39
        ),
        Spec(
            115,
            "HIL_STATE_QUATERNION",
            4,
            "Q4ffffiiihhhHHhhh",
            [
                "time_usec",
                "attitude_quaternion",
                "rollspeed",
                "pitchspeed",
                "yawspeed",
                "lat",
                "lon",
                "alt",
                "vx",
                "vy",
                "vz",
                "ind_airspeed",
                "true_airspeed",
                "xacc",
                "yacc",
                "zacc",
            ],
            64
        ),
        Spec(245, "EXTENDED_SYS_STATE", 130, "BB", ["vtol_state", "landed_state"], 2),
        Spec(253, "STATUSTEXT", 83, "B50BHB", ["severity", "text", "id", "chunk_seq"], 54),
    ]
    let out: dict[int, Spec] = {}
    for s in all { out[s.id] = s }
    return out
}

#: Every message this module can pack or decode, by id.
pub let SPECS: dict[int, Spec] = _specs()

fn _table() -> list[int] {
    let t: list[int] = [0] * 256
    for i in 0..256 {
        var c = i
        for _k in 0..8 {
            c = if c & 1 == 1 { c >> 1 ^ 0x8408 } else { c >> 1 }
        }
        t[i] = c
    }
    return t
}

let _CRC: list[int] = _table()

#: The MAVLink X.25 (CRC-16/MCRF4XX) checksum of `data[start:stop]`, continuing from `crc`.
pub fn crc_x25(data: bytes, start: int = 0, stop: int = -1, crc: int = 0xFFFF) -> int {
    let last = if stop < 0 { data.len() } else { stop }
    var c = crc
    for i in start..last {
        c = c >> 8 ^ _CRC[(c ^ data[i]) & 0xFF]
    }
    return c
}

#: Fold one byte into a running X.25 checksum.
pub fn crc_accumulate(byte: int, crc: int) -> int { return crc >> 8 ^ _CRC[(crc ^ byte) & 0xFF] }

#: A decoded frame: header fields, the raw payload zero-extended to its full size, and the values.
pub class Message {
    pub var msgid: int
    pub var sysid: int
    pub var compid: int
    pub var seq: int
    pub var payload: bytes
    pub var values: dict[str, any]

    pub fn init(
        self,
        msgid: int,
        sysid: int,
        compid: int,
        seq: int,
        payload: bytes,
        values: dict[str, any]
    ) {
        self.msgid = msgid
        self.sysid = sysid
        self.compid = compid
        self.seq = seq
        self.payload = payload
        self.values = values
    }

    #: Field `name`, as decoded.
    pub fn get(self, name: str) -> any { return self.values[name] }

    #: The message name and its decoded fields.
    pub fn to_str(self) -> str {
        let name = if SPECS.contains(self.msgid) {
            SPECS[self.msgid].name
        } else {
            f"#{self.msgid}"
        }
        return f"{name}{self.values}"
    }
}

#: The payload of message `msgid` with `values` in wire order, before truncation.
pub fn pack_payload(msgid: int, values: list[any]) -> bytes {
    return __prim__.bytes_pack(0, SPECS[msgid].fmt, values)
}

#: Field values of message `msgid` from a payload (shorter payloads are zero-extended).
pub fn unpack_payload(msgid: int, payload: bytes) -> dict[str, any] {
    let spec = SPECS[msgid]
    var data = payload
    if data.len() < spec.size {
        data = data.concat(bytes([0] * (spec.size - data.len())))
    }
    let raw: list[any] = __prim__.bytes_unpack(spec.fmt, data, 0, 0)
    let out: dict[str, any] = {}
    for (k, name) in spec.fields.enumerate() { out[name] = raw[k] }
    return out
}

#: A MAVLink v2 frame for `payload`, trailing zero bytes removed as the reference library does.
pub fn frame(msgid: int, payload: bytes, seq: int, sysid: int, compid: int) -> bytes {
    var n = payload.len()
    while n > 1 and payload[n - 1] == 0 { n -= 1 }
    let head: list[any] = [
        0xFD,
        n,
        0,
        0,
        seq & 0xFF,
        sysid,
        compid,
        msgid & 0xFF,
        msgid >> 8 & 0xFF,
        msgid >> 16,
    ]
    let body = __prim__.bytes_pack(0, "BBBBBBBBBB", head).concat(payload.slice(0, n))
    var crc = crc_x25(body, 1, body.len())
    crc = crc_accumulate(SPECS[msgid].crc_extra, crc)
    let tail: list[any] = [crc]
    return body.concat(__prim__.bytes_pack(0, "H", tail))
}

#: Pack and frame message `msgid` from `values` in wire order.
pub fn encode(msgid: int, values: list[any], seq: int, sysid: int = 1, compid: int = 1) -> bytes {
    return frame(msgid, pack_payload(msgid, values), seq, sysid, compid)
}

#: Splits a byte stream (TCP) or a run of datagrams into frames, checking each checksum.
#: Frames of unknown ids are kept with empty `values`; frames with a bad checksum are dropped.
pub class Parser {
    var buf: bytes
    pub var bad_crc: int
    pub var dropped: int

    pub fn init(self) {
        self.buf = bytes([])
        self.bad_crc = 0
        self.dropped = 0
    }

    #: Append `data` and return every complete frame now available.
    pub fn feed(self, data: bytes) -> list[Message] {
        self.buf = if self.buf.len() == 0 { data } else { self.buf.concat(data) }
        let out: list[Message] = []
        var pos = 0
        let n = self.buf.len()
        while pos < n {
            let stx = self.buf[pos]
            if stx != 0xFD and stx != 0xFE {
                pos += 1
                self.dropped += 1
                continue
            }
            if pos + 2 > n { break }
            let plen = self.buf[pos + 1]
            let v2 = stx == 0xFD
            let head = if v2 { 10 } else { 6 }
            if v2 and pos + 3 <= n and self.buf[pos + 2] & 1 == 1 {
                pos += 1
                self.dropped += 1
                continue
            }
            let total = head + plen + 2
            if pos + total > n { break }
            let msgid = if v2 {
                self.buf[pos + 7] | self.buf[pos + 8] << 8 | self.buf[pos + 9] << 16
            } else {
                self.buf[pos + 5]
            }
            let seq = self.buf[pos + (if v2 { 4 } else { 2 })]
            let sysid = self.buf[pos + (if v2 { 5 } else { 3 })]
            let compid = self.buf[pos + (if v2 { 6 } else { 4 })]
            let payload = self.buf.slice(pos + head, pos + head + plen)
            if not SPECS.contains(msgid) {
                out.push(Message(msgid, sysid, compid, seq, payload, {}))
                pos += total
                continue
            }
            var crc = crc_x25(self.buf, pos + 1, pos + head + plen)
            crc = crc_accumulate(SPECS[msgid].crc_extra, crc)
            let got = self.buf[pos + head + plen] | self.buf[pos + head + plen + 1] << 8
            if crc != got {
                self.bad_crc += 1
                pos += 1
                continue
            }
            out.push(Message(msgid, sysid, compid, seq, payload, unpack_payload(msgid, payload)))
            pos += total
        }
        self.buf = if pos >= n { bytes([]) } else { self.buf.slice(pos, n) }
        return out
    }
}
