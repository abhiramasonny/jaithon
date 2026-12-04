#: The ULog writer against an independent reader written here: every message type's byte layout,
#: definitions order, field round trips (flat, nested, chars, padding) and PX4's logged sizes.
from std.test import assert_eq, assert_true, assert_throws, assert_near
from std.io import read_bytes, Path
from std.os import temp_dir, pid
from jaipx4.ulog import ULogWriter, Format, field_names, INFO, WARNING
from jaipx4.ulog_formats import FORMATS, TOPICS

let _unpack = __prim__.bytes_unpack
var _serial = 0

let _CODES: dict[str, str] = {
    "int8_t": "b",
    "uint8_t": "B",
    "int16_t": "h",
    "uint16_t": "H",
    "int32_t": "i",
    "uint32_t": "I",
    "int64_t": "q",
    "uint64_t": "Q",
    "float": "f",
    "double": "d",
    "bool": "?",
    "char": "B",
}

let _WIDTH: dict[str, int] = {
    "int8_t": 1,
    "uint8_t": 1,
    "int16_t": 2,
    "uint16_t": 2,
    "int32_t": 4,
    "uint32_t": 4,
    "int64_t": 8,
    "uint64_t": 8,
    "float": 4,
    "double": 8,
    "bool": 1,
    "char": 1,
}

class Msg {
    pub let kind: str
    pub let body: bytes
    pub let offset: int

    pub fn init(self, kind: str, body: bytes, offset: int) {
        self.kind = kind
        self.body = body
        self.offset = offset
    }
}

class Log {
    pub let header: bytes
    pub let msgs: list[Msg]
    pub let formats: dict[str, list[str]]
    pub let subs: dict[int, str]
    pub let multi: dict[int, int]

    pub fn init(self, data: bytes) {
        self.header = data.slice(0, 16)
        self.msgs = []
        self.formats = {}
        self.subs = {}
        self.multi = {}
        var pos = 16
        while pos < data.len() {
            let h = _unpack("HB", data, pos, 0)
            let size: int = h[0]
            let kind: int = h[1]
            let body = data.slice(pos + 3, pos + 3 + size)
            assert_eq(body.len(), size)
            let m = Msg(bytes([kind]).decode(), body, pos)
            self.msgs.push(m)
            if m.kind == "F" {
                let text = body.decode()
                let colon = text.find(":")
                let fields = text[colon + 1:text.len() - 1].split(";")
                self.formats[text[0:colon]] = fields
            } elif m.kind == "A" {
                let a = _unpack("BH", body, 0, 0)
                self.subs[a[1]] = body.slice(3, body.len()).decode()
                self.multi[a[1]] = a[0]
            }
            pos += 3 + size
        }
    }

    pub fn kinds(self) -> str { return "".join(self.msgs.map(|m| m.kind)) }

    pub fn of(self, kind: str) -> list[Msg] { return self.msgs.filter(|m| m.kind == kind) }

    pub fn data(self, topic: str) -> list[dict[str, any]] {
        let out: list[dict[str, any]] = []
        for m in self.of("D") {
            let id: int = _unpack("H", m.body, 0, 0)[0]
            if self.subs[id] == topic {
                let at: list[int] = [2]
                out.push(self.decode(topic, m.body, at))
                assert_eq(at[0], m.body.len())
            }
        }
        return out
    }

    pub fn size_of(self, name: str) -> int {
        var n = 0
        for f in self.formats[name] {
            let (t, count, _fname) = _field(f)
            n += if _WIDTH.has(t) { _WIDTH[t] * count } else { self.size_of(t) * count }
        }
        return n
    }

    pub fn decode(self, name: str, body: bytes, at: list[int]) -> dict[str, any] {
        let out: dict[str, any] = {}
        for f in self.formats[name] {
            if at[0] >= body.len() { break }
            let (t, count, fname) = _field(f)
            let array = f.find("[") >= 0
            if not _WIDTH.has(t) {
                let items: list[any] = []
                for _k in 0..count { items.push(self.decode(t, body, at)) }
                out[fname] = if array { items } else { items[0] }
            } elif fname.starts_with("_padding") {
                let raw = body.slice(at[0], at[0] + _WIDTH[t] * count)
                for b in raw.to_list() { assert_eq(b, 0) }
                out[fname] = raw.len()
                at[0] += raw.len()
            } elif t == "char" and array {
                out[fname] = body.slice(at[0], at[0] + count).decode()
                at[0] += count
            } else {
                let code = if array { f"{count}{_CODES[t]}" } else { _CODES[t] }
                let r = _unpack(code, body, at[0], 0)
                out[fname] = r[0]
                at[0] = r[1]
            }
        }
        return out
    }

    pub fn keyed(self, kind: str, skip: int) -> dict[str, any] {
        let out: dict[str, any] = {}
        for m in self.of(kind) {
            let n: int = _unpack("B", m.body, skip, 0)[0]
            let key = m.body.slice(skip + 1, skip + 1 + n).decode()
            let value = m.body.slice(skip + 1 + n, m.body.len())
            let parts = key.split(" ")
            let t = parts[0]
            if t.starts_with("char[") {
                assert_eq(t, f"char[{value.len()}]")
                out[parts[1]] = value.decode()
            } else {
                assert_eq(value.len(), _WIDTH[t])
                out[parts[1]] = _unpack(_CODES[t], value, 0, 0)[0]
            }
        }
        return out
    }
}

fn _field(text: str) -> (str, int, str) {
    let parts = text.split(" ")
    let t = parts[0]
    let open_at = t.find("[")
    if open_at < 0 { return (t, 1, parts[1]) }
    return (t[0:open_at], t[open_at + 1:t.len() - 1].to_int() ?? 0, parts[1])
}

fn _path() -> str {
    _serial += 1
    return f"{temp_dir()}/jaipx4_ulog_{pid()}_{_serial}.ulg"
}

fn _load(path: str) -> Log {
    let data = read_bytes(path)
    Path(path).remove()
    return Log(data)
}

fn _sample() -> Log {
    let path = _path()
    let w = ULogWriter(path, 123456)
    w.info("sys_name", "JaiPX4")
    w.info("ver_hw", "PX4_SITL")
    w.info("ver_sw_release", 0x01120000, "uint32_t")
    w.info("time_ref_utc", -3600)
    w.info_multi("boot_console_output", "line one\n")
    w.info_multi("boot_console_output", "line two\n", true)
    w.param("MPC_THR_HOVER", 0.6, false)
    w.param("CA_ROTOR_COUNT", 4, true)
    w.param_default("MPC_THR_HOVER", 0.5, false, 2)
    w.define("note", ["uint64_t timestamp", "char[8] tag", "int16_t level", "uint8_t[6] _padding0"])
    let att = w.subscribe("vehicle_attitude")
    let tri = w.subscribe("position_setpoint_triplet")
    let land = w.subscribe("vehicle_land_detected")
    let note = w.subscribe("note", 2)
    w.log(INFO, "takeoff", 1000)
    for i in 0..300 {
        let t = 1000 + i * 4000
        let q: list[any] = [1.0, 0.0, 0.0, 0.5 * i]
        let reset: list[any] = [0.0, 0.0, 0.0, 0.0]
        let values: list[any] = [t, t - 10, q, reset, i % 256]
        w.write(att, values)
        w.write_fields(land, {"timestamp": t, "landed": i < 10, "at_rest": i % 2})
        w.write_fields(
            tri,
            {
                "timestamp": t,
                "current": {"lat": 47.25 + i, "lon": 8.5, "alt": 10.0, "valid": true, "type": 3},
            }
        )
        w.write(note, [t, f"n{i}", -i])
    }
    w.param("MPC_THR_HOVER", 0.7, false)
    w.log(WARNING, "landed", 2000000)
    w.close()
    return _load(path)
}

fn test_header_and_flag_bits() -> void {
    let log = _sample()
    let h = _unpack("7BBQ", log.header, 0, 0)
    assert_eq(h[0].to_list(), [0x55, 0x4C, 0x6F, 0x67, 0x01, 0x12, 0x35])
    assert_eq(h[1], 1)
    assert_eq(h[2], 123456)
    let b = log.msgs[0]
    assert_eq(b.kind, "B")
    assert_eq(b.offset, 16)
    assert_eq(b.body.len(), 40)
    let flags = _unpack("8B8B3Q", b.body, 0, 0)
    assert_eq(flags[0].to_list(), [1, 0, 0, 0, 0, 0, 0, 0])
    assert_eq(flags[1].to_list(), [0, 0, 0, 0, 0, 0, 0, 0])
    assert_eq(flags[2], [0, 0, 0])
}

fn test_definitions_come_before_data_in_px4_order() -> void {
    let kinds = _sample().kinds()
    let first_data = kinds.find("A")
    let defs = kinds[0:first_data]
    assert_true(defs.starts_with("BIIIIMM"))
    assert_eq(defs[defs.len() - 3:defs.len()], "PPQ")
    assert_eq(defs[7:defs.len() - 3].replace("F", ""), "")
    let rest = kinds[first_data:kinds.len()]
    for k in ["B", "F", "Q", "M"] { assert_eq(rest.find(k), -1) }
    assert_true(rest.find("S") >= 0)
}

fn test_info_params_and_defaults_round_trip() -> void {
    let log = _sample()
    let info = log.keyed("I", 0)
    assert_eq(info["sys_name"], "JaiPX4")
    assert_eq(info["ver_hw"], "PX4_SITL")
    assert_eq(info["ver_sw_release"], 0x01120000)
    assert_eq(info["time_ref_utc"], -3600)
    let multi = log.of("M")
    assert_eq(multi.len(), 2)
    assert_eq(multi[0].body[0], 0)
    assert_eq(multi[1].body[0], 1)
    let p = log.of("P")
    assert_eq(p.len(), 3)
    let initial = log.keyed("P", 0)
    assert_near(initial["MPC_THR_HOVER"], 0.7, 1e-6)
    assert_eq(initial["CA_ROTOR_COUNT"], 4)
    assert_eq(p[0].body.slice(1, 1 + 19).decode(), "float MPC_THR_HOVER")
    assert_eq(p[1].body.slice(1, 1 + 22).decode(), "int32_t CA_ROTOR_COUNT")
    let q = log.of("Q")
    assert_eq(q.len(), 1)
    assert_eq(q[0].body[0], 2)
    assert_near(log.keyed("Q", 1)["MPC_THR_HOVER"], 0.5, 1e-6)
}

fn test_formats_match_px4_table_and_nest() -> void {
    let log = _sample()
    for name in FORMATS.keys() { assert_eq(log.formats[name], FORMATS[name]) }
    assert_eq(
        log.formats["note"],
        ["uint64_t timestamp", "char[8] tag", "int16_t level", "uint8_t[6] _padding0"]
    )
    let text = log.of("F").filter(|m| m.body.decode().starts_with("position_setpoint_triplet:"))[0]
    assert_eq(
        text.body.decode(),
        "position_setpoint_triplet:uint64_t timestamp;position_setpoint previous;position_setpoint current;position_setpoint next;"
    )
}

fn test_subscriptions_and_data_sizes() -> void {
    let log = _sample()
    let a = log.of("A")
    assert_eq(a.len(), 4)
    assert_eq(log.subs[0], "vehicle_attitude")
    assert_eq(log.subs[3], "note")
    assert_eq(log.multi[3], 2)
    assert_eq(a[1].body.len(), 3 + "position_setpoint_triplet".len())
    let expect: dict[str, int] = {
        "vehicle_attitude": 49,
        "position_setpoint_triplet": 272,
        "vehicle_land_detected": 20,
        "note": 18,
    }
    for m in log.of("D") {
        let id: int = _unpack("H", m.body, 0, 0)[0]
        assert_eq(m.body.len() - 2, expect[log.subs[id]])
    }
    assert_eq(log.of("D").len(), 1200)
    assert_eq(log.size_of("position_setpoint"), 88)
}

fn test_flat_values_round_trip() -> void {
    let rows = _sample().data("vehicle_attitude")
    assert_eq(rows.len(), 300)
    let r = rows[7]
    assert_eq(r["timestamp"], 1000 + 7 * 4000)
    assert_eq(r["timestamp_sample"], 1000 + 7 * 4000 - 10)
    assert_eq(r["q"], [1.0, 0.0, 0.0, 3.5])
    assert_eq(r["quat_reset_counter"], 7)
    assert_true(not r.has("_padding0"))
}

fn test_bools_zero_fill_and_trailing_padding_dropped() -> void {
    let rows = _sample().data("vehicle_land_detected")
    assert_eq(rows[3]["landed"], true)
    assert_eq(rows[30]["landed"], false)
    assert_eq(rows[31]["at_rest"], true)
    assert_eq(rows[31]["freefall"], false)
    assert_true(not rows[0].has("_padding0"))
}

fn test_nested_values_and_inner_padding_round_trip() -> void {
    let rows = _sample().data("position_setpoint_triplet")
    let r = rows[2]
    assert_eq(r["timestamp"], 9000)
    assert_eq(r["current"]["lat"], 49.25)
    assert_eq(r["current"]["lon"], 8.5)
    assert_eq(r["current"]["alt"], 10.0)
    assert_eq(r["current"]["valid"], true)
    assert_eq(r["current"]["type"], 3)
    assert_eq(r["current"]["_padding0"], 7)
    assert_eq(r["previous"]["valid"], false)
    assert_eq(r["next"]["lat"], 0.0)
    assert_eq(r["next"]["_padding0"], 7)
}

fn test_chars_and_custom_format() -> void {
    let rows = _sample().data("note")
    assert_eq(rows[12]["tag"].len(), 8)
    assert_true(rows[12]["tag"].starts_with("n12"))
    assert_eq(rows[12]["level"], -12)
}

fn test_logged_strings_and_sync() -> void {
    let log = _sample()
    let l = log.of("L")
    assert_eq(l.len(), 2)
    let head = _unpack("BQ", l[0].body, 0, 0)
    assert_eq(head[0], 54)
    assert_eq(head[1], 1000)
    assert_eq(l[0].body.slice(9, l[0].body.len()).decode(), "takeoff")
    assert_eq(_unpack("B", l[1].body, 0, 0)[0], 52)
    let s = log.of("S")
    assert_eq(s.len(), 3)
    assert_eq(s[0].body.to_list(), [0x2F, 0x73, 0x13, 0x20, 0x25, 0x0C, 0xBB, 0x12])
}

fn test_px4_logged_sizes_of_every_topic() -> void {
    let path = _path()
    let w = ULogWriter(path, 0)
    let expect: dict[str, int] = {
        "actuator_armed": 15,
        "actuator_motors": 66,
        "battery_status": 166,
        "estimator_states": 213,
        "estimator_status": 129,
        "failsafe_flags": 101,
        "home_position": 61,
        "hover_thrust_estimate": 41,
        "logger_status": 36,
        "mission_result": 38,
        "navigator_mission_item": 47,
        "position_setpoint_triplet": 272,
        "sensor_combined": 48,
        "sensor_gnss": 136,
        "takeoff_status": 13,
        "trajectory_setpoint": 64,
        "vehicle_air_data": 38,
        "vehicle_angular_velocity": 40,
        "vehicle_attitude": 49,
        "vehicle_attitude_groundtruth": 49,
        "vehicle_attitude_setpoint": 40,
        "vehicle_command": 61,
        "vehicle_command_ack": 25,
        "vehicle_constraints": 17,
        "vehicle_control_mode": 20,
        "vehicle_global_position": 67,
        "vehicle_gnss": 176,
        "vehicle_imu": 60,
        "vehicle_land_detected": 20,
        "vehicle_local_position": 192,
        "vehicle_local_position_groundtruth": 192,
        "vehicle_magnetometer": 33,
        "vehicle_rates_setpoint": 33,
        "vehicle_status": 78,
        "vehicle_thrust_setpoint": 28,
        "vehicle_torque_setpoint": 28,
    }
    assert_eq(TOPICS.len(), expect.len())
    for t in TOPICS {
        let id = w.subscribe(t)
        w.write_fields(id, {"timestamp": 5})
    }
    w.close()
    let log = _load(path)
    for m in log.of("D") {
        let id: int = _unpack("H", m.body, 0, 0)[0]
        assert_eq(m.body.len() - 2, expect[log.subs[id]])
    }
}

fn test_field_names_and_misuse() -> void {
    assert_eq(field_names("vehicle_land_detected").len(), 13)
    assert_eq(field_names("vehicle_land_detected")[4], "landed")
    let path = _path()
    let w = ULogWriter(path, 0)
    let id = w.subscribe("vehicle_land_detected")
    assert_eq(w.fields(id), field_names("vehicle_land_detected"))
    assert_throws(ValueError, || w.define("late", ["uint64_t timestamp"]))
    assert_throws(KeyError, || w.write_fields(id, {"timestamp": 1, "landedd": true}))
    assert_throws(KeyError, || w.subscribe("no_such_topic"))
    w.close()
    w.close()
    assert_throws(ValueError, || w.log(INFO, "late", 1))
    assert_eq(_load(path).of("D").len(), 0)
}

let _SIGNED = ["int8_t", "int16_t", "int32_t", "int64_t"]

fn _scalar(t: str, k: int) -> any {
    if t == "float" or t == "double" { return k + 0.5 }
    if t == "bool" { return k % 2 == 0 }
    if t == "char" { return 65 + k % 26 }
    if _SIGNED.contains(t) { return -(k + 1) }
    return k + 1
}

fn _sample_of(w: ULogWriter, fmt: Format, seed: int) -> dict[str, any] {
    let out: dict[str, any] = {}
    for (j, f) in fmt.named.enumerate() {
        let k = seed + j
        if f.name == "timestamp" {
            out[f.name] = 1000 + seed
        } elif not f.basic {
            let sub = w.formats[f.type_name]
            if f.count == 0 {
                out[f.name] = _sample_of(w, sub, k)
            } else {
                let items: list[any] = []
                for e in 0..f.count { items.push(_sample_of(w, sub, k + e)) }
                out[f.name] = items
            }
        } elif f.type_name == "char" and f.count > 0 {
            out[f.name] = f"c{k}"
        } elif f.count == 0 {
            out[f.name] = _scalar(f.type_name, k)
        } else {
            let items: list[any] = []
            for e in 0..f.count { items.push(_scalar(f.type_name, k + e)) }
            out[f.name] = items
        }
    }
    return out
}

fn _same(
    want: dict[str, any],
    got: dict[str, any],
    fmt: Format,
    w: ULogWriter,
    where: str
) -> void {
    for f in fmt.named {
        let label = f"{where}.{f.name}"
        if not f.basic {
            let sub = w.formats[f.type_name]
            if f.count == 0 {
                _same(want[f.name], got[f.name], sub, w, label)
            } else {
                for e in 0..f.count {
                    _same(want[f.name][e], got[f.name][e], sub, w, f"{label}[{e}]")
                }
            }
        } elif f.type_name == "char" and f.count > 0 {
            assert_eq(got[f.name].len(), f.count)
            assert_true(got[f.name].starts_with(want[f.name]), label)
        } elif f.type_name == "char" or f.type_name == "uint8_t" or f.type_name == "int8_t" {
            let raw = got[f.name]
            let have = if raw is bytes { raw.to_list() } else { raw }
            if f.type_name == "int8_t" and raw is bytes {
                assert_eq(have.map(|b| if b > 127 { b - 256 } else { b }), want[f.name], label)
            } else {
                assert_eq(have, want[f.name], label)
            }
        } else {
            assert_eq(got[f.name], want[f.name], label)
        }
    }
}

fn test_every_field_of_every_topic_round_trips() -> void {
    let path = _path()
    let w = ULogWriter(path, 0)
    w.define(
        "odd_types",
        [
            "uint64_t timestamp",
            "int64_t big",
            "int16_t[2] shorts",
            "int8_t[3] tiny",
            "int8_t one",
            "char letter",
            "char[6] word",
            "uint8_t[2] _padding0",
            "double last",
        ]
    )
    let names: list[str] = TOPICS.copy()
    names.push("odd_types")
    let want: dict[str, dict[str, any]] = {}
    for (i, t) in names.enumerate() {
        let id = w.subscribe(t)
        want[t] = _sample_of(w, w.formats[t], i * 3)
        w.write_fields(id, want[t])
    }
    w.close()
    let log = _load(path)
    for t in names {
        let rows = log.data(t)
        assert_eq(rows.len(), 1)
        _same(want[t], rows[0], w.formats[t], w, t)
    }
}
