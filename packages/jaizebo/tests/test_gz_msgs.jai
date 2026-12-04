#: The gz-msgs codec against goldens from the real gz.msgs10 bindings: encoding bytes, decoding and text format.
from std.io import read_file
from std.json import parse as parse_json
from std.math import INF, NAN
from std.test import assert_eq, assert_true
from jaizebo.gz.gzmsgs import GzMsg, encode, decode, to_text, msg_def, full_name, T_MESSAGE

let _GOLDEN = "packages/jaizebo/tests/golden/gz/msgs.json"

fn _value(v: any) -> any {
    if v is dict {
        if v.has("float") {
            let s: str = v["float"]
            if s == "nan" { return NAN }
            if s == "inf" { return INF }
            if s == "-inf" { return -INF }
            return s.to_float() ?? 0.0
        }
        if v.has("hex") { return __prim__.bytes_from_hex(v["hex"]) }
        if v.has("i64") { return (v["i64"] ?? "0").to_int() ?? 0 }
    }
    return v
}

fn _build(type_name: str, fields: dict[str, any]) -> GzMsg {
    let m = GzMsg(type_name)
    let d = msg_def(type_name)
    for (name, v) in fields.items() {
        let fd = d.by_name[name]
        if fd.kind == T_MESSAGE {
            if fd.repeated {
                for x in v { let _a = m.add(name, _build(fd.type_name, x)) }
            } else {
                let _m = m.set(name, _build(fd.type_name, v))
            }
        } elif fd.repeated {
            let _m = m.set(name, v.map(|x| _value(x)))
        } else {
            let _m = m.set(name, _value(v))
        }
    }
    return m
}

fn _cases() -> list[any] { return parse_json(read_file(_GOLDEN)) }

fn test_encode_matches_gz_bindings() {
    for c in _cases() {
        let m = _build(c["type"], c["fields"])
        assert_eq(encode(m).hex(), c["hex"], c["type"])
    }
}

fn test_text_matches_debug_string() {
    for c in _cases() {
        let m = _build(c["type"], c["fields"])
        assert_eq(to_text(m), c["text"], c["type"])
    }
}

fn test_decode_round_trips() {
    for c in _cases() {
        let raw = __prim__.bytes_from_hex(c["hex"])
        let m = decode(c["type"], raw)
        assert_eq(to_text(m), c["text"], c["type"])
        assert_eq(encode(m).hex(), c["hex"], c["type"])
    }
}

fn test_names_and_defaults() {
    assert_eq(full_name("Pose"), "gz.msgs.Pose")
    assert_eq(full_name("gz::msgs::Twist"), "gz.msgs.Twist")
    assert_eq(full_name("ignition.msgs.Clock"), "gz.msgs.Clock")
    assert_eq(full_name(".gz.msgs.Discovery.Publisher"), "gz.msgs.Discovery.Publisher")
    let p = GzMsg("Pose")
    assert_eq(p.get("name"), "")
    assert_eq(p["position"]["x"], 0.0)
    assert_true(not p.has("position"))
    p.msg("position").set("x", 1.0)
    assert_true(p.has("position"))
    assert_eq(decode("gz.msgs.Pose", encode(p)).get("position").get("x"), 1.0)
}

fn test_unknown_fields_are_skipped() {
    let raw = encode(GzMsg("gz.msgs.Pose", {"name": "x", "id": 4}))
    let extra = __prim__.bytes_join([raw, __prim__.bytes_from_hex("f8ff0301")])
    let m = decode("gz.msgs.Pose", extra)
    assert_eq(m.get("name"), "x")
    assert_eq(m.get("id"), 4)
}
