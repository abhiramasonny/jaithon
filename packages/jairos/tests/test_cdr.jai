#: CDR bytes against what rclpy and the ROS 2 Jazzy rmw serializer produce (tests/golden/cdr.json):
#: hand-picked messages with every kind of field, and every interface type default-constructed.
from jairos.msg import PACKAGES
from jairos.registry import lookup
from jairos.typedesc import parse_fields
from jairos.idl.gen import py_name
from std.io import read_file
from std.json import parse
from std.test import assert_eq, assert_true

let _GOLDEN = "packages/jairos/tests/golden/cdr.json"

fn _shape(type_id: int) -> int { return type_id // 48 }

fn _build(name: str, value: any) -> any {
    let cls = lookup(name)
    let obj = cls()
    for f in parse_fields(name, cls.FIELDS).fields {
        if not value.has(f.name) { continue }
        let v = value[f.name]
        let shape = _shape(f.type_id)
        let base = f.type_id - shape * 48
        var out: any = v
        if base == 1 {
            out = if shape == 0 { _build(f.nested, v) } else { v.map(|e| _build(f.nested, e)) }
        } elif shape > 0 and (base == 3 or base == 16 or base == 13) {
            out = __prim__.bytes_new(v)
        }
        __prim__.obj_set_field(obj, py_name(f.name), out)
    }
    return obj
}

fn _golden() -> any { return parse(read_file(_GOLDEN)) }

fn test_recipes_encode_to_the_bytes_rclpy_writes() -> void {
    for r in _golden()["recipes"] {
        let message = _build(r["type"], r["value"])
        assert_eq(message.to_cdr().hex(), r["cdr"], r["name"])
    }
}

fn test_recipes_decode_and_reencode_to_the_same_bytes() -> void {
    for r in _golden()["recipes"] {
        let cls = lookup(r["type"])
        let wire = __prim__.bytes_from_hex(r["cdr"])
        let message = cls.from_cdr(wire)
        assert_eq(message.to_cdr().hex(), r["cdr"], r["name"])
        assert_true(
            message == _build(r["type"], r["value"]) or r["name"].contains("float"),
            r["name"]
        )
    }
}

fn test_every_default_constructed_type_matches() -> void {
    assert_true(PACKAGES.len() > 20)
    let golden = _golden()["defaults"]
    var count = 0
    for name in sorted(golden.keys()) {
        let cls = lookup(name)
        assert_eq(cls().to_cdr().hex(), golden[name], name)
        assert_eq(cls.from_cdr(__prim__.bytes_from_hex(golden[name])), cls(), name)
        count += 1
    }
    assert_true(count >= 300)
}

fn test_native_round_trips_every_recipe() -> void {
    for r in _golden()["recipes"] {
        let message = _build(r["type"], r["value"])
        let cls = lookup(r["type"])
        assert_eq(cls.from_native(message.to_native()).to_native(), message.to_native(), r["name"])
    }
}
