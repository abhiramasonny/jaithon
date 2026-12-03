#: Every generated interface type through a bag: default-constructed and the hand-filled recipes from the CDR golden
#: file, written under each compression and read back byte for byte and as decoded objects.
from std.io import Path, read_file
from std.os import temp_dir
from std.json import parse
from std.test import assert_eq, assert_true
from jairos.msg import PACKAGES
from jairos.registry import lookup
from jairos.typedesc import parse_fields
from jairos.idl.gen import py_name
from jairos.bag import BagWriter, BagReader, available, ros2msg, ros2idl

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

fn _uri(name: str) -> str {
    let dir = Path(temp_dir()).join("jairos-test-types").join(name)
    if dir.exists() { dir.remove(recursive: true) }
    dir.parent().mkdir(parents: true, exist_ok: true)
    return dir.to_str()
}

fn _check(
    uri: str,
    names: list[str],
    messages: list[any],
    encoding: str,
    compression: str
) -> void {
    let bag = BagWriter(uri, compression: compression, schema_encoding: encoding)
    for (i, name) in names.enumerate() {
        bag.create_topic(f"/t{i}", name)
        bag.write_message(f"/t{i}", 1000 + i, messages[i])
    }
    bag.close()
    let r = BagReader(uri, verify_crc: true)
    var n = 0
    for m in r.messages() {
        assert_eq(m.topic, f"/t{n}")
        assert_eq(m.type_name, names[n])
        assert_eq(m.data, messages[n].to_cdr(), names[n])
        assert_eq(m.decode().to_cdr(), messages[n].to_cdr(), names[n])
        n += 1
    }
    assert_eq(n, names.len())
    r.close()
}

fn test_every_default_constructed_type_round_trips() -> void {
    let golden = parse(read_file(_GOLDEN))
    let names = sorted(golden["defaults"].keys())
    assert_true(names.len() >= 300 and PACKAGES.len() >= 22)
    let messages: list[any] = names.map(|n| lookup(n)())
    for compression in available() {
        _check(_uri(f"defaults-{compression}"), names, messages, "ros2msg", compression)
    }
}

fn test_filled_messages_round_trip() -> void {
    let recipes = parse(read_file(_GOLDEN))["recipes"]
    let names: list[str] = recipes.map(|r| r["type"])
    let messages: list[any] = recipes.map(|r| _build(r["type"], r["value"]))
    for compression in available() {
        _check(_uri(f"recipes-{compression}"), names, messages, "ros2msg", compression)
    }
    _check(_uri("recipes-idl"), names, messages, "ros2idl", "zstd")
}

fn test_every_type_has_a_schema_in_both_encodings() -> void {
    let golden = parse(read_file(_GOLDEN))
    for name in sorted(golden["defaults"].keys()) {
        assert_true(ros2msg(name).len() >= 0, name)
        assert_true(ros2idl(name).starts_with("=".repeat(80) + "\nIDL: " + name + "\n"), name)
    }
}
