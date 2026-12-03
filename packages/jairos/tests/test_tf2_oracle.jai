#: tf2 BufferCore replayed against ROS 2 Jazzy's tf2_py (tests/golden/tf2.json): values to 1e-9, messages and YAML exactly.
from std.io import read_file
from std.json import parse
from std.math import fabs
from std.test import assert_eq, assert_true
from jairos.msg.geometry_msgs import TransformStamped
from jairos.msg.std_msgs import Header
from jairos.tf2.buffer import BufferCore, make_stamp
from jairos.tf2.errors import TransformException

let _GOLDEN = "packages/jairos/tests/golden/tf2.json"

fn _num(v: any) -> float {
    if v is str { return float(v) }
    return float(v)
}

fn _apply(buf: BufferCore, op: dict[str, any]) -> void {
    if op["op"] == "clear" {
        buf.clear()
        return
    }
    let p = op["p"]
    let q = op["q"]
    let m = TransformStamped()
    m.header = Header(make_stamp(op["t"]), op["parent"])
    m.child_frame_id = op["child"]
    m.transform.translation.x = _num(p[0])
    m.transform.translation.y = _num(p[1])
    m.transform.translation.z = _num(p[2])
    m.transform.rotation.x = _num(q[0])
    m.transform.rotation.y = _num(q[1])
    m.transform.rotation.z = _num(q[2])
    m.transform.rotation.w = _num(q[3])
    buf.set_transform(m, op["auth"], op["static"])
}

fn _near(a: float, e: any) -> bool {
    let b = _num(e)
    if a != a or b != b { return a != a and b != b }
    if a == b { return true }
    return fabs(a - b) <= 1e-9
}

fn _same(m: TransformStamped, e: dict[str, any]) -> bool {
    let p = e["p"]
    let q = e["q"]
    let t = m.transform
    return m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec == e["t"] and
        _near(t.translation.x, p[0]) and
        _near(t.translation.y, p[1]) and
        _near(t.translation.z, p[2]) and
        _near(t.rotation.x, q[0]) and
        _near(t.rotation.y, q[1]) and
        _near(t.rotation.z, q[2]) and
        _near(t.rotation.w, q[3])
}

fn _show(m: TransformStamped) -> str {
    let t = m.transform
    return f"t={m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec} p=({t.translation.x}, {t.translation.y}, {t.translation.z}) q=({t.rotation.x}, {t.rotation.y}, {t.rotation.z}, {t.rotation.w})"
}

fn _query(buf: BufferCore, q: dict[str, any], expect: dict[str, any]) -> str {
    let kind = q["kind"]
    if kind == "yaml" or kind == "string" {
        let got = if kind == "yaml" { buf.all_frames_as_yaml() } else { buf.all_frames_as_string() }
        if got == expect["text"] { return "" }
        return f"{kind}:\n{got}\n!=\n{expect["text"]}"
    }
    if kind == "can" or kind == "can_adv" {
        let (ok, reason) = if kind == "can" {
            buf.can_transform_reason(q["target"], q["source"], q["t"])
        } else {
            buf.can_transform_full_reason(q["target"], q["tt"], q["source"], q["st"], q["fixed"])
        }
        if ok == expect["ok"] and reason == expect["reason"] { return "" }
        return f"{kind} got ({ok}, {repr(reason)}) want ({expect["ok"]}, {repr(expect["reason"])})"
    }
    try {
        if kind == "latest" {
            let t = buf.get_latest_common_time(q["target"], q["source"])
            if expect.has("t") and t == expect["t"] { return "" }
            return f"latest got {t} want {expect}"
        }
        let m = if kind == "lookup" {
            buf.lookup_transform(q["target"], q["source"], q["t"])
        } else {
            buf.lookup_transform_full(q["target"], q["tt"], q["source"], q["st"], q["fixed"])
        }
        if expect.has("p") and _same(m, expect) { return "" }
        return f"got {_show(m)} want {expect}"
    } catch e: TransformException {
        if expect.has("err") and
            (expect["err"] == "TransformException" or expect["err"] == str(type_of(e))) and
            expect["msg"] == e.message {
            return ""
        }
        return f"threw {type_of(e)}: {repr(e.message)} want {expect}"
    }
}

fn test_scenarios_match_tf2_py() -> void {
    let doc = parse(read_file(_GOLDEN))
    var failures: list[str] = []
    var checked = 0
    for s in doc["scenarios"] {
        let buf = BufferCore(s["cache_s"] * 1000000000)
        for op in s["ops"] { _apply(buf, op) }
        for entry in s["queries"] {
            checked += 1
            let why = _query(buf, entry["q"], entry["expect"])
            if why != "" { failures.push(f"[{s["name"]}] {entry["q"]}: {why}") }
        }
    }
    if failures.len() > 0 {
        print(f"{failures.len()} of {checked} queries differ; first {min(8, failures.len())}:")
        for i in 0..min(8, failures.len()) { print(failures[i]) }
    }
    assert_eq(failures.len(), 0)
    assert_true(checked > 500)
}
