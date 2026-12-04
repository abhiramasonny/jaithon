#: Cost of `ULogWriter.write` and `write_fields` per sample. Run: ./jaithon run packages/jaipx4/harness/ulog/bench.jai -- OUT.ulg [N]
from std.time.precise import monotonic_ns
from std.os import argv as os_argv
from jaipx4.ulog import ULogWriter

fn _report(label: str, t0: int, n: int) -> void {
    let ns = (monotonic_ns() - t0) / n
    print(f"{label}: {ns} ns per sample")
}

fn main() -> void {
    let argv: list[str] = []
    for a in os_argv() {
        if not a.ends_with(".jai") and a != "--" { argv.push(a) }
    }
    let path = if argv.len() > 0 { argv[0] } else { "/tmp/jaipx4-ulog-bench.ulg" }
    let n = if argv.len() > 1 { argv[1].to_int() ?? 200000 } else { 200000 }
    let w = ULogWriter(path, 0)
    let fields: list[str] = ["uint64_t timestamp"]
    for k in 0..25 { fields.push(f"float f{k}") }
    fields.push("float[3] v")
    fields.push("uint32_t counter")
    fields.push("uint8_t mode")
    fields.push("bool ok")
    fields.push("uint8_t[5] _padding0")
    w.define("bench30", fields)
    let id = w.subscribe("bench30")
    let lp = w.subscribe("vehicle_local_position")
    let values: list[any] = [0]
    for k in 0..25 { values.push(0.5 * k) }
    values.push([1.0, 2.0, 3.0])
    values.push(7)
    values.push(2)
    values.push(true)
    var t0 = monotonic_ns()
    for i in 0..n {
        values[0] = i * 4000
        w.write(id, values)
    }
    _report("write, 30 fields", t0, n)
    let d: dict[str, any] = {
        "timestamp": 0,
        "x": 1.0,
        "y": 2.0,
        "z": -3.0,
        "vx": 0.1,
        "vy": 0.2,
        "vz": 0.3,
    }
    d["xy_valid"] = true
    d["z_valid"] = true
    d["heading"] = 0.5
    d["ref_lat"] = 47.39
    d["ref_lon"] = 8.54
    t0 = monotonic_ns()
    for i in 0..n {
        d["timestamp"] = n * 4000 + i * 4000
        w.write_fields(lp, d)
    }
    _report("write_fields, vehicle_local_position (53 fields, 11 given)", t0, n)
    t0 = monotonic_ns()
    w.close()
    print(f"close: {(monotonic_ns() - t0) / 1000} us, {w.written} bytes")
}
