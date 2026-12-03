#: tf2 BufferCore throughput on a 30-frame tree: lookups per second and transforms inserted per second.
#:
#:     ./jaithon run packages/jairos/bench/bench_tf2.jai
from jairos.msg.geometry_msgs import TransformStamped
from jairos.msg.std_msgs import Header
from jairos.msg.builtin_interfaces import Time
from jairos.tf2.buffer import BufferCore, make_stamp
from std.time import monotonic_ns

let _BUDGET_NS = 400000000

fn _msg(parent: str, child: str, t: int, k: int) -> TransformStamped {
    let m = TransformStamped()
    m.header = Header(make_stamp(t), parent)
    m.child_frame_id = child
    m.transform.translation.x = 0.1 * float(k)
    m.transform.rotation.z = 0.0998334166
    m.transform.rotation.w = 0.9950041653
    return m
}

fn _build() -> BufferCore {
    let buffer = BufferCore()
    for step in 0..20 {
        let t = 1000000000 + step * 50000000
        for i in 1..30 { buffer.set_transform(_msg(f"f{(i - 1) // 2}", f"f{i}", t, i), "bench") }
    }
    return buffer
}

fn _chain() -> BufferCore {
    let buffer = BufferCore()
    for step in 0..20 {
        let t = 1000000000 + step * 50000000
        for i in 1..30 { buffer.set_transform(_msg(f"c{i - 1}", f"c{i}", t, i), "bench") }
    }
    return buffer
}

fn _rate(label: str, run: fn() -> any) -> void {
    run()
    var count = 0
    let start = monotonic_ns()
    var elapsed = 0
    while elapsed < _BUDGET_NS {
        for _ in 0..200 { run() }
        count += 200
        elapsed = monotonic_ns() - start
    }
    let per_second = float(count) * 1e9 / float(elapsed)
    print(f"{label:<44} {per_second:>12.0f} /s  {1e9 / per_second / 1000.0:>8.2f} us")
}

fn main() {
    let buffer = _build()
    print(f"frames {buffer.frame_names().len()}, depth {buffer.ancestors("f29").len()}")
    _rate("lookup f29 -> f28, latest (time 0)", || buffer.lookup_transform("f28", "f29"))
    _rate(
        "lookup f29 -> f20 interpolated, depth 4",
        || buffer.lookup_transform("f20", "f29", 1520000000)
    )
    _rate(
        "lookup f29 -> f0 interpolated, full depth",
        || buffer.lookup_transform("f0", "f29", 1520000000)
    )
    _rate("lookup f29 -> f21 across branches", || buffer.lookup_transform("f21", "f29", 1520000000))
    _rate("lookup f29 -> f21 latest across branches", || buffer.lookup_transform("f21", "f29"))
    _rate(
        "advanced lookup via f0",
        || buffer.lookup_transform_full("f21", 1500000000, "f29", 1520000000, "f0")
    )
    _rate("can_transform", || buffer.can_transform("f21", "f29", 1520000000))
    let chain = _chain()
    print(f"chain of {chain.frame_names().len()} frames, depth {chain.ancestors("c29").len()}")
    _rate("chain lookup c29 -> c0 interpolated", || chain.lookup_transform("c0", "c29", 1520000000))
    _rate("chain lookup c29 -> c0 latest", || chain.lookup_transform("c0", "c29"))
    _rate("chain can_transform c29 -> c0", || chain.can_transform("c0", "c29", 1520000000))
    let msg = _msg("f0", "f1", 3000000000, 1)
    var stamp = 3000000000
    _rate("set_transform", fn() -> any {
        stamp += 1000000
        msg.header.stamp = make_stamp(stamp)
        return buffer.set_transform(msg, "bench")
    })
}
