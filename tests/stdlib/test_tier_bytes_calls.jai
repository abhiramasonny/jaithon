#: Typed tier: bytes passed to a function compiled code calls directly stay intact, and an
#: out-of-range bytes index there raises the interpreter's bytes message.
from jaithon.tier import compile_fn
from std.test import assert_eq, assert_true

fn _sum_to(b: bytes, n: int) -> int {
    if n <= 0 { return 0 }
    return int(b[n - 1]) + _sum_to(b, n - 1)
}

fn _at(b: bytes, n: int, k: int) -> int {
    if n <= 0 { return int(b[k]) }
    return _at(b, n - 1, k)
}

fn _here() -> str {
    let exe: str = __prim__.os_argv()[0]
    let cut = exe.rfind("/") ?? -1
    let root = if cut < 0 { "." } else { exe[:cut] }
    return f"{root}/tests/stdlib/test_tier_bytes_calls.jai"
}

fn test_bytes_survive_direct_calls() -> void {
    let sum_to = compile_fn(_here(), "_sum_to", _sum_to)
    let b = bytes("0123456789abcdefghij")
    let calls = __prim__.tier_stats()[0]
    var total = 0
    for _ in 0..50 { total += sum_to(b, 16) }
    assert_eq(__prim__.tier_stats()[0], calls + 50)
    assert_eq(b, bytes("0123456789abcdefghij"))
    assert_eq(total, 50 * 1122)
}

fn test_bytes_index_message_from_direct_callee() -> void {
    let at = compile_fn(_here(), "_at", _at)
    let b = bytes("abc")
    var msg = ""
    try {
        at(b, 3, 7)
    } catch e: IndexError {
        msg = e.message
    }
    assert_true(msg.starts_with("bytes index 7"))
}
