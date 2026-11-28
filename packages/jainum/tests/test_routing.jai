#: Where a product runs depends on sizes and on what the program has done to
#: its operands, never on how fast the GPU drained: the same program asked
#: twice, once with a pause, routes the same way and gets the same answer.
import std.device as sched
import std.gpu as gpu
import std.gpu.host as accel
from std.test import assert_eq, assert_true
from std.time import Duration, sleep
from jainum.array import FLOAT32, NDArray, fill
from jainum.matmul import matmul, matmul_route

fn routes(pause_ms: int) -> list[any] {
    let a = NDArray([24, 16], FLOAT32)
    let b = NDArray([16, 8], FLOAT32)
    fill(a, 1.5)
    fill(b, 0.5)
    if pause_ms > 0 { sleep(Duration.from_millis(pause_ms)) }
    let tied = sched.resident(a.storage) or sched.resident(b.storage)
    let first = matmul(a, b).to_list()
    let again = matmul(a, b).to_list()
    a.free()
    b.free()
    return [tied, first, again]
}

fn test_a_pause_does_not_change_a_products_route() -> void {
    if not gpu.is_available() or not accel.available() { return }
    assert_eq(matmul_route(24, 16, 8), "host", "the size alone puts it on the CPU")
    let quick = routes(0)
    let paused = routes(50)
    assert_eq(quick[0], true, "operands just filled on the GPU are resident")
    assert_eq(paused[0], quick[0], "and still are after the GPU has had time to finish")
    assert_eq(paused[1], quick[1], "the answers agree")
    assert_eq(quick[1][0], 12.0, "and are right")
    assert_eq(quick[2], quick[1], "a second product over the same operands agrees too")
    assert_eq(sched.product_device(24, 16, 8, false), "cpu", "unresident operands go to the CPU")
    assert_eq(sched.product_device(24, 16, 8, true), "gpu", "resident ones stay on the GPU")
}
