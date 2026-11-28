#: Tests for jainum's products.
import std.gpu as gpu
import std.gpu.host as accel
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jainum.array import BOOL, FLOAT32, INT32, NDArray, element_count, sl
from jainum.manipulate import transpose
from jainum.ufunc import add
from jainum.matmul import cross, dot, einsum, inner, kron, matmul, matmul_route, matrix_power, outer, set_host_products, tensordot, vdot

fn have_gpu() -> bool { return gpu.is_available() }

#: Values that are not a ramp: a ramp makes a product whose rows differ by a
#: constant, which hides an index mistake in the middle of a tile.
fn spread(shape: list[int], seed: int) -> NDArray {
    let total = element_count(shape)
    let a = NDArray(shape, FLOAT32)
    var values: list[float] = []
    var state = seed
    for _index in 0..total {
        state = (state * 1103515245 + 12345) % 32768
        values.push(float(state % 17) - 8.0)
    }
    a.upload(values)
    return a
}

#: Whether a small product runs on the CPU follows the program, not how far
#: the device has got: an operand a kernel wrote stays pending however long
#: the host waits before asking, until the host reads it back. A product of
#: it gives the same bits whether it was asked for at once or after a pause.
fn test_the_host_route_is_chosen_from_the_program_alone() -> void {
    if not have_gpu() { return }
    let a = spread([24, 24], 11)
    let b = spread([24, 24], 12)
    defer { a.free() }
    defer { b.free() }
    assert_true(not accel.pending(a.storage), "an upload is not pending")
    var first: list[float] = []
    for round in 0..6 {
        let x = add(a, b)
        assert_true(accel.pending(x.storage), "a kernel's output is pending")
        if round % 2 == 1 {
            var spin = 0
            for step in 0..200000 { spin += step }
            assert_true(spin > 0)
        }
        assert_true(accel.pending(x.storage), f"still pending after a pause, round {round}")
        let c = matmul(x, b)
        let got = c.to_list()
        assert_true(not accel.pending(c.storage), "read back, it is no longer pending")
        if round == 0 { first = got } else { assert_eq(got, first, f"round {round}") }
        c.free()
        x.free()
    }
    let _seen = a.to_list()
    let settled = matmul(a, b)
    assert_true(not accel.pending(settled.storage), "a CPU product is not GPU work")
    settled.free()
}
