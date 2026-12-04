#: Fused chains against the same ops flushed one at a time, to the bit.
import std.gpu as gpu
import std.math as math
from std.test import assert_eq, assert_throws, assert_true
from jainum.array import BOOL, FLOAT32, INT32, NDArray, f32_bits
from jainum.array.fuse import flush_pending, forget_lone_ops, fusion_enabled, fusion_stats
from jainum.array.fuse import set_fusion_floor
from jainum.manipulate import reshape, transpose
from jainum.reduce import sum
from jainum.ufunc import absolute, clip, equal, exp, greater, isnan, logical_and
from jainum.ufunc import maximum, minimum, not_equal, sqrt, subtract, where

fn ready() -> bool {
    forget_lone_ops()
    set_fusion_floor(0)
    return gpu.is_available() and fusion_enabled()
}

fn holding(shape: list[int], values: list[float], dtype: int = FLOAT32) -> NDArray {
    let a = NDArray(shape, dtype)
    a.upload(values)
    return a
}

fn spread(count: int, seed: int) -> list[float] {
    var out: list[float] = []
    var state = seed
    for _index in 0..count {
        state = (state * 1103515245 + 12345) % 2147483648
        out.push(float(state % 20001 - 10000) / 997.0)
    }
    return out
}

fn edges() -> list[float] {
    return [math.NAN, math.INF, -math.INF, -0.0, 0.0, 1.0, -1.0, 3.5, -2.5, 1.0e30, -1.0e-30, 7.0]
}

fn bits(a: NDArray) -> list[int] {
    return [f32_bits(value) for value in a.to_list()]
}

fn pause(stepwise: bool) -> void {
    if stepwise { flush_pending() }
}

fn fused_run() -> list[int] {
    flush_pending()
    forget_lone_ops()
    return fusion_stats()
}

fn arithmetic(stepwise: bool, a: NDArray, b: NDArray, c: NDArray) -> NDArray {
    let x = a * b
    pause(stepwise)
    let y = x + c
    pause(stepwise)
    let half = x * 0.5
    pause(stepwise)
    let z = y - half
    pause(stepwise)
    let w = z / b
    pause(stepwise)
    return subtract(w, 1.25)
}

fn special(stepwise: bool, a: NDArray, b: NDArray) -> NDArray {
    let x = a * b
    pause(stepwise)
    let same = equal(x, x)
    pause(stepwise)
    let differ = not_equal(x, x)
    pause(stepwise)
    let gone = x - x
    pause(stepwise)
    let top = maximum(x, gone)
    pause(stepwise)
    let low = minimum(top, a)
    pause(stepwise)
    let picked = where(isnan(low), same, low)
    pause(stepwise)
    let bounded = clip(picked, -5.0, null)
    pause(stepwise)
    return bounded + differ
}

fn saturating(stepwise: bool, a: NDArray) -> NDArray {
    let x = a * 1.0e9
    pause(stepwise)
    let y = x + 2000000000
    pause(stepwise)
    let truth = logical_and(greater(y, 0), y)
    pause(stepwise)
    return truth * 3
}

fn broadcasting(stepwise: bool, wide: NDArray, row: NDArray) -> NDArray {
    let x = wide + row
    pause(stepwise)
    let y = exp(x * 0.1)
    pause(stepwise)
    let z = maximum(y, row)
    pause(stepwise)
    return sqrt(absolute(z - 2.0))
}

fn assert_fused_since(before: list[int], what: str) -> void {
    flush_pending()
    assert_true(fusion_stats()[1] > before[1], f"{what} ran as a fused kernel")
}

fn assert_same(fused: NDArray, eager: NDArray, what: str) -> void {
    assert_eq(fused.shape, eager.shape, what)
    assert_eq(fused.dtype, eager.dtype, what)
    assert_eq(bits(fused), bits(eager), what)
}

fn test_arithmetic_chain_matches_the_eager_ops_bit_for_bit() -> void {
    if not ready() { return }
    let a = holding([1027], spread(1027, 1))
    let b = holding([1027], spread(1027, 2))
    let c = holding([1027], spread(1027, 3))
    arithmetic(false, a, b, c)
    flush_pending()
    let before = fused_run()
    let fused = arithmetic(false, a, b, c)
    flush_pending()
    let after = fusion_stats()
    let eager = arithmetic(true, a, b, c)
    assert_same(fused, eager, "a * b + c and friends")
    assert_eq([after[1] - before[1], after[2] - before[2]], [1, 6], "the fused run is one kernel")
}

fn test_special_values_survive_fusion() -> void {
    if not ready() { return }
    var left = edges()
    var right = edges()
    right.reverse()
    let a = holding([12], left)
    let b = holding([12], right)
    special(false, a, b)
    flush_pending()
    let before = fused_run()
    let fused = special(false, a, b)
    assert_fused_since(before, "the special chain")
    assert_same(fused, special(true, a, b), "NaN, inf and -0")
}

fn test_integer_saturation_and_bools_survive_fusion() -> void {
    if not ready() { return }
    let a = holding([9], [-3.0, -2.0, -1.0, 0.0, 0.4, 0.5, 1.0, 2.0, 3.0], INT32)
    saturating(false, a)
    flush_pending()
    let before = fused_run()
    let fused = saturating(false, a)
    assert_fused_since(before, "the saturating chain")
    let eager = saturating(true, a)
    assert_same(fused, eager, "int32 saturation")
    assert_eq(fused.dtype, INT32)
}

fn test_broadcast_rows_and_scalars_survive_fusion() -> void {
    if not ready() { return }
    let wide = holding([6, 8], spread(48, 4))
    let row = holding([8], spread(8, 5))
    broadcasting(false, wide, row)
    flush_pending()
    let before = fused_run()
    let fused = broadcasting(false, wide, row)
    assert_fused_since(before, "the broadcast chain")
    assert_same(fused, broadcasting(true, wide, row), "a row per row")
}

fn test_a_freed_intermediate_is_skipped_and_not_leaked() -> void {
    if not ready() { return }
    let a = holding([64], spread(64, 6))
    let b = holding([64], spread(64, 7))
    let before = gpu.live_buffers()
    for _round in 0..2 {
        let x = a * b
        let y = x + a
        x.free()
        let z = exp(y)
        y.free()
        let product = a * b
        flush_pending()
        let total = product + a
        flush_pending()
        let expected = exp(total)
        assert_eq(bits(z), bits(expected))
        for held in [z, product, total, expected] { held.free() }
    }
    assert_eq(gpu.live_buffers(), before, "nothing leaks")
}

fn test_a_freed_input_raises_at_the_call() -> void {
    if not ready() { return }
    let a = holding([8], spread(8, 8))
    let x = a * 2.0
    let y = x + 1.0
    x.free()
    assert_throws(RuntimeError, || y + x, "x was freed")
    a.free()
    assert_throws(RuntimeError, || exp(a), "a was freed")
}

fn test_errors_raise_at_the_call_with_work_pending() -> void {
    if not ready() { return }
    let a = holding([8], spread(8, 9))
    let b = holding([5], spread(5, 10))
    let x = a * 3.0
    assert_throws(ValueError, || x + b, "8 against 5")
    let y = x + 1.0
    flush_pending()
    let z = a * 3.0
    flush_pending()
    let expected = z + 1.0
    assert_eq(bits(y), bits(expected))
}

fn test_raw_reads_and_writes_see_pending_work() -> void {
    if not ready() { return }
    let a = holding([4], [1.0, 2.0, 3.0, 4.0])
    let x = a + 1.0
    let y = x * 2.0
    assert_eq(y.storage.download(0, 4), [4.0, 6.0, 8.0, 10.0])
    let z = a * 10.0
    a.upload([0.0, 0.0, 0.0, 0.0])
    assert_eq(z.to_list(), [10.0, 20.0, 30.0, 40.0])
}

fn test_a_view_of_pending_work_reads_it() -> void {
    if not ready() { return }
    let a = holding([2, 4], spread(8, 11))
    let x = a * a
    let flat = reshape(x, [8])
    let y = flat + 1.0
    let square = a * a
    flush_pending()
    let expected = reshape(square, [8]) + 1.0
    assert_eq(bits(y), bits(expected))
    let column = transpose(x) + 0.0
    assert_eq(column.shape, [4, 2])
}

fn test_a_reduction_reads_the_fused_chain() -> void {
    if not ready() { return }
    let a = holding([1000], spread(1000, 12))
    let b = holding([1000], spread(1000, 13))
    let total = sum(exp(a * 0.01) * b).item()
    var expected = 0.0
    let left = exp(a * 0.01)
    flush_pending()
    let product = left * b
    flush_pending()
    for value in product.to_list() { expected += value }
    assert_true(
        math.fabs(total - expected) <= 1.0e-3 * (1.0 + math.fabs(expected)),
        "sum of a chain"
    )
}

fn dividing(stepwise: bool, a: NDArray, b: NDArray) -> NDArray {
    let x = a / 3.0
    pause(stepwise)
    let y = x / b
    pause(stepwise)
    return y * 7.0
}

fn test_division_by_a_scalar_survives_fusion() -> void {
    if not ready() { return }
    let a = holding([515], spread(515, 14))
    let b = holding([515], spread(515, 15))
    let ints = holding([515], spread(515, 16), INT32)
    dividing(false, a, b)
    dividing(false, ints, b)
    flush_pending()
    let before = fused_run()
    let fused = dividing(false, a, b)
    let fused_ints = dividing(false, ints, b)
    assert_fused_since(before, "the division chain")
    assert_same(fused, dividing(true, a, b), "float / 3.0")
    assert_same(fused_ints, dividing(true, ints, b), "int32 / 3")
}

fn test_a_transposed_view_of_pending_work_reads_it() -> void {
    if not ready() { return }
    let a = holding([3, 4], spread(12, 17))
    let x = a * a
    let column = transpose(x) + 0.5
    let square = a * a
    flush_pending()
    let expected = transpose(square) + 0.5
    assert_eq(bits(column), bits(expected))
}

fn test_a_view_of_a_freed_pending_result_raises() -> void {
    if not ready() { return }
    let a = holding([8], spread(8, 18))
    let x = a * 2.0
    let view = reshape(x, [2, 4])
    let y = x + 1.0
    x.free()
    assert_throws(RuntimeError, || view.to_list(), "the storage went with x")
    assert_eq(y.shape, [8])
}
