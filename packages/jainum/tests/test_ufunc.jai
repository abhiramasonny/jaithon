#: Tests for jainum's elementwise ufuncs.
#:
#: Every device answer is checked against the definition of the operation
#: computed a second time on the host — `std.math` for the transcendentals,
#: plain arithmetic for the rest — and never against a number this module once
#: printed. A golden number would pass whichever of the two dispatch paths
#: happened to produce it, and the two paths are the whole risk here: a
#: contiguous call and a strided one run different kernels over different
#: index arithmetic, and only one of them is exercised by a fresh array.
#: `test_both_dispatch_paths_answer_the_same` is the test that exists for
#: that, and it is the one to read first when a ufunc goes wrong.
#:
#: Tolerances are relative and per element. `exp` over [-8, 8] spans six
#: orders of magnitude, and a bound scaled to the largest entry would let
#: every small one through unchecked. float32 carries about seven digits, so
#: 2e-5 relative is a real bound for a single transcendental and 1e-6 is one
#: for an operation that only moves bits.
#:
#: NaN is asserted with `value != value` rather than `assert_near`, which
#: refuses a NaN on either side by design, and it is *built* with `math.NAN`
#: rather than with `0.0 / 0.0`: dividing by a float zero raises
#: `DivisionByZeroError` in Jaithon, exactly as it raises `ZeroDivisionError`
#: in Python. Only the array elements ever hold a NaN, never a host
#: expression that made one.
import std.gpu as gpu
import std.math as math
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jainum.array import BOOL, COMPLEX64, FLOAT32, INT32, NDArray, element_count, sl
from jainum.ufunc import absolute, add, angle, arccos, arccosh, arcsin, arcsinh
from jainum.ufunc import arctan, arctan2, arctanh, bitwise_and, bitwise_invert
from jainum.ufunc import bitwise_or, bitwise_xor, cbrt, ceil, clip, copysign, cos
from jainum.ufunc import cosh, deg2rad, degrees, divide, equal, exp, exp2, expm1
from jainum.ufunc import floor, floor_divide, fmax, fmin, fmod, greater
from jainum.ufunc import greater_equal, hypot, invert, isclose, isfinite, isinf
from jainum.ufunc import isnan, left_shift, less, less_equal, log, log10, log1p
from jainum.ufunc import log2, logaddexp, logical_and, logical_not, logical_or
from jainum.ufunc import logical_xor, maximum, minimum, mod, multiply, nan_to_num
from jainum.ufunc import negative, not_equal, positive, power, rad2deg, radians
from jainum.ufunc import reciprocal, remainder, right_shift, rint, round, sign
from jainum.ufunc import sin, sinh, sqrt, square, subtract, tan, tanh, true_divide
from jainum.ufunc import trunc, where

fn have_gpu() -> bool { return gpu.is_available() }

fn is_nan(value: float) -> bool { return value != value }

fn magnitude(value: float) -> float { return if value < 0.0 { -value } else { value } }

#: `std.math` ships no `fmax`/`fmin`, and every operand these two are handed
#: here is finite, so the plain comparison is the whole of the IEEE rule.
fn larger(a: float, b: float) -> float { return if a > b { a } else { b } }

fn smaller(a: float, b: float) -> float { return if a < b { a } else { b } }

fn holding(shape: list[int], values: list[float], dtype: int = FLOAT32) -> NDArray {
    let a = NDArray(shape, dtype)
    a.upload(values)
    return a
}

#: A deterministic spread with no pattern a kernel could accidentally agree
#: with, scaled into `[-half, half]`.
#:
#: Every value is a multiple of 1/64, which float32 holds exactly, so the
#: uploaded copy and the host reference start from the same number and any
#: difference that follows belongs to the operation.
fn spread(count: int, half: float) -> list[float] {
    var out = [0.0 for _index in 0..count]
    var state = 7919
    for index in 0..count {
        state = (state * 1103515245 + 12345) % 2147483648
        out[index] = float(state % 2048 - 1024) / 1024.0 * half
    }
    return out
}

#: Fail unless every element agrees with the host reference.
#:
#: `atol` is a floor under the relative bound, not a second test: a true zero
#: has no relative neighbourhood, and `sin` near a multiple of pi answers a
#: number whose every digit is cancellation.
fn assert_each_near(
    actual: list[float],
    expected: list[float],
    rtol: float,
    atol: float,
    what: str
) -> void {
    assert_eq(actual.len(), expected.len(), f"{what}: length")
    for index in 0..actual.len() {
        let bound = atol + rtol * magnitude(expected[index])
        assert_near(actual[index], expected[index], bound, f"{what} at {index}")
    }
}

#: The unaries whose host reading is a `std.math` call of the same shape,
#: grouped by the domain each is defined on.
#:
#: A table rather than one test apiece for the same reason the module itself
#: is a table: a row is the whole cost of covering a new ufunc, and a suite
#: that costs more than that per operation ends up covering half of them.
fn general_unaries() -> list[tuple[str, fn(NDArray) -> NDArray, fn(float) -> float]] {
    return [
        ("negative", negative, |x| -x),
        ("absolute", absolute, math.fabs),
        ("sign", sign, math.sign),
        ("square", square, |x| x * x),
        ("cbrt", cbrt, math.cbrt),
        ("exp", exp, math.exp),
        ("exp2", exp2, math.exp2),
        ("expm1", expm1, math.expm1),
        ("sin", sin, math.sin),
        ("cos", cos, math.cos),
        ("tan", tan, math.tan),
        ("arctan", arctan, math.atan),
        ("sinh", sinh, math.sinh),
        ("cosh", cosh, math.cosh),
        ("tanh", tanh, math.tanh),
        ("arcsinh", arcsinh, math.asinh),
        ("deg2rad", deg2rad, math.radians),
        ("rad2deg", rad2deg, math.degrees),
        ("floor", floor, math.floor),
        ("ceil", ceil, math.ceil),
        ("trunc", trunc, math.trunc),
    ]
}

fn positive_unaries() -> list[tuple[str, fn(NDArray) -> NDArray, fn(float) -> float]] {
    return [
        ("reciprocal", reciprocal, |x| 1.0 / x),
        ("sqrt", sqrt, math.sqrt),
        ("log", log, math.ln),
        ("log2", log2, math.log2),
        ("log10", log10, math.log10),
        ("log1p", log1p, math.log1p),
    ]
}

fn unit_unaries() -> list[tuple[str, fn(NDArray) -> NDArray, fn(float) -> float]] {
    return [
        ("arcsin", arcsin, math.asin),
        ("arccos", arccos, math.acos),
        ("arctanh", arctanh, math.atanh),
    ]
}

fn check_unary_table(
    table: list[tuple[str, fn(NDArray) -> NDArray, fn(float) -> float]],
    values: list[float]
) -> void {
    let a = holding([values.len()], values)
    defer { a.free() }
    for (name, device, host) in table {
        let got = device(a)
        defer { got.free() }
        assert_each_near(got.to_list(), values.map(host), 2.0e-5, 1.0e-6, name)
    }
}

fn test_the_general_unaries_match_the_host_library() -> void {
    if not have_gpu() { return }
    check_unary_table(general_unaries(), spread(97, 3.0))
}

#: The structural test this file exists for.
#:
#: A transpose, a reversed slice and a broadcast all leave the contiguous fast
#: path and go through `layout_buffer` and the divmod walk. Their answers must
#: be the answers the fast path gives for the same values, element for
#: element and bit for bit — an approximate agreement would hide an index that
#: is off by a stride.
#: A transposed view, built from `view` rather than borrowed from
#: `manipulate`: this file may only lean on `array`, and a swapped pair of
#: strides is the whole of a transpose anyway.
fn transposed(a: NDArray) -> NDArray {
    return a.view([a.shape[1], a.shape[0]], [a.strides[1], a.strides[0]], a.offset)
}
