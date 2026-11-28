#: Elementwise ufuncs: the unary maths, the broadcasting binaries, the
#: comparisons, and the three-operand selectors.
#:
#: Every kernel here is generated from a table of `(name, Metal expression,
#: result kind)`, the way jaitensor's `elementwise_kernels` builds its own.
#: Adding a ufunc is a table row: the generator folds the expression into two
#: entry points and the host side looks its result rule up by name. The
#: alternative — one kernel switching on an opcode — was measured in
#: jaitensor and lost badly, because a shared body is register-allocated for
#: the worst branch in it and the occupancy of every other branch collapses.
#:
#: Two dispatch paths per op, never one:
#:
#: - a contiguous same-shape fast path, which takes a flat `constant uint&
#:   count` and no metadata at all. It moves a `float4` per thread and falls
#:   back to a scalar tail for the last one to three elements, so a run that
#:   does not divide by four costs one ragged thread rather than a second
#:   kernel. This is what almost every call takes.
#: - the general path through `layout_buffer`, which walks arbitrary strides
#:   and therefore pays a division per axis. A slice, a transpose, a flip and
#:   a broadcast all arrive here.
#:
#: The split exists because the walk is the whole cost. The device has no
#: integer divide; `nf_walk2` and friends take one quotient per axis and
#: recover the index by subtraction rather than issuing a division and a
#: modulo apiece, and they walk every operand in a single pass so a binary
#: dispatch divides once per axis instead of three times. Even so the fast
#: path is worth having: it issues no divisions and reads four floats a
#: thread.
#:
#: There is no threadgroup tiling anywhere in this file, and there should not
#: be: an elementwise op reads each input slot exactly once, so neighbouring
#: threads share nothing and a staging copy through threadgroup memory would
#: be pure overhead. The tiling rule applies to windowed kernels, not these.
#:
#: Complex policy: this module is complex-aware for `absolute` and `angle`
#: only, plus the four arithmetic ops, which are re-exported from `NDArray`'s
#: operators rather than compiled a second time. Every other entry point
#: calls `require_real` first — a lane count of two would double every
#: generated kernel to serve a handful of operations that have no complex
#: reading anyway.
#:
#: Reductions live in `reduce` — `allclose` and `array_equal` included, since
#: both are folds over a comparison rather than comparisons themselves — and
#: `nonzero` and the search form of `where` live in `index`.
from .array import BOOL, COMPLEX64, FLOAT32, INT32
from .array import CAST_BOOL, CAST_NONE, CAST_ROUND
from .array import OP_ADD, OP_DIV, OP_MUL, OP_SUB
from .array import NDArray, binary_arith, broadcast_shapes
from .array import dtype_is_complex, dtype_is_integer, dtype_max, dtype_min, dtype_name
from .array import f32_bits, is_trailing, kernel_of, layout_buffer, promote, require_real
from std.gpu import Buffer
from .array.fuse import deferring, elementwise, set_fused_base
from .ufunc.source import KIND_KEEP, KIND_FLOAT, KIND_BOOL, KIND_INT, SOURCE, KINDS
from .ufunc.source import EXPRESSIONS, FUSED_BASE
export { KIND_KEEP, KIND_FLOAT, KIND_BOOL, KIND_INT }

set_fused_base(FUSED_BASE)

let _VALUE = ["value"]
let _AB = ["a", "b"]
let _ABC = ["a", "b", "c"]
let _DENSE = [1]
let _ZERO = [0]
let _ZEROS = [0, 0]
let _ZEROS3 = [0, 0, 0]
let _NONE: list[int] = []

#: An infinity, which is what an open `clip` bound is.
let _INF = 1.0e308 * 10.0

#: The dtype an entry produces from its operands' promotion.
fn _kind_dtype(left: int, right: int, entry: str) -> int {
    let kind = KINDS.get(entry, KIND_KEEP)
    if kind == KIND_BOOL { return BOOL }
    let out = promote(left, right)
    if kind == KIND_INT {
        if not dtype_is_integer(out) {
            throw TypeError(f"{entry} needs an integer dtype, not {dtype_name(out)}")
        }
        return out
    }
    if kind == KIND_FLOAT and dtype_is_integer(out) { return FLOAT32 }
    return out
}

fn _conversions() -> list[tuple[int, int, int]] {
    var out: list[tuple[int, int, int]] = []
    for dtype in 0..=COMPLEX64 {
        var mode = CAST_NONE
        if dtype == BOOL {
            mode = CAST_BOOL
        } elif dtype_is_integer(dtype) {
            mode = CAST_ROUND
        }
        out.push((mode, f32_bits(dtype_min(dtype)), f32_bits(dtype_max(dtype))))
    }
    return out
}

#: What each destination dtype asks of a generated kernel: the conversion
#: mode, and the bits of the two bounds it saturates against.
#:
#: Built once and indexed, rather than derived per dispatch. `f32_bits` walks
#: a `frexp` and a mantissa rounding that can carry into the exponent, and
#: running it twice in front of every elementwise launch to rediscover bounds
#: that six dtypes exhaust is host work standing between the caller and the
#: GPU. The three travel together because they are one rule: a kernel handed
#: `CAST_ROUND` with another dtype's bounds would round correctly into the
#: wrong range.
let CONVERSIONS = _conversions()

fn _as_float(value: any) -> float {
    if value is bool { return if value { 1.0 } else { 0.0 } }
    if value is int { return float(value) }
    if value is float { return value }
    throw TypeError(f"expected a number or an NDArray, got {type_of(value)}")
}

#: The dtype a bare Jaithon number contributes, from its own type and not its
#: value — the same rule `array` applies to the operators.
fn _scalar_dtype(value: any) -> int {
    if value is bool { return BOOL }
    if value is int { return INT32 }
    return FLOAT32
}

#: A scalar as a 0-d array.
#:
#: One host upload and no dispatch: `fill` would cost a kernel launch to write
#: a single float. The fast path reads it as a broadcast operand, so wrapping
#: a scalar this way does not push the call onto the strided path.
fn _scalar_array(value: any) -> NDArray {
    let out = NDArray([], _scalar_dtype(value))
    out.upload([_as_float(value)])
    return out
}

fn _operand(value: any) -> (NDArray, bool) {
    if value is NDArray { return (value, false) }
    return (_scalar_array(value), true)
}

#: How the fast path would read this operand: 1 for one element per thread, 0
#: for one element for all of them, -1 when it cannot be read that way at all.
#: 0 for one value over everything, 1 for dense, `n` for an operand that
#: repeats every `n`. See `nf_load4` for what the kernel does with it.
fn _dense_step(a: NDArray, shape: list[int]) -> int {
    if a.offset != 0 { return -1 }
    if a.size() == 1 { return 0 }
    if not a.is_contiguous() { return -1 }
    if a.shape == shape { return 1 }
    if a.size() % 4 == 0 and is_trailing(a.shape, shape) { return a.size() }
    return -1
}

fn _unary(a: NDArray, entry: str, p0: float = 0.0, p1: float = 0.0, p2: float = 0.0) -> NDArray {
    require_real(a, entry)
    let dtype = _kind_dtype(a.dtype, a.dtype, entry)
    let out = NDArray(a.shape, dtype)
    let count = out.size()
    if count == 0 { return out }
    let (mode, low, high) = CONVERSIONS[dtype]
    if a.offset == 0 and a.is_contiguous() {
        let params = [f32_bits(p0), f32_bits(p1), f32_bits(p2)]
        let kernel = kernel_of(SOURCE, f"nfu_{entry}")
        let buffers = [out.storage, a.storage]
        let scalars = [count, mode, low, high, params[0], params[1], params[2]]
        let expr = EXPRESSIONS[entry]
        if deferring(expr, count) {
            elementwise(
                out.storage, count, expr, _VALUE, [a.storage], _DENSE, _ZERO, params,
                mode, low, high, kernel, buffers, (count + 3) // 4, scalars
            )
        } else {
            kernel.dispatch_async(buffers, (count + 3) // 4, scalars)
        }
        return out
    }
    let meta = layout_buffer([out, a])
    defer { meta.free() }
    kernel_of(SOURCE, f"nfu_{entry}_strided").dispatch_async(
        [out.storage, a.storage, meta],
        count,
        [count, mode, low, high, f32_bits(p0), f32_bits(p1), f32_bits(p2)]
    )
    return out
}

fn _binary(
    left: any,
    right: any,
    entry: str,
    p0: float = 0.0,
    p1: float = 0.0,
    p2: float = 0.0
) -> NDArray {
    if not left is NDArray and not right is NDArray {
        throw TypeError(f"{entry} needs at least one array operand")
    }
    let (a, owns_a) = _operand(left)
    let (b, owns_b) = _operand(right)
    var handed = false
    defer { if owns_a and not handed { a.free() } }
    defer { if owns_b and not handed { b.free() } }
    require_real(a, entry)
    require_real(b, entry)
    let dtype = _kind_dtype(a.dtype, b.dtype, entry)
    let shape = broadcast_shapes(a.shape, b.shape)
    let out = NDArray(shape, dtype)
    let count = out.size()
    if count == 0 { return out }
    let (mode, low, high) = CONVERSIONS[dtype]
    let a_step = _dense_step(a, shape)
    let b_step = _dense_step(b, shape)
    if a_step >= 0 and b_step >= 0 {
        let params = [f32_bits(p0), f32_bits(p1), f32_bits(p2)]
        let kernel = kernel_of(SOURCE, f"nfb_{entry}")
        let buffers = [out.storage, a.storage, b.storage]
        let scalars = [count, a_step, b_step, mode, low, high, params[0], params[1], params[2]]
        let expr = EXPRESSIONS[entry]
        if deferring(expr, count) {
            handed = true
            elementwise(
                out.storage, count, expr, _AB, [a.storage, b.storage], [a_step, b_step], _ZEROS,
                params, mode, low, high, kernel, buffers, (count + 3) // 4, scalars,
                _owned_storage(a, owns_a, b, owns_b)
            )
        } else {
            kernel.dispatch_async(buffers, (count + 3) // 4, scalars)
        }
        return out
    }
    let meta = layout_buffer([out, a.broadcast_to(shape), b.broadcast_to(shape)])
    defer { meta.free() }
    kernel_of(SOURCE, f"nfb_{entry}_strided").dispatch_async(
        [out.storage, a.storage, b.storage, meta],
        count,
        [count, mode, low, high, f32_bits(p0), f32_bits(p1), f32_bits(p2)]
    )
    return out
}

fn _owned_storage(a: NDArray, owns_a: bool, b: NDArray, owns_b: bool) -> list[Buffer] {
    var out: list[Buffer] = []
    if owns_a { out.push(a.storage) }
    if owns_b { out.push(b.storage) }
    return out
}

fn _ternary(
    first: NDArray,
    second: NDArray,
    third: NDArray,
    entry: str,
    dtype: int,
    owned: list[Buffer] = []
) -> NDArray {
    var handed = false
    defer { if not handed { for held in owned { held.free() } } }
    require_real(first, entry)
    require_real(second, entry)
    require_real(third, entry)
    let shape = broadcast_shapes(broadcast_shapes(first.shape, second.shape), third.shape)
    let out = NDArray(shape, dtype)
    let count = out.size()
    if count == 0 { return out }
    let (mode, low, high) = CONVERSIONS[dtype]
    let one = _dense_step(first, shape)
    let two = _dense_step(second, shape)
    let three = _dense_step(third, shape)
    if one >= 0 and two >= 0 and three >= 0 {
        let kernel = kernel_of(SOURCE, f"nft_{entry}")
        let buffers = [out.storage, first.storage, second.storage, third.storage]
        let scalars = [count, one, two, three, mode, low, high]
        let expr = EXPRESSIONS[entry]
        if deferring(expr, count) {
            handed = true
            elementwise(
                out.storage, count, expr, _ABC,
                [first.storage, second.storage, third.storage], [one, two, three], _ZEROS3,
                _NONE, mode, low, high, kernel, buffers, (count + 3) // 4, scalars, owned
            )
        } else {
            kernel.dispatch_async(buffers, (count + 3) // 4, scalars)
        }
        return out
    }
    let meta = layout_buffer(
        [
            out,
            first.broadcast_to(shape),
            second.broadcast_to(shape),
            third.broadcast_to(shape),
        ]
    )
    defer { meta.free() }
    kernel_of(SOURCE, f"nft_{entry}_strided").dispatch_async(
        [out.storage, first.storage, second.storage, third.storage, meta],
        count,
        [count, mode, low, high]
    )
    return out
}

fn _complex_unary(a: NDArray, entry: str, p0: float) -> NDArray {
    let out = NDArray(a.shape, FLOAT32)
    let count = out.size()
    if count == 0 { return out }
    if a.offset == 0 and a.is_contiguous() {
        kernel_of(SOURCE, f"nfc_{entry}").dispatch_async(
            [out.storage, a.storage],
            count,
            [count, f32_bits(p0)]
        )
        return out
    }
    let meta = layout_buffer([out, a])
    defer { meta.free() }
    kernel_of(SOURCE, f"nfc_{entry}_strided").dispatch_async(
        [out.storage, a.storage, meta],
        count,
        [count, f32_bits(p0)]
    )
    return out
}

#: A scalar operand on either side, for the four ops that are `NDArray`
#: methods. The VM has no reflected dunder, so `2.0 - a` cannot reach one.
fn _arith(left: any, right: any, op: int) -> NDArray {
    if left is NDArray { return binary_arith(left, right, op) }
    let scalar = _scalar_array(left)
    defer { scalar.free() }
    return binary_arith(scalar, right, op)
}

#: `a + b`, either side a scalar. The operator on `NDArray` under numpy's
#: name; complex lanes included, which is why it is not in the table.
pub fn add(a: any, b: any) -> NDArray { return _arith(a, b, OP_ADD) }

#: `a - b`, either side a scalar.
pub fn subtract(a: any, b: any) -> NDArray { return _arith(a, b, OP_SUB) }

#: `a * b`, either side a scalar.
pub fn multiply(a: any, b: any) -> NDArray { return _arith(a, b, OP_MUL) }

#: `a / b`, either side a scalar. True division: the result leaves the integer
#: dtypes even when both operands are in them.
pub fn divide(a: any, b: any) -> NDArray { return _arith(a, b, OP_DIV) }

#: `divide` under numpy's other name.
pub fn true_divide(a: any, b: any) -> NDArray { return _arith(a, b, OP_DIV) }

#: `-a`.
pub fn negative(a: NDArray) -> NDArray { return _unary(a, "negative") }

#: `+a`, which is a copy and not a view — numpy's `positive` is a ufunc too.
pub fn positive(a: NDArray) -> NDArray { return a.copy() }

#: Magnitude. The one real-and-complex entry point apart from `angle`: a
#: complex array collapses two lanes into a `FLOAT32` modulus.
pub fn absolute(a: NDArray) -> NDArray {
    if dtype_is_complex(a.dtype) { return _complex_unary(a, "cabs", 1.0) }
    return _unary(a, "absolute")
}

#: -1, 0 or 1 by the sign of each element. NaN stays NaN, as numpy's does and
#: Metal's `sign` does not.
pub fn sign(a: NDArray) -> NDArray { return _unary(a, "sign") }

#: `1 / a`, always in a float dtype.
#:
#: numpy keeps the integer dtype here and so answers 0 for every element but
#: 1 and -1. That is a wart of its type rules rather than a reading of the
#: operation, and reproducing it would only surprise people.
pub fn reciprocal(a: NDArray) -> NDArray { return _unary(a, "reciprocal") }

#: Square root. Negative elements come back NaN.
pub fn sqrt(a: NDArray) -> NDArray { return _unary(a, "sqrt") }

#: Real cube root, defined for negative elements as numpy's is.
pub fn cbrt(a: NDArray) -> NDArray { return _unary(a, "cbrt") }

#: `a * a`, in the input's dtype.
pub fn square(a: NDArray) -> NDArray { return _unary(a, "square") }

#: `e ** a`.
pub fn exp(a: NDArray) -> NDArray { return _unary(a, "exp") }

#: `2 ** a`.
pub fn exp2(a: NDArray) -> NDArray { return _unary(a, "exp2") }

#: `e ** a - 1`, accurate for small `a` where `exp(a) - 1` cancels away every
#: significant digit.
pub fn expm1(a: NDArray) -> NDArray { return _unary(a, "expm1") }

#: Natural logarithm.
pub fn log(a: NDArray) -> NDArray { return _unary(a, "log") }

#: Base-2 logarithm.
pub fn log2(a: NDArray) -> NDArray { return _unary(a, "log2") }

#: Base-10 logarithm.
pub fn log10(a: NDArray) -> NDArray { return _unary(a, "log10") }

#: `log(1 + a)`, accurate for small `a`.
pub fn log1p(a: NDArray) -> NDArray { return _unary(a, "log1p") }

#: Sine, in radians.
pub fn sin(a: NDArray) -> NDArray { return _unary(a, "sin") }

#: Cosine, in radians.
pub fn cos(a: NDArray) -> NDArray { return _unary(a, "cos") }

#: Tangent, in radians.
pub fn tan(a: NDArray) -> NDArray { return _unary(a, "tan") }

#: Inverse sine, in radians. Outside [-1, 1] the answer is NaN.
pub fn arcsin(a: NDArray) -> NDArray { return _unary(a, "arcsin") }

#: Inverse cosine, in radians.
pub fn arccos(a: NDArray) -> NDArray { return _unary(a, "arccos") }

#: Inverse tangent, in radians. `arctan2` is the two-argument form that knows
#: which quadrant it is in.
pub fn arctan(a: NDArray) -> NDArray { return _unary(a, "arctan") }

#: Hyperbolic sine.
pub fn sinh(a: NDArray) -> NDArray { return _unary(a, "sinh") }

#: Hyperbolic cosine.
pub fn cosh(a: NDArray) -> NDArray { return _unary(a, "cosh") }

#: Hyperbolic tangent.
pub fn tanh(a: NDArray) -> NDArray { return _unary(a, "tanh") }

#: Inverse hyperbolic sine.
pub fn arcsinh(a: NDArray) -> NDArray { return _unary(a, "arcsinh") }

#: Inverse hyperbolic cosine. Below 1 the answer is NaN.
pub fn arccosh(a: NDArray) -> NDArray { return _unary(a, "arccosh") }

#: Inverse hyperbolic tangent. Outside (-1, 1) the answer is NaN.
pub fn arctanh(a: NDArray) -> NDArray { return _unary(a, "arctanh") }

#: Degrees to radians.
pub fn deg2rad(a: NDArray) -> NDArray { return _unary(a, "deg2rad") }

#: Radians to degrees.
pub fn rad2deg(a: NDArray) -> NDArray { return _unary(a, "rad2deg") }

#: `deg2rad` under numpy's other name.
pub fn radians(a: NDArray) -> NDArray { return _unary(a, "deg2rad") }

#: `rad2deg` under numpy's other name.
pub fn degrees(a: NDArray) -> NDArray { return _unary(a, "rad2deg") }

#: Largest whole number no greater than each element.
pub fn floor(a: NDArray) -> NDArray { return _unary(a, "floor") }

#: Smallest whole number no less than each element.
pub fn ceil(a: NDArray) -> NDArray { return _unary(a, "ceil") }

#: Each element with its fractional part dropped, towards zero.
pub fn trunc(a: NDArray) -> NDArray { return _unary(a, "trunc") }

#: Nearest whole number, halves to even.
pub fn rint(a: NDArray) -> NDArray { return _unary(a, "rint") }

#: Nearest value with `decimals` places kept, halves to even.
#:
#: Halves to even and not away from zero, which is what numpy's `round` does
#: and what surprises everyone: `round(0.5)` is 0. The scaled form is three
#: dispatches rather than one, and is only reached when `decimals` is not
#: zero.
pub fn round(a: NDArray, decimals: int = 0) -> NDArray {
    if decimals == 0 { return _unary(a, "rint") }
    let places = if decimals < 0 { -decimals } else { decimals }
    var scale = 1.0
    for _step in 0..places { scale *= 10.0 }
    let factor = if decimals < 0 { 1.0 / scale } else { scale }
    let lifted = binary_arith(a, factor, OP_MUL)
    defer { lifted.free() }
    let rounded = _unary(lifted, "rint")
    defer { rounded.free() }
    return binary_arith(rounded, factor, OP_DIV)
}

#: Where each element is NaN.
pub fn isnan(a: NDArray) -> NDArray { return _unary(a, "isnan") }

#: Where each element is an infinity, of either sign.
pub fn isinf(a: NDArray) -> NDArray { return _unary(a, "isinf") }

#: Where each element is neither NaN nor an infinity.
pub fn isfinite(a: NDArray) -> NDArray { return _unary(a, "isfinite") }

#: Where each element is zero. NaN is truthy, so `logical_not` of NaN is
#: false.
pub fn logical_not(a: NDArray) -> NDArray { return _unary(a, "logical_not") }

#: Bitwise complement, `~a`. Integer dtypes only.
pub fn bitwise_invert(a: NDArray) -> NDArray { return _unary(a, "bitwise_invert") }

#: `bitwise_invert` under numpy's other name.
pub fn invert(a: NDArray) -> NDArray { return _unary(a, "bitwise_invert") }

#: Largest finite float32. numpy's `nan_to_num` replaces an infinity with the
#: dtype's largest finite value, and this is that value for the storage
#: underneath every jainum array.
pub const FLOAT32_MAX: float = 3.4028234663852886e38

#: NaN and the infinities replaced by finite numbers.
#:
#: The defaults are numpy's: zero for NaN, and the dtype's finite extremes for
#: the infinities.
pub fn nan_to_num(
    a: NDArray,
    nan: float = 0.0,
    posinf: float = FLOAT32_MAX,
    neginf: float = -FLOAT32_MAX
) -> NDArray {
    return _unary(a, "nan_to_num", nan, posinf, neginf)
}

#: The phase of each element, in radians unless `deg` asks for degrees.
#:
#: The second complex-aware entry point. A real array is not an error: its
#: phase is 0 where it is positive and pi where it is negative, which is what
#: `atan2(0, x)` answers.
pub fn angle(a: NDArray, deg: bool = false) -> NDArray {
    let scale = if deg { 57.29577951308232088 } else { 1.0 }
    if dtype_is_complex(a.dtype) { return _complex_unary(a, "cangle", scale) }
    return _unary(a, "angle", scale)
}

#: `a ** b`, broadcasting.
#:
#: A negative base raised to a whole power is real and comes back real; raised
#: to a fractional one it is not, and comes back NaN. numpy refuses an integer
#: array raised to a negative integer power outright; here the answer rounds
#: through the destination dtype like any other.
pub fn power(a: any, b: any) -> NDArray { return _binary(a, b, "power") }

#: `a ** b` under numpy's other name.
pub fn float_power(a: any, b: any) -> NDArray { return _binary(a, b, "power") }

#: Remainder with the sign of the divisor, as Python's `%` has it.
pub fn remainder(a: any, b: any) -> NDArray { return _binary(a, b, "remainder") }

#: `remainder` under numpy's other name. Not `fmod`, which differs on every
#: mixed-sign pair.
pub fn mod(a: any, b: any) -> NDArray { return _binary(a, b, "remainder") }

#: Remainder with the sign of the dividend, as C's `fmod` has it.
pub fn fmod(a: any, b: any) -> NDArray { return _binary(a, b, "fmod") }

#: `floor(a / b)`. Paired with `remainder`, so `floor_divide * b + remainder`
#: recovers `a`.
pub fn floor_divide(a: any, b: any) -> NDArray { return _binary(a, b, "floor_divide") }

#: `sqrt(a*a + b*b)`, computed so that a large pair does not overflow on the
#: way.
pub fn hypot(a: any, b: any) -> NDArray { return _binary(a, b, "hypot") }

#: The angle of the point `(b, a)`, in radians — `arctan(a / b)` told which
#: quadrant it is in. Arguments in numpy's order, y first.
pub fn arctan2(a: any, b: any) -> NDArray { return _binary(a, b, "arctan2") }

#: `log(exp(a) + exp(b))` for arguments large enough that both exponentials
#: would overflow on their own.
pub fn logaddexp(a: any, b: any) -> NDArray { return _binary(a, b, "logaddexp") }

#: Larger of the two, propagating NaN. `fmax` is the one that steps over it.
pub fn maximum(a: any, b: any) -> NDArray { return _binary(a, b, "maximum") }

#: Smaller of the two, propagating NaN.
pub fn minimum(a: any, b: any) -> NDArray { return _binary(a, b, "minimum") }

#: Larger of the two, ignoring a NaN operand.
pub fn fmax(a: any, b: any) -> NDArray { return _binary(a, b, "fmax") }

#: Smaller of the two, ignoring a NaN operand.
pub fn fmin(a: any, b: any) -> NDArray { return _binary(a, b, "fmin") }

#: The magnitude of `a` with the sign of `b`. A negative zero counts as a
#: sign, which is the whole point of the operation.
pub fn copysign(a: any, b: any) -> NDArray { return _binary(a, b, "copysign") }

#: `a > b`, as a `BOOL` array.
#:
#: This family is why `NDArray` has no `__eq__`: an elementwise `==` that
#: returns an array breaks every `assert_eq` and every `is not null` guard
#: that follows it. These are the spellings that work.
pub fn greater(a: any, b: any) -> NDArray { return _binary(a, b, "greater") }

#: `a >= b`, as a `BOOL` array.
pub fn greater_equal(a: any, b: any) -> NDArray { return _binary(a, b, "greater_equal") }

#: `a < b`, as a `BOOL` array.
pub fn less(a: any, b: any) -> NDArray { return _binary(a, b, "less") }

#: `a <= b`, as a `BOOL` array.
pub fn less_equal(a: any, b: any) -> NDArray { return _binary(a, b, "less_equal") }

#: `a == b`, as a `BOOL` array. NaN equals nothing, itself included.
pub fn equal(a: any, b: any) -> NDArray { return _binary(a, b, "equal") }

#: `a != b`, as a `BOOL` array.
pub fn not_equal(a: any, b: any) -> NDArray { return _binary(a, b, "not_equal") }

#: Both non-zero, as a `BOOL` array.
pub fn logical_and(a: any, b: any) -> NDArray { return _binary(a, b, "logical_and") }

#: Either non-zero.
pub fn logical_or(a: any, b: any) -> NDArray { return _binary(a, b, "logical_or") }

#: Exactly one non-zero.
pub fn logical_xor(a: any, b: any) -> NDArray { return _binary(a, b, "logical_xor") }

#: Bitwise and. Integer dtypes only, and exact while the operands stay under
#: 2^24 — past that the float32 storage no longer holds every whole number and
#: the bits being anded are not the bits the caller meant.
pub fn bitwise_and(a: any, b: any) -> NDArray { return _binary(a, b, "bitwise_and") }

#: Bitwise or, under the same exactness bound.
pub fn bitwise_or(a: any, b: any) -> NDArray { return _binary(a, b, "bitwise_or") }

#: Bitwise exclusive or, under the same exactness bound.
pub fn bitwise_xor(a: any, b: any) -> NDArray { return _binary(a, b, "bitwise_xor") }

#: `a << b`, under the same exactness bound.
pub fn left_shift(a: any, b: any) -> NDArray { return _binary(a, b, "left_shift") }

#: `a >> b`, arithmetic, so the sign is carried down.
pub fn right_shift(a: any, b: any) -> NDArray { return _binary(a, b, "right_shift") }

#: Where `a` and `b` agree to within `atol + rtol * |b|`, as a `BOOL` array.
#:
#: Asymmetric in `a` and `b`, as numpy's is. Two infinities of the same sign
#: are close — the tolerance test on them is `|inf - inf|`, which is NaN and
#: would otherwise call every pair of infinities far apart. `allclose`, which
#: folds this to one bool, lives in `reduce`.
pub fn isclose(
    a: any,
    b: any,
    rtol: float = 1.0e-5,
    atol: float = 1.0e-8,
    equal_nan: bool = false
) -> NDArray {
    return _binary(a, b, "isclose", rtol, atol, if equal_nan { 1.0 } else { 0.0 })
}

#: A bound for `clip`: the caller's value, or an infinity carrying the array's
#: own dtype.
#:
#: The dtype matters even though the value is a sentinel: promoting against a
#: bare float would float an integer array whose caller only left one side
#: open, which is not what `clip(ints, 0, null)` means.
fn _bound(value: any, open: float, dtype: int) -> (NDArray, bool) {
    if value is null {
        let out = NDArray([], dtype)
        out.upload([open])
        return (out, true)
    }
    return _operand(value)
}

#: Each element held between `a_min` and `a_max`, either of which may be null,
#: a scalar or an array.
#:
#: One kernel and not a `maximum` followed by a `minimum`: the pair would
#: write and re-read an intermediate the size of the output for nothing. A NaN
#: element stays NaN, and bounds given the wrong way round yield `a_max`, both
#: as numpy has it.
pub fn clip(a: NDArray, a_min: any = null, a_max: any = null) -> NDArray {
    if a_min is null and a_max is null {
        throw ValueError("clip needs at least one of a_min and a_max")
    }
    let (low, owns_low) = _bound(a_min, -_INF, a.dtype)
    let (high, owns_high) = _bound(a_max, _INF, a.dtype)
    let owned = _owned_storage(low, owns_low, high, owns_high)
    let dtype = promote(promote(a.dtype, low.dtype), high.dtype)
    return _ternary(a, low, high, "clip", dtype, owned)
}

#: `x` where `condition` is non-zero and `y` where it is not.
#:
#: Only the three-argument form. numpy's one-argument `where` is a search
#: rather than a selection and lives in `index` beside `nonzero`. The
#: condition contributes nothing to the result dtype, which is why the
#: three-operand path takes its dtype from the caller instead of reading it
#: off the table.
pub fn where(condition: NDArray, x: any, y: any) -> NDArray {
    let (chosen, owns_chosen) = _operand(x)
    let (other, owns_other) = _operand(y)
    let owned = _owned_storage(chosen, owns_chosen, other, owns_other)
    return _ternary(condition, chosen, other, "where", promote(chosen.dtype, other.dtype), owned)
}
