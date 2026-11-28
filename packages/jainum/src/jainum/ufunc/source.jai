from ..array import PRELUDE

#: Result rule: the promotion of the operands, unchanged.
pub const KIND_KEEP = 0
#: Result rule: the promotion, lifted out of the integer dtypes. Every
#: transcendental takes this — `sqrt` of an int array is not an int array.
pub const KIND_FLOAT = 1
#: Result rule: `BOOL`, whatever went in. The comparisons and the predicates.
pub const KIND_BOOL = 2
#: Result rule: the promotion, and a float operand is refused. Only the
#: bitwise family, which has no meaning off the integers.
pub const KIND_INT = 3

#: Every unary ufunc as the Metal expression it applies to `value`, plus the
#: rule for its result dtype.
#:
#: `value` is a `float` in the scalar tail and a `float4` in the vector body;
#: the same text is folded into both, which is why an expression may only use
#: operators and the overloaded helpers below. A bare `atan2(0.0f, value)`
#: would not compile in the vector body — MSL will not mix a scalar and a
#: vector inside a maths call, only inside an operator — so anything shaped
#: like that becomes a helper.
#:
#: `p0`, `p1` and `p2` are the float scalars a row may ask for, decoded from
#: the trailing `constant uint&` bits. A row that never spells them gets no
#: declaration.
let UNARY_FORMS: list[tuple[str, str, int]] = [
    ("negative", "-value", KIND_KEEP),
    ("absolute", "fabs(value)", KIND_KEEP),
    ("sign", "nf_sign(value)", KIND_KEEP),
    ("reciprocal", "1.0f / value", KIND_FLOAT),
    ("sqrt", "sqrt(value)", KIND_FLOAT),
    ("cbrt", "nf_cbrt(value)", KIND_FLOAT),
    ("square", "value * value", KIND_KEEP),
    ("exp", "exp(value)", KIND_FLOAT),
    ("exp2", "exp2(value)", KIND_FLOAT),
    ("expm1", "nf_expm1(value)", KIND_FLOAT),
    ("log", "log(value)", KIND_FLOAT),
    ("log2", "log2(value)", KIND_FLOAT),
    ("log10", "log10(value)", KIND_FLOAT),
    ("log1p", "nf_log1p(value)", KIND_FLOAT),
    ("sin", "sin(value)", KIND_FLOAT),
    ("cos", "cos(value)", KIND_FLOAT),
    ("tan", "tan(value)", KIND_FLOAT),
    ("arcsin", "asin(value)", KIND_FLOAT),
    ("arccos", "acos(value)", KIND_FLOAT),
    ("arctan", "atan(value)", KIND_FLOAT),
    ("sinh", "sinh(value)", KIND_FLOAT),
    ("cosh", "cosh(value)", KIND_FLOAT),
    ("tanh", "tanh(value)", KIND_FLOAT),
    ("arcsinh", "asinh(value)", KIND_FLOAT),
    ("arccosh", "acosh(value)", KIND_FLOAT),
    ("arctanh", "atanh(value)", KIND_FLOAT),
    (
        "deg2rad",
        "value * 0.01745329251994329577f",
        KIND_FLOAT
    ),
    (
        "rad2deg",
        "value * 57.29577951308232088f",
        KIND_FLOAT
    ),
    ("floor", "floor(value)", KIND_KEEP),
    ("ceil", "ceil(value)", KIND_KEEP),
    ("trunc", "trunc(value)", KIND_KEEP),
    ("rint", "rint(value)", KIND_KEEP),
    ("isnan", "nf_isnan(value)", KIND_BOOL),
    ("isinf", "nf_isinf(value)", KIND_BOOL),
    ("isfinite", "nf_isfinite(value)", KIND_BOOL),
    ("logical_not", "nf_not(value)", KIND_BOOL),
    ("bitwise_invert", "nf_invert(value)", KIND_INT),
    (
        "nan_to_num",
        "nf_nan_to_num(value, p0, p1, p2)",
        KIND_KEEP
    ),
    ("angle", "nf_angle(value, p0)", KIND_FLOAT),
]

#: The same for the binaries, over `a` and `b`.
#:
#: `add`, `subtract`, `multiply` and `divide` are absent on purpose: they are
#: `NDArray`'s operators, which already handle the complex lanes this table
#: cannot, and re-exporting them costs nothing where compiling them twice
#: would cost a second set of kernels that disagree at the edges.
let BINARY_FORMS: list[tuple[str, str, int]] = [
    ("power", "nf_power(a, b)", KIND_KEEP),
    ("remainder", "nf_remainder(a, b)", KIND_KEEP),
    ("fmod", "fmod(a, b)", KIND_KEEP),
    ("floor_divide", "floor(a / b)", KIND_KEEP),
    ("hypot", "nf_hypot(a, b)", KIND_FLOAT),
    ("arctan2", "nf_atan2(a, b)", KIND_FLOAT),
    ("logaddexp", "nf_logaddexp(a, b)", KIND_FLOAT),
    ("maximum", "nf_maximum(a, b)", KIND_KEEP),
    ("minimum", "nf_minimum(a, b)", KIND_KEEP),
    ("fmax", "nf_fmax(a, b)", KIND_KEEP),
    ("fmin", "nf_fmin(a, b)", KIND_KEEP),
    ("copysign", "copysign(a, b)", KIND_FLOAT),
    ("greater", "nf_gt(a, b)", KIND_BOOL),
    ("greater_equal", "nf_ge(a, b)", KIND_BOOL),
    ("less", "nf_lt(a, b)", KIND_BOOL),
    ("less_equal", "nf_le(a, b)", KIND_BOOL),
    ("equal", "nf_eq(a, b)", KIND_BOOL),
    ("not_equal", "nf_ne(a, b)", KIND_BOOL),
    ("logical_and", "nf_and(a, b)", KIND_BOOL),
    ("logical_or", "nf_or(a, b)", KIND_BOOL),
    ("logical_xor", "nf_xor(a, b)", KIND_BOOL),
    ("bitwise_and", "nf_bit_and(a, b)", KIND_INT),
    ("bitwise_or", "nf_bit_or(a, b)", KIND_INT),
    ("bitwise_xor", "nf_bit_xor(a, b)", KIND_INT),
    ("left_shift", "nf_shl(a, b)", KIND_INT),
    ("right_shift", "nf_shr(a, b)", KIND_INT),
    (
        "isclose",
        "nf_isclose(a, b, p0, p1, p2)",
        KIND_BOOL
    ),
]

#: The three-operand forms, over `a`, `b` and `c`. Both could be written as
#: two binary passes; one kernel reads the operands once instead of writing
#: and re-reading an intermediate the size of the output.
let TERNARY_FORMS: list[tuple[str, str, int]] = [
    ("clip", "nf_clip(a, b, c)", KIND_KEEP),
    ("where", "nf_where(a, b, c)", KIND_KEEP),
]

#: The two complex-aware unaries, over the interleaved pair `re` and `im`.
#: Both collapse two lanes to one, which is why they cannot ride the table
#: above.
let COMPLEX_FORMS: list[tuple[str, str, int]] = [
    ("cabs", "nf_hypot(re, im)", KIND_FLOAT),
    ("cangle", "nf_atan2(im, re) * p0", KIND_FLOAT),
]

#: The hand-written half of the shader: the overloaded helpers the tables
#: call, the two loads the fast path uses, and the strided walks.
let HELPERS = """

/* Every helper below is a template so one body serves both the scalar tail
 * and the float4 body of the same generated kernel, and every branch inside
 * one is written with `select` rather than `?:`.
 *
 * That is not style. `?:` wants a scalar condition, `&&` and `||` are scalar
 * operators, and a comparison on a float4 yields a bool4 -- so the obvious
 * spelling of any of these compiles in the tail and fails in the body. The
 * price is that both arms are evaluated; none of them can trap, and a NaN or
 * an infinity produced by the arm that loses is discarded by the select. */
inline float nf_inf() { return as_type<float>(0x7f800000u); }
inline float nf_nan() { return as_type<float>(0x7fc00000u); }

/* Every NaN and infinity test below reads the bits. None of them compares a
 * value with itself and none of them compares against an infinity.
 *
 * The runtime compiles these with the default `MTLCompileOptions`, which
 * leaves fast math on, and fast math folds `v != v` to a constant false:
 * measured on an M2, `isnan` over an array holding a NaN answered all zeros,
 * `maximum` dropped the NaN it is supposed to propagate, and `nan_to_num`
 * replaced nothing. `reduce.jai` hit the same wall and took MSL's `isnan`,
 * which survives; this file takes the bit test instead because it also needs
 * `isinf` and `isfinite`, and the same flag carries `ninf` -- one family that
 * cannot be folded beats three spellings with three answers. The cost is an
 * AND and a compare on the integer pipe.
 *
 * Overloads rather than one template: `as_type` needs the unsigned type that
 * matches the lane count and MSL has no trait to name it. The templates
 * below call these and instantiate against whichever one fits. */
inline bool nf_nan_mask(float v) { return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u; }
inline bool4 nf_nan_mask(float4 v) { return (as_type<uint4>(v) & 0x7fffffffu) > 0x7f800000u; }
inline bool nf_inf_mask(float v) { return (as_type<uint>(v) & 0x7fffffffu) == 0x7f800000u; }
inline bool4 nf_inf_mask(float4 v) { return (as_type<uint4>(v) & 0x7fffffffu) == 0x7f800000u; }
inline bool nf_finite_mask(float v) { return (as_type<uint>(v) & 0x7fffffffu) < 0x7f800000u; }
inline bool4 nf_finite_mask(float4 v) { return (as_type<uint4>(v) & 0x7fffffffu) < 0x7f800000u; }

/* Truth as numpy reads it: anything but zero, NaN included. */
template <typename T> inline T nf_bool(T v) { return select(T(1.0f), T(0.0f), v == T(0.0f)); }
template <typename T> inline T nf_not(T v) { return select(T(0.0f), T(1.0f), v == T(0.0f)); }

/* The logical trio through arithmetic on flags rather than through bool
 * vectors, whose operators MSL does not define. */
template <typename T> inline T nf_and(T a, T b) { return nf_bool(a) * nf_bool(b); }
template <typename T> inline T nf_or(T a, T b) { return nf_bool(nf_bool(a) + nf_bool(b)); }
template <typename T> inline T nf_xor(T a, T b) { return nf_bool(nf_bool(a) - nf_bool(b)); }

template <typename T> inline T nf_isnan(T v) { return select(T(0.0f), T(1.0f), nf_nan_mask(v)); }
template <typename T> inline T nf_isinf(T v) { return select(T(0.0f), T(1.0f), nf_inf_mask(v)); }
template <typename T> inline T nf_isfinite(T v) {
    return select(T(0.0f), T(1.0f), nf_finite_mask(v));
}

template <typename T> inline T nf_gt(T a, T b) { return select(T(0.0f), T(1.0f), a > b); }
template <typename T> inline T nf_ge(T a, T b) { return select(T(0.0f), T(1.0f), a >= b); }
template <typename T> inline T nf_lt(T a, T b) { return select(T(0.0f), T(1.0f), a < b); }
template <typename T> inline T nf_le(T a, T b) { return select(T(0.0f), T(1.0f), a <= b); }
template <typename T> inline T nf_eq(T a, T b) { return select(T(0.0f), T(1.0f), a == b); }
template <typename T> inline T nf_ne(T a, T b) { return select(T(0.0f), T(1.0f), a != b); }

template <typename T> inline T nf_where(T cond, T x, T y) { return select(y, x, cond != T(0.0f)); }

/* Metal's `sign` answers 0 for a NaN and numpy's answers NaN. */
template <typename T> inline T nf_sign(T v) { return select(sign(v), v, nf_nan_mask(v)); }

/* numpy's `maximum` propagates a NaN and its `fmax` drops it. Neither is
 * Metal's `fmax` here: under fast math that one is free to compile to a bare
 * comparison, which answers the second operand for `fmax(1.0f, NAN)` -- so
 * both readings are built from the ordered compare and an explicit NaN mask
 * rather than from a library call whose NaN behaviour is not guaranteed. */
template <typename T> inline T nf_maximum(T a, T b) {
    T ordered = select(b, a, a > b);
    return select(select(ordered, a, nf_nan_mask(a)), b, nf_nan_mask(b));
}
template <typename T> inline T nf_minimum(T a, T b) {
    T ordered = select(b, a, a < b);
    return select(select(ordered, a, nf_nan_mask(a)), b, nf_nan_mask(b));
}

/* The stepping pair: a NaN on one side leaves the other, and two NaNs leave
 * a NaN. */
template <typename T> inline T nf_fmax(T a, T b) {
    T ordered = select(b, a, a > b);
    return select(select(ordered, b, nf_nan_mask(a)), a, nf_nan_mask(b));
}
template <typename T> inline T nf_fmin(T a, T b) {
    T ordered = select(b, a, a < b);
    return select(select(ordered, b, nf_nan_mask(a)), a, nf_nan_mask(b));
}

/* `clamp` would be one instruction, but it inherits `fmax`'s NaN answer and
 * would clip a NaN to the lower bound. Bounds crossed over still yield the
 * upper one, as numpy's clip does. */
template <typename T> inline T nf_clip(T v, T low, T high) {
    return nf_minimum(nf_maximum(v, low), high);
}

/* A real cube root, which `pow` alone is not: it answers NaN for every
 * negative base. */
template <typename T> inline T nf_cbrt(T v) {
    return copysign(pow(fabs(v), T(1.0f / 3.0f)), v);
}

/* MSL has neither log1p nor expm1, and the naive `log(1 + x)` loses every
 * significant digit near zero: at x = 1e-7 the float32 sum rounds back to 1
 * and the answer comes back 0.
 *
 * Kahan's correction -- scaling log(1+x) by x / ((1+x) - 1), the exact factor
 * the rounding of the sum introduced -- is the usual repair, and it does not
 * work on this device. It needs a `log` that is faithful to the last bit just
 * above 1, and Metal's is not: measured on an M2, the corrected form answers
 * 1.65e-7 for log1p(1e-7) and 0 for log1p(3e-8). A series is what survives.
 *
 * Seven terms carry float32 through |x| < 1/8 -- the first dropped term is
 * x^7/8, which is 6e-8 of the answer at the threshold and falls off as the
 * seventh power below it. Past the threshold nothing cancels and the direct
 * form is already right. */
template <typename T> inline T nf_log1p(T x) {
    T series = x * (T(1.0f) + x * (T(-1.0f / 2.0f) + x * (T(1.0f / 3.0f)
             + x * (T(-1.0f / 4.0f) + x * (T(1.0f / 5.0f) + x * (T(-1.0f / 6.0f)
             + x * T(1.0f / 7.0f)))))));
    return select(log(T(1.0f) + x), series, fabs(x) < T(0.125f));
}

/* The same split for exp(x) - 1, where the cancellation is in the subtraction
 * rather than the sum. The exponential series converges far faster than the
 * logarithmic one, so six terms are already past float32 at the same
 * threshold. */
template <typename T> inline T nf_expm1(T x) {
    T series = x * (T(1.0f) + x * (T(1.0f / 2.0f) + x * (T(1.0f / 6.0f)
             + x * (T(1.0f / 24.0f) + x * (T(1.0f / 120.0f) + x * T(1.0f / 720.0f))))));
    return select(exp(x) - T(1.0f), series, fabs(x) < T(0.125f));
}

/* sqrt(a^2 + b^2) without the overflow: 1e30 squared is an infinity in
 * float32 and the true answer is not. Scaling by the larger magnitude keeps
 * the ratio inside [0, 1].
 *
 * An infinity on either side answers infinity whatever the other side holds,
 * including a NaN -- IEEE-754 says so and numpy 2.5.2 agrees, and it does
 * not fall out of the scaling: `nf_maximum` propagates the NaN it is
 * supposed to, the ratio then reads inf/NaN, and hypot(inf, NaN) came back
 * NaN. The test is the cheap one and it goes last, so it also covers
 * hypot(inf, inf), whose ratio is inf/inf. A NaN met by a finite number
 * stays a NaN, which is the scaling's own answer. */
template <typename T> inline T nf_hypot(T a, T b) {
    T big = nf_maximum(fabs(a), fabs(b));
    T small = nf_fmin(fabs(a), fabs(b));
    T ratio = small / big;
    T scaled = select(big * sqrt(T(1.0f) + ratio * ratio), T(0.0f), big == T(0.0f));
    T either_infinite = nf_isinf(a) + nf_isinf(b);
    return select(scaled, T(nf_inf()), either_infinite != T(0.0f));
}

/* log(exp(a) + exp(b)) for arguments that would overflow both exponentials.
 * The shifted form only holds where the larger one is finite; two negative
 * infinities would otherwise meet as inf - inf. */
template <typename T> inline T nf_logaddexp(T a, T b) {
    T big = nf_maximum(a, b);
    return select(big, big + nf_log1p(exp(-fabs(a - b))), nf_finite_mask(big));
}

/* A negative base raised to a whole power is real, and `pow` still answers
 * NaN for it, so the sign is carried by hand. A negative base raised to a
 * fractional power genuinely is not real, and that NaN is kept. */
template <typename T> inline T nf_power(T base, T exponent) {
    T rounded = rint(exponent);
    T magnitude = pow(fabs(base), exponent);
    T signed_magnitude = select(magnitude, -magnitude,
                                fmod(fabs(rounded), T(2.0f)) == T(1.0f));
    T reflected = select(T(nf_nan()), signed_magnitude, rounded == exponent);
    return select(reflected, pow(base, exponent), base >= T(0.0f));
}

/* numpy's `remainder` takes the sign of the divisor and C's `fmod` takes the
 * sign of the dividend, so the two disagree on exactly the mixed-sign cases.
 * The signs are compared through `copysign` rather than through `r * b < 0`:
 * that product underflows to zero for small operands and would then answer
 * with the wrong sign. */
template <typename T> inline T nf_remainder(T a, T b) {
    T r = fmod(a, b);
    T shift = select(T(0.0f), b, copysign(T(1.0f), r) != copysign(T(1.0f), b));
    return select(r + shift, r, r == T(0.0f));
}

/* Three ways to be close, or-ed as flags: inside the tolerance, exactly equal
 * -- which is what lets two infinities match, since |inf - inf| is NaN and
 * fails every tolerance -- and both NaN when the caller asked for it.
 *
 * The tolerance only speaks for a pair that is finite on both sides, which is
 * how numpy has it: it evaluates `|a - b| <= atol + rtol * |b|` on the finite
 * elements alone and falls back to exact equality on the rest. Ungated, the
 * bound is infinite wherever `b` is, so `isclose(1.0, inf)` and
 * `isclose(inf, -inf)` both come out true -- numpy 2.5.2 answers False for
 * both, and did so for every case checked here. */
template <typename T> inline T nf_isclose(T a, T b, float rtol, float atol, float equal_nan) {
    T finite = nf_isfinite(a) * nf_isfinite(b);
    T within = select(T(0.0f), T(1.0f), fabs(a - b) <= atol + rtol * fabs(b)) * finite;
    T exact = select(T(0.0f), T(1.0f), a == b);
    return nf_bool(within + exact + nf_isnan(a) * nf_isnan(b) * T(equal_nan));
}

/* The two infinities are told apart by their sign bit rather than by
 * `v == nf_inf()`, for the reason the mask helpers exist: a comparison
 * against an infinity is another thing fast math is entitled to fold. */
template <typename T> inline T nf_nan_to_num(T v, float filler, float positive, float negative) {
    T infinite = select(T(positive), T(negative), signbit(v));
    T out = select(v, infinite, nf_inf_mask(v));
    return select(out, T(filler), nf_nan_mask(v));
}

/* Metal's `atan2` reaches for `atan(y / x)`, and a zero in either argument
 * is a zero the quotient cannot carry back out. Measured on an M2 against
 * numpy 2.5.2, which agrees with IEEE-754 on all of them:
 *
 * - atan2(+-0, +-0) came back NaN, where the answer is +-0 for a positive x
 *   and +-pi for a negative one. 0/0 is NaN and there is nothing to recover.
 * - atan2(1, -0) came back -pi/2 and atan2(-1, -0) came back +pi/2, the
 *   answers reflected. 1 / -0 is -inf, so `atan` reads the sign of the
 *   divisor as if it belonged to y.
 * - atan2(-0, -8) came back +pi where the answer is -pi. -0 / -8 is +0, so
 *   the sign of y is gone before the quadrant is chosen -- and this one is
 *   nowhere near the origin, which is why the whole zero *row* is patched
 *   rather than the two axes crossing at it.
 * - atan2(+-inf, +-inf) came back NaN, where the answer is the diagonal of
 *   the quadrant: +-pi/4 or +-3pi/4. inf/inf is the same indeterminate form
 *   0/0 is, reached from the other end.
 *
 * Everywhere else the quotient loses nothing and the answer is Metal's own.
 * A NaN in either argument is excluded, because `x == 0` can hold while y is
 * NaN and the answer there is NaN, which `atan2` already gives.
 *
 * One expression covers the whole y == 0 row because `signbit` reads -0 and
 * every negative x alike, and `copysign` puts the sign of y back on top. The
 * three patched sets do not overlap: an argument is zero, or infinite, or
 * neither. */
template <typename T> inline T nf_atan2(T y, T x) {
    T flat = copysign(select(T(0.0f), T(M_PI_F), signbit(x)), y);
    T quarter = copysign(T(M_PI_2_F), y);
    T diagonal = copysign(select(T(M_PI_4_F), T(3.0f * M_PI_4_F), signbit(x)), y);
    T off_axis = atan2(y, x);

    T at_a_zero = nf_eq(x, T(0.0f)) + nf_eq(y, T(0.0f));
    T both_infinite = nf_isinf(x) * nf_isinf(y);
    T known = select(select(quarter, flat, y == T(0.0f)), diagonal,
                     both_infinite != T(0.0f));
    T reachable = T(1.0f) - nf_isnan(x);
    T patched = (at_a_zero + both_infinite) * reachable * (T(1.0f) - nf_isnan(y));
    return select(off_axis, known, patched != T(0.0f));
}

/* The phase of a real number is 0 or pi. Written as a helper because
 * `atan2(0.0f, value)` will not compile against a float4. */
template <typename T> inline T nf_angle(T v, float scale) {
    return nf_atan2(T(0.0f), v) * scale;
}

/* What an integer or boolean destination dtype means on float32 storage, in
 * the shape the generated kernels need. Mirrors the prelude's `nd_convert`,
 * which is scalar only. */
template <typename T> inline T nf_convert(T value, uint mode, float low, float high) {
    if (mode == 1u) return clamp(rint(value), T(low), T(high));
    if (mode == 2u) return nf_bool(value);
    return value;
}

/* The bitwise family cannot be a template: `int(v)` and `int4(v)` are the
 * same idea under two spellings and MSL has no trait to pick between them.
 * `rint` first, because an integer dtype is a promise about rounding and a
 * value that drifted to 2.9999998 must not truncate to 2. */
inline float nf_bit_and(float a, float b) { return float(int(rint(a)) & int(rint(b))); }
inline float4 nf_bit_and(float4 a, float4 b) { return float4(int4(rint(a)) & int4(rint(b))); }
inline float nf_bit_or(float a, float b) { return float(int(rint(a)) | int(rint(b))); }
inline float4 nf_bit_or(float4 a, float4 b) { return float4(int4(rint(a)) | int4(rint(b))); }
inline float nf_bit_xor(float a, float b) { return float(int(rint(a)) ^ int(rint(b))); }
inline float4 nf_bit_xor(float4 a, float4 b) { return float4(int4(rint(a)) ^ int4(rint(b))); }
inline float nf_shl(float a, float b) { return float(int(rint(a)) << int(rint(b))); }
inline float4 nf_shl(float4 a, float4 b) { return float4(int4(rint(a)) << int4(rint(b))); }
inline float nf_shr(float a, float b) { return float(int(rint(a)) >> int(rint(b))); }
inline float4 nf_shr(float4 a, float4 b) { return float4(int4(rint(a)) >> int4(rint(b))); }
inline float nf_invert(float a) { return float(~int(rint(a))); }
inline float4 nf_invert(float4 a) { return float4(~int4(rint(a))); }

/* An operand of the fast path is either as long as the output or one element
 * standing in for all of them -- a scalar the host wrapped, or a size-one
 * array broadcasting. `step` is 1 or 0 and is uniform across the dispatch, so
 * the branch is free and the pointer cast only happens on the arm taken. */
/* `step` names one of three layouts rather than a stride: 0 is one value
 * broadcast over everything, 1 is dense, and anything larger is an operand
 * that REPEATS every `step` elements -- a row added to every row of a matrix,
 * which is what a bias and a normalisation both are. That case used to miss
 * the dense path entirely and go through the strided walk one element at a
 * time; [4096, 4096] + [4096] cost 63.5 ms against 16.7 for the same bytes
 * with both operands full size.
 *
 * The wrap is `at - (at / step) * step`, one divide per four elements rather
 * than the walk's per-element index arithmetic. The host only names a wrap
 * whose length divides by four, so a float4 load can never straddle the seam
 * and stays sixteen-byte aligned. */
inline float4 nf_load4(device const float* p, uint at, uint step) {
    if (step == 0u) return float4(p[0]);
    if (step == 1u) return *((device const float4*)(p + at));
    return *((device const float4*)(p + at - (at / step) * step));
}
inline float nf_load1(device const float* p, uint at, uint step) {
    if (step == 0u) return p[0];
    if (step == 1u) return p[at];
    return p[at - (at / step) * step];
}

/* Every operand's float slot for element `linear`, in one walk.
 *
 * The prelude's `nd_offset` costs a division and a modulo per axis and is
 * called once per operand; the device has neither in hardware and the pair
 * costs twice what one does. These take the quotient once, recover the index
 * by subtraction, and accumulate into all the operands at the same time, so a
 * ternary dispatch over a rank-4 array issues four divisions where the
 * obvious spelling issues thirty-two. */
inline void nf_walk2(device const float* meta, uint linear,
                     thread int& first, thread int& second) {
    int rank = int(meta[0]);
    int base = 1 + rank;
    int step = rank + 1;
    first = int(meta[base]);
    second = int(meta[base + step]);
    uint rest = linear;
    for (int axis = rank - 1; axis >= 0; axis--) {
        uint extent = uint(meta[1 + axis]);
        uint next = rest / extent;
        int index = int(rest - next * extent);
        first += index * int(meta[base + 1 + axis]);
        second += index * int(meta[base + step + 1 + axis]);
        rest = next;
    }
}

inline void nf_walk3(device const float* meta, uint linear,
                     thread int& first, thread int& second, thread int& third) {
    int rank = int(meta[0]);
    int base = 1 + rank;
    int step = rank + 1;
    first = int(meta[base]);
    second = int(meta[base + step]);
    third = int(meta[base + 2 * step]);
    uint rest = linear;
    for (int axis = rank - 1; axis >= 0; axis--) {
        uint extent = uint(meta[1 + axis]);
        uint next = rest / extent;
        int index = int(rest - next * extent);
        first += index * int(meta[base + 1 + axis]);
        second += index * int(meta[base + step + 1 + axis]);
        third += index * int(meta[base + 2 * step + 1 + axis]);
        rest = next;
    }
}

inline void nf_walk4(device const float* meta, uint linear, thread int& first,
                     thread int& second, thread int& third, thread int& fourth) {
    int rank = int(meta[0]);
    int base = 1 + rank;
    int step = rank + 1;
    first = int(meta[base]);
    second = int(meta[base + step]);
    third = int(meta[base + 2 * step]);
    fourth = int(meta[base + 3 * step]);
    uint rest = linear;
    for (int axis = rank - 1; axis >= 0; axis--) {
        uint extent = uint(meta[1 + axis]);
        uint next = rest / extent;
        int index = int(rest - next * extent);
        first += index * int(meta[base + 1 + axis]);
        second += index * int(meta[base + step + 1 + axis]);
        third += index * int(meta[base + 2 * step + 1 + axis]);
        fourth += index * int(meta[base + 3 * step + 1 + axis]);
        rest = next;
    }
}
"""

let _UNARY_TEMPLATE = """
kernel void nfu_@NAME@(device float* dst [[buffer(0)]],
                       device const float* src [[buffer(1)]],
                       constant uint& count [[buffer(2)]],
                       constant uint& mode [[buffer(3)]],
                       constant uint& low [[buffer(4)]],
                       constant uint& high [[buffer(5)]],
                       constant uint& b0 [[buffer(6)]],
                       constant uint& b1 [[buffer(7)]],
                       constant uint& b2 [[buffer(8)]],
                       uint id [[thread_position_in_grid]]) {
    float lo = as_type<float>(low);
    float hi = as_type<float>(high);
@PARAMS@    uint at = id * 4u;
    if (at + 4u <= count) {
        float4 value = *((device const float4*)(src + at));
        *((device float4*)(dst + at)) = nf_convert(@EXPR@, mode, lo, hi);
        return;
    }
    for (uint k = at; k < count; k++) {
        float value = src[k];
        dst[k] = nf_convert(@EXPR@, mode, lo, hi);
    }
}

kernel void nfu_@NAME@_strided(device float* dst [[buffer(0)]],
                               device const float* src [[buffer(1)]],
                               device const float* meta [[buffer(2)]],
                               constant uint& count [[buffer(3)]],
                               constant uint& mode [[buffer(4)]],
                               constant uint& low [[buffer(5)]],
                               constant uint& high [[buffer(6)]],
                               constant uint& b0 [[buffer(7)]],
                               constant uint& b1 [[buffer(8)]],
                               constant uint& b2 [[buffer(9)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float lo = as_type<float>(low);
    float hi = as_type<float>(high);
@PARAMS@    int to = 0;
    int from = 0;
    nf_walk2(meta, id, to, from);
    float value = src[from];
    dst[to] = nf_convert(@EXPR@, mode, lo, hi);
}
"""

let _BINARY_TEMPLATE = """
kernel void nfb_@NAME@(device float* dst [[buffer(0)]],
                       device const float* lhs [[buffer(1)]],
                       device const float* rhs [[buffer(2)]],
                       constant uint& count [[buffer(3)]],
                       constant uint& a_step [[buffer(4)]],
                       constant uint& b_step [[buffer(5)]],
                       constant uint& mode [[buffer(6)]],
                       constant uint& low [[buffer(7)]],
                       constant uint& high [[buffer(8)]],
                       constant uint& b0 [[buffer(9)]],
                       constant uint& b1 [[buffer(10)]],
                       constant uint& b2 [[buffer(11)]],
                       uint id [[thread_position_in_grid]]) {
    float lo = as_type<float>(low);
    float hi = as_type<float>(high);
@PARAMS@    uint at = id * 4u;
    if (at + 4u <= count) {
        float4 a = nf_load4(lhs, at, a_step);
        float4 b = nf_load4(rhs, at, b_step);
        *((device float4*)(dst + at)) = nf_convert(@EXPR@, mode, lo, hi);
        return;
    }
    for (uint k = at; k < count; k++) {
        float a = nf_load1(lhs, k, a_step);
        float b = nf_load1(rhs, k, b_step);
        dst[k] = nf_convert(@EXPR@, mode, lo, hi);
    }
}

kernel void nfb_@NAME@_strided(device float* dst [[buffer(0)]],
                               device const float* lhs [[buffer(1)]],
                               device const float* rhs [[buffer(2)]],
                               device const float* meta [[buffer(3)]],
                               constant uint& count [[buffer(4)]],
                               constant uint& mode [[buffer(5)]],
                               constant uint& low [[buffer(6)]],
                               constant uint& high [[buffer(7)]],
                               constant uint& b0 [[buffer(8)]],
                               constant uint& b1 [[buffer(9)]],
                               constant uint& b2 [[buffer(10)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float lo = as_type<float>(low);
    float hi = as_type<float>(high);
@PARAMS@    int to = 0;
    int left = 0;
    int right = 0;
    nf_walk3(meta, id, to, left, right);
    float a = lhs[left];
    float b = rhs[right];
    dst[to] = nf_convert(@EXPR@, mode, lo, hi);
}
"""

let _TERNARY_TEMPLATE = """
kernel void nft_@NAME@(device float* dst [[buffer(0)]],
                       device const float* first [[buffer(1)]],
                       device const float* second [[buffer(2)]],
                       device const float* third [[buffer(3)]],
                       constant uint& count [[buffer(4)]],
                       constant uint& a_step [[buffer(5)]],
                       constant uint& b_step [[buffer(6)]],
                       constant uint& c_step [[buffer(7)]],
                       constant uint& mode [[buffer(8)]],
                       constant uint& low [[buffer(9)]],
                       constant uint& high [[buffer(10)]],
                       uint id [[thread_position_in_grid]]) {
    float lo = as_type<float>(low);
    float hi = as_type<float>(high);
    uint at = id * 4u;
    if (at + 4u <= count) {
        float4 a = nf_load4(first, at, a_step);
        float4 b = nf_load4(second, at, b_step);
        float4 c = nf_load4(third, at, c_step);
        *((device float4*)(dst + at)) = nf_convert(@EXPR@, mode, lo, hi);
        return;
    }
    for (uint k = at; k < count; k++) {
        float a = nf_load1(first, k, a_step);
        float b = nf_load1(second, k, b_step);
        float c = nf_load1(third, k, c_step);
        dst[k] = nf_convert(@EXPR@, mode, lo, hi);
    }
}

kernel void nft_@NAME@_strided(device float* dst [[buffer(0)]],
                               device const float* first [[buffer(1)]],
                               device const float* second [[buffer(2)]],
                               device const float* third [[buffer(3)]],
                               device const float* meta [[buffer(4)]],
                               constant uint& count [[buffer(5)]],
                               constant uint& mode [[buffer(6)]],
                               constant uint& low [[buffer(7)]],
                               constant uint& high [[buffer(8)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    float lo = as_type<float>(low);
    float hi = as_type<float>(high);
    int to = 0;
    int one = 0;
    int two = 0;
    int three = 0;
    nf_walk4(meta, id, to, one, two, three);
    float a = first[one];
    float b = second[two];
    float c = third[three];
    dst[to] = nf_convert(@EXPR@, mode, lo, hi);
}
"""

let _COMPLEX_TEMPLATE = """
kernel void nfc_@NAME@(device float* dst [[buffer(0)]],
                       device const float* src [[buffer(1)]],
                       constant uint& count [[buffer(2)]],
                       constant uint& b0 [[buffer(3)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
@PARAMS@    float re = src[id * 2u];
    float im = src[id * 2u + 1u];
    dst[id] = @EXPR@;
}

kernel void nfc_@NAME@_strided(device float* dst [[buffer(0)]],
                               device const float* src [[buffer(1)]],
                               device const float* meta [[buffer(2)]],
                               constant uint& count [[buffer(3)]],
                               constant uint& b0 [[buffer(4)]],
                               uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
@PARAMS@    int to = 0;
    int from = 0;
    nf_walk2(meta, id, to, from);
    float re = src[from];
    float im = src[from + 1];
    dst[to] = @EXPR@;
}
"""

#: The scalar declarations a row's expression actually reaches for.
#:
#: Emitted only where the text mentions them: an unread `as_type<float>` of a
#: constant argument is dead, but it warns, and a shader library that warns
#: forty times is one nobody reads the real diagnostics out of.
fn _param_lines(expression: str, most: int) -> str {
    var lines = ""
    for index in 0..most {
        let name = f"p{index}"
        if expression.contains(name) {
            lines += "    float " + name + " = as_type<float>(b" + f"{index}" + ");\n"
        }
    }
    return lines
}

fn _emit(template: str, name: str, expression: str, most: int) -> str {
    let with_params = template.replace("@PARAMS@", _param_lines(expression, most))
    let with_expression = with_params.replace("@EXPR@", expression)
    return with_expression.replace("@NAME@", name)
}

#: The generated half of the shader library: two entry points per table row.
fn ufunc_kernels() -> str {
    var parts: list[str] = []
    for (name, expression, _kind) in UNARY_FORMS {
        parts.push(_emit(_UNARY_TEMPLATE, name, expression, 3))
    }
    for (name, expression, _kind) in BINARY_FORMS {
        parts.push(_emit(_BINARY_TEMPLATE, name, expression, 3))
    }
    for (name, expression, _kind) in TERNARY_FORMS {
        parts.push(_emit(_TERNARY_TEMPLATE, name, expression, 0))
    }
    for (name, expression, _kind) in COMPLEX_FORMS {
        parts.push(_emit(_COMPLEX_TEMPLATE, name, expression, 1))
    }
    return "\n".join(parts)
}

fn _kinds(forms: list[tuple[str, str, int]], into: dict[str, int]) -> dict[str, int] {
    for (name, _expression, kind) in forms { into[name] = kind }
    return into
}

pub let SOURCE = PRELUDE + HELPERS + ufunc_kernels()

#: Result rule by entry name, so a wrapper names its ufunc once instead of
#: repeating a rule the table already carries. The ternaries are absent:
#: `where` must not promote against its condition, so both of them are
#: handed a dtype outright.
pub let KINDS = _kinds(BINARY_FORMS, _kinds(UNARY_FORMS, {}))

#: The helpers alone, which is what a fused kernel is compiled on top of. The
#: prelude's kernels are left out: a fused library is built once per chain
#: shape, and compiling fourteen unused entry points into each one is time.
pub let FUSED_BASE = "#include <metal_stdlib>\nusing namespace metal;\n" + HELPERS

fn _expressions() -> dict[str, str] {
    var out: dict[str, str] = {}
    for forms in [UNARY_FORMS, BINARY_FORMS, TERNARY_FORMS] {
        for (name, expression, _kind) in forms { out[name] = expression }
    }
    return out
}

#: The Metal expression of every real table row, by entry name.
pub let EXPRESSIONS = _expressions()
