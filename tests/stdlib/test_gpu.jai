#: The device paths agree with the arithmetic they claim to perform.
#:
#: Every operation in `std.gpu` has a CPU implementation and chooses between the
#: two by size, so a test that stays under `MIN_GPU_ELEMENTS` never reaches the
#: device at all and proves nothing about it. Every case here is deliberately
#: larger than that, and checks the device answer against a value this file
#: computes for itself.
#:
#: A device buffer holds 32-bit floats and a Jaithon float is a double, so the
#: comparisons are tolerant, and relative rather than absolute: a sum of a
#: hundred thousand terms carries far more rounding than one product does, and a
#: single fixed epsilon would either fail on the sum or prove nothing about the
#: product.
#:
#: The sizes are chosen to land on the edges the kernels actually have. The
#: elementwise kernels do four elements per thread, so a length that is not a
#: multiple of four exercises the tail. The matrix kernel works in 16x16 tiles,
#: so 70 exercises a ragged tile and 64 exercises the exact multiple.
import std.gpu
import std.math
from std.test import assert_eq, assert_true, assert_len, assert_throws

let N = 100_000

let ASYNC_SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void add_one(device float* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    values[i] += 1.0f;
}
kernel void twice(device float* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    values[i] *= 2.0f;
}
"""

fn ramp(n: int, scale: float) -> list[float] {
    var out: list[float] = []
    var i = 0
    while i < n {
        out.push(i % 97 * scale)
        i += 1
    }
    return out
}

#: Relative closeness, so the tolerance means the same thing for a product of
#: two small numbers and for a sum of a hundred thousand of them.
fn close(a: float, b: float, tolerance: float) -> bool {
    var scale = math.fabs(a)
    if math.fabs(b) > scale { scale = math.fabs(b) }
    if scale < 1.0 { scale = 1.0 }
    return math.fabs(a - b) <= tolerance * scale
}

fn test_the_vector_kernels_handle_a_ragged_tail() -> void {
    let n = 4099
    let a = ramp(n, 1.0)
    let b = ramp(n, 2.0)
    let sum = gpu.vector_add(a, b)
    let product = gpu.vector_mul(a, b)
    assert_len(sum, n)
    assert_len(product, n)
    for i in [n - 4, n - 3, n - 2, n - 1] {
        assert_true(close(sum[i], a[i] + b[i], 1e-6), f"tail add at {i}")
        assert_true(close(product[i], a[i] * b[i], 1e-6), f"tail mul at {i}")
    }
}

fn test_reduce_sum_matches_a_running_total() -> void {
    let a = ramp(N, 1.0)
    var want = 0.0
    for v in a { want = want + v }
    assert_true(close(gpu.reduce_sum(a), want, 1e-4), "reduce_sum")
}

fn test_dot_matches_the_sum_of_products() -> void {
    let a = ramp(N, 1.0)
    let b = ramp(N, 0.5)
    var want = 0.0
    var i = 0
    while i < N {
        want = want + a[i] * b[i]
        i += 1
    }
    assert_true(close(gpu.dot(a, b), want, 1e-4), "dot")
}

#: Packing on the way off the device agrees with narrowing to bytes and packing
#: those, which is the two-pass route it replaces.
fn test_pack_argb_matches_narrowing_then_packing() -> void {
    if not gpu.is_available() { return }
    let pixels = N // 3
    let values = gpu.Buffer(pixels * 3)
    defer { values.free() }
    var raw: list[float] = []
    for index in 0..pixels * 3 {
        #: Past both ends as well as between them, so the clamping is exercised.
        raw.push(float(index % 301) - 20.0)
    }
    values.upload(raw)
    let one_pass = values.pack_argb(0, pixels * 3, 3)
    let two_pass = __prim__.list_pack_argb(values.download_u8(0, pixels * 3), 3)
    assert_len(one_pass, pixels)
    assert_eq(one_pass, two_pass)
}

#: A kernel source built the way a generator builds one: a few lines
#: accumulated with `+`, then one chunk longer than all of them together.
#:
#: The shape matters, and is the whole reason the test below bites. A growing
#: concatenation writes into a shared buffer that is allocated at twice the
#: length it was created for, so a buffer never holds more than twice what it
#: has room for -- append more than that slack and the concatenation copies
#: into a fresh buffer instead of writing in place. Ending with a chunk longer
#: than everything before it forces exactly that copy, which leaves the
#: returned string at the front of a buffer with its own length again in
#: slack. Without that, whether the append below lands in the shared buffer at
#: all is an accident of how the pieces happened to add up: the first version
#: of this test built a 178-byte source into a 190-byte buffer, and the
#: 19-byte append did not fit, so it copied and proved nothing.
let APPEND_HEAD: list[str] = ["#include <metal_stdlib>", "using namespace metal;"]

let APPEND_BODY = """
kernel void probe_add_one(device float* v [[buffer(0)]],
                          uint i [[thread_position_in_grid]]) {
    v[i] = v[i] + 1.0f;
}

kernel void probe_double(device float* v [[buffer(0)]],
                         uint i [[thread_position_in_grid]]) {
    v[i] = v[i] * 2.0f;
}
"""

let APPEND_SUFFIX = "\n||| appended past the source |||\n"

fn build_appendable_source() -> str {
    var text = ""
    for line in APPEND_HEAD { text = text + line + "\n" }
    return text + APPEND_BODY
}
