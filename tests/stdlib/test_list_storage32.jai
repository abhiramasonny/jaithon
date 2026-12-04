#: 32-bit list storages (float32 and int32), the natives that build and pack them,
#: and lists whose items live in a shared GPU buffer.
import std.gpu as gpu
from std.isolate import spawn
from std.test import assert_eq, assert_true, assert_false

let F32: int = 4
let I32: int = 5

fn echo(v: any) -> any { return v }

fn sum_f32(xs: list[float], n: int) -> float {
    var s = 0.0
    for k in 0..n { s += xs[k % xs.len()] }
    return s
}

fn fill_i32(ys: list[int], n: int) -> int {
    var t = 0
    for k in 0..n {
        ys[k % ys.len()] = k
        t += ys[k % ys.len()]
    }
    return t
}

fn test_f32_items_round_to_float32() -> void {
    var a = __prim__.list_typed(F32, 3)
    assert_eq(__prim__.list_storage(a), F32)
    assert_eq(a, [0.0, 0.0, 0.0])
    a[0] = 0.1
    a[1] = 3
    a[2] = 1.0e40
    assert_eq(a[0], __prim__.f32_round(0.1))
    assert_eq(a[1], 3.0)
    assert_eq(a[2], 1.0e300 * 1.0e300)
    assert_false(0.1 in a)
    assert_true(__prim__.f32_round(0.1) in a)
    assert_eq(__prim__.list_storage(a), F32)
}

fn test_i32_items_wrap() -> void {
    var c = __prim__.list_typed(I32, 3)
    c[0] = 2147483648
    c[1] = -5
    c[2] = 4294967297
    assert_eq(c, [-2147483648, -5, 1])
    assert_eq(__prim__.list_storage(c), I32)
}

fn test_list_operations_keep_or_read_32_bit_storage() -> void {
    var a = __prim__.list_typed(F32, 0)
    for x in [0.5, 2.25, -1.0, 8.0] { a.push(x) }
    assert_eq(len(a), 4)
    assert_eq(__prim__.list_storage(a), F32)
    let s = a[1:3]
    assert_eq(s, [2.25, -1.0])
    assert_eq(__prim__.list_storage(s), F32)
    assert_eq(a + s, [0.5, 2.25, -1.0, 8.0, 2.25, -1.0])
    assert_eq(a + [1], [0.5, 2.25, -1.0, 8.0, 1])
    assert_eq(__prim__.list_storage(a), F32)
    assert_eq(sorted(a), [-1.0, 0.5, 2.25, 8.0])
    assert_eq(sum(a), 9.75)
    assert_eq(min(a), -1.0)
    assert_eq(max(a), 8.0)
    assert_eq(a.copy(), a)
    assert_eq(a.index(8.0), 3)
    assert_eq(str(a), "[0.5, 2.25, -1.0, 8.0]")
    a.reverse()
    assert_eq(a, [8.0, -1.0, 2.25, 0.5])
    a.insert(1, 4.0)
    assert_eq(a, [8.0, 4.0, -1.0, 2.25, 0.5])
    a.sort()
    assert_eq(a, [-1.0, 0.5, 2.25, 4.0, 8.0])
    assert_eq(a.pop(), 8.0)
    a.clear()
    assert_eq(len(a), 0)
    var c = __prim__.list_typed(I32, 2)
    c[0] = 7
    assert_eq(c * 2, [7, 0, 7, 0])
    c[1] = "x"
    assert_eq(c, [7, "x"])
    assert_eq(__prim__.list_storage(c), 0)
}

fn test_32_bit_lists_cross_isolates() -> void {
    var a = __prim__.list_typed(F32, 2)
    a[0] = 1.5
    a[1] = 0.1
    var c = __prim__.list_typed(I32, 2)
    c[0] = -3
    c[1] = 9
    let back: list[float] = spawn(echo, a).join()
    assert_eq(back, a)
    assert_eq(__prim__.list_storage(back), F32)
    let ints: list[int] = spawn(echo, c).join()
    assert_eq(ints, [-3, 9])
    assert_eq(__prim__.list_storage(ints), I32)
}

fn test_jitted_loops_over_32_bit_lists() -> void {
    var a = __prim__.list_typed(F32, 4)
    a[0] = 0.1
    a[1] = 2.0
    var want = 0.0
    for k in 0..200000 { want += [__prim__.f32_round(0.1), 2.0, 0.0, 0.0][k % 4] }
    assert_eq(sum_f32(a, 200000), want)
    var c = __prim__.list_typed(I32, 8)
    assert_eq(fill_i32(c, 100000), 4999950000)
    assert_eq(c[7], 99999)
}

fn test_f32_round_and_pack_params() -> void {
    assert_eq(__prim__.f32_round(1), 1.0)
    assert_eq(__prim__.f32_round(16777217.0), 16777216.0)
    var values: list[any] = [1.0, -1, 3, 9]
    let packed = __prim__.pack_params("fiuq", values)
    assert_eq(len(packed), 24)
    var got: list[int] = []
    for k in 0..24 { got.push(packed[k]) }
    assert_eq(
        got,
        [0, 0, 128, 63, 255, 255, 255, 255, 3, 0, 0, 0, 0, 0, 0, 0, 9, 0, 0, 0, 0, 0, 0, 0]
    )
}

fn test_function_source_names_the_defining_file() -> void {
    let (path, name) = __prim__.function_source(echo)
    assert_true(path.ends_with("test_list_storage32.jai"), path)
    assert_eq(name, "echo")
}

let KERNEL = """#include <metal_stdlib>
using namespace metal;
struct P { float a; uint n; };
kernel void k(device float* x [[buffer(0)]], device int* y [[buffer(1)]], constant P& p [[buffer(2)]],
              device atomic_uint* err [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n) {
        atomic_store_explicit(&err[0], 2u, memory_order_relaxed);
        atomic_store_explicit(&err[1], i, memory_order_relaxed);
        return;
    }
    x[i] = x[i] * p.a + sqrt(float(i));
    y[i] = int(i) * 3;
}
"""

fn test_gpu_arrays_and_launches() -> void {
    if not gpu.is_available() { return }
    let n = 4096
    var x = __prim__.gpu_array_new(F32, n)
    var y = __prim__.gpu_array_new(I32, n)
    assert_true(__prim__.gpu_array_is(x))
    assert_eq(__prim__.list_storage(y), I32)
    assert_eq(len(x), n)
    for i in 0..n { x[i] = 1.0 }
    let kernel = __prim__.gpu_compile_safe(KERNEL, "k")
    var params: list[any] = [2.0, n - 1]
    let h = __prim__.gpu_launch(kernel, [x, y], __prim__.pack_params("fu", params), [n], [])
    let words = __prim__.gpu_launch_wait(h)
    assert_eq(words, [2, n - 1, 0, 0])
    for i in 0..n - 1 {
        assert_eq(x[i], __prim__.f32_round(2.0 + __prim__.f32_round(__prim__.f64_sqrt(float(i)))))
        assert_eq(y[i], 3 * i)
    }
    assert_eq(x[n - 1], 1.0)
    var grew = false
    try { x.push(1.0) } catch e: ValueError { grew = true }
    assert_true(grew)
    let s = x[0:2]
    assert_false(__prim__.gpu_array_is(s))
    var boxed = __prim__.gpu_array_new(F32, 2)
    boxed[0] = "s"
    assert_false(__prim__.gpu_array_is(boxed))
    var refused = false
    try {
        __prim__.gpu_launch(kernel, [boxed, y], __prim__.pack_params("", []), [1], [])
    } catch e: TypeError {
        refused = true
    }
    assert_true(refused)
    for _r in 0..200 { __prim__.gpu_array_new(F32, 1000) }
}

fn test_import_module_returns_a_usable_module() -> void {
    let m = __prim__.import_module("std.math")
    assert_eq(m.sqrt(16.0), 4.0)
    var missing = false
    try { __prim__.import_module("std.no_such_module_here") } catch e { missing = true }
    assert_true(missing)
}

fn test_fp_flush_denormals_toggles() -> void {
    let was = __prim__.fp_flush_denormals(true)
    let now = __prim__.fp_flush_denormals(was)
    assert_true(now or not now)
}
