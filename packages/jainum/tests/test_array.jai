#: Tests for jainum's array core: the dtype tags, the layout arithmetic, the
#: view rules of `__getitem__`, and the universal kernels every other module
#: builds on.
#:
#: The layout helpers are pure and run without a device. Everything that
#: touches `storage` returns early when there is no GPU, the way jaicv's suite
#: does.
import std.gpu as gpu
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jainum.array import BOOL, COMPLEX64, FLOAT32, FLOAT64, INT32, INT64
from jainum.array import ELLIPSIS, GROUP, MAX_EXACT_INT, NEWAXIS, NDArray, Slice
from jainum.array import broadcast_pair, broadcast_shapes, broadcast_strides
from jainum.array import contiguous_strides, copy_into, diagonal_view, dtype_is_bool
from jainum.array import dtype_is_complex, dtype_is_integer, dtype_lanes, dtype_name
from jainum.array import element_count, exclusive_scan, f32_bits, f32_from_bits, fill
from jainum.array import gather_flat, is_contiguous, layout_buffer, normalize_axes
from jainum.array import normalize_axis, promote, require_real, scatter_flat, sl

fn have_gpu() -> bool { return gpu.is_available() }

fn ramp(shape: list[int], dtype: int = FLOAT32) -> NDArray {
    let a = NDArray(shape, dtype)
    a.upload([float(index) for index in 0..element_count(shape) * dtype_lanes(dtype)])
    return a
}

fn math_scale(value: float) -> float {
    let magnitude = if value < 0.0 { -value } else { value }
    return magnitude * 1.0e-6 + 1.0e-30
}

#: The contracts the twelve modules above this one write against without
#: re-reading the file: what `len` means on an array, when `upload` refuses,
#: when `contiguous` costs an allocation, and what a freed array does.
fn test_the_contracts_the_other_modules_lean_on() -> void {
    if not have_gpu() { return }
    let a = ramp([3, 4])
    defer { a.free() }

    assert_eq(len(a), 3, "len is the leading axis, as numpy's is")
    assert_throws(TypeError, || len(a[0, 0]), "a 0-d array has no leading axis")

    #: `contiguous` hands back the array itself when it can, which is why
    #: `_dense` reports whether it allocated: freeing its result blindly would
    #: free the caller's array.
    assert_true(a.contiguous() == a, "a dense array at slot zero is its own dense form")
    let window = a[1..3, 1..3]
    let packed = window.contiguous()
    defer { packed.free() }
    assert_true(not packed == window)
    assert_eq(packed.to_list(), [5.0, 6.0, 9.0, 10.0])

    assert_throws(ValueError, || window.upload([0.0, 0.0, 0.0, 0.0]), "a view is not dense")
    assert_throws(ValueError, || a.copy().upload([1.0]), "the count must match exactly")

    let copied = a.copy()
    copied[0, 0] = 42.0
    defer { copied.free() }
    assert_eq(a[0, 0].item(), 0.0, "a copy owns its own allocation")

    let doomed = ramp([2])
    doomed.free()
    assert_throws(RuntimeError, || doomed[0])
    assert_true(f"{doomed}".contains("freed"), "printing a freed array does not touch it")
}
