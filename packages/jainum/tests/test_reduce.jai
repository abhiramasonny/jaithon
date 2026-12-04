#: Tests for jainum's reductions and scans.
import std.gpu as gpu
import std.math
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jainum.array import BOOL, COMPLEX64, FLOAT32, INT32, INT64, NDArray, element_count, sl
from jainum.reduce import all, allclose, amax, amin, any, argmax, argmin, array_equal, count_nonzero, cummax, cummin, cumprod, cumsum, mean, nanargmax, nanargmin, nanmax, nanmean, nanmin, nanstd, nansum, nanvar, prod, ptp, std, sum, trace, variance, max as fold_max, min as fold_min, set_host_folds

fn have_gpu() -> bool { return gpu.is_available() }

fn is_nan(value: float) -> bool { return value != value }

fn holding(shape: list[int], values: list[float], dtype: int = FLOAT32) -> NDArray {
    let a = NDArray(shape, dtype)
    a.upload(values)
    return a
}

#: A small whole-array sum, min or max on the CPU gives what the GPU fold
#: gives: on a plain array, on a window that starts part way into its
#: storage, and with a NaN, which both min and max hand back.
fn test_the_cpu_folds_agree_with_the_gpu_fold() -> void {
    if not have_gpu() { return }
    let was = set_host_folds(true)
    defer { set_host_folds(was) }
    var values: list[float] = []
    for index in 0..3000 { values.push(float(index * 37 % 101) * 0.25 - 12.0) }
    let a = holding([30, 100], values)
    defer { a.free() }
    let window = a[sl(10, 20)]
    var poisoned = [value for value in values]
    poisoned[1234] = math.NAN
    let b = holding([3000], poisoned)
    defer { b.free() }
    var answers: list[list[float]] = []
    for on in [true, false] {
        set_host_folds(on)
        var row: list[float] = []
        for source in [a, window] {
            row.push(sum(source).item())
            row.push(fold_min(source).item())
            row.push(fold_max(source).item())
        }
        answers.push(row)
        assert_true(
            is_nan(fold_min(b).item()) and is_nan(fold_max(b).item()),
            f"NaN wins, cpu {on}"
        )
        assert_true(is_nan(sum(b).item()), f"a NaN sum, cpu {on}")
    }
    for (index, value) in answers[0].enumerate() {
        assert_near(value, answers[1][index], 1e-3, f"fold {index}")
    }
}
