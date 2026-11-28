#: Reductions, scans, lags and windows.
#:
#: Every case here computes its answer a second way and compares. The second
#: way is a plain host loop over the same numbers — the definition of the
#: statistic, written out — so a kernel that is fast and wrong fails. Where two
#: kernels answer the same question, both are checked against that loop rather
#: than against each other: the rolling tests run either side of the window
#: where the module switches from the direct path to the prefix one, and the
#: reduction tests run a row count that divides by four and one that does not,
#: so the four-at-a-time read and the scalar fallback both appear.
#:
#: The 70000-row cases are built by `Index.range().materialize()`, on the
#: device, so they cost a dispatch rather than a host loop over seventy
#: thousand boxed floats — and they are the only ones that reach the second and
#: third levels of the scan and the strided reduction grid, where every bug in
#: a carry lives. The one exception is the `Datetime` case, which has to be
#: uploaded because no device path builds a stamp ramp; seventy thousand
#: `wide_pack` calls is the price of reaching the strided grid with two lanes.
import std.gpu as gpu
import std.math
from std.math import NAN, is_nan
from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true
from jaiframe.column import Agg, Column, DataFrame, Dtype, Index, Series, Value
from jaiframe.column import NA
from jaiframe.reduce import ColumnStats, Window
from jaiframe.reduce import all_, any_, corr, corrwith, count, cov, cumcount_na, cummax
from jaiframe.reduce import cummin, cumprod, cumsum, describe, diff, ewm, expanding
from jaiframe.reduce import first_valid_index, idxmax, idxmin, kurtosis, last_valid_index
from jaiframe.reduce import maximum, mean, median, minimum, pct_change, product, quantile
from jaiframe.reduce import reduce_column, rolling, scan_column, sem, shift, shift_column
from jaiframe.reduce import skew, std, sum, variance

fn present(values: list[float]) -> list[float] {
    var out: list[float] = []
    for value in values {
        if not is_nan(value) { out.push(value) }
    }
    return out
}

fn host_sum(values: list[float]) -> float {
    var total = 0.0
    for value in present(values) { total += value }
    return total
}

fn host_mean(values: list[float]) -> float {
    let kept = present(values)
    if kept.len() == 0 { return NAN }
    return host_sum(values) / float(kept.len())
}

#: Two-pass variance, which is the definition and not the shortcut the kernel
#: takes.
fn host_variance(values: list[float], ddof: int) -> float {
    let kept = present(values)
    if kept.len() - ddof <= 0 { return NAN }
    let middle = host_mean(values)
    var total = 0.0
    for value in kept { total += (value - middle) * (value - middle) }
    return total / float(kept.len() - ddof)
}

fn host_min(values: list[float]) -> float {
    var best = NAN
    for value in present(values) {
        if is_nan(best) or value < best { best = value }
    }
    return best
}

fn host_max(values: list[float]) -> float {
    var best = NAN
    for value in present(values) {
        if is_nan(best) or value > best { best = value }
    }
    return best
}

#: Insertion sort of the present values, so a quantile has an answer that owes
#: nothing to the radix search under test.
fn host_sorted(values: list[float]) -> list[float] {
    var out: list[float] = []
    for value in present(values) {
        var at = out.len()
        out.push(value)
        while at > 0 and out[at - 1] > value {
            out[at] = out[at - 1]
            out[at - 1] = value
            at -= 1
        }
    }
    return out
}

fn host_quantile(values: list[float], q: float) -> float {
    let ordered = host_sorted(values)
    if ordered.len() == 0 { return NAN }
    let position = q * float(ordered.len() - 1)
    let lower = int(math.floor(position))
    let upper = if lower + 1 < ordered.len() { lower + 1 } else { lower }
    let fraction = position - float(lower)
    return ordered[lower] + fraction * (ordered[upper] - ordered[lower])
}

fn host_window(
    values: list[float],
    window: int,
    min_periods: int,
    center: bool,
    what: str
) -> list[float] {
    let rows = values.len()
    let lead = if center { (window - 1) // 2 } else { 0 }
    var out: list[float] = []
    for row in 0..rows {
        let last = row + lead
        let first = last - window + 1
        let low = if first < 0 { 0 } else { first }
        let high = if last > rows - 1 { rows - 1 } else { last }
        var slice: list[float] = []
        if high >= low {
            for at in low..high + 1 { slice.push(values[at]) }
        }
        let kept = present(slice)
        if what == "count" {
            out.push(float(kept.len()))
            continue
        }
        if kept.len() == 0 or kept.len() < min_periods {
            out.push(NAN)
            continue
        }
        out.push(match what {
            "sum" => host_sum(slice),
            "mean" => host_mean(slice),
            "min" => host_min(slice),
            "max" => host_max(slice),
            "median" => host_quantile(slice, 0.5),
            _ => host_variance(slice, 1),
        })
    }
    return out
}

fn assert_lanes(
    actual: list[float],
    expected: list[float],
    tolerance: float,
    message: str
) -> void {
    assert_eq(actual.len(), expected.len(), f"{message}: length")
    for (at, want) in expected.enumerate() {
        if is_nan(want) {
            assert_true(is_nan(actual[at]), f"{message}: row {at} should be missing")
            continue
        }
        assert_near(actual[at], want, tolerance: tolerance, message: f"{message}: row {at}")
    }
}

let SAMPLE = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0, 5.0, 8.0]
let GAPPY = [3.0, NAN, 4.0, 1.0, NAN, 9.0, 2.0, 6.0, 5.0, NAN, 5.0, 8.0]

fn column_summary(column: Column) -> list[float] {
    return [
        reduce_column(column, Agg.Sum).to_float(),
        reduce_column(column, Agg.Mean).to_float(),
        reduce_column(column, Agg.Min).to_float(),
        reduce_column(column, Agg.Max).to_float(),
        float(reduce_column(column, Agg.Count).to_int()),
        reduce_column(column, Agg.Var).to_float(),
        reduce_column(column, Agg.Median).to_float(),
    ]
}

fn test_a_seventy_thousand_row_column_reduces_to_the_closed_form() -> void {
    if not gpu.is_available() { return }
    let rows = 70000
    let ramp = Index.range(rows).materialize()[0]
    defer { ramp.free() }
    let expected = float(rows) * float(rows - 1) / 2.0
    assert_near(
        reduce_column(ramp, Agg.Sum).to_float(),
        expected,
        tolerance: expected * 1e-5,
        message: "the strided grid and the join have to add up"
    )
    assert_eq(reduce_column(ramp, Agg.Min).to_int(), 0)
    assert_eq(reduce_column(ramp, Agg.Max).to_int(), rows - 1)
    assert_eq(reduce_column(ramp, Agg.Count).to_int(), rows)
    assert_near(reduce_column(ramp, Agg.Median).to_float(), float(rows - 1) / 2.0, tolerance: 1.0)
}
