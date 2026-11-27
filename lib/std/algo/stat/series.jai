import std.math
from std.algo.stat.describe import _quantile_of_sorted, min_max

#: The cap on automatic bin selection, so that one far outlier cannot ask for
#: millions of empty bins.
const MAX_BINS: int = 10_000

#: Return the mean of every consecutive window of `window` values.
#:
#: Uses a running total (O(n), not O(n * window)); over a very long series
#: this accumulates a little rounding drift, negligible next to what a moving
#: average is normally used on.
#:
#: ```
#: moving_average([1.0, 2.0, 3.0, 4.0], 2)    # [1.5, 2.5, 3.5]
#: ```
pub fn moving_average(values: list[float], window: int) -> list[float] {
    if window < 1 { throw ValueError(f"window must be at least 1, got {window}") }
    if window > values.len() {
        throw ValueError(f"window {window} exceeds the {values.len()} values available")
    }
    var total = 0.0
    for index in 0..window { total += values[index] }
    let averages = [total / window]
    for index in window..values.len() {
        total += values[index] - values[index - window]
        averages.push(total / window)
    }
    return averages
}

#: Return the exponentially weighted moving average of `values`.
#:
#: Seeded with the first value, so the result is as long as the input and its
#: first entry exact; seeding with the mean of the first few values instead
#: would trade that exactness for a shorter warm-up.
#:
#: ```
#: exponential_moving_average([1.0, 2.0, 3.0], 0.5)    # [1.0, 1.5, 2.25]
#: ```
pub fn exponential_moving_average(values: list[float], alpha: float) -> list[float] {
    if values.len() == 0 { throw ValueError("exponential_moving_average of an empty list") }
    if alpha <= 0.0 or alpha > 1.0 {
        throw ValueError(f"alpha must be in (0, 1], got {alpha}")
    }
    var current = values[0]
    let smoothed = [current]
    for index in 1..values.len() {
        current = alpha * values[index] + (1.0 - alpha) * current
        smoothed.push(current)
    }
    return smoothed
}

#: Return the bin edges and the count in each bin.
#:
#: The last bin is closed at both ends, so the maximum lands inside it rather
#: than in a bin of its own. A list of all-identical values gets a single bin
#: of width one, centred on the value.
#:
#: ```
#: let (edges, counts) = histogram([1.0, 2.0, 3.0, 4.0], 2)
#: edges     # [1.0, 2.5, 4.0]
#: counts    # [2, 2]
#: ```
pub fn histogram(values: list[float], bins: int? = null) -> tuple[list[float], list[int]] {
    if values.len() == 0 { throw ValueError("histogram of an empty list") }
    let count = bins ?? freedman_diaconis_bins(values)
    if count < 1 { throw ValueError(f"bins must be at least 1, got {count}") }
    let (lowest, highest) = min_max(values)
    var start = lowest
    var stop = highest
    if start == stop {
        start = lowest - 0.5
        stop = highest + 0.5
    }
    let width = (stop - start) / count
    let edges = [start + width * index for index in 0..=count]
    let counts = [0 for _ in 0..count]
    for value in values {
        var index = int(math.floor((value - start) / width))
        if index < 0 { index = 0 }
        if index >= count { index = count - 1 }
        counts[index] += 1
    }
    return (edges, counts)
}

#: Return a bin count for `values` by the Freedman-Diaconis rule.
#:
#: Uses the interquartile range rather than the standard deviation, which
#: makes it robust to outliers (unlike Scott's rule).
#:
#: Falls back to Sturges' rule when the middle half of the data is a single
#: repeated value (zero bin width); capped at 10000 bins.
#:
#: ```
#: freedman_diaconis_bins([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])    # 2
#: ```
pub fn freedman_diaconis_bins(values: list[float]) -> int {
    let count = values.len()
    if count == 0 { throw ValueError("freedman_diaconis_bins of an empty list") }
    let ordered = sorted(values)
    let span = ordered[count - 1] - ordered[0]
    if span <= 0.0 { return 1 }
    let middle_half = _quantile_of_sorted(ordered, 0.75) - _quantile_of_sorted(ordered, 0.25)
    let width = 2.0 * middle_half / math.cbrt(float(count))
    if width <= 0.0 {
        return max(1, int(math.ceil(math.log2(float(count)))) + 1)
    }
    return max(1, min(MAX_BINS, int(math.ceil(span / width))))
}

#: Return the empirical distribution function as `(value, probability)` pairs.
#:
#: ```
#: cumulative_distribution([1.0, 2.0, 2.0, 3.0])
#: # [(1.0, 0.25), (2.0, 0.75), (3.0, 1.0)]
#: ```
pub fn cumulative_distribution(values: list[float]) -> list[tuple[float, float]] {
    if values.len() == 0 { throw ValueError("cumulative_distribution of an empty list") }
    let ordered = sorted(values)
    let total = float(ordered.len())
    let steps: list[tuple[float, float]] = []
    var index = 0
    while index < ordered.len() {
        var last = index
        while last + 1 < ordered.len() and ordered[last + 1] == ordered[index] { last += 1 }
        steps.push((ordered[index], float(last + 1) / total))
        index = last + 1
    }
    return steps
}
