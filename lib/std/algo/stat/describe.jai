import std.math
from std.math import mean
from std.core import Printable

#: A running count, mean and variance, computed in one pass and O(1) memory.
#:
#: The naive formula `(sum_squares - sum*sum/n) / (n - 1)` suffers catastrophic
#: cancellation for large values; Welford's recurrence tracks deviations from
#: the running mean instead, which stays accurate regardless of scale.
#:
#: ```
#: let summary = Summary.of([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
#: summary.count()                                    # 8
#: math.round_to(summary.mean(), 12)                  # 5.0
#: math.round_to(summary.population_variance(), 12)   # 4.0
#: math.round_to(summary.variance(), 9)               # 4.571428571
#: ```
pub class Summary: Printable {
    var observations: int
    var running_mean: float
    var squared_deviations: float
    var lowest: float
    var highest: float

    #: Create an empty summary.
    pub fn init(self) {
        self.observations = 0
        self.running_mean = 0.0
        self.squared_deviations = 0.0
        self.lowest = 0.0
        self.highest = 0.0
    }

    #: Create a summary of `values` in one pass.
    pub static fn of(values: list[float]) -> Summary {
        let summary = Summary()
        for value in values { summary.push(value) }
        return summary
    }

    #: Fold one more observation in. O(1).
    pub fn push(self, value: float) -> void {
        self.observations += 1
        let delta = value - self.running_mean
        self.running_mean += delta / self.observations
        self.squared_deviations += delta * (value - self.running_mean)
        if self.observations == 1 {
            self.lowest = value
            self.highest = value
        } else {
            if value < self.lowest { self.lowest = value }
            if value > self.highest { self.highest = value }
        }
    }

    #: Fold in every value of `values`.
    pub fn extend(self, values: list[float]) -> void {
        for value in values { self.push(value) }
    }

    #: Return how many observations have been folded in.
    pub fn count(self) -> int { return self.observations }

    #: Return the arithmetic mean.
    #:
    #: Raises `ValueError` when nothing has been observed.
    pub fn mean(self) -> float {
        if self.observations == 0 { throw ValueError("mean of an empty Summary") }
        return self.running_mean
    }

    #: Return the sample variance, dividing by `n - 1`.
    #:
    #: Raises `ValueError` below two observations, where the estimator is
    #: undefined rather than zero.
    pub fn variance(self) -> float {
        if self.observations < 2 {
            throw ValueError(
                f"sample variance needs at least 2 observations, got {self.observations}"
            )
        }
        return self.squared_deviations / (self.observations - 1)
    }

    #: Return the population variance, dividing by `n`.
    pub fn population_variance(self) -> float {
        if self.observations == 0 { throw ValueError("variance of an empty Summary") }
        return self.squared_deviations / self.observations
    }

    #: Return the sample standard deviation.
    pub fn stdev(self) -> float { return math.sqrt(self.variance()) }

    #: Return the population standard deviation.
    pub fn population_stdev(self) -> float { return math.sqrt(self.population_variance()) }

    #: Return the smallest observation.
    pub fn min(self) -> float {
        if self.observations == 0 { throw ValueError("min of an empty Summary") }
        return self.lowest
    }

    #: Return the largest observation.
    pub fn max(self) -> float {
        if self.observations == 0 { throw ValueError("max of an empty Summary") }
        return self.highest
    }

    #: Return the summary of both sets of observations, without revisiting them.
    #:
    #: Chan-Golub-LeVeque's pairwise combination — stable for the same reason as
    #: the running update: the correction term is a difference of means, not
    #: sums, so parallel chunks can be merged safely.
    #:
    #: ```
    #: let left = Summary.of([1.0, 2.0, 3.0])
    #: let right = Summary.of([4.0, 5.0])
    #: left.merge(right).mean()    # 3.0
    #: ```
    pub fn merge(self, other: Summary) -> Summary {
        let combined = Summary()
        let total = self.observations + other.observations
        if total == 0 { return combined }
        let delta = other.running_mean - self.running_mean
        combined.observations = total
        combined.running_mean = self.running_mean + delta * other.observations / total
        combined.squared_deviations = self.squared_deviations +
            other.squared_deviations +
            delta * delta * self.observations * other.observations / total
        if self.observations == 0 {
            combined.lowest = other.lowest
            combined.highest = other.highest
        } elif other.observations == 0 {
            combined.lowest = self.lowest
            combined.highest = self.highest
        } else {
            combined.lowest = self.lowest
            combined.highest = self.highest
            if other.lowest < self.lowest { combined.lowest = other.lowest }
            if other.highest > self.highest { combined.highest = other.highest }
        }
        return combined
    }

    #: Return the summary rendered as `Summary(n=..., mean=..., variance=...)`.
    pub fn to_str(self) -> str {
        if self.observations < 2 { return f"Summary(n={self.observations})" }
        return f"Summary(n={self.observations}, mean={self.running_mean}, " +
            f"variance={self.variance()})"
    }

    fn __len__(self) -> int { return self.observations }

    fn __str__(self) -> str { return self.to_str() }
}

#: Return the middle value, averaging the two middle ones for an even count.
#:
#: ```
#: median([3.0, 1.0, 2.0])         # 2.0
#: median([1.0, 2.0, 3.0, 4.0])    # 2.5
#: ```
pub fn median(values: list[float]) -> float { return quantile(values, 0.5) }

#: Return the most frequent value, the smallest of them if several tie.
#:
#: ```
#: mode([1.0, 2.0, 2.0, 3.0])    # 2.0
#: ```
pub fn mode(values: list[float]) -> float { return multimode(values)[0] }

#: Return every value tied for most frequent, in ascending order.
#:
#: ```
#: multimode([1.0, 1.0, 2.0, 2.0, 3.0])    # [1.0, 2.0]
#: ```
pub fn multimode(values: list[float]) -> list[float] {
    if values.len() == 0 { throw ValueError("mode of an empty list is undefined") }
    let counts: dict[float, int] = {}
    for value in values { counts[value] = counts.get(value, 0) + 1 }
    var best = 0
    for count in counts.values() { best = max(best, count) }
    let winners: list[float] = []
    for (value, count) in counts.items() {
        if count == best { winners.push(value) }
    }
    return sorted(winners)
}

#: Return the value below which a fraction `q` of the data falls.
#:
#: Linear interpolation at position `q * (n - 1)` — R's type 7, the default of
#: NumPy, pandas and most spreadsheets, but not the only convention: matching
#: another tool's percentile output needs that tool's definition, not this one.
#:
#: ```
#: quantile([1.0, 2.0, 3.0, 4.0], 0.25)    # 1.75
#: quantile([1.0, 2.0, 3.0, 4.0], 1.0)     # 4.0
#: ```
pub fn quantile(values: list[float], q: float) -> float {
    if values.len() == 0 { throw ValueError("quantile of an empty list is undefined") }
    if q < 0.0 or q > 1.0 { throw ValueError(f"q must be in [0, 1], got {q}") }
    return _quantile_of_sorted(sorted(values), q)
}

#: Return the sample variance, dividing by `n - 1`.
#:
#: Computed with Welford's recurrence — see `Summary` for why the textbook
#: formula is not used. Raises `ValueError` below two values.
#:
#: ```
#: math.round_to(variance([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), 9)    # 4.571428571
#: ```
pub fn variance(values: list[float]) -> float { return Summary.of(values).variance() }

#: Return the population variance, dividing by `n`.
#:
#: Correct only when `values` is the whole population; see the module doc.
#:
#: ```
#: let spread = population_variance([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
#: math.round_to(spread, 12)    # 4.0
#: ```
pub fn population_variance(values: list[float]) -> float {
    return Summary.of(values).population_variance()
}

#: Return the sample standard deviation, the square root of `variance`.
#:
#: In the units of the data, unlike the variance, which is in their square.
#:
#: ```
#: math.round_to(stdev([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), 9)    # 2.138089935
#: ```
pub fn stdev(values: list[float]) -> float { return Summary.of(values).stdev() }

#: Return the population standard deviation, the root of `population_variance`.
#:
#: ```
#: math.round_to(population_stdev([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), 12)    # 2.0
#: ```
pub fn population_stdev(values: list[float]) -> float {
    return Summary.of(values).population_stdev()
}

#: Return how many sample standard deviations `value` sits from the mean.
#:
#: Raises `ValueError` for a constant sample, where every value is zero
#: deviations from the mean and the score is 0/0.
#:
#: ```
#: let sample = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
#: math.round_to(z_score(7.0, sample), 6)    # 0.935414
#: ```
pub fn z_score(value: float, values: list[float]) -> float {
    let summary = Summary.of(values)
    let deviation = summary.stdev()
    if deviation == 0.0 {
        throw ValueError(
            f"z_score is undefined for a constant sample; every value is {summary.mean()}"
        )
    }
    return (value - summary.mean()) / deviation
}

#: Return the values rescaled onto `[0, 1]` by their own range.
#:
#: Sensitive to outliers, which squeeze everything else toward a corner;
#: `standardize` is the robust alternative.
#:
#: ```
#: normalize([10.0, 20.0, 30.0])    # [0.0, 0.5, 1.0]
#: ```
pub fn normalize(values: list[float]) -> list[float] {
    let (lowest, highest) = min_max(values)
    if lowest == highest {
        throw ValueError(f"cannot normalize a constant list; every value is {lowest}")
    }
    let span = highest - lowest
    return [(value - lowest) / span for value in values]
}

#: Return the values as z-scores: mean 0, sample standard deviation 1.
#:
#: Unlike `normalize`, has no fixed output range, so it stays comparable
#: across differently sized samples.
#:
#: ```
#: standardize([1.0, 2.0, 3.0])    # [-1.0, 0.0, 1.0]
#: ```
pub fn standardize(values: list[float]) -> list[float] {
    let summary = Summary.of(values)
    let deviation = summary.stdev()
    if deviation == 0.0 {
        throw ValueError("cannot standardize a constant list; its deviation is zero")
    }
    let center = summary.mean()
    return [(value - center) / deviation for value in values]
}

#: Return the smallest and largest values, in one pass.
#:
#: ```
#: min_max([3.0, 1.0, 4.0, 1.0, 5.0])    # (1.0, 5.0)
#: ```
pub fn min_max(values: list[float]) -> tuple[float, float] {
    if values.len() == 0 { throw ValueError("min_max of an empty list") }
    var lowest = values[0]
    var highest = values[0]
    for value in values {
        lowest = min(lowest, value)
        highest = max(highest, value)
    }
    return (lowest, highest)
}

#: Return the statistical range: the largest value minus the smallest.
#:
#: Named `value_range` because `range` is a builtin.
#:
#: ```
#: value_range([3.0, 1.0, 4.0, 1.0, 5.0])    # 4.0
#: ```
pub fn value_range(values: list[float]) -> float {
    let (lowest, highest) = min_max(values)
    return highest - lowest
}

#: Return the interquartile range, the width of the middle half of the data.
#:
#: ```
#: iqr([1.0, 2.0, 3.0, 4.0, 5.0])    # 2.0
#: ```
pub fn iqr(values: list[float]) -> float {
    if values.len() == 0 { throw ValueError("iqr of an empty list") }
    let ordered = sorted(values)
    return _quantile_of_sorted(ordered, 0.75) - _quantile_of_sorted(ordered, 0.25)
}

#: Return the fences of the IQR rule, as `(low, high)`.
#:
#: ```
#: outlier_bounds([1.0, 2.0, 3.0, 4.0, 5.0])    # (-1.0, 7.0)
#: ```
pub fn outlier_bounds(values: list[float], factor: float = 1.5) -> tuple[float, float] {
    if values.len() == 0 { throw ValueError("outlier_bounds of an empty list") }
    if factor < 0.0 { throw ValueError(f"factor must be non-negative, got {factor}") }
    let ordered = sorted(values)
    let first_quartile = _quantile_of_sorted(ordered, 0.25)
    let third_quartile = _quantile_of_sorted(ordered, 0.75)
    let width = factor * (third_quartile - first_quartile)
    return (first_quartile - width, third_quartile + width)
}

#: Return the values that fall outside the IQR fences, in their original order.
#:
#: Built on quartiles rather than mean/stdev because outliers corrupt those
#: two; quartiles do not notice them. A convention, not a statistical test.
#:
#: ```
#: outliers([1.0, 2.0, 3.0, 4.0, 100.0])    # [100.0]
#: ```
pub fn outliers(values: list[float], factor: float = 1.5) -> list[float] {
    let (low, high) = outlier_bounds(values, factor)
    return [value for value in values if value < low or value > high]
}

#: Return the `q` quantile of an already sorted list, by linear interpolation.
pub fn _quantile_of_sorted(ordered: list[float], q: float) -> float {
    let count = ordered.len()
    if count == 1 { return ordered[0] }
    let position = q * (count - 1)
    let lower = int(math.floor(position))
    let fraction = position - lower
    if fraction == 0.0 { return ordered[lower] }
    return math.lerp(ordered[lower], ordered[min(lower + 1, count - 1)], fraction)
}
