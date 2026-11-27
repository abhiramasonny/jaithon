import std.math
from std.math import mean
from std.core import Printable
from std.algo.sort import sort_by_key

#: A fitted straight line, with the fraction of variance it explains.
pub class LinearFit: Printable {
    #: The change in y per unit of x.
    pub let slope: float

    #: The value of the line at `x == 0`.
    pub let intercept: float

    #: The coefficient of determination, in `[0, 1]`.
    pub let r_squared: float

    #: Create the fit `y = intercept + slope * x`.
    pub fn init(self, slope: float, intercept: float, r_squared: float) {
        self.slope = slope
        self.intercept = intercept
        self.r_squared = r_squared
    }

    #: Return the value the line predicts at `x`.
    pub fn predict(self, x: float) -> float { return self.intercept + self.slope * x }

    #: Return the fit rendered as `LinearFit(slope=..., intercept=..., r2=...)`.
    pub fn to_str(self) -> str {
        return f"LinearFit(slope={self.slope}, intercept={self.intercept}, " +
            f"r2={self.r_squared})"
    }

    fn __str__(self) -> str { return self.to_str() }
}

#: Return the sample covariance of two paired series, dividing by `n - 1`.
#:
#: Deviations are taken from the means before multiplying (the two-pass form)
#: to avoid the cancellation that `sum(x*y) - sum(x)*sum(y)/n` suffers from.
#:
#: ```
#: covariance([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])    # 2.0
#: ```
pub fn covariance(xs: list[float], ys: list[float]) -> float {
    _require_paired(xs, ys, "covariance")
    if xs.len() < 2 {
        throw ValueError(f"covariance needs at least 2 points, got {xs.len()}")
    }
    let mean_x = mean(xs)
    let mean_y = mean(ys)
    var total = 0.0
    for (index, x) in xs.enumerate() {
        total += (x - mean_x) * (ys[index] - mean_y)
    }
    return total / (xs.len() - 1)
}

#: Return the Pearson correlation of two paired series, in `[-1, 1]`.
#:
#: Measures *linear* association only — points on a parabola through the
#: origin correlate at zero despite being perfectly determined by x.
#:
#: Raises `ValueError` when either series is constant, where the correlation
#: is undefined rather than zero.
#:
#: ```
#: correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])     # 1.0
#: correlation([1.0, 2.0, 3.0], [6.0, 4.0, 2.0])     # -1.0
#: ```
pub fn correlation(xs: list[float], ys: list[float]) -> float {
    _require_paired(xs, ys, "correlation")
    if xs.len() < 2 {
        throw ValueError(f"correlation needs at least 2 points, got {xs.len()}")
    }
    let mean_x = mean(xs)
    let mean_y = mean(ys)
    var sxx = 0.0
    var syy = 0.0
    var sxy = 0.0
    for (index, x) in xs.enumerate() {
        let dx = x - mean_x
        let dy = ys[index] - mean_y
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    }
    if sxx == 0.0 or syy == 0.0 {
        throw ValueError("correlation is undefined when either series is constant")
    }
    return math.clamp(sxy / math.sqrt(sxx * syy), -1.0, 1.0)
}

#: Return the Spearman rank correlation of two paired series, in `[-1, 1]`.
#:
#: Tied values share the average of the ranks they span, the standard
#: correction.
#:
#: ```
#: spearman([1.0, 2.0, 3.0, 4.0], [1.0, 4.0, 9.0, 16.0])    # 1.0
#: ```
pub fn spearman(xs: list[float], ys: list[float]) -> float {
    _require_paired(xs, ys, "spearman")
    return correlation(_ranks(xs), _ranks(ys))
}

#: Fit `y = intercept + slope * x` by least squares.
#:
#: Sums are accumulated from deviations about the means, not raw values, which
#: keeps the slope accurate far from the origin — the textbook
#: `n*sum(xy) - sum(x)*sum(y)` form loses most of its digits there.
#:
#: A high `r_squared` is not evidence the model is right; it says the line
#: fits these points, not that the relationship is linear or causal.
#:
#: A constant y series fits with slope zero and `r_squared` 1.0, since the
#: line reproduces the data exactly.
#:
#: ```
#: let fit = linear_regression([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
#: fit.slope         # 2.0
#: fit.intercept     # 0.0
#: fit.r_squared     # 1.0
#: fit.predict(4.0)  # 8.0
#: ```
pub fn linear_regression(xs: list[float], ys: list[float]) -> LinearFit {
    _require_paired(xs, ys, "linear_regression")
    if xs.len() < 2 {
        throw ValueError(f"linear_regression needs at least 2 points, got {xs.len()}")
    }
    let mean_x = mean(xs)
    let mean_y = mean(ys)
    var sxx = 0.0
    var sxy = 0.0
    var syy = 0.0
    for (index, x) in xs.enumerate() {
        let dx = x - mean_x
        let dy = ys[index] - mean_y
        sxx += dx * dx
        sxy += dx * dy
        syy += dy * dy
    }
    if sxx == 0.0 {
        throw ValueError(f"linear_regression needs two distinct x values; every x is {mean_x}")
    }
    let slope = sxy / sxx
    var r_squared = 1.0
    if syy > 0.0 {
        r_squared = 1.0 - max(syy - slope * sxy, 0.0) / syy
    }
    return LinearFit(slope, mean_y - slope * mean_x, r_squared)
}

#: Fit a polynomial of degree `degree` by least squares.
#:
#: Coefficients are ascending, so `[c0, c1, c2]` means `c0 + c1*x + c2*x*x`;
#: feed the result to `polynomial_value`.
#:
#: Two real hazards: the normal equations square the condition number of an
#: already badly-conditioned Vandermonde matrix, so past degree five or so (or
#: with x values far from zero and clustered) the coefficients can have few
#: correct digits despite a small residual — centre and scale x first, or use
#: QR/orthogonal polynomials instead. And a high-degree fit through few points
#: interpolates noise rather than signal.
#:
#: ```
#: let coefficients = polynomial_regression([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], 2)
#: coefficients.len()                          # 3
#: math.round_to(coefficients[2], 9)           # 1.0
#: ```
pub fn polynomial_regression(xs: list[float], ys: list[float], degree: int) -> list[float] {
    _require_paired(xs, ys, "polynomial_regression")
    if degree < 0 { throw ValueError(f"degree must be non-negative, got {degree}") }
    let size = degree + 1
    if xs.len() < size {
        throw ValueError(f"a degree {degree} fit needs at least {size} points, got {xs.len()}")
    }
    let power_sums = [0.0 for _ in 0..=2 * degree]
    let targets = [0.0 for _ in 0..size]
    for (index, x) in xs.enumerate() {
        var power = 1.0
        for exponent in 0..=2 * degree {
            power_sums[exponent] += power
            if exponent < size { targets[exponent] += ys[index] * power }
            power *= x
        }
    }
    let matrix = [[power_sums[row + column] for column in 0..size] for row in 0..size]
    return _solve_linear_system(matrix, targets)
}

#: Evaluate a polynomial given by ascending coefficients at `x`.
#:
#: Horner's method: fewer multiplications than summing `c[k] * x**k` directly,
#: and the more accurate order to sum them in.
#:
#: ```
#: polynomial_value([1.0, 0.0, 2.0], 3.0)    # 19.0
#: ```
pub fn polynomial_value(coefficients: list[float], x: float) -> float {
    if coefficients.len() == 0 {
        throw ValueError("a polynomial needs at least one coefficient")
    }
    var total = coefficients[coefficients.len() - 1]
    var index = coefficients.len() - 2
    while index >= 0 {
        total = total * x + coefficients[index]
        index -= 1
    }
    return total
}

# --- Private helpers ---------------------------------------------------------
fn _require_paired(xs: list[float], ys: list[float], function_name: str) -> void {
    if xs.len() != ys.len() {
        throw ValueError(f"{function_name} needs equal lengths, got {xs.len()} and {ys.len()}")
    }
    if xs.len() == 0 { throw ValueError(f"{function_name} of empty lists is undefined") }
}

#: Return the rank of each value, ties sharing the average of their ranks.
fn _ranks(values: list[float]) -> list[float] {
    let count = values.len()
    let order = sort_by_key([index for index in 0..count], |index| values[index])
    let ranks = [0.0 for _ in 0..count]
    var position = 0
    while position < count {
        var last = position
        while last + 1 < count and values[order[last + 1]] == values[order[position]] {
            last += 1
        }
        let shared = (position + last) / 2.0 + 1.0
        for tied in position..=last { ranks[order[tied]] = shared }
        position = last + 1
    }
    return ranks
}

#: Solve `matrix * solution = rhs` by Gaussian elimination with partial pivoting.
#:
#: Partial pivoting keeps the multipliers below one, so a small pivot can't
#: amplify the rounding of every row beneath it.
fn _solve_linear_system(matrix: list[list[float]], rhs: list[float]) -> list[float] {
    let size = rhs.len()
    let rows = [[matrix[row][column] for column in 0..size] for row in 0..size]
    let right = [rhs[index] for index in 0..size]
    var scale = 0.0
    for row in 0..size {
        for column in 0..size { scale = max(scale, math.fabs(rows[row][column])) }
    }
    if scale == 0.0 { throw ValueError("the system is singular; its matrix is all zeros") }
    for column in 0..size {
        var pivot = column
        for row in column + 1..size {
            if math.fabs(rows[row][column]) > math.fabs(rows[pivot][column]) { pivot = row }
        }
        if math.fabs(rows[pivot][column]) <= scale * 1e-14 {
            throw ValueError("the normal equations are singular; the x values repeat")
        }
        let held_row = rows[column]
        rows[column] = rows[pivot]
        rows[pivot] = held_row
        let held_value = right[column]
        right[column] = right[pivot]
        right[pivot] = held_value
        for row in column + 1..size {
            let factor = rows[row][column] / rows[column][column]
            if factor != 0.0 {
                for k in column..size { rows[row][k] -= factor * rows[column][k] }
                right[row] -= factor * right[column]
            }
        }
    }
    let solution = [0.0 for _ in 0..size]
    var row = size - 1
    while row >= 0 {
        var total = right[row]
        for column in row + 1..size { total -= rows[row][column] * solution[column] }
        solution[row] = total / rows[row][row]
        row -= 1
    }
    return solution
}
