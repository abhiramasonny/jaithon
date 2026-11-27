import std.math

#: The natural logarithm of the square root of pi, which is `lgamma(0.5)`.
const LN_SQRT_PI: float = 0.5723649429247001

#: The iteration cap for the incomplete gamma series and continued fraction.
const GAMMA_MAX_ITERATIONS: int = 300

#: The relative convergence target for those two loops, near the float limit.
const GAMMA_TOLERANCE: float = 1e-15

#: A number small enough to stand in for zero in the Lentz recurrence.
const TINY: float = 1e-300

#: Return the density of the normal distribution at `x`.
#:
#: A density, not a probability: it can exceed 1.0 for a narrow distribution;
#: use `normal_cdf` for an actual probability.
#:
#: ```
#: math.round_to(normal_pdf(0.0), 6)    # 0.398942
#: ```
pub fn normal_pdf(x: float, mean_value: float = 0.0, standard_deviation: float = 1.0) -> float {
    if standard_deviation <= 0.0 {
        throw ValueError(f"standard deviation must be positive, got {standard_deviation}")
    }
    let z = (x - mean_value) / standard_deviation
    return math.exp(-0.5 * z * z) / (standard_deviation * math.sqrt(math.TAU))
}

#: Return the probability that a normal variable falls at or below `x`.
#:
#: Written with `erfc` rather than `1 + erf`, which cancels to nothing
#: significant deep in the left tail; `erfc` delivers the small probability directly.
#:
#: ```
#: normal_cdf(0.0)                        # 0.5
#: math.round_to(normal_cdf(1.96), 4)     # 0.975
#: ```
pub fn normal_cdf(x: float, mean_value: float = 0.0, standard_deviation: float = 1.0) -> float {
    if standard_deviation <= 0.0 {
        throw ValueError(f"standard deviation must be positive, got {standard_deviation}")
    }
    let z = (x - mean_value) / standard_deviation
    return 0.5 * erfc(-z / math.SQRT_2)
}

#: Return the error function of `x`.
#:
#: Evaluated via the incomplete gamma function: a power series below the
#: crossover, a continued fraction above it, each used only where it converges
#: quickly, giving about fifteen correct digits across the range.
#:
#: ```
#: erf(0.0)                                 # 0.0
#: math.round_to(erf(1.0), 9)               # 0.842700793
#: ```
pub fn erf(x: float) -> float {
    if x == 0.0 { return 0.0 }
    if x < 0.0 { return -erf(-x) }
    let squared = x * x
    if squared < 1.5 { return _incomplete_gamma_series(squared) }
    return 1.0 - _incomplete_gamma_fraction(squared)
}

#: Return `1 - erf(x)`, without the cancellation that subtraction would cause.
#:
#: Past `x` ~ 2, `erf(x)` is within an ulp of 1.0, so `1.0 - erf(x)` loses
#: every significant digit; this stays accurate out to `erfc(26)` (~1e-296).
#:
#: ```
#: erfc(0.0)                                # 1.0
#: math.round_to(erfc(2.0), 9)              # 0.004677735
#: ```
pub fn erfc(x: float) -> float {
    if x == 0.0 { return 1.0 }
    if x < 0.0 { return 2.0 - erfc(-x) }
    let squared = x * x
    if squared < 1.5 { return 1.0 - _incomplete_gamma_series(squared) }
    return _incomplete_gamma_fraction(squared)
}

#: Return the probability of exactly `successes` in `trials` independent tries.
#:
#: Computed in log space — the binomial coefficient alone overflows a float
#: past a few hundred trials, long before the probabilities bring it back down.
#:
#: ```
#: math.round_to(binomial_pmf(2, 4, 0.5), 9)        # 0.375
#: math.round_to(binomial_pmf(50, 100, 0.5), 6)     # 0.079589
#: ```
pub fn binomial_pmf(successes: int, trials: int, probability: float) -> float {
    if trials < 0 { throw ValueError(f"trials must be non-negative, got {trials}") }
    if successes < 0 or successes > trials {
        throw ValueError(f"successes must be in 0..={trials}, got {successes}")
    }
    if probability < 0.0 or probability > 1.0 {
        throw ValueError(f"probability must be in [0, 1], got {probability}")
    }
    if probability == 0.0 {
        if successes == 0 { return 1.0 }
        return 0.0
    }
    if probability == 1.0 {
        if successes == trials { return 1.0 }
        return 0.0
    }
    let log_probability = _log_binomial(trials, successes) +
        successes * math.ln(probability) +
        (trials - successes) * math.ln(1.0 - probability)
    return math.exp(log_probability)
}

#: Return the probability of exactly `occurrences` events in one interval.
#:
#: Computed in log space for the same reason as `binomial_pmf`; the log
#: factorial costs O(occurrences).
#:
#: ```
#: math.approx_eq(poisson_pmf(0, 1.0), math.exp(-1.0))    # true
#: math.round_to(poisson_pmf(3, 2.0), 9)                  # 0.180447044
#: ```
pub fn poisson_pmf(occurrences: int, rate: float) -> float {
    if occurrences < 0 {
        throw ValueError(f"occurrences must be non-negative, got {occurrences}")
    }
    if rate < 0.0 { throw ValueError(f"rate must be non-negative, got {rate}") }
    if rate == 0.0 {
        if occurrences == 0 { return 1.0 }
        return 0.0
    }
    let log_probability = -rate + occurrences * math.ln(rate) - _log_factorial(occurrences)
    return math.exp(log_probability)
}

#: Return `P(1/2, x)`, the regularised lower incomplete gamma, by its series.
#:
#: Every term is positive, so there's nothing to cancel; converges quickly
#: below `x ~ a + 1`, slowly above it, where `_incomplete_gamma_fraction` takes over.
fn _incomplete_gamma_series(x: float) -> float {
    var term = 2.0
    var total = term
    var denominator = 0.5
    for _step in 0..GAMMA_MAX_ITERATIONS {
        denominator += 1.0
        term *= x / denominator
        total += term
        if math.fabs(term) < math.fabs(total) * GAMMA_TOLERANCE { break }
    }
    return total * math.exp(-x + 0.5 * math.ln(x) - LN_SQRT_PI)
}

#: Return `Q(1/2, x)`, the regularised upper incomplete gamma, by its
#: continued fraction.
#:
#: Uses the modified Lentz recurrence, which builds the fraction from the
#: front with no need to guess its depth; `TINY` stands in for a zero denominator.
fn _incomplete_gamma_fraction(x: float) -> float {
    var b = x + 0.5
    var c = 1.0 / TINY
    var d = 1.0 / b
    var h = d
    for step in 1..=GAMMA_MAX_ITERATIONS {
        let numerator = -step * (step - 0.5)
        b += 2.0
        d = numerator * d + b
        if math.fabs(d) < TINY { d = TINY }
        c = b + numerator / c
        if math.fabs(c) < TINY { c = TINY }
        d = 1.0 / d
        let ratio = d * c
        h *= ratio
        if math.fabs(ratio - 1.0) < GAMMA_TOLERANCE { break }
    }
    return h * math.exp(-x + 0.5 * math.ln(x) - LN_SQRT_PI)
}

#: Return the natural logarithm of the binomial coefficient `C(n, k)`.
#:
#: Accumulated as a sum of logarithms of the multiplicative form, so nothing
#: overflows and the smaller of `k` and `n - k` bounds the work.
fn _log_binomial(n: int, k: int) -> float {
    let smaller = min(k, n - k)
    var total = 0.0
    for step in 1..=smaller {
        total += math.ln(float(n - smaller + step)) - math.ln(float(step))
    }
    return total
}

#: Return the natural logarithm of `n` factorial, in O(n).
fn _log_factorial(n: int) -> float {
    var total = 0.0
    for step in 2..=n { total += math.ln(float(step)) }
    return total
}
