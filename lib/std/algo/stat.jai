#: Descriptive statistics, correlation, regression, and the four distributions
#: that come up often enough to belong in the standard library.
#:
#: `variance`/`stdev` are the **sample** estimators (divide by `n - 1`); the
#: `population_*` forms divide by `n` and are correct only when the list *is*
#: the whole population — picking the wrong one is the most common statistical
#: bug in a program. A NaN anywhere in the input makes every result NaN.
from std.math import mean
from std.algo.stat.describe import Summary, iqr, median, min_max, mode, multimode, normalize
from std.algo.stat.describe import outlier_bounds, outliers, population_stdev
from std.algo.stat.describe import population_variance, quantile, standardize, stdev
from std.algo.stat.describe import value_range, variance, z_score
from std.algo.stat.distribution import binomial_pmf, erf, erfc, normal_cdf, normal_pdf
from std.algo.stat.distribution import poisson_pmf
from std.algo.stat.relation import LinearFit, correlation, covariance, linear_regression
from std.algo.stat.relation import polynomial_regression, polynomial_value, spearman
from std.algo.stat.series import cumulative_distribution, exponential_moving_average
from std.algo.stat.series import freedman_diaconis_bins, histogram, moving_average

#: `mean` is `std.math.mean`, re-exported: the compensated summation it needs
#: belongs beside the other floating-point primitives, and a statistics module
#: without a `mean` would be absurd.
export { mean }
export { Summary, iqr, median, min_max, mode, multimode, normalize, outlier_bounds, outliers }
export { population_stdev, population_variance, quantile, standardize, stdev, value_range }
export { variance, z_score }
export { binomial_pmf, erf, erfc, normal_cdf, normal_pdf, poisson_pmf }
export { LinearFit, correlation, covariance, linear_regression, polynomial_regression }
export { polynomial_value, spearman }
export { cumulative_distribution, exponential_moving_average, freedman_diaconis_bins }
export { histogram, moving_average }
