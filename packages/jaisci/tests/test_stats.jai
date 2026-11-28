#: `jaisci.stats` against scipy, which is where every expected value came from.
#:
#: These are the tightest comparisons in the package -- 1e-12 relative on the
#: statistics, 1e-9 relative on the p-values -- and deliberately so. A t
#: statistic is closed-form arithmetic and a p-value is one incomplete beta, so
#: a faithful implementation agrees with scipy to the last few digits. A loose
#: tolerance here would pass a pooled test where Welch's was asked for, or an
#: excess kurtosis where the raw fourth moment was meant.
import std.math
from std.test import assert_eq, assert_near, assert_true, assert_throws
from jaisci.stats import linregress, pearsonr, spearmanr, ttest_1samp, ttest_ind
from jaisci.stats import ttest_rel, normal, Normal, t_cdf, t_sf, describe
from jaisci.stats import betainc, lgamma

let X = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
let Y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1]
let A = [5.1, 4.9, 6.2, 5.7, 5.5, 4.8, 6.0]
let B = [6.3, 6.9, 7.1, 6.4, 6.8, 7.4, 6.6]

fn assert_rel(got: float, wanted: float, rel: float, what: str) -> void {
    let scale = if math.fabs(wanted) > 1.0 { math.fabs(wanted) } else { 1.0 }
    assert_near(got, wanted, rel * scale, what)
}

#: Every t test, against scipy:
#:   ttest_1samp(a, 5.0)              ->  2.222365125808889,  0.06797629903632725
#:   ttest_ind(a, b)                  -> -5.2538739506540955, 0.0002031038769781365
#:   ttest_ind(a, b, equal_var=False) -> -5.2538739506540955, 0.0002823772184857872
#:   ttest_rel(a, b)                  -> -4.817510547077043,  0.002947550042532847
#:
#: The pooled and Welch statistics are IDENTICAL here (equal sample sizes) and
#: the p-values differ, which is exactly the case that catches a Welch
#: implementation that forgot to change the degrees of freedom.
fn test_every_t_test_matches_scipy() -> void {
    let (t1, p1) = ttest_1samp(A, 5.0)
    assert_rel(t1, 2.222365125808889, 1e-12, "one-sample t")
    assert_rel(p1, 0.06797629903632725, 1e-11, "one-sample p")

    let (ti, pi) = ttest_ind(A, B)
    assert_rel(ti, -5.2538739506540955, 1e-12, "pooled t")
    assert_rel(pi, 0.0002031038769781365, 1e-11, "pooled p")

    let (tw, pw) = ttest_ind(A, B, equal_var: false)
    assert_rel(tw, -5.2538739506540955, 1e-12, "Welch t")
    assert_rel(pw, 0.0002823772184857872, 1e-11, "Welch p")
    assert_true(pw > pi, "Welch is the more cautious of the two")

    let (tr, pr) = ttest_rel(A, B)
    assert_rel(tr, -4.817510547077043, 1e-12, "paired t")
    assert_rel(pr, 0.002947550042532847, 1e-11, "paired p")
}
