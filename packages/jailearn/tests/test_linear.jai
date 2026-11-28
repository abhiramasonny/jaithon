#: `StandardScaler` and `Ridge` against scikit-learn, which is where every
#: expected value below came from — `sklearn 1.9.0` run on the same inputs.
#:
#: These are the first estimators the package has had. The trait, the pipeline
#: and the primitives had all been here since it was created and nothing had
#: ever gone through them, so what is checked here is as much the scaffolding
#: as the two estimators: that `fit` then `transform` composes, that
#: `clone_unfitted` really is unfitted, that `get_params` round-trips through
#: `set_params`, and that an unfitted estimator refuses rather than guessing.
import std.gpu as gpu
import std.math
from std.os import env_or
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaitensor import Tensor
from jailearn import Estimator, EstimatorKind, LogisticRegression, Params, Pipeline, Ridge
from jailearn import StandardScaler
from jailearn import linear_regression, make_pipeline
import jailearn as jl
from jailearn.base import matrix

fn have_gpu() -> bool { return gpu.is_available() }

fn sample() -> Tensor {
    return matrix([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0], [5.0, 6.0]])
}

fn target() -> Tensor { return Tensor([5], [3.0, 4.0, 8.0, 9.0, 13.0]) }

fn assert_close(got: list[float], expected: list[float], what: str) -> void {
    assert_eq(got.len(), expected.len(), what)
    for (index, value) in got.enumerate() { assert_near(value, expected[index], 1e-5, what) }
}

#: Ridge against the normal equations solved on the host in double
#: precision, at a width the host solve takes and one past it, with features
#: whose means sit far from their spread -- which is what centring on the
#: device, before the product, has to survive.
fn check_ridge_against_host(rows: int, width: int, offset: float) -> void {
    var values: list[float] = []
    var target: list[float] = []
    for i in 0..rows {
        var total = 0.25
        for j in 0..width {
            let wave = math.sin(0.917 * float(i * width + j) + 0.3)
            values.push(offset + wave)
            total += wave * math.cos(float(j))
        }
        target.push(total + 0.1 * math.sin(3.3 * float(i)))
    }
    let x = Tensor([rows, width], values)
    defer { x.free() }
    let y = Tensor([rows], target)
    defer { y.free() }
    let model = Ridge(2.0)
    defer { model.free() }
    model.fit(x, y)

    var centres = [0.0 for _j in 0..width]
    var middle = 0.0
    for i in 0..rows {
        for j in 0..width { centres[j] += values[i * width + j] / float(rows) }
        middle += target[i] / float(rows)
    }
    var system = [0.0 for _s in 0..width * width]
    var rhs = [0.0 for _s in 0..width]
    for i in 0..rows {
        for a in 0..width {
            let left = values[i * width + a] - centres[a]
            rhs[a] += left * (target[i] - middle)
            for b in 0..width {
                system[a * width + b] += left * (values[i * width + b] - centres[b])
            }
        }
    }
    for a in 0..width { system[a * width + a] += 2.0 }
    let want = jl.host_cholesky_solve(system, rhs, width)
    let coef = model.coef_
    if coef is not null {
        let got = coef.download()
        for j in 0..width { assert_near(got[j], want[j], 2e-3, f"{rows}x{width} coef {j}") }
    }
    var intercept = middle
    for j in 0..width { intercept -= centres[j] * want[j] }
    assert_near(
        model.intercept_,
        intercept,
        2e-3 * max(1.0, math.fabs(intercept)),
        f"{width} intercept"
    )
}

#: Two hundred rows of five features and labels -1 and 2, built by a formula
#: so scikit-learn could be run on exactly the same numbers.
fn logistic_data() -> tuple[Tensor, Tensor] {
    let rows = 200
    let width = 5
    let truth = [1.5, -2.0, 0.7, 0.0, 1.1]
    var values: list[float] = []
    var labels: list[float] = []
    for i in 0..rows {
        var score = 0.8 * math.sin(5.1 * float(i)) + 0.3
        for j in 0..width {
            let wave = math.sin(1.3 * float(i) + 0.7 * float(j))
            let value = wave + 0.5 * math.cos(0.37 * float(i) * float(j))
            values.push(value)
            score += value * truth[j]
        }
        labels.push(if score > 0.0 { 2.0 } else { -1.0 })
    }
    return (Tensor([rows, width], values), Tensor([rows], labels))
}

fn test_logistic_regression_keeps_the_contract() -> void {
    if not have_gpu() { return }
    let (x, y) = logistic_data()
    defer { x.free() }
    defer { y.free() }
    let model = LogisticRegression(C: 0.5, max_iter: 50)
    defer { model.free() }
    assert_throws(RuntimeError, || model.predict(x))
    model.fit(x, y)
    assert_eq(model.feature_count(), 5)
    let other = LogisticRegression()
    defer { other.free() }
    other.set_params(model.get_params())
    assert_near(other.C, 0.5, 1e-12, "set_params reads C")
    assert_eq(other.max_iter, 50)
    let fresh = model.clone_unfitted()
    defer { fresh.free() }
    assert_true(not fresh.is_fitted(), "a clone is unfitted")
    assert_throws(ValueError, || LogisticRegression(C: 0.0))

    let one = Tensor([200], [4.0 for _i in 0..200])
    defer { one.free() }
    assert_throws(ValueError, || model.fit(x, one))

    #: One step cannot converge, and says so.
    let short = LogisticRegression(max_iter: 1)
    defer { short.free() }
    short.fit(x, y)
    assert_true(not short.converged_, "one Newton step is not convergence")

    let piped = make_pipeline([StandardScaler(), LogisticRegression()])
    defer { piped.free() }
    piped.fit(x, y)
    assert_true(piped.score(x, y) > 0.8, "a scaled logistic regression fits its own data")
}

fn wide_logistic_data(rows: int, width: int) -> tuple[Tensor, Tensor] {
    var values: list[float] = []
    var labels: list[float] = []
    for i in 0..rows {
        var score = 0.6 * math.sin(3.7 * float(i))
        for j in 0..width {
            let value = math.sin(0.917 * float(i * width + j) + 0.3) + 0.3 * math.cos(float(j))
            values.push(value)
            score += value * math.sin(1.7 * float(j)) / math.sqrt(float(width))
        }
        labels.push(if score > 0.0 { 1.0 } else { 0.0 })
    }
    return (Tensor([rows, width], values), Tensor([rows], labels))
}
