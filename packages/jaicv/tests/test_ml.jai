#: The classical models in `jaicv.ml` and the linear algebra under them, held
#: against the definitions they replaced or against what they promise.
import std.gpu as gpu
import std.math
from std.io import Path
from std.os import env, set_env, temp_dir, unset_env, pid
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaicv.calib3d.transform import estimate_affine_2d
from jaicv.core.mat import Mat
from jaicv.core.types import CV_32FC1, Point2f
from jaicv.ml.models import d_trees_create, r_trees_create, svm_create
from jaicv.ml.models import LogisticRegression, LOGISTIC_DEVICE_VALUES
from jaicv.core.linalg import float_matmul, on_device, symmetric_eigen_of
from jaicv.core.device import PIECE_WORK, device_view, product as device_product
from jaicv.core.misc import calc_covar_matrix, mul_transposed
from jaicv.core.cluster import kmeans, PCA, SOURCE as KMEANS_SOURCE
from std.gpu import Buffer, Kernel

fn have_gpu() -> bool { return gpu.is_available() }

fn next_state(state: int) -> int {
    return state *% 6364136223846793 +% 1442695040888963 & 0xFFFFFFFFFFFF
}

fn ref_impurity(targets: list[float], indices: list[int], regression: bool) -> float {
    if indices.len() == 0 { return 0.0 }
    if regression {
        var mean = 0.0
        for index in indices { mean += targets[index] }
        mean /= float(indices.len())
        var total = 0.0
        for index in indices {
            let gap = targets[index] - mean
            total += gap * gap
        }
        return total / float(indices.len())
    }
    var labels: list[float] = []
    var counts: list[int] = []
    for index in indices {
        let value = targets[index]
        var found = false
        for slot in 0..labels.len() {
            if labels[slot] != value { continue }
            counts[slot] += 1
            found = true
            break
        }
        if not found {
            labels.push(value)
            counts.push(1)
        }
    }
    var gini = 1.0
    for count in counts {
        let share = float(count) / float(indices.len())
        gini -= share * share
    }
    return gini
}

fn ref_answer(targets: list[float], indices: list[int], regression: bool) -> float {
    if indices.len() == 0 { return 0.0 }
    if regression {
        var total = 0.0
        for index in indices { total += targets[index] }
        return total / float(indices.len())
    }
    var labels: list[float] = []
    var counts: list[int] = []
    for index in indices {
        let value = targets[index]
        var found = false
        for slot in 0..labels.len() {
            if labels[slot] != value { continue }
            counts[slot] += 1
            found = true
            break
        }
        if not found {
            labels.push(value)
            counts.push(1)
        }
    }
    var best = labels[0]
    var most = counts[0]
    for slot in 1..labels.len() {
        if counts[slot] > most or counts[slot] == most and labels[slot] < best {
            most = counts[slot]
            best = labels[slot]
        }
    }
    return best
}

fn ref_grow(
    rows: list[list[float]],
    targets: list[float],
    indices: list[int],
    depth: int,
    max_depth: int,
    regression: bool,
    nodes: list[tuple[int, float, float, int, int]]
) -> int {
    let here = nodes.len()
    let value = ref_answer(targets, indices, regression)
    nodes.push((-1, 0.0, value, -1, -1))
    if depth >= max_depth or indices.len() < 4 { return here }
    var pure = true
    for index in indices {
        if targets[index] != targets[indices[0]] { pure = false }
    }
    if pure { return here }
    var best_feature = -1
    var best_threshold = 0.0
    var best_score = ref_impurity(targets, indices, regression)
    if best_score <= 0.0 { return here }
    for feature in 0..rows[0].len() {
        var values: list[float] = []
        for index in indices { values.push(rows[index][feature]) }
        values.sort()
        for at in 1..values.len() {
            if values[at] == values[at - 1] { continue }
            let threshold = (values[at] + values[at - 1]) * 0.5
            var left: list[int] = []
            var right: list[int] = []
            for index in indices {
                if rows[index][feature] <= threshold { left.push(index) } else { right.push(index) }
            }
            if left.len() == 0 or right.len() == 0 { continue }
            let score = (float(left.len()) * ref_impurity(targets, left, regression) + float(right.len()) * ref_impurity(targets, right, regression)) /
                float(indices.len())
            if score < best_score {
                best_score = score
                best_feature = feature
                best_threshold = threshold
            }
        }
    }
    if best_feature < 0 { return here }
    var left: list[int] = []
    var right: list[int] = []
    for index in indices {
        if rows[index][best_feature] <= best_threshold {
            left.push(index)
        } else {
            right.push(index)
        }
    }
    let left_at = ref_grow(rows, targets, left, depth + 1, max_depth, regression, nodes)
    let right_at = ref_grow(rows, targets, right, depth + 1, max_depth, regression, nodes)
    nodes[here] = (best_feature, best_threshold, value, left_at, right_at)
    return here
}

#: A small dataset whose features are coarse enough to tie: some columns are
#: small integers, one is sometimes a copy of another (so two features split
#: the samples identically), and the classes are few.
fn tree_dataset(seed: int, regression: bool) -> tuple[list[list[float]], list[float]] {
    var state = seed
    state = next_state(state)
    let count = 12 + (state >> 8) % 60
    state = next_state(state)
    let width = 1 + (state >> 8) % 5
    state = next_state(state)
    let levels = 2 + (state >> 8) % 6
    var rows: list[list[float]] = []
    var targets: list[float] = []
    for _sample in 0..count {
        var row: list[float] = []
        for feature in 0..width {
            state = next_state(state)
            let raw = (state >> 8) % 1000
            if feature == 2 and width > 3 {
                row.push(row[0])
            } elif feature % 2 == 0 {
                row.push(float(raw % levels))
            } else {
                row.push(float(raw) / 37.0 - 9.0)
            }
        }
        state = next_state(state)
        let noise = (state >> 8) % 4
        if regression {
            targets.push(row[0] * 1.5 - float(noise) * 0.25 + 1000.0)
        } else {
            targets.push(float((int(row[0]) + noise) % 3))
        }
        rows.push(row)
    }
    return (rows, targets)
}

fn flat(rows: list[list[float]]) -> list[float] {
    var out: list[float] = []
    for row in rows {
        for value in row { out.push(value) }
    }
    return out
}

fn ref_eigen(source: list[float], n: int) -> tuple[list[float], list[float]] {
    var m: list[float] = []
    var v: list[float] = []
    for index in 0..n * n {
        m.push(source[index])
        v.push(if index % n == index // n { 1.0 } else { 0.0 })
    }
    for _turn in 0..max(100, 12 * n * (n - 1) // 2) {
        if n < 2 { break }
        var largest = 0.0
        var p = 0
        var q = 1
        for row in 0..n {
            for column in row + 1..n {
                let size = math.fabs(m[row * n + column])
                if size > largest {
                    largest = size
                    p = row
                    q = column
                }
            }
        }
        if largest < 1e-14 { break }
        let theta = 0.5 * math.atan2(2.0 * m[p * n + q], m[p * n + p] - m[q * n + q])
        let c = math.cos(theta)
        let s = math.sin(theta)
        for k in 0..n {
            let mkp = m[k * n + p]
            let mkq = m[k * n + q]
            m[k * n + p] = c * mkp + s * mkq
            m[k * n + q] = -s * mkp + c * mkq
        }
        for k in 0..n {
            let mpk = m[p * n + k]
            let mqk = m[q * n + k]
            m[p * n + k] = c * mpk + s * mqk
            m[q * n + k] = -s * mpk + c * mqk
        }
        for k in 0..n {
            let vkp = v[k * n + p]
            let vkq = v[k * n + q]
            v[k * n + p] = c * vkp + s * vkq
            v[k * n + q] = -s * vkp + c * vkq
        }
    }
    var order: list[int] = []
    for index in 0..n {
        var at = order.len()
        while at > 0 and m[index * n + index] > m[order[at - 1] * n + order[at - 1]] { at -= 1 }
        order.insert(at, index)
    }
    var values: list[float] = []
    var vectors: list[float] = []
    for index in order {
        values.push(m[index * n + index])
        for row in 0..n { vectors.push(v[row * n + index]) }
    }
    return (values, vectors)
}

#: A symmetric matrix; `coarse` ones are small integers, so equal entries --
#: and so ties for the pivot -- are everywhere.
fn symmetric(n: int, seed: int, coarse: bool) -> list[float] {
    var state = seed
    var out: list[float] = []
    for _index in 0..n * n { out.push(0.0) }
    for row in 0..n {
        for column in row..n {
            state = next_state(state)
            let raw = (state >> 8) % 2001
            let value = if coarse { float(raw % 5) - 2.0 } else { float(raw) / 1000.0 - 1.0 }
            out[row * n + column] = value
            out[column * n + row] = value
        }
    }
    return out
}

#: Two interleaved classes no line separates: the sign of `x * y`, with the
#: labels given as 3 and 7 so nothing leans on them being 0 and 1.
fn checkerboard(count: int, seed: int) -> tuple[Mat, Mat, list[float]] {
    var state = seed
    var features: list[float] = []
    var labels: list[float] = []
    for _sample in 0..count {
        state = next_state(state)
        let x = float((state >> 8) % 4001) / 1000.0 - 2.0
        state = next_state(state)
        let y = float((state >> 8) % 4001) / 1000.0 - 2.0
        features.push(x)
        features.push(y)
        labels.push(if x * y > 0.0 { 7.0 } else { 3.0 })
    }
    return (
        Mat.from_list(count, 2, CV_32FC1, features),
        Mat.from_list(count, 1, CV_32FC1, labels),
        labels
    )
}

fn noise(count: int, seed: int, spread: float, shift: float) -> list[float] {
    var state = seed
    var out: list[float] = []
    for _index in 0..count {
        state = next_state(state)
        out.push((float((state >> 8) % 20001) / 10000.0 - 1.0) * spread + shift)
    }
    return out
}

fn host_product(
    a: list[float],
    b: list[float],
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool
) -> list[float] {
    var out: list[float] = []
    for r in 0..rows {
        for c in 0..columns {
            var total = 0.0
            for k in 0..inner {
                let left = if trans_a { a[k * rows + r] } else { a[r * inner + k] }
                let right = if trans_b { b[c * inner + k] } else { b[k * columns + c] }
                total += left * right
            }
            out.push(total)
        }
    }
    return out
}

fn check_piecewise(rows: int, inner: int, columns: int, trans_a: bool, trans_b: bool) -> void {
    let a_values = noise(rows * inner, rows + 3, 1.0, 0.25)
    let b_values = noise(inner * columns, columns + 5, 1.0, -0.5)
    let a = if trans_a {
        Mat.from_list(inner, rows, CV_32FC1, a_values)
    } else {
        Mat.from_list(rows, inner, CV_32FC1, a_values)
    }
    let b = if trans_b {
        Mat.from_list(columns, inner, CV_32FC1, b_values)
    } else {
        Mat.from_list(inner, columns, CV_32FC1, b_values)
    }
    let want = host_product(a.to_list(), b.to_list(), rows, inner, columns, trans_a, trans_b)
    let left = device_view(a)
    let right = device_view(b)
    if left is null or right is null { throw AssertionError("a plain Mat has a device view") }
    let found = device_product(left, right, trans_a: trans_a, trans_b: trans_b)
    left.free()
    right.free()
    assert_eq(found.shape, [rows, columns])
    let got = found.download()
    found.free()
    var worst = 0.0
    for index in 0..rows * columns {
        worst = max(worst, math.fabs(got[index] - want[index]) / (1.0 + math.fabs(want[index])))
    }
    assert_true(
        worst < 1e-4,
        f"{rows}x{inner}x{columns} ta={trans_a} tb={trans_b} is {worst} from the host sum"
    )
}

#: The tuner times every candidate the first time it sees a shape, and a
#: principal component analysis brings a new shape with every sample count: a
#: first fit of 77,777 samples took 9.3 s. Tuning writes the plan cache, so a
#: fresh cache file that is still absent afterwards says nothing was tuned.
fn test_a_first_pca_of_a_new_size_is_never_tuned() -> void {
    if not have_gpu() { return }
    let (rows, width) = (3217, 41)
    assert_true(rows * width * width >= 4194304, "the scatter is meant to be big enough to tune")
    let path = Path(temp_dir()).join(f"jaicv-untuned-{pid()}.tsv")
    if path.exists() { path.remove() }
    let previous = env("JAITENSOR_GEMM_CACHE")
    set_env("JAITENSOR_GEMM_CACHE", path.to_str())
    let samples = Mat.from_list(rows, width, CV_32FC1, noise(rows * width, 41, 1.0, 3.0))
    let analysis = PCA(samples, 0)
    let projected = analysis.project(samples)
    let restored = analysis.back_project(projected)
    let (covariance, _mean) = calc_covar_matrix(samples)
    let gram = mul_transposed(samples, true)
    let seen = restored.to_list()[0] + covariance.to_list()[0] + gram.to_list()[0]
    if previous is not null {
        set_env("JAITENSOR_GEMM_CACHE", previous)
    } else {
        unset_env("JAITENSOR_GEMM_CACHE")
    }
    let tuned = path.exists()
    if tuned { path.remove() }
    assert_true(seen == seen, "the products came back")
    assert_true(not tuned, "a product was tuned on its first use")
}

#: `m x = r` for a three by three `m`, by elimination with partial pivoting.
fn solve_three(m: list[float], r: list[float]) -> list[float] {
    var a = [value for value in m]
    var b = [value for value in r]
    for column in 0..3 {
        var pivot = column
        for row in column + 1..3 {
            if math.fabs(a[row * 3 + column]) > math.fabs(a[pivot * 3 + column]) { pivot = row }
        }
        for k in 0..3 {
            let held = a[column * 3 + k]
            a[column * 3 + k] = a[pivot * 3 + k]
            a[pivot * 3 + k] = held
        }
        let held = b[column]
        b[column] = b[pivot]
        b[pivot] = held
        for row in column + 1..3 {
            let factor = a[row * 3 + column] / a[column * 3 + column]
            for k in column..3 { a[row * 3 + k] -= factor * a[column * 3 + k] }
            b[row] -= factor * b[column]
        }
    }
    var x: list[float] = [0.0, 0.0, 0.0]
    for step in 0..3 {
        let row = 2 - step
        var total = b[row]
        for k in row + 1..3 { total -= a[row * 3 + k] * x[k] }
        x[row] = total / a[row * 3 + row]
    }
    return x
}

fn check_logistic_against_the_host(regularisation: float) -> void {
    if not have_gpu() { return }
    let (count, width) = (3000, 21)
    assert_true(
        count * (width + 1) >= LOGISTIC_DEVICE_VALUES,
        "this set is meant to reach the device"
    )
    let features = noise(count * width, 31, 2.0, 0.5)
    var labels: list[float] = []
    for r in 0..count {
        var score = 0.3
        for c in 0..width {
            score += features[r * width + c] * (if c % 3 == 0 { 1.0 } else { -0.4 })
        }
        labels.push(if score > 0.0 { 4.0 } else { -1.0 })
    }
    let samples = Mat.from_list(count, width, CV_32FC1, features)
    let responses = Mat.from_list(count, 1, CV_32FC1, labels)
    let model = LogisticRegression()
    model.iterations = 60
    model.regularisation = regularisation
    model.train(samples, responses)
    let got = model.get_learnt_thetas().to_list()

    #: The same descent, with the gradient summed on the host in double.
    let seen = samples.to_list()
    var weights: list[float] = []
    for _index in 0..width + 1 { weights.push(0.0) }
    for _step in 0..60 {
        var gradient: list[float] = []
        for _index in 0..width + 1 { gradient.push(0.0) }
        for r in 0..count {
            var total = weights[width]
            for c in 0..width { total += weights[c] * seen[r * width + c] }
            let error = 1.0 / (1.0 + math.exp(-total)) - (if labels[r] == 4.0 { 1.0 } else { 0.0 })
            gradient[width] += error
            for c in 0..width { gradient[c] += error * seen[r * width + c] }
        }
        let scale = model.learning_rate / float(count)
        for c in 0..width {
            weights[c] -= scale * (gradient[c] + model.regularisation * weights[c])
        }
        weights[width] -= scale * gradient[width]
    }
    assert_near(got[0], weights[width], 1e-4)
    for c in 0..width { assert_near(got[c + 1], weights[c], 1e-4) }

    let predicted = model.predict(samples).to_list()
    var right = 0
    for r in 0..count {
        if predicted[r] == labels[r] { right += 1 }
    }
    assert_true(
        right > count * 9 // 10,
        f"only {right} of {count} training samples classified correctly"
    )
}
