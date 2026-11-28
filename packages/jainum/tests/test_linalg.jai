#: Tests for jainum's linalg: the factorizations, the solvers and the norms.
#:
#: Nothing here compares against a number copied out of a previous run. A
#: factorization is checked by multiplying it back out, a solve by applying
#: the matrix to its answer, a spectrum by building the matrix from a spectrum
#: that was chosen first. The one piece of arithmetic the tests trust is
#: `product` below, which is written here rather than imported so that a
#: round-trip is not the module agreeing with itself.
#:
#: Everything that allocates returns early without a GPU, as jaicv's suite
#: does.
import std.gpu as gpu
import std.math
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jainum.array import FLOAT32, NDArray, sl
from jainum.linalg import BLOCKED_FROM, BLOCKED_PANEL, blocked_panel
from jainum.linalg import cholesky, cond, det, eig, eigh, eigvals, eigvalsh
from jainum.linalg import inv, lstsq, lu_factor, lu_solve, matrix_rank, norm
from jainum.linalg import pinv, qr, slogdet, solve, svd, svdvals, triangular_solve
from jainum.linalg.eigen import _jacobi_eigh, _tridiagonal_eigh

fn have_gpu() -> bool { return gpu.is_available() }

#: The matrix product, computed here and not by the package: every round-trip
#: below is only as independent as this function is.
fn product(a: list[float], m: int, k: int, b: list[float], n: int) -> list[float] {
    var out = [0.0 for _slot in 0..m * n]
    for row in 0..m {
        for step in 0..k {
            let factor = a[row * k + step]
            if factor == 0.0 { continue }
            for column in 0..n { out[row * n + column] += factor * b[step * n + column] }
        }
    }
    return out
}

fn transposed(a: list[float], rows: int, cols: int) -> list[float] {
    var out = [0.0 for _slot in 0..rows * cols]
    for row in 0..rows {
        for column in 0..cols { out[column * rows + row] = a[row * cols + column] }
    }
    return out
}

#: A deterministic spread over `(-1, 1)`, so a failure repeats exactly.
fn spread(count: int, seed: int) -> list[float] {
    var out: list[float] = []
    var state = seed * 2 + 1
    for _index in 0..count {
        state = (state * 1103515245 + 12345) % 2147483648
        out.push(float(state) / 1073741824.0 - 1.0)
    }
    return out
}

fn from_host(values: list[float], shape: list[int]) -> NDArray {
    let out = NDArray(shape, FLOAT32)
    out.upload(values)
    return out
}

fn assert_close(
    actual: list[float],
    expected: list[float],
    tolerance: float,
    message: str
) -> void {
    assert_eq(actual.len(), expected.len(), message)
    for index in 0..actual.len() {
        assert_near(actual[index], expected[index], tolerance, message)
    }
}

fn assert_identity(values: list[float], n: int, tolerance: float, message: str) -> void {
    for row in 0..n {
        for column in 0..n {
            let wanted = if row == column { 1.0 } else { 0.0 }
            assert_near(values[row * n + column], wanted, tolerance, message)
        }
    }
}

#: An orthogonal matrix from plane rotations, so a test can build a matrix
#: whose spectrum it already knows and whose inverse is its transpose.
fn rotation(n: int, seed: int) -> list[float] {
    var q = [0.0 for _slot in 0..n * n]
    for index in 0..n { q[index * n + index] = 1.0 }
    let angles = spread(n, seed)
    for p in 0..n - 1 {
        let c = math.cos(angles[p] * 3.0)
        let s = math.sin(angles[p] * 3.0)
        for row in 0..n {
            let x = q[row * n + p]
            let y = q[row * n + p + 1]
            q[row * n + p] = c * x + s * y
            q[row * n + p + 1] = c * y - s * x
        }
    }
    return q
}

#: `q diag(values) q^T`, which has `values` for its eigenvalues by
#: construction.
fn conjugated(q: list[float], middle: list[float], n: int) -> list[float] {
    let right = product(middle, n, n, transposed(q, n, n), n)
    return product(q, n, n, right, n)
}

fn diagonal_matrix(values: list[float]) -> list[float] {
    let n = values.len()
    var out = [0.0 for _slot in 0..n * n]
    for index in 0..n { out[index * n + index] = values[index] }
    return out
}

#: A matrix at least twice as tall as it is wide is factored `A = QR` first
#: and its `R` taken apart instead. Everything the full bidiagonalization
#: promised has to survive that: the matrix rebuilt, orthonormal columns, the
#: values descending, a rank deficiency found, and a least squares residual
#: orthogonal to the design.
fn test_a_tall_matrix_loses_nothing_to_the_qr_first() -> void {
    if not have_gpu() { return }
    let m = 57
    let n = 6
    var values = spread(m * n, 211)
    let a = from_host(values, [m, n])
    defer { a.free() }
    let (u, s, vt) = svd(a, false)
    defer { u.free() }
    defer { s.free() }
    defer { vt.free() }
    assert_eq(u.shape, [m, n])
    let uv = u.to_list()
    let sv = s.to_list()
    assert_identity(product(transposed(uv, m, n), n, m, uv, n), n, 1e-5, "tall u is orthonormal")
    for index in 1..n { assert_true(sv[index] <= sv[index - 1] + 1e-12, "descending") }
    let scaled = product(diagonal_matrix(sv), n, n, vt.to_list(), n)
    assert_close(product(uv, m, n, scaled, n), values, 1e-5, "tall a = u s v^T")
    let only = svdvals(a)
    defer { only.free() }
    assert_close(only.to_list(), sv, 1e-6, "the values alone are the same values")

    #: The full basis still takes the bidiagonalization, and agrees.
    let (fu, fs, fvt) = svd(a)
    defer { fu.free() }
    defer { fs.free() }
    defer { fvt.free() }
    assert_close(fs.to_list(), sv, 1e-5, "full and thin agree on the values")

    var deficient = spread(m * n, 223)
    for row in 0..m { deficient[row * n + 5] = deficient[row * n + 1] - deficient[row * n + 2] }
    let short = from_host(deficient, [m, n])
    defer { short.free() }
    let rank = matrix_rank(short)
    defer { rank.free() }
    assert_eq(rank.item(), 5.0, "a dependent column, found through R")

    let target = spread(m, 227)
    let b = from_host(target, [m])
    defer { b.free() }
    let (x, residual, fitted_rank, _values) = lstsq(a, b)
    defer { x.free() }
    defer { residual.free() }
    defer { fitted_rank.free() }
    defer { _values.free() }
    let fitted = product(values, m, n, x.to_list(), 1)
    var gap = [0.0 for _index in 0..m]
    var squared = 0.0
    for row in 0..m {
        gap[row] = fitted[row] - target[row]
        squared += gap[row] * gap[row]
    }
    let projected = product(transposed(values, m, n), n, m, gap, 1)
    for index in 0..n { assert_near(projected[index], 0.0, 1e-5, "tall residual is orthogonal") }
    assert_near(residual.to_list()[0], squared, 1e-4, "tall residual")

    let inverse = pinv(a)
    defer { inverse.free() }
    let iv = inverse.to_list()
    let back = product(product(values, m, n, iv, m), m, m, values, n)
    assert_close(back, values, 1e-4, "tall a pinv(a) a = a")
}

fn test_the_factorizations_loop_over_the_leading_axes() -> void {
    if not have_gpu() { return }
    let m = 4
    let n = 3
    let first = spread(m * n, 197)
    let second = spread(m * n, 199)
    let stack = from_host(first + second, [2, m, n])
    defer { stack.free() }

    let (q, r) = qr(stack)
    defer { q.free() }
    defer { r.free() }
    assert_eq(q.shape, [2, m, n], "one q per matrix")
    assert_eq(r.shape, [2, n, n])
    let qv = q.to_list()
    let rv = r.to_list()
    var top: list[float] = []
    var bottom: list[float] = []
    for index in 0..m * n { top.push(qv[index]) }
    for index in 0..m * n { bottom.push(qv[m * n + index]) }
    var topr: list[float] = []
    var bottomr: list[float] = []
    for index in 0..n * n { topr.push(rv[index]) }
    for index in 0..n * n { bottomr.push(rv[n * n + index]) }
    assert_close(product(top, m, n, topr, n), first, 1e-5, "the first matrix rebuilt")
    assert_close(product(bottom, m, n, bottomr, n), second, 1e-5, "and the second one")

    let (u, s, vt) = svd(stack, false)
    defer { u.free() }
    defer { s.free() }
    defer { vt.free() }
    assert_eq(u.shape, [2, m, n])
    assert_eq(s.shape, [2, n], "one spectrum per matrix")
    assert_eq(vt.shape, [2, n, n])

    #: A batch of symmetric matrices, which `eigh` has to take one at a time.
    let sym = product(first, m, n, transposed(first, m, n), m)
    let symmetric = from_host(sym + sym, [2, m, m])
    defer { symmetric.free() }
    let (w, v) = eigh(symmetric)
    defer { w.free() }
    defer { v.free() }
    assert_eq(w.shape, [2, m])
    assert_eq(v.shape, [2, m, m])
    let spectrum = w.to_list()
    for index in 0..m {
        assert_near(spectrum[index], spectrum[m + index], 1e-6, "the same matrix twice")
    }
}
