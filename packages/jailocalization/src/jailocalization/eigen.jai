#: Dense kernels that round exactly as Eigen 3.4's scalar path (no FMA, no SIMD) for the dynamic-size
#: products, LU inverse and Cholesky robot_localization uses. Matrices are flat row-major lists.
#:
#: Eigen's rules, measured against the oracle build: a MatrixXd product with
#: rows + cols + depth < 20 is a coefficient loop (first term, then add the rest); a product whose
#: result has one column is a column-major GEMV (sum from 0.0); anything else is the GEBP kernel with
#: one-row micro panels, where columns below the last multiple of 4 sum even and odd k separately
#: over the first depth & ~7 terms and then join.
from std.math import sqrt, fabs
from .linmath import fdiv

@compile
fn _lazy(a: list[float], ar: int, ac: int, b: list[float], bc: int, out: list[float]) -> void {
    for i in 0..ar {
        for j in 0..bc {
            var s: float = a[i * ac] * b[j]
            for k in 1..ac { s = s + a[i * ac + k] * b[k * bc + j] }
            out[i * bc + j] = s
        }
    }
}

@compile
fn _gemv(a: list[float], ar: int, ac: int, b: list[float], bc: int, out: list[float]) -> void {
    for i in 0..ar {
        var s: float = 0.0
        for k in 0..ac { s = s + a[i * ac + k] * b[k * bc] }
        out[i * bc] = s
    }
}

@compile
fn _gebp(
    a: list[float],
    ar: int,
    ac: int,
    b: list[float],
    bc: int,
    out: list[float],
    fresh: bool
) -> void {
    let cols4: int = bc // 4 * 4
    let peeled: int = ac - ac % 8
    for i in 0..ar {
        let ao: int = i * ac
        for j in 0..bc {
            var c: float = 0.0
            var k: int = 0
            if j < cols4 and peeled > 0 {
                var d: float = 0.0
                while k < peeled {
                    c = c + a[ao + k] * b[k * bc + j]
                    d = d + a[ao + k + 1] * b[(k + 1) * bc + j]
                    k += 2
                }
                c = c + d
            }
            while k < ac {
                c = c + a[ao + k] * b[k * bc + j]
                k += 1
            }
            if fresh { out[i * bc + j] = 0.0 + c } else { out[i * bc + j] = c }
        }
    }
}

#: Which kernel Eigen runs for an (ar x ac) * (ac x bc) MatrixXd product: 0 lazy, 1 gemv, 2 gebp.
pub fn product_kind(ar: int, ac: int, bc: int) -> int {
    if ac + ar + bc < 20 and ac > 0 { return 0 }
    if bc == 1 { return 1 }
    if ar == 1 { throw ValueError(f"row-vector MatrixXd product {ar}x{ac}x{bc} is not modelled") }
    return 2
}

#: `a * b` for MatrixXd operands, as Eigen evaluates it into a fresh matrix.
pub fn mm(a: list[float], ar: int, ac: int, b: list[float], bc: int) -> list[float] {
    let out = [0.0] * (ar * bc)
    if ar == 0 or bc == 0 { return out }
    if ac == 0 { return out }
    let kind = product_kind(ar, ac, bc)
    if kind == 0 {
        _lazy(a, ar, ac, b, bc, out)
    } elif kind == 1 {
        _gemv(a, ar, ac, b, bc, out)
    } else {
        _gebp(a, ar, ac, b, bc, out, true)
    }
    return out
}

#: `dst.noalias() += a * b` for MatrixXd operands.
pub fn mm_add(dst: list[float], a: list[float], ar: int, ac: int, b: list[float], bc: int) -> void {
    let p = [0.0] * (ar * bc)
    let kind = product_kind(ar, ac, bc)
    if kind == 0 {
        _lazy(a, ar, ac, b, bc, p)
        for i in 0..ar * bc { dst[i] = dst[i] + p[i] }
        return
    }
    if kind == 1 { _gemv(a, ar, ac, b, bc, p) } else { _gebp(a, ar, ac, b, bc, p, false) }
    for i in 0..ar * bc { dst[i] = dst[i] + p[i] }
}

#: `dst.noalias() -= a * b` for MatrixXd operands.
pub fn mm_sub(dst: list[float], a: list[float], ar: int, ac: int, b: list[float], bc: int) -> void {
    let p = [0.0] * (ar * bc)
    let kind = product_kind(ar, ac, bc)
    if kind == 0 {
        _lazy(a, ar, ac, b, bc, p)
        for i in 0..ar * bc { dst[i] = dst[i] - p[i] }
        return
    }
    if kind == 1 { _gemv(a, ar, ac, b, bc, p) } else { _gebp(a, ar, ac, b, bc, p, false) }
    for i in 0..ar * bc { dst[i] = dst[i] + p[i] * -1.0 }
}

#: `a * b` evaluated into a row-major temporary, which is what Eigen does for `X * Y * Z.transpose()`
#: (a product times a transpose has row-major storage): the GEMM runs on the swapped problem b^T a^T.
pub fn mm_rm(a: list[float], ar: int, ac: int, b: list[float], bc: int) -> list[float] {
    return transpose(mm(transpose(b, ac, bc), bc, ac, transpose(a, ar, ac), ar), bc, ar)
}

#: The transpose of an (r x c) matrix.
@compile
pub fn transpose(a: list[float], r: int, c: int) -> list[float] {
    let out: list[float] = [0.0] * (r * c)
    for i in 0..r {
        for j in 0..c { out[j * r + i] = a[i * c + j] }
    }
    return out
}

#: `A * x` for a MatrixXd times a VectorXd (column-major GEMV: each row sums from 0.0).
@compile
pub fn mv(a: list[float], r: int, c: int, x: list[float]) -> list[float] {
    let out: list[float] = [0.0] * r
    for i in 0..r {
        var s: float = 0.0
        for k in 0..c { s = s + a[i * c + k] * x[k] }
        out[i] = s
    }
    return out
}

#: `y.noalias() += A * x`.
@compile
pub fn mv_add(y: list[float], a: list[float], r: int, c: int, x: list[float]) -> void {
    for i in 0..r {
        var s: float = 0.0
        for k in 0..c { s = s + a[i * c + k] * x[k] }
        y[i] = y[i] + s
    }
}

#: Eigen's `a.dot(b)`: the first product, then the rest added in order.
@compile
pub fn dot(a: list[float], b: list[float], n: int) -> float {
    if n == 0 { return 0.0 }
    var s: float = a[0] * b[0]
    for k in 1..n { s = s + a[k] * b[k] }
    return s
}

@compile
fn _trsm_lower_unit(t: list[float], n: int, o: list[float], cols: int) -> void {
    var k1: int = 0
    while k1 < n {
        var w: int = n - k1
        if w > 4 { w = 4 }
        for k in 0..w {
            let i: int = k1 + k
            let rs: int = w - k - 1
            let s: int = i + 1
            for j in 0..cols {
                o[i * cols + j] = o[i * cols + j] * 1.0
                let bv: float = o[i * cols + j]
                for i3 in 0..rs {
                    o[(s + i3) * cols + j] = o[(s + i3) * cols + j] - bv * t[(s + i3) * n + i]
                }
            }
        }
        let len: int = n - k1 - w
        if len > 0 {
            let sb: int = k1
            let st: int = k1 + w
            for r in 0..len {
                for j in 0..cols {
                    var c: float = 0.0
                    for kk in 0..w { c = c + t[(st + r) * n + sb + kk] * o[(sb + kk) * cols + j] }
                    o[(st + r) * cols + j] = o[(st + r) * cols + j] + c * -1.0
                }
            }
        }
        k1 += 4
    }
}

@compile
fn _trsm_upper(t: list[float], n: int, o: list[float], cols: int, inv: list[float]) -> void {
    var k1: int = 0
    while k1 < n {
        var w: int = n - k1
        if w > 4 { w = 4 }
        for k in 0..w {
            let i: int = n - k1 - k - 1
            let rs: int = w - k - 1
            let s: int = i - rs
            let av: float = inv[i]
            for j in 0..cols {
                o[i * cols + j] = o[i * cols + j] * av
                let bv: float = o[i * cols + j]
                for i3 in 0..rs {
                    o[(s + i3) * cols + j] = o[(s + i3) * cols + j] - bv * t[(s + i3) * n + i]
                }
            }
        }
        let len: int = n - k1 - w
        if len > 0 {
            let sb: int = n - k1 - w
            for r in 0..len {
                for j in 0..cols {
                    var c: float = 0.0
                    for kk in 0..w { c = c + t[r * n + sb + kk] * o[(sb + kk) * cols + j] }
                    o[r * cols + j] = o[r * cols + j] + c * -1.0
                }
            }
        }
        k1 += 4
    }
}

#: Eigen's `MatrixXd::inverse()`: unblocked partial-pivot LU, then the two blocked triangular solves.
pub fn inverse(src: list[float], n: int) -> list[float] {
    let m = src.copy()
    let tr = [0] * n
    for k in 0..n {
        var best = k
        var big = fabs(m[k * n + k])
        for r in k + 1..n {
            let v = fabs(m[r * n + k])
            if v > big {
                big = v
                best = r
            }
        }
        tr[k] = best
        if big != 0.0 {
            if best != k {
                for j in 0..n {
                    let t = m[k * n + j]
                    m[k * n + j] = m[best * n + j]
                    m[best * n + j] = t
                }
            }
            let p = m[k * n + k]
            for r in k + 1..n { m[r * n + k] = m[r * n + k] / p }
        }
        _rank1(m, n, k)
    }
    let o = [0.0] * (n * n)
    for i in 0..n { o[i * n + i] = 1.0 }
    for k in 0..n {
        let r = tr[k]
        if r != k {
            for j in 0..n {
                let t = o[k * n + j]
                o[k * n + j] = o[r * n + j]
                o[r * n + j] = t
            }
        }
    }
    _trsm_lower_unit(m, n, o, n)
    let inv = [0.0] * n
    for i in 0..n { inv[i] = fdiv(1.0, m[i * n + i]) }
    _trsm_upper(m, n, o, n, inv)
    return o
}

@compile
fn _rank1(m: list[float], n: int, k: int) -> void {
    for j in k + 1..n {
        for r in k + 1..n { m[r * n + j] = m[r * n + j] - m[r * n + k] * m[k * n + j] }
    }
}

#: Eigen's `LLT<MatrixXd>(a).matrixL()` (unblocked below 32x32): the lower factor, zeros above.
#: The second result is false when a pivot is not positive (Eigen stops there and reports NumericalIssue).
pub fn llt_lower(src: list[float], n: int) -> (list[float], bool) {
    let a = src.copy()
    var ok = true
    for k in 0..n {
        var x = a[k * n + k]
        if k > 0 {
            var s = a[k * n] * a[k * n]
            for j in 1..k { s = s + a[k * n + j] * a[k * n + j] }
            x = x - s
        }
        if x <= 0.0 {
            ok = false
            break
        }
        x = sqrt(x)
        a[k * n + k] = x
        let rs = n - k - 1
        if k > 0 and rs > 0 {
            for i in k + 1..n {
                var c = 0.0
                for j in 0..k { c = c + a[i * n + j] * a[k * n + j] }
                a[i * n + k] = a[i * n + k] + c * -1.0
            }
        }
        if rs > 0 {
            for i in k + 1..n { a[i * n + k] = a[i * n + k] / x }
        }
    }
    for i in 0..n {
        for j in i + 1..n { a[i * n + j] = 0.0 }
    }
    return (a, ok)
}
