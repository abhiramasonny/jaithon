#: Small dense linear algebra on flat row-major lists in the typed tier: Gaussian elimination with partial
#: pivoting and the damped least-squares step used by the IK solvers.

#: Solve the `n` x `n` system `a x = b` in place (a is destroyed, b becomes x); false when singular.
@compile
pub fn solve_in_place(a: list[float], b: list[float], n: int) -> bool {
    for col in 0..n {
        var pivot: int = col
        var best: float = a[col * n + col]
        if best < 0.0 { best = -best }
        for r in col + 1..n {
            var v: float = a[r * n + col]
            if v < 0.0 { v = -v }
            if v > best {
                best = v
                pivot = r
            }
        }
        if best < 1e-300 { return false }
        if pivot != col {
            for c in 0..n {
                let t: float = a[col * n + c]
                a[col * n + c] = a[pivot * n + c]
                a[pivot * n + c] = t
            }
            let tb: float = b[col]
            b[col] = b[pivot]
            b[pivot] = tb
        }
        let d: float = a[col * n + col]
        for r in col + 1..n {
            let f: float = a[r * n + col] / d
            if f != 0.0 {
                for c in col..n { a[r * n + c] -= f * a[col * n + c] }
                b[r] -= f * b[col]
            }
        }
    }
    var i: int = n - 1
    while i >= 0 {
        var s: float = b[i]
        for c in i + 1..n { s -= a[i * n + c] * b[c] }
        b[i] = s / a[i * n + i]
        i -= 1
    }
    return true
}

#: `dq = Jᵀ (J Jᵀ + λ I)⁻¹ e` for a 6 x `n` Jacobian `jac` (row-major, 6 rows); writes `dq` (n), uses
#: `work` (at least 42 floats). Columns with `free[c] == 0` are left out. False when singular.
@compile
pub fn damped_step(
    jac: list[float],
    n: int,
    e: list[float],
    lam: float,
    free: list[int],
    dq: list[float],
    work: list[float]
) -> bool {
    for r in 0..6 {
        for c in 0..6 {
            var s: float = 0.0
            for k in 0..n {
                if free[k] != 0 { s += jac[r * n + k] * jac[c * n + k] }
            }
            work[r * 6 + c] = s + (if r == c { lam } else { 0.0 })
        }
        work[36 + r] = e[r]
    }
    if not solve_into(work) { return false }
    for k in 0..n {
        var s: float = 0.0
        if free[k] != 0 {
            for r in 0..6 { s += jac[r * n + k] * work[36 + r] }
        }
        dq[k] = s
    }
    return true
}

@compile
fn solve_into(work: list[float]) -> bool {
    var a: list[float] = [0.0] * 36
    var b: list[float] = [0.0] * 6
    for i in 0..36 { a[i] = work[i] }
    for i in 0..6 { b[i] = work[36 + i] }
    if not solve_in_place(a, b, 6) { return false }
    for i in 0..6 { work[36 + i] = b[i] }
    return true
}
