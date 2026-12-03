#: Primal Newton solver for MuJoCo's convex constraint problem: minimize the Gauss cost plus the soft row costs
#: over qacc, with a Cholesky-factored Hessian M + J' D J on active rows and an exact line search.
from std.math import sqrt

pub const ST_SATISFIED: int = 0
pub const ST_QUADRATIC: int = 1
pub const ST_LINEARNEG: int = 2
pub const ST_LINEARPOS: int = 3

#: `out[r] = J_r . x` for every row.
@compile
pub fn jmul(nefc: int, nv: int, efc_nnz: list[int], efc_ind: list[int], efc_J: list[float], x: list[float], out: list[float]) -> void {
    for r in 0..nefc {
        var s = 0.0
        let b = r * nv
        for k in 0..efc_nnz[r] { s += efc_J[b + k] * x[efc_ind[b + k]] }
        out[r] = s
    }
}

#: `out = J' f`.
@compile
pub fn jtmul(nefc: int, nv: int, efc_nnz: list[int], efc_ind: list[int], efc_J: list[float], f: list[float], out: list[float]) -> void {
    for i in 0..nv { out[i] = 0.0 }
    for r in 0..nefc {
        let fr = f[r]
        if fr == 0.0 { continue }
        let b = r * nv
        for k in 0..efc_nnz[r] { out[efc_ind[b + k]] += efc_J[b + k] * fr }
    }
}

#: `out = M x` for the dense symmetric `M`.
@compile
pub fn mulm(nv: int, M: list[float], x: list[float], out: list[float]) -> void {
    for i in 0..nv {
        var s = 0.0
        let b = i * nv
        for j in 0..nv { s += M[b + j] * x[j] }
        out[i] = s
    }
}

#: Row forces, states and total row cost at the current `jaref`.
@compile
pub fn update_rows(
    nefc: int,
    efc_type: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    jaref: list[float],
    force: list[float],
    state: list[int]
) -> float {
    var cost = 0.0
    for r in 0..nefc {
        let t = efc_type[r]
        let d = efc_D[r]
        let x = jaref[r]
        if t == 0 {
            force[r] = -d * x
            state[r] = 1
            cost += 0.5 * d * x * x
        } elif t == 1 {
            let f = efc_floss[r]
            let rf = f / d
            if x <= -rf {
                force[r] = f
                state[r] = 2
                cost += -f * (0.5 * rf + x)
            } elif x >= rf {
                force[r] = -f
                state[r] = 3
                cost += -f * (0.5 * rf - x)
            } else {
                force[r] = -d * x
                state[r] = 1
                cost += 0.5 * d * x * x
            }
        } elif x < 0.0 {
            force[r] = -d * x
            state[r] = 1
            cost += 0.5 * d * x * x
        } else {
            force[r] = 0.0
            state[r] = 0
        }
    }
    return cost
}

#: `H = M + J' diag(D) J` over quadratic rows, factored in place as lower Cholesky; returns false if not positive.
@compile
pub fn hessian(
    nv: int,
    nefc: int,
    M: list[float],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    efc_D: list[float],
    state: list[int],
    H: list[float]
) -> bool {
    for k in 0..nv * nv { H[k] = M[k] }
    for r in 0..nefc {
        if state[r] != 1 { continue }
        let d = efc_D[r]
        let b = r * nv
        let n = efc_nnz[r]
        for a in 0..n {
            let ia = efc_ind[b + a]
            let va = d * efc_J[b + a]
            for c in 0..n {
                let ic = efc_ind[b + c]
                if ic <= ia { H[ia * nv + ic] += va * efc_J[b + c] }
            }
        }
    }
    for j in 0..nv {
        var s = H[j * nv + j]
        for k in 0..j { s -= H[j * nv + k] * H[j * nv + k] }
        if s <= 1e-15 { return false }
        let ljj = sqrt(s)
        H[j * nv + j] = ljj
        let inv = 1.0 / ljj
        for i in j + 1..nv {
            var t = H[i * nv + j]
            for k in 0..j { t -= H[i * nv + k] * H[j * nv + k] }
            H[i * nv + j] = t * inv
        }
    }
    return true
}

#: Solve `L L' x = b` in place (`L` from `hessian`).
@compile
pub fn chol_solve(nv: int, H: list[float], x: list[float]) -> void {
    for i in 0..nv {
        var s = x[i]
        for k in 0..i { s -= H[i * nv + k] * x[k] }
        x[i] = s / H[i * nv + i]
    }
    for t in 0..nv {
        let i = nv - 1 - t
        var s = x[i]
        for k in i + 1..nv { s -= H[k * nv + i] * x[k] }
        x[i] = s / H[i * nv + i]
    }
}

@compile
fn _ls_eval(
    nefc: int,
    alpha: float,
    quad_a: float,
    quad_b: float,
    efc_type: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    jaref: list[float],
    jv: list[float]
) -> (float, float) {
    var g = quad_a * alpha + quad_b
    var h = quad_a
    for r in 0..nefc {
        let t = efc_type[r]
        let d = efc_D[r]
        let v = jv[r]
        let x = jaref[r] + alpha * v
        if t == 0 {
            g += d * x * v
            h += d * v * v
        } elif t == 1 {
            let f = efc_floss[r]
            let rf = f / d
            if x <= -rf {
                g -= f * v
            } elif x >= rf {
                g += f * v
            } else {
                g += d * x * v
                h += d * v * v
            }
        } elif x < 0.0 {
            g += d * x * v
            h += d * v * v
        }
    }
    return (g, h)
}

#: Exact minimizer along `search` of the convex piecewise-quadratic cost: safeguarded Newton on its derivative.
@compile
pub fn linesearch(
    nefc: int,
    nv: int,
    efc_type: list[int],
    efc_D: list[float],
    efc_floss: list[float],
    jaref: list[float],
    jv: list[float],
    search: list[float],
    mv: list[float],
    ma: list[float],
    qfrc_smooth: list[float],
    scale: float,
    tol: float
) -> float {
    var qa = 0.0
    var qb = 0.0
    var snorm = 0.0
    for i in 0..nv {
        qa += search[i] * mv[i]
        qb += search[i] * (ma[i] - qfrc_smooth[i])
        snorm += search[i] * search[i]
    }
    if snorm < 1e-30 { return 0.0 }
    let gtol = tol * sqrt(snorm) / scale
    var lo = 0.0
    var hi = -1.0
    var (g0, h0) = _ls_eval(nefc, 0.0, qa, qb, efc_type, efc_D, efc_floss, jaref, jv)
    if g0 >= 0.0 { return 0.0 }
    var a = 0.0
    var g = g0
    var h = h0
    for _it in 0..60 {
        var next = if h > 0.0 { a - g / h } else { a + 1.0 }
        if hi >= 0.0 and (next <= lo or next >= hi) { next = 0.5 * (lo + hi) }
        if next <= lo { next = lo + 0.5 * (if hi >= 0.0 { hi - lo } else { 1.0 }) }
        a = next
        let (ng, nh) = _ls_eval(nefc, a, qa, qb, efc_type, efc_D, efc_floss, jaref, jv)
        g = ng
        h = nh
        if g < 0.0 { lo = a } else { hi = a }
        if (if g < 0.0 { -g } else { g }) < gtol { break }
        if hi >= 0.0 and hi - lo < 1e-14 * (1.0 + hi) { break }
    }
    return a
}

#: Newton iterations from `qacc` (warm start); leaves `qacc`, `force`, `state` and `qfrc_constraint` solved.
#: Returns the iteration count.
@compile
pub fn newton(
    nv: int,
    nefc: int,
    iterations: int,
    tolerance: float,
    scale: float,
    M: list[float],
    efc_type: list[int],
    efc_nnz: list[int],
    efc_ind: list[int],
    efc_J: list[float],
    efc_D: list[float],
    efc_aref: list[float],
    efc_floss: list[float],
    qfrc_smooth: list[float],
    qacc_smooth: list[float],
    qacc: list[float],
    ma: list[float],
    jaref: list[float],
    jv: list[float],
    force: list[float],
    state: list[int],
    grad: list[float],
    search: list[float],
    mv: list[float],
    qfrc_constraint: list[float],
    H: list[float]
) -> int {
    mulm(nv, M, qacc, ma)
    jmul(nefc, nv, efc_nnz, efc_ind, efc_J, qacc, jaref)
    for r in 0..nefc { jaref[r] -= efc_aref[r] }
    var cost = update_rows(nefc, efc_type, efc_D, efc_floss, jaref, force, state)
    for i in 0..nv { cost += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc[i] - qacc_smooth[i]) }
    var it = 0
    while it < iterations {
        jtmul(nefc, nv, efc_nnz, efc_ind, efc_J, force, qfrc_constraint)
        var gn = 0.0
        for i in 0..nv {
            grad[i] = ma[i] - qfrc_smooth[i] - qfrc_constraint[i]
            gn += grad[i] * grad[i]
        }
        if scale * sqrt(gn) < tolerance { break }
        if not hessian(nv, nefc, M, efc_nnz, efc_ind, efc_J, efc_D, state, H) { break }
        for i in 0..nv { search[i] = -grad[i] }
        chol_solve(nv, H, search)
        mulm(nv, M, search, mv)
        jmul(nefc, nv, efc_nnz, efc_ind, efc_J, search, jv)
        let alpha = linesearch(nefc, nv, efc_type, efc_D, efc_floss, jaref, jv, search, mv, ma, qfrc_smooth, scale, 0.01 * tolerance)
        it += 1
        if alpha == 0.0 { break }
        for i in 0..nv {
            qacc[i] += alpha * search[i]
            ma[i] += alpha * mv[i]
        }
        for r in 0..nefc { jaref[r] += alpha * jv[r] }
        let old = cost
        cost = update_rows(nefc, efc_type, efc_D, efc_floss, jaref, force, state)
        for i in 0..nv { cost += 0.5 * (ma[i] - qfrc_smooth[i]) * (qacc[i] - qacc_smooth[i]) }
        if scale * (old - cost) < tolerance {
            jtmul(nefc, nv, efc_nnz, efc_ind, efc_J, force, qfrc_constraint)
            break
        }
    }
    jtmul(nefc, nv, efc_nnz, efc_ind, efc_J, force, qfrc_constraint)
    return it
}
