#: `jaisci.linalg` against scipy, which is where every expected value came from.
#:
#: The module is a crossing rather than an algorithm — the factorisations live
#: in `core.jai` and have their own tests — so what is checked here is the
#: shape of the scipy surface over them: argument order, what comes back, which
#: triangle, and the two places the thin QR makes this differ from scipy's
#: default.
import std.gpu as gpu
from std.test import assert_eq, assert_near, assert_throws
from jainum.create import from_list
from jainum import NDArray
from jaisci.linalg import cho_factor, cho_solve, cholesky, det, inv, lstsq
from jaisci.linalg import lu_factor, lu_solve, qr, solve, solve_triangular

fn have_gpu() -> bool { return gpu.is_available() }

fn matrix(values: list[float], rows: int, cols: int) -> NDArray {
    return from_list(values, [rows, cols])
}

fn vector(values: list[float]) -> NDArray { return from_list(values, [values.len()]) }

fn assert_close(got: NDArray, expected: list[float], what: str) -> void {
    let values = got.to_list()
    assert_eq(values.len(), expected.len(), what)
    for (index, value) in values.enumerate() { assert_near(value, expected[index], 1e-6, what) }
}

fn test_cholesky_picks_the_triangle_it_is_asked_for() -> void {
    if not have_gpu() { return }
    let spd = matrix([4.0, 2.0, 2.0, 3.0], 2, 2)
    defer { spd.free() }

    let low = cholesky(spd, true)
    defer { low.free() }
    assert_close(low, [2.0, 0.0, 1.0, 1.4142135], "cholesky lower")

    let up = cholesky(spd, false)
    defer { up.free() }
    assert_close(up, [2.0, 1.0, 0.0, 1.4142135], "cholesky upper")

    #: Both triangles solve the same system, which is what `cho_factor` is for.
    let rhs = vector([1.0, 2.0])
    defer { rhs.free() }
    let from_low = cho_solve(cho_factor(spd, true), rhs)
    defer { from_low.free() }
    assert_close(from_low, [-0.125, 0.75], "cho_solve from the lower factor")
    let from_up = cho_solve(cho_factor(spd, false), rhs)
    defer { from_up.free() }
    assert_close(from_up, [-0.125, 0.75], "cho_solve from the upper factor")
}
