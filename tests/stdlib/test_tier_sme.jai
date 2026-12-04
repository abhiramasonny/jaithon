#: `@fast_math` matrix-multiply nests on the SME and NEON kernels against strict compiled
#: references: every store mode and layout, odd and edge shapes, K blocking, aliasing, bounds.
from jaithon.tier import compile_fn
from std.os import set_env, unset_env
from std.linalg import float32
from std.test import assert_eq, assert_true, assert_throws

@fast_math
fn f_ikj(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for p in 0..k {
            let x: float = a[i * k + p]
            for j in 0..n { c[i * n + j] += x * b[p * n + j] }
        }
    }
}

fn s_ikj(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for p in 0..k {
            let x: float = a[i * k + p]
            for j in 0..n { c[i * n + j] += x * b[p * n + j] }
        }
    }
}

@fast_math
fn f_ikj_sub(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for p in 0..k {
            for j in 0..n { c[i * n + j] -= a[i * k + p] * b[p * n + j] }
        }
    }
}

fn s_ikj_sub(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for p in 0..k {
            for j in 0..n { c[i * n + j] -= a[i * k + p] * b[p * n + j] }
        }
    }
}

@fast_math
fn f_dot(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[p * n + j] }
            c[i * n + j] = s
        }
    }
}

fn s_dot(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[p * n + j] }
            c[i * n + j] = s
        }
    }
}

@fast_math
fn f_dot_add(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[p * n + j] }
            c[i * n + j] += s
        }
    }
}

fn s_dot_add(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[p * n + j] }
            c[i * n + j] += s
        }
    }
}

@fast_math
fn f_dot_sub(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s = s + b[p * n + j] * a[i * k + p] }
            c[i * n + j] -= s
        }
    }
}

fn s_dot_sub(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s = s + b[p * n + j] * a[i * k + p] }
            c[i * n + j] -= s
        }
    }
}

@fast_math
fn f_nt(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[j * k + p] }
            c[i * n + j] = s
        }
    }
}

fn s_nt(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[j * k + p] }
            c[i * n + j] = s
        }
    }
}

@fast_math
fn f_tn(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for p in 0..k {
        for i in 0..m {
            for j in 0..n { c[i * n + j] += a[p * m + i] * b[p * n + j] }
        }
    }
}

fn s_tn(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for p in 0..k {
        for i in 0..m {
            for j in 0..n { c[i * n + j] += a[p * m + i] * b[p * n + j] }
        }
    }
}

@fast_math
fn f_ct(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[p * n + j] }
            c[j * m + i] = s
        }
    }
}

fn s_ct(a: list[float], b: list[float], c: list[float], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..k { s += a[i * k + p] * b[p * n + j] }
            c[j * m + i] = s
        }
    }
}

@fast_math
fn f_off(
    a: list[float],
    ao: int,
    b: list[float],
    bo: int,
    c: list[float],
    co: int,
    n: int
) -> void {
    for i in 0..n {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..n { s += a[ao + i * n + p] * b[bo + p * n + j] }
            c[co + i * n + j] = s
        }
    }
}

fn s_off(
    a: list[float],
    ao: int,
    b: list[float],
    bo: int,
    c: list[float],
    co: int,
    n: int
) -> void {
    for i in 0..n {
        for j in 0..n {
            var s: float = 0.0
            for p in 0..n { s += a[ao + i * n + p] * b[bo + p * n + j] }
            c[co + i * n + j] = s
        }
    }
}

@fast_math
fn f_f32(a: list[float32], b: list[float32], c: list[float32], m: int, n: int, k: int) -> void {
    for i in 0..m {
        for p in 0..k {
            for j in 0..n { c[i * n + j] += a[i * k + p] * b[p * n + j] }
        }
    }
}

fn _here() -> str {
    let exe: str = __prim__.os_argv()[0]
    let cut = exe.rfind("/") ?? -1
    let root = if cut < 0 { "." } else { exe[:cut] }
    return f"{root}/tests/stdlib/test_tier_sme.jai"
}

#: Compile `name` so every recognised nest takes the SME kernel, or with `neon` the NEON one.
fn _compiled(name: str, fallback: any, neon: bool = false) -> any {
    set_env("JAITHON_TIER_SME_MIN", if neon { "1000000000000" } else { "1" })
    set_env("JAITHON_TIER_NEON_MIN", "1")
    let f = compile_fn(_here(), name, fallback)
    unset_env("JAITHON_TIER_SME_MIN")
    unset_env("JAITHON_TIER_NEON_MIN")
    return f
}

#: Run `call` and check it ran compiled code rather than falling back to the interpreter.
fn _compiled_call(call: fn() -> any) -> void {
    let before = __prim__.tier_stats()
    call()
    let after = __prim__.tier_stats()
    assert_eq(after[0], before[0] + 1)
    assert_eq(after[1], before[1])
}

fn _strict(name: str, fallback: any) -> any { return compile_fn(_here(), name, fallback) }

#: A copy in unboxed float storage (`copy()` gives generic storage, which compiled code refuses).
fn _dup(xs: list[float]) -> list[float] {
    var out: list[float] = [0.0] * xs.len()
    for i in 0..xs.len() { out[i] = xs[i] }
    return out
}

fn _fill(n: int, seed: int) -> list[float] {
    var out: list[float] = [0.0] * n
    var x = seed
    for i in 0..n {
        x = x * 1103515245 + 12345 & 0x7fffffff
        out[i] = float(x % 2001 - 1000) / 997.0
    }
    return out
}

#: Fused products and a different summation order stay within a few ulps per term.
fn _close(got: list[float], want: list[float], k: int, what: str) -> int {
    assert_eq(got.len(), want.len())
    var exact = 0
    for i in 0..got.len() {
        let tol = 1e-13 * float(k + 1) * (1.0 + abs(want[i]))
        assert_true(abs(got[i] - want[i]) <= tol, f"{what}: slot {i}: {got[i]} against {want[i]}")
        if got[i] == want[i] { exact += 1 }
    }
    return exact
}

let SHAPES: list[tuple[int, int, int]] = [
    (1, 1, 1),
    (1, 9, 1),
    (2, 3, 4),
    (8, 8, 8),
    (13, 17, 19),
    (15, 15, 15),
    (15, 3, 15),
    (33, 7, 65),
    (9, 40, 300),
    (64, 64, 64),
]

fn _check(
    fast_name: str,
    fast_fn: any,
    strict_name: str,
    strict_fn: any,
    shapes: list[tuple[int, int, int]],
    c_len: fn(int, int, int) -> int
) -> void {
    _check_on(_compiled(fast_name, fast_fn), fast_name, strict_name, strict_fn, shapes, c_len)
    var small: list[tuple[int, int, int]] = []
    for (m, n, k) in shapes {
        if n * k <= 4096 { small.push((m, n, k)) }
    }
    _check_on(
        _compiled(fast_name, fast_fn, true),
        fast_name + " neon",
        strict_name,
        strict_fn,
        small,
        c_len
    )
}

fn _check_on(
    fast: any,
    fast_name: str,
    strict_name: str,
    strict_fn: any,
    shapes: list[tuple[int, int, int]],
    c_len: fn(int, int, int) -> int
) -> void {
    let strict = _strict(strict_name, strict_fn)
    for (m, n, k) in shapes {
        let a = _fill(m * k, m + 3 * n + 7 * k)
        let b = _fill(k * n, 11 * m + n + k)
        let c0 = _fill(c_len(m, n, k), m * n * k + 5)
        var got = _dup(c0)
        var want = _dup(c0)
        _compiled_call(|| fast(a, b, got, m, n, k))
        strict(a, b, want, m, n, k)
        _close(got, want, k, f"{fast_name} {m}x{n}x{k}")
    }
}

fn _mn(m: int, n: int, k: int) -> int { return m * n }

fn test_accumulate_ikj() -> void { _check("f_ikj", f_ikj, "s_ikj", s_ikj, SHAPES, _mn) }

fn test_accumulate_subtract() -> void {
    _check("f_ikj_sub", f_ikj_sub, "s_ikj_sub", s_ikj_sub, SHAPES, _mn)
}

fn test_dot_store() -> void { _check("f_dot", f_dot, "s_dot", s_dot, SHAPES, _mn) }

fn test_dot_add() -> void { _check("f_dot_add", f_dot_add, "s_dot_add", s_dot_add, SHAPES, _mn) }

fn test_dot_sub_commuted() -> void {
    _check("f_dot_sub", f_dot_sub, "s_dot_sub", s_dot_sub, SHAPES, _mn)
}

fn test_b_transposed() -> void { _check("f_nt", f_nt, "s_nt", s_nt, SHAPES, _mn) }

fn test_a_transposed() -> void { _check("f_tn", f_tn, "s_tn", s_tn, SHAPES, _mn) }

fn test_c_transposed() -> void { _check("f_ct", f_ct, "s_ct", s_ct, SHAPES, _mn) }

fn test_square_edges() -> void {
    _check("f_dot", f_dot, "s_dot", s_dot, [(255, 255, 255), (256, 256, 256), (257, 257, 257)], _mn)
    _check("f_ikj", f_ikj, "s_ikj", s_ikj, [(255, 1, 257), (1, 257, 255), (257, 256, 255)], _mn)
}

fn test_long_k_blocks() -> void {
    _check("f_dot", f_dot, "s_dot", s_dot, [(5, 6, 600), (17, 33, 513)], _mn)
    _check("f_dot_sub", f_dot_sub, "s_dot_sub", s_dot_sub, [(5, 6, 600)], _mn)
    _check("f_ikj", f_ikj, "s_ikj", s_ikj, [(3, 70, 1000)], _mn)
}

fn test_sme_path_runs() -> void {
    if not __prim__.tier_sme() { return }
    let fast = _compiled("f_dot", f_dot)
    let a = _fill(64 * 64, 1)
    let b = _fill(64 * 64, 2)
    var got: list[float] = [0.0] * (64 * 64)
    var want: list[float] = [0.0] * (64 * 64)
    fast(a, b, got, 64, 64, 64)
    s_dot(a, b, want, 64, 64, 64)
    let exact = _close(got, want, 64, "fused")
    assert_true(exact < 64 * 64, "fused products should round differently somewhere")
}

fn test_offsets() -> void {
    let fast = _compiled("f_off", f_off)
    let strict = _strict("s_off", s_off)
    let n = 21
    let a = _fill(n * n + 50, 3)
    let b = _fill(n * n + 50, 4)
    var got = _fill(n * n + 40, 5)
    var want = _dup(got)
    fast(a, 17, b, 33, got, 29, n)
    strict(a, 17, b, 33, want, 29, n)
    _close(got, want, n, "offsets")
}

fn test_aliased_output_falls_back() -> void {
    let fast = _compiled("f_ikj", f_ikj)
    let n = 24
    var x = _fill(n * n, 6)
    var y = _dup(x)
    let b = _fill(n * n, 7)
    fast(x, b, x, n, n, n)
    s_ikj(y, b, y, n, n, n)
    _close(x, y, n, "aliased")
    var u = _fill(n * n, 8)
    var v = _dup(u)
    fast(b, u, u, n, n, n)
    s_ikj(b, v, v, n, n, n)
    _close(u, v, n, "aliased b")
}

fn test_out_of_bounds_raises_like_strict() -> void {
    let fast = _compiled("f_dot", f_dot)
    let a = _fill(20 * 20, 9)
    let b = _fill(20 * 20, 10)
    var c: list[float] = [0.0] * (20 * 20 - 1)
    var d: list[float] = [0.0] * (20 * 20 - 1)
    assert_throws(IndexError, || fast(a, b, c, 20, 20, 20))
    assert_throws(IndexError, || s_dot(a, b, d, 20, 20, 20))
    _close(c, d, 20, "partial stores")
    let short_a = _fill(20 * 20 - 3, 11)
    var e: list[float] = [0.0] * (20 * 20)
    assert_throws(IndexError, || fast(short_a, b, e, 20, 20, 20))
}

fn test_zero_and_negative_sizes() -> void {
    let fast = _compiled("f_dot", f_dot)
    let a = _fill(16, 12)
    var c: list[float] = [7.0] * 16
    fast(a, a, c, 4, 4, 0)
    for x in c { assert_eq(x, 0.0) }
    var d: list[float] = [7.0] * 16
    fast(a, a, d, 0, 4, 4)
    fast(a, a, d, -3, 4, 4)
    for x in d { assert_eq(x, 7.0) }
}

fn test_float32_lists() -> void {
    let fast = _compiled("f_f32", f_f32)
    for (m, n, k) in [(1, 1, 1), (13, 17, 19), (40, 33, 70), (64, 64, 64)] {
        var a: list[float] = __prim__.list_typed(4, m * k)
        var b: list[float] = __prim__.list_typed(4, k * n)
        var c: list[float] = __prim__.list_typed(4, m * n)
        let fa = _fill(m * k, 1)
        let fb = _fill(k * n, 2)
        for i in 0..m * k { a[i] = fa[i] }
        for i in 0..k * n { b[i] = fb[i] }
        var want: list[float] = [0.0] * (m * n)
        for i in 0..m {
            for p in 0..k {
                for j in 0..n { want[i * n + j] += a[i * k + p] * b[p * n + j] }
            }
        }
        _compiled_call(|| fast(a, b, c, m, n, k))
        for i in 0..m * n {
            let tol = 1e-5 * float(k + 1) * (1.0 + abs(want[i]))
            assert_true(
                abs(c[i] - want[i]) <= tol,
                f"f32 {m}x{n}x{k} slot {i}: {c[i]} against {want[i]}"
            )
        }
    }
}
