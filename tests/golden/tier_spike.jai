#: The typed tier spike against the interpreter: same results, and every failed entry guard
#: falls back to the ordinary function.
#: variants: plain jit-first-call
from jaithon.tier import compile_fn

fn mul4(a: list[float], ao: int, b: list[float], bo: int, out: list[float]) -> void {
    for i in 0..4 {
        for j in 0..4 {
            var s: float = 0.0
            for k in 0..4 { s += a[ao + i * 4 + k] * b[bo + k * 4 + j] }
            out[i * 4 + j] = s
        }
    }
}

fn dot4(a: list[float], b: list[float]) -> float {
    var s: float = 0.0
    for i in 0..4 { s += a[i] * b[i] }
    return s
}

fn pair(a: list[float], k: int) -> float {
    return a[k] + a[k + 1] * 2.0
}

fn steps(acc: list[float], n: int) -> void {
    for it in 0..n {
        for i in 0..4 { acc[i] = acc[i] * 0.5 + float(i + (it & 3)) }
    }
}

fn filled(n: int, scale: float) -> list[float] {
    var xs: list[float] = [0.0] * n
    for i in 0..n { xs[i] = scale * float(i + 1) - 3.0 }
    return xs
}

fn same(x: list[float], y: list[float]) -> bool {
    if x.len() != y.len() { return false }
    for i in 0..x.len() {
        if x[i] != y[i] { return false }
    }
    return true
}

fn main() -> int {
    let here: str = __prim__.os_argv()[0]
    let fast_mul4 = compile_fn(here, "mul4", mul4)
    let fast_dot4 = compile_fn(here, "dot4", dot4)
    let fast_pair = compile_fn(here, "pair", pair)
    let fast_steps = compile_fn(here, "steps", steps)

    let a = filled(40, 0.25)
    let b = filled(20, -0.5)
    var want: list[float] = [0.0] * 16
    var got: list[float] = [0.0] * 16
    for (ao, bo) in [(0, 0), (8, 4), (24, 4)] {
        mul4(a, ao, b, bo, want)
        fast_mul4(a, ao, b, bo, got)
        print(f"mul4 {ao} {bo}: {same(want, got)}")
    }

    var x1 = filled(16, 1.0)
    var x2 = filled(16, 1.0)
    mul4(x1, 0, b, 0, x1)
    fast_mul4(x2, 0, b, 0, x2)
    print(f"mul4 aliased: {same(x1, x2)}")

    mul4(a, -16, b, 0, want)
    fast_mul4(a, -16, b, 0, got)
    print(f"mul4 negative offset: {same(want, got)}")

    try {
        fast_mul4(a, 30, b, 0, got)
        print("mul4 past the end: no error")
    } catch e: IndexError {
        print("mul4 past the end: IndexError")
    }

    print(f"dot4: {dot4(a, b) == fast_dot4(a, b)} {fast_dot4(a, b)}")
    print(f"pair: {pair(a, 5) == fast_pair(a, 5)} {pair(a, -1) == fast_pair(a, -1)}")

    var s1 = filled(4, 1.0)
    var s2 = filled(4, 1.0)
    steps(s1, 37)
    fast_steps(s2, 37)
    print(f"steps: {same(s1, s2)} {s2}")
    fast_steps(s2, 0)
    print(f"steps zero trips: {same(s1, s2)}")
    return 0
}
