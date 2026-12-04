#: Typed tier calls and guards: direct calls with arguments past the eight registers of each
#: kind, compares that only an argument-range assumption decides, and a loop under `try`
#: whose scalar result must survive the exception exactly as in the interpreter.
@compile
fn wide(
    n: int,
    a: int,
    b: int,
    c: int,
    d: int,
    e: int,
    g: int,
    h: int,
    i: int,
    j: int,
    x0: float,
    x1: float,
    x2: float,
    x3: float,
    x4: float,
    x5: float,
    x6: float,
    x7: float,
    x8: float,
    x9: float
) -> float {
    if n <= 0 {
        return float(a + b * 2 + c * 3 + d * 4 + e * 5 + g * 6 + h * 7 + i * 8 + j * 9) +
            x0 +
            x1 * 2.0 +
            x2 * 3.0 +
            x3 * 4.0 +
            x4 * 5.0 +
            x5 * 6.0 +
            x6 * 7.0 +
            x7 * 8.0 +
            x8 * 9.0 +
            x9 * 10.0
    }
    return wide(n - 1, b, c, d, e, g, h, i, j, a, x1, x2, x3, x4, x5, x6, x7, x8, x9, x0) + 0.5
}

@compile
fn below(n: int) -> bool {
    return n < 3000000000
}

@compile
fn scaled(n: int) -> float {
    return 1.0 / float(n + 1)
}

@compile
fn main() -> int {
    print(wide(3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5))
    print(below(4000000000), below(-5), below(2999999999))
    print(scaled(4000000000))
    var acc: int = 1
    try {
        for k in 0..10 { acc = acc * 1000000 + k }
    } catch e: OverflowError {
        print(f"OverflowError {e.message}")
    }
    print(acc)
    return 0
}
