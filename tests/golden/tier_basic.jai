#: Typed tier basics: every `@compile` function below runs as native code and must print
#: exactly what the interpreter prints (the expected file is the interpreter's output).
from std.math import sqrt

@compile
fn sum_squares(n: int) -> int {
    var s: int = 0
    for i in 0..n { s += i * i }
    return s
}

@compile
fn collatz(n0: int) -> int {
    var n: int = n0
    var steps: int = 0
    while n != 1 {
        if n % 2 == 0 {
            n = n // 2
        } else {
            n = 3 * n + 1
        }
        steps += 1
    }
    return steps
}

@compile
fn fib(n: int) -> int {
    if n < 2 { return n }
    return fib(n - 1) + fib(n - 2)
}

@compile
fn classify(x: float) -> int {
    if x < -1.0 {
        return -2
    } elif x < 0.0 {
        return -1
    } elif x == 0.0 {
        return 0
    }
    return 1
}

@compile
fn dot(a: list[float], b: list[float]) -> float {
    var s: float = 0.0
    for i in 0..len(a) { s += a[i] * b[i] }
    return s
}

@compile
fn first_negative(a: list[int]) -> int {
    for i in 0..len(a) {
        if a[i] < 0 { return i }
    }
    return -1
}

@compile
fn skip_sum(a: list[int]) -> int {
    var s: int = 0
    var i: int = 0
    while true {
        if i >= len(a) { break }
        let v: int = a[i]
        i += 1
        if v % 3 == 0 { continue }
        s += v
    }
    return s
}

@compile
fn reverse(a: list[int]) -> void {
    var lo: int = 0
    var hi: int = len(a) - 1
    while lo < hi {
        let t: int = a[lo]
        a[lo] = a[hi]
        a[hi] = t
        lo += 1
        hi -= 1
    }
}

@compile
fn flags(a: list[bool], n: int) -> int {
    var count: int = 0
    for i in 0..n {
        a[i] = i % 3 == 1 or i > 7
        if a[i] and not i == 9 { count += 1 }
    }
    return count
}

@compile
fn mixed(a: int, b: float, c: bool) -> float {
    let k: float = float(a) / 2.0
    let m: int = int(b * 3.0)
    var r: float = k + b
    if c { r = r - float(m) }
    return r + float(abs(a - 10)) + max(b, 1.5) + float(min(a, 3))
}

@compile
fn last(a: list[float]) -> float {
    return a[-1] + a[-2]
}

@compile
fn bits(x: int) -> int {
    return x << 3 ^ x >> 1 & 255 | ~x & 7
}

@compile
fn hyp(x: float, y: float) -> float {
    return sqrt(x * x + y * y)
}

fn main() -> int {
    print(sum_squares(1000))
    print(collatz(27), collatz(97))
    print(fib(20))
    print(classify(-3.0), classify(-0.5), classify(0.0), classify(2.0))
    let a: list[float] = [1.0, 2.0, 3.0, 4.5]
    let b: list[float] = [0.5, -1.0, 2.0, 0.25]
    print(dot(a, b))
    print(first_negative([3, 1, 4, -1, 5]), first_negative([1, 2]))
    print(skip_sum([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]))
    var r: list[int] = [1, 2, 3, 4, 5]
    reverse(r)
    print(r)
    var fl: list[bool] = [false] * 12
    print(flags(fl, 12), fl)
    print(mixed(7, 2.25, true), mixed(-4, 0.5, false))
    print(last(a))
    print(bits(12345), bits(-77))
    print(hyp(3.0, 4.0))
    let stats = __prim__.tier_stats()
    print(stats[0] > 0, stats[1])
    return 0
}
