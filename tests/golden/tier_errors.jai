#: Typed tier guards: each failing check must raise exactly what the interpreter raises,
#: stores made before the check must stay made, and arguments the compiled signature
#: cannot take must fall back to the ordinary function.
from std.math import sqrt
import std.math as m

@compile
fn get(a: list[float], i: int) -> float {
    return a[i]
}

@compile
fn put_then_get(a: list[float], i: int) -> float {
    a[0] = 99.0
    return a[i]
}

@compile
fn add(x: int, y: int) -> int {
    return x + y
}

@compile
fn sub(x: int, y: int) -> int {
    return x - y
}

@compile
fn mul(x: int, y: int) -> int {
    return x * y
}

@compile
fn neg(x: int) -> int {
    return -x
}

@compile
fn fdiv(x: int, y: int) -> int {
    return x // y
}

@compile
fn imod(x: int, y: int) -> int {
    return x % y
}

@compile
fn tdiv(x: int, y: int) -> float {
    return x / y
}

@compile
fn ratio(x: float, y: float) -> float {
    return x / y
}

@compile
fn root(x: float) -> float {
    return sqrt(x)
}

@compile
fn to_int(x: float) -> int {
    return int(x)
}

@compile
fn shl(x: int, y: int) -> int {
    return x << y
}

@compile
fn absolute(x: int) -> int {
    return abs(x)
}

@compile
fn math_abs(x: int) -> int {
    return m.abs(x)
}

@compile
fn total(a: list[float]) -> float {
    var s: float = 0.0
    for i in 0..len(a) { s += a[i] }
    return s
}

@compile
fn half(x: float) -> float {
    return x * 0.5
}

@compile
fn fill(a: list[int], n: int) -> void {
    for i in 0..n { a[i] = i * 10 }
}

fn attempt(label: str, f: fn() -> any) -> void {
    try {
        print(f"{label}: {f()}")
    } catch e: IndexError {
        print(f"{label}: IndexError {e.message}")
    } catch e: OverflowError {
        print(f"{label}: OverflowError {e.message}")
    } catch e: DivisionByZeroError {
        print(f"{label}: DivisionByZeroError {e.message}")
    } catch e: ValueError {
        print(f"{label}: ValueError {e.message}")
    } catch e: TypeError {
        print(f"{label}: TypeError {e.message}")
    }
}

fn main() -> int {
    let a: list[float] = [1.0, 2.0, 3.0]
    attempt("get 1", || get(a, 1))
    attempt("get -1", || get(a, -1))
    attempt("get -3", || get(a, -3))
    attempt("get 3", || get(a, 3))
    attempt("get -4", || get(a, -4))
    var b: list[float] = [1.0, 2.0]
    attempt("put_then_get", || put_then_get(b, 5))
    print(b)
    let big: int = 9223372036854775807
    attempt("add", || add(big, 1))
    attempt("sub", || sub(-big, 2))
    attempt("mul", || mul(big, 2))
    attempt("neg", || neg(-big - 1))
    attempt("floordiv zero", || fdiv(5, 0))
    attempt("floordiv min", || fdiv(-big - 1, -1))
    attempt("floordiv", || fdiv(-7, 2))
    attempt("mod zero", || imod(5, 0))
    attempt("mod", || imod(-7, 3))
    attempt("mod min", || imod(-big - 1, -1))
    attempt("truediv zero", || tdiv(1, 0))
    attempt("truediv", || tdiv(7, 2))
    attempt("ratio zero", || ratio(1.0, 0.0))
    attempt("ratio negzero", || ratio(1.0, -0.0))
    attempt("sqrt", || root(-2.5))
    attempt("int big", || to_int(1e300))
    attempt("int nan", || to_int(0.0 / 1.0 - 0.0 / 1.0 + (1e308 * 10.0 - 1e308 * 10.0)))
    attempt("int ok", || to_int(-2.75))
    attempt("shl neg", || shl(1, -1))
    attempt("shl big", || shl(1, 70))
    attempt("abs", || absolute(-big - 1))
    attempt("math.abs", || math_abs(-big - 1))
    var mixed_items: list[any] = []
    mixed_items.push(1.5)
    mixed_items.push(2)
    let boxed: any = mixed_items
    let before = __prim__.tier_stats()[1]
    attempt("boxed list", || total(boxed))
    print(__prim__.tier_stats()[1] - before)
    let as_int: any = 4
    attempt("int for float", || half(as_int))
    var c: list[int] = [0, 0, 0]
    attempt("fill", || fill(c, 5))
    print(c)
    let stats = __prim__.tier_stats()
    print(stats[0] > 0)
    return 0
}
