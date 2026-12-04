#: std.math and builtin math calls the JIT emits as single instructions, warmed and then fed
#: negative, NaN, signed-zero and INT_MIN edges; every tier must match the interpreter.
from std.math import sqrt, fabs, floor, ceil, trunc, round, abs as iabs
import std.math as math

fn hot(x: float) -> float {
    var s: float = 0.0
    for i in 0..2000 {
        let y: float = x + float(i) * 0.25 - 100.0
        s += sqrt(fabs(y)) + floor(y) + ceil(y) + trunc(y) + round(y)
        s += math.sqrt(fabs(y) + 1.0) + abs(y) + min(y, 3.5) + max(y, -2.5)
    }
    return s
}

fn neg(x: float) -> float {
    return sqrt(x)
}

fn loopneg(n: int) -> float {
    var s: float = 0.0
    for i in 0..n {
        s += sqrt(float(1000 - i))
    }
    return s
}

fn ia(n: int) -> int { return iabs(n) }

fn mm(a: float, b: float) -> float { return min(a, b) + max(a, b) * 2.0 }

fn sgn(a: float) -> str { return f"{fabs(a)} {min(a, 0.0)} {max(a, -0.0)}" }

fn rounding(a: float) -> str { return f"{floor(a)} {ceil(a)} {trunc(a)} {round(a)} {abs(a)}" }

var t: float = 0.0
for k in 0..200 { t += hot(float(k)) }
print(t)
for k in 0..200 { t += neg(float(k)) }
print(t)
try { print(neg(-1.0)) } catch err: ValueError { print(f"caught {err}") }
try { print(loopneg(1200)) } catch err: ValueError { print(f"caught {err}") }
print(neg(-0.0))
try { print(neg(math.NAN)) } catch err: TypeError { print(f"caught {err}") }
var it: int = 0
for k in 0..300 { it += ia(k - 150) }
print(it)
try { print(ia(-9223372036854775807 - 1)) } catch err: OverflowError { print(f"caught {err}") }
var mt: float = 0.0
for k in 0..300 { mt += mm(float(k), 150.0) }
print(mt)
print(mm(-0.0, 0.0))
print(mm(0.0, -0.0))
try { print(mm(math.NAN, 1.0)) } catch err: TypeError { print(f"caught {err}") }
for k in 0..300 {
    mt += fabs(-0.0) + floor(-0.5) + ceil(-0.5) + round(-2.5) + round(2.5) + trunc(-1.7)
}
print(mt)
for k in 0..300 { let s = sgn(float(k % 3) - 1.0) }
print(sgn(-0.0))
print(sgn(0.0))
try { print(sgn(math.NAN)) } catch err: TypeError { print(f"caught {err}") }
try { print(sgn(-math.NAN)) } catch err: TypeError { print(f"caught {err}") }
for k in 0..300 { try { let s = sgn(-math.NAN) } catch err: TypeError { } }
try { print(sgn(-math.NAN)) } catch err: TypeError { print(f"caught {err}") }
for k in 0..300 { let s = rounding(float(k) * 0.5 - 75.0) }
print(rounding(-2.5))
print(rounding(-0.0))
print(rounding(math.NAN))
print(rounding(-math.INF))
