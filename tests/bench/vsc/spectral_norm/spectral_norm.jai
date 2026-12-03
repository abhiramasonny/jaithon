#: vsc category=numeric typed=yes
#: C-parity spectral norm: preallocated vectors, matrix generated on the fly.
from std.math import sqrt

const N: int = 3000
const ROUNDS: int = 10

@compile
fn eval_a(i: int, j: int) -> float {
    let s: int = i + j
    return 1.0 / float(s * (s + 1) // 2 + i + 1)
}

@compile
fn times_a(v: list[float], out: list[float], n: int) -> void {
    for i in 0..n {
        var sum: float = 0.0
        for j in 0..n { sum += eval_a(i, j) * v[j] }
        out[i] = sum
    }
}

@compile
fn times_at(v: list[float], out: list[float], n: int) -> void {
    for i in 0..n {
        var sum: float = 0.0
        for j in 0..n { sum += eval_a(j, i) * v[j] }
        out[i] = sum
    }
}

@compile
fn times_ata(v: list[float], out: list[float], tmp: list[float], n: int) -> void {
    times_a(v, tmp, n)
    times_at(tmp, out, n)
}

@compile
fn main() -> int {
    var u: list[float] = [1.0] * N
    var v: list[float] = [0.0] * N
    var tmp: list[float] = [0.0] * N
    for _r in 0..ROUNDS {
        times_ata(u, v, tmp, N)
        times_ata(v, u, tmp, N)
    }
    var vbv: float = 0.0
    var vv: float = 0.0
    for i in 0..N {
        vbv += u[i] * v[i]
        vv += v[i] * v[i]
    }
    print(f"{sqrt(vbv / vv):.9f}")
    return 0
}
