#: vsc category=numeric typed=yes
#: Cholesky factorisation of a 256x256 SPD matrix (row-major, dot-product form), repeated.
from std.math import sqrt

const N: int = 256
const REPS: int = 230

@compile
fn cholesky(a: list[float], l: list[float], n: int) -> void {
    for j in 0..n {
        var d: float = a[j * n + j]
        for k in 0..j { d -= l[j * n + k] * l[j * n + k] }
        let ljj: float = sqrt(d)
        l[j * n + j] = ljj
        for i in j + 1..n {
            var s: float = a[i * n + j]
            for k in 0..j { s -= l[i * n + k] * l[j * n + k] }
            l[i * n + j] = s / ljj
        }
    }
}

@compile
fn main() -> int {
    var a: list[float] = [0.0] * (N * N)
    var l: list[float] = [0.0] * (N * N)
    for i in 0..N {
        for j in 0..N {
            var d: int = i - j
            if d < 0 { d = -d }
            a[i * N + j] = 1.0 / float(1 + d)
        }
        a[i * N + i] += float(N) * 0.05
    }
    var total: float = 0.0
    for r in 0..REPS {
        a[0] += 1.0e-3 * float(r)
        cholesky(a, l, N)
        total += l[N * N - 1] + l[(N - 1) * N + N // 2]
    }
    var tr: float = 0.0
    for i in 0..N { tr += l[i * N + i] }
    print(f"{total:.9g}")
    print(f"{tr:.9g}")
    return 0
}
