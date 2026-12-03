#: vsc category=numeric typed=yes tol=1e-3
#: 256x256 f32 matmul, repeated. `f32` annotations drop out of the CPU tier, so lists are plain float (f64) here.
const N: int = 256
const REPS: int = 220

@compile
fn matmul(a: list[float], b: list[float], c: list[float], n: int) -> void {
    for i in 0..n * n { c[i] = 0.0 }
    for i in 0..n {
        for k in 0..n {
            let aik: float = a[i * n + k]
            for j in 0..n { c[i * n + j] += aik * b[k * n + j] }
        }
    }
}

@compile
fn main() -> int {
    var a: list[float] = [0.0] * (N * N)
    var b: list[float] = [0.0] * (N * N)
    var c: list[float] = [0.0] * (N * N)
    for i in 0..N {
        for j in 0..N {
            a[i * N + j] = float((i * 7 + j * 3) % 13 - 6) / 7.0
            b[i * N + j] = float((i * 5 + j * 11) % 17 - 8) / 9.0
        }
    }
    for _r in 0..REPS {
        matmul(a, b, c, N)
        for i in 0..N * N { a[i] = c[i] * 0.03125 }
    }
    var sum: float = 0.0
    for i in 0..N * N { sum += c[i] }
    print(f"{sum:.5g}")
    return 0
}
