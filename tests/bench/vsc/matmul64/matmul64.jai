#: vsc category=numeric typed=yes
#: C-parity matmul64: repeated 64x64 double matmul (i-k-j order), result scaled by 0.125 back into A.
const N: int = 64
const REPS: int = 15000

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
        for i in 0..N * N { a[i] = c[i] * 0.125 }
    }
    var sum: float = 0.0
    for i in 0..N * N { sum += c[i] }
    print(f"{sum:.9f}")
    return 0
}
