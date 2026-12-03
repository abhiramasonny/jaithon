#: vsc category=numeric typed=yes
#: C-parity Kalman filter: 15 states, 3 measurements, dense 15x15 covariance, LCG measurements.
const N: int = 15
const M: int = 3
const ITERS: int = 200_000

@compile
fn matmul_nn(a: list[float], b: list[float], c: list[float]) -> void {
    for i in 0..N {
        for j in 0..N {
            var s: float = 0.0
            for k in 0..N { s += a[i * N + k] * b[k * N + j] }
            c[i * N + j] = s
        }
    }
}

@compile
fn matmul_nt(a: list[float], b: list[float], c: list[float]) -> void {
    for i in 0..N {
        for j in 0..N {
            var s: float = 0.0
            for k in 0..N { s += a[i * N + k] * b[j * N + k] }
            c[i * N + j] = s
        }
    }
}

@compile
fn main() -> int {
    var f: list[float] = [0.0] * (N * N)
    var p: list[float] = [0.0] * (N * N)
    var q: list[float] = [0.0] * (N * N)
    var tmp: list[float] = [0.0] * (N * N)
    var h: list[float] = [0.0] * (M * N)
    var x: list[float] = [0.0] * N
    var xn: list[float] = [0.0] * N
    var ph: list[float] = [0.0] * (N * M)
    var hp: list[float] = [0.0] * (M * N)
    var kg: list[float] = [0.0] * (N * M)
    var sm: list[float] = [0.0] * 9
    var si: list[float] = [0.0] * 9
    var y: list[float] = [0.0] * M
    for i in 0..N {
        for j in 0..N {
            f[i * N + j] = float((i * 3 + j * 5) % 7 - 3) * 0.005
        }
        f[i * N + i] = 0.9
        p[i * N + i] = 1.0
        q[i * N + i] = 0.001
        x[i] = float(i) * 0.1
    }
    for r in 0..M {
        for j in 0..N { h[r * N + j] = float((r * 5 + j * 3) % 7 - 3) / 3.0 }
    }
    var seed: int = 12345
    for _it in 0..ITERS {
        for i in 0..N {
            var s: float = 0.0
            for j in 0..N { s += f[i * N + j] * x[j] }
            xn[i] = s
        }
        for i in 0..N { x[i] = xn[i] }
        matmul_nn(f, p, tmp)
        matmul_nt(tmp, f, p)
        for i in 0..N * N { p[i] += q[i] }

        for i in 0..N {
            for r in 0..M {
                var s: float = 0.0
                for j in 0..N { s += p[i * N + j] * h[r * N + j] }
                ph[i * M + r] = s
            }
        }
        for r in 0..M {
            for c in 0..N {
                var s: float = 0.0
                for j in 0..N { s += h[r * N + j] * p[j * N + c] }
                hp[r * N + c] = s
            }
        }
        for r in 0..M {
            for c in 0..M {
                var s: float = 0.0
                for j in 0..N { s += h[r * N + j] * ph[j * M + c] }
                if r == c { s += 0.1 }
                sm[r * M + c] = s
            }
        }
        let a0: float = sm[4] * sm[8] - sm[5] * sm[7]
        let a1: float = sm[5] * sm[6] - sm[3] * sm[8]
        let a2: float = sm[3] * sm[7] - sm[4] * sm[6]
        let inv_det: float = 1.0 / (sm[0] * a0 + sm[1] * a1 + sm[2] * a2)
        si[0] = a0 * inv_det
        si[1] = (sm[2] * sm[7] - sm[1] * sm[8]) * inv_det
        si[2] = (sm[1] * sm[5] - sm[2] * sm[4]) * inv_det
        si[3] = a1 * inv_det
        si[4] = (sm[0] * sm[8] - sm[2] * sm[6]) * inv_det
        si[5] = (sm[2] * sm[3] - sm[0] * sm[5]) * inv_det
        si[6] = a2 * inv_det
        si[7] = (sm[1] * sm[6] - sm[0] * sm[7]) * inv_det
        si[8] = (sm[0] * sm[4] - sm[1] * sm[3]) * inv_det
        for i in 0..N {
            for c in 0..M {
                var s: float = 0.0
                for j in 0..M { s += ph[i * M + j] * si[j * M + c] }
                kg[i * M + c] = s
            }
        }
        for r in 0..M {
            seed = (seed * 1103515245 + 12345) & 0x7fffffff
            let z: float = float(seed) * (1.0 / 1073741824.0) - 1.0
            var s: float = 0.0
            for j in 0..N { s += h[r * N + j] * x[j] }
            y[r] = z - s
        }
        for i in 0..N {
            var s: float = x[i]
            for r in 0..M { s += kg[i * M + r] * y[r] }
            x[i] = s
        }
        for i in 0..N {
            for j in 0..N {
                var s: float = 0.0
                for r in 0..M { s += kg[i * M + r] * hp[r * N + j] }
                p[i * N + j] -= s
            }
        }
    }
    var trace: float = 0.0
    var xs: float = 0.0
    for i in 0..N {
        trace += p[i * N + i]
        xs += x[i]
    }
    print(f"{trace:.9f} {xs:.9f}")
    return 0
}
