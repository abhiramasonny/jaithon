#: vsc category=numeric typed=yes
#: Extended Kalman filter, 24 states and 6 measurements: dense predict (F P F^T + Q) and update (gain via Gauss-Jordan), repeated.
const NS: int = 24
const NM: int = 6
const STEPS: int = 60000

@compile
fn mm(a: list[float], b: list[float], c: list[float], n1: int, n2: int, n3: int) -> void {
    for i in 0..n1 * n3 { c[i] = 0.0 }
    for i in 0..n1 {
        for k in 0..n2 {
            let aik: float = a[i * n2 + k]
            for j in 0..n3 { c[i * n3 + j] += aik * b[k * n3 + j] }
        }
    }
}

@compile
fn mmt(a: list[float], b: list[float], c: list[float], n1: int, n2: int, n3: int) -> void {
    for i in 0..n1 {
        for j in 0..n3 {
            var s: float = 0.0
            for k in 0..n2 { s += a[i * n2 + k] * b[j * n2 + k] }
            c[i * n3 + j] = s
        }
    }
}

@compile
fn invert(s: list[float], inv: list[float], n: int) -> void {
    for i in 0..n * n { inv[i] = 0.0 }
    for i in 0..n { inv[i * n + i] = 1.0 }
    for c in 0..n {
        let p: float = 1.0 / s[c * n + c]
        for j in 0..n {
            s[c * n + j] *= p
            inv[c * n + j] *= p
        }
        for r in 0..n {
            if r != c {
                let f: float = s[r * n + c]
                for j in 0..n {
                    s[r * n + j] -= f * s[c * n + j]
                    inv[r * n + j] -= f * inv[c * n + j]
                }
            }
        }
    }
}

@compile
fn run(steps: int) -> float {
    var f: list[float] = [0.0] * (NS * NS)
    var h: list[float] = [0.0] * (NM * NS)
    var p: list[float] = [0.0] * (NS * NS)
    var x: list[float] = [0.0] * NS
    var xn: list[float] = [0.0] * NS
    var z: list[float] = [0.0] * NM
    var t1: list[float] = [0.0] * (NS * NS)
    var pht: list[float] = [0.0] * (NS * NM)
    var s: list[float] = [0.0] * (NM * NM)
    var sinv: list[float] = [0.0] * (NM * NM)
    var k: list[float] = [0.0] * (NS * NM)
    var kh: list[float] = [0.0] * (NS * NS)
    for i in 0..NS {
        for j in 0..NS {
            var d: int = i - j
            if d < 0 { d = -d }
            f[i * NS + j] = 0.002 * float((i * 3 + j * 5) % 7 - 3) / float(1 + d)
        }
        f[i * NS + i] += 1.0
        p[i * NS + i] = 1.0
    }
    for i in 0..NM {
        h[i * NS + i * 4] = 1.0
        h[i * NS + i * 4 + 1] = 0.5
    }
    var check: float = 0.0
    for step in 0..steps {
        for i in 0..NS {
            var acc: float = 0.0
            for j in 0..NS { acc += f[i * NS + j] * x[j] }
            xn[i] = acc
        }
        for i in 0..NS { x[i] = xn[i] }
        mm(f, p, t1, NS, NS, NS)
        mmt(t1, f, p, NS, NS, NS)
        for i in 0..NS { p[i * NS + i] += 0.0001 }
        mmt(p, h, pht, NS, NS, NM)
        mm(h, pht, s, NM, NS, NM)
        for i in 0..NM { s[i * NM + i] += 0.25 }
        invert(s, sinv, NM)
        mm(pht, sinv, k, NS, NM, NM)
        for i in 0..NM { z[i] = float((step * 7 + i * 13) % 100) / 100.0 }
        for i in 0..NM {
            var hx: float = 0.0
            for j in 0..NS { hx += h[i * NS + j] * x[j] }
            z[i] = z[i] - hx
        }
        for i in 0..NS {
            var acc: float = 0.0
            for j in 0..NM { acc += k[i * NM + j] * z[j] }
            x[i] += acc
        }
        mm(k, h, kh, NS, NM, NS)
        mm(kh, p, t1, NS, NS, NS)
        for i in 0..NS * NS { p[i] -= t1[i] }
        for i in 0..NS {
            for j in i + 1..NS {
                let m: float = 0.5 * (p[i * NS + j] + p[j * NS + i])
                p[i * NS + j] = m
                p[j * NS + i] = m
            }
        }
        check += x[0] + x[NS - 1]
    }
    var tr: float = 0.0
    for i in 0..NS { tr += p[i * NS + i] }
    return check + tr
}

fn main() -> int {
    print(f"{run(STEPS):.9g}")
    return 0
}
