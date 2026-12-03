#: vsc category=numeric typed=yes
#: C-parity matmul4: compose 4x4 homogeneous transforms (row-major flat list[float]).
const ITERS: int = 60_000_000

@compile
fn mul4(a: list[float], ao: int, b: list[float], bo: int, out: list[float]) -> void {
    for i in 0..4 {
        for j in 0..4 {
            var s: float = 0.0
            for k in 0..4 { s += a[ao + i * 4 + k] * b[bo + k * 4 + j] }
            out[i * 4 + j] = s
        }
    }
}

@compile
fn main() -> int {
    var t: list[float] = [0.0] * 128
    for m in 0..8 {
        let ang: float = 0.01 * float(m + 1)
        let c: float = 1.0 - ang * ang * 0.5
        let s: float = ang - ang * ang * ang / 6.0
        let o: int = m * 16
        t[o] = c
        t[o + 1] = -s
        t[o + 4] = s
        t[o + 5] = c
        t[o + 10] = 1.0
        t[o + 15] = 1.0
        t[o + 3] = 0.001 * float(m)
        t[o + 7] = 0.002
        t[o + 11] = -0.001 * float(m)
    }
    var cur: list[float] = [0.0] * 16
    var tmp: list[float] = [0.0] * 16
    for i in 0..4 { cur[i * 4 + i] = 1.0 }
    for it in 0..ITERS {
        mul4(t, (it & 7) * 16, cur, 0, tmp)
        for i in 0..16 { cur[i] = tmp[i] }
    }
    var sum: float = 0.0
    for i in 0..16 { sum += cur[i] * float(i + 1) }
    print(f"{sum:.9f}")
    return 0
}
