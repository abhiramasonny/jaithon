#: vsc category=numeric typed=yes
#: C-parity rigid bodies: 1024 bodies, stride 13 (pos3 vel3 quat4 angvel3), semi-implicit Euler.
from std.math import sqrt

const BODIES: int = 1024
const STRIDE: int = 13
const STEPS: int = 72_000

@compile
fn init(s: list[float]) -> void {
    for i in 0..BODIES {
        let o: int = i * STRIDE
        s[o] = float(i % 32) * 0.5
        s[o + 1] = 2.0 + float(i % 17)
        s[o + 2] = float(i // 32) * 0.5
        s[o + 3] = float(i % 5) * 0.25 - 0.5
        s[o + 4] = float(i % 7) * 0.5
        s[o + 5] = float(i % 3) * 0.25 - 0.25
        s[o + 6] = 1.0
        s[o + 7] = 0.0
        s[o + 8] = 0.0
        s[o + 9] = 0.0
        s[o + 10] = float(i % 11) * 0.3 - 1.5
        s[o + 11] = float(i % 13) * 0.25 - 1.5
        s[o + 12] = float(i % 9) * 0.2 - 0.8
    }
}

@compile
fn step(s: list[float], dt: float) -> void {
    let h: float = 0.5 * dt
    for i in 0..BODIES {
        let o: int = i * STRIDE
        s[o + 4] -= 9.81 * dt
        s[o] += s[o + 3] * dt
        s[o + 1] += s[o + 4] * dt
        s[o + 2] += s[o + 5] * dt
        let w: float = s[o + 6]
        let x: float = s[o + 7]
        let y: float = s[o + 8]
        let z: float = s[o + 9]
        let ox: float = s[o + 10]
        let oy: float = s[o + 11]
        let oz: float = s[o + 12]
        let nw: float = w + h * (-x * ox - y * oy - z * oz)
        let nx: float = x + h * (w * ox + y * oz - z * oy)
        let ny: float = y + h * (w * oy + z * ox - x * oz)
        let nz: float = z + h * (w * oz + x * oy - y * ox)
        let inv: float = 1.0 / sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
        s[o + 6] = nw * inv
        s[o + 7] = nx * inv
        s[o + 8] = ny * inv
        s[o + 9] = nz * inv
        if s[o + 1] < 0.0 {
            s[o + 1] = 0.0
            if s[o + 4] < 0.0 { s[o + 4] = -s[o + 4] * 0.5 }
            s[o + 3] *= 0.99
            s[o + 5] *= 0.99
            s[o + 10] *= 0.999
            s[o + 11] *= 0.999
            s[o + 12] *= 0.999
        }
    }
}

@compile
fn main() -> int {
    var s: list[float] = [0.0] * (BODIES * STRIDE)
    init(s)
    for _k in 0..STEPS { step(s, 0.002) }
    var sum: float = 0.0
    for i in 0..BODIES * STRIDE { sum += s[i] * float(i % 7 + 1) }
    print(f"{sum:.9f}")
    return 0
}
