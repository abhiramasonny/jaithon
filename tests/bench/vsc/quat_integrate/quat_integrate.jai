#: vsc category=numeric typed=yes
#: C-parity quaternion integration: q += 0.5 * q * (0, w) * dt, renormalized each step.
from std.math import sqrt

const STEPS: int = 30_000_000

@compile
fn integrate(q: list[float], steps: int, dt: float) -> void {
    var w: float = q[0]
    var x: float = q[1]
    var y: float = q[2]
    var z: float = q[3]
    let h: float = 0.5 * dt
    for k in 0..steps {
        let ox: float = 1.0 + float(k & 7) * 0.125
        let oy: float = 0.5 - float((k >> 3) & 7) * 0.0625
        let oz: float = 0.25 + float((k >> 6) & 3) * 0.25
        let nw: float = w + h * (-x * ox - y * oy - z * oz)
        let nx: float = x + h * (w * ox + y * oz - z * oy)
        let ny: float = y + h * (w * oy + z * ox - x * oz)
        let nz: float = z + h * (w * oz + x * oy - y * ox)
        let inv: float = 1.0 / sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
        w = nw * inv
        x = nx * inv
        y = ny * inv
        z = nz * inv
    }
    q[0] = w
    q[1] = x
    q[2] = y
    q[3] = z
}

@compile
fn main() -> int {
    var q: list[float] = [1.0, 0.0, 0.0, 0.0]
    integrate(q, STEPS, 0.001)
    print(f"{q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}")
    return 0
}
