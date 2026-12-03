#: vsc category=numeric typed=yes
#: RK4 integration of a 12-state quadrotor (position, velocity, euler angles, body rates) under a PD tracking controller.
from std.math import sin, cos

const STEPS: int = 4500000
const DT: float = 0.002
const MASS: float = 1.2
const G: float = 9.81
const IX: float = 0.0123
const IY: float = 0.0123
const IZ: float = 0.0224
const KD: float = 0.05

@compile
fn deriv(x: list[float], u: list[float], out: list[float]) -> void {
    let sph: float = sin(x[6])
    let cph: float = cos(x[6])
    let sth: float = sin(x[7])
    let cth: float = cos(x[7])
    let sps: float = sin(x[8])
    let cps: float = cos(x[8])
    let p: float = x[9]
    let q: float = x[10]
    let r: float = x[11]
    let t: float = u[0] / MASS
    out[0] = x[3]
    out[1] = x[4]
    out[2] = x[5]
    out[3] = (cph * sth * cps + sph * sps) * t - KD * x[3]
    out[4] = (cph * sth * sps - sph * cps) * t - KD * x[4]
    out[5] = cph * cth * t - G - KD * x[5]
    let qr: float = q * sph + r * cph
    out[6] = p + qr * (sth / cth)
    out[7] = q * cph - r * sph
    out[8] = qr / cth
    out[9] = (u[1] - (IZ - IY) * q * r) / IX
    out[10] = (u[2] - (IX - IZ) * p * r) / IY
    out[11] = (u[3] - (IY - IX) * p * q) / IZ
}

@compile
fn control(x: list[float], t: float, u: list[float]) -> void {
    let xt: float = cos(t)
    let yt: float = sin(t)
    let ax: float = 2.0 * (xt - x[0]) - 2.5 * x[3]
    let ay: float = 2.0 * (yt - x[1]) - 2.5 * x[4]
    let sps: float = sin(x[8])
    let cps: float = cos(x[8])
    var phd: float = (ax * sps - ay * cps) / G
    var thd: float = (ax * cps + ay * sps) / G
    if phd > 0.5 { phd = 0.5 }
    if phd < -0.5 { phd = -0.5 }
    if thd > 0.5 { thd = 0.5 }
    if thd < -0.5 { thd = -0.5 }
    u[0] = MASS * G + 8.0 * (1.0 + 0.2 * sin(0.5 * t) - x[2]) - 4.0 * x[5]
    u[1] = IX * (30.0 * (phd - x[6]) - 8.0 * x[9])
    u[2] = IY * (30.0 * (thd - x[7]) - 8.0 * x[10])
    u[3] = IZ * (5.0 * (0.0 - x[8]) - 3.0 * x[11])
}

@compile
fn simulate(x: list[float], steps: int) -> void {
    var u: list[float] = [0.0] * 4
    var k1: list[float] = [0.0] * 12
    var k2: list[float] = [0.0] * 12
    var k3: list[float] = [0.0] * 12
    var k4: list[float] = [0.0] * 12
    var tmp: list[float] = [0.0] * 12
    for s in 0..steps {
        let t: float = float(s) * DT * 0.5
        control(x, t, u)
        deriv(x, u, k1)
        for i in 0..12 { tmp[i] = x[i] + 0.5 * DT * k1[i] }
        deriv(tmp, u, k2)
        for i in 0..12 { tmp[i] = x[i] + 0.5 * DT * k2[i] }
        deriv(tmp, u, k3)
        for i in 0..12 { tmp[i] = x[i] + DT * k3[i] }
        deriv(tmp, u, k4)
        for i in 0..12 { x[i] = x[i] + DT / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) }
    }
}

fn main() -> int {
    var x: list[float] = [0.0] * 12
    x[0] = 0.5
    x[2] = 0.2
    simulate(x, STEPS)
    var s: float = 0.0
    for i in 0..12 { s += x[i] * float(i + 1) }
    print(f"{x[0]:.9g} {x[1]:.9g} {x[2]:.9g}")
    print(f"{s:.9g}")
    return 0
}
