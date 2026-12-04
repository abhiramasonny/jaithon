#: vsc category=numeric typed=yes
#: C-parity nbody: 5 bodies, flat list[float] layout (x y z vx vy vz mass per body).
from std.math import sqrt

const STEPS: int = 20_000_000
const SOLAR_MASS: float = 39.47841760435743
const DAYS: float = 365.24

@compile
fn energy(p: list[float]) -> float {
    var e: float = 0.0
    for i in 0..5 {
        let a: int = i * 7
        e += 0.5 * p[a + 6] * (p[a + 3] * p[a + 3] + p[a + 4] * p[a + 4] + p[a + 5] * p[a + 5])
        for j in i + 1..5 {
            let b: int = j * 7
            let dx: float = p[a] - p[b]
            let dy: float = p[a + 1] - p[b + 1]
            let dz: float = p[a + 2] - p[b + 2]
            e -= p[a + 6] * p[b + 6] / sqrt(dx * dx + dy * dy + dz * dz)
        }
    }
    return e
}

@compile
fn advance(p: list[float], dt: float) -> void {
    for i in 0..5 {
        let a: int = i * 7
        for j in i + 1..5 {
            let b: int = j * 7
            let dx: float = p[a] - p[b]
            let dy: float = p[a + 1] - p[b + 1]
            let dz: float = p[a + 2] - p[b + 2]
            let d2: float = dx * dx + dy * dy + dz * dz
            let mag: float = dt / (d2 * sqrt(d2))
            p[a + 3] -= dx * p[b + 6] * mag
            p[a + 4] -= dy * p[b + 6] * mag
            p[a + 5] -= dz * p[b + 6] * mag
            p[b + 3] += dx * p[a + 6] * mag
            p[b + 4] += dy * p[a + 6] * mag
            p[b + 5] += dz * p[a + 6] * mag
        }
    }
    for i in 0..5 {
        let a: int = i * 7
        p[a] += dt * p[a + 3]
        p[a + 1] += dt * p[a + 4]
        p[a + 2] += dt * p[a + 5]
    }
}

@compile
fn main() -> int {
    var p: list[float] = [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        SOLAR_MASS,
        4.84143144246472090,
        -1.16032004402742839,
        -0.103622044471123109,
        0.00166007664274403694 * DAYS,
        0.00769901118419740425 * DAYS,
        -0.0000690460016972063023 * DAYS,
        0.000954791938424326609 * SOLAR_MASS,
        8.34336671824457987,
        4.12479856412430479,
        -0.403523417114321381,
        -0.00276742510726862411 * DAYS,
        0.00499852801234917238 * DAYS,
        0.0000230417297573763929 * DAYS,
        0.000285885980666130812 * SOLAR_MASS,
        12.8943695621391310,
        -15.1111514016986312,
        -0.223307578892655734,
        0.00296460137564761618 * DAYS,
        0.00237847173959480950 * DAYS,
        -0.0000296589568540237556 * DAYS,
        0.0000436624404335156298 * SOLAR_MASS,
        15.3796971148509165,
        -25.9193146099879641,
        0.179258772950371181,
        0.00268067772490389322 * DAYS,
        0.00162824170038242295 * DAYS,
        -0.0000951592254519715870 * DAYS,
        0.0000515138902046611451 * SOLAR_MASS,
    ]
    var px: float = 0.0
    var py: float = 0.0
    var pz: float = 0.0
    for i in 0..5 {
        px += p[i * 7 + 3] * p[i * 7 + 6]
        py += p[i * 7 + 4] * p[i * 7 + 6]
        pz += p[i * 7 + 5] * p[i * 7 + 6]
    }
    p[3] = -px / SOLAR_MASS
    p[4] = -py / SOLAR_MASS
    p[5] = -pz / SOLAR_MASS
    print(f"{energy(p):.9f}")
    for _s in 0..STEPS { advance(p, 0.01) }
    print(f"{energy(p):.9f}")
    return 0
}
