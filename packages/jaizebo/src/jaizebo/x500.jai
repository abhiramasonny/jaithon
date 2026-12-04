#: The PX4 `x500` quadcopter as Gazebo Harmonic simulates it: links, rotors, motor model constants
#: and the parameter vector the compiled physics step reads.
import std.math as math

pub const DT: float = 0.004
pub const GRAVITY: float = 9.8
pub const BASE_MASS: float = 2.0
pub const BASE_IXX: float = 0.02166666666666667
pub const BASE_IYY: float = 0.02166666666666667
pub const BASE_IZZ: float = 0.04000000000000001
pub const ROTOR_MASS: float = 0.016076923076923075
pub const ROTOR_IXX: float = 3.8464910483993325e-07
pub const ROTOR_IYY: float = 2.6115851691700804e-05
pub const ROTOR_IZZ: float = 2.649858234714004e-05
pub const ARM: float = 0.174
pub const ROTOR_Z: float = 0.06
pub const TIME_CONSTANT_UP: float = 0.0125
pub const TIME_CONSTANT_DOWN: float = 0.025
pub const MAX_ROT_VELOCITY: float = 1000.0
pub const MOTOR_CONSTANT: float = 8.54858e-06
pub const MOMENT_CONSTANT: float = 0.016
pub const ROTOR_DRAG: float = 8.06428e-05
pub const ROLLING_MOMENT: float = 1e-06
pub const SLOWDOWN: float = 10.0
pub const IDLE_SPEED: float = 150.0
pub const FULL_SPEED: float = 1000.0
pub const SPAWN_Z: float = 0.24
pub const FRICTION: float = 1.0
pub const ERP: float = 0.01
pub const MAX_ERROR_VELOCITY: float = 0.001
#: Skid bar bottom: the lowest collision point below the `base_link` origin.
pub const SKID_DEPTH: float = 0.227
pub const SKID_HALF_LENGTH: float = 0.125
pub const SKID_Y: float = 0.132

#: Rotor `i` position in `base_link` (FLU), and its turning direction (+1 ccw, -1 cw).
pub let ROTOR_XY: list[list[float]] = [[ARM, -ARM], [-ARM, ARM], [ARM, ARM], [-ARM, -ARM]]
pub let ROTOR_DIR: list[float] = [1.0, 1.0, -1.0, -1.0]

pub const P_MASS: int = 0
pub const P_IXX: int = 1
pub const P_IYY: int = 2
pub const P_IZZ: int = 3
pub const P_G: int = 4
pub const P_DT: int = 5
pub const P_KF: int = 6
pub const P_KM: int = 7
pub const P_CD: int = 8
pub const P_CR: int = 9
pub const P_AUP: int = 10
pub const P_ADN: int = 11
pub const P_WMAX: int = 12
pub const P_SLOW: int = 13
pub const P_IROT: int = 14
pub const P_ORIGIN_Z: int = 15
pub const P_MU: int = 16
pub const P_ERP: int = 17
pub const P_MAX_ERV: int = 18
pub const P_ROTORS: int = 20
pub const P_CONTACTS: int = 40
pub const N_CONTACTS: int = 4
#: Wind velocity (ENU, m/s), zero by default; gz's `<wind><linear_velocity>`.
pub const P_WIND: int = 52
pub const P_SIZE: int = 55

#: Height of the composite centre of mass above the `base_link` origin (rotors included).
pub fn com_height() -> float {
    let total = BASE_MASS + 4.0 * ROTOR_MASS
    return 4.0 * ROTOR_MASS * ROTOR_Z / total
}

#: Composite principal inertia about the centre of mass, rotors rigid at zero spin angle.
pub fn composite_inertia() -> list[float] {
    let c = com_height()
    var ixx = BASE_IXX + BASE_MASS * c * c
    var iyy = BASE_IYY + BASE_MASS * c * c
    var izz = BASE_IZZ
    for xy in ROTOR_XY {
        let dz = ROTOR_Z - c
        ixx += ROTOR_IXX + ROTOR_MASS * (xy[1] * xy[1] + dz * dz)
        iyy += ROTOR_IYY + ROTOR_MASS * (xy[0] * xy[0] + dz * dz)
        izz += ROTOR_IZZ + ROTOR_MASS * (xy[0] * xy[0] + xy[1] * xy[1])
    }
    return [ixx, iyy, izz]
}

#: The parameter vector for `physics.step`: mass properties, motor model, geometry, contact.
pub fn params() -> list[float] {
    let p: list[float] = [0.0] * P_SIZE
    let c = com_height()
    let inertia = composite_inertia()
    p[P_MASS] = BASE_MASS + 4.0 * ROTOR_MASS
    p[P_IXX] = inertia[0]
    p[P_IYY] = inertia[1]
    p[P_IZZ] = inertia[2]
    p[P_G] = GRAVITY
    p[P_DT] = DT
    p[P_KF] = MOTOR_CONSTANT
    p[P_KM] = MOMENT_CONSTANT
    p[P_CD] = ROTOR_DRAG
    p[P_CR] = ROLLING_MOMENT
    p[P_AUP] = math.exp(-DT / TIME_CONSTANT_UP)
    p[P_ADN] = math.exp(-DT / TIME_CONSTANT_DOWN)
    p[P_WMAX] = MAX_ROT_VELOCITY
    p[P_SLOW] = SLOWDOWN
    p[P_IROT] = ROTOR_IZZ
    p[P_ORIGIN_Z] = -c
    p[P_MU] = FRICTION
    p[P_ERP] = ERP
    p[P_MAX_ERV] = MAX_ERROR_VELOCITY
    for i in 0..4 {
        p[P_ROTORS + 4 * i] = ROTOR_XY[i][0]
        p[P_ROTORS + 4 * i + 1] = ROTOR_XY[i][1]
        p[P_ROTORS + 4 * i + 2] = ROTOR_Z - c
        p[P_ROTORS + 4 * i + 3] = ROTOR_DIR[i]
    }
    let corners = [
        [SKID_HALF_LENGTH, SKID_Y],
        [-SKID_HALF_LENGTH, SKID_Y],
        [-SKID_HALF_LENGTH, -SKID_Y],
        [SKID_HALF_LENGTH, -SKID_Y],
    ]
    for j in 0..N_CONTACTS {
        p[P_CONTACTS + 3 * j] = corners[j][0]
        p[P_CONTACTS + 3 * j + 1] = corners[j][1]
        p[P_CONTACTS + 3 * j + 2] = -SKID_DEPTH - c
    }
    return p
}

#: Wind (ENU, m/s) and ground elevation (m) of the PX4 gz world `name`: `default` or `windy`.
pub fn world_settings(name: str) -> (list[float], float) {
    if name == "default" { return ([0.0, 0.0, 0.0], 488.0) }
    if name == "windy" { return ([5.0, 2.0, 0.0], 0.0) }
    throw ValueError(f"unknown world {name}: expected default or windy")
}

#: Rotor speed command (rad/s) for a normalized PX4 motor output `m`, as `SIM_GZ_EC_MIN/MAX` map it.
pub fn motor_speed(m: float, armed: bool) -> float {
    if not armed { return 0.0 }
    let u = if m != m { 0.0 } else { min(max(m, 0.0), 1.0) }
    return IDLE_SPEED + (FULL_SPEED - IDLE_SPEED) * u
}
