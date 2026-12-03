#: Passive and actuator forces, and the semi-implicit position update (MuJoCo's Euler and implicitfast integrators).
from std.math import sqrt
from .fmath import fsin, fcos

#: Spring, damper and actuator forces into `qfrc_smooth` (= passive + actuator + applied - bias), and the
#: per-dof implicit damping `extra` (h times the velocity derivative the integrator treats implicitly).
@compile
pub fn smooth_forces(
    nv: int,
    njnt: int,
    nu: int,
    integrator: int,
    eulerdamp: bool,
    h: float,
    jnt_type: list[int],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    jnt_stiffness: list[float],
    jnt_springref: list[float],
    dof_damping: list[float],
    actuator_jnt: list[int],
    actuator_ctrllimited: list[int],
    actuator_forcelimited: list[int],
    actuator_gear: list[float],
    actuator_ctrlrange: list[float],
    actuator_forcerange: list[float],
    actuator_gain: list[float],
    actuator_bias: list[float],
    qpos: list[float],
    qvel: list[float],
    ctrl: list[float],
    qfrc_bias: list[float],
    qfrc_applied: list[float],
    qfrc_passive: list[float],
    qfrc_actuator: list[float],
    actuator_force: list[float],
    qfrc_smooth: list[float],
    extra: list[float]
) -> void {
    for d in 0..nv {
        qfrc_passive[d] = -dof_damping[d] * qvel[d]
        qfrc_actuator[d] = 0.0
        extra[d] = if integrator == 3 or eulerdamp { h * dof_damping[d] } else { 0.0 }
    }
    for j in 0..njnt {
        let t = jnt_type[j]
        let k = jnt_stiffness[j]
        if k != 0.0 and t >= 2 {
            let d = jnt_dofadr[j]
            qfrc_passive[d] -= k * (qpos[jnt_qposadr[j]] - jnt_springref[j])
        }
    }
    for a in 0..nu {
        let j = actuator_jnt[a]
        let d = jnt_dofadr[j]
        let gear = actuator_gear[a]
        var c = ctrl[a]
        if actuator_ctrllimited[a] != 0 {
            c = min(max(c, actuator_ctrlrange[2 * a]), actuator_ctrlrange[2 * a + 1])
        }
        let b2 = actuator_bias[3 * a + 2]
        var f = actuator_gain[a] * c + actuator_bias[3 * a] + actuator_bias[3 * a + 1] * gear * qpos[jnt_qposadr[j]] +
            b2 * gear * qvel[d]
        if actuator_forcelimited[a] != 0 {
            f = min(max(f, actuator_forcerange[2 * a]), actuator_forcerange[2 * a + 1])
        }
        actuator_force[a] = f
        qfrc_actuator[d] += gear * f
        if integrator == 3 { extra[d] -= h * gear * gear * b2 }
    }
    for d in 0..nv {
        qfrc_smooth[d] = qfrc_passive[d] + qfrc_actuator[d] + qfrc_applied[d] - qfrc_bias[d]
    }
}

#: `qvel += h qacc`, then integrate positions (quaternions by the exponential map in the local frame).
@compile
pub fn advance(
    nv: int,
    njnt: int,
    h: float,
    jnt_type: list[int],
    jnt_qposadr: list[int],
    jnt_dofadr: list[int],
    qacc: list[float],
    qvel: list[float],
    qpos: list[float]
) -> void {
    for d in 0..nv { qvel[d] += h * qacc[d] }
    for j in 0..njnt {
        let t = jnt_type[j]
        var a = jnt_qposadr[j]
        var d = jnt_dofadr[j]
        if t == 0 {
            qpos[a] += h * qvel[d]
            qpos[a + 1] += h * qvel[d + 1]
            qpos[a + 2] += h * qvel[d + 2]
            a += 3
            d += 3
        }
        if t <= 1 {
            let wx = qvel[d]
            let wy = qvel[d + 1]
            let wz = qvel[d + 2]
            let n = sqrt(wx * wx + wy * wy + wz * wz)
            var qw = qpos[a]
            var qx = qpos[a + 1]
            var qy = qpos[a + 2]
            var qz = qpos[a + 3]
            let qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            qw = qw / qn
            qx = qx / qn
            qy = qy / qn
            qz = qz / qn
            if n > 1e-15 {
                let half = 0.5 * h * n
                let s = fsin(half) / n
                let cw = fcos(half)
                let cx = wx * s
                let cy = wy * s
                let cz = wz * s
                let nw = qw * cw - qx * cx - qy * cy - qz * cz
                let nx = qw * cx + qx * cw + qy * cz - qz * cy
                let ny = qw * cy - qx * cz + qy * cw + qz * cx
                let nz = qw * cz + qx * cy - qy * cx + qz * cw
                let m = sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
                qw = nw / m
                qx = nx / m
                qy = ny / m
                qz = nz / m
            }
            qpos[a] = qw
            qpos[a + 1] = qx
            qpos[a + 2] = qy
            qpos[a + 3] = qz
        } else {
            qpos[a] += h * qvel[d]
        }
    }
}
