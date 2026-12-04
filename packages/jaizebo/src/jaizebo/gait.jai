#: A trot controller for MuJoCo-style quadrupeds (Go2, Spot, ANYmal): foot trajectories in a heading frame,
#: Raibert foot placement for speed and lateral balance, body leveling and height feedback, yaw hold, and numeric
#: leg IK on the model's own kinematics; joint PD for torque motors, direct targets for position actuators.
import std.math as math
from .phys.multibody import GEOM_SPHERE, JNT_FREE
from .phys.world import World

class _Leg {
    pub var qadr: list[int]
    pub var dadr: list[int]
    pub var acts: list[int]
    pub var foot: int
    pub var rest: list[float]
    pub var q: list[float]
    pub var offset: float
    pub var touch: list[float]

    fn init(self, offset: float) {
        self.qadr = []
        self.dadr = []
        self.acts = []
        self.foot = -1
        self.rest = [0.0, 0.0, 0.0]
        self.q = []
        self.offset = offset
        self.touch = [0.0, 0.0]
    }
}

fn _frac(x: float) -> float { return x - math.floor(x) }

fn _smooth(x: float) -> float {
    let s = min(1.0, max(0.0, x))
    return s * s * (3.0 - 2.0 * s)
}

#: Trots the robot whose free joint is `root_joint` in `world`; `forward` is +1 when the base frame's +X is the
#: robot's front (-1 for ANYmal, whose base is turned around). Set `speed` (m/s), `gait` (0 stands, 1 trots) and
#: `height` (m), then call `control(t)` before every physics step.
pub class Trot {
    pub let world: World
    pub var speed: float
    pub var gait: float
    pub var height: float
    pub var period: float
    pub var lift: float
    pub var kp: float
    pub var kd: float
    pub var forward: float
    pub var k_speed: float
    pub var k_yaw: float
    pub var k_height: float
    pub var k_level: float
    pub var turn: float
    pub var every: int
    var _kin: World
    var _root: int
    var _legs: list[_Leg]
    var _motor: list[bool]
    var _yaw0: float
    var _tick: int
    var _phase: float
    var _last_t: float

    #: A trot for the robot on free joint `root_joint`, legs found from the actuated joints below it (3 per leg,
    #: in actuator order), feet as each leg's lowest collision sphere in the current pose.
    pub fn init(self, world: World, root_joint: int, forward: float = 1.0) {
        self.world = world
        self.speed = 0.0
        self.gait = 0.0
        self.period = 0.36
        self.lift = 0.07
        self.kp = 70.0
        self.kd = 2.2
        self.forward = forward
        self.k_speed = 0.06
        self.k_yaw = 0.25
        self.k_height = 0.3
        self.k_level = 0.0
        self.turn = 0.0
        self.every = 4
        self._kin = World(world.model)
        self._root = root_joint
        self._legs = []
        self._motor = []
        self._tick = 0
        self._phase = 0.0
        self._last_t = 0.0
        let m = world.model
        let root_body = m.jnt_bodyid[root_joint]
        var acts: list[int] = []
        for a in 0..m.nu {
            let b = m.jnt_bodyid[m.actuator_jnt[a]]
            if m.body_rootid[b] == m.body_rootid[root_body] and
                m.jnt_type[m.actuator_jnt[a]] != JNT_FREE {
                acts.push(a)
            }
        }
        for a in 0..m.nu {
            self._motor.push(m.actuator_gain[a] == 1.0 and m.actuator_bias[3 * a + 1] == 0.0)
        }
        let qa = m.jnt_qposadr[root_joint]
        for i in 0..m.nq { self._kin.qpos[i] = world.qpos[i] }
        self._kin.qpos[qa] = 0.0
        self._kin.qpos[qa + 1] = 0.0
        self._kin.qpos[qa + 2] = 0.0
        self._kin.qpos[qa + 3] = 1.0
        self._kin.qpos[qa + 4] = 0.0
        self._kin.qpos[qa + 5] = 0.0
        self._kin.qpos[qa + 6] = 0.0
        self._kin.sync()
        var k = 0
        while k + 2 < acts.len() {
            let leg = _Leg(0.0)
            for j in 0..3 {
                let jid = m.actuator_jnt[acts[k + j]]
                leg.acts.push(acts[k + j])
                leg.qadr.push(m.jnt_qposadr[jid])
                leg.dadr.push(m.jnt_dofadr[jid])
                leg.q.push(world.qpos[m.jnt_qposadr[jid]])
            }
            let first = m.jnt_bodyid[m.actuator_jnt[acts[k]]]
            var lowest = 1e9
            for g in 0..m.ngeom {
                if m.geom_type[g] != GEOM_SPHERE { continue }
                if m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0 { continue }
                var b = m.geom_bodyid[g]
                var inside = false
                while b > 0 {
                    if b == first { inside = true }
                    b = m.body_parent[b]
                }
                if inside and self._kin.geom_xpos[3 * g + 2] < lowest {
                    lowest = self._kin.geom_xpos[3 * g + 2]
                    leg.foot = g
                }
            }
            let g = leg.foot
            leg.rest = [
                self.forward * self._kin.geom_xpos[3 * g],
                self.forward * self._kin.geom_xpos[3 * g + 1],
                self._kin.geom_xpos[3 * g + 2],
            ]
            self._legs.push(leg)
            k += 3
        }
        for leg in self._legs {
            let front = leg.rest[0] > 0.0
            let left = leg.rest[1] > 0.0
            leg.offset = if front == left { 0.0 } else { 0.5 }
            leg.touch = [leg.rest[0], leg.rest[1]]
        }
        self.height = -self._legs[0].rest[2]
        self._yaw0 = self._yaw()
    }

    fn _yaw(self) -> float {
        let qa = self.world.model.jnt_qposadr[self._root]
        let q = self.world.qpos
        let w = q[qa + 3]
        let x = q[qa + 4]
        let y = q[qa + 5]
        let z = q[qa + 6]
        var yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        if self.forward < 0.0 { yaw += math.PI }
        return yaw
    }

    #: The robot's heading in radians (world yaw of its front).
    pub fn heading(self) -> float { return self._yaw() }

    #: Set the leg position actuators' stiffness `kp` and damping `kd` (motors keep the PD gains `self.kp`, `self.kd`).
    pub fn stiffen(self, kp: float, kd: float) -> void {
        let m = self.world.model
        for leg in self._legs {
            for a in leg.acts {
                if self._motor[a] { continue }
                m.actuator_gain[a] = kp
                m.actuator_bias[3 * a + 1] = -kp
                m.actuator_bias[3 * a + 2] = -kd
            }
        }
    }

    #: Number of legs found.
    pub fn leg_count(self) -> int { return self._legs.len() }

    fn _targets(self, t: float) -> void {
        let w = self.world
        let m = w.model
        let qa = m.jnt_qposadr[self._root]
        let da = m.jnt_dofadr[self._root]
        let qw = w.qpos[qa + 3]
        let qx = w.qpos[qa + 4]
        let qy = w.qpos[qa + 5]
        let qz = w.qpos[qa + 6]
        let yaw = self._yaw()
        let c = math.cos(yaw)
        let s = math.sin(yaw)
        let v_fwd = w.qvel[da] * c + w.qvel[da + 1] * s
        let v_lat = -w.qvel[da] * s + w.qvel[da + 1] * c
        let r = [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qz * qw),
            2.0 * (qx * qz + qy * qw),
            2.0 * (qx * qy + qz * qw),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qx * qw),
            2.0 * (qx * qz - qy * qw),
            2.0 * (qy * qz + qx * qw),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ]
        let hx = [c, s, 0.0]
        let hy = [-s, c, 0.0]
        let dt = max(0.0, t - self._last_t)
        self._last_t = t
        self._phase = _frac(self._phase + dt / self.period * (if self.gait > 0.0 {
            1.0
        } else {
            0.0
        }))
        self._yaw0 += self.turn * dt
        var e = self._yaw0 - yaw
        while e > math.PI { e -= 2.0 * math.PI }
        while e < -math.PI { e += 2.0 * math.PI }
        let z_meas = w.qpos[qa + 2]
        let stride = self.speed * self.period / 2.0
        let want: list[list[float]] = []
        for leg in self._legs {
            let side = if leg.rest[1] > 0.0 { 1.0 } else { -1.0 }
            let st = stride - self.k_yaw * e * side * self.period * self.gait
            let phi = _frac(self._phase + leg.offset)
            var x = leg.rest[0]
            var y = leg.rest[1]
            var z = -self.height
            if self.gait > 0.0 {
                if phi < 0.5 {
                    let u = phi / 0.5
                    x = leg.rest[0] + (leg.touch[0] - leg.rest[0]) * (1.0 - u) - st / 2.0 * u
                    y = leg.rest[1] + (leg.touch[1] - leg.rest[1]) * (1.0 - u)
                } else {
                    let u = (phi - 0.5) / 0.5
                    let tx = leg.rest[0] + st / 2.0 + self.k_speed * (v_fwd - self.speed)
                    let ty = leg.rest[1] + self.k_speed * v_lat
                    let lift_off = leg.rest[0] - st / 2.0
                    x = lift_off + (tx - lift_off) * _smooth(u)
                    y = leg.rest[1] + (ty - leg.rest[1]) * _smooth(u)
                    z += self.lift * self.gait * math.sin(math.PI * u)
                    leg.touch = [tx, ty]
                }
            }
            z -= self.k_height * (self.height - z_meas)
            let pitch_up = r[6] * self.forward
            let roll_left = r[7] * self.forward
            z += self.k_level * (-pitch_up * x + roll_left * y)
            want.push([self.forward * x, self.forward * y, z])
        }
        self._solve(want)
    }

    fn _feet(self) -> list[list[float]] {
        self._kin.sync()
        let gp = self._kin.geom_xpos
        return [[gp[3 * l.foot], gp[3 * l.foot + 1], gp[3 * l.foot + 2]] for l in self._legs]
    }

    fn _solve(self, want: list[list[float]]) -> void {
        let kq = self._kin.qpos
        for _it in 0..3 {
            for leg in self._legs {
                for j in 0..3 { kq[leg.qadr[j]] = leg.q[j] }
            }
            let base = self._feet()
            var jac: list[list[list[float]]] = [[] for _ in 0..self._legs.len()]
            for j in 0..3 {
                for leg in self._legs { kq[leg.qadr[j]] = leg.q[j] + 1e-4 }
                let moved = self._feet()
                for (i, leg) in self._legs.enumerate() {
                    kq[leg.qadr[j]] = leg.q[j]
                    jac[i].push([(moved[i][k] - base[i][k]) / 1e-4 for k in 0..3])
                }
            }
            for (i, leg) in self._legs.enumerate() {
                let e = [want[i][0] - base[i][0], want[i][1] - base[i][1], want[i][2] - base[i][2]]
                let a = jac[i]
                let det = a[0][0] * (a[1][1] * a[2][2] - a[2][1] * a[1][2]) - a[1][0] * (a[0][1] * a[2][2] - a[2][1] * a[0][2]) +
                    a[2][0] * (a[0][1] * a[1][2] - a[1][1] * a[0][2])
                if abs(det) < 1e-9 { continue }
                var dq: list[float] = [0.0, 0.0, 0.0]
                for col in 0..3 {
                    let cols = [a[0], a[1], a[2]]
                    cols[col] = e
                    let d = cols[0][0] * (cols[1][1] * cols[2][2] - cols[2][1] * cols[1][2]) - cols[1][0] * (cols[0][1] * cols[2][2] - cols[2][1] * cols[0][2]) +
                        cols[2][0] * (cols[0][1] * cols[1][2] - cols[1][1] * cols[0][2])
                    dq[col] = d / det
                }
                for j in 0..3 { leg.q[j] += max(-0.3, min(0.3, dq[j])) }
            }
        }
    }

    #: Update the leg targets every `every` calls and write this step's actuator commands.
    pub fn control(self, t: float) -> void {
        if self._tick % self.every == 0 { self._targets(t) }
        self._tick += 1
        let w = self.world
        let m = w.model
        for leg in self._legs {
            for j in 0..3 {
                let a = leg.acts[j]
                if self._motor[a] {
                    let tau = self.kp * (leg.q[j] - w.qpos[leg.qadr[j]]) -
                        self.kd * w.qvel[leg.dadr[j]]
                    w.ctrl[a] = min(
                        m.actuator_ctrlrange[2 * a + 1],
                        max(m.actuator_ctrlrange[2 * a], tau)
                    )
                } else {
                    w.ctrl[a] = leg.q[j]
                }
            }
        }
    }
}
