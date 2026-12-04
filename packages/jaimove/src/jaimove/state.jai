#: RobotState: values of every variable of a model, link transforms computed on demand, group access,
#: the geometric Jacobian, random states within bounds, distance and interpolation, as MoveIt's.
from std.math import sqrt, atan2
from std.random import Random
from .model import RobotModel, JointModelGroup, ModelError
from .kernels import FIXED, REVOLUTE, CONTINUOUS, PRISMATIC, PLANAR, FLOATING

let _PI = 3.14159265358979323846

#: Rotation vector (axis times angle) of the rotation `r` (12-float transform at `o`, rotation part).
pub fn rotation_vector_of(r: list[float], o: int) -> list[float] {
    let tr = r[o] + r[o + 5] + r[o + 10]
    var c = (tr - 1.0) / 2.0
    if c > 1.0 { c = 1.0 }
    if c < -1.0 { c = -1.0 }
    let x = r[o + 9] - r[o + 6]
    let y = r[o + 2] - r[o + 8]
    let z = r[o + 4] - r[o + 1]
    let s = sqrt(x * x + y * y + z * z) / 2.0
    let angle = atan2(s, c)
    if s > 1e-9 { return [x, y, z].map(|v| v / (2.0 * s) * angle) }
    if c > 0.0 { return [x / 2.0, y / 2.0, z / 2.0] }
    let xx = sqrt(max(0.0, (r[o] + 1.0) / 2.0))
    let yy = sqrt(max(0.0, (r[o + 5] + 1.0) / 2.0))
    let zz = sqrt(max(0.0, (r[o + 10] + 1.0) / 2.0))
    let sy = if r[o + 1] < 0.0 { -1.0 } else { 1.0 }
    let sz = if r[o + 2] < 0.0 { -1.0 } else { 1.0 }
    return [xx * _PI, sy * yy * _PI, sz * zz * _PI]
}

#: The 6-vector error (position, then rotation vector) taking 12-float pose `a` to `b`, in the base frame.
pub fn pose_error(a: list[float], ao: int, b: list[float], bo: int) -> list[float] {
    var rel: list[float] = [0.0] * 12
    for r in 0..3 {
        for c in 0..3 {
            rel[4 * r + c] = b[bo + 4 * r] * a[ao + 4 * c] +
                b[bo + 4 * r + 1] * a[ao + 4 * c + 1] +
                b[bo + 4 * r + 2] * a[ao + 4 * c + 2]
        }
    }
    let w = rotation_vector_of(rel, 0)
    return [b[bo + 3] - a[ao + 3], b[bo + 7] - a[ao + 7], b[bo + 11] - a[ao + 11], w[0], w[1], w[2]]
}

#: All variable values of a model, with link transforms recomputed when read after a change.
pub class RobotState {
    pub let model: RobotModel
    pub var positions: list[float]
    pub var velocities: list[float]
    pub var accelerations: list[float]
    var links: list[float]
    var dirty: bool

    pub fn init(self, model: RobotModel, positions: list[float]? = null) {
        self.model = model
        self.positions = positions ?? model.default_positions()
        self.velocities = [0.0] * self.positions.len()
        self.accelerations = [0.0] * self.positions.len()
        self.links = [0.0] * (12 * model.links.len())
        self.dirty = true
    }

    #: A copy.
    pub fn copy(self) -> RobotState {
        let s = RobotState(self.model, self.positions.slice(0, self.positions.len()))
        s.velocities = self.velocities.slice(0, self.velocities.len())
        s.accelerations = self.accelerations.slice(0, self.accelerations.len())
        return s
    }

    #: Set variable `name`.
    pub fn set_variable(self, name: str, value: float) -> void {
        self.positions[self.model.variable_index[name]] = value
        self.dirty = true
    }

    #: Value of variable `name`.
    pub fn variable(self, name: str) -> float {
        return self.positions[self.model.variable_index[name]]
    }

    #: Set every variable at once.
    pub fn set_positions(self, values: list[float]) -> void {
        self.positions = values.slice(0, values.len())
        self.dirty = true
    }

    #: Set the active variables of `group` (in the group's order).
    pub fn set_group_positions(self, group: JointModelGroup, values: list[float]) -> void {
        if values.len() != group.variable_indices.len() {
            throw ModelError(
                f"{group.name} has {group.variable_indices.len()} variables, got {values.len()}"
            )
        }
        for (i, v) in group.variable_indices.enumerate() { self.positions[v] = values[i] }
        self.dirty = true
    }

    #: The active variables of `group`.
    pub fn group_positions(self, group: JointModelGroup) -> list[float] {
        return group.variable_indices.map(|v| self.positions[v])
    }

    #: Set the group to its SRDF state `name`.
    pub fn set_named_target(self, group: JointModelGroup, name: str) -> void {
        let values = group.states.get(name) ?? (throw ModelError(f"group '{group.name}' has no state '{name}'"))
        for (j, v) in values.items() {
            if self.model.variable_index.has(j) { self.positions[self.model.variable_index[j]] = v }
        }
        self.dirty = true
    }

    #: Recompute link transforms if needed.
    pub fn update(self) -> void {
        if self.dirty {
            self.model.link_transforms(self.positions, self.links)
            self.dirty = false
        }
    }

    #: All link transforms (12 floats per link), current.
    pub fn link_transforms(self) -> list[float] {
        self.update()
        return self.links
    }

    #: The 12-float global transform of `link`.
    pub fn global_transform(self, link: str) -> list[float] {
        self.update()
        let i = 12 * self.model.link_index[link]
        return self.links.slice(i, i + 12)
    }

    #: The geometric Jacobian (6 rows: linear then angular, one column per active group variable) of the point
    #: `reference` (in `link`'s frame, default its origin) of `link` (default the group's tip), in the model frame.
    pub fn jacobian(
        self,
        group: JointModelGroup,
        link: str = "",
        reference: list[float] = [0.0, 0.0, 0.0]
    ) -> list[list[float]] {
        self.update()
        let tip = if link == "" { group.tip() } else { link }
        let m = self.model
        let t = 12 * m.link_index[tip]
        let l = self.links
        let px = l[t] * reference[0] + l[t + 1] * reference[1] + l[t + 2] * reference[2] + l[t + 3]
        let py = l[t + 4] * reference[0] +
            l[t + 5] * reference[1] +
            l[t + 6] * reference[2] +
            l[t + 7]
        let pz = l[t + 8] * reference[0] +
            l[t + 9] * reference[1] +
            l[t + 10] * reference[2] +
            l[t + 11]
        var on_path: dict[str, bool] = {}
        var at = tip
        while true {
            let pj = m.links[m.link_index[at]].parent_joint
            if pj == "" { break }
            on_path[pj] = true
            at = m.joints[m.joint_index[pj]].parent_link
        }
        var jac: list[list[float]] = []
        for r in 0..6 { jac.push([0.0] * group.variable_indices.len()) }
        for (c, name) in group.active_joints.enumerate() {
            if not on_path.has(name) { continue }
            let j = m.joints[m.joint_index[name]]
            let f = 12 * m.link_index[j.child_link]
            let ax = l[f] * j.axis[0] + l[f + 1] * j.axis[1] + l[f + 2] * j.axis[2]
            let ay = l[f + 4] * j.axis[0] + l[f + 5] * j.axis[1] + l[f + 6] * j.axis[2]
            let az = l[f + 8] * j.axis[0] + l[f + 9] * j.axis[1] + l[f + 10] * j.axis[2]
            if j.kind == PRISMATIC {
                jac[0][c] = ax
                jac[1][c] = ay
                jac[2][c] = az
            } elif j.kind == REVOLUTE or j.kind == CONTINUOUS {
                let dx = px - l[f + 3]
                let dy = py - l[f + 7]
                let dz = pz - l[f + 11]
                jac[0][c] = ay * dz - az * dy
                jac[1][c] = az * dx - ax * dz
                jac[2][c] = ax * dy - ay * dx
                jac[3][c] = ax
                jac[4][c] = ay
                jac[5][c] = az
            }
        }
        return jac
    }

    #: Random values for `group`'s variables, uniform within their position bounds (continuous in -pi..pi).
    pub fn set_to_random(self, group: JointModelGroup, rng: Random) -> void {
        for v in group.variable_indices {
            let b = self.model.variable_bounds[v]
            self.positions[v] = rng.float_range(b.min_position, b.max_position)
        }
        self.dirty = true
    }

    #: Whether every variable of `group` is inside its bounds (with `margin`).
    pub fn satisfies_bounds(self, group: JointModelGroup, margin: float = 0.0) -> bool {
        for v in group.variable_indices {
            let b = self.model.variable_bounds[v]
            if b.position_bounded and
                (self.positions[v] < b.min_position - margin or self.positions[v] > b.max_position + margin) {
                return false
            }
        }
        return true
    }

    #: Clamp `group`'s variables into their bounds (continuous joints wrapped into -pi..pi).
    pub fn enforce_bounds(self, group: JointModelGroup) -> void {
        for v in group.variable_indices {
            let b = self.model.variable_bounds[v]
            if b.position_bounded {
                self.positions[v] = max(b.min_position, min(b.max_position, self.positions[v]))
            } elif b.min_position == -_PI and b.max_position == _PI {
                var x = self.positions[v]
                while x > _PI { x -= 2.0 * _PI }
                while x < -_PI { x += 2.0 * _PI }
                self.positions[v] = x
            }
        }
        self.dirty = true
    }

    #: MoveIt's distance between two states over `group`'s variables (sum of absolute differences,
    #: continuous joints the short way round).
    pub fn distance(self, other: RobotState, group: JointModelGroup) -> float {
        var d = 0.0
        for v in group.variable_indices {
            var x = other.positions[v] - self.positions[v]
            let b = self.model.variable_bounds[v]
            if not b.position_bounded and b.min_position == -_PI and b.max_position == _PI {
                while x > _PI { x -= 2.0 * _PI }
                while x < -_PI { x += 2.0 * _PI }
            }
            d += if x < 0.0 { -x } else { x }
        }
        return d
    }

    #: The state `t` of the way from this one to `to` over all variables.
    pub fn interpolate(self, to: RobotState, t: float) -> RobotState {
        var values: list[float] = []
        for i in 0..self.positions.len() {
            values.push(self.positions[i] + (to.positions[i] - self.positions[i]) * t)
        }
        return RobotState(self.model, values)
    }
}
