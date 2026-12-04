#: kinematics_interface: the differential kinematics plugin API the admittance controller loads, and
#: `kinematics_interface_kdl/KinematicsInterfaceKDL` on jaiROS's URDF chain, plus a position IK solver.
from std.math import sqrt, atan2
from ..node import Node
from ..urdf.parser import parse as parse_urdf
from ..urdf.model import Robot, Joint
from ..urdf.kinematics import joint_transform
from ..tf2.math import Transform, Vector3, Quaternion

let _plugins: dict[str, any] = {}

#: Make `cls` loadable as kinematics plugin `name` (`package/Class`).
pub fn register_kinematics(name: str, cls: any) -> void { _plugins[name] = cls }

#: A new instance of kinematics plugin `name`, or null when none is registered under it.
pub fn load_kinematics(name: str) -> any {
    let cls = _plugins.get(name)
    if cls == null { return null }
    return (cls ?? null)()
}

#: The plugin interface (kinematics_interface::KinematicsInterface). Results are null on failure.
pub class KinematicsInterface {
    pub fn init(self) { }

    #: Read the chain from `robot_description` (or the node's `robot_description` parameter) and the
    #: `<namespace>.base`, `.tip` and `.alpha` parameters.
    pub fn initialize(self, robot_description: str, node: Node, namespace: str) -> bool {
        return false
    }

    #: Joint deltas for the 6-vector Cartesian delta `delta_x` of `link`.
    pub fn convert_cartesian_deltas_to_joint_deltas(
        self,
        q: list[float],
        delta_x: list[float],
        link: str
    ) -> list[float]? {
        return null
    }

    #: The Cartesian delta of `link` for joint deltas `delta_theta`.
    pub fn convert_joint_deltas_to_cartesian_deltas(
        self,
        q: list[float],
        delta_theta: list[float],
        link: str
    ) -> list[float]? {
        return null
    }

    #: The pose of `link` in the base frame.
    pub fn calculate_link_transform(self, q: list[float], link: str) -> Transform? { return null }

    #: The 6 x N Jacobian of `link` in the base frame.
    pub fn calculate_jacobian(self, q: list[float], link: str) -> list[list[float]]? { return null }

    #: The N x 6 damped pseudo-inverse of the Jacobian of `link`.
    pub fn calculate_jacobian_inverse(self, q: list[float], link: str) -> list[list[float]]? {
        return null
    }
}

fn _solve(a: list[list[float]], b: list[float]) -> list[float]? {
    let n = b.len()
    var m: list[list[float]] = []
    for i in 0..n { m.push(a[i].slice(0, n) + [b[i]]) }
    for col in 0..n {
        var pivot = col
        for r in col + 1..n {
            if abs(m[r][col]) > abs(m[pivot][col]) { pivot = r }
        }
        if abs(m[pivot][col]) < 1e-14 { return null }
        let t = m[col]
        m[col] = m[pivot]
        m[pivot] = t
        for r in 0..n {
            if r == col { continue }
            let f = m[r][col] / m[col][col]
            if f == 0.0 { continue }
            for c in col..n + 1 { m[r][c] -= f * m[col][c] }
        }
    }
    var out: list[float] = []
    for i in 0..n { out.push(m[i][n] / m[i][i]) }
    return out
}

#: The rotation vector (axis times angle) of `q`.
pub fn rotation_vector(q: Quaternion) -> list[float] {
    var w = q.w
    var v = [q.x, q.y, q.z]
    if w < 0.0 {
        w = -w
        v = v.map(|c| -c)
    }
    let s = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if s < 1e-12 { return v.map(|c| 2.0 * c) }
    let angle = 2.0 * atan2(s, w)
    return v.map(|c| angle * c / s)
}

#: kinematics_interface_kdl's KinematicsInterfaceKDL on the URDF: the chain from `base` to `tip` (swapped
#: when the tip is the ancestor), forward kinematics, the geometric Jacobian at any chain link, and
#: `(JᵀJ + αI)⁻¹Jᵀ` as the inverse. `solve_ik` adds Levenberg-Marquardt position IK within joint limits.
pub class KinematicsInterfaceKDL extends KinematicsInterface {
    pub var initialized: bool
    pub var alpha: float
    pub var root_name: str
    pub var tip_name: str
    pub var chain: list[Joint]
    pub var movable: list[Joint]
    pub var links: dict[str, int]

    pub fn init(self) {
        super.init()
        self.initialized = false
        self.alpha = 0.000005
        self.root_name = ""
        self.tip_name = ""
        self.chain = []
        self.movable = []
        self.links = {}
    }

    fn path(self, robot: Robot, from_link: str, to_link: str) -> list[Joint]? {
        var parent: dict[str, Joint] = {}
        for j in robot.joints { parent[j.child] = j }
        var out: list[Joint] = []
        var at = to_link
        while at != from_link {
            let j = parent.get(at)
            if j == null { return null }
            let joint = j ?? (throw ValueError("joint"))
            out.push(joint)
            at = joint.parent
        }
        return out.reversed()
    }

    pub fn initialize(self, robot_description: str, node: Node, namespace: str) -> bool {
        let ns = if namespace != "" { namespace + "." } else { "" }
        self.initialized = true
        var text = robot_description
        if text == "" {
            if not node.has_parameter("robot_description") { return false }
            text = node.get_parameter("robot_description").value
        }
        self.alpha = if node.has_parameter(ns + "alpha") {
            float(node.get_parameter(ns + "alpha").value)
        } else {
            0.000005
        }
        if not node.has_parameter(ns + "tip") {
            node.get_logger().error("Failed to find end effector name parameter [tip].")
            return false
        }
        var tip: str = node.get_parameter(ns + "tip").value
        let robot = parse_urdf(text)
        var root: str = if node.has_parameter(ns + "base") {
            node.get_parameter(ns + "base").value
        } else {
            ""
        }
        if root == "" { root = robot.root }
        let direct = self.path(robot, root, tip)
        let swapped = self.path(robot, tip, root)
        if direct == null and swapped == null {
            node.get_logger().error(
                f"failed to find chain from robot root '{root}' to end effector '{tip}'"
            )
            return false
        }
        var chain = direct ?? []
        if direct == null {
            node.get_logger().warn("Swapping tool and base frame")
            let t = root
            root = tip
            tip = t
            chain = swapped ?? []
        }
        self.root_name = root
        self.tip_name = tip
        self.chain = chain
        self.movable = chain.filter(|j| j.kind != "fixed")
        self.links = {}
        for (i, j) in chain.enumerate() { self.links[j.child] = i + 1 }
        return true
    }

    fn ok(self, q: list[float], link: str) -> bool {
        return self.initialized and
            q.len() == self.movable.len() and
            (link == self.root_name or self.links.has(link))
    }

    fn frames(self, q: list[float], link: str) -> list[Transform] {
        var out: list[Transform] = []
        var pose = Transform()
        var k = 0
        let upto = if link == self.root_name { 0 } else { self.links[link] }
        for i in 0..upto {
            let j = self.chain[i]
            var position = 0.0
            if j.kind != "fixed" {
                position = q[k]
                k += 1
            }
            pose = pose * joint_transform(j, position)
            out.push(pose)
        }
        return out
    }

    pub fn calculate_link_transform(self, q: list[float], link: str) -> Transform? {
        if not self.ok(q, link) { return null }
        let f = self.frames(q, link)
        return if f.is_empty() { Transform() } else { f[f.len() - 1] }
    }

    pub fn calculate_jacobian(self, q: list[float], link: str) -> list[list[float]]? {
        if not self.ok(q, link) { return null }
        let f = self.frames(q, link)
        let end = if f.is_empty() { Vector3() } else { f[f.len() - 1].origin }
        var jac: list[list[float]] = []
        for r in 0..6 { jac.push([0.0] * self.movable.len()) }
        var k = 0
        for (i, j) in self.chain.enumerate() {
            if j.kind == "fixed" { continue }
            if i < f.len() {
                let axis = f[i].rotation.rotate(Vector3(j.axis[0], j.axis[1], j.axis[2]))
                if j.kind == "prismatic" {
                    jac[0][k] = axis.x
                    jac[1][k] = axis.y
                    jac[2][k] = axis.z
                } else {
                    let lin = axis.cross(end - f[i].origin)
                    jac[0][k] = lin.x
                    jac[1][k] = lin.y
                    jac[2][k] = lin.z
                    jac[3][k] = axis.x
                    jac[4][k] = axis.y
                    jac[5][k] = axis.z
                }
            }
            k += 1
        }
        return jac
    }

    pub fn calculate_jacobian_inverse(self, q: list[float], link: str) -> list[list[float]]? {
        let jj = self.calculate_jacobian(q, link)
        if jj == null { return null }
        let jac = jj ?? []
        let n = self.movable.len()
        var out: list[list[float]] = []
        for i in 0..n { out.push([0.0] * 6) }
        for c in 0..6 {
            var a: list[list[float]] = []
            var b: list[float] = []
            for r in 0..n {
                var row: list[float] = []
                for s in 0..n {
                    var v = 0.0
                    for k in 0..6 { v += jac[k][r] * jac[k][s] }
                    row.push(v + (if r == s { self.alpha } else { 0.0 }))
                }
                a.push(row)
                b.push(jac[c][r])
            }
            let col = _solve(a, b)
            if col == null { return null }
            for r in 0..n { out[r][c] = (col ?? [])[r] }
        }
        return out
    }

    pub fn convert_cartesian_deltas_to_joint_deltas(
        self,
        q: list[float],
        delta_x: list[float],
        link: str
    ) -> list[float]? {
        let inv = self.calculate_jacobian_inverse(q, link)
        if inv == null or delta_x.len() != 6 { return null }
        return (inv ?? []).map(
            |row| row[0] * delta_x[0] + row[1] * delta_x[1] + row[2] * delta_x[2] + row[3] * delta_x[3] + row[4] * delta_x[4] + row[5] * delta_x[5]
        )
    }

    pub fn convert_joint_deltas_to_cartesian_deltas(
        self,
        q: list[float],
        delta_theta: list[float],
        link: str
    ) -> list[float]? {
        let jj = self.calculate_jacobian(q, link)
        if jj == null or delta_theta.len() != q.len() { return null }
        let jac = jj ?? []
        var out: list[float] = []
        for r in 0..6 {
            var s = 0.0
            for k in 0..q.len() { s += jac[r][k] * delta_theta[k] }
            out.push(s)
        }
        return out
    }

    #: Joint positions that put `link` at `target` (base frame), from `seed`, by damped least squares with
    #: an adaptive damping (Levenberg-Marquardt) and the URDF joint limits; null when it does not converge
    #: to `tolerance` (position metres and rotation radians) within `max_iterations`.
    pub fn solve_ik(
        self,
        target: Transform,
        link: str,
        seed: list[float],
        tolerance: float = 1e-6,
        max_iterations: int = 500
    ) -> list[float]? {
        if not self.ok(seed, link) { return null }
        var q = seed.slice(0, seed.len())
        var lambda = 1e-3
        fn error_at(qq: list[float]) -> list[float] {
            let pose = self.calculate_link_transform(qq, link) ?? Transform()
            let d = target.origin - pose.origin
            return [d.x, d.y, d.z] + rotation_vector(target.rotation * pose.rotation.inverse())
        }
        fn norm(e: list[float]) -> float {
            var s = 0.0
            for v in e { s += v * v }
            return sqrt(s)
        }
        var e = error_at(q)
        for it in 0..max_iterations {
            if norm(e) < tolerance { return q }
            let jac = self.calculate_jacobian(q, link) ?? []
            let n = q.len()
            var a: list[list[float]] = []
            var b: list[float] = []
            for r in 0..n {
                var row: list[float] = []
                for s in 0..n {
                    var v = 0.0
                    for k in 0..6 { v += jac[k][r] * jac[k][s] }
                    row.push(v + (if r == s { lambda } else { 0.0 }))
                }
                a.push(row)
                var g = 0.0
                for k in 0..6 { g += jac[k][r] * e[k] }
                b.push(g)
            }
            let step = _solve(a, b)
            if step == null { return null }
            var trial: list[float] = []
            for (k, j) in self.movable.enumerate() {
                var v = q[k] + (step ?? [])[k]
                let lim = j.limit
                if lim != null and (j.kind == "revolute" or j.kind == "prismatic") {
                    let l = lim ?? (throw ValueError("limit"))
                    v = max(l.lower, min(l.upper, v))
                }
                trial.push(v)
            }
            let e2 = error_at(trial)
            if norm(e2) < norm(e) {
                q = trial
                e = e2
                lambda = max(lambda * 0.3, 1e-9)
            } else {
                lambda = lambda * 10.0
                if lambda > 1e9 { return null }
            }
        }
        return if norm(e) < tolerance { q } else { null }
    }
}

register_kinematics("kinematics_interface_kdl/KinematicsInterfaceKDL", KinematicsInterfaceKDL)
