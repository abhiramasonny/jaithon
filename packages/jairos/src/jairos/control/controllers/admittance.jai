#: admittance_controller/AdmittanceController: a chainable mass-spring-damper in Cartesian space driven by a
#: force-torque sensor, mapped to joint offsets through the URDF Jacobian (damped least squares).
from std.math import sqrt
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...urdf.parser import parse as parse_urdf
from ...urdf.kinematics import KinematicModel
from ...tf2.math import Transform, Vector3
from ...msg.trajectory_msgs import JointTrajectoryPoint
from ...msg.geometry_msgs import Vector3 as Vector3Msg
from ...msg.control_msgs import AdmittanceControllerState
from ...msg.std_msgs import Float64MultiArray
from ..hardware import ReturnType
from ..controller import ChainableControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import is_finite

let _FT = ["force.x", "force.y", "force.z", "torque.x", "torque.y", "torque.z"]

fn _solve(a: list[list[float]], b: list[float]) -> list[float] {
    let n = b.len()
    var m: list[list[float]] = a.map(|row| row.slice(0, n))
    var x = b.slice(0, n)
    for c in 0..n {
        var p = c
        for r in c + 1..n {
            if abs(m[r][c]) > abs(m[p][c]) { p = r }
        }
        if p != c {
            let t = m[c]
            m[c] = m[p]
            m[p] = t
            let u = x[c]
            x[c] = x[p]
            x[p] = u
        }
        let d = m[c][c]
        if abs(d) < 1e-15 { continue }
        for r in 0..n {
            if r == c { continue }
            let f = m[r][c] / d
            if f == 0.0 { continue }
            for k in c..n { m[r][k] -= f * m[c][k] }
            x[r] -= f * x[c]
        }
    }
    for i in 0..n {
        x[i] = if abs(m[i][i]) < 1e-15 { 0.0 } else { x[i] / m[i][i] }
    }
    return x
}

#: Joint deltas for a 6-vector Cartesian displacement through Jacobian `j` (6 x N): J^T (J J^T + alpha I)^-1 dx.
pub fn damped_pseudo_inverse(j: list[list[float]], dx: list[float], alpha: float) -> list[float] {
    let n = j[0].len()
    var jjt: list[list[float]] = []
    for r in 0..6 {
        var row: list[float] = []
        for c in 0..6 {
            var s = 0.0
            for k in 0..n { s += j[r][k] * j[c][k] }
            row.push(s + (if r == c { alpha } else { 0.0 }))
        }
        jjt.push(row)
    }
    let y = _solve(jjt, dx)
    var out: list[float] = []
    for k in 0..n {
        var s = 0.0
        for r in 0..6 { s += j[r][k] * y[r] }
        out.push(s)
    }
    return out
}

#: The geometric Jacobian (6 x N, linear rows then angular rows) of `tip` in `base` frame, by finite differences of the URDF kinematics.
pub fn jacobian(
    model: KinematicModel,
    base: str,
    tip: str,
    joints: list[str],
    q: list[float]
) -> list[list[float]] {
    fn pose(qq: list[float]) -> Transform {
        var pos: dict[str, float] = {}
        for (i, j) in joints.enumerate() { pos[j] = qq[i] }
        let poses = model.link_poses(pos)
        return poses[base].inverse() * poses[tip]
    }
    let p0 = pose(q)
    let h = 1e-6
    var rows: list[list[float]] = []
    for r in 0..6 { rows.push([0.0] * joints.len()) }
    for i in 0..joints.len() {
        var qq = q.slice(0, q.len())
        qq[i] += h
        let p1 = pose(qq)
        rows[0][i] = (p1.origin.x - p0.origin.x) / h
        rows[1][i] = (p1.origin.y - p0.origin.y) / h
        rows[2][i] = (p1.origin.z - p0.origin.z) / h
        let dq = p1.rotation * p0.rotation.inverse()
        let sign = if dq.w < 0.0 { -1.0 } else { 1.0 }
        rows[3][i] = 2.0 * sign * dq.x / h
        rows[4][i] = 2.0 * sign * dq.y / h
        rows[5][i] = 2.0 * sign * dq.z / h
    }
    return rows
}

#: The controller. Parameters as in ros2_controllers: `joints`, `command_interfaces`, `state_interfaces`,
#: `chainable_command_interfaces`, `kinematics.base`, `kinematics.tip`, `kinematics.alpha`, `ft_sensor.name`,
#: `ft_sensor.frame.id`, `ft_sensor.filter_coefficient`, `admittance.selected_axes`, `admittance.mass`,
#: `admittance.damping_ratio`, `admittance.stiffness`. The robot description comes from the controller
#: manager. The kinematics are the URDF chain (no plugin is loaded); the control frame is `kinematics.base`.
pub class AdmittanceController extends ChainableControllerInterface {
    pub var joints: list[str]
    pub var cmd_kinds: list[str]
    pub var state_kinds: list[str]
    pub var chain_kinds: list[str]
    pub var model: KinematicModel?
    pub var base: str
    pub var tip: str
    pub var ft_frame: str
    pub var ft_name: str
    pub var alpha: float
    pub var filter: float
    pub var selected: list[bool]
    pub var mass: list[float]
    pub var damping: list[float]
    pub var stiffness: list[float]
    pub var wrench: list[float]
    pub var x: list[float]
    pub var v: list[float]
    pub var ref_pos: list[float]
    pub var ref_vel: list[float]
    pub var have_topic_ref: bool
    pub var topic_ref: list[float]
    pub var sub: any
    pub var status_pub: any

    pub fn init(self) {
        super.init()
        self.chainable = true
        self.joints = []
        self.cmd_kinds = []
        self.state_kinds = []
        self.chain_kinds = []
        self.model = null
        self.base = ""
        self.tip = ""
        self.ft_frame = ""
        self.ft_name = ""
        self.alpha = 0.01
        self.filter = 0.05
        self.selected = []
        self.mass = []
        self.damping = []
        self.stiffness = []
        self.wrench = [0.0] * 6
        self.x = [0.0] * 6
        self.v = [0.0] * 6
        self.ref_pos = []
        self.ref_vel = []
        self.have_topic_ref = false
        self.topic_ref = []
        self.sub = null
        self.status_pub = null
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        for n in [
            "joints",
            "command_interfaces",
            "state_interfaces",
            "chainable_command_interfaces",
            "admittance.selected_axes_names",
        ] {
            self.strings(n)
        }
        for n in ["admittance.mass", "admittance.damping_ratio", "admittance.stiffness"] {
            self.floats(n)
        }
        self.param("kinematics.base", "")
        self.param("kinematics.tip", "")
        self.param("kinematics.alpha", 0.01)
        self.param("ft_sensor.name", "")
        self.param("ft_sensor.frame.id", "")
        self.param("ft_sensor.filter_coefficient", 0.05)
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let log = self.get_logger()
        self.joints = self.strings("joints")
        self.cmd_kinds = self.strings("command_interfaces")
        self.state_kinds = self.strings("state_interfaces")
        let chain = self.strings("chainable_command_interfaces")
        self.chain_kinds = if chain.is_empty() { ["position", "velocity"] } else { chain }
        self.base = self.param("kinematics.base", "")
        self.tip = self.param("kinematics.tip", "")
        self.alpha = self.param("kinematics.alpha", 0.01)
        self.ft_name = self.param("ft_sensor.name", "")
        let frame: str = self.param("ft_sensor.frame.id", "")
        self.ft_frame = if frame == "" { self.tip } else { frame }
        self.filter = self.param("ft_sensor.filter_coefficient", 0.05)
        self.mass = self.floats("admittance.mass")
        let ratio = self.floats("admittance.damping_ratio")
        self.stiffness = self.floats("admittance.stiffness")
        if self.joints.is_empty() or
            not self.state_kinds.contains("position") or
            self.ft_name == "" or
            self.base == "" or
            self.tip == "" {
            log.error(
                "'joints', a 'position' state interface, 'ft_sensor.name', 'kinematics.base' and 'kinematics.tip' are required"
            )
            return TransitionCallbackReturn.ERROR
        }
        if self.mass.len() != 6 or ratio.len() != 6 or self.stiffness.len() != 6 {
            log.error(
                "'admittance.mass', 'admittance.damping_ratio' and 'admittance.stiffness' need 6 values each"
            )
            return TransitionCallbackReturn.ERROR
        }
        let node = self.get_node()
        if not node.has_parameter("admittance.selected_axes") {
            node.declare_parameter("admittance.selected_axes", [true, true, true, true, true, true])
        }
        let sel: list[any] = node.get_parameter("admittance.selected_axes").value
        self.selected = sel.map(|b| b == true)
        self.damping = []
        for i in 0..6 { self.damping.push(2.0 * ratio[i] * sqrt(self.stiffness[i] * self.mass[i])) }
        if self.robot_description == "" {
            log.error("no robot description; the controller manager provides it")
            return TransitionCallbackReturn.ERROR
        }
        self.model = KinematicModel(parse_urdf(self.robot_description))
        if self.sub == null {
            self.sub = node.subscribe(JointTrajectoryPoint, "~/joint_references", self.on_reference)
            self.status_pub = node.publisher(AdmittanceControllerState, "~/status")
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn on_reference(self, msg: JointTrajectoryPoint) -> void {
        if msg.positions.len() != self.joints.len() { return }
        self.topic_ref = msg.positions + (if msg.velocities.len() == self.joints.len() {
            msg.velocities
        } else {
            [0.0] * self.joints.len()
        })
        self.have_topic_ref = true
    }

    pub fn on_export_reference_interfaces(self) -> list[str] {
        var out: list[str] = []
        for k in self.chain_kinds {
            for j in self.joints { out.push(j + "/" + k) }
        }
        return out
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        var names: list[str] = []
        for k in self.cmd_kinds {
            for j in self.joints { names.push(j + "/" + k) }
        }
        return InterfaceConfiguration(InterfaceConfigurationType.INDIVIDUAL, names)
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        var names: list[str] = []
        for k in self.state_kinds {
            for j in self.joints { names.push(j + "/" + k) }
        }
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            names + _FT.map(|f| self.ft_name + "/" + f)
        )
    }

    fn read_q(self) -> list[float] {
        var q: list[float] = []
        for i in 0..self.joints.len() { q.push(self.values[self.state_interfaces[i].slot]) }
        return q
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let q = self.read_q()
        let n = self.joints.len()
        for i in 0..n {
            self.set_reference(i, q[i])
            if self.chain_kinds.len() > 1 { self.set_reference(n + i, 0.0) }
        }
        self.x = [0.0] * 6
        self.v = [0.0] * 6
        self.wrench = [0.0] * 6
        self.have_topic_ref = false
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn update_reference_from_subscribers(self, time: Time, period: Duration) -> ReturnType {
        if not self.have_topic_ref { return ReturnType.OK }
        let n = self.joints.len()
        for i in 0..n {
            self.set_reference(i, self.topic_ref[i])
            if self.chain_kinds.len() > 1 { self.set_reference(n + i, self.topic_ref[n + i]) }
        }
        return ReturnType.OK
    }

    fn measured_wrench(self, q: list[float]) -> list[float] {
        let k = self.state_interfaces.len() - 6
        var w: list[float] = []
        for i in 0..6 { w.push(self.values[self.state_interfaces[k + i].slot]) }
        var pos: dict[str, float] = {}
        for (i, j) in self.joints.enumerate() { pos[j] = q[i] }
        let m = self.model ?? (throw RuntimeError("no kinematics"))
        let poses = m.link_poses(pos)
        let rot = (poses[self.base].inverse() * poses[self.ft_frame]).rotation
        let f = rot.rotate(Vector3(w[0], w[1], w[2]))
        let t = rot.rotate(Vector3(w[3], w[4], w[5]))
        return [f.x, f.y, f.z, t.x, t.y, t.z]
    }

    pub fn update_and_write_commands(self, time: Time, period: Duration) -> ReturnType {
        let dt = float(period.nanoseconds) / 1e9
        let n = self.joints.len()
        let q = self.read_q()
        if not q.all(|v| is_finite(v)) { return ReturnType.OK }
        let raw = self.measured_wrench(q)
        for i in 0..6 {
            let r = if is_finite(raw[i]) { raw[i] } else { 0.0 }
            self.wrench[i] = (1.0 - self.filter) * self.wrench[i] + self.filter * r
        }
        if dt > 0.0 {
            for i in 0..6 {
                if not self.selected[i] {
                    self.x[i] = 0.0
                    self.v[i] = 0.0
                    continue
                }
                let acc = (self.wrench[i] - self.damping[i] * self.v[i] - self.stiffness[i] * self.x[i]) /
                    self.mass[i]
                self.v[i] += acc * dt
                self.x[i] += self.v[i] * dt
            }
        }
        let m = self.model ?? (throw RuntimeError("no kinematics"))
        var ref_q: list[float] = []
        var ref_dq: list[float] = []
        for i in 0..n {
            let r = self.get_reference(i)
            ref_q.push(if is_finite(r) { r } else { q[i] })
            let rv = if self.chain_kinds.len() > 1 { self.get_reference(n + i) } else { 0.0 }
            ref_dq.push(if is_finite(rv) { rv } else { 0.0 })
        }
        let jac = jacobian(m, self.base, self.tip, self.joints, ref_q)
        let dq = damped_pseudo_inverse(jac, self.x, self.alpha)
        let dqd = damped_pseudo_inverse(jac, self.v, self.alpha)
        for (k, kind) in self.cmd_kinds.enumerate() {
            for i in 0..n {
                let slot = self.command_interfaces[k * n + i].slot
                if kind == "position" {
                    self.values[slot] = ref_q[i] + dq[i]
                } elif kind == "velocity" {
                    self.values[slot] = ref_dq[i] + dqd[i]
                }
            }
        }
        let st = AdmittanceControllerState()
        st.mass = Float64MultiArray(data: self.mass)
        st.damping = Float64MultiArray(data: self.damping)
        st.stiffness = Float64MultiArray(data: self.stiffness)
        st.wrench_base.header.stamp = time.to_msg()
        st.wrench_base.header.frame_id = self.base
        st.wrench_base.wrench.force = Vector3Msg(self.wrench[0], self.wrench[1], self.wrench[2])
        st.wrench_base.wrench.torque = Vector3Msg(self.wrench[3], self.wrench[4], self.wrench[5])
        st.admittance_position.transform.translation = Vector3Msg(self.x[0], self.x[1], self.x[2])
        st.joint_state.name = self.joints
        st.joint_state.position = dq
        self.status_pub.publish(st)
        return ReturnType.OK
    }
}

register_controller("admittance_controller/AdmittanceController", AdmittanceController)
