#: admittance_controller/AdmittanceController: Jazzy's admittance rule on a gravity-compensated force-torque
#: sensor, with stiffness and damping in a control frame, integrated to joint offsets through the URDF Jacobian.
from std.math import sqrt, atan2
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...urdf.parser import parse as parse_urdf
from ...urdf.kinematics import KinematicModel
from ...tf2.math import Transform, Vector3, Quaternion
from ...msg.trajectory_msgs import JointTrajectoryPoint
from ...msg.geometry_msgs import Vector3 as Vector3Msg, WrenchStamped
from ...msg.control_msgs import AdmittanceControllerState
from ...msg.std_msgs import Float64MultiArray, Int8MultiArray
from ..hardware import ReturnType
from ..controller import ChainableControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import is_finite
from ..kinematics import load_kinematics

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

fn _cross(a: list[float], b: list[float]) -> list[float] {
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn _rot(q: Quaternion, v: list[float]) -> list[float] {
    let r = q.rotate(Vector3(v[0], v[1], v[2]))
    return [r.x, r.y, r.z]
}

fn _rot6(q: Quaternion, v: list[float]) -> list[float] {
    return _rot(q, v.slice(0, 3)) + _rot(q, v.slice(3, 6))
}

fn _rotation_vector(q: Quaternion) -> list[float] {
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

#: The controller, following Jazzy's AdmittanceRule. Parameters as in ros2_controllers: `joints`,
#: `command_interfaces`, `state_interfaces`, `chainable_command_interfaces`, `kinematics.base`, `kinematics.tip`,
#: `kinematics.alpha`, `ft_sensor.name`, `ft_sensor.frame.id`, `ft_sensor.filter_coefficient`,
#: `control.frame.id`, `fixed_world_frame.frame.id`, `gravity_compensation.frame.id`,
#: `gravity_compensation.CoG.pos`, `gravity_compensation.CoG.force`, `admittance.selected_axes`,
#: `admittance.mass`, `admittance.damping_ratio`, `admittance.stiffness`, `admittance.joint_damping`. The
#: wrench is gravity compensated in the fixed world frame, filtered, rotated to the base frame; stiffness,
#: damping and axis selection act in the control frame; the rule integrates joint offsets through the
#: Jacobian of the sensor frame. Kinematics come from the `kinematics.plugin_name` plugin
#: (`kinematics_interface_kdl/KinematicsInterfaceKDL` on the URDF chain).
pub class AdmittanceController extends ChainableControllerInterface {
    pub var joints: list[str]
    pub var cmd_kinds: list[str]
    pub var state_kinds: list[str]
    pub var chain_kinds: list[str]
    pub var kinematics: any
    pub var base: str
    pub var tip: str
    pub var ft_frame: str
    pub var ft_name: str
    pub var control_frame: str
    pub var world_frame: str
    pub var cog_frame: str
    pub var cog_pos: list[float]
    pub var cog_force: float
    pub var alpha: float
    pub var filter: float
    pub var selected: list[float]
    pub var mass: list[float]
    pub var damping: list[float]
    pub var stiffness: list[float]
    pub var joint_damping: float
    pub var wrench_world: list[float]
    pub var wrench_base: list[float]
    pub var wrench_cmd: list[float]
    pub var joint_pos: list[float]
    pub var joint_vel: list[float]
    pub var joint_acc: list[float]
    pub var adm_vel: list[float]
    pub var x: list[float]
    pub var last_ref: list[float]
    pub var have_topic_ref: bool
    pub var topic_ref: list[float]
    pub var sub: any
    pub var wrench_sub: any
    pub var status_pub: any

    pub fn init(self) {
        super.init()
        self.chainable = true
        self.joints = []
        self.cmd_kinds = []
        self.state_kinds = []
        self.chain_kinds = []
        self.kinematics = null
        self.base = ""
        self.tip = ""
        self.ft_frame = ""
        self.ft_name = ""
        self.control_frame = ""
        self.world_frame = ""
        self.cog_frame = ""
        self.cog_pos = [0.0, 0.0, 0.0]
        self.cog_force = 0.0
        self.alpha = 0.01
        self.filter = 0.05
        self.selected = []
        self.mass = []
        self.damping = []
        self.stiffness = []
        self.joint_damping = 5.0
        self.wrench_world = [0.0] * 6
        self.wrench_base = [0.0] * 6
        self.wrench_cmd = [0.0] * 6
        self.joint_pos = []
        self.joint_vel = []
        self.joint_acc = []
        self.adm_vel = [0.0] * 6
        self.x = [0.0] * 6
        self.last_ref = []
        self.have_topic_ref = false
        self.topic_ref = []
        self.sub = null
        self.wrench_sub = null
        self.status_pub = null
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        for n in ["joints", "command_interfaces", "state_interfaces", "chainable_command_interfaces"] {
            self.strings(n)
        }
        for n in [
            "admittance.mass",
            "admittance.damping_ratio",
            "admittance.stiffness",
            "gravity_compensation.CoG.pos",
        ] {
            self.floats(n)
        }
        for n in [
            "kinematics.plugin_name",
            "kinematics.plugin_package",
            "kinematics.base",
            "kinematics.tip",
            "ft_sensor.name",
            "ft_sensor.frame.id",
            "control.frame.id",
            "fixed_world_frame.frame.id",
            "gravity_compensation.frame.id",
        ] {
            self.param(n, "")
        }
        self.param("kinematics.alpha", 0.01)
        self.param("ft_sensor.filter_coefficient", 0.05)
        self.param("gravity_compensation.CoG.force", 0.0)
        self.param("admittance.joint_damping", 5.0)
        self.param("enable_parameter_update_without_reactivation", true)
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
        fn frame(name: str, fallback: str) -> str {
            let f: str = self.param(name, "")
            return if f == "" { fallback } else { f }
        }
        self.ft_frame = frame("ft_sensor.frame.id", self.tip)
        self.control_frame = frame("control.frame.id", self.base)
        self.world_frame = frame("fixed_world_frame.frame.id", self.base)
        self.cog_frame = frame("gravity_compensation.frame.id", self.ft_frame)
        let cog = self.floats("gravity_compensation.CoG.pos")
        self.cog_pos = if cog.len() == 3 { cog } else { [0.0, 0.0, 0.0] }
        self.cog_force = self.param("gravity_compensation.CoG.force", 0.0)
        self.filter = self.param("ft_sensor.filter_coefficient", 0.05)
        self.joint_damping = self.param("admittance.joint_damping", 5.0)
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
        self.selected = sel.map(|b| if b == true { 1.0 } else { 0.0 })
        self.damping = []
        for i in 0..6 { self.damping.push(ratio[i] * 2.0 * sqrt(self.mass[i] * self.stiffness[i])) }
        if self.robot_description == "" {
            log.error("no robot description; the controller manager provides it")
            return TransitionCallbackReturn.ERROR
        }
        let plugin: str = self.param("kinematics.plugin_name", "")
        if plugin == "" {
            log.error("A differential IK plugin name was not specified in the config file.")
            return TransitionCallbackReturn.ERROR
        }
        let kin = load_kinematics(plugin)
        if kin == null {
            log.error(
                f"Exception while loading the IK plugin '{plugin}': no such kinematics plugin"
            )
            return TransitionCallbackReturn.ERROR
        }
        if not kin.initialize(self.robot_description, node, "kinematics") {
            return TransitionCallbackReturn.ERROR
        }
        self.kinematics = kin
        if self.sub == null {
            self.sub = node.subscribe(JointTrajectoryPoint, "~/joint_references", self.on_reference)
            self.wrench_sub = node.subscribe(WrenchStamped, "~/wrench_reference", self.on_wrench)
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

    fn on_wrench(self, msg: WrenchStamped) -> void {
        let w = msg.wrench
        self.wrench_cmd = [w.force.x, w.force.y, w.force.z, w.torque.x, w.torque.y, w.torque.z]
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
        self.last_ref = q + [0.0] * n
        self.joint_pos = [0.0] * n
        self.joint_vel = [0.0] * n
        self.joint_acc = [0.0] * n
        self.adm_vel = [0.0] * 6
        self.x = [0.0] * 6
        self.wrench_world = [0.0] * 6
        self.wrench_base = [0.0] * 6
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

    fn write_reference(self, ref_q: list[float], ref_dq: list[float]) -> void {
        let n = self.joints.len()
        for (k, kind) in self.cmd_kinds.enumerate() {
            for i in 0..n {
                let slot = self.command_interfaces[k * n + i].slot
                if kind == "position" {
                    self.values[slot] = ref_q[i]
                } elif kind == "velocity" {
                    self.values[slot] = ref_dq[i]
                }
            }
        }
    }

    pub fn update_and_write_commands(self, time: Time, period: Duration) -> ReturnType {
        let dt = float(period.nanoseconds) / 1e9
        let n = self.joints.len()
        let q = self.read_q()
        if not q.all(|v| is_finite(v)) { return ReturnType.OK }
        var ref_q: list[float] = []
        var ref_dq: list[float] = []
        for i in 0..n {
            var r = self.get_reference(i)
            if not is_finite(r) {
                r = self.last_ref[i]
                self.set_reference(i, r)
            }
            ref_q.push(r)
            var rv = if self.chain_kinds.len() > 1 { self.get_reference(n + i) } else { 0.0 }
            if not is_finite(rv) { rv = self.last_ref[n + i] }
            ref_dq.push(rv)
        }
        self.last_ref = ref_q + ref_dq
        let k0 = self.state_interfaces.len() - 6
        var f: list[float] = []
        for i in 0..6 {
            let v = self.values[self.state_interfaces[k0 + i].slot]
            f.push((if is_finite(v) { v } else { 0.0 }) + self.wrench_cmd[i])
        }
        let kin = self.kinematics
        let ref_ft_ = kin.calculate_link_transform(ref_q, self.ft_frame)
        let base_ft_ = kin.calculate_link_transform(q, self.ft_frame)
        let base_tip_ = kin.calculate_link_transform(q, self.tip)
        let base_world_ = kin.calculate_link_transform(q, self.world_frame)
        let base_cog_ = kin.calculate_link_transform(q, self.cog_frame)
        let base_control_ = kin.calculate_link_transform(q, self.control_frame)
        if ref_ft_ == null or
            base_ft_ == null or
            base_tip_ == null or
            base_world_ == null or
            base_cog_ == null or
            base_control_ == null {
            self.write_reference(ref_q, ref_dq)
            return ReturnType.ERROR
        }
        let ref_ft = ref_ft_ ?? Transform()
        let base_ft = base_ft_ ?? Transform()
        let base_world = (base_world_ ?? Transform()).rotation
        let base_cog = (base_cog_ ?? Transform()).rotation
        let base_control = (base_control_ ?? Transform()).rotation
        let world_sensor = base_world * base_ft.rotation
        let world_cog = base_world * base_cog
        let weight = [0.0, 0.0, -self.cog_force]
        var fw = _rot6(world_sensor, f)
        fw[2] -= weight[2]
        let lever = _cross(_rot(world_cog, self.cog_pos), weight)
        for i in 0..3 { fw[3 + i] -= lever[i] }
        for i in 0..6 {
            self.wrench_world[i] = self.filter * fw[i] + (1.0 - self.filter) * self.wrench_world[i]
        }
        let world_inv = base_world.inverse()
        self.wrench_base = _rot6(world_inv, self.wrench_world)
        let ctrl_inv = base_control.inverse()
        var x = [
            base_ft.origin.x - ref_ft.origin.x,
            base_ft.origin.y - ref_ft.origin.y,
            base_ft.origin.z - ref_ft.origin.z,
        ]
        x = x + _rotation_vector(base_ft.rotation * ref_ft.rotation.inverse())
        self.x = x
        let xc = _rot6(ctrl_inv, x)
        let vc = _rot6(ctrl_inv, self.adm_vel)
        var kx: list[float] = []
        var dv: list[float] = []
        for i in 0..6 {
            kx.push(self.stiffness[i] * xc[i])
            dv.push(self.damping[i] * vc[i])
        }
        let kx_base = _rot6(base_control, kx)
        let dv_base = _rot6(base_control, dv)
        let fc = _rot6(ctrl_inv, self.wrench_base)
        var fs: list[float] = []
        for i in 0..6 { fs.push(fc[i] * self.selected[i]) }
        let f_base = _rot6(base_control, fs)
        var xdd: list[float] = []
        for i in 0..6 { xdd.push((f_base[i] - dv_base[i] - kx_base[i]) / self.mass[i]) }
        let acc_ = kin.convert_cartesian_deltas_to_joint_deltas(q, xdd, self.ft_frame)
        if acc_ == null {
            self.write_reference(ref_q, ref_dq)
            return ReturnType.ERROR
        }
        let acc = acc_ ?? []
        for i in 0..n {
            self.joint_acc[i] = acc[i] - self.joint_damping * self.joint_vel[i]
            self.joint_vel[i] += self.joint_acc[i] * dt
            self.joint_pos[i] += self.joint_vel[i] * dt
        }
        self.adm_vel = kin.convert_joint_deltas_to_cartesian_deltas(q, self.joint_vel, self.ft_frame) ?? [0.0] * 6
        for (k, kind) in self.cmd_kinds.enumerate() {
            for i in 0..n {
                let slot = self.command_interfaces[k * n + i].slot
                if kind == "position" {
                    self.values[slot] = ref_q[i] + self.joint_pos[i]
                } elif kind == "velocity" {
                    self.values[slot] = ref_dq[i] + self.joint_vel[i]
                } elif kind == "acceleration" {
                    self.values[slot] = self.joint_acc[i]
                }
            }
        }
        let st = AdmittanceControllerState()
        st.mass = Float64MultiArray(data: self.mass)
        st.damping = Float64MultiArray(data: self.damping)
        st.stiffness = Float64MultiArray(data: self.stiffness)
        st.selected_axes = Int8MultiArray(data: self.selected.map(|s| int(s)))
        st.wrench_base.header.stamp = time.to_msg()
        st.wrench_base.header.frame_id = self.base
        st.wrench_base.wrench.force = Vector3Msg(
            self.wrench_base[0],
            self.wrench_base[1],
            self.wrench_base[2]
        )
        st.wrench_base.wrench.torque = Vector3Msg(
            self.wrench_base[3],
            self.wrench_base[4],
            self.wrench_base[5]
        )
        st.admittance_velocity.header.frame_id = self.base
        st.admittance_velocity.twist.linear = Vector3Msg(
            self.adm_vel[0],
            self.adm_vel[1],
            self.adm_vel[2]
        )
        st.admittance_velocity.twist.angular = Vector3Msg(
            self.adm_vel[3],
            self.adm_vel[4],
            self.adm_vel[5]
        )
        st.admittance_position.header.frame_id = self.base
        st.admittance_position.child_frame_id = "admittance_offset"
        st.admittance_position.transform.translation = Vector3Msg(x[0], x[1], x[2])
        st.ref_trans_base_ft.header.frame_id = self.base
        st.ref_trans_base_ft.child_frame_id = self.ft_frame
        st.ref_trans_base_ft.transform.translation = Vector3Msg(
            ref_ft.origin.x,
            ref_ft.origin.y,
            ref_ft.origin.z
        )
        st.rot_base_control.x = base_control.x
        st.rot_base_control.y = base_control.y
        st.rot_base_control.z = base_control.z
        st.rot_base_control.w = base_control.w
        st.ft_sensor_frame.data = self.ft_frame
        st.joint_state.name = self.joints
        st.joint_state.position = self.joint_pos
        st.joint_state.velocity = self.joint_vel
        st.joint_state.effort = self.joint_acc
        self.status_pub.publish(st)
        return ReturnType.OK
    }
}

register_controller("admittance_controller/AdmittanceController", AdmittanceController)
