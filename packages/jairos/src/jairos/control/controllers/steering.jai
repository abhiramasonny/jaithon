#: steering_controllers_library and the ackermann, bicycle and tricycle steering controllers: twist references
#: to traction velocities and steering angles, steering odometry, `~/odometry`, `~/tf_odometry` and status.
from std.math import sin, cos, tan, atan, atan2, fabs
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.geometry_msgs import TwistStamped, TransformStamped
from ...msg.nav_msgs import Odometry as OdometryMsg
from ...msg.tf2_msgs import TFMessage
from ...msg.control_msgs import SteeringControllerStatus
from ..hardware import ReturnType
from ..controller import ChainableControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import integrate_exact, is_finite

#: The kinematic configurations of steering_kinematics.
pub const BICYCLE_CONFIG: int = 0
pub const TRICYCLE_CONFIG: int = 1
pub const ACKERMANN_CONFIG: int = 2

#: steering_kinematics::SteeringKinematics: forward kinematics into an odometry pose and inverse kinematics
#: from a twist to traction wheel velocities and steering angles.
pub class SteeringKinematics {
    pub var pose: list[float]
    pub var linear: float
    pub var angular: float
    pub var wheel_radius: float
    pub var wheel_base: float
    pub var track_traction: float
    pub var track_steering: float
    pub var config: int
    pub var steer_pos: float
    pub var old: list[float]
    pub var window: int
    pub var lin_hist: list[float]
    pub var ang_hist: list[float]

    pub fn init(self, window: int = 10) {
        self.pose = [0.0, 0.0, 0.0]
        self.linear = 0.0
        self.angular = 0.0
        self.wheel_radius = 0.0
        self.wheel_base = 0.0
        self.track_traction = 0.0
        self.track_steering = 0.0
        self.config = BICYCLE_CONFIG
        self.steer_pos = 0.0
        self.old = [0.0, 0.0, 0.0]
        self.window = window
        self.lin_hist = []
        self.ang_hist = []
    }

    #: Wheel radius, wheelbase and the steering and traction track widths.
    pub fn set_wheel_params(
        self,
        radius: float,
        base: float,
        track_steering: float = 0.0,
        track_traction: float = -1.0
    ) -> void {
        self.wheel_radius = radius
        self.wheel_base = base
        self.track_steering = track_steering
        self.track_traction = if track_traction < 0.0 { track_steering } else { track_traction }
    }

    fn mean(self, hist: list[float], v: float) -> float {
        hist.push(v)
        if hist.len() > self.window { hist.remove_at(0) }
        var s = 0.0
        for h in hist { s += h }
        return s / float(hist.len())
    }

    #: Integrate body velocities over `dt` (exact arc, Runge-Kutta 2 when nearly straight).
    pub fn update_odometry(self, linear: float, angular: float, dt: float) -> bool {
        integrate_exact(self.pose, linear * dt, angular * dt)
        if dt < 0.0001 { return false }
        self.linear = self.mean(self.lin_hist, linear)
        self.angular = self.mean(self.ang_hist, angular)
        return true
    }

    fn two_axle_linear(self, right: float, left: float, steer: float) -> float {
        let vr = right * self.wheel_radius
        let vl = left * self.wheel_radius
        let t = tan(steer)
        if fabs(t) < 1e-12 { return (vr + vl) * 0.5 }
        let r = self.wheel_base / t
        return (vr * r / (r + self.track_traction * 0.5) + vl * r / (r - self.track_traction * 0.5)) *
            0.5
    }

    #: Odometry from traction wheel velocities (rad/s) and steering positions; one, two or two plus two values.
    pub fn update_from_velocity(
        self,
        traction: list[float],
        steering: list[float],
        dt: float
    ) -> bool {
        var linear = 0.0
        if steering.len() == 2 {
            let b = self.wheel_base
            let h = self.track_steering / 2.0
            let r = atan(b * tan(steering[0]) / (b - h * tan(steering[0])))
            let l = atan(b * tan(steering[1]) / (b + h * tan(steering[1])))
            self.steer_pos = (r + l) * 0.5
        } else {
            self.steer_pos = steering[0]
        }
        if traction.len() == 2 {
            linear = self.two_axle_linear(traction[0], traction[1], self.steer_pos)
        } else {
            linear = traction[0] * self.wheel_radius
        }
        return self.update_odometry(linear, tan(self.steer_pos) * linear / self.wheel_base, dt)
    }

    #: Odometry from traction wheel positions (rad) and steering positions.
    pub fn update_from_position(
        self,
        traction: list[float],
        steering: list[float],
        dt: float
    ) -> bool {
        var vel: list[float] = []
        for (i, p) in traction.enumerate() {
            vel.push((p - self.old[i]) / dt)
            self.old[i] = p
        }
        return self.update_from_velocity(vel, steering, dt)
    }

    #: Odometry from the commanded twist.
    pub fn update_open_loop(self, v: float, w: float, dt: float) -> void {
        self.linear = v
        self.angular = w
        integrate_exact(self.pose, v * dt, w * dt)
    }

    #: `(traction velocities, steering angles)` for body velocity `v` and yaw rate `w`.
    pub fn get_commands(
        self,
        v: float,
        w: float,
        open_loop: bool,
        reduce_speed: bool
    ) -> (list[float], list[float]) {
        var phi = atan(w * self.wheel_base / v)
        if not is_finite(phi) { phi = 0.0 }
        let phi_ik = if open_loop { phi } else { self.steer_pos }
        var ws = v / self.wheel_radius
        if not open_loop and reduce_speed {
            let delta = fabs(self.steer_pos - phi)
            let lo = 3.141592653589793 / 6.0
            if delta >= lo { ws = ws * cos(min(delta, 1.5608)) / cos(lo) }
        }
        if self.config == BICYCLE_CONFIG { return ([ws], [phi]) }
        var traction = [ws, ws]
        if fabs(phi_ik) >= 1e-6 {
            let r = self.wheel_base / tan(phi_ik)
            traction = [
                ws * (r + self.track_traction * 0.5) / r,
                ws * (r - self.track_traction * 0.5) / r,
            ]
        }
        if self.config == TRICYCLE_CONFIG { return (traction, [phi]) }
        if fabs(phi_ik) < 1e-6 { return (traction, [phi, phi]) }
        let num = 2.0 * self.wheel_base * sin(phi)
        let den = 2.0 * self.wheel_base * cos(phi)
        let side = self.track_steering * sin(phi)
        return (traction, [atan2(num, den + side), atan2(num, den - side)])
    }

    #: Back to the origin.
    pub fn reset(self) -> void {
        self.pose = [0.0, 0.0, 0.0]
        self.lin_hist = []
        self.ang_hist = []
    }
}

#: The steering controllers library: chainable, references `linear/velocity` and `angular/velocity` from
#: `~/reference` (TwistStamped, `reference_timeout`), traction joints commanded in velocity and steering
#: joints in position. Subclasses choose the configuration and read their geometry parameters.
pub class SteeringController extends ChainableControllerInterface {
    pub var traction: list[str]
    pub var steering: list[str]
    pub var traction_state: list[str]
    pub var steering_state: list[str]
    pub var position_feedback: bool
    pub var open_loop: bool
    pub var reduce_speed: bool
    pub var timeout_ns: int
    pub var odom: SteeringKinematics
    pub var odom_frame: str
    pub var base_frame: str
    pub var enable_tf: bool
    pub var pose_cov: list[float]
    pub var twist_cov: list[float]
    pub var ref_v: float
    pub var ref_w: float
    pub var ref_stamp: int
    pub var have_ref: bool
    pub var odom_pub: any
    pub var tf_pub: any
    pub var status_pub: any
    pub var sub: any

    pub fn init(self) {
        self.base_setup()
        self.chainable = true
        self.traction = []
        self.steering = []
        self.traction_state = []
        self.steering_state = []
        self.position_feedback = false
        self.open_loop = false
        self.reduce_speed = false
        self.timeout_ns = 1_000_000_000
        self.odom = SteeringKinematics()
        self.odom_frame = "odom"
        self.base_frame = "base_link"
        self.enable_tf = true
        self.pose_cov = [0.0] * 6
        self.twist_cov = [0.0] * 6
        self.ref_v = float("nan")
        self.ref_w = float("nan")
        self.ref_stamp = 0
        self.have_ref = false
        self.odom_pub = null
        self.tf_pub = null
        self.status_pub = null
        self.sub = null
    }

    #: The kinematic configuration (BICYCLE_CONFIG, TRICYCLE_CONFIG or ACKERMANN_CONFIG).
    pub fn config(self) -> int { return BICYCLE_CONFIG }

    #: Traction and steering joint counts the configuration needs.
    pub fn joint_counts(self) -> (int, int) { return (1, 1) }

    #: Read the configuration's geometry parameters into `odom`.
    pub fn configure_odometry(self) -> bool { return true }

    pub fn on_init(self) -> TransitionCallbackReturn {
        for n in [
            "traction_joints_names",
            "steering_joints_names",
            "rear_wheels_names",
            "front_wheels_names",
            "traction_joints_state_names",
            "steering_joints_state_names",
            "rear_wheels_state_names",
            "front_wheels_state_names",
        ] {
            self.strings(n)
        }
        self.param("reference_timeout", 1.0)
        self.param("front_steering", true)
        self.param("open_loop", false)
        self.param("reduce_wheel_speed_until_steering_reached", false)
        self.param("velocity_rolling_window_size", 10)
        self.param("base_frame_id", "base_link")
        self.param("odom_frame_id", "odom")
        self.param("enable_odom_tf", true)
        self.param("position_feedback", false)
        self.floats("twist_covariance_diagonal")
        self.floats("pose_covariance_diagonal")
        return TransitionCallbackReturn.SUCCESS
    }

    fn names(self, new_: str, rear: str, front: str) -> list[str] {
        let n = self.strings(new_)
        if n.len() > 0 { return n }
        let front_steering: bool = self.param("front_steering", true)
        if new_.starts_with("traction") {
            return if front_steering { self.strings(rear) } else { self.strings(front) }
        }
        return if front_steering { self.strings(front) } else { self.strings(rear) }
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let log = self.get_logger()
        self.traction = self.names(
            "traction_joints_names",
            "rear_wheels_names",
            "front_wheels_names"
        )
        self.steering = self.names(
            "steering_joints_names",
            "rear_wheels_names",
            "front_wheels_names"
        )
        let ts = self.names(
            "traction_joints_state_names",
            "rear_wheels_state_names",
            "front_wheels_state_names"
        )
        let ss = self.names(
            "steering_joints_state_names",
            "rear_wheels_state_names",
            "front_wheels_state_names"
        )
        self.traction_state = if ts.len() > 0 { ts } else { self.traction }
        self.steering_state = if ss.len() > 0 { ss } else { self.steering }
        let (nt, ns) = self.joint_counts()
        if self.traction.len() != nt or self.steering.len() != ns {
            log.error(
                f"expected {nt} traction and {ns} steering joints, got {self.traction.len()} and {self.steering.len()}"
            )
            return TransitionCallbackReturn.ERROR
        }
        self.position_feedback = self.param("position_feedback", false)
        self.open_loop = self.param("open_loop", false)
        self.reduce_speed = self.param("reduce_wheel_speed_until_steering_reached", false)
        self.timeout_ns = int(float(self.param("reference_timeout", 1.0)) * 1e9)
        let window: int = self.param("velocity_rolling_window_size", 10)
        self.odom = SteeringKinematics(window)
        self.odom.config = self.config()
        if not self.configure_odometry() { return TransitionCallbackReturn.ERROR }
        self.base_frame = self.param("base_frame_id", "base_link")
        self.odom_frame = self.param("odom_frame_id", "odom")
        self.enable_tf = self.param("enable_odom_tf", true)
        let pc = self.floats("pose_covariance_diagonal")
        let tc = self.floats("twist_covariance_diagonal")
        self.pose_cov = if pc.len() == 6 { pc } else { [0.0] * 6 }
        self.twist_cov = if tc.len() == 6 { tc } else { [0.0] * 6 }
        let n = self.get_node()
        if self.sub == null {
            self.sub = n.subscribe(TwistStamped, "~/reference", self.on_reference)
            self.odom_pub = n.publisher(OdometryMsg, "~/odometry")
            self.tf_pub = n.publisher(TFMessage, "~/tf_odometry")
            self.status_pub = n.publisher(SteeringControllerStatus, "~/controller_state")
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn on_reference(self, msg: TwistStamped) -> void {
        var stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        let now = self.get_node().now().nanoseconds
        if stamp == 0 { stamp = now }
        if self.timeout_ns == 0 or now - stamp <= self.timeout_ns {
            self.ref_v = msg.twist.linear.x
            self.ref_w = msg.twist.angular.z
            self.ref_stamp = stamp
            self.have_ref = true
        }
    }

    pub fn on_export_reference_interfaces(self) -> list[str] {
        return ["linear/velocity", "angular/velocity"]
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            self.traction.map(|j| j + "/velocity") + self.steering.map(|j| j + "/position")
        )
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        let kind = if self.position_feedback { "/position" } else { "/velocity" }
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            self.traction_state.map(|j| j + kind) +
                self.steering_state.map(|j| j + "/position")
        )
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.have_ref = false
        for i in 0..self.reference_slots.len() { self.set_reference(i, float("nan")) }
        self.odom.old = self.traction_state.map(|j| 0.0) + [0.0]
        if self.position_feedback {
            for i in 0..self.traction.len() {
                self.odom.old[i] = self.values[self.state_interfaces[i].slot]
            }
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        for c in self.command_interfaces { self.values[c.slot] = float("nan") }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn update_reference_from_subscribers(self, time: Time, period: Duration) -> ReturnType {
        if not self.have_ref { return ReturnType.OK }
        if self.timeout_ns == 0 or time.nanoseconds - self.ref_stamp <= self.timeout_ns {
            self.set_reference(0, self.ref_v)
            self.set_reference(1, self.ref_w)
        } else {
            self.set_reference(0, float("nan"))
            self.set_reference(1, float("nan"))
        }
        return ReturnType.OK
    }

    fn update_odometry(self, dt: float) -> void {
        let v = self.get_reference(0)
        let w = self.get_reference(1)
        if self.open_loop {
            self.odom.update_open_loop(if is_finite(v) {
                v
            } else {
                0.0
            }, if is_finite(w) {
                w
            } else {
                0.0
            }, dt)
            return
        }
        let nt = self.traction.len()
        var tr: list[float] = []
        var st: list[float] = []
        for i in 0..nt { tr.push(self.values[self.state_interfaces[i].slot]) }
        for i in nt..self.state_interfaces.len() {
            st.push(self.values[self.state_interfaces[i].slot])
        }
        if not (tr + st).all(|x| is_finite(x)) { return }
        if self.position_feedback {
            self.odom.update_from_position(tr, st, dt)
        } else {
            self.odom.update_from_velocity(tr, st, dt)
        }
    }

    pub fn update_and_write_commands(self, time: Time, period: Duration) -> ReturnType {
        let dt = float(period.nanoseconds) / 1e9
        self.update_odometry(dt)
        let v = self.get_reference(0)
        let w = self.get_reference(1)
        let nt = self.traction.len()
        var traction_cmd: list[float] = []
        var steer_cmd: list[float] = []
        if is_finite(v) and is_finite(w) {
            let (tc, sc) = self.odom.get_commands(v, w, self.open_loop, self.reduce_speed)
            traction_cmd = tc
            steer_cmd = sc
            for i in 0..nt { self.values[self.command_interfaces[i].slot] = tc[i] }
            for i in 0..sc.len() { self.values[self.command_interfaces[nt + i].slot] = sc[i] }
        } else {
            for i in 0..nt { self.values[self.command_interfaces[i].slot] = 0.0 }
        }
        self.publish(time, traction_cmd, steer_cmd)
        return ReturnType.OK
    }

    fn publish(self, time: Time, traction_cmd: list[float], steer_cmd: list[float]) -> void {
        let h = self.odom.pose[2]
        let qz = sin(h / 2.0)
        let qw = cos(h / 2.0)
        let stamp = time.to_msg()
        let m = OdometryMsg()
        m.header.stamp = stamp
        m.header.frame_id = self.odom_frame
        m.child_frame_id = self.base_frame
        m.pose.pose.position.x = self.odom.pose[0]
        m.pose.pose.position.y = self.odom.pose[1]
        m.pose.pose.orientation.z = qz
        m.pose.pose.orientation.w = qw
        m.twist.twist.linear.x = self.odom.linear
        m.twist.twist.angular.z = self.odom.angular
        var pc: list[float] = [0.0] * 36
        var tc: list[float] = [0.0] * 36
        for i in 0..6 {
            pc[7 * i] = self.pose_cov[i]
            tc[7 * i] = self.twist_cov[i]
        }
        m.pose.covariance = pc
        m.twist.covariance = tc
        self.odom_pub.publish(m)
        if self.enable_tf {
            let t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = self.odom_frame
            t.child_frame_id = self.base_frame
            t.transform.translation.x = self.odom.pose[0]
            t.transform.translation.y = self.odom.pose[1]
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            self.tf_pub.publish(TFMessage(transforms: [t]))
        }
        let s = SteeringControllerStatus()
        s.header.stamp = stamp
        let nt = self.traction.len()
        var tv: list[float] = []
        for i in 0..nt { tv.push(self.values[self.state_interfaces[i].slot]) }
        if self.position_feedback {
            s.traction_wheels_position = tv
        } else {
            s.traction_wheels_velocity = tv
        }
        var sp: list[float] = []
        for i in nt..self.state_interfaces.len() {
            sp.push(self.values[self.state_interfaces[i].slot])
        }
        s.steer_positions = sp
        s.linear_velocity_command = traction_cmd
        s.steering_angle_command = steer_cmd
        self.status_pub.publish(s)
    }
}

fn _first_positive(values: list[float]) -> float {
    for v in values {
        if v > 0.0 { return v }
    }
    return 0.0
}

#: ackermann_steering_controller/AckermannSteeringController: two traction and two steering joints; `wheelbase`,
#: `traction_track_width`, `steering_track_width`, `traction_wheels_radius` (and the deprecated
#: `front_wheel_track`, `rear_wheel_track`, `front_wheels_radius`, `rear_wheels_radius`).
pub class AckermannSteeringController extends SteeringController {
    pub fn config(self) -> int { return ACKERMANN_CONFIG }

    pub fn joint_counts(self) -> (int, int) { return (2, 2) }

    pub fn configure_odometry(self) -> bool {
        let front: bool = self.param("front_steering", true)
        let base: float = self.param("wheelbase", 0.0)
        let radius = _first_positive(
            [
                float(self.param("traction_wheels_radius", 0.0)),
                float(self.param("front_wheels_radius", 0.0)),
                float(self.param("rear_wheels_radius", 0.0)),
            ]
        )
        let ft: float = self.param("front_wheel_track", 0.0)
        let rt: float = self.param("rear_wheel_track", 0.0)
        let traction = _first_positive([float(self.param("traction_track_width", 0.0)), if front {
            rt
        } else {
            ft
        }])
        let steering = _first_positive([float(self.param("steering_track_width", 0.0)), if front {
            ft
        } else {
            rt
        }])
        if base <= 0.0 or radius <= 0.0 {
            self.get_logger().error("'wheelbase' and 'traction_wheels_radius' must be positive")
            return false
        }
        self.odom.set_wheel_params(radius, base, steering, traction)
        return true
    }
}

#: bicycle_steering_controller/BicycleSteeringController: one traction and one steering joint; `wheelbase`,
#: `traction_wheel_radius` (deprecated `front_wheel_radius`, `rear_wheel_radius`).
pub class BicycleSteeringController extends SteeringController {
    pub fn config(self) -> int { return BICYCLE_CONFIG }

    pub fn joint_counts(self) -> (int, int) { return (1, 1) }

    pub fn configure_odometry(self) -> bool {
        let base: float = self.param("wheelbase", 0.0)
        let radius = _first_positive(
            [
                float(self.param("traction_wheel_radius", 0.0)),
                float(self.param("front_wheel_radius", 0.0)),
                float(self.param("rear_wheel_radius", 0.0)),
            ]
        )
        if base <= 0.0 or radius <= 0.0 {
            self.get_logger().error("'wheelbase' and 'traction_wheel_radius' must be positive")
            return false
        }
        self.odom.set_wheel_params(radius, base)
        return true
    }
}

#: tricycle_steering_controller/TricycleSteeringController: two traction joints and one steering joint;
#: `wheelbase`, `traction_track_width`, `traction_wheels_radius` (deprecated `wheel_track`,
#: `front_wheels_radius`, `rear_wheels_radius`).
pub class TricycleSteeringController extends SteeringController {
    pub fn config(self) -> int { return TRICYCLE_CONFIG }

    pub fn joint_counts(self) -> (int, int) { return (2, 1) }

    pub fn configure_odometry(self) -> bool {
        let base: float = self.param("wheelbase", 0.0)
        let radius = _first_positive(
            [
                float(self.param("traction_wheels_radius", 0.0)),
                float(self.param("front_wheels_radius", 0.0)),
                float(self.param("rear_wheels_radius", 0.0)),
            ]
        )
        let track = _first_positive(
            [
                float(self.param("traction_track_width", 0.0)),
                float(self.param("wheel_track", 0.0)),
            ]
        )
        if base <= 0.0 or radius <= 0.0 {
            self.get_logger().error("'wheelbase' and 'traction_wheels_radius' must be positive")
            return false
        }
        self.odom.set_wheel_params(radius, base, track, track)
        return true
    }
}

register_controller(
    "ackermann_steering_controller/AckermannSteeringController",
    AckermannSteeringController
)
register_controller(
    "bicycle_steering_controller/BicycleSteeringController",
    BicycleSteeringController
)
register_controller(
    "tricycle_steering_controller/TricycleSteeringController",
    TricycleSteeringController
)
