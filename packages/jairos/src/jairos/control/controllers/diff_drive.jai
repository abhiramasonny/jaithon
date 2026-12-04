#: diff_drive_controller/DiffDriveController: turns `~/cmd_vel` into wheel velocities, integrates odometry
#: from wheel feedback (exact arc, Runge-Kutta 2 for straight lines) and publishes `~/odom` and `/tf`.
from std.math import sin, cos
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.geometry_msgs import TwistStamped, Twist, TransformStamped
from ...msg.nav_msgs import Odometry as OdometryMsg
from ...msg.tf2_msgs import TFMessage
from ..hardware import ReturnType
from ..controller import ControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import integrate_exact, is_finite

#: diff_drive_controller's Odometry: pose `(x, y, heading)` and rolling-mean velocities.
pub class WheelOdometry {
    pub var pose: list[float]
    pub var linear: float
    pub var angular: float
    pub var timestamp_ns: int
    pub var separation: float
    pub var left_radius: float
    pub var right_radius: float
    pub var left_old: float
    pub var right_old: float
    pub var window: int
    pub var lin_hist: list[float]
    pub var ang_hist: list[float]

    pub fn init(self, window: int = 10) {
        self.pose = [0.0, 0.0, 0.0]
        self.linear = 0.0
        self.angular = 0.0
        self.timestamp_ns = 0
        self.separation = 0.0
        self.left_radius = 0.0
        self.right_radius = 0.0
        self.left_old = 0.0
        self.right_old = 0.0
        self.window = window
        self.lin_hist = []
        self.ang_hist = []
    }

    #: x position in the odometry frame.
    pub fn x(self) -> float { return self.pose[0] }

    #: y position in the odometry frame.
    pub fn y(self) -> float { return self.pose[1] }

    #: Heading in radians.
    pub fn heading(self) -> float { return self.pose[2] }

    #: Start integrating at `time_ns` with empty velocity windows.
    pub fn start(self, time_ns: int) -> void {
        self.lin_hist = []
        self.ang_hist = []
        self.timestamp_ns = time_ns
    }

    #: Set the separation and the two wheel radii.
    pub fn set_wheel_params(
        self,
        separation: float,
        left_radius: float,
        right_radius: float
    ) -> void {
        self.separation = separation
        self.left_radius = left_radius
        self.right_radius = right_radius
    }

    fn mean(self, hist: list[float], v: float) -> float {
        hist.push(v)
        if hist.len() > self.window { hist.remove_at(0) }
        var s = 0.0
        for h in hist { s += h }
        return s / float(hist.len())
    }

    #: Integrate from wheel positions (radians). Returns false when less than 0.1 ms passed.
    pub fn update(self, left_pos: float, right_pos: float, time_ns: int) -> bool {
        let dt = float(time_ns - self.timestamp_ns) / 1e9
        if dt < 0.0001 { return false }
        let l = left_pos * self.left_radius
        let r = right_pos * self.right_radius
        let dl = l - self.left_old
        let dr = r - self.right_old
        self.left_old = l
        self.right_old = r
        return self.update_from_velocity(dl, dr, time_ns)
    }

    #: Integrate wheel travel distances `left` and `right` (metres) covered since the last update.
    pub fn update_from_velocity(self, left: float, right: float, time_ns: int) -> bool {
        let dt = float(time_ns - self.timestamp_ns) / 1e9
        if dt < 0.0001 { return false }
        let linear = (left + right) * 0.5
        let angular = (right - left) / self.separation
        integrate_exact(self.pose, linear, angular)
        self.timestamp_ns = time_ns
        self.linear = self.mean(self.lin_hist, linear / dt)
        self.angular = self.mean(self.ang_hist, angular / dt)
        return true
    }

    #: Integrate commanded body velocities (open loop).
    pub fn update_open_loop(self, linear: float, angular: float, time_ns: int) -> void {
        self.linear = linear
        self.angular = angular
        let dt = float(time_ns - self.timestamp_ns) / 1e9
        self.timestamp_ns = time_ns
        integrate_exact(self.pose, linear * dt, angular * dt)
    }

    #: Back to the origin.
    pub fn reset(self) -> void { self.pose = [0.0, 0.0, 0.0] }
}

fn _limit(v: float, lo: float, hi: float) -> float {
    var out = v
    if is_finite(hi) and out > hi { out = hi }
    if is_finite(lo) and out < lo { out = lo }
    return out
}

#: The controller. Parameters as in ros2_controllers: wheel names, `wheel_separation`, `wheel_radius`,
#: multipliers, frames, covariances, `open_loop`, `position_feedback`, `enable_odom_tf`, `cmd_vel_timeout`,
#: `velocity_rolling_window_size`, `publish_rate`, `use_stamped_vel`, and `linear.x.*` / `angular.z.*`
#: limits (`max_velocity`, `min_velocity`, `max_acceleration`, `min_acceleration`; NaN means none).
pub class DiffDriveController extends ControllerInterface {
    pub var left: list[str]
    pub var right: list[str]
    pub var feedback_kind: str
    pub var odom: WheelOdometry
    pub var separation: float
    pub var left_radius: float
    pub var right_radius: float
    pub var open_loop: bool
    pub var enable_tf: bool
    pub var timeout_ns: int
    pub var publish_period_ns: int
    pub var last_publish_ns: int
    pub var odom_frame: str
    pub var base_frame: str
    pub var pose_cov: list[float]
    pub var twist_cov: list[float]
    pub var lin_limits: list[float]
    pub var ang_limits: list[float]
    pub var cmd_lin: float
    pub var cmd_ang: float
    pub var cmd_stamp_ns: int
    pub var have_cmd: bool
    pub var timed_out: bool
    pub var last_lin: float
    pub var last_ang: float
    pub var odom_pub: any
    pub var tf_pub: any
    pub var sub: any
    pub var left_cmd: list[int]
    pub var right_cmd: list[int]
    pub var left_fb: list[int]
    pub var right_fb: list[int]

    pub fn init(self) {
        super.init()
        self.left = []
        self.right = []
        self.feedback_kind = "position"
        self.odom = WheelOdometry()
        self.separation = 0.0
        self.left_radius = 0.0
        self.right_radius = 0.0
        self.open_loop = false
        self.enable_tf = true
        self.timeout_ns = 500_000_000
        self.publish_period_ns = 20_000_000
        self.last_publish_ns = -1
        self.odom_frame = "odom"
        self.base_frame = "base_link"
        self.pose_cov = [0.0] * 6
        self.twist_cov = [0.0] * 6
        self.lin_limits = []
        self.ang_limits = []
        self.cmd_lin = 0.0
        self.cmd_ang = 0.0
        self.cmd_stamp_ns = 0
        self.have_cmd = false
        self.timed_out = false
        self.last_lin = 0.0
        self.last_ang = 0.0
        self.odom_pub = null
        self.tf_pub = null
        self.sub = null
        self.left_cmd = []
        self.right_cmd = []
        self.left_fb = []
        self.right_fb = []
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.strings("left_wheel_names")
        self.strings("right_wheel_names")
        for (name, value) in [
            ("wheel_separation", 0.0),
            ("wheel_radius", 0.0),
            ("wheel_separation_multiplier", 1.0),
            ("left_wheel_radius_multiplier", 1.0),
            ("right_wheel_radius_multiplier", 1.0),
            ("cmd_vel_timeout", 0.5),
            ("publish_rate", 50.0),
        ] {
            self.param(name, value)
        }
        self.param("odom_frame_id", "odom")
        self.param("base_frame_id", "base_link")
        self.param("tf_frame_prefix_enable", true)
        self.param("tf_frame_prefix", "")
        self.param("open_loop", false)
        self.param("position_feedback", true)
        self.param("enable_odom_tf", true)
        self.param("use_stamped_vel", true)
        self.param("velocity_rolling_window_size", 10)
        self.floats("pose_covariance_diagonal")
        self.floats("twist_covariance_diagonal")
        for axis in ["linear.x", "angular.z"] {
            for k in ["max_velocity", "min_velocity", "max_acceleration", "min_acceleration"] {
                self.param(f"{axis}.{k}", float("nan"))
            }
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let log = self.get_logger()
        self.left = self.strings("left_wheel_names")
        self.right = self.strings("right_wheel_names")
        if self.left.len() != self.right.len() {
            log.error(
                f"The number of left wheels [{self.left.len()}] and the number of right wheels [{self.right.len()}] are different"
            )
            return TransitionCallbackReturn.ERROR
        }
        if self.left.is_empty() {
            log.error("Wheel names parameters are empty!")
            return TransitionCallbackReturn.ERROR
        }
        let sep: float = self.param("wheel_separation", 0.0)
        let radius: float = self.param("wheel_radius", 0.0)
        self.separation = sep * self.param("wheel_separation_multiplier", 1.0)
        self.left_radius = radius * self.param("left_wheel_radius_multiplier", 1.0)
        self.right_radius = radius * self.param("right_wheel_radius_multiplier", 1.0)
        let window: int = self.param("velocity_rolling_window_size", 10)
        self.odom = WheelOdometry(window)
        self.odom.set_wheel_params(self.separation, self.left_radius, self.right_radius)
        self.open_loop = self.param("open_loop", false)
        self.feedback_kind = if self.param("position_feedback", true) {
            "position"
        } else {
            "velocity"
        }
        self.enable_tf = self.param("enable_odom_tf", true)
        self.timeout_ns = int(float(self.param("cmd_vel_timeout", 0.5)) * 1e9)
        let rate: float = self.param("publish_rate", 50.0)
        self.publish_period_ns = if rate > 0.0 { int(1e9 / rate) } else { 0 }
        var prefix: str = self.param("tf_frame_prefix", "")
        if not self.param("tf_frame_prefix_enable", true) {
            prefix = ""
        } elif prefix == "" {
            let ns = self.get_node().get_namespace()
            prefix = if ns == "/" { "" } else { ns.slice(1, ns.len()) }
        }
        if prefix != "" and not prefix.ends_with("/") { prefix = prefix + "/" }
        self.odom_frame = prefix + self.param("odom_frame_id", "odom")
        self.base_frame = prefix + self.param("base_frame_id", "base_link")
        let pc = self.floats("pose_covariance_diagonal")
        let tc = self.floats("twist_covariance_diagonal")
        self.pose_cov = if pc.len() == 6 { pc } else { [0.0] * 6 }
        self.twist_cov = if tc.len() == 6 { tc } else { [0.0] * 6 }
        self.lin_limits = ["max_velocity", "min_velocity", "max_acceleration", "min_acceleration"].map(
            |k| float(self.param("linear.x." + k, float("nan")))
        )
        self.ang_limits = ["max_velocity", "min_velocity", "max_acceleration", "min_acceleration"].map(
            |k| float(self.param("angular.z." + k, float("nan")))
        )
        let node = self.get_node()
        if self.odom_pub == null {
            self.odom_pub = node.publisher(OdometryMsg, "~/odom")
            self.tf_pub = node.publisher(TFMessage, "/tf")
            if self.param("use_stamped_vel", true) {
                self.sub = node.subscribe(TwistStamped, "~/cmd_vel", self.on_cmd_stamped)
            } else {
                self.sub = node.subscribe(Twist, "~/cmd_vel_unstamped", self.on_cmd)
            }
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn on_cmd_stamped(self, msg: TwistStamped) -> void {
        var stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp == 0 { stamp = self.get_node().now().nanoseconds }
        self.cmd_lin = msg.twist.linear.x
        self.cmd_ang = msg.twist.angular.z
        self.cmd_stamp_ns = stamp
        self.have_cmd = true
    }

    fn on_cmd(self, msg: Twist) -> void {
        self.cmd_lin = msg.linear.x
        self.cmd_ang = msg.angular.z
        self.cmd_stamp_ns = self.get_node().now().nanoseconds
        self.have_cmd = true
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            (self.left + self.right).map(|w| w + "/velocity")
        )
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            (self.left + self.right).map(|w| w + "/" + self.feedback_kind)
        )
    }

    fn slots(self, ifaces: list[any], names: list[str], kind: str) -> list[int] {
        return names.map(|w| ifaces.filter(|c| c.name == w + "/" + kind)[0].slot)
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.left_cmd = self.slots(self.command_interfaces, self.left, "velocity")
        self.right_cmd = self.slots(self.command_interfaces, self.right, "velocity")
        self.left_fb = self.slots(self.state_interfaces, self.left, self.feedback_kind)
        self.right_fb = self.slots(self.state_interfaces, self.right, self.feedback_kind)
        self.have_cmd = false
        self.timed_out = false
        self.last_lin = 0.0
        self.last_ang = 0.0
        self.last_publish_ns = -1
        self.odom.start(self.get_node().now().nanoseconds)
        if self.feedback_kind == "position" {
            self.odom.left_old = self.mean(self.left_fb) * self.left_radius
            self.odom.right_old = self.mean(self.right_fb) * self.right_radius
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        for s in self.left_cmd + self.right_cmd { self.values[s] = 0.0 }
        return TransitionCallbackReturn.SUCCESS
    }

    fn mean(self, slots: list[int]) -> float {
        var s = 0.0
        for k in slots { s += self.values[k] }
        return s / float(slots.len())
    }

    fn limit(self, v: float, last: float, lim: list[float], dt: float) -> float {
        var out = v
        if is_finite(lim[2]) or is_finite(lim[3]) {
            let hi = if is_finite(lim[2]) { last + lim[2] * dt } else { float("nan") }
            let lo = if is_finite(lim[3]) {
                last + lim[3] * dt
            } elif is_finite(lim[2]) {
                last - lim[2] * dt
            } else {
                float("nan")
            }
            out = _limit(out, lo, hi)
        }
        let vmax = lim[0]
        let vmin = if is_finite(lim[1]) {
            lim[1]
        } elif is_finite(lim[0]) {
            -lim[0]
        } else {
            float("nan")
        }
        return _limit(out, vmin, vmax)
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        let now = time.nanoseconds
        var lin = 0.0
        var ang = 0.0
        if self.have_cmd {
            if self.timeout_ns > 0 and now - self.cmd_stamp_ns > self.timeout_ns {
                if not self.timed_out {
                    self.timed_out = true
                    self.get_logger().warn("Velocity command timed out. Braking.")
                }
            } else {
                self.timed_out = false
                lin = self.cmd_lin
                ang = self.cmd_ang
            }
        }
        if not is_finite(lin) or not is_finite(ang) { return ReturnType.OK }
        let dt = float(period.nanoseconds) / 1e9
        lin = self.limit(lin, self.last_lin, self.lin_limits, dt)
        ang = self.limit(ang, self.last_ang, self.ang_limits, dt)
        self.last_lin = lin
        self.last_ang = ang
        if self.open_loop {
            self.odom.update_open_loop(lin, ang, now)
        } else {
            let lf = self.mean(self.left_fb)
            let rf = self.mean(self.right_fb)
            if lf != lf or rf != rf {
                self.get_logger().error(
                    f"Either the left or right wheel {self.feedback_kind} is invalid"
                )
                return ReturnType.ERROR
            }
            if self.feedback_kind == "position" {
                self.odom.update(lf, rf, now)
            } else {
                self.odom.update_from_velocity(
                    lf * self.left_radius * dt,
                    rf * self.right_radius * dt,
                    now
                )
            }
        }
        if self.publish_period_ns == 0 or
            self.last_publish_ns < 0 or
            self.last_publish_ns + self.publish_period_ns < now {
            self.last_publish_ns = if self.last_publish_ns < 0 or self.publish_period_ns == 0 {
                now
            } else {
                self.last_publish_ns + self.publish_period_ns
            }
            self.publish(now)
        }
        let vl = (lin - ang * self.separation / 2.0) / self.left_radius
        let vr = (lin + ang * self.separation / 2.0) / self.right_radius
        for s in self.left_cmd { self.values[s] = vl }
        for s in self.right_cmd { self.values[s] = vr }
        return ReturnType.OK
    }

    fn publish(self, now: int) -> void {
        let h = self.odom.heading()
        let qz = sin(h / 2.0)
        let qw = cos(h / 2.0)
        let stamp = Time(nanoseconds: now).to_msg()
        let m = OdometryMsg()
        m.header.stamp = stamp
        m.header.frame_id = self.odom_frame
        m.child_frame_id = self.base_frame
        m.pose.pose.position.x = self.odom.x()
        m.pose.pose.position.y = self.odom.y()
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
            t.transform.translation.x = self.odom.x()
            t.transform.translation.y = self.odom.y()
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            self.tf_pub.publish(TFMessage(transforms: [t]))
        }
    }
}

register_controller("diff_drive_controller/DiffDriveController", DiffDriveController)
