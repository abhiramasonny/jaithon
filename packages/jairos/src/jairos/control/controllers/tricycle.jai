#: tricycle_controller/TricycleController: `~/cmd_vel` to a traction wheel velocity and a steering angle with
#: its traction and steering limiters, odometry on `~/odom` and `/tf`, `~/cmd_ackermann` and `~/reset_odometry`.
from std.math import sin, cos, atan, fabs
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.geometry_msgs import TwistStamped, TransformStamped
from ...msg.nav_msgs import Odometry as OdometryMsg
from ...msg.tf2_msgs import TFMessage
from ...msg.ackermann_msgs import AckermannDrive
from ...msg.std_srvs import Empty
from ..hardware import ReturnType
from ..controller import ControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import integrate_exact

let _PI = 3.14159265358979323846

fn _nan(x: float) -> bool { return x != x }

fn _clamp(v: float, lo: float, hi: float) -> float {
    if v < lo { return lo }
    if hi < v { return hi }
    return v
}

fn _sign(x: float) -> float { return if x >= 0.0 { 1.0 } else { -1.0 } }

fn _lt(a: float, b: float) -> bool { return not _nan(a) and not _nan(b) and a < b }

fn _default_pair(lo: float, hi: float, big: float) -> list[float] {
    var a = lo
    var b = hi
    if not _nan(a) and _nan(b) { b = big }
    if not _nan(b) and _nan(a) { a = 0.0 }
    return [a, b]
}

let _HINT = " The positive limit will be applied to both directions. Setting different limits for positive and negative directions is not supported. Actuators are assumed to have the same constraints in both directions"

#: tricycle_controller's TractionLimiter: magnitude limits on velocity, acceleration (growing speed),
#: deceleration (shrinking speed) and jerk; NaN disables a limit, a lone bound gets 0 or 1000 as its partner.
pub class TractionLimiter {
    pub var velocity: list[float]
    pub var acceleration: list[float]
    pub var deceleration: list[float]
    pub var jerk: list[float]

    pub fn init(
        self,
        min_velocity: float = float("nan"),
        max_velocity: float = float("nan"),
        min_acceleration: float = float("nan"),
        max_acceleration: float = float("nan"),
        min_deceleration: float = float("nan"),
        max_deceleration: float = float("nan"),
        min_jerk: float = float("nan"),
        max_jerk: float = float("nan")
    ) {
        self.velocity = _default_pair(min_velocity, max_velocity, 1000.0)
        self.acceleration = _default_pair(min_acceleration, max_acceleration, 1000.0)
        self.deceleration = _default_pair(min_deceleration, max_deceleration, 1000.0)
        self.jerk = _default_pair(min_jerk, max_jerk, 1000.0)
        for (name, p) in [
            ("Velocity", self.velocity),
            ("Acceleration", self.acceleration),
            ("Deceleration", self.deceleration),
            ("Jerk", self.jerk),
        ] {
            if _lt(p[0], 0.0) or _lt(p[1], 0.0) {
                throw ValueError((if name == "Velocity" {
                    "Velocity cannot be negative."
                } else {
                    f"{name} limits cannot be negative."
                }) + _HINT)
            }
            if _lt(p[1], p[0]) {
                throw ValueError(f"Min {name.lower()} cannot be greater than max {name.lower()}.")
            }
        }
    }

    #: `v` limited given the last two commands `v0` (newest) and `v1`, over `dt` seconds.
    pub fn limit(self, v: float, v0: float, v1: float, dt: float) -> float {
        var out = v
        if not _nan(self.jerk[0]) and not _nan(self.jerk[1]) {
            let dv = out - v0
            let dv0 = v0 - v1
            let dt2 = 2.0 * dt * dt
            let da = _clamp(fabs(dv - dv0), self.jerk[0] * dt2, self.jerk[1] * dt2) *
                _sign(dv - dv0)
            out = v0 + dv0 + da
        }
        if not _nan(self.acceleration[0]) and not _nan(self.acceleration[1]) {
            let p = if fabs(out) >= fabs(v0) { self.acceleration } else { self.deceleration }
            out = v0 + _clamp(fabs(out - v0), p[0] * dt, p[1] * dt) * _sign(out - v0)
        }
        if not _nan(self.velocity[0]) and not _nan(self.velocity[1]) {
            out = _clamp(fabs(out), self.velocity[0], self.velocity[1]) * _sign(out)
        }
        return out
    }
}

#: tricycle_controller's SteeringLimiter: position bounds and magnitude limits on the steering rate and
#: its acceleration.
pub class SteeringLimiter {
    pub var position: list[float]
    pub var velocity: list[float]
    pub var acceleration: list[float]

    pub fn init(
        self,
        min_position: float = float("nan"),
        max_position: float = float("nan"),
        min_velocity: float = float("nan"),
        max_velocity: float = float("nan"),
        min_acceleration: float = float("nan"),
        max_acceleration: float = float("nan")
    ) {
        var lo = min_position
        var hi = max_position
        if not _nan(lo) and _nan(hi) { hi = -lo }
        if not _nan(hi) and _nan(lo) { lo = -hi }
        self.position = [lo, hi]
        self.velocity = _default_pair(min_velocity, max_velocity, 1000.0)
        self.acceleration = _default_pair(min_acceleration, max_acceleration, 1000.0)
        if _lt(self.velocity[0], 0.0) or _lt(self.velocity[1], 0.0) {
            throw ValueError("Velocity cannot be negative." + _HINT)
        }
        if _lt(self.acceleration[0], 0.0) or _lt(self.acceleration[1], 0.0) {
            throw ValueError("Acceleration cannot be negative." + _HINT)
        }
    }

    #: Steering angle `p` limited given the last two commands `p0` (newest) and `p1`, over `dt` seconds.
    pub fn limit(self, p: float, p0: float, p1: float, dt: float) -> float {
        var out = p
        if not _nan(self.acceleration[0]) and not _nan(self.acceleration[1]) {
            let dv = out - p0
            let dp0 = p0 - p1
            let dt2 = 2.0 * dt * dt
            let da = _clamp(fabs(dv - dp0), self.acceleration[0] * dt2, self.acceleration[1] * dt2) *
                _sign(dv - dp0)
            out = p0 + dp0 + da
        }
        if not _nan(self.velocity[0]) and not _nan(self.velocity[1]) {
            out = p0 +
                _clamp(fabs(out - p0), self.velocity[0] * dt, self.velocity[1] * dt) * _sign(out - p0)
        }
        if not _nan(self.position[0]) and not _nan(self.position[1]) {
            out = _clamp(out, self.position[0], self.position[1])
        }
        return out
    }
}

#: tricycle_controller's Odometry: exact-arc integration of the traction wheel velocity and steering angle,
#: with rolling-mean velocities.
pub class TricycleOdometry {
    pub var pose: list[float]
    pub var linear: float
    pub var angular: float
    pub var wheelbase: float
    pub var radius: float
    pub var window: int
    pub var lin_hist: list[float]
    pub var ang_hist: list[float]

    pub fn init(self, wheelbase: float = 0.0, radius: float = 0.0, window: int = 10) {
        self.pose = [0.0, 0.0, 0.0]
        self.linear = 0.0
        self.angular = 0.0
        self.wheelbase = wheelbase
        self.radius = radius
        self.window = max(1, window)
        self.lin_hist = []
        self.ang_hist = []
    }

    fn mean(self, hist: list[float], v: float) -> float {
        hist.push(v)
        while hist.len() > self.window { hist.remove_at(0) }
        var s = 0.0
        for x in hist { s += x }
        return s / float(hist.len())
    }

    #: Integrate wheel speed `ws` (rad/s) at steering angle `alpha` over `dt` seconds.
    pub fn update(self, ws: float, alpha: float, dt: float) -> void {
        let vs = ws * self.radius
        let vx = vs * cos(alpha)
        let w = vs * sin(alpha) / self.wheelbase
        integrate_exact(self.pose, vx * dt, w * dt)
        self.linear = self.mean(self.lin_hist, vx)
        self.angular = self.mean(self.ang_hist, w)
    }

    #: Integrate the commanded velocities instead of feedback.
    pub fn update_open_loop(self, linear: float, angular: float, dt: float) -> void {
        self.linear = linear
        self.angular = angular
        integrate_exact(self.pose, linear * dt, angular * dt)
    }

    #: Back to the origin with empty velocity windows.
    pub fn reset(self) -> void {
        self.pose = [0.0, 0.0, 0.0]
        self.lin_hist = []
        self.ang_hist = []
    }
}

#: The tricycle_controller: one traction wheel (velocity) and one steering joint (position).
pub class TricycleController extends ControllerInterface {
    pub var traction_joint: str
    pub var steering_joint: str
    pub var wheelbase: float
    pub var radius: float
    pub var odom: TricycleOdometry
    pub var open_loop: bool
    pub var enable_tf: bool
    pub var odom_only_twist: bool
    pub var publish_ackermann: bool
    pub var timeout_ns: int
    pub var odom_frame: str
    pub var base_frame: str
    pub var pose_cov: list[float]
    pub var twist_cov: list[float]
    pub var traction: TractionLimiter
    pub var steering: SteeringLimiter
    pub var previous: list[list[float]]
    pub var cmd: list[float]
    pub var cmd_stamp_ns: int
    pub var active: bool
    pub var sub: any
    pub var odom_pub: any
    pub var tf_pub: any
    pub var ackermann_pub: any
    pub var reset_srv: any

    pub fn init(self) {
        super.init()
        self.traction_joint = ""
        self.steering_joint = ""
        self.wheelbase = 0.0
        self.radius = 0.0
        self.odom = TricycleOdometry()
        self.open_loop = false
        self.enable_tf = false
        self.odom_only_twist = false
        self.publish_ackermann = false
        self.timeout_ns = 500_000_000
        self.odom_frame = "odom"
        self.base_frame = "base_link"
        self.pose_cov = [0.0] * 6
        self.twist_cov = [0.0] * 6
        self.traction = TractionLimiter()
        self.steering = SteeringLimiter()
        self.previous = [[0.0, 0.0], [0.0, 0.0]]
        self.cmd = [0.0, 0.0]
        self.cmd_stamp_ns = 0
        self.active = false
        self.sub = null
        self.odom_pub = null
        self.tf_pub = null
        self.ackermann_pub = null
        self.reset_srv = null
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.param("traction_joint_name", "")
        self.param("steering_joint_name", "")
        self.param("wheelbase", 0.0)
        self.param("wheel_radius", 0.0)
        self.param("odom_frame_id", "odom")
        self.param("base_frame_id", "base_link")
        self.floats("pose_covariance_diagonal")
        self.floats("twist_covariance_diagonal")
        self.param("open_loop", false)
        self.param("enable_odom_tf", false)
        self.param("odom_only_twist", false)
        self.param("cmd_vel_timeout", 500)
        self.param("publish_ackermann_command", false)
        self.param("velocity_rolling_window_size", 10)
        for k in [
            "max_velocity",
            "min_velocity",
            "max_acceleration",
            "min_acceleration",
            "max_deceleration",
            "min_deceleration",
            "max_jerk",
            "min_jerk",
        ] {
            self.param("traction." + k, float("nan"))
        }
        for k in [
            "max_position",
            "min_position",
            "max_velocity",
            "min_velocity",
            "max_acceleration",
            "min_acceleration",
        ] {
            self.param("steering." + k, float("nan"))
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn f(self, name: str) -> float { return float(self.param(name, float("nan"))) }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.traction_joint = self.param("traction_joint_name", "")
        self.steering_joint = self.param("steering_joint_name", "")
        if self.traction_joint == "" or self.steering_joint == "" {
            self.get_logger().error("'traction_joint_name' and 'steering_joint_name' are required")
            return TransitionCallbackReturn.ERROR
        }
        self.wheelbase = self.param("wheelbase", 0.0)
        self.radius = self.param("wheel_radius", 0.0)
        self.odom = TricycleOdometry(
            self.wheelbase,
            self.radius,
            self.param("velocity_rolling_window_size", 10)
        )
        self.timeout_ns = int(self.param("cmd_vel_timeout", 500)) * 1_000_000
        self.publish_ackermann = self.param("publish_ackermann_command", false)
        self.open_loop = self.param("open_loop", false)
        self.enable_tf = self.param("enable_odom_tf", false)
        self.odom_only_twist = self.param("odom_only_twist", false)
        self.odom_frame = self.param("odom_frame_id", "odom")
        self.base_frame = self.param("base_frame_id", "base_link")
        let pc = self.floats("pose_covariance_diagonal")
        let tc = self.floats("twist_covariance_diagonal")
        self.pose_cov = if pc.len() == 6 { pc } else { [0.0] * 6 }
        self.twist_cov = if tc.len() == 6 { tc } else { [0.0] * 6 }
        try {
            self.traction = TractionLimiter(
                self.f("traction.min_velocity"),
                self.f("traction.max_velocity"),
                self.f("traction.min_acceleration"),
                self.f("traction.max_acceleration"),
                self.f("traction.min_deceleration"),
                self.f("traction.max_deceleration"),
                self.f("traction.min_jerk"),
                self.f("traction.max_jerk")
            )
        } catch err: ValueError {
            self.get_logger().error(f"Error configuring traction limiter: {err.message}")
            return TransitionCallbackReturn.ERROR
        }
        try {
            self.steering = SteeringLimiter(
                self.f("steering.min_position"),
                self.f("steering.max_position"),
                self.f("steering.min_velocity"),
                self.f("steering.max_velocity"),
                self.f("steering.min_acceleration"),
                self.f("steering.max_acceleration")
            )
        } catch err: ValueError {
            self.get_logger().error(f"Error configuring steering limiter: {err.message}")
            return TransitionCallbackReturn.ERROR
        }
        self.odom.reset()
        self.previous = [[0.0, 0.0], [0.0, 0.0]]
        self.cmd = [0.0, 0.0]
        self.cmd_stamp_ns = 0
        let n = self.get_node()
        if self.sub == null {
            self.sub = n.subscribe(TwistStamped, "~/cmd_vel", self.on_cmd)
            self.odom_pub = n.publisher(OdometryMsg, "~/odom")
            self.reset_srv = n.service(Empty, "~/reset_odometry", self.on_reset)
        }
        if self.enable_tf and self.tf_pub == null { self.tf_pub = n.publisher(TFMessage, "/tf") }
        if self.publish_ackermann and self.ackermann_pub == null {
            self.ackermann_pub = n.publisher(AckermannDrive, "~/cmd_ackermann")
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn on_cmd(self, msg: TwistStamped) -> void {
        if not self.active {
            self.get_logger().warn("Can't accept new commands. subscriber is inactive")
            return
        }
        var stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp == 0 { stamp = self.get_node().now().nanoseconds }
        self.cmd = [msg.twist.linear.x, msg.twist.angular.z]
        self.cmd_stamp_ns = stamp
    }

    fn on_reset(self, req: any, resp: any) -> any {
        self.odom.reset()
        return resp
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            [self.traction_joint + "/velocity", self.steering_joint + "/position"]
        )
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            [self.traction_joint + "/velocity", self.steering_joint + "/position"]
        )
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        if self.command_interfaces.len() != 2 or self.state_interfaces.len() != 2 {
            self.get_logger().error("Either steering or traction interfaces are non existent")
            return TransitionCallbackReturn.ERROR
        }
        self.active = true
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.active = false
        for c in self.command_interfaces { self.values[c.slot] = 0.0 }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_cleanup(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.odom.reset()
        self.active = false
        return TransitionCallbackReturn.SUCCESS
    }

    #: tricycle_controller's `twist_to_ackermann`: the steering angle and traction wheel speed for a twist.
    pub fn twist_to_ackermann(self, vx: float, wz: float) -> list[float] {
        if vx == 0.0 and wz != 0.0 {
            return [if wz > 0.0 {
                _PI / 2.0
            } else {
                -_PI / 2.0
            }, fabs(wz) * self.wheelbase / self.radius]
        }
        let alpha = if wz == 0.0 or vx == 0.0 { 0.0 } else { atan(wz * self.wheelbase / vx) }
        return [alpha, vx / (self.radius * cos(alpha))]
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        let now = time.nanoseconds
        if now - self.cmd_stamp_ns > self.timeout_ns { self.cmd = [0.0, 0.0] }
        let lin = self.cmd[0]
        let ang = self.cmd[1]
        let ws_read = self.values[self.state_interfaces[0].slot]
        let alpha_read = self.values[self.state_interfaces[1].slot]
        let dt = float(period.nanoseconds) / 1e9
        if self.open_loop {
            self.odom.update_open_loop(lin, ang, dt)
        } else {
            if _nan(ws_read) or _nan(alpha_read) {
                self.get_logger().error("Could not read feedback value")
                return ReturnType.ERROR
            }
            self.odom.update(ws_read, alpha_read, dt)
        }
        self.publish(time)
        let target = self.twist_to_ackermann(lin, ang)
        var alpha = target[0]
        var ws = target[1]
        let delta = fabs(alpha - alpha_read)
        let scale = if _lt(delta, _PI / 6.0) {
            1.0
        } elif _lt(_PI / 2.0, delta) {
            0.01
        } else {
            cos(delta)
        }
        ws = ws * scale
        let last = self.previous[1]
        let before = self.previous[0]
        ws = self.traction.limit(ws, last[0], before[0], dt)
        alpha = self.steering.limit(alpha, last[1], before[1], dt)
        let speed = __prim__.f32_round(ws)
        let angle = __prim__.f32_round(alpha)
        self.previous = [last, [speed, angle]]
        if self.ackermann_pub != null {
            self.ackermann_pub.publish(AckermannDrive(speed: speed, steering_angle: angle))
        }
        self.values[self.command_interfaces[0].slot] = ws
        self.values[self.command_interfaces[1].slot] = alpha
        return ReturnType.OK
    }

    fn publish(self, time: Time) -> void {
        let h = self.odom.pose[2]
        let qz = sin(h / 2.0)
        let qw = cos(h / 2.0)
        let stamp = time.to_msg()
        let m = OdometryMsg()
        m.header.stamp = stamp
        m.header.frame_id = self.odom_frame
        m.child_frame_id = self.base_frame
        if not self.odom_only_twist {
            m.pose.pose.position.x = self.odom.pose[0]
            m.pose.pose.position.y = self.odom.pose[1]
            m.pose.pose.orientation.z = qz
            m.pose.pose.orientation.w = qw
        }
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
        if self.enable_tf and self.tf_pub != null {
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
    }
}

register_controller("tricycle_controller/TricycleController", TricycleController)
