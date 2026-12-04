#: mecanum_drive_controller/MecanumDriveController: chainable twist references (x, y, yaw) to four mecanum
#: wheel velocities, odometry from wheel velocities, `~/odometry`, `~/tf_odometry` and `~/controller_state`.
from std.math import sin, cos
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...msg.geometry_msgs import TwistStamped, TransformStamped, Twist, Vector3
from ...msg.nav_msgs import Odometry as OdometryMsg
from ...msg.tf2_msgs import TFMessage
from ...msg.control_msgs import MecanumDriveControllerState
from ..hardware import ReturnType
from ..controller import ChainableControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import is_finite
from ..rate_limiter import RateLimiter

let _WHEELS = ["front_left", "front_right", "rear_right", "rear_left"]
let _AXES = ["linear.x", "linear.y", "angular.z"]
let _LIMITS = [
    "min_velocity",
    "max_velocity",
    "max_acceleration_reverse",
    "max_acceleration",
    "max_deceleration",
    "max_deceleration_reverse",
    "min_jerk",
    "max_jerk",
]

#: mecanum_drive_controller's Odometry: base velocities from the four wheel velocities (front left, rear left,
#: rear right, front right), with the base frame offset `(x, y, theta)` from the robot center.
pub class MecanumOdometry {
    pub var x: float
    pub var y: float
    pub var heading: float
    pub var vx: float
    pub var vy: float
    pub var wz: float
    pub var lxly: float
    pub var radius: float
    pub var offset: list[float]

    pub fn init(
        self,
        lxly: float = 0.0,
        radius: float = 0.0,
        offset: list[float] = [0.0, 0.0, 0.0]
    ) {
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0
        self.lxly = lxly
        self.radius = radius
        self.offset = offset
    }

    #: Integrate wheel velocities (rad/s) over `dt`; false when `dt` is under 0.1 ms.
    pub fn update(self, fl: float, rl: float, rr: float, fr: float, dt: float) -> bool {
        if dt < 0.0001 { return false }
        let r = self.radius
        let cx = 0.25 * r * (fl + rl + rr + fr)
        let cy = 0.25 * r * (-fl + rl - rr + fr)
        let wz = 0.25 * r / self.lxly * (-fl - rl + rr + fr)
        let c = cos(-self.offset[2])
        let s = sin(-self.offset[2])
        let bx = c * cx - s * cy
        let by = s * cx + c * cy
        let tx = c * -self.offset[0] - s * -self.offset[1]
        let ty = s * -self.offset[0] + c * -self.offset[1]
        self.vx = bx + ty * wz
        self.vy = by - tx * wz
        self.wz = wz
        self.heading += wz * dt
        let ch = cos(self.heading)
        let sh = sin(self.heading)
        self.x += (ch * self.vx - sh * self.vy) * dt
        self.y += (sh * self.vx + ch * self.vy) * dt
        return true
    }
}

#: The controller. Parameters as in ros2_controllers: `<wheel>_wheel_command_joint_name` and the optional
#: `<wheel>_wheel_state_joint_name` for front_left, front_right, rear_right and rear_left, `reference_timeout`,
#: `kinematics.base_frame_offset.x|y|theta`, `kinematics.wheels_radius`,
#: `kinematics.sum_of_robot_center_projection_on_X_Y_axis`, `base_frame_id`, `odom_frame_id`, `enable_odom_tf`,
#: and the covariance diagonals.
pub class MecanumDriveController extends ChainableControllerInterface {
    pub var commands: list[str]
    pub var states: list[str]
    pub var timeout_ns: int
    pub var odom: MecanumOdometry
    pub var odom_frame: str
    pub var base_frame: str
    pub var enable_tf: bool
    pub var pose_cov: list[float]
    pub var twist_cov: list[float]
    pub var ref: list[float]
    pub var ref_stamp: int
    pub var have_ref: bool
    pub var sub: any
    pub var odom_pub: any
    pub var tf_pub: any
    pub var state_pub: any
    pub var limiters: list[RateLimiter]
    pub var previous: list[list[float]]

    pub fn init(self) {
        super.init()
        self.limiters = [RateLimiter(), RateLimiter(), RateLimiter()]
        self.previous = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        self.chainable = true
        self.commands = []
        self.states = []
        self.timeout_ns = 0
        self.odom = MecanumOdometry()
        self.odom_frame = "odom"
        self.base_frame = "base_link"
        self.enable_tf = true
        self.pose_cov = [0.0] * 6
        self.twist_cov = [0.0] * 6
        self.ref = [0.0, 0.0, 0.0]
        self.ref_stamp = 0
        self.have_ref = false
        self.sub = null
        self.odom_pub = null
        self.tf_pub = null
        self.state_pub = null
    }

    pub fn on_init(self) -> TransitionCallbackReturn {
        for w in _WHEELS {
            self.param(w + "_wheel_command_joint_name", "")
            self.param(w + "_wheel_state_joint_name", "")
        }
        self.param("reference_timeout", 0.0)
        for k in ["x", "y", "theta"] { self.param("kinematics.base_frame_offset." + k, 0.0) }
        self.param("kinematics.wheels_radius", 0.0)
        self.param("kinematics.sum_of_robot_center_projection_on_X_Y_axis", 0.0)
        self.param("base_frame_id", "base_link")
        self.param("odom_frame_id", "odom")
        self.param("enable_odom_tf", true)
        self.floats("pose_covariance_diagonal")
        self.floats("twist_covariance_diagonal")
        for a in _AXES {
            for l in _LIMITS { self.param(a + "." + l, float("nan")) }
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.commands = _WHEELS.map(|w| str(self.param(w + "_wheel_command_joint_name", "")))
        if self.commands.any(|c| c == "") {
            self.get_logger().error(
                "all four '<wheel>_wheel_command_joint_name' parameters are required"
            )
            return TransitionCallbackReturn.ERROR
        }
        var states: list[str] = []
        for (i, w) in _WHEELS.enumerate() {
            let s: str = self.param(w + "_wheel_state_joint_name", "")
            states.push(if s == "" { self.commands[i] } else { s })
        }
        self.states = states
        let radius: float = self.param("kinematics.wheels_radius", 0.0)
        let lxly: float = self.param("kinematics.sum_of_robot_center_projection_on_X_Y_axis", 0.0)
        if radius <= 0.0 or lxly <= 0.0 {
            self.get_logger().error(
                "'kinematics.wheels_radius' and 'kinematics.sum_of_robot_center_projection_on_X_Y_axis' must be positive"
            )
            return TransitionCallbackReturn.ERROR
        }
        let offset = ["x", "y", "theta"].map(
            |k| float(self.param("kinematics.base_frame_offset." + k, 0.0))
        )
        self.odom = MecanumOdometry(lxly, radius, offset)
        self.timeout_ns = int(float(self.param("reference_timeout", 0.0)) * 1e9)
        self.base_frame = self.param("base_frame_id", "base_link")
        self.odom_frame = self.param("odom_frame_id", "odom")
        self.enable_tf = self.param("enable_odom_tf", true)
        let pc = self.floats("pose_covariance_diagonal")
        let tc = self.floats("twist_covariance_diagonal")
        self.pose_cov = if pc.len() == 6 { pc } else { [0.0] * 6 }
        self.twist_cov = if tc.len() == 6 { tc } else { [0.0] * 6 }
        try {
            self.limiters = _AXES.map(|a| self.limiter_for(a))
        } catch err: ValueError {
            self.get_logger().error(f"Failed to configure speed limiters: {err.message}")
            return TransitionCallbackReturn.ERROR
        }
        self.previous = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        let n = self.get_node()
        if self.sub == null {
            self.sub = n.subscribe(TwistStamped, "~/reference", self.on_reference)
            self.odom_pub = n.publisher(OdometryMsg, "~/odometry")
            self.tf_pub = n.publisher(TFMessage, "~/tf_odometry")
            self.state_pub = n.publisher(MecanumDriveControllerState, "~/controller_state")
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn limiter_for(self, axis: str) -> RateLimiter {
        let v = _LIMITS.map(|l| float(self.param(axis + "." + l, float("nan"))))
        return RateLimiter(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7])
    }

    fn on_reference(self, msg: TwistStamped) -> void {
        var stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp == 0 { stamp = self.get_node().now().nanoseconds }
        self.ref = [msg.twist.linear.x, msg.twist.linear.y, msg.twist.angular.z]
        self.ref_stamp = stamp
        self.have_ref = true
    }

    pub fn on_export_reference_interfaces(self) -> list[str] {
        return ["linear/x/velocity", "linear/y/velocity", "angular/z/velocity"]
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            self.commands.map(|j| j + "/velocity")
        )
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            self.states.map(|j| j + "/velocity")
        )
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        for i in 0..3 { self.set_reference(i, float("nan")) }
        self.have_ref = false
        self.previous = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        for c in self.command_interfaces { self.values[c.slot] = float("nan") }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn update_reference_from_subscribers(self, time: Time, period: Duration) -> ReturnType {
        if not self.have_ref { return ReturnType.OK }
        if self.timeout_ns == 0 or time.nanoseconds - self.ref_stamp <= self.timeout_ns {
            for i in 0..3 { self.set_reference(i, self.ref[i]) }
            if self.timeout_ns == 0 { self.have_ref = false }
        } else {
            for i in 0..3 { self.set_reference(i, 0.0) }
        }
        return ReturnType.OK
    }

    pub fn update_and_write_commands(self, time: Time, period: Duration) -> ReturnType {
        let s = self.state_interfaces.map(|i| self.values[i.slot])
        if s.all(|v| v == v) {
            self.odom.update(s[0], s[3], s[2], s[1], float(period.nanoseconds) / 1e9)
        }
        var vx = self.get_reference(0)
        var vy = self.get_reference(1)
        var wz = self.get_reference(2)
        var wheels = [0.0, 0.0, 0.0, 0.0]
        if vx == vx and vy == vy and wz == wz {
            let dt = float(period.nanoseconds) / 1e9
            let last = self.previous[1]
            let before = self.previous[0]
            vx = self.limiters[0].limit(vx, last[0], before[0], dt)
            vy = self.limiters[1].limit(vy, last[1], before[1], dt)
            wz = self.limiters[2].limit(wz, last[2], before[2], dt)
            self.previous = [last, [vx, vy, wz]]
            let th = self.odom.offset[2]
            let c = cos(th)
            let sn = sin(th)
            let cx = c * vx - sn * vy + self.odom.offset[1] * wz
            let cy = sn * vx + c * vy - self.odom.offset[0] * wz
            let k = self.odom.lxly * wz
            let r = self.odom.radius
            wheels = [(cx - cy - k) / r, (cx + cy + k) / r, (cx - cy + k) / r, (cx + cy - k) / r]
        } else {
            self.previous = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        }
        for i in 0..4 { self.values[self.command_interfaces[i].slot] = wheels[i] }
        if self.timeout_ns == 0 {
            for i in 0..3 { self.set_reference(i, float("nan")) }
        }
        self.publish(time, wheels, vx, vy, wz)
        return ReturnType.OK
    }

    fn publish(self, time: Time, wheels: list[float], vx: float, vy: float, wz: float) -> void {
        let stamp = time.to_msg()
        let o = self.odom
        let qz = sin(o.heading / 2.0)
        let qw = cos(o.heading / 2.0)
        let m = OdometryMsg()
        m.header.stamp = stamp
        m.header.frame_id = self.odom_frame
        m.child_frame_id = self.base_frame
        m.pose.pose.position.x = o.x
        m.pose.pose.position.y = o.y
        m.pose.pose.orientation.z = qz
        m.pose.pose.orientation.w = qw
        m.twist.twist.linear.x = o.vx
        m.twist.twist.linear.y = o.vy
        m.twist.twist.angular.z = o.wz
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
            t.transform.translation.x = o.x
            t.transform.translation.y = o.y
            t.transform.rotation.z = qz
            t.transform.rotation.w = qw
            self.tf_pub.publish(TFMessage(transforms: [t]))
        }
        let st = MecanumDriveControllerState()
        st.header.stamp = stamp
        st.front_left_wheel_velocity = wheels[0]
        st.front_right_wheel_velocity = wheels[1]
        st.back_right_wheel_velocity = wheels[2]
        st.back_left_wheel_velocity = wheels[3]
        st.reference_velocity = Twist(Vector3(vx, vy, 0.0), Vector3(0.0, 0.0, wz))
        self.state_pub.publish(st)
    }
}

register_controller("mecanum_drive_controller/MecanumDriveController", MecanumDriveController)
