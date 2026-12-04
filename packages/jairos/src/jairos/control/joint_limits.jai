#: joint_limits: joint and soft limits from the URDF, from command interface `min`/`max` and from parameters,
#: and the saturation limiter the resource manager runs on commands (a typed-tier kernel per cycle).
from ..node import Node
from ..urdf.model import Joint
from .kernels import limit_joints

#: Hard limits of one joint, as joint_limits::JointLimits.
pub class JointLimits {
    pub var has_position_limits: bool
    pub var min_position: float
    pub var max_position: float
    pub var has_velocity_limits: bool
    pub var max_velocity: float
    pub var has_acceleration_limits: bool
    pub var max_acceleration: float
    pub var has_deceleration_limits: bool
    pub var max_deceleration: float
    pub var has_jerk_limits: bool
    pub var max_jerk: float
    pub var has_effort_limits: bool
    pub var max_effort: float
    pub var angle_wraparound: bool

    pub fn init(self) {
        self.has_position_limits = false
        self.min_position = float("nan")
        self.max_position = float("nan")
        self.has_velocity_limits = false
        self.max_velocity = float("nan")
        self.has_acceleration_limits = false
        self.max_acceleration = float("nan")
        self.has_deceleration_limits = false
        self.max_deceleration = float("nan")
        self.has_jerk_limits = false
        self.max_jerk = float("nan")
        self.has_effort_limits = false
        self.max_effort = float("nan")
        self.angle_wraparound = false
    }

    #: Tighten to `[lower, upper]` for interface `kind` (`position`, `velocity` or `effort`), as a command
    #: interface's `min`/`max` params do.
    pub fn restrict(self, kind: str, lower: float, upper: float) -> void {
        if kind == "position" {
            if not self.has_position_limits {
                self.has_position_limits = true
                self.min_position = lower
                self.max_position = upper
            } else {
                self.min_position = max(self.min_position, lower)
                self.max_position = min(self.max_position, upper)
            }
        } elif kind == "velocity" {
            let m = min(-lower, upper)
            self.max_velocity = if self.has_velocity_limits { min(self.max_velocity, m) } else { m }
            self.has_velocity_limits = true
        } elif kind == "effort" {
            let m = min(-lower, upper)
            self.max_effort = if self.has_effort_limits { min(self.max_effort, m) } else { m }
            self.has_effort_limits = true
        }
    }
}

#: Soft limits from `<safety_controller>`: positions and the position and velocity gains.
pub class SoftJointLimits {
    pub var min_position: float
    pub var max_position: float
    pub var k_position: float
    pub var k_velocity: float

    pub fn init(
        self,
        min_position: float = 0.0,
        max_position: float = 0.0,
        k_position: float = 0.0,
        k_velocity: float = 0.0
    ) {
        self.min_position = min_position
        self.max_position = max_position
        self.k_position = k_position
        self.k_velocity = k_velocity
    }
}

#: The hard limits URDF `joint` declares (joint_limits_urdf's `getJointLimits`): position limits for revolute
#: and prismatic joints, velocity and effort when positive, angle wraparound for continuous joints.
pub fn limits_from_urdf(joint: Joint) -> JointLimits {
    let out = JointLimits()
    let lim = joint.limit
    if lim != null {
        let l = lim ?? (throw ValueError("limit"))
        if joint.kind == "revolute" or joint.kind == "prismatic" {
            out.has_position_limits = true
            out.min_position = l.lower
            out.max_position = l.upper
        }
        if l.velocity > 0.0 {
            out.has_velocity_limits = true
            out.max_velocity = l.velocity
        }
        if l.effort > 0.0 {
            out.has_effort_limits = true
            out.max_effort = l.effort
        }
    }
    if joint.kind == "continuous" { out.angle_wraparound = true }
    return out
}

#: The soft limits of URDF `joint` (its `<safety_controller>`), or null.
pub fn soft_limits_from_urdf(joint: Joint) -> SoftJointLimits? {
    let s = joint.safety
    if s == null { return null }
    let sc = s ?? (throw ValueError("safety"))
    return SoftJointLimits(sc.soft_lower_limit, sc.soft_upper_limit, sc.k_position, sc.k_velocity)
}

#: Apply `joint_limits.<joint>.*` parameters of `node` over `limits` (joint_limits_rosparam): `has_*` and
#: `min_position`, `max_position`, `max_velocity`, `max_acceleration`, `max_deceleration`, `max_jerk`,
#: `max_effort`, `angle_wraparound`. A parameter may only tighten what the URDF allows.
pub fn declare_joint_limits(node: Node, joint: str, limits: JointLimits) -> JointLimits {
    let p = f"joint_limits.{joint}."
    fn get(name: str, fallback: any) -> any {
        if not node.has_parameter(p + name) { node.declare_parameter(p + name, fallback) }
        return node.get_parameter(p + name).value
    }
    if get("has_position_limits", limits.has_position_limits) {
        let lo: float = get("min_position", if limits.has_position_limits {
            limits.min_position
        } else {
            -1e308
        })
        let hi: float = get("max_position", if limits.has_position_limits {
            limits.max_position
        } else {
            1e308
        })
        limits.restrict("position", lo, hi)
    } else {
        limits.has_position_limits = false
    }
    if get("has_velocity_limits", limits.has_velocity_limits) {
        let v: float = get("max_velocity", if limits.has_velocity_limits {
            limits.max_velocity
        } else {
            1e308
        })
        limits.restrict("velocity", -v, v)
    } else {
        limits.has_velocity_limits = false
    }
    if get("has_effort_limits", limits.has_effort_limits) {
        let e: float = get("max_effort", if limits.has_effort_limits {
            limits.max_effort
        } else {
            1e308
        })
        limits.restrict("effort", -e, e)
    } else {
        limits.has_effort_limits = false
    }
    limits.has_acceleration_limits = get("has_acceleration_limits", limits.has_acceleration_limits)
    if limits.has_acceleration_limits { limits.max_acceleration = get("max_acceleration", 0.0) }
    limits.has_deceleration_limits = get("has_deceleration_limits", limits.has_deceleration_limits)
    if limits.has_deceleration_limits { limits.max_deceleration = get("max_deceleration", 0.0) }
    limits.has_jerk_limits = get("has_jerk_limits", limits.has_jerk_limits)
    if limits.has_jerk_limits { limits.max_jerk = get("max_jerk", 0.0) }
    limits.angle_wraparound = get("angle_wraparound", limits.angle_wraparound)
    return limits
}

#: The saturation limiter over many joints: position commands are kept inside the position limits and within
#: one velocity step of the previous command, velocity commands inside the velocity limits (and what the
#: position limits and acceleration allow), effort inside the effort limits, acceleration inside the
#: acceleration or deceleration limits; soft limits tighten all of these near the soft bounds.
pub class JointSaturationLimiter {
    pub var names: list[str]
    pub var lim: list[float]
    pub var soft: list[float]
    pub var slots: list[int]
    pub var prev: list[float]
    pub var limited: int

    pub fn init(self) {
        self.names = []
        self.lim = []
        self.soft = []
        self.slots = []
        self.prev = []
        self.limited = 0
    }

    #: Add joint `name` with `limits` and optional `soft` limits, and the slots of its state and command
    #: interfaces in the value list (-1 when absent): actual position and velocity, commanded position,
    #: velocity, effort and acceleration.
    pub fn add_joint(
        self,
        name: str,
        limits: JointLimits,
        soft: SoftJointLimits?,
        slots: list[int]
    ) -> void {
        fn b(v: bool) -> float { return if v { 1.0 } else { 0.0 } }
        self.names.push(name)
        self.lim = self.lim +
            [b(limits.has_position_limits), limits.min_position, limits.max_position, b(limits.has_velocity_limits), limits.max_velocity, b(limits.has_acceleration_limits), limits.max_acceleration, b(limits.has_deceleration_limits), limits.max_deceleration, b(limits.has_effort_limits), limits.max_effort, b(soft != null)]
        let s = soft ?? SoftJointLimits()
        self.soft = self.soft + [s.min_position, s.max_position, s.k_position, s.k_velocity]
        self.slots = self.slots + slots
        self.prev = self.prev + [float("nan"), float("nan"), float("nan"), float("nan")]
    }

    #: Forget the previous commands (on activation).
    pub fn reset(self) -> void { self.prev = self.prev.map(|x| float("nan")) }

    #: Clamp the commands in `values` for a cycle of `dt` seconds; returns how many were changed.
    pub fn enforce(self, values: list[float], dt: float) -> int {
        let n = limit_joints(values, self.lim, self.soft, self.slots, self.prev, dt)
        self.limited += n
        return n
    }
}
