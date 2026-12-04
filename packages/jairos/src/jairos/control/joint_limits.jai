#: joint_limits: joint and soft limits from the URDF, from command interface `min`/`max` and from parameters,
#: and the saturation limiter the resource manager runs on commands (a typed-tier kernel per cycle).
from ..node import Node
from ..urdf.model import Joint
from std.math import fabs
from .description import ComponentInfo, InterfaceInfo
from .kernels import limit_joints, is_finite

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

fn _min_max(itf: InterfaceInfo, lo: float, hi: float) -> (bool, float, float) {
    if itf.min == "" and itf.max == "" { return (false, lo, hi) }
    let a = if itf.min != "" { itf.min.to_float() } else { lo }
    let b = if itf.max != "" { itf.max.to_float() } else { hi }
    if a == null or b == null { return (false, lo, hi) }
    return (true, a ?? lo, b ?? hi)
}

#: Apply the `min`/`max` of `joint`'s command interfaces over its URDF `limits` as Jazzy's component
#: parser does (`update_interface_limits`): the most restrictive position, velocity and effort win,
#: `acceleration` sets the deceleration and acceleration limits, `jerk` its `max`, and limits disabled
#: with `<limits enable="false"/>` on the joint or an interface are switched off.
pub fn apply_interface_limits(joint: ComponentInfo, limits: JointLimits) -> JointLimits {
    let big = 1.7976931348623157e308
    if not joint.enable_limits {
        limits.has_position_limits = false
        limits.has_velocity_limits = false
        limits.has_acceleration_limits = false
        limits.has_deceleration_limits = false
        limits.has_jerk_limits = false
        limits.has_effort_limits = false
        limits.min_position = -big
        limits.max_position = big
        limits.max_velocity = big
        limits.max_acceleration = big
        limits.max_deceleration = big
        limits.max_jerk = big
        limits.max_effort = big
        return limits
    }
    for itf in joint.command_interfaces {
        if itf.name == "position" {
            let keep = limits.has_position_limits and itf.enable_limits
            limits.min_position = if keep { limits.min_position } else { -big }
            limits.max_position = if keep { limits.max_position } else { big }
            if itf.enable_limits {
                let (ok, lo, hi) = _min_max(itf, limits.min_position, limits.max_position)
                if ok {
                    limits.min_position = max(lo, limits.min_position)
                    limits.max_position = min(hi, limits.max_position)
                    limits.has_position_limits = true
                }
            }
            limits.has_position_limits = limits.has_position_limits and itf.enable_limits
        } elif itf.name == "velocity" or itf.name == "effort" {
            let vel = itf.name == "velocity"
            let has = if vel { limits.has_velocity_limits } else { limits.has_effort_limits }
            var m = if has {
                if vel {
                    limits.max_velocity
                } else {
                    limits.max_effort
                }
            } else {
                big
            }
            var got = has
            if itf.enable_limits {
                let (ok, lo, hi) = _min_max(itf, -m, m)
                if ok {
                    m = min(min(fabs(lo), hi), m)
                    got = true
                }
            }
            got = got and itf.enable_limits
            if vel {
                limits.max_velocity = m
                limits.has_velocity_limits = got
            } else {
                limits.max_effort = m
                limits.has_effort_limits = got
            }
        } elif itf.name == "acceleration" {
            let (ok, dec, acc) = _min_max(itf, float("nan"), float("nan"))
            if ok {
                if is_finite(dec) {
                    limits.max_deceleration = fabs(dec)
                    if not is_finite(acc) {
                        limits.max_acceleration = fabs(limits.max_deceleration)
                    }
                    limits.has_deceleration_limits = itf.enable_limits
                }
                if is_finite(acc) {
                    limits.max_acceleration = acc
                    if not is_finite(limits.max_deceleration) {
                        limits.max_deceleration = fabs(acc)
                    }
                    limits.has_acceleration_limits = itf.enable_limits
                }
            }
        } elif itf.name == "jerk" {
            let (ok, _lo, hi) = _min_max(itf, float("nan"), float("nan"))
            if itf.max != "" and ok and is_finite(hi) {
                limits.max_jerk = fabs(hi)
                limits.has_jerk_limits = itf.enable_limits
            }
        }
    }
    return limits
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

#: A joint whose actual position is beyond its position limits (by more than 0.0087) while a position is
#: commanded; Jazzy's limiters throw `std::runtime_error` with this message.
pub class JointLimitsError extends RuntimeError {
    pub fn init(self, message: str) { RuntimeError.init(self, message) }
}

#: The joint limiters the resource manager runs over many joints, ported from Jazzy's
#: `JointSaturationLimiter<JointControlInterfacesData>` and, for joints with soft limits, `JointSoftLimiter`:
#: position commands stay inside the position limits and one velocity step of the previous command,
#: velocity inside the velocity limits and what the position limits and acceleration allow, effort inside
#: the effort limits, acceleration inside the acceleration or deceleration limits and jerk inside `max_jerk`.
#: Commands are clamped; an actual position out of bounds throws `JointLimitsError`.
pub class JointSaturationLimiter {
    pub var names: list[str]
    pub var lim: list[float]
    pub var soft: list[float]
    pub var slots: list[int]
    pub var active: list[int]
    pub var commands: list[str]
    pub var prev: list[float]
    pub var bounds: list[float]
    pub var limited: int
    pub var index: dict[str, int]

    pub fn init(self) {
        self.index = {}
        self.names = []
        self.lim = []
        self.soft = []
        self.slots = []
        self.active = []
        self.commands = []
        self.prev = []
        self.bounds = [0.0, 0.0]
        self.limited = 0
    }

    #: Add joint `name` with `limits` and optional `soft` limits (which select the soft limiter), and the
    #: slots of its interfaces in the value list (-1 when absent): actual position, velocity, effort,
    #: acceleration and jerk, then commanded position, velocity, effort, acceleration and jerk.
    pub fn add_joint(
        self,
        name: str,
        limits: JointLimits,
        soft: SoftJointLimits?,
        slots: list[int]
    ) -> void {
        fn b(v: bool) -> float { return if v { 1.0 } else { 0.0 } }
        self.index[name] = self.names.len()
        self.names.push(name)
        self.lim = self.lim +
            [b(limits.has_position_limits), limits.min_position, limits.max_position, b(limits.has_velocity_limits), limits.max_velocity, b(limits.has_acceleration_limits), limits.max_acceleration, b(limits.has_deceleration_limits), limits.max_deceleration, b(limits.has_jerk_limits), limits.max_jerk, b(limits.has_effort_limits), limits.max_effort, b(soft != null)]
        let s = soft ?? SoftJointLimits(float("nan"), float("nan"), float("nan"), float("nan"))
        self.soft = self.soft + [s.min_position, s.max_position, s.k_position, s.k_velocity]
        self.slots = self.slots + slots
        self.active = self.active + slots
        for k in ["position", "velocity", "effort", "acceleration", "jerk"] {
            self.commands.push(name + "/" + k)
        }
        self.prev = self.prev + [0.0, 0.0, 0.0, 0.0, 0.0]
    }

    #: One command of joint `joint` (`kind` 0 position, 1 velocity, 2 effort, 3 acceleration) limited as
    #: Jazzy's per-`set_value` hook does: the joint's actual state, only this command, the shared previous
    #: command, `dt` the controller manager period. Returns the limited value.
    pub fn enforce_one(
        self,
        joint: int,
        kind: int,
        value: float,
        values: list[float],
        dt: float
    ) -> float {
        var scratch: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0, value]
        var slots: list[int] = [-1] * 10
        for k in 0..5 {
            let s = self.slots[joint * 10 + k]
            if s >= 0 {
                scratch[k] = values[s]
                slots[k] = k
            }
        }
        slots[5 + kind] = 5
        var prev = self.prev.slice(joint * 5, joint * 5 + 5)
        let lim = self.lim.slice(joint * 14, joint * 14 + 14)
        let soft = self.soft.slice(joint * 4, joint * 4 + 4)
        let n = limit_joints(scratch, lim, soft, slots, prev, dt, self.bounds)
        if n < 0 {
            throw JointLimitsError(
                f"Joint position is out of bounds for the joint : '{self.names[joint]}' actual position: {scratch[0]} limits: [{lim[1]}, {lim[2]}]. This could be due to a hardware failure (or) the physical limits of the joint being larger than the ones defined in the URDF. Please recheck the URDF and the hardware to verify the joint limits."
            )
        }
        for k in 0..5 { self.prev[joint * 5 + k] = prev[k] }
        self.limited += n
        return scratch[5]
    }

    #: Forget the previous commands.
    pub fn reset(self) -> void { self.prev = self.prev.map(|x| 0.0) }

    #: Limit the commands in `values` for a cycle of `dt` seconds and return how many were out of limits.
    #: With `claimed`, only claimed command interfaces are limited, as in the resource manager.
    pub fn enforce(self, values: list[float], dt: float, claimed: dict[str, str]? = null) -> int {
        var slots = self.slots
        if claimed != null {
            let c = claimed ?? {}
            for j in 0..self.names.len() {
                for k in 0..5 {
                    let i = j * 10 + 5 + k
                    self.active[i] = if c.has(self.commands[j * 5 + k]) {
                        self.slots[i]
                    } else {
                        -1
                    }
                }
            }
            slots = self.active
        }
        let n = limit_joints(values, self.lim, self.soft, slots, self.prev, dt, self.bounds)
        if n < 0 {
            let j = -n - 1
            let ap = values[slots[j * 10]]
            let l = j * 14
            throw JointLimitsError(
                f"Joint position is out of bounds for the joint : '{self.names[j]}' actual position: {ap} limits: [{self.lim[l + 1]}, {self.lim[l + 2]}]. This could be due to a hardware failure (or) the physical limits of the joint being larger than the ones defined in the URDF. Please recheck the URDF and the hardware to verify the joint limits."
            )
        }
        self.limited += n
        return n
    }
}
