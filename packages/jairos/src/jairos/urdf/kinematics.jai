#: Forward kinematics and joint limits for a parsed URDF: the transforms robot_state_publisher computes from joint positions.
from std.math import sin, cos, sqrt
from jairos.msg.geometry_msgs import TransformStamped
from jairos.msg.std_msgs import Header
from jairos.tf2.math import Vector3, Quaternion, Transform
from jairos.tf2.buffer import make_stamp
from .model import Robot, Joint, Origin

fn _origin_transform(o: Origin) -> Transform {
    return Transform(
        Vector3(o.xyz[0], o.xyz[1], o.xyz[2]),
        Quaternion.from_rpy(o.rpy[0], o.rpy[1], o.rpy[2])
    )
}

#: The pose of a joint's child frame in its parent frame at `position`: the joint origin followed by the joint motion.
#: Revolute and continuous joints turn about their axis, prismatic joints slide along it, other types stay at the origin.
pub fn joint_transform(joint: Joint, position: float) -> Transform {
    let base = _origin_transform(joint.origin)
    let axis = Vector3(joint.axis[0], joint.axis[1], joint.axis[2])
    if joint.kind == "revolute" or joint.kind == "continuous" {
        if axis.length2() == 0.0 { return base }
        let half = position * 0.5
        let s = sin(half)
        return base *
            Transform(Vector3(), Quaternion(axis.x * s, axis.y * s, axis.z * s, cos(half)))
    }
    if joint.kind == "prismatic" { return base * Transform(axis * position, Quaternion()) }
    return base
}

#: Forward kinematics, joint limits and the transform messages robot_state_publisher sends, for one robot.
#:
#: ```
#: let model = KinematicModel(robot)
#: model.link_poses({"shoulder_pan": 0.5})["forearm"].origin     # the forearm origin in the root frame
#: ```
pub class KinematicModel {
    pub let robot: Robot

    pub fn init(self, robot: Robot) { self.robot = robot }

    #: The scalar position of `joint` for the given `positions`: an explicit value, or the mimicked master when `use_mimic` is on and the master is known.
    pub fn joint_position(
        self,
        joint: Joint,
        positions: dict[str, float],
        use_mimic: bool = true
    ) -> float {
        let mimic = joint.mimic
        if use_mimic and mimic is not null and positions.has(mimic.joint) {
            return mimic.multiplier * positions[mimic.joint] + mimic.offset
        }
        return positions.get(joint.name) ?? 0.0
    }

    #: Each joint's child pose in its parent frame, by joint name. Floating and planar joints take their pose from `free` (identity when absent).
    pub fn joint_poses(
        self,
        positions: dict[str, float],
        use_mimic: bool = true,
        free: dict[str, Transform]? = null
    ) -> dict[str, Transform] {
        var out: dict[str, Transform] = {}
        for j in self.robot.joints {
            if j.kind == "floating" or j.kind == "planar" {
                let given = if free is null { null } else { free.get(j.name) }
                out[j.name] = if given is null {
                    _origin_transform(j.origin)
                } else {
                    _origin_transform(j.origin) * given
                }
            } else {
                out[j.name] = joint_transform(j, self.joint_position(j, positions, use_mimic))
            }
        }
        return out
    }

    #: Every link's pose in the root link frame, by link name.
    pub fn link_poses(
        self,
        positions: dict[str, float],
        use_mimic: bool = true,
        free: dict[str, Transform]? = null
    ) -> dict[str, Transform] {
        let local = self.joint_poses(positions, use_mimic, free)
        var out: dict[str, Transform] = {}
        out[self.robot.root] = Transform()
        var stack: list[str] = [self.robot.root]
        while stack.len() > 0 {
            let parent = stack.pop()
            for j in self.robot.child_joints(parent) {
                out[j.child] = out[parent] * local[j.name]
                stack.push(j.child)
            }
        }
        return out
    }

    #: The pose of `link` in the root frame.
    pub fn forward_kinematics(
        self,
        link: str,
        positions: dict[str, float],
        use_mimic: bool = true
    ) -> Transform {
        let poses = self.link_poses(positions, use_mimic)
        return poses[link] ?? (throw KeyError(f"no link named {link}"))
    }

    fn _stamped(self, joint: Joint, t: Transform, ns: int, prefix: str) -> TransformStamped {
        let m = TransformStamped(
            Header(make_stamp(ns), prefix + joint.parent),
            prefix + joint.child
        )
        m.transform = t.to_msg()
        return m
    }

    #: What robot_state_publisher sends on `/tf_static`: one transform per fixed, floating or planar joint, child in parent frame.
    pub fn static_transforms(self, ns: int = 0, prefix: str = "") -> list[TransformStamped] {
        var out: list[TransformStamped] = []
        for j in self.robot.joints {
            if not j.is_movable() {
                out.push(self._stamped(j, _origin_transform(j.origin), ns, prefix))
            }
        }
        return out
    }

    #: What robot_state_publisher sends on `/tf` for `positions`: one transform per revolute, continuous or prismatic joint.
    pub fn moving_transforms(
        self,
        positions: dict[str, float],
        ns: int,
        prefix: str = "",
        use_mimic: bool = true
    ) -> list[TransformStamped] {
        var out: list[TransformStamped] = []
        for j in self.robot.joints {
            if j.is_movable() {
                out.push(
                    self._stamped(
                        j,
                        joint_transform(j, self.joint_position(j, positions, use_mimic)),
                        ns,
                        prefix
                    )
                )
            }
        }
        return out
    }

    #: `(lower, upper)` for each limited joint: the declared bounds, or none for a continuous joint.
    pub fn joint_limits(self) -> dict[str, tuple[float, float]] {
        var out: dict[str, tuple[float, float]] = {}
        for j in self.robot.joints {
            let limit = j.limit
            if limit is not null and (j.kind == "revolute" or j.kind == "prismatic") {
                out[j.name] = (limit.lower, limit.upper)
            }
        }
        return out
    }

    #: The names of joints in `positions` that lie outside their limits.
    pub fn out_of_limits(self, positions: dict[str, float]) -> list[str] {
        var out: list[str] = []
        let limits = self.joint_limits()
        for name in positions.keys() {
            let bounds = limits.get(name)
            if bounds is not null and (positions[name] < bounds[0] or positions[name] > bounds[1]) {
                out.push(name)
            }
        }
        return out
    }

    #: `positions` with every limited joint clamped into its bounds.
    pub fn clamp_to_limits(self, positions: dict[str, float]) -> dict[str, float] {
        var out: dict[str, float] = {}
        let limits = self.joint_limits()
        for name in positions.keys() {
            let bounds = limits.get(name)
            var v = positions[name]
            if bounds is not null { v = min(max(v, bounds[0]), bounds[1]) }
            out[name] = v
        }
        return out
    }
}
