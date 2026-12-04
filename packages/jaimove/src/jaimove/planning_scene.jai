#: PlanningScene: the robot's current state, world objects, attached objects and the ACM, updated from
#: `moveit_msgs` messages as MoveIt's `PlanningScene` is, with state and path validity checks.
from std.math import sqrt
from jairos.msg.moveit_msgs import CollisionObject, AttachedCollisionObject, PlanningScene as PlanningSceneMsg
from jairos.msg.moveit_msgs import AllowedCollisionMatrix as AcmMsg, AllowedCollisionEntry, RobotState as RobotStateMsg
from jairos.msg.moveit_msgs import LinkPadding
from jairos.msg.geometry_msgs import Pose, Point, Quaternion
from .kernels import compose
from .model import RobotModel, JointModelGroup, ModelError
from .state import RobotState
from .collision import CollisionEnv, AllowedCollisionMatrix, Body, Shape, shape_from_primitive, CollisionResult

let IDENTITY: list[float] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]

#: A `geometry_msgs/Pose` as 12 floats.
pub fn pose_to_12(p: Pose) -> list[float] {
    var x = p.orientation.x
    var y = p.orientation.y
    var z = p.orientation.z
    var w = p.orientation.w
    let n = sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12 {
        w = 1.0
    } else {
        x /= n
        y /= n
        z /= n
        w /= n
    }
    return [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        p.position.x,
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        p.position.y,
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
        p.position.z,
    ]
}

#: 12 floats as a `geometry_msgs/Pose`.
pub fn pose_from_12(t: list[float]) -> Pose {
    let tr = t[0] + t[5] + t[10]
    var x = 0.0
    var y = 0.0
    var z = 0.0
    var w = 1.0
    if tr > 0.0 {
        let s = sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (t[9] - t[6]) / s
        y = (t[2] - t[8]) / s
        z = (t[4] - t[1]) / s
    } elif t[0] > t[5] and t[0] > t[10] {
        let s = sqrt(1.0 + t[0] - t[5] - t[10]) * 2.0
        w = (t[9] - t[6]) / s
        x = 0.25 * s
        y = (t[1] + t[4]) / s
        z = (t[2] + t[8]) / s
    } elif t[5] > t[10] {
        let s = sqrt(1.0 + t[5] - t[0] - t[10]) * 2.0
        w = (t[2] - t[8]) / s
        x = (t[1] + t[4]) / s
        y = 0.25 * s
        z = (t[6] + t[9]) / s
    } else {
        let s = sqrt(1.0 + t[10] - t[0] - t[5]) * 2.0
        w = (t[4] - t[1]) / s
        x = (t[2] + t[8]) / s
        y = (t[6] + t[9]) / s
        z = 0.25 * s
    }
    return Pose(
        position: Point(x: t[3], y: t[7], z: t[11]),
        orientation: Quaternion(x: x, y: y, z: z, w: w)
    )
}

#: The inverse of a 12-float rigid transform.
pub fn inverse_12(t: list[float]) -> list[float] {
    return [
        t[0],
        t[4],
        t[8],
        -(t[0] * t[3] + t[4] * t[7] + t[8] * t[11]),
        t[1],
        t[5],
        t[9],
        -(t[1] * t[3] + t[5] * t[7] + t[9] * t[11]),
        t[2],
        t[6],
        t[10],
        -(t[2] * t[3] + t[6] * t[7] + t[10] * t[11]),
    ]
}

#: `a * b` for 12-float transforms.
pub fn mul_12(a: list[float], b: list[float]) -> list[float] {
    var out: list[float] = [0.0] * 12
    compose(a, 0, b, 0, out, 0)
    return out
}

#: The planning scene.
pub class PlanningScene {
    pub let model: RobotModel
    pub var name: str
    pub var current_state: RobotState
    pub var env: CollisionEnv
    pub var acm: AllowedCollisionMatrix
    pub var objects: dict[str, CollisionObject]
    pub var attached_messages: dict[str, AttachedCollisionObject]

    pub fn init(self, model: RobotModel, name: str = "") {
        self.model = model
        self.name = name
        self.current_state = RobotState(model)
        self.env = CollisionEnv(model)
        self.acm = AllowedCollisionMatrix.from_model(model)
        self.objects = {}
        self.attached_messages = {}
    }

    #: The model frame transform of frame `frame` (model frame, a link, a world or an attached object) in `state`.
    pub fn frame_transform(self, frame: str, state: RobotState? = null) -> list[float] {
        let s = state ?? self.current_state
        if frame == "" or frame == self.model.root_frame or frame == "/" + self.model.root_frame {
            return IDENTITY
        }
        if self.model.link_index.has(frame) { return s.global_transform(frame) }
        if self.objects.has(frame) { return pose_to_12(self.objects[frame].pose) }
        if self.attached_messages.has(frame) {
            let a = self.attached_messages[frame]
            return mul_12(s.global_transform(a.link_name), pose_to_12(a.object.pose))
        }
        throw ModelError(f"unknown frame '{frame}'")
    }

    fn body_from(self, msg: CollisionObject, frame: list[float]) -> Body {
        let body = Body(msg.id)
        let base = mul_12(frame, pose_to_12(msg.pose))
        for (i, prim) in msg.primitives.enumerate() {
            let shape = shape_from_primitive(prim.type_, prim.dimensions) ?? (throw ModelError(f"unsupported primitive type {prim.type_} in '{msg.id}'"))
            let local = if i < msg.primitive_poses.len() {
                pose_to_12(msg.primitive_poses[i])
            } else {
                IDENTITY
            }
            body.add(shape, mul_12(base, local))
        }
        for (i, mesh) in msg.meshes.enumerate() {
            var v: list[float] = []
            for p in mesh.vertices { v = v + [p.x, p.y, p.z] }
            var t: list[int] = []
            for tri in mesh.triangles {
                t = t +
                    [int(tri.vertex_indices[0]), int(tri.vertex_indices[1]), int(tri.vertex_indices[2])]
            }
            let local = if i < msg.mesh_poses.len() {
                pose_to_12(msg.mesh_poses[i])
            } else {
                IDENTITY
            }
            body.add(Shape.mesh(v, t), mul_12(base, local))
        }
        return body
    }

    fn rebased(self, msg: CollisionObject, frame_id: str, pose: list[float]) -> CollisionObject {
        let o = CollisionObject()
        o.id = msg.id
        o.header.frame_id = frame_id
        o.pose = pose_from_12(pose)
        o.type_ = msg.type_
        o.primitives = msg.primitives
        o.primitive_poses = msg.primitive_poses
        o.meshes = msg.meshes
        o.mesh_poses = msg.mesh_poses
        o.subframe_names = msg.subframe_names
        o.subframe_poses = msg.subframe_poses
        o.operation = CollisionObject.ADD
        return o
    }

    #: Apply a `CollisionObject`: ADD replaces, APPEND adds shapes, MOVE moves (pose only), REMOVE removes
    #: (an empty id removes every world object). Returns false when the object is unknown for MOVE or REMOVE.
    pub fn apply_collision_object(self, msg: CollisionObject) -> bool {
        if msg.operation == CollisionObject.REMOVE {
            if msg.id == "" {
                self.env.clear_world()
                self.objects = {}
                return true
            }
            if not self.env.world.has(msg.id) { return false }
            self.env.remove_world(msg.id)
            self.objects.remove(msg.id)
            return true
        }
        let base = mul_12(self.frame_transform(msg.header.frame_id), pose_to_12(msg.pose))
        let root = self.model.root_frame
        if msg.operation == CollisionObject.MOVE {
            let old = self.objects.get(msg.id)
            if old == null { return false }
            let o = self.rebased(old ?? (throw ModelError("object")), root, base)
            self.objects[msg.id] = o
            self.env.add_world(self.body_from(o, IDENTITY))
            return true
        }
        if msg.operation == CollisionObject.APPEND and self.objects.has(msg.id) {
            let o = self.objects[msg.id]
            let rel = mul_12(inverse_12(pose_to_12(o.pose)), base)
            for (i, prim) in msg.primitives.enumerate() {
                o.primitives.push(prim)
                o.primitive_poses.push(pose_from_12(mul_12(rel, if i < msg.primitive_poses.len() {
                    pose_to_12(msg.primitive_poses[i])
                } else {
                    IDENTITY
                })))
            }
            for (i, mesh) in msg.meshes.enumerate() {
                o.meshes.push(mesh)
                o.mesh_poses.push(pose_from_12(mul_12(rel, if i < msg.mesh_poses.len() {
                    pose_to_12(msg.mesh_poses[i])
                } else {
                    IDENTITY
                })))
            }
            self.env.add_world(self.body_from(o, IDENTITY))
            return true
        }
        let o = self.rebased(msg, root, base)
        self.objects[msg.id] = o
        self.env.add_world(self.body_from(o, IDENTITY))
        return true
    }

    #: Attach (ADD) or detach (REMOVE) an object. Attaching an existing world object moves it onto the link
    #: keeping its pose; detaching puts it back into the world where the link holds it.
    pub fn process_attached_collision_object(self, msg: AttachedCollisionObject) -> bool {
        let id = msg.object.id
        if msg.object.operation == CollisionObject.REMOVE {
            if id == "" {
                for name in self.env.attached.keys() { self.detach(name) }
                return true
            }
            if not self.env.attached.has(id) { return false }
            self.detach(id)
            return true
        }
        if not self.model.link_index.has(msg.link_name) { return false }
        let link_pose = self.current_state.global_transform(msg.link_name)
        var source: CollisionObject? = null
        var base: list[float] = []
        if msg.object.primitives.is_empty() and msg.object.meshes.is_empty() {
            let known = self.objects.get(id)
            if known == null { return false }
            let k = known ?? (throw ModelError("object"))
            source = k
            base = pose_to_12(k.pose)
        } else {
            source = msg.object
            base = mul_12(
                self.frame_transform(msg.object.header.frame_id),
                pose_to_12(msg.object.pose)
            )
        }
        let local = self.rebased(
            source ?? (throw ModelError("object")),
            msg.link_name,
            mul_12(inverse_12(link_pose), base)
        )
        let held = self.body_from(local, IDENTITY)
        let body = Body(id, self.model.link_index[msg.link_name])
        body.shapes = held.shapes
        body.poses = held.poses
        body.touch_links = msg.touch_links
        self.env.remove_world(id)
        self.objects.remove(id)
        self.env.attach(body)
        let stored = AttachedCollisionObject()
        stored.link_name = msg.link_name
        stored.object = local
        stored.touch_links = msg.touch_links
        stored.detach_posture = msg.detach_posture
        stored.weight = msg.weight
        self.attached_messages[id] = stored
        return true
    }

    fn detach(self, id: str) -> void {
        let stored = self.attached_messages[id]
        let link_pose = self.current_state.global_transform(stored.link_name)
        let o = self.rebased(
            stored.object,
            self.model.root_frame,
            mul_12(link_pose, pose_to_12(stored.object.pose))
        )
        self.env.detach(id)
        self.attached_messages.remove(id)
        self.objects[id] = o
        self.env.add_world(self.body_from(o, IDENTITY))
    }

    #: Apply an `AllowedCollisionMatrix` message.
    pub fn apply_acm(self, msg: AcmMsg) -> void {
        for (i, a) in msg.entry_names.enumerate() {
            for (j, b) in msg.entry_names.enumerate() {
                if i < msg.entry_values.len() and j < msg.entry_values[i].enabled.len() {
                    self.acm.set_entry(a, b, msg.entry_values[i].enabled[j])
                }
            }
        }
        for (i, a) in msg.default_entry_names.enumerate() {
            if i < msg.default_entry_values.len() {
                self.acm.set_default_entry(a, msg.default_entry_values[i])
            }
        }
    }

    #: The ACM as a message: every name with an entry or a default, and the full matrix.
    pub fn acm_message(self) -> AcmMsg {
        let msg = AcmMsg()
        var index: dict[str, int] = {}
        for key in self.acm.entries.keys() {
            for name in key.split("|") {
                if not index.has(name) {
                    index[name] = msg.entry_names.len()
                    msg.entry_names.push(name)
                }
            }
        }
        for name in msg.entry_names {
            let row = AllowedCollisionEntry()
            for other in msg.entry_names {
                row.enabled.push(
                    name != other and self.acm.entries.get(self.acm.key(name, other)) == true
                )
            }
            msg.entry_values.push(row)
        }
        for (name, allowed) in self.acm.defaults.items() {
            msg.default_entry_names.push(name)
            msg.default_entry_values.push(allowed)
        }
        return msg
    }

    #: Apply a `PlanningScene` message (diff or full): robot state, world objects, attached objects, ACM.
    pub fn apply_message(self, msg: PlanningSceneMsg) -> void {
        if not msg.is_diff {
            self.env.clear_world()
            self.objects = {}
            for id in self.env.attached.keys() { self.env.detach(id) }
            self.attached_messages = {}
            if not msg.allowed_collision_matrix.entry_names.is_empty() {
                self.acm = AllowedCollisionMatrix()
            }
        }
        self.set_state_from_message(msg.robot_state)
        for o in msg.world.collision_objects { self.apply_collision_object(o) }
        for a in msg.robot_state.attached_collision_objects {
            self.process_attached_collision_object(a)
        }
        if not msg.allowed_collision_matrix.entry_names.is_empty() or
            not msg.allowed_collision_matrix.default_entry_names.is_empty() {
            self.apply_acm(msg.allowed_collision_matrix)
        }
        for p in msg.link_padding { self.env.set_link_padding(p.link_name, p.padding) }
    }

    #: Set the current state from a `moveit_msgs/RobotState` (the joints it names).
    pub fn set_state_from_message(self, msg: RobotStateMsg) -> void {
        for (i, name) in msg.joint_state.name.enumerate() {
            if self.model.variable_index.has(name) and i < msg.joint_state.position.len() {
                self.current_state.set_variable(name, msg.joint_state.position[i])
            }
        }
    }

    #: The scene as a full `PlanningScene` message.
    pub fn to_message(self) -> PlanningSceneMsg {
        let msg = PlanningSceneMsg()
        msg.name = self.name
        msg.robot_model_name = self.model.name
        msg.robot_state = self.state_message(self.current_state)
        msg.world.collision_objects = self.objects.values()
        msg.robot_state.attached_collision_objects = self.attached_messages.values()
        msg.allowed_collision_matrix = self.acm_message()
        for (name, p) in self.env.link_padding.items() {
            msg.link_padding.push(LinkPadding(link_name: name, padding: p))
        }
        return msg
    }

    #: `state` as a `moveit_msgs/RobotState` (every single-variable joint).
    pub fn state_message(self, state: RobotState) -> RobotStateMsg {
        let msg = RobotStateMsg()
        for j in self.model.joints {
            if j.variable_names.len() == 1 {
                msg.joint_state.name.push(j.name)
                msg.joint_state.position.push(state.positions[j.first_variable])
            }
        }
        return msg
    }

    #: Collision check of `state` (self and world).
    pub fn check_collision(
        self,
        state: RobotState,
        max_contacts: int = 1,
        distance: bool = false
    ) -> CollisionResult {
        return self.env.check(state, self.acm, max_contacts: max_contacts, distance: distance)
    }

    #: Whether `state` collides.
    pub fn is_state_colliding(self, state: RobotState) -> bool {
        return self.env.check(state, self.acm).collision
    }

    #: Whether `state` is inside `group`'s bounds (all variables when null) and collision free.
    pub fn is_state_valid(self, state: RobotState, group: JointModelGroup? = null) -> bool {
        if group != null and not state.satisfies_bounds(group ?? (throw ModelError("group"))) {
            return false
        }
        return not self.is_state_colliding(state)
    }

    #: Whether every state of `path` is valid.
    pub fn is_path_valid(self, path: list[RobotState], group: JointModelGroup? = null) -> bool {
        for s in path {
            if not self.is_state_valid(s, group) { return false }
        }
        return true
    }
}
