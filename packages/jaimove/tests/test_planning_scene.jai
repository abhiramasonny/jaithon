#: PlanningScene message handling: collision objects added, moved and removed, objects attached to the hand and
#: detached, the ACM message, and the scene round-tripping through a PlanningScene message.
from jaimove import PlanningScene, RobotState, panda_model, pose_to_12, pose_from_12
from jairos.msg.moveit_msgs import CollisionObject, AttachedCollisionObject, PlanningScene as PlanningSceneMsg
from jairos.msg.shape_msgs import SolidPrimitive
from jairos.msg.geometry_msgs import Pose, Point, Quaternion
from std.test import assert_eq, assert_true, assert_false, assert_near

fn _box(id: str, x: float, y: float, z: float, size: list[float]) -> CollisionObject {
    let o = CollisionObject()
    o.id = id
    o.header.frame_id = "panda_link0"
    o.pose = Pose(position: Point(x: x, y: y, z: z), orientation: Quaternion(w: 1.0))
    o.primitives = [SolidPrimitive(type_: SolidPrimitive.BOX, dimensions: size)]
    o.primitive_poses = [Pose(orientation: Quaternion(w: 1.0))]
    o.operation = CollisionObject.ADD
    return o
}

fn _ready(scene: PlanningScene) -> RobotState {
    let s = scene.current_state
    s.set_named_target(scene.model.group("panda_arm"), "ready")
    return s
}

fn test_pose_round_trip() -> void {
    let p = Pose(
        position: Point(x: 0.1, y: -0.2, z: 0.3),
        orientation: Quaternion(x: 0.2, y: -0.4, z: 0.1, w: 0.88)
    )
    let back = pose_from_12(pose_to_12(p))
    let n = (0.2 * 0.2 + 0.4 * 0.4 + 0.1 * 0.1 + 0.88 * 0.88) ** 0.5
    assert_near(back.orientation.y, -0.4 / n, 1e-12)
    assert_near(back.position.z, 0.3, 1e-15)
}

fn test_world_objects_add_move_remove() -> void {
    let scene = PlanningScene(panda_model())
    let state = _ready(scene)
    assert_false(scene.is_state_colliding(state))
    assert_true(scene.apply_collision_object(_box("wall", 0.3, 0.0, 0.6, [0.1, 0.6, 0.6])))
    assert_true(scene.is_state_colliding(state))
    let mv = CollisionObject()
    mv.id = "wall"
    mv.header.frame_id = "panda_link0"
    mv.operation = CollisionObject.MOVE
    mv.pose = Pose(position: Point(x: 1.5, y: 0.0, z: 0.6), orientation: Quaternion(w: 1.0))
    assert_true(scene.apply_collision_object(mv))
    assert_false(scene.is_state_colliding(state))
    let rm = CollisionObject()
    rm.id = "wall"
    rm.operation = CollisionObject.REMOVE
    assert_true(scene.apply_collision_object(rm))
    assert_false(scene.apply_collision_object(rm))
    assert_eq(scene.env.world.len(), 0)
}

fn test_attach_detach_and_acm() -> void {
    let scene = PlanningScene(panda_model())
    let state = _ready(scene)
    let hand = state.global_transform("panda_hand")
    let held = _box("part", hand[3], hand[7], hand[11] - 0.11, [0.03, 0.03, 0.06])
    scene.apply_collision_object(held)
    assert_true(scene.is_state_colliding(state))
    let att = AttachedCollisionObject()
    att.link_name = "panda_hand"
    att.object.id = "part"
    att.object.operation = CollisionObject.ADD
    att.touch_links = ["panda_hand", "panda_leftfinger", "panda_rightfinger"]
    assert_true(scene.process_attached_collision_object(att))
    assert_eq(scene.env.world.len(), 0)
    assert_false(scene.is_state_colliding(state))
    scene.apply_collision_object(_box("post", hand[3], hand[7], hand[11] - 0.3, [0.05, 0.05, 0.2]))
    assert_false(scene.is_state_colliding(state))
    scene.apply_collision_object(
        _box("post", hand[3], hand[7], hand[11] - 0.225, [0.05, 0.05, 0.2])
    )
    let hit = scene.check_collision(state, max_contacts: 5)
    assert_true(hit.collision)
    assert_true(hit.contacts.any(|c| c.a == "part" or c.b == "part"))
    scene.acm.set_entry("part", "post", true)
    assert_false(scene.is_state_colliding(state))
    let det = AttachedCollisionObject()
    det.object.id = "part"
    det.object.operation = CollisionObject.REMOVE
    assert_true(scene.process_attached_collision_object(det))
    assert_true(scene.env.world.has("part"))
    assert_near(scene.env.world["part"].poses[0][11], hand[11] - 0.11, 1e-9)
}

fn test_scene_message_round_trip() -> void {
    let scene = PlanningScene(panda_model())
    _ready(scene)
    scene.apply_collision_object(_box("table", 0.5, 0.0, 0.2, [0.8, 1.2, 0.04]))
    let msg = scene.to_message()
    assert_eq(msg.world.collision_objects.len(), 1)
    let other = PlanningScene(panda_model())
    other.apply_message(msg)
    assert_true(other.env.world.has("table"))
    assert_near(
        other.current_state.variable("panda_joint4"),
        scene.current_state.variable("panda_joint4"),
        1e-12
    )
    let diff = PlanningSceneMsg()
    diff.is_diff = true
    diff.world.collision_objects = [_box("shelf", 0.0, 0.6, 0.5, [0.3, 0.1, 0.3])]
    other.apply_message(diff)
    assert_eq(other.env.world.len(), 2)
    let full = PlanningSceneMsg()
    other.apply_message(full)
    assert_eq(other.env.world.len(), 0)
}

fn test_attached_round_trip_then_detach_and_move() -> void {
    let scene = PlanningScene(panda_model())
    let state = _ready(scene)
    let hand = state.global_transform("panda_hand")
    scene.apply_collision_object(
        _box("part", hand[3], hand[7], hand[11] - 0.11, [0.03, 0.03, 0.06])
    )
    let att = AttachedCollisionObject()
    att.link_name = "panda_hand"
    att.object.id = "part"
    att.touch_links = ["panda_leftfinger", "panda_rightfinger"]
    scene.process_attached_collision_object(att)
    scene.acm.set_entry("part", "panda_link7", true)
    let msg = scene.to_message()
    assert_eq(msg.world.collision_objects.len(), 0)
    assert_eq(msg.robot_state.attached_collision_objects.len(), 1)
    assert_eq(msg.robot_state.attached_collision_objects[0].object.header.frame_id, "panda_hand")
    let other = PlanningScene(panda_model())
    other.apply_message(msg)
    assert_true(other.env.attached.has("part"))
    assert_true(other.acm.allowed("part", "panda_link7"))
    assert_true(other.acm.allowed("panda_link6", "panda_link7"))
    assert_near(other.frame_transform("part")[11], hand[11] - 0.11, 1e-9)
    assert_false(other.is_state_colliding(other.current_state))
    let det = AttachedCollisionObject()
    det.object.id = "part"
    det.object.operation = CollisionObject.REMOVE
    assert_true(other.process_attached_collision_object(det))
    let back = other.to_message()
    assert_eq(back.world.collision_objects.len(), 1)
    assert_near(back.world.collision_objects[0].pose.position.z, hand[11] - 0.11, 1e-9)
    let mv = CollisionObject()
    mv.id = "part"
    mv.header.frame_id = "panda_link0"
    mv.operation = CollisionObject.MOVE
    mv.pose = Pose(position: Point(x: 0.4, y: 0.4, z: 0.1), orientation: Quaternion(w: 1.0))
    assert_true(other.apply_collision_object(mv))
    assert_near(other.env.world["part"].poses[0][7], 0.4, 1e-12)
}
