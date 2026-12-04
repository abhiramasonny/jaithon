#: Panda pick and place in jaiZebo with motions planned by jaimove: three cubes carried over a wall and stacked.
#: Run: ./jaithon run packages/jaimove/examples/pick_place_zebo/pick_place.jai -- <out.mp4> [--sim-only] [--small] [--trace]
import std.math as math
import std.os as os
from std.linalg import vec3
from std.render import Camera, RASTER, record_scene
from std.time import monotonic_ns
from jaizebo.cinema import OrbitRig, Tripod, blend, demo_settings
from jaizebo.environment import Environment
from jaizebo.phys.appearance import MaterialSpec
from jaizebo.phys.mjcf import load_mjcf
from jaizebo.phys.multibody import Builder, GEOM_BOX, JNT_FREE
from jaizebo.phys.world import World
from jaizebo.scene_sync import SceneSync
from jairos.msg.moveit_msgs import CollisionObject, AttachedCollisionObject, MotionPlanRequest, Constraints
from jairos.msg.moveit_msgs import JointConstraint, PositionConstraint, OrientationConstraint, MoveItErrorCodes
from jairos.msg.shape_msgs import SolidPrimitive
from jairos.msg.geometry_msgs import Pose, Point, Quaternion
from jaimove import PlanningScene, RobotState, RobotTrajectory, PlanningPipeline, panda_model
from jaimove.cartesian import cartesian_states

let args = os.argv()
var k = 0
for (i, a) in args.enumerate() {
    if a.ends_with("pick_place.jai") { k = i }
}
let out = if args.len() > k + 1 and not args[k + 1].starts_with("--") {
    args[k + 1]
} else {
    "pick_place.mp4"
}
let sim_only = args.contains("--sim-only")
let small = args.contains("--small")
let trace = args.contains("--trace")
let fps = 60.0
let menagerie = os.env("MENAGERIE") ?? f"{os.home_dir()}/Developer/forks/mujoco_menagerie"
let table_z = 0.79
let cube = 0.025
let tcp = 0.1034
let sources = [[0.5, -0.3], [0.62, -0.18], [0.42, -0.12]]
let stack_xy = [0.55, 0.3]
let wall = [0.55, 0.1, 0.4, 0.015, 0.16]

fn _material(b: Builder, name: str, rgba: list[float], rough: float) -> str {
    let m = MaterialSpec(name, rgba)
    m.roughness = rough
    b.materials[name] = m
    return name
}

fn build() -> Builder {
    let b = load_mjcf(f"{menagerie}/franka_emika_panda/panda.xml")
    for (name, joint) in [("finger1", "finger_joint1"), ("finger2", "finger_joint2")] {
        let a = b.add_actuator(name, b.joint_id(joint))
        a.gain = 1500.0
        a.bias = [0.0, -1500.0, -80.0]
        a.forcelimited = true
        a.forcerange = [-70.0, 70.0]
    }
    b.bodies[1].pos[2] += table_z
    b.impratio = 10.0
    let t = b.add_geom("table", 0, GEOM_BOX, [1.0, 0.48, 0.02])
    t.pos = [0.3, 0.0, table_z - 0.02]
    t.rgba = [0.0, 0.0, 0.0, 0.0]
    let wg = b.add_geom("wall", 0, GEOM_BOX, [wall[2] / 2.0, wall[3] / 2.0, wall[4] / 2.0])
    wg.pos = [wall[0], wall[1], table_z + wall[4] / 2.0]
    wg.material = _material(b, "wall", [0.82, 0.8, 0.76, 1.0], 0.7)
    wg.rgba = [0.82, 0.8, 0.76, 1.0]
    let colors = [[0.75, 0.08, 0.06, 1.0], [0.06, 0.3, 0.75, 1.0], [0.9, 0.62, 0.05, 1.0]]
    for (i, xy) in sources.enumerate() {
        let body = b.add_body(f"cube{i}", 0, [xy[0], xy[1], table_z + cube], [1.0, 0.0, 0.0, 0.0])
        b.add_joint(f"cube{i}_free", body, JNT_FREE)
        let g = b.add_geom(f"cube{i}_geom", body, GEOM_BOX, [cube, cube, cube])
        g.material = _material(b, f"cube{i}", colors[i], 0.4)
        g.rgba = colors[i]
        g.mass = 0.08
        g.friction = [1.5, 0.01, 0.0002]
        g.condim = 4
    }
    return b
}

fn box(id: str, size: list[float], xyz: list[float]) -> CollisionObject {
    let o = CollisionObject()
    o.id = id
    o.header.frame_id = "panda_link0"
    o.pose = Pose(position: Point(x: xyz[0], y: xyz[1], z: xyz[2]), orientation: Quaternion(w: 1.0))
    o.primitives = [SolidPrimitive(type_: SolidPrimitive.BOX, dimensions: size)]
    o.primitive_poses = [Pose(orientation: Quaternion(w: 1.0))]
    return o
}

let model = panda_model()
let arm = model.group("panda_arm")
let scene = PlanningScene(model)
let home: list[float] = [0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853]
scene.current_state.set_group_positions(arm, home)
scene.current_state.set_variable("panda_finger_joint1", 0.04)
scene.apply_collision_object(box("table", [2.0, 0.96, 0.04], [0.3, 0.0, -0.02]))
scene.acm.set_entry("table", "panda_link0", true)
scene.env.padding = 0.015
scene.apply_collision_object(
    box("wall", [wall[2], wall[3], wall[4]], [wall[0], wall[1], wall[4] / 2.0])
)
for (i, xy) in sources.enumerate() {
    scene.apply_collision_object(
        box(f"cube{i}", [2.0 * cube, 2.0 * cube, 2.0 * cube], [xy[0], xy[1], cube])
    )
}

#: One piece of the timeline: an arm trajectory, or a hold with the gripper moving to `grip`.
class Segment {
    pub var traj: RobotTrajectory?
    pub var hold: list[float]
    pub var duration: float
    pub var grip: float
    pub var label: str

    fn init(
        self,
        traj: RobotTrajectory?,
        hold: list[float],
        duration: float,
        grip: float,
        label: str
    ) {
        self.traj = traj
        self.hold = hold
        self.duration = duration
        self.grip = grip
        self.label = label
    }
}

let segments: list[Segment] = []
let pipeline = PlanningPipeline(seed: 11)
let open = 0.04
let shut = 0.0
var grip = open
var planned_ms = 0.0

fn hand_pose(x: float, y: float, z_tcp: float) -> list[float] {
    return [1.0, 0.0, 0.0, x, 0.0, -1.0, 0.0, y, 0.0, 0.0, -1.0, z_tcp + tcp]
}

fn finish(traj: RobotTrajectory, label: str) -> void {
    segments.push(Segment(traj, [], traj.duration(), grip, label))
    let last = traj.waypoints[traj.len() - 1]
    scene.current_state.set_group_positions(arm, last.group_positions(arm))
}

fn plan_to(x: float, y: float, z_tcp: float, label: str) -> void {
    let req = MotionPlanRequest()
    req.group_name = "panda_arm"
    req.allowed_planning_time = 5.0
    req.num_planning_attempts = 4
    req.max_velocity_scaling_factor = 0.6
    req.max_acceleration_scaling_factor = 0.4
    let c = Constraints()
    let pc = PositionConstraint()
    pc.header.frame_id = "panda_link0"
    pc.link_name = "panda_hand"
    pc.constraint_region.primitive_poses = [
        Pose(
            position: Point(x: x, y: y, z: z_tcp + tcp),
            orientation: Quaternion(w: 1.0)
        ),
    ]
    let oc = OrientationConstraint()
    oc.header.frame_id = "panda_link0"
    oc.link_name = "panda_hand"
    oc.orientation = Quaternion(x: 1.0, w: 0.0)
    c.position_constraints = [pc]
    c.orientation_constraints = [oc]
    req.goal_constraints = [c]
    let t0 = monotonic_ns()
    let r = pipeline.plan(scene, req)
    planned_ms += float(monotonic_ns() - t0) / 1e6
    if r.error_code != MoveItErrorCodes.SUCCESS {
        throw ValueError(f"{label}: planning failed ({r.error_code}) {r.message}")
    }
    finish(r.trajectory ?? (throw ValueError("trajectory")), label)
}

fn line_to(x: float, y: float, z_tcp: float, label: str) -> void {
    let t0 = monotonic_ns()
    let (states, fraction) = cartesian_states(
        scene,
        "panda_arm",
        "panda_hand",
        [hand_pose(x, y, z_tcp)],
        scene.current_state,
        0.005,
        avoid_collisions: false
    )
    if fraction < 0.999 { throw ValueError(f"{label}: Cartesian path reached only {fraction}") }
    let traj = RobotTrajectory(model, arm)
    for s in states { traj.add_suffix(s, 0.0) }
    traj.apply_totg(0.15, 0.15)
    planned_ms += float(monotonic_ns() - t0) / 1e6
    finish(traj, label)
}

fn gripper(to: float, label: str) -> void {
    grip = to
    segments.push(Segment(null, scene.current_state.group_positions(arm), 0.7, to, label))
}

let above = 0.12
for (i, src) in sources.enumerate() {
    let id = f"cube{i}"
    let place_z = cube + 2.0 * cube * float(i) + 0.004
    plan_to(src[0], src[1], cube + above, f"{id}: approach")
    line_to(src[0], src[1], cube, f"{id}: descend")
    gripper(shut, f"{id}: grasp")
    let att = AttachedCollisionObject()
    att.link_name = "panda_hand"
    att.object.id = id
    att.touch_links = ["panda_hand", "panda_leftfinger", "panda_rightfinger"]
    scene.process_attached_collision_object(att)
    line_to(src[0], src[1], cube + above, f"{id}: lift")
    plan_to(stack_xy[0], stack_xy[1], place_z + above, f"{id}: carry over the wall")
    line_to(stack_xy[0], stack_xy[1], place_z, f"{id}: lower")
    gripper(open, f"{id}: release")
    let det = AttachedCollisionObject()
    det.object.id = id
    det.object.operation = CollisionObject.REMOVE
    scene.process_attached_collision_object(det)
    line_to(stack_xy[0], stack_xy[1], place_z + above, f"{id}: retreat")
}
var total = 0.0
for s in segments { total += s.duration }
print(
    f"pick_place: {segments.len()} segments planned in {planned_ms:.0f} ms, {total:.1f} s of motion"
)

let w = World(build().build())
let m = w.model
let act8 = m.actuator_id("actuator8")
let fing1 = m.actuator_id("finger1")
let fing2 = m.actuator_id("finger2")
for j in 0..7 { w.qpos[j] = home[j] }
w.qpos[7] = 0.04
w.qpos[8] = 0.04
let starts: list[float] = []
var acc = 1.0
for s in segments {
    starts.push(acc)
    acc += s.duration
}
let seconds = acc + 1.5

fn command(t: float) -> void {
    var i = 0
    while i + 1 < segments.len() and starts[i + 1] <= t { i += 1 }
    let s = segments[i]
    let local = t - starts[i]
    var q = s.hold
    if s.traj != null and local >= 0.0 {
        q = (s.traj ?? (throw ValueError("traj"))).state_at(local).group_positions(arm)
    } elif local < 0.0 {
        q = home
    }
    for j in 0..7 { w.ctrl[j] = q[j] }
    let prev = if i > 0 { segments[i - 1].grip } else { open }
    let g = if s.traj != null or local < 0.0 {
        s.grip
    } else {
        prev + (s.grip - prev) * min(1.0, local / 0.4)
    }
    w.ctrl[act8] = g / 0.04 * 255.0
    w.ctrl[fing1] = g
    w.ctrl[fing2] = g
}

let dt = m.opt[0]
let steps_per_frame = int(1.0 / (fps * dt) + 0.5)
let frames = int(seconds * fps)
var states: list[list[float]] = []
let t_sim = monotonic_ns()
var next_seg = 0
for f in 0..frames {
    states.push(w.qpos[:])
    if trace and next_seg < segments.len() and w.time >= starts[next_seg] {
        let cs = [[w.qpos[9 + 7 * c], w.qpos[9 + 7 * c + 1], w.qpos[9 + 7 * c + 2] - table_z] for c in 0..3]
        let hb = m.body_id("hand")
        print(
            f"{w.time:.2f} {segments[next_seg].label}: tcp {w.xpos[3 * hb] + w.xmat[9 * hb + 2] * tcp:.4f} {w.xpos[3 * hb + 1] + w.xmat[9 * hb + 5] * tcp:.4f} {w.xpos[3 * hb + 2] + w.xmat[9 * hb + 8] * tcp - table_z:.4f} fingers {w.qpos[7]:.4f} {w.qpos[8]:.4f} cubes {cs}"
        )
        next_seg += 1
    }
    for _s in 0..steps_per_frame {
        command(w.time)
        w.step()
    }
}
let sim_s = (monotonic_ns() - t_sim) / 1e9
let cube_pos = [[w.qpos[9 + 7 * c], w.qpos[9 + 7 * c + 1], w.qpos[9 + 7 * c + 2] - table_z] for c in 0..3]
print(
    f"pick_place: {frames * steps_per_frame} steps simulated in {sim_s:.2f} s; cubes at {cube_pos}"
)
var stacked = 0
for (c, p) in cube_pos.enumerate() {
    let want = cube + 2.0 * cube * float(c)
    if abs(p[0] - stack_xy[0]) < 0.02 and abs(p[1] - stack_xy[1]) < 0.02 and abs(p[2] - want) < 0.01 {
        stacked += 1
    }
}
print(f"pick_place: {stacked} of 3 cubes stacked")
if sim_only { os.exit(if stacked == 3 { 0 } else { 1 }) }

let sync = SceneSync(w, planes: false)
let env = Environment(sync.scene, "airfield", pad: false)
let has_desk = env.add_asset("metal_office_desk", 0.3, 0.0)
if not has_desk { print("metal_office_desk asset missing: the table is invisible") }
let orbit = OrbitRig(vec3(0.4, 0.05, 1.0), 2.3, 0.75, 0.07, -0.9, 0.62)
let close = Tripod(vec3(1.3, -0.9, 1.25), 0.9)
close.thirds = 1.0 / 3.0
let hand = m.body_id("hand")

class Clock {
    pub var last: float

    fn init(self) { self.last = 0.0 }
}

let cam_clock = Clock()

fn camera_at(t: float) -> Camera {
    let f = min(frames - 1, int(t * fps + 0.5))
    let s = states[f]
    for i in 0..s.len() { w.qpos[i] = s[i] }
    w.sync()
    sync.update()
    let dtf = max(1e-3, t - cam_clock.last)
    cam_clock.last = t
    let r = w.xmat
    let p = [
        w.xpos[3 * hand] + r[9 * hand + 2] * tcp,
        w.xpos[3 * hand + 1] + r[9 * hand + 5] * tcp,
        w.xpos[3 * hand + 2] + r[9 * hand + 8] * tcp,
    ]
    let close_cam = close.update(vec3(p[0], p[1], p[2] + 0.02), dtf)
    let wide = orbit.at(t, vec3(0.45, 0.05, 1.05))
    let mix = 0.5 - 0.5 * math.cos(2.0 * math.PI * t / 14.0)
    return blend(wide, close_cam, (mix - 0.35) / 0.3)
}

let start = monotonic_ns()
record_scene(sync.scene, camera_at, out, frames, if small {
    960
} else {
    1920
}, if small {
    540
} else {
    1080
}, fps, codec: "h264", quality: if small {
    6000000.0
} else {
    24000000.0
}, mode: RASTER, settings: demo_settings())
print(f"pick_place: {frames} frames rendered in {(monotonic_ns() - start) / 1e9:.1f} s -> {out}")
