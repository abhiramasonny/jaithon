#: move_group end to end: the Panda on mock hardware under ros2_control, move_group, and a client that adds a
#: table, moves to a joint goal and a pose goal, then runs a Cartesian path. Run: ./jaithon run packages/jaimove/examples/move_group_panda/move_group_panda.jai
from jairos import Node, App, ActionClient
from jairos.msg.control_msgs import FollowJointTrajectory
from jairos.msg.sensor_msgs import JointState
import jairos as ros
from jairos.control import ControllerManager, Spawner
from jairos.msg.moveit_msgs import CollisionObject
from jairos.msg.shape_msgs import SolidPrimitive
from jairos.msg.geometry_msgs import Pose, Point, Quaternion
from jaimove import MoveGroupNode, MoveGroupInterface, PlanningSceneInterface, MoveResult, panda_model, panda_mock_urdf, share_dir
from std.isolate import Priority, is_main
from std.os import exit

#: Every step the client ran, as `step:code` (1 is success), for tests to read after the app stops.
pub let STEPS: list[str] = []

#: Runs the client's steps one after another and records each outcome in `log`.
pub class PandaClient extends Node {
    pub var arm: MoveGroupInterface
    pub var scene_if: PlanningSceneInterface
    pub var log: list[str]
    pub var started: bool
    pub var failures: int
    pub var joint_states: int
    pub var controller: ActionClient

    pub fn init(self) {
        super.init("panda_client")
        self.arm = MoveGroupInterface(self, panda_model(), "panda_arm")
        self.arm.velocity_scaling = 1.0
        self.arm.acceleration_scaling = 1.0
        self.scene_if = PlanningSceneInterface(self)
        self.log = []
        self.started = false
        self.failures = 0
        self.joint_states = 0
        self.controller = ActionClient(
            self,
            FollowJointTrajectory,
            "/panda_arm_controller/follow_joint_trajectory"
        )
        self.subscribe(JointState, "/joint_states", fn(m: JointState) -> void {
            self.joint_states += 1
        }, qos: 10)
        self.every(ros.ms(100), self.poll)
    }

    fn poll(self) -> void {
        if self.started or
            not self.arm.ready() or
            not self.controller.server_is_ready() or
            self.joint_states < 25 {
            return
        }
        self.started = true
        let table = CollisionObject()
        table.id = "table"
        table.header.frame_id = "panda_link0"
        table.pose = Pose(position: Point(x: 0.55, y: 0.0, z: 0.2), orientation: Quaternion(w: 1.0))
        table.primitives = [SolidPrimitive(type_: SolidPrimitive.BOX, dimensions: [0.4, 1.0, 0.04])]
        table.primitive_poses = [Pose(orientation: Quaternion(w: 1.0))]
        self.scene_if.apply_collision_objects([table]).then(fn(ok: any) -> void {
            self.note("table", if ok == true {
                1
            } else {
                0
            })
            self.arm.set_joint_value_target([1.0, 0.3, 0.2, -1.6, 0.0, 1.9, 0.8])
            self.arm.move().then(self.after_joint_goal)
        })
    }

    fn note(self, step: str, code: int, message: str = "") -> void {
        self.log.push(f"{step}:{code}")
        STEPS.push(f"{step}:{code}")
        if code != 1 { self.failures += 1 }
        self.get_logger().info(
            f"{step}: {if code == 1 { "ok" } else { f"failed ({code})" }} {message}"
        )
    }

    fn after_joint_goal(self, r: MoveResult) -> void {
        self.note("joint goal", r.error_code, r.message)
        self.arm.set_pose_target(
            Pose(
                position: Point(x: 0.5, y: -0.25, z: 0.45),
                orientation: Quaternion(x: 1.0, w: 0.0)
            )
        )
        self.arm.move().then(self.after_pose_goal)
    }

    fn after_pose_goal(self, r: MoveResult) -> void {
        self.note("pose goal", r.error_code, r.message)
        let down = Pose(
            position: Point(x: 0.5, y: -0.25, z: 0.35),
            orientation: Quaternion(x: 1.0, w: 0.0)
        )
        let across = Pose(
            position: Point(x: 0.5, y: 0.0, z: 0.35),
            orientation: Quaternion(x: 1.0, w: 0.0)
        )
        self.arm.compute_cartesian_path([down, across], max_step: 0.01).then(fn(c: MoveResult) -> void {
            self.note("cartesian plan", if c.ok() and c.fraction > 0.999 {
                1
            } else {
                c.error_code - 1000
            })
            self.arm.execute(c.trajectory).then(fn(e: MoveResult) -> void {
                self.note("cartesian execute", e.error_code)
                self.context.shutdown()
            })
        })
    }
}

#: The app: controllers on mock hardware, move_group, and the client.
pub fn make_app() -> App {
    let app = App("move_group_panda")
    let cfg = share_dir() + "/moveit_resources_panda_moveit_config/config/ros2_controllers.yaml"
    let cm = app.node(
        ControllerManager,
        isolate: "control",
        priority: Priority.REALTIME,
        params: {
            "update_rate": 250,
            "robot_description": panda_mock_urdf(),
            "joint_state_broadcaster.type": "joint_state_broadcaster/JointStateBroadcaster",
            "panda_arm_controller.type": "joint_trajectory_controller/JointTrajectoryController",
            "panda_arm_controller.params_file": cfg,
        }
    )
    let spawner = app.node(
        Spawner,
        params: {"controllers": ["joint_state_broadcaster", "panda_arm_controller"]},
        after: [cm]
    )
    let mg = app.node(MoveGroupNode, after: [spawner])
    app.node(PandaClient, after: [mg])
    return app
}

if is_main() { exit(make_app().run(timeout: 60.0)) }
