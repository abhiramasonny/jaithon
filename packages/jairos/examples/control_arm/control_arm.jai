#: ros2_control end to end: a 2-DOF arm on mock hardware, the controller manager in a real-time isolate,
#: a spawner for joint_state_broadcaster and a trajectory controller, and a client that runs a trajectory.
#:     ./jaithon run packages/jairos/examples/control_arm/control_arm.jai [-- hold:=true]
import jairos as ros
from jairos import Node, App, ActionClient
from jairos.control import ControllerManager, Spawner
from jairos.msg.control_msgs import FollowJointTrajectory
from jairos.msg.trajectory_msgs import JointTrajectoryPoint
from jairos.msg.sensor_msgs import JointState
from jairos.msg.builtin_interfaces import Duration
from std.io import read_file, Path
from std.isolate import Priority, is_main
from std.os import exit, argv

class TrajectoryClient extends Node {
    pub var action: ActionClient
    pub var sent: bool
    pub var hold: bool
    pub var feedback: int
    pub var last_state: JointState?

    pub fn init(self) {
        super.init("trajectory_client")
        self.hold = self.param("hold", false)
        self.sent = false
        self.feedback = 0
        self.last_state = null
        self.action = ActionClient(
            self,
            FollowJointTrajectory,
            "/arm_controller/follow_joint_trajectory"
        )
        self.subscribe(JointState, "/joint_states", fn(m: JointState) -> void {
            self.last_state = m
        }, qos: 10)
        self.every(ros.ms(200), self.poll)
    }

    fn goal(self) -> any {
        let g = FollowJointTrajectory.Goal()
        g.trajectory.joint_names = ["joint1", "joint2"]
        g.trajectory.points = [
            JointTrajectoryPoint(
                positions: [1.0, 0.5],
                velocities: [0.0, 0.0],
                time_from_start: Duration(1, 500_000_000)
            ),
            JointTrajectoryPoint(
                positions: [-0.5, 0.0],
                velocities: [0.0, 0.0],
                time_from_start: Duration(3, 0)
            ),
        ]
        return g
    }

    fn poll(self) -> void {
        if self.sent or not self.action.server_is_ready() { return }
        self.sent = true
        self.get_logger().info(
            "Sending a 2-point trajectory to /arm_controller/follow_joint_trajectory"
        )
        self.action.send_goal_async(self.goal(), feedback_callback: fn(m: any) -> void {
            self.feedback += 1
        }).then(self.on_response)
    }

    fn on_response(self, handle: any) -> void {
        if not handle.accepted {
            self.get_logger().warn("Goal rejected (controller not active yet); retrying")
            self.sent = false
            return
        }
        self.get_logger().info("Goal accepted")
        handle.get_result_async().then(self.on_result)
    }

    fn on_result(self, response: any) -> void {
        let r = response.result
        let js = self.last_state
        let where = if js != null { f"{(js ?? JointState()).position}" } else { "unknown" }
        self.get_logger().info(
            f"Result: error_code {r.error_code} '{r.error_string}', {self.feedback} feedback messages, joints at {where}"
        )
        if not self.hold { self.context.shutdown() }
    }
}

#: The app: the manager in isolate `control` at real-time priority, then the spawner, then the client.
pub fn make_app() -> App {
    let here = Path(__prim__.function_source(make_app)[0]).parent().text
    let app = App("control_arm")
    let cm = app.node(
        ControllerManager,
        isolate: "control",
        priority: Priority.REALTIME,
        params: {
            "update_rate": 500,
            "robot_description": read_file(here + "/arm.urdf"),
            "joint_state_broadcaster.type": "joint_state_broadcaster/JointStateBroadcaster",
            "arm_controller.type": "joint_trajectory_controller/JointTrajectoryController",
            "arm_controller.params_file": here + "/arm_controller.yaml",
        }
    )
    let spawner = app.node(
        Spawner,
        params: {"controllers": ["joint_state_broadcaster", "arm_controller"]},
        after: [cm]
    )
    app.node(
        TrajectoryClient,
        params: {"hold": app.arg("hold", default: false, arg_type: "bool")},
        after: [spawner]
    )
    return app
}

if is_main() {
    exit(make_app().run(timeout: if argv().contains("hold:=true") { 0.0 } else { 30.0 }))
}
