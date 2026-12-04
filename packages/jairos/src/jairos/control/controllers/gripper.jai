#: gripper_controllers/GripperActionController: drives one joint to `control_msgs/GripperCommand` goals on
#: `~/gripper_cmd`, succeeding within `goal_tolerance` or on a stall, with position or effort commands.
from ...lifecycle import LifecycleState, TransitionCallbackReturn
from ...time import Time, Duration
from ...action import ActionServer, ServerGoalHandle, GoalResponse, CancelResponse
from ...msg.control_msgs import GripperCommandAction
from ..hardware import ReturnType, ACTIVE
from ..controller import ControllerInterface, InterfaceConfiguration, InterfaceConfigurationType, register_controller
from ..kernels import pid_step

#: Parameters: `joint`, `action_monitor_rate`, `goal_tolerance`, `max_effort`, `allow_stalling`,
#: `stall_velocity_threshold`, `stall_timeout`, and for the effort variant `gains.<joint>.p|i|d|i_clamp`.
pub class GripperActionController extends ControllerInterface {
    pub var joint: str
    pub var kind: str
    pub var tolerance: float
    pub var max_effort: float
    pub var allow_stalling: bool
    pub var stall_velocity: float
    pub var stall_timeout_ns: int
    pub var monitor_ns: int
    pub var target: float
    pub var target_effort: float
    pub var last_movement_ns: int
    pub var last_feedback_ns: int
    pub var goal: ServerGoalHandle?
    pub var server: any
    pub var cmd_slot: int
    pub var pos_slot: int
    pub var vel_slot: int
    pub var gains: list[float]
    pub var pid: list[float]

    pub fn init(self) {
        self.base_setup()
        self.kind = self.command_kind()
        self.joint = ""
        self.tolerance = 0.01
        self.max_effort = 0.0
        self.allow_stalling = false
        self.stall_velocity = 0.001
        self.stall_timeout_ns = 1_000_000_000
        self.monitor_ns = 50_000_000
        self.target = 0.0
        self.target_effort = 0.0
        self.last_movement_ns = 0
        self.last_feedback_ns = -1
        self.goal = null
        self.server = null
        self.cmd_slot = -1
        self.pos_slot = -1
        self.vel_slot = -1
        self.gains = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.pid = [0.0, 0.0, 0.0, 0.0]
    }

    #: The command interface the gripper joint is driven through.
    pub fn command_kind(self) -> str { return "position" }

    pub fn on_init(self) -> TransitionCallbackReturn {
        self.param("joint", "")
        self.param("action_monitor_rate", 20.0)
        self.param("goal_tolerance", 0.01)
        self.param("max_effort", 0.0)
        self.param("allow_stalling", false)
        self.param("stall_velocity_threshold", 0.001)
        self.param("stall_timeout", 1.0)
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_configure(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.joint = self.param("joint", "")
        if self.joint == "" {
            self.get_logger().error("Joint name cannot be empty")
            return TransitionCallbackReturn.ERROR
        }
        self.tolerance = self.param("goal_tolerance", 0.01)
        self.max_effort = self.param("max_effort", 0.0)
        self.allow_stalling = self.param("allow_stalling", false)
        self.stall_velocity = self.param("stall_velocity_threshold", 0.001)
        self.stall_timeout_ns = int(float(self.param("stall_timeout", 1.0)) * 1e9)
        let rate: float = self.param("action_monitor_rate", 20.0)
        self.monitor_ns = if rate > 0.0 { int(1e9 / rate) } else { 0 }
        let j = self.joint
        let clamp: float = self.param(f"gains.{j}.i_clamp", float("inf"))
        self.gains = [
            float(self.param(f"gains.{j}.p", 0.0)),
            float(self.param(f"gains.{j}.i", 0.0)),
            float(self.param(f"gains.{j}.d", 0.0)),
            clamp,
            -clamp,
        ]
        if self.server == null {
            self.server = ActionServer(
                self.get_node(),
                GripperCommandAction,
                "~/gripper_cmd",
                self.on_execute,
                goal_callback: self.on_goal,
                cancel_callback: self.on_cancel
            )
        }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn command_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            [self.joint + "/" + self.kind]
        )
    }

    pub fn state_interface_configuration(self) -> InterfaceConfiguration {
        return InterfaceConfiguration(
            InterfaceConfigurationType.INDIVIDUAL,
            [self.joint + "/position", self.joint + "/velocity"]
        )
    }

    pub fn on_activate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        self.cmd_slot = self.command_interfaces[0].slot
        self.pos_slot = self.state_interfaces[0].slot
        self.vel_slot = self.state_interfaces[1].slot
        self.target = self.values[self.pos_slot]
        self.target_effort = self.max_effort
        self.last_movement_ns = self.get_node().now().nanoseconds
        for k in 0..4 { self.pid[k] = 0.0 }
        return TransitionCallbackReturn.SUCCESS
    }

    pub fn on_deactivate(self, previous: LifecycleState) -> TransitionCallbackReturn {
        let g = self.goal
        if g != null {
            (g ?? (throw RuntimeError("goal"))).abort(self.result(false, false))
            self.goal = null
        }
        return TransitionCallbackReturn.SUCCESS
    }

    fn on_goal(self, request: any) -> GoalResponse {
        if self.lifecycle_id != ACTIVE { return GoalResponse.REJECT }
        return GoalResponse.ACCEPT
    }

    fn on_cancel(self, goal: ServerGoalHandle) -> CancelResponse { return CancelResponse.ACCEPT }

    fn on_execute(self, goal: ServerGoalHandle) -> any {
        let old = self.goal
        if old != null {
            let o = old ?? (throw RuntimeError("goal"))
            if o.is_active() { o.abort(self.result(false, false)) }
        }
        self.goal = goal
        self.target = goal.request.command.position
        self.target_effort = goal.request.command.max_effort
        self.last_movement_ns = self.get_node().now().nanoseconds
        self.last_feedback_ns = -1
        return null
    }

    fn result(self, stalled: bool, reached: bool) -> any {
        let r = GripperCommandAction.Result()
        r.position = self.values[self.pos_slot]
        r.effort = if self.kind == "effort" { self.values[self.cmd_slot] } else { 0.0 }
        r.stalled = stalled
        r.reached_goal = reached
        return r
    }

    pub fn update(self, time: Time, period: Duration) -> ReturnType {
        let now = time.nanoseconds
        let pos = self.values[self.pos_slot]
        let vel = self.values[self.vel_slot]
        let g = self.goal
        if g != null and (g ?? (throw RuntimeError("goal"))).is_cancel_requested() {
            (g ?? (throw RuntimeError("goal"))).canceled(self.result(false, false))
            self.goal = null
            self.target = pos
        }
        let error = self.target - pos
        if self.kind == "position" {
            self.values[self.cmd_slot] = self.target
        } else {
            var effort = pid_step(
                self.pid,
                self.gains,
                error,
                -vel,
                float(period.nanoseconds) / 1e9,
                true
            )
            let cap = if self.target_effort > 0.0 { self.target_effort } else { self.max_effort }
            if cap > 0.0 {
                if effort > cap { effort = cap }
                if effort < -cap { effort = -cap }
            }
            self.values[self.cmd_slot] = effort
        }
        let goal = self.goal
        if goal == null { return ReturnType.OK }
        let h = goal ?? (throw RuntimeError("goal"))
        if error < self.tolerance and error > -self.tolerance {
            h.succeed(self.result(false, true))
            self.goal = null
            return ReturnType.OK
        }
        if vel > self.stall_velocity or vel < -self.stall_velocity {
            self.last_movement_ns = now
        } elif now - self.last_movement_ns > self.stall_timeout_ns {
            if self.allow_stalling {
                h.succeed(self.result(true, false))
            } else {
                h.abort(self.result(true, false))
            }
            self.goal = null
            return ReturnType.OK
        }
        if self.monitor_ns == 0 or
            self.last_feedback_ns < 0 or
            now - self.last_feedback_ns >= self.monitor_ns {
            self.last_feedback_ns = now
            let fb = GripperCommandAction.Feedback()
            fb.position = pos
            fb.effort = if self.kind == "effort" { self.values[self.cmd_slot] } else { 0.0 }
            h.publish_feedback(fb)
        }
        return ReturnType.OK
    }
}

#: effort_controllers/GripperActionController: the gripper driven through an effort interface with a PID.
pub class EffortGripperActionController extends GripperActionController {
    pub fn command_kind(self) -> str { return "effort" }
}

register_controller("position_controllers/GripperActionController", GripperActionController)
register_controller("effort_controllers/GripperActionController", EffortGripperActionController)
register_controller("gripper_controllers/GripperActionController", GripperActionController)
