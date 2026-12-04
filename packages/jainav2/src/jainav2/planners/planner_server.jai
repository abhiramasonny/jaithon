#: nav2_planner::PlannerServer: the planner_server lifecycle node with its global_costmap, the GlobalPlanner
#: plugins, the compute_path_to_pose and compute_path_through_poses actions, the plan topic and is_path_valid.
from std.math import atan2
from jairos import Context, NodeOptions, TransitionCallbackReturn, LifecycleState, SetParametersResult, ParameterType, QoS
from jairos.time import Duration
from jairos.msg.nav_msgs import Path
from jairos.msg.geometry_msgs import PoseStamped
from jainav2.msg.nav2_msgs import ComputePathToPose, ComputePathThroughPoses, IsPathValid
from ..core import PlannerException, InvalidPlanner, StartOccupied, GoalOccupied, NoValidPathCouldBeFound
from ..core import PlannerTimedOut, StartOutsideMapBounds, GoalOutsideMapBounds, PlannerTFError, NoViapointsGiven
from ..core import PlannerCancelled
from ..util.lifecycle_node import Nav2LifecycleNode, PRIMARY_STATE_ACTIVE, get_plugin_type_param
from ..util.simple_action_server import SimpleActionServer
from ..util.robot_utils import yaw_of
from ..util.geometry import euclidean_distance
from ..costmap.costmap_2d_ros import Costmap2DROS
from ..costmap.costmap_2d import LETHAL_OBSTACLE, INSCRIBED_INFLATED_OBSTACLE, FREE_SPACE
from ..costmap.collision import FootprintCollisionChecker
from .registry import create_planner

let SUCCESS = TransitionCallbackReturn.SUCCESS
let FAILURE = TransitionCallbackReturn.FAILURE

#: The error code a planner exception maps to (base 200 for ToPose, 300 for ThroughPoses).
pub fn planner_error_code(e: Error, base: int) -> int {
    if e is InvalidPlanner { return base + 1 }
    if e is PlannerTFError { return base + 2 }
    if e is StartOutsideMapBounds { return base + 3 }
    if e is GoalOutsideMapBounds { return base + 4 }
    if e is StartOccupied { return base + 5 }
    if e is GoalOccupied { return base + 6 }
    if e is PlannerTimedOut { return base + 7 }
    if e is NoValidPathCouldBeFound { return base + 8 }
    if e is NoViapointsGiven { return base + 9 }
    return base
}

pub class PlannerServer extends Nav2LifecycleNode {
    pub var planner_ids: list[str]
    pub var planner_types: list[str]
    pub var planners: dict[str, any]
    pub var planner_ids_concat: str
    pub var costmap_ros: Costmap2DROS
    pub var costmap: any
    pub var tf: any
    pub var collision_checker: FootprintCollisionChecker?
    pub var max_planner_duration: float
    pub var costmap_update_timeout: float
    pub var plan_publisher: any
    pub var action_server_pose: SimpleActionServer?
    pub var action_server_poses: SimpleActionServer?
    pub var is_path_valid_service: any
    pub var dyn_params_handler: any
    pub var warned_no_id: bool
    pub var plan_times_us: list[float]
    var _wait: any

    pub fn init(
        self,
        name: str = "planner_server",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {},
        options: NodeOptions? = null,
        tf_buffer: any = null,
        costmap_overrides: dict[str, any] = {}
    ) {
        super.init(name, namespace, context, parameter_overrides, options)
        self.get_logger().info("Creating")
        self.planners = {}
        self.planner_types = []
        self.planner_ids_concat = ""
        self.costmap = null
        self.tf = null
        self.collision_checker = null
        self.max_planner_duration = 0.0
        self.costmap_update_timeout = 1.0
        self.plan_publisher = null
        self.action_server_pose = null
        self.action_server_poses = null
        self.is_path_valid_service = null
        self.dyn_params_handler = null
        self.warned_no_id = false
        self.plan_times_us = []
        self._wait = null
        self.declare_parameter("planner_plugins", ["GridBased"])
        self.declare_parameter("expected_planner_frequency", 1.0)
        self.declare_parameter("action_server_result_timeout", 10.0)
        self.declare_parameter("costmap_update_timeout", 1.0)
        self.planner_ids = self.get_parameter("planner_plugins").value
        if self.planner_ids == ["GridBased"] {
            self.declare_parameter("GridBased.plugin", "nav2_navfn_planner::NavfnPlanner")
        }
        let ns = self.get_namespace()
        let sim: bool = self.param_or("use_sim_time", false)
        self.costmap_ros = Costmap2DROS("global_costmap", if ns == "" {
            "/"
        } else {
            ns
        }, context: self.context, parameter_overrides: costmap_overrides, tf_buffer: tf_buffer, use_sim_time: sim)
    }

    #: The nodes this server needs spun (Nav2 spins the costmap on its own thread).
    pub fn nodes(self) -> list[any] { return [self, self.costmap_ros] }

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Configuring")
        self.costmap_ros.configure()
        self.costmap = self.costmap_ros.get_costmap()
        if not self.costmap_ros.get_use_radius() {
            self.collision_checker = FootprintCollisionChecker(self.costmap)
        }
        self.get_logger().debug(f"Costmap size: {self.costmap.size_x},{self.costmap.size_y}")
        self.tf = self.costmap_ros.get_tf_buffer()
        self.planner_types = []
        for id in self.planner_ids {
            try {
                let t = get_plugin_type_param(self, id)
                let p = create_planner(t)
                self.get_logger().info(f"Created global planner plugin {id} of type {t}")
                p.configure(self, id, self.tf, self.costmap_ros)
                self.planner_types.push(t)
                self.planners[id] = p
            } catch e: Error {
                self.get_logger().fatal(f"Failed to create global planner. Exception: {e.message}")
                self.on_cleanup(state)
                return FAILURE
            }
        }
        self.planner_ids_concat = ""
        for id in self.planner_ids { self.planner_ids_concat = self.planner_ids_concat + id + " " }
        self.get_logger().info(f"Planner Server has {self.planner_ids_concat} planners available.")
        let freq: float = self.get_parameter("expected_planner_frequency").value
        if freq > 0.0 {
            self.max_planner_duration = 1.0 / freq
        } else {
            self.get_logger().warn(
                f"The expected planner frequency parameter is {freq:.4f} Hz. The value should to be greater than 0.0 to turn on duration overrrun warning messages"
            )
            self.max_planner_duration = 0.0
        }
        self.plan_publisher = self.create_lifecycle_publisher(Path, "plan", qos: QoS(1))
        let result_timeout: float = self.get_parameter("action_server_result_timeout").value
        self.costmap_update_timeout = self.get_parameter("costmap_update_timeout").value
        self.action_server_pose = SimpleActionServer(
            self,
            ComputePathToPose,
            "compute_path_to_pose",
            || self.compute_plan(),
            result_timeout: result_timeout
        )
        self.action_server_poses = SimpleActionServer(
            self,
            ComputePathThroughPoses,
            "compute_path_through_poses",
            || self.compute_plan_through_poses(),
            result_timeout: result_timeout
        )
        return SUCCESS
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Activating")
        self.action_server_pose?.activate()
        self.action_server_poses?.activate()
        if self.costmap_ros.activate().id != PRIMARY_STATE_ACTIVE { return FAILURE }
        for id in self.planner_ids { self.planners[id].activate() }
        self.is_path_valid_service = self.service(
            IsPathValid,
            "is_path_valid",
            |req, rsp| self.is_path_valid(req, rsp)
        )
        self.dyn_params_handler = self.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
        self.create_bond()
        return SUCCESS
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Deactivating")
        self.action_server_pose?.deactivate()
        self.action_server_poses?.deactivate()
        self.costmap_ros.deactivate()
        for id in self.planner_ids {
            if self.planners.has(id) { self.planners[id].deactivate() }
        }
        if self.dyn_params_handler is not null {
            self.remove_on_set_parameters_callback(self.dyn_params_handler)
        }
        self.dyn_params_handler = null
        self.destroy_bond()
        return SUCCESS
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Cleaning up")
        self.action_server_pose?.destroy()
        self.action_server_poses?.destroy()
        self.action_server_pose = null
        self.action_server_poses = null
        if self.plan_publisher is not null { self.destroy_publisher(self.plan_publisher) }
        self.plan_publisher = null
        if self.is_path_valid_service is not null {
            self.destroy_service(self.is_path_valid_service)
        }
        self.is_path_valid_service = null
        self.tf = null
        if self.costmap_ros.get_current_state().id != 1 { self.costmap_ros.cleanup() }
        for id in self.planners.keys() { self.planners[id].cleanup() }
        self.planners = {}
        self.costmap = null
        return SUCCESS
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Shutting down")
        return SUCCESS
    }

    #: Nav2's waitForCostmap without blocking: run `then` once the costmap is current, or fail on timeout.
    fn _when_costmap_current(self, server: SimpleActionServer, then: any, base: int) -> bool {
        if self.costmap_ros.is_current() {
            then()
            return true
        }
        let start_ns = self.now().nanoseconds
        let timeout_ns = int(self.costmap_update_timeout * 1e9)
        self._wait = self.create_wall_timer(
            0.01,
            || self._poll_costmap(server, then, base, start_ns, timeout_ns)
        )
        return false
    }

    pub fn _poll_costmap(
        self,
        server: SimpleActionServer,
        then: any,
        base: int,
        start_ns: int,
        timeout_ns: int
    ) -> void {
        if self.costmap_ros.is_current() {
            self._stop_wait()
            then()
            server.work_done()
        } elif self.now().nanoseconds - start_ns > timeout_ns {
            self._stop_wait()
            let r = server.action_type.Result()
            r.error_code = base + 7
            self.get_logger().warn(f"Costmap timed out waiting for update")
            server.terminate_current(r)
            server.work_done()
        }
    }

    fn _stop_wait(self) -> void {
        if self._wait is not null { self.destroy_timer(self._wait) }
        self._wait = null
    }

    pub fn compute_plan(self) -> bool {
        let server = self.action_server_pose ?? (throw RuntimeError("server"))
        if not server.is_server_active() or self._cancelled(server) { return true }
        return self._when_costmap_current(server, || self._compute_plan_now(server), 200)
    }

    fn _cancelled(self, server: SimpleActionServer) -> bool {
        if server.is_cancel_requested() {
            self.get_logger().info("Goal was canceled. Canceling planning action.")
            server.terminate_all()
            return true
        }
        return false
    }

    pub fn _compute_plan_now(self, server: SimpleActionServer) -> void {
        let start_time = self.now().nanoseconds
        var goal = server.get_current_goal()
        let result = ComputePathToPose.Result()
        var start = PoseStamped()
        try {
            if server.is_preempt_requested() { goal = server.accept_pending_goal() }
            let s = self.get_start_pose(goal)
            if s is null { throw PlannerTFError("Unable to get start pose") }
            start = s ?? start
            let gs = self.costmap_ros.transform_pose_to_global_frame(goal.goal)
            let ss = self.costmap_ros.transform_pose_to_global_frame(start)
            if gs is null or ss is null {
                throw PlannerTFError("Unable to transform poses to global frame")
            }
            let goal_pose: PoseStamped = gs ?? goal.goal
            start = ss ?? start
            result.path = self.get_plan(
                start,
                goal_pose,
                goal.planner_id,
                || server.is_cancel_requested()
            )
            if not self.validate_path(goal_pose, result.path, goal.planner_id) {
                throw NoValidPathCouldBeFound(goal.planner_id + " generated a empty path")
            }
            self.publish_plan(result.path)
            let dt = self.now().nanoseconds - start_time
            result.planning_time = Duration.from_ns(dt).to_msg()
            self.plan_times_us.push(float(dt) / 1000.0)
            if self.max_planner_duration > 0.0 and float(dt) / 1e9 > self.max_planner_duration {
                self.get_logger().warn(
                    f"Planner loop missed its desired rate of {1.0 / self.max_planner_duration:.4f} Hz. Current loop rate is {1e9 / float(dt):.4f} Hz"
                )
            }
            server.succeeded_current(result)
        } catch e: PlannerCancelled {
            self.get_logger().info("Goal was canceled. Canceling planning action.")
            server.terminate_all()
        } catch e: Error {
            self.exception_warning(start, goal.goal, goal.planner_id, e)
            result.error_code = planner_error_code(e, 200)
            server.terminate_current(result)
        }
    }

    pub fn compute_plan_through_poses(self) -> bool {
        let server = self.action_server_poses ?? (throw RuntimeError("server"))
        if not server.is_server_active() or self._cancelled(server) { return true }
        return self._when_costmap_current(server, || self._compute_through_now(server), 300)
    }

    pub fn _compute_through_now(self, server: SimpleActionServer) -> void {
        let start_time = self.now().nanoseconds
        var goal = server.get_current_goal()
        let result = ComputePathThroughPoses.Result()
        let concat = Path()
        var curr_start = PoseStamped()
        var curr_goal = PoseStamped()
        try {
            if server.is_preempt_requested() { goal = server.accept_pending_goal() }
            if goal.goals.len() == 0 { throw NoViapointsGiven("No viapoints given") }
            let s = self.get_start_pose(goal)
            if s is null { throw PlannerTFError("Unable to get start pose") }
            for i in 0..goal.goals.len() {
                if i == 0 {
                    curr_start = s ?? curr_start
                } else {
                    curr_start = concat.poses[concat.poses.len() - 1]
                    curr_start.header = concat.header
                }
                curr_goal = goal.goals[i]
                let a = self.costmap_ros.transform_pose_to_global_frame(curr_start)
                let b = self.costmap_ros.transform_pose_to_global_frame(curr_goal)
                if a is null or b is null {
                    throw PlannerTFError("Unable to transform poses to global frame")
                }
                curr_start = a ?? curr_start
                curr_goal = b ?? curr_goal
                let p = self.get_plan(
                    curr_start,
                    curr_goal,
                    goal.planner_id,
                    || server.is_cancel_requested()
                )
                if not self.validate_path(curr_goal, p, goal.planner_id) {
                    throw NoValidPathCouldBeFound(goal.planner_id + " generated a empty path")
                }
                let n = p.poses.len()
                if i == 0 or n == 1 {
                    for q in p.poses { concat.poses.push(q) }
                } elif n > 1 {
                    for q in p.poses[1:] { concat.poses.push(q) }
                }
                concat.header = p.header
            }
            result.path = concat
            self.publish_plan(result.path)
            let dt = self.now().nanoseconds - start_time
            result.planning_time = Duration.from_ns(dt).to_msg()
            if self.max_planner_duration > 0.0 and float(dt) / 1e9 > self.max_planner_duration {
                self.get_logger().warn(
                    f"Planner loop missed its desired rate of {1.0 / self.max_planner_duration:.4f} Hz. Current loop rate is {1e9 / float(dt):.4f} Hz"
                )
            }
            server.succeeded_current(result)
        } catch e: PlannerCancelled {
            self.get_logger().info("Goal was canceled. Canceling planning action.")
            server.terminate_all()
        } catch e: Error {
            self.exception_warning(curr_start, curr_goal, goal.planner_id, e)
            result.error_code = planner_error_code(e, 300)
            server.terminate_current(result)
        }
    }

    pub fn get_start_pose(self, goal: any) -> PoseStamped? {
        if goal.use_start { return goal.start }
        return self.costmap_ros.get_robot_pose()
    }

    pub fn get_plan(
        self,
        start: PoseStamped,
        goal: PoseStamped,
        planner_id: str,
        cancel_checker: any
    ) -> Path {
        self.get_logger().debug(
            f"Attempting to a find path from ({start.pose.position.x:.2f}, {start.pose.position.y:.2f}) to ({goal.pose.position.x:.2f}, {goal.pose.position.y:.2f})."
        )
        if self.planners.has(planner_id) {
            return self.planners[planner_id].create_plan(start, goal, cancel_checker)
        }
        if self.planners.len() == 1 and planner_id == "" {
            if not self.warned_no_id {
                self.get_logger().warn(
                    f"No planners specified in action call. Server will use only plugin {self.planner_ids_concat} in server. This warning will appear once."
                )
                self.warned_no_id = true
            }
            return self.planners[self.planner_ids[0]].create_plan(start, goal, cancel_checker)
        }
        self.get_logger().error(
            f"planner {planner_id} is not a valid planner. Planner names are: {self.planner_ids_concat}"
        )
        throw InvalidPlanner(f"Planner id {planner_id} is invalid")
    }

    pub fn validate_path(self, goal: PoseStamped, path: Path, planner_id: str) -> bool {
        if path.poses.len() == 0 {
            self.get_logger().warn(
                f"Planning algorithm {planner_id} failed to generate a valid path to ({goal.pose.position.x:.2f}, {goal.pose.position.y:.2f})"
            )
            return false
        }
        self.get_logger().debug(
            f"Found valid path of size {path.poses.len()} to ({goal.pose.position.x:.2f}, {goal.pose.position.y:.2f})"
        )
        return true
    }

    pub fn publish_plan(self, path: Path) -> void {
        if self.plan_publisher.is_activated() and self.plan_publisher.get_subscription_count() > 0 {
            self.plan_publisher.publish(path)
        }
    }

    pub fn is_path_valid(self, req: any, rsp: any) -> any {
        rsp.is_valid = true
        if req.path.poses.len() == 0 {
            rsp.is_valid = false
            return rsp
        }
        var closest = 0
        let cur = self.costmap_ros.get_robot_pose()
        if cur is not null {
            let pose: PoseStamped = cur ?? PoseStamped()
            var closest_distance = 3.4028234663852886e38
            for i in 0..req.path.poses.len() {
                let d = __prim__.f32_round(
                    euclidean_distance(pose.pose.position, req.path.poses[i].pose.position)
                )
                if d < closest_distance {
                    closest = i
                    closest_distance = d
                }
            }
            let use_radius = self.costmap_ros.get_use_radius()
            for i in closest..req.path.poses.len() {
                let pos = req.path.poses[i].pose.position
                var cost = FREE_SPACE
                if use_radius {
                    let m = self.costmap.world_to_map(pos.x, pos.y)
                    if m is not null {
                        let (mx, my) = m ?? (0, 0)
                        cost = self.costmap.get_cost(mx, my)
                    } else {
                        cost = LETHAL_OBSTACLE
                    }
                } else {
                    let cc = self.collision_checker ?? FootprintCollisionChecker(self.costmap)
                    cost = int(
                        cc.footprint_cost_at_pose(
                            pos.x,
                            pos.y,
                            yaw_of(req.path.poses[i].pose.orientation),
                            self.costmap_ros.get_robot_footprint()
                        )
                    )
                }
                if use_radius and (cost == LETHAL_OBSTACLE or cost == INSCRIBED_INFLATED_OBSTACLE) {
                    rsp.is_valid = false
                    break
                } elif cost == LETHAL_OBSTACLE {
                    rsp.is_valid = false
                    break
                }
            }
        }
        return rsp
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        for p in parameters {
            if p.type_ == ParameterType.DOUBLE and p.name == "expected_planner_frequency" {
                let v: float = p.value
                if v > 0.0 {
                    self.max_planner_duration = 1.0 / v
                } else {
                    self.get_logger().warn(
                        f"The expected planner frequency parameter is {v:.4f} Hz. The value should to be greater than 0.0 to turn on duration overrrun warning messages"
                    )
                    self.max_planner_duration = 0.0
                }
            }
        }
        return SetParametersResult(successful: true)
    }

    pub fn exception_warning(
        self,
        start: PoseStamped,
        goal: PoseStamped,
        planner_id: str,
        e: Error
    ) -> void {
        self.get_logger().warn(
            f"{planner_id} plugin failed to plan from ({start.pose.position.x:.2f}, {start.pose.position.y:.2f}) to ({goal.pose.position.x:.2f}, {goal.pose.position.y:.2f}): \"{e.message}\""
        )
    }
}
