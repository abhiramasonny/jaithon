#: MoveGroupInterface and PlanningSceneInterface for jaiROS nodes, as in moveit_cpp's client API: targets set on
#: the interface, then plan, move, execute and Cartesian paths through move_group's actions and services, all
#: returning futures.
from jairos import ActionClient
from jairos.entities import Future
from jairos.msg.moveit_msgs import MoveGroup, ExecuteTrajectory, GetCartesianPath, ApplyPlanningScene, MoveItErrorCodes
from jairos.msg.moveit_msgs import Constraints, JointConstraint, PositionConstraint, OrientationConstraint
from jairos.msg.moveit_msgs import CollisionObject, AttachedCollisionObject, PlanningScene as PlanningSceneMsg
from jairos.msg.moveit_msgs import RobotTrajectory as RobotTrajectoryMsg
from jairos.msg.shape_msgs import SolidPrimitive
from jairos.msg.geometry_msgs import Pose
from .model import RobotModel
from .state import RobotState

#: The outcome of a plan, move, execute or Cartesian call: MoveIt's error code, the trajectory, and for
#: Cartesian paths the fraction achieved.
pub class MoveResult {
    pub var error_code: int
    pub var message: str
    pub var trajectory: RobotTrajectoryMsg
    pub var planning_time: float
    pub var fraction: float

    pub fn init(self, error_code: int, message: str = "") {
        self.error_code = error_code
        self.message = message
        self.trajectory = RobotTrajectoryMsg()
        self.planning_time = 0.0
        self.fraction = 0.0
    }

    #: Did it succeed?
    pub fn ok(self) -> bool { return self.error_code == MoveItErrorCodes.SUCCESS }
}

#: A client of move_group for one planning group, owned by `node`.
pub class MoveGroupInterface {
    pub let node: any
    pub let model: RobotModel
    pub let group_name: str
    pub var velocity_scaling: float
    pub var acceleration_scaling: float
    pub var planning_time: float
    pub var planner_id: str
    pub var end_effector_link: str
    pub var goal: Constraints?
    pub var move_action: ActionClient
    pub var execute_action: ActionClient
    pub var cartesian_srv: any

    pub fn init(self, node: any, model: RobotModel, group_name: str) {
        self.node = node
        self.model = model
        self.group_name = group_name
        self.velocity_scaling = 0.1
        self.acceleration_scaling = 0.1
        self.planning_time = 5.0
        self.planner_id = ""
        self.end_effector_link = model.group(group_name).tip()
        self.goal = null
        self.move_action = ActionClient(node, MoveGroup, "/move_action")
        self.execute_action = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")
        self.cartesian_srv = node.client(GetCartesianPath, "/compute_cartesian_path")
    }

    #: Are move_group's actions up?
    pub fn ready(self) -> bool {
        return self.move_action.server_is_ready() and self.execute_action.server_is_ready()
    }

    #: Target joint values for the group's variables, in group order.
    pub fn set_joint_value_target(self, values: list[float]) -> void {
        let c = Constraints()
        let group = self.model.group(self.group_name)
        for (i, n) in group.variable_names.enumerate() {
            c.joint_constraints.push(
                JointConstraint(
                    joint_name: n,
                    position: values[i],
                    tolerance_above: 1e-4,
                    tolerance_below: 1e-4,
                    weight: 1.0
                )
            )
        }
        self.goal = c
    }

    #: Target a named state from the SRDF (`ready`, `extended`, ...).
    pub fn set_named_target(self, name: str) -> void {
        let group = self.model.group(self.group_name)
        let values = group.states[name]
        self.set_joint_value_target(group.variable_names.map(|n| values[n]))
    }

    #: Target `pose` (in `frame`) for `link` (the end effector link by default).
    pub fn set_pose_target(self, pose: Pose, frame: str = "", link: str = "") -> void {
        let c = Constraints()
        let pc = PositionConstraint()
        pc.header.frame_id = if frame == "" { self.model.root_frame } else { frame }
        pc.link_name = if link == "" { self.end_effector_link } else { link }
        pc.constraint_region.primitives = [
            SolidPrimitive(
                type_: SolidPrimitive.SPHERE,
                dimensions: [0.0001]
            ),
        ]
        pc.constraint_region.primitive_poses = [Pose(position: pose.position)]
        pc.weight = 1.0
        let oc = OrientationConstraint()
        oc.header.frame_id = pc.header.frame_id
        oc.link_name = pc.link_name
        oc.orientation = pose.orientation
        oc.absolute_x_axis_tolerance = 0.001
        oc.absolute_y_axis_tolerance = 0.001
        oc.absolute_z_axis_tolerance = 0.001
        oc.weight = 1.0
        c.position_constraints = [pc]
        c.orientation_constraints = [oc]
        self.goal = c
    }

    fn request(self, plan_only: bool) -> any {
        let g = MoveGroup.Goal()
        g.request.group_name = self.group_name
        g.request.num_planning_attempts = 1
        g.request.allowed_planning_time = self.planning_time
        g.request.max_velocity_scaling_factor = self.velocity_scaling
        g.request.max_acceleration_scaling_factor = self.acceleration_scaling
        g.request.planner_id = self.planner_id
        g.request.start_state.is_diff = true
        g.request.goal_constraints = [self.goal ?? Constraints()]
        g.planning_options.plan_only = plan_only
        g.planning_options.planning_scene_diff.is_diff = true
        g.planning_options.planning_scene_diff.robot_state.is_diff = true
        return g
    }

    fn send(self, plan_only: bool) -> Future {
        let done = Future()
        self.move_action.send_goal_async(self.request(plan_only)).then(fn(h: any) -> void {
            if not h.accepted {
                done.set_result(MoveResult(MoveItErrorCodes.FAILURE, "move_group rejected the goal"))
                return
            }
            h.get_result_async().then(fn(resp: any) -> void {
                let r = resp.result
                let out = MoveResult(r.error_code.val, r.error_code.message)
                out.trajectory = r.planned_trajectory
                out.planning_time = r.planning_time
                done.set_result(out)
            })
        })
        return done
    }

    #: Plan to the target without moving; the future holds a `MoveResult`.
    pub fn plan(self) -> Future { return self.send(true) }

    #: Plan to the target and execute; the future holds a `MoveResult`.
    pub fn move(self) -> Future { return self.send(false) }

    #: Execute a planned trajectory; the future holds a `MoveResult`.
    pub fn execute(self, trajectory: RobotTrajectoryMsg) -> Future {
        let done = Future()
        let g = ExecuteTrajectory.Goal()
        g.trajectory = trajectory
        self.execute_action.send_goal_async(g).then(fn(h: any) -> void {
            if not h.accepted {
                done.set_result(MoveResult(MoveItErrorCodes.FAILURE, "move_group rejected the trajectory"))
                return
            }
            h.get_result_async().then(fn(resp: any) -> void {
                let out = MoveResult(resp.result.error_code.val, resp.result.error_code.message)
                out.trajectory = trajectory
                done.set_result(out)
            })
        })
        return done
    }

    #: Plan a Cartesian path of the end effector through `waypoints` (poses in `frame`) in steps of `max_step`;
    #: the future holds a `MoveResult` with the fraction achieved.
    pub fn compute_cartesian_path(
        self,
        waypoints: list[Pose],
        max_step: float = 0.01,
        frame: str = "",
        avoid_collisions: bool = true
    ) -> Future {
        let req = GetCartesianPath.Request()
        req.header.frame_id = if frame == "" { self.model.root_frame } else { frame }
        req.start_state.is_diff = true
        req.group_name = self.group_name
        req.link_name = self.end_effector_link
        req.waypoints = waypoints
        req.max_step = max_step
        req.avoid_collisions = avoid_collisions
        req.max_velocity_scaling_factor = self.velocity_scaling
        req.max_acceleration_scaling_factor = self.acceleration_scaling
        return self.cartesian_srv.call_async(req).then(fn(resp: any) -> any {
            let out = MoveResult(resp.error_code.val, resp.error_code.message)
            out.trajectory = resp.solution
            out.fraction = resp.fraction
            return out
        })
    }
}

#: Adds, removes, attaches and detaches collision objects through move_group's `/apply_planning_scene`.
pub class PlanningSceneInterface {
    pub let node: any
    pub var apply_srv: any

    pub fn init(self, node: any) {
        self.node = node
        self.apply_srv = node.client(ApplyPlanningScene, "/apply_planning_scene")
    }

    fn apply(self, scene: PlanningSceneMsg) -> Future {
        scene.is_diff = true
        scene.robot_state.is_diff = true
        return self.apply_srv.call_async(ApplyPlanningScene.Request(scene: scene)).then(fn(r: any) -> any {
            return r.success
        })
    }

    #: Add or replace world objects; the future holds whether move_group applied them.
    pub fn apply_collision_objects(self, objects: list[CollisionObject]) -> Future {
        let s = PlanningSceneMsg()
        s.world.collision_objects = objects
        return self.apply(s)
    }

    #: Remove world objects by id.
    pub fn remove_collision_objects(self, ids: list[str]) -> Future {
        let s = PlanningSceneMsg()
        for id in ids {
            let o = CollisionObject()
            o.id = id
            o.operation = CollisionObject.REMOVE
            s.world.collision_objects.push(o)
        }
        return self.apply(s)
    }

    #: Attach world object `id` to `link`, allowed to touch `touch_links`.
    pub fn attach(self, id: str, link: str, touch_links: list[str] = []) -> Future {
        let s = PlanningSceneMsg()
        let a = AttachedCollisionObject()
        a.link_name = link
        a.object.id = id
        a.object.operation = CollisionObject.ADD
        a.touch_links = touch_links
        s.robot_state.attached_collision_objects = [a]
        return self.apply(s)
    }

    #: Detach object `id`, leaving it in the world where it is.
    pub fn detach(self, id: str) -> Future {
        let s = PlanningSceneMsg()
        let a = AttachedCollisionObject()
        a.object.id = id
        a.object.operation = CollisionObject.REMOVE
        s.robot_state.attached_collision_objects = [a]
        return self.apply(s)
    }
}
