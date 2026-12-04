#: move_group for jaiROS: the MoveGroup and ExecuteTrajectory actions, the planning scene, IK, FK, Cartesian
#: and motion plan services, and trajectory execution through FollowJointTrajectory controllers.
from std.io import read_file
import jairos as ros
from jairos import Node, ActionServer, ActionClient
from jairos.entities import Future
from jairos.yaml import parse_yaml
from jairos.msg.moveit_msgs import MoveGroup, ExecuteTrajectory, MoveItErrorCodes, PlanningScene as PlanningSceneMsg
from jairos.msg.moveit_msgs import GetPlanningScene, ApplyPlanningScene, GetPositionIK, GetPositionFK, GetMotionPlan
from jairos.msg.moveit_msgs import GetCartesianPath, DisplayTrajectory, RobotTrajectory as RobotTrajectoryMsg
from jairos.msg.moveit_msgs import RobotState as RobotStateMsg
from jairos.msg.control_msgs import FollowJointTrajectory
from jairos.msg.trajectory_msgs import JointTrajectory, JointTrajectoryPoint
from jairos.msg.sensor_msgs import JointState
from jairos.msg.geometry_msgs import PoseStamped
from .model import RobotModel
from .resources import panda_model, share_dir
from .planning_scene import PlanningScene, pose_to_12, pose_from_12, mul_12, inverse_12
from .pipeline import PlanningPipeline, solve_ik
from .cartesian import compute_cartesian_path

#: One FollowJointTrajectory controller MoveIt can send to.
pub class ControllerHandle {
    pub let name: str
    pub let joints: list[str]
    pub let action: ActionClient

    pub fn init(self, name: str, joints: list[str], action: ActionClient) {
        self.name = name
        self.joints = joints
        self.action = action
    }
}

fn _code(v: int, message: str = "") -> MoveItErrorCodes {
    return MoveItErrorCodes(val: v, message: message, source: "move_group")
}

#: The move_group node. Parameters: `robot_description` and `robot_description_semantic` (URDF and SRDF text;
#: the MoveIt resources Panda when empty), `moveit_controllers` (a moveit_controllers.yaml path), and
#: `allowed_start_tolerance`.
pub class MoveGroupNode extends Node {
    pub var model: RobotModel
    pub var scene: PlanningScene
    pub var pipeline: PlanningPipeline
    pub var controllers: list[ControllerHandle]
    pub var start_tolerance: float
    pub var seen_joint_state: bool
    pub var scene_pub: any
    pub var display_pub: any
    pub var move_server: ActionServer
    pub var execute_server: ActionServer

    pub fn init(self, name: str = "move_group") {
        super.init(name)
        let urdf: str = self.param("robot_description", "")
        let srdf: str = self.param("robot_description_semantic", "")
        self.model = if urdf == "" { panda_model() } else { RobotModel(urdf, srdf) }
        self.scene = PlanningScene(self.model)
        self.pipeline = PlanningPipeline()
        self.start_tolerance = self.param("allowed_start_tolerance", 0.01)
        self.seen_joint_state = false
        let default_cfg = share_dir() +
            "/moveit_resources_panda_moveit_config/config/moveit_controllers.yaml"
        let cfg_path: str = self.param("moveit_controllers", default_cfg)
        self.controllers = []
        let cfg = parse_yaml(read_file(cfg_path))
        let simple = cfg["moveit_simple_controller_manager"]
        for c in simple["controller_names"] {
            let entry = simple[c]
            let ns = entry.get("action_ns") ?? "follow_joint_trajectory"
            let joints: list[str] = entry["joints"].map(|j| str(j))
            self.controllers.push(
                ControllerHandle(c, joints, ActionClient(self, FollowJointTrajectory, f"/{c}/{ns}"))
            )
        }
        self.subscribe(JointState, "/joint_states", self.on_joint_state, qos: 10)
        self.subscribe(PlanningSceneMsg, "/planning_scene", fn(m: PlanningSceneMsg) -> void {
            self.scene.apply_message(m)
            self.publish_scene()
        }, qos: 10)
        self.scene_pub = self.publisher(PlanningSceneMsg, "/monitored_planning_scene", qos: 10)
        self.display_pub = self.publisher(DisplayTrajectory, "/display_planned_path", qos: 10)
        self.service(GetPlanningScene, "/get_planning_scene", self.on_get_scene)
        self.service(ApplyPlanningScene, "/apply_planning_scene", self.on_apply_scene)
        self.service(GetPositionIK, "/compute_ik", self.on_ik)
        self.service(GetPositionFK, "/compute_fk", self.on_fk)
        self.service(GetMotionPlan, "/plan_kinematic_path", self.on_plan)
        self.service(GetCartesianPath, "/compute_cartesian_path", self.on_cartesian)
        self.move_server = ActionServer(self, MoveGroup, "/move_action", self.on_move)
        self.execute_server = ActionServer(
            self,
            ExecuteTrajectory,
            "/execute_trajectory",
            self.on_execute
        )
        self.get_logger().info(
            f"move_group ready for '{self.model.name}' with {self.controllers.len()} controller(s)"
        )
    }

    fn on_joint_state(self, m: JointState) -> void {
        for (i, n) in m.name.enumerate() {
            if self.model.variable_index.has(n) and i < m.position.len() {
                self.scene.current_state.set_variable(n, m.position[i])
            }
        }
        self.seen_joint_state = true
    }

    #: Publish the full scene on `/monitored_planning_scene`.
    pub fn publish_scene(self) -> void { self.scene_pub.publish(self.scene.to_message()) }

    fn on_get_scene(self, req: any, resp: any) -> any {
        resp.scene = self.scene.to_message()
        return resp
    }

    fn on_apply_scene(self, req: any, resp: any) -> any {
        self.scene.apply_message(req.scene)
        self.publish_scene()
        resp.success = true
        return resp
    }

    fn state_from(self, msg: RobotStateMsg) -> any {
        let s = self.scene.current_state.copy()
        for (i, n) in msg.joint_state.name.enumerate() {
            if self.model.variable_index.has(n) and i < msg.joint_state.position.len() {
                s.set_variable(n, msg.joint_state.position[i])
            }
        }
        s.update()
        return s
    }

    fn on_ik(self, req: any, resp: any) -> any {
        let r = req.ik_request
        if not self.model.groups.has(r.group_name) {
            resp.error_code = _code(MoveItErrorCodes.INVALID_GROUP_NAME)
            return resp
        }
        let group = self.model.group(r.group_name)
        let seed = self.state_from(r.robot_state)
        let link = if r.ik_link_name != "" { r.ik_link_name } else { group.tip() }
        let target = mul_12(
            self.scene.frame_transform(r.pose_stamped.header.frame_id, seed),
            pose_to_12(r.pose_stamped.pose)
        )
        let timeout = float(r.timeout.sec) + float(r.timeout.nanosec) * 1e-9
        let q = solve_ik(self.scene, group, link, target, seed, timeout: if timeout > 0.0 {
            timeout
        } else {
            0.1
        }, avoid_collisions: r.avoid_collisions)
        if q == null {
            resp.error_code = _code(MoveItErrorCodes.NO_IK_SOLUTION)
            return resp
        }
        seed.set_group_positions(group, q ?? [])
        resp.solution = self.scene.state_message(seed)
        resp.error_code = _code(MoveItErrorCodes.SUCCESS)
        return resp
    }

    fn on_fk(self, req: any, resp: any) -> any {
        let s = self.state_from(req.robot_state)
        let frame = if req.header.frame_id == "" {
            self.model.root_frame
        } else {
            req.header.frame_id
        }
        let inv = inverse_12(self.scene.frame_transform(frame, s))
        for link in req.fk_link_names {
            if not self.model.link_index.has(link) {
                resp.error_code = _code(MoveItErrorCodes.INVALID_LINK_NAME, link)
                return resp
            }
            let p = PoseStamped()
            p.header.frame_id = frame
            p.pose = pose_from_12(mul_12(inv, s.global_transform(link)))
            resp.pose_stamped.push(p)
            resp.fk_link_names.push(link)
        }
        resp.error_code = _code(MoveItErrorCodes.SUCCESS)
        return resp
    }

    fn on_plan(self, req: any, resp: any) -> any {
        let r = self.pipeline.plan(self.scene, req.motion_plan_request)
        resp.motion_plan_response.error_code = _code(r.error_code, r.message)
        resp.motion_plan_response.planning_time = r.planning_time
        resp.motion_plan_response.group_name = req.motion_plan_request.group_name
        if r.trajectory != null {
            resp.motion_plan_response.trajectory = (r.trajectory ?? (throw ValueError("trajectory"))).to_msg()
            resp.motion_plan_response.trajectory_start = self.scene.state_message(
                r.start_state ?? self.scene.current_state
            )
        }
        return resp
    }

    fn on_cartesian(self, req: any, resp: any) -> any {
        let r = compute_cartesian_path(self.scene, req, self.state_from(req.start_state))
        resp.start_state = req.start_state
        resp.fraction = r.fraction
        resp.error_code = _code(r.error_code, r.message)
        if r.trajectory != null {
            resp.solution = (r.trajectory ?? (throw ValueError("trajectory"))).to_msg()
        }
        return resp
    }

    #: Send `traj` to the controllers owning its joints; the future completes with a MoveIt error code.
    pub fn execute(self, traj: RobotTrajectoryMsg) -> Future {
        let done = Future()
        let jt = traj.joint_trajectory
        if jt.points.is_empty() {
            done.set_result(MoveItErrorCodes.SUCCESS)
            return done
        }
        let first = jt.points[0]
        for (i, n) in jt.joint_names.enumerate() {
            if self.model.variable_index.has(n) and self.seen_joint_state {
                let cur = self.scene.current_state.variable(n)
                if abs(cur - first.positions[i]) > self.start_tolerance {
                    self.get_logger().error(
                        f"trajectory starts {abs(cur - first.positions[i]):.4f} away from the current state of {n}"
                    )
                    done.set_result(MoveItErrorCodes.CONTROL_FAILED)
                    return done
                }
            }
        }
        var parts: list[(ControllerHandle, JointTrajectory)] = []
        var covered: list[str] = []
        for c in self.controllers {
            var idx: list[int] = []
            for (i, n) in jt.joint_names.enumerate() {
                if c.joints.contains(n) { idx.push(i) }
            }
            if idx.is_empty() { continue }
            let sub = JointTrajectory()
            sub.header = jt.header
            sub.joint_names = idx.map(|i| jt.joint_names[i])
            for p in jt.points {
                let q = JointTrajectoryPoint(time_from_start: p.time_from_start)
                q.positions = idx.map(|i| p.positions[i])
                q.velocities = if p.velocities.len() == jt.joint_names.len() {
                    idx.map(|i| p.velocities[i])
                } else {
                    []
                }
                q.accelerations = if p.accelerations.len() == jt.joint_names.len() {
                    idx.map(|i| p.accelerations[i])
                } else {
                    []
                }
                sub.points.push(q)
            }
            for n in sub.joint_names { covered.push(n) }
            parts.push((c, sub))
        }
        if covered.len() != jt.joint_names.len() {
            self.get_logger().error("no controller for some joints of the trajectory")
            done.set_result(MoveItErrorCodes.CONTROL_FAILED)
            return done
        }
        let tally: list[int] = [parts.len(), 0]
        for (c, sub) in parts {
            if not c.action.server_is_ready() {
                self.get_logger().error(f"controller '{c.name}' is not available")
                done.set_result(MoveItErrorCodes.CONTROL_FAILED)
                return done
            }
            let goal = FollowJointTrajectory.Goal()
            goal.trajectory = sub
            c.action.send_goal_async(goal).then(fn(handle: any) -> void {
                if not handle.accepted {
                    tally[1] = 1
                    tally[0] -= 1
                    if tally[0] == 0 {
                        done.set_result(MoveItErrorCodes.CONTROL_FAILED)
                    }
                    return
                }
                handle.get_result_async().then(fn(res: any) -> void {
                    if res.result.error_code != 0 {
                        tally[1] = 1
                    }
                    tally[0] -= 1
                    if tally[0] == 0 {
                        done.set_result(if tally[1] == 1 {
                            MoveItErrorCodes.CONTROL_FAILED
                        } else {
                            MoveItErrorCodes.SUCCESS
                        })
                    }
                })
            })
        }
        return done
    }

    fn on_execute(self, handle: any) -> any {
        let fb = ExecuteTrajectory.Feedback()
        fb.state = "MONITOR"
        handle.publish_feedback(fb)
        self.execute(handle.request.trajectory).then(fn(code: int) -> void {
            let res = ExecuteTrajectory.Result()
            res.error_code = _code(code)
            if code == MoveItErrorCodes.SUCCESS {
                handle.succeed(res)
            } else {
                handle.abort(res)
            }
        })
        return null
    }

    fn on_move(self, handle: any) -> any {
        let goal = handle.request
        if not self.seen_joint_state {
            let stale = MoveGroup.Result()
            stale.error_code = _code(
                MoveItErrorCodes.ROBOT_STATE_STALE,
                "no joint states received yet"
            )
            handle.abort(stale)
            return null
        }
        let diff = goal.planning_options.planning_scene_diff
        if diff.is_diff { self.scene.apply_message(diff) }
        let fb = MoveGroup.Feedback()
        fb.state = "PLANNING"
        handle.publish_feedback(fb)
        let r = self.pipeline.plan(self.scene, goal.request)
        let res = MoveGroup.Result()
        res.planning_time = r.planning_time
        res.error_code = _code(r.error_code, r.message)
        if r.trajectory == null {
            handle.abort(res)
            return null
        }
        let traj = (r.trajectory ?? (throw ValueError("trajectory"))).to_msg()
        res.trajectory_start = self.scene.state_message(r.start_state ?? self.scene.current_state)
        res.planned_trajectory = traj
        let display = DisplayTrajectory()
        display.model_id = self.model.name
        display.trajectory = [traj]
        display.trajectory_start = res.trajectory_start
        self.display_pub.publish(display)
        if goal.planning_options.plan_only {
            handle.succeed(res)
            return null
        }
        fb.state = "MONITOR"
        handle.publish_feedback(fb)
        self.execute(traj).then(fn(code: int) -> void {
            res.error_code = _code(code)
            if code == MoveItErrorCodes.SUCCESS {
                res.executed_trajectory = traj
                handle.succeed(res)
            } else {
                handle.abort(res)
            }
        })
        return null
    }
}
