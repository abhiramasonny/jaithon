#: nav2_theta_star_planner::ThetaStarPlanner: the GlobalPlanner plugin around ThetaStar (path interpolation at the
#: costmap resolution, final approach orientation, dynamic parameters).
from std.math import atan2
from jairos import SetParametersResult, ParameterType
from jairos.msg.nav_msgs import Path
from jairos.msg.geometry_msgs import PoseStamped, Pose
from ..core import StartOutsideMapBounds, GoalOutsideMapBounds, GoalOccupied, NoValidPathCouldBeFound
from ..core import PlannerException, PlannerCancelled
from ..util.lifecycle_node import declare_parameter_if_not_declared
from ..util.geometry import orientation_around_z_axis
from ..util.fmath import libm_hypot, fma
from ..costmap.costmap_2d import LETHAL_OBSTACLE
from .theta_star import ThetaStar

fn _fmt6(x: float) -> str { return f"{x:.6f}" }

fn _same_orientation(a: any, b: any) -> bool {
    return a.x == b.x and a.y == b.y and a.z == b.z and a.w == b.w
}

fn _to_world(c: any, mx: int, my: int) -> (float, float) {
    return (
        fma(float(mx) + 0.5, c.resolution, c.origin_x),
        fma(float(my) + 0.5, c.resolution, c.origin_y)
    )
}

pub class ThetaStarPlanner {
    pub var node: any
    pub var name: str
    pub var tf: any
    pub var global_frame: str
    pub var logger: any
    pub var clock: any
    pub var use_final_approach_orientation: bool
    pub var planner: ThetaStar?
    pub var dyn_params_handler: any

    pub fn init(self) {
        self.node = null
        self.name = ""
        self.tf = null
        self.global_frame = ""
        self.logger = null
        self.clock = null
        self.use_final_approach_orientation = false
        self.planner = null
        self.dyn_params_handler = null
    }

    fn _p(self) -> ThetaStar {
        return self.planner ?? (throw RuntimeError("ThetaStarPlanner is not configured"))
    }

    pub fn configure(self, node: any, name: str, tf: any, costmap_ros: any) -> void {
        let p = ThetaStar()
        self.planner = p
        self.node = node
        self.logger = node.get_logger()
        self.clock = node.get_clock()
        self.name = name
        self.tf = tf
        p.costmap = costmap_ros.get_costmap()
        self.global_frame = costmap_ros.get_global_frame_id()
        declare_parameter_if_not_declared(node, name + ".how_many_corners", 8)
        p.how_many_corners = node.get_parameter(name + ".how_many_corners").value
        if p.how_many_corners != 8 and p.how_many_corners != 4 {
            p.how_many_corners = 8
            self.logger.warn(
                "Your value for - .how_many_corners  was overridden, and is now set to 8"
            )
        }
        declare_parameter_if_not_declared(node, name + ".allow_unknown", true)
        p.allow_unknown = node.get_parameter(name + ".allow_unknown").value
        declare_parameter_if_not_declared(node, name + ".w_euc_cost", 1.0)
        p.w_euc_cost = node.get_parameter(name + ".w_euc_cost").value
        declare_parameter_if_not_declared(node, name + ".w_traversal_cost", 2.0)
        p.w_traversal_cost = node.get_parameter(name + ".w_traversal_cost").value
        p.w_heuristic_cost = if p.w_euc_cost < 1.0 { p.w_euc_cost } else { 1.0 }
        declare_parameter_if_not_declared(node, name + ".terminal_checking_interval", 5000)
        p.terminal_checking_interval = node.get_parameter(name + ".terminal_checking_interval").value
        declare_parameter_if_not_declared(node, name + ".use_final_approach_orientation", false)
        self.use_final_approach_orientation = node.get_parameter(name + ".use_final_approach_orientation").value
    }

    pub fn cleanup(self) -> void {
        self.logger.info(f"CleaningUp plugin {self.name} of type nav2_theta_star_planner")
        self.planner = null
    }

    pub fn activate(self) -> void {
        self.logger.info(f"Activating plugin {self.name} of type nav2_theta_star_planner")
        self.dyn_params_handler = self.node.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
    }

    pub fn deactivate(self) -> void {
        self.logger.info(f"Deactivating plugin {self.name} of type nav2_theta_star_planner")
        if self.dyn_params_handler is not null {
            self.node.remove_on_set_parameters_callback(self.dyn_params_handler)
        }
        self.dyn_params_handler = null
    }

    pub fn create_plan(
        self,
        start: PoseStamped,
        goal: PoseStamped,
        cancel_checker: any = null
    ) -> Path {
        let p = self._p()
        let c = p.costmap
        let ms = c.world_to_map(start.pose.position.x, start.pose.position.y)
        if ms is null {
            throw StartOutsideMapBounds(
                f"Start Coordinates of({_fmt6(start.pose.position.x)}, {_fmt6(start.pose.position.y)}) was outside bounds"
            )
        }
        let mg = c.world_to_map(goal.pose.position.x, goal.pose.position.y)
        if mg is null {
            throw GoalOutsideMapBounds(
                f"Goal Coordinates of({_fmt6(goal.pose.position.x)}, {_fmt6(goal.pose.position.y)}) was outside bounds"
            )
        }
        let (sx, sy) = ms ?? (0, 0)
        let (gx, gy) = mg ?? (0, 0)
        if c.get_cost(gx, gy) == LETHAL_OBSTACLE {
            throw GoalOccupied(
                f"Goal Coordinates of({_fmt6(goal.pose.position.x)}, {_fmt6(goal.pose.position.y)}) was in lethal cost"
            )
        }
        let path = Path()
        if sx == gx and sy == gy {
            path.header.stamp = self.clock.now().to_msg()
            path.header.frame_id = self.global_frame
            let ps = PoseStamped()
            ps.header = path.header
            ps.pose = Pose(position: start.pose.position, orientation: start.pose.orientation)
            if not _same_orientation(start.pose.orientation, goal.pose.orientation) and
                not self.use_final_approach_orientation {
                ps.pose.orientation = goal.pose.orientation
            }
            path.poses.push(ps)
            return path
        }
        p.clear_start()
        p.set_start_and_goal(sx, sy, gx, gy)
        self.get_plan(path, cancel_checker)
        let n = path.poses.len()
        if n > 0 { path.poses[n - 1].pose.orientation = goal.pose.orientation }
        if self.use_final_approach_orientation {
            if n == 1 {
                path.poses[n - 1].pose.orientation = start.pose.orientation
            } elif n > 1 {
                let last = path.poses[n - 1].pose.position
                let approach = path.poses[n - 2].pose.position
                path.poses[n - 1].pose.orientation = orientation_around_z_axis(
                    atan2(
                        last.y - approach.y,
                        last.x - approach.x
                    )
                )
            }
        }
        return path
    }

    pub fn get_plan(self, path: Path, cancel_checker: any) -> void {
        let p = self._p()
        if p.is_unsafe_to_plan() {
            path.poses = []
            throw PlannerException("Either of the start or goal pose are an obstacle! ")
        }
        let cells = p.generate_path(cancel_checker)
        if cells is null {
            path.poses = []
            throw NoValidPathCouldBeFound("Could not generate path between the given poses")
        }
        let raw: list[int] = cells ?? []
        path.poses = []
        self.linear_interpolation(raw, path)
        path.header.stamp = self.clock.now().to_msg()
        path.header.frame_id = self.global_frame
    }

    fn linear_interpolation(self, cells: list[int], path: Path) -> void {
        let p = self._p()
        let c = p.costmap
        let step = c.resolution
        for j in 0..cells.len() - 1 {
            let (x1, y1) = _to_world(c, cells[j] % p.nx, cells[j] // p.nx)
            let a = PoseStamped()
            a.pose.orientation.w = 1.0
            a.pose.position.x = x1
            a.pose.position.y = y1
            path.poses.push(a)
            let (x2, y2) = _to_world(c, cells[j + 1] % p.nx, cells[j + 1] // p.nx)
            let distance = libm_hypot(x2 - x1, y2 - y1)
            let loops = int(distance / step)
            let sin_alpha = if distance == 0.0 { 0.0 } else { (y2 - y1) / distance }
            let cos_alpha = if distance == 0.0 { 0.0 } else { (x2 - x1) / distance }
            for k in 1..loops {
                let b = PoseStamped()
                b.pose.orientation.w = 1.0
                b.pose.position.x = fma(float(k) * step, cos_alpha, x1)
                b.pose.position.y = fma(float(k) * step, sin_alpha, y1)
                path.poses.push(b)
            }
        }
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        let p = self._p()
        for q in parameters {
            let n: str = q.name
            if q.type_ == ParameterType.INTEGER {
                if n == self.name + ".how_many_corners" {
                    p.how_many_corners = q.value
                } elif n == self.name + ".terminal_checking_interval" {
                    p.terminal_checking_interval = q.value
                }
            } elif q.type_ == ParameterType.DOUBLE {
                if n == self.name + ".w_euc_cost" {
                    p.w_euc_cost = q.value
                } elif n == self.name + ".w_traversal_cost" {
                    p.w_traversal_cost = q.value
                }
            } elif q.type_ == ParameterType.BOOL {
                if n == self.name + ".use_final_approach_orientation" {
                    self.use_final_approach_orientation = q.value
                } elif n == self.name + ".allow_unknown" {
                    p.allow_unknown = q.value
                }
            }
        }
        return SetParametersResult(successful: true)
    }
}
