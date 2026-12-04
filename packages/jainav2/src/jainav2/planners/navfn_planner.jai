#: nav2_navfn_planner::NavfnPlanner: the "GridBased" global planner plugin around NavFn (tolerance search, goal
#: approach smoothing, final approach orientation, dynamic parameters).
from std.math import floor, atan2
from jairos import SetParametersResult, ParameterType
from jairos.msg.nav_msgs import Path
from jairos.msg.geometry_msgs import PoseStamped, Pose, Point
from ..core import StartOutsideMapBounds, GoalOutsideMapBounds, GoalOccupied, NoValidPathCouldBeFound
from ..util.lifecycle_node import declare_parameter_if_not_declared
from ..util.geometry import orientation_around_z_axis, squared_distance
from ..util.fmath import fma
from ..costmap.costmap_2d import LETHAL_OBSTACLE, FREE_SPACE
from .navfn import NavFn, POT_HIGH

const DBL_MAX: float = 1.7976931348623157e308

fn _round_away(x: float) -> int {
    return if x >= 0.0 { int(floor(x + 0.5)) } else { -int(floor(-x + 0.5)) }
}

fn _same_orientation(a: any, b: any) -> bool {
    return a.x == b.x and a.y == b.y and a.z == b.z and a.w == b.w
}

fn _fmt6(x: float) -> str { return f"{x:.6f}" }

pub class NavfnPlanner {
    pub var node: any
    pub var name: str
    pub var tf: any
    pub var costmap: any
    pub var global_frame: str
    pub var logger: any
    pub var clock: any
    pub var tolerance: float
    pub var use_astar: bool
    pub var allow_unknown: bool
    pub var use_final_approach_orientation: bool
    pub var planner: NavFn?
    pub var dyn_params_handler: any

    pub fn init(self) {
        self.node = null
        self.name = ""
        self.tf = null
        self.costmap = null
        self.global_frame = ""
        self.logger = null
        self.clock = null
        self.tolerance = 0.5
        self.use_astar = false
        self.allow_unknown = true
        self.use_final_approach_orientation = false
        self.planner = null
        self.dyn_params_handler = null
    }

    pub fn configure(self, node: any, name: str, tf: any, costmap_ros: any) -> void {
        self.tf = tf
        self.name = name
        self.costmap = costmap_ros.get_costmap()
        self.global_frame = costmap_ros.get_global_frame_id()
        self.node = node
        self.clock = node.get_clock()
        self.logger = node.get_logger()
        self.logger.info(f"Configuring plugin {name} of type NavfnPlanner")
        declare_parameter_if_not_declared(node, name + ".tolerance", 0.5)
        self.tolerance = node.get_parameter(name + ".tolerance").value
        declare_parameter_if_not_declared(node, name + ".use_astar", false)
        self.use_astar = node.get_parameter(name + ".use_astar").value
        declare_parameter_if_not_declared(node, name + ".allow_unknown", true)
        self.allow_unknown = node.get_parameter(name + ".allow_unknown").value
        declare_parameter_if_not_declared(node, name + ".use_final_approach_orientation", false)
        self.use_final_approach_orientation = node.get_parameter(name + ".use_final_approach_orientation").value
        self.planner = NavFn(self.costmap.size_x, self.costmap.size_y)
    }

    pub fn activate(self) -> void {
        self.logger.info(f"Activating plugin {self.name} of type NavfnPlanner")
        self.dyn_params_handler = self.node.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
    }

    pub fn deactivate(self) -> void {
        self.logger.info(f"Deactivating plugin {self.name} of type NavfnPlanner")
        if self.dyn_params_handler is not null {
            self.node.remove_on_set_parameters_callback(self.dyn_params_handler)
        }
        self.dyn_params_handler = null
    }

    pub fn cleanup(self) -> void {
        self.logger.info(f"Cleaning up plugin {self.name} of type NavfnPlanner")
        self.planner = null
    }

    fn _nf(self) -> NavFn {
        return self.planner ?? (throw RuntimeError("NavfnPlanner is not configured"))
    }

    #: Plan from `start` to `goal` (PoseStamped in the costmap frame); raises the nav2_core planner exceptions.
    pub fn create_plan(
        self,
        start: PoseStamped,
        goal: PoseStamped,
        cancel_checker: any = null
    ) -> Path {
        let c = self.costmap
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
        let (gx, gy) = mg ?? (0, 0)
        if self.tolerance == 0.0 and c.get_cost(gx, gy) == LETHAL_OBSTACLE {
            throw GoalOccupied(
                f"Goal Coordinates of({_fmt6(goal.pose.position.x)}, {_fmt6(goal.pose.position.y)}) was in lethal cost"
            )
        }
        if self.is_planner_out_of_date() { self._nf().set_nav_arr(c.size_x, c.size_y) }
        let path = Path()
        if start.pose.position.x == goal.pose.position.x and
            start.pose.position.y == goal.pose.position.y {
            path.header.stamp = self.clock.now().to_msg()
            path.header.frame_id = self.global_frame
            let p = PoseStamped()
            p.header = path.header
            p.pose = Pose(position: start.pose.position, orientation: start.pose.orientation)
            if not _same_orientation(start.pose.orientation, goal.pose.orientation) and
                not self.use_final_approach_orientation {
                p.pose.orientation = goal.pose.orientation
            }
            path.poses.push(p)
            return path
        }
        if not self.make_plan(start.pose, goal.pose, self.tolerance, path) {
            throw NoValidPathCouldBeFound(
                f"Failed to create plan with tolerance of: {_fmt6(self.tolerance)}"
            )
        }
        return path
    }

    pub fn is_planner_out_of_date(self) -> bool {
        let nf = self.planner
        if nf is null { return true }
        return self._nf().nx != self.costmap.size_x or self._nf().ny != self.costmap.size_y
    }

    pub fn make_plan(self, start: Pose, goal: Pose, tolerance: float, plan: Path) -> bool {
        let nf = self._nf()
        let c = self.costmap
        plan.poses = []
        plan.header.stamp = self.clock.now().to_msg()
        plan.header.frame_id = self.global_frame
        let (sx, sy) = self.world_to_map(start.position.x, start.position.y) ?? (0, 0)
        self.clear_robot_cell(sx, sy)
        nf.set_nav_arr(c.size_x, c.size_y)
        nf.set_costmap(c.costmap, self.allow_unknown)
        let (gx, gy) = self.world_to_map(goal.position.x, goal.position.y) ?? (0, 0)
        nf.set_start([gx, gy])
        nf.set_goal([sx, sy])
        if self.use_astar { nf.calc_nav_fn_astar() } else { nf.calc_nav_fn_dijkstra(true) }
        let resolution = c.resolution
        var best = Pose(position: goal.position, orientation: goal.orientation)
        var found = false
        if self.get_point_potential(goal.position) < POT_HIGH {
            found = true
        } else {
            var best_sdist = DBL_MAX
            let p = Pose(
                position: Point(x: 0.0, y: goal.position.y - tolerance, z: goal.position.z),
                orientation: goal.orientation
            )
            while p.position.y <= goal.position.y + tolerance {
                p.position.x = goal.position.x - tolerance
                while p.position.x <= goal.position.x + tolerance {
                    let potential = self.get_point_potential(p.position)
                    let sdist = squared_distance(p, goal)
                    if potential < POT_HIGH and sdist < best_sdist {
                        best_sdist = sdist
                        best = Pose(
                            position: Point(x: p.position.x, y: p.position.y, z: p.position.z),
                            orientation: p.orientation
                        )
                        found = true
                    }
                    p.position.x += resolution
                }
                p.position.y += resolution
            }
        }
        if found {
            if self.get_plan_from_potential(best, plan) {
                self.smooth_approach_to_goal(best, plan)
                if self.use_final_approach_orientation {
                    let n = plan.poses.len()
                    if n == 1 {
                        plan.poses[n - 1].pose.orientation = start.orientation
                    } elif n > 1 {
                        let last = plan.poses[n - 1].pose.position
                        var approach = plan.poses[n - 2].pose.position
                        if abs(last.x - approach.x) < 0.0001 and
                            abs(last.y - approach.y) < 0.0001 and
                            n > 2 {
                            approach = plan.poses[n - 3].pose.position
                        }
                        plan.poses[n - 1].pose.orientation = orientation_around_z_axis(
                            atan2(
                                last.y - approach.y,
                                last.x - approach.x
                            )
                        )
                    }
                }
            } else {
                self.logger.error(
                    "Failed to create a plan from potential when a legal potential was found. This shouldn't happen."
                )
            }
        }
        return plan.poses.len() > 0
    }

    pub fn smooth_approach_to_goal(self, goal: Pose, plan: Path) -> void {
        let n = plan.poses.len()
        if n >= 2 {
            let second = plan.poses[n - 2]
            let last = plan.poses[n - 1]
            if squared_distance(last.pose, second.pose) > squared_distance(goal, second.pose) {
                plan.poses[n - 1].pose = Pose(
                    position: goal.position,
                    orientation: goal.orientation
                )
                return
            }
            if squared_distance(last.pose, goal) < 1e-6 {
                plan.poses[n - 1].pose = Pose(
                    position: goal.position,
                    orientation: goal.orientation
                )
                return
            }
        }
        let g = PoseStamped()
        g.pose = Pose(position: goal.position, orientation: goal.orientation)
        g.header = plan.header
        plan.poses.push(g)
    }

    pub fn get_plan_from_potential(self, goal: Pose, plan: Path) -> bool {
        let nf = self._nf()
        let c = self.costmap
        plan.poses = []
        let (gx, gy) = self.world_to_map(goal.position.x, goal.position.y) ?? (0, 0)
        nf.set_start([gx, gy])
        let max_cycles = if c.size_x >= c.size_y { c.size_x * 4 } else { c.size_y * 4 }
        let len = nf.calc_path(max_cycles)
        if len == 0 { return false }
        var i = len - 1
        while i >= 0 {
            let (wx, wy) = self.map_to_world(nf.pathx[i], nf.pathy[i])
            let p = PoseStamped()
            p.header = plan.header
            p.pose.position.x = wx
            p.pose.position.y = wy
            p.pose.orientation.w = 1.0
            plan.poses.push(p)
            i -= 1
        }
        return plan.poses.len() > 0
    }

    pub fn get_point_potential(self, wp: Point) -> float {
        let m = self.world_to_map(wp.x, wp.y)
        if m is null { return DBL_MAX }
        let (mx, my) = m ?? (0, 0)
        return self._nf().potarr[my * self._nf().nx + mx]
    }

    #: Nearest cell by rounding (NavfnPlanner::worldToMap), or null outside the map.
    pub fn world_to_map(self, wx: float, wy: float) -> (int, int)? {
        let c = self.costmap
        if wx < c.origin_x or wy < c.origin_y { return null }
        let mx = _round_away((wx - c.origin_x) / c.resolution)
        let my = _round_away((wy - c.origin_y) / c.resolution)
        if mx < c.size_x and my < c.size_y { return (mx, my) }
        self.logger.error(
            f"worldToMap failed: mx,my: {mx},{my}, size_x,size_y: {c.size_x},{c.size_y}"
        )
        return null
    }

    pub fn map_to_world(self, mx: float, my: float) -> (float, float) {
        let c = self.costmap
        return (fma(mx, c.resolution, c.origin_x), fma(my, c.resolution, c.origin_y))
    }

    pub fn clear_robot_cell(self, mx: int, my: int) -> void {
        self.costmap.set_cost(mx, my, FREE_SPACE)
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        for p in parameters {
            let n: str = p.name
            if p.type_ == ParameterType.DOUBLE {
                if n == self.name + ".tolerance" { self.tolerance = p.value }
            } elif p.type_ == ParameterType.BOOL {
                if n == self.name + ".use_astar" {
                    self.use_astar = p.value
                } elif n == self.name + ".allow_unknown" {
                    self.allow_unknown = p.value
                } elif n == self.name + ".use_final_approach_orientation" {
                    self.use_final_approach_orientation = p.value
                }
            }
        }
        return SetParametersResult(successful: true)
    }
}
