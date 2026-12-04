#: nav2_smac_planner::SmacPlanner2D: the GlobalPlanner plugin around the 2D A*, the optional costmap downsampler and
#: the path smoother (parameters, final approach orientation, dynamic parameters, unsmoothed_plan topic).
from std.math import atan2, floor
from std.time import monotonic_ns
from jairos import SetParametersResult, ParameterType, QoS
from jairos.msg.nav_msgs import Path
from jairos.msg.geometry_msgs import PoseStamped
from ..core import StartOutsideMapBounds, GoalOutsideMapBounds, GoalOccupied, NoValidPathCouldBeFound
from ..core import StartOccupied, PlannerTimedOut
from ..util.lifecycle_node import declare_parameter_if_not_declared
from ..util.geometry import orientation_around_z_axis
from ..util.fmath import fma
from .smac_2d import AStar2D
from .smac_smoother import SmacSmoother
from .smac_downsampler import CostmapDownsampler

fn _fmt6(x: float) -> str { return f"{x:.6f}" }

fn _f32(x: float) -> float { return __prim__.f32_round(x) }

fn _same_orientation(a: any, b: any) -> bool {
    return a.x == b.x and a.y == b.y and a.z == b.z and a.w == b.w
}

#: The smoother parameters under `<name>.smoother.*`.
pub fn get_smoother_params(node: any, name: str, holonomic: bool) -> dict[str, any] {
    let p = name + ".smoother."
    declare_parameter_if_not_declared(node, p + "tolerance", 1e-10)
    declare_parameter_if_not_declared(node, p + "max_iterations", 1000)
    declare_parameter_if_not_declared(node, p + "w_data", 0.2)
    declare_parameter_if_not_declared(node, p + "w_smooth", 0.3)
    declare_parameter_if_not_declared(node, p + "do_refinement", true)
    declare_parameter_if_not_declared(node, p + "refinement_num", 2)
    return {
        "tolerance": node.get_parameter(p + "tolerance").value,
        "max_iterations": node.get_parameter(p + "max_iterations").value,
        "w_data": node.get_parameter(p + "w_data").value,
        "w_smooth": node.get_parameter(p + "w_smooth").value,
        "do_refinement": node.get_parameter(p + "do_refinement").value,
        "refinement_num": node.get_parameter(p + "refinement_num").value,
        "holonomic": holonomic,
    }
}

#: getWorldCoords: float32 origin plus the float32 cell coordinate times the resolution, fused.
fn _world(c: any, mx: float, my: float) -> (float, float) {
    return (fma(mx, c.resolution, _f32(c.origin_x)), fma(my, c.resolution, _f32(c.origin_y)))
}

pub class SmacPlanner2D {
    pub var node: any
    pub var name: str
    pub var global_frame: str
    pub var logger: any
    pub var clock: any
    pub var costmap: any
    pub var a_star: AStar2D?
    pub var smoother: SmacSmoother?
    pub var downsampler: CostmapDownsampler?
    pub var raw_plan_publisher: any
    pub var dyn_params_handler: any
    pub var tolerance: float
    pub var downsample_costmap: bool
    pub var downsampling_factor: int
    pub var cost_penalty: float
    pub var allow_unknown: bool
    pub var max_iterations: int
    pub var max_on_approach_iterations: int
    pub var terminal_checking_interval: int
    pub var max_planning_time: float
    pub var use_final_approach_orientation: bool

    pub fn init(self) {
        self.node = null
        self.name = ""
        self.global_frame = ""
        self.logger = null
        self.clock = null
        self.costmap = null
        self.a_star = null
        self.smoother = null
        self.downsampler = null
        self.raw_plan_publisher = null
        self.dyn_params_handler = null
        self.tolerance = 0.125
        self.downsample_costmap = false
        self.downsampling_factor = 1
        self.cost_penalty = 1.0
        self.allow_unknown = true
        self.max_iterations = 1000000
        self.max_on_approach_iterations = 1000
        self.terminal_checking_interval = 5000
        self.max_planning_time = 2.0
        self.use_final_approach_orientation = false
    }

    fn _a(self) -> AStar2D {
        return self.a_star ?? (throw RuntimeError("SmacPlanner2D is not configured"))
    }

    fn _new_a_star(self) -> AStar2D {
        let a = AStar2D(self.cost_penalty)
        a.initialize(
            self.allow_unknown,
            self.max_iterations,
            self.max_on_approach_iterations,
            self.terminal_checking_interval,
            self.max_planning_time
        )
        return a
    }

    pub fn configure(self, node: any, name: str, tf: any, costmap_ros: any) -> void {
        self.node = node
        self.logger = node.get_logger()
        self.clock = node.get_clock()
        self.costmap = costmap_ros.get_costmap()
        self.name = name
        self.global_frame = costmap_ros.get_global_frame_id()
        self.logger.info(f"Configuring {name} of type SmacPlanner2D")
        declare_parameter_if_not_declared(node, name + ".tolerance", 0.125)
        self.tolerance = _f32(node.get_parameter(name + ".tolerance").value)
        declare_parameter_if_not_declared(node, name + ".downsample_costmap", false)
        self.downsample_costmap = node.get_parameter(name + ".downsample_costmap").value
        declare_parameter_if_not_declared(node, name + ".downsampling_factor", 1)
        self.downsampling_factor = node.get_parameter(name + ".downsampling_factor").value
        declare_parameter_if_not_declared(node, name + ".cost_travel_multiplier", 1.0)
        self.cost_penalty = _f32(node.get_parameter(name + ".cost_travel_multiplier").value)
        declare_parameter_if_not_declared(node, name + ".allow_unknown", true)
        self.allow_unknown = node.get_parameter(name + ".allow_unknown").value
        declare_parameter_if_not_declared(node, name + ".max_iterations", 1000000)
        self.max_iterations = node.get_parameter(name + ".max_iterations").value
        declare_parameter_if_not_declared(node, name + ".max_on_approach_iterations", 1000)
        self.max_on_approach_iterations = node.get_parameter(name + ".max_on_approach_iterations").value
        declare_parameter_if_not_declared(node, name + ".terminal_checking_interval", 5000)
        self.terminal_checking_interval = node.get_parameter(name + ".terminal_checking_interval").value
        declare_parameter_if_not_declared(node, name + ".use_final_approach_orientation", false)
        self.use_final_approach_orientation = node.get_parameter(name + ".use_final_approach_orientation").value
        declare_parameter_if_not_declared(node, name + ".max_planning_time", 2.0)
        self.max_planning_time = node.get_parameter(name + ".max_planning_time").value
        if self.max_on_approach_iterations <= 0 {
            self.logger.info(
                "On approach iteration selected as <= 0, disabling tolerance and on approach iterations."
            )
            self.max_on_approach_iterations = 2147483647
        }
        if self.max_iterations <= 0 {
            self.logger.info("maximum iteration selected as <= 0, disabling maximum iterations.")
            self.max_iterations = 2147483647
        }
        self.a_star = self._new_a_star()
        let sm = SmacSmoother(get_smoother_params(node, name, true))
        sm.initialize(1e-50)
        self.smoother = sm
        if self.downsample_costmap and self.downsampling_factor > 1 {
            let d = CostmapDownsampler()
            d.on_configure(
                node,
                self.global_frame,
                "downsampled_costmap",
                self.costmap,
                self.downsampling_factor
            )
            self.downsampler = d
        }
        self.raw_plan_publisher = node.create_lifecycle_publisher(
            Path,
            "unsmoothed_plan",
            qos: QoS(1)
        )
        self.logger.info(
            f"Configured plugin {name} of type SmacPlanner2D with tolerance {self.tolerance:.2f}, maximum iterations {self.max_iterations}, max on approach iterations {self.max_on_approach_iterations}, and {if self.allow_unknown { "allowing unknown traversal" } else { "not allowing unknown traversal" }}."
        )
    }

    pub fn activate(self) -> void {
        self.logger.info(f"Activating plugin {self.name} of type SmacPlanner2D")
        self.raw_plan_publisher.on_activate()
        let d = self.downsampler
        if d is not null { (d ?? (throw RuntimeError("downsampler"))).on_activate() }
        self.dyn_params_handler = self.node.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
    }

    pub fn deactivate(self) -> void {
        self.logger.info(f"Deactivating plugin {self.name} of type SmacPlanner2D")
        self.raw_plan_publisher.on_deactivate()
        let d = self.downsampler
        if d is not null { (d ?? (throw RuntimeError("downsampler"))).on_deactivate() }
        if self.dyn_params_handler is not null {
            self.node.remove_on_set_parameters_callback(self.dyn_params_handler)
        }
        self.dyn_params_handler = null
    }

    pub fn cleanup(self) -> void {
        self.logger.info(f"Cleaning up plugin {self.name} of type SmacPlanner2D")
        self.a_star = null
        self.smoother = null
        let d = self.downsampler
        if d is not null { (d ?? (throw RuntimeError("downsampler"))).on_cleanup() }
        self.downsampler = null
        if self.raw_plan_publisher is not null {
            self.node.destroy_publisher(self.raw_plan_publisher)
        }
        self.raw_plan_publisher = null
    }

    pub fn create_plan(
        self,
        start: PoseStamped,
        goal: PoseStamped,
        cancel_checker: any = null
    ) -> Path {
        let t0 = monotonic_ns()
        let a = self._a()
        var cm = self.costmap
        let d = self.downsampler
        if d is not null {
            cm = (d ?? (throw RuntimeError("downsampler"))).downsample(self.downsampling_factor)
        }
        a.set_costmap(cm)
        let ms = cm.world_to_map_continuous(start.pose.position.x, start.pose.position.y)
        if ms is null {
            throw StartOutsideMapBounds(
                f"Start Coordinates of({_fmt6(start.pose.position.x)}, {_fmt6(start.pose.position.y)}) was outside bounds"
            )
        }
        let (mxs, mys) = ms ?? (0.0, 0.0)
        a.set_start(mxs, mys)
        let mg = cm.world_to_map_continuous(goal.pose.position.x, goal.pose.position.y)
        if mg is null {
            throw GoalOutsideMapBounds(
                f"Goal Coordinates of({_fmt6(goal.pose.position.x)}, {_fmt6(goal.pose.position.y)}) was outside bounds"
            )
        }
        let (mxg, myg) = mg ?? (0.0, 0.0)
        a.set_goal(mxg, myg)
        let plan = Path()
        plan.header.stamp = self.clock.now().to_msg()
        plan.header.frame_id = self.global_frame
        if floor(mxs) == floor(mxg) and floor(mys) == floor(myg) {
            let ps = PoseStamped()
            ps.header = plan.header
            ps.pose.position = start.pose.position
            ps.pose.orientation = start.pose.orientation
            if not _same_orientation(start.pose.orientation, goal.pose.orientation) and
                not self.use_final_approach_orientation {
                ps.pose.orientation = goal.pose.orientation
            }
            plan.poses.push(ps)
            self._publish_raw(plan)
            return plan
        }
        let cells = a.create_path(
            self.tolerance / _f32(cm.resolution),
            cancel_checker,
            || {throw GoalOccupied("Goal was in lethal cost")}
        )
        if cells is null {
            if a.iterations == 1 { throw StartOccupied("Start occupied") }
            if a.iterations < a.max_iterations {
                throw NoValidPathCouldBeFound("no valid path found")
            }
            throw PlannerTimedOut("exceeded maximum iterations")
        }
        let path: list[int] = cells ?? []
        var i = path.len() - 1
        while i >= 0 {
            let ps = PoseStamped()
            ps.header = plan.header
            ps.pose.orientation.w = 1.0
            let (wx, wy) = _world(cm, float(path[i] % a.nx), float(path[i] // a.nx))
            ps.pose.position.x = wx
            ps.pose.position.y = wy
            plan.poses.push(ps)
            i -= 1
        }
        self._publish_raw(plan)
        let remaining = self.max_planning_time - float(monotonic_ns() - t0) / 1e9
        let sm = self.smoother ?? (throw RuntimeError("smoother"))
        sm.smooth(plan, cm, remaining)
        let n = plan.poses.len()
        if self.use_final_approach_orientation {
            if n == 1 {
                plan.poses[n - 1].pose.orientation = start.pose.orientation
            } elif n > 1 {
                let last = plan.poses[n - 1].pose.position
                let approach = plan.poses[n - 2].pose.position
                plan.poses[n - 1].pose.orientation = orientation_around_z_axis(
                    atan2(
                        last.y - approach.y,
                        last.x - approach.x
                    )
                )
            }
        } elif n > 0 {
            plan.poses[n - 1].pose.orientation = goal.pose.orientation
        }
        return plan
    }

    fn _publish_raw(self, plan: Path) -> void {
        if self.raw_plan_publisher.is_activated() and
            self.raw_plan_publisher.get_subscription_count() > 0 {
            self.raw_plan_publisher.publish(plan)
        }
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        var reinit_a_star = false
        var reinit_downsampler = false
        for p in parameters {
            let n: str = p.name
            if p.type_ == ParameterType.DOUBLE {
                if n == self.name + ".tolerance" {
                    self.tolerance = _f32(p.value)
                } elif n == self.name + ".cost_travel_multiplier" {
                    reinit_a_star = true
                    self.cost_penalty = _f32(p.value)
                } elif n == self.name + ".max_planning_time" {
                    reinit_a_star = true
                    self.max_planning_time = p.value
                }
            } elif p.type_ == ParameterType.BOOL {
                if n == self.name + ".downsample_costmap" {
                    reinit_downsampler = true
                    self.downsample_costmap = p.value
                } elif n == self.name + ".allow_unknown" {
                    reinit_a_star = true
                    self.allow_unknown = p.value
                } elif n == self.name + ".use_final_approach_orientation" {
                    self.use_final_approach_orientation = p.value
                }
            } elif p.type_ == ParameterType.INTEGER {
                if n == self.name + ".downsampling_factor" {
                    reinit_downsampler = true
                    self.downsampling_factor = p.value
                } elif n == self.name + ".max_iterations" {
                    reinit_a_star = true
                    self.max_iterations = p.value
                    if self.max_iterations <= 0 {
                        self.logger.info(
                            "maximum iteration selected as <= 0, disabling maximum iterations."
                        )
                        self.max_iterations = 2147483647
                    }
                } elif n == self.name + ".max_on_approach_iterations" {
                    reinit_a_star = true
                    self.max_on_approach_iterations = p.value
                    if self.max_on_approach_iterations <= 0 {
                        self.logger.info(
                            "On approach iteration selected as <= 0, disabling tolerance and on approach iterations."
                        )
                        self.max_on_approach_iterations = 2147483647
                    }
                } elif n == self.name + ".terminal_checking_interval" {
                    reinit_a_star = true
                    self.terminal_checking_interval = p.value
                }
            }
        }
        if reinit_a_star { self.a_star = self._new_a_star() }
        if reinit_downsampler and self.downsample_costmap and self.downsampling_factor > 1 {
            let d = CostmapDownsampler()
            d.on_configure(
                self.node,
                self.global_frame,
                "downsampled_costmap",
                self.costmap,
                self.downsampling_factor
            )
            self.downsampler = d
        }
        return SetParametersResult(successful: true)
    }
}
