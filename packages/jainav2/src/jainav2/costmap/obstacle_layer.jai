#: nav2_costmap_2d::ObstacleLayer: marks LaserScan/PointCloud2 hits as lethal and raytraces free space to them,
#: with observation persistence, footprint clearing and the three combination methods.
from std.math import ceil, INF, is_nan
from ..util.fmath import hypot
from jairos import QoS, Reliability, SetParametersResult, ParameterType
from jairos.msg.sensor_msgs import LaserScan, PointCloud2
from jairos.msg.geometry_msgs import Point
from .costmap_2d import Costmap2D, NO_INFORMATION, LETHAL_OBSTACLE, FREE_SPACE, k_raytrace_mark
from .layers import CostmapLayer, Bounds, CombinationMethod
from .footprint import transform_footprint
from .observation import Cloud, Observation, ObservationBuffer, MessageFilter, project_laser

#: Mark every in-band, in-range point lethal and grow `b` (min_x, min_y, max_x, max_y) to cover it.
@compile
fn k_mark(
    grid: list[int],
    size_x: int,
    size_y: int,
    origin_x: float,
    origin_y: float,
    res: float,
    xs: list[float],
    ys: list[float],
    zs: list[float],
    n: int,
    ox: float,
    oy: float,
    x0: int,
    y0: int,
    min_h: float,
    max_h: float,
    max_range: float,
    min_range: float,
    max_cells: int,
    min_cells: int,
    b: list[float]
) -> void {
    for i in 0..n {
        let px: float = xs[i]
        let py: float = ys[i]
        let pz: float = zs[i]
        if pz >= min_h and pz <= max_h and px >= origin_x and py >= origin_y {
            let mx: int = int((px - origin_x) / res)
            let my: int = int((py - origin_y) / res)
            if mx < size_x and my < size_y {
                let wdx: float = px - ox
                let wdy: float = py - oy
                let d2: float = wdx * wdx + wdy * wdy
                if d2 <= max_range * max_range and d2 >= min_range * min_range {
                    let dist: int = int(hypot(float(mx - x0), float(my - y0)))
                    if dist <= max_cells and dist >= min_cells {
                        grid[my * size_x + mx] = 254
                        if px < b[0] { b[0] = px }
                        if py < b[1] { b[1] = py }
                        if px > b[2] { b[2] = px }
                        if py > b[3] { b[3] = py }
                    }
                }
            }
        }
    }
}

#: ObstacleLayer::raytraceFreespace for one observation (origin already inside the map at cell (x0, y0)).
@compile
fn k_raytrace_free(
    grid: list[int],
    size_x: int,
    size_y: int,
    origin_x: float,
    origin_y: float,
    res: float,
    xs: list[float],
    ys: list[float],
    n: int,
    ox: float,
    oy: float,
    x0: int,
    y0: int,
    cell_max: int,
    cell_min: int,
    max_range: float,
    min_range: float,
    b: list[float]
) -> void {
    let map_end_x: float = origin_x + float(size_x) * res
    let map_end_y: float = origin_y + float(size_y) * res
    for i in 0..n {
        var wx: float = xs[i]
        var wy: float = ys[i]
        let a: float = wx - ox
        let bb: float = wy - oy
        if wx < origin_x {
            let t: float = (origin_x - ox) / a
            wx = origin_x
            wy = oy + bb * t
        }
        if wy < origin_y {
            let t: float = (origin_y - oy) / bb
            wx = ox + a * t
            wy = origin_y
        }
        if wx > map_end_x {
            let t: float = (map_end_x - ox) / a
            wx = map_end_x - 0.001
            wy = oy + bb * t
        }
        if wy > map_end_y {
            let t: float = (map_end_y - oy) / bb
            wx = ox + a * t
            wy = map_end_y - 0.001
        }
        if wx >= origin_x and wy >= origin_y {
            let x1: int = int((wx - origin_x) / res)
            let y1: int = int((wy - origin_y) / res)
            if x1 < size_x and y1 < size_y {
                k_raytrace_mark(grid, size_x, x0, y0, x1, y1, cell_max, cell_min, 0)
                let dx: float = wx - ox
                let dy: float = wy - oy
                let full: float = hypot(dx, dy)
                if full >= min_range {
                    var scale: float = max_range / full
                    if scale > 1.0 { scale = 1.0 }
                    let ex: float = ox + dx * scale
                    let ey: float = oy + dy * scale
                    if ex < b[0] { b[0] = ex }
                    if ey < b[1] { b[1] = ey }
                    if ex > b[2] { b[2] = ex }
                    if ey > b[3] { b[3] = ey }
                }
            }
        }
    }
}

pub fn bounds_list(b: Bounds) -> list[float] { return [b.min_x, b.min_y, b.max_x, b.max_y] }

pub fn bounds_back(b: Bounds, l: list[float]) -> void {
    b.min_x = l[0]
    b.min_y = l[1]
    b.max_x = l[2]
    b.max_y = l[3]
}

#: The sensor QoS Nav2 subscribes observation sources with (sensor data, depth 50).
pub fn observation_qos() -> QoS { return QoS(50, reliability: Reliability.BEST_EFFORT) }

pub class ObstacleLayer extends CostmapLayer {
    pub var footprint_clearing_enabled: bool
    pub var min_obstacle_height: float
    pub var max_obstacle_height: float
    pub var combination_method: CombinationMethod
    pub var rolling_window: bool
    pub var was_reset: bool
    pub var global_frame: str
    pub var observation_buffers: list[ObservationBuffer]
    pub var marking_buffers: list[ObservationBuffer]
    pub var clearing_buffers: list[ObservationBuffer]
    pub var static_marking_observations: list[Observation]
    pub var static_clearing_observations: list[Observation]
    pub var observation_subscribers: list[any]
    pub var observation_notifiers: list[MessageFilter]
    pub var source_topics: list[str]
    pub var source_types: list[str]
    pub var transformed_footprint: list[Point]
    pub var dyn_params_handler: any
    pub var subscribed: bool

    pub fn init(self) {
        super.init()
        self.footprint_clearing_enabled = true
        self.min_obstacle_height = 0.0
        self.max_obstacle_height = 2.0
        self.combination_method = CombinationMethod.Max
        self.rolling_window = false
        self.was_reset = false
        self.global_frame = ""
        self.observation_buffers = []
        self.marking_buffers = []
        self.clearing_buffers = []
        self.static_marking_observations = []
        self.static_clearing_observations = []
        self.observation_subscribers = []
        self.observation_notifiers = []
        self.source_topics = []
        self.source_types = []
        self.transformed_footprint = []
        self.dyn_params_handler = null
        self.subscribed = false
    }

    #: Declare the layer-level parameters (ObstacleLayer and VoxelLayer share them).
    pub fn declare_common(self) -> void {
        self.declare_parameter("enabled", true)
        self.declare_parameter("footprint_clearing_enabled", true)
        self.declare_parameter("min_obstacle_height", 0.0)
        self.declare_parameter("max_obstacle_height", 2.0)
        self.declare_parameter("combination_method", 1)
        self.declare_parameter("observation_sources", "")
        self.enabled = self.param("enabled")
        self.footprint_clearing_enabled = self.param("footprint_clearing_enabled")
        self.min_obstacle_height = self.param("min_obstacle_height")
        self.max_obstacle_height = self.param("max_obstacle_height")
        self.combination_method = self.combination_method_from_int(self.param("combination_method"))
    }

    pub fn on_initialize(self) -> void {
        self.declare_common()
        self.dyn_params_handler = self.node.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
        self.rolling_window = self.layered_costmap.is_rolling()
        let track: bool = self.node.get_parameter("track_unknown_space").value
        self.grid.default_value = if track { NO_INFORMATION } else { FREE_SPACE }
        self.match_size()
        self.current = true
        self.was_reset = false
        self.global_frame = self.layered_costmap.get_global_frame_id()
        self.create_sources()
    }

    #: One ObservationBuffer, filter and subscription per entry of `observation_sources`.
    pub fn create_sources(self) -> void {
        let tf_tol: float = self.node.get_parameter("transform_tolerance").value
        let topics: str = self.param("observation_sources")
        self.logger.info(f"Subscribed to Topics: {topics}")
        for source in topics.split() {
            self.declare_parameter(source + ".topic", source)
            self.declare_parameter(source + ".sensor_frame", "")
            self.declare_parameter(source + ".observation_persistence", 0.0)
            self.declare_parameter(source + ".expected_update_rate", 0.0)
            self.declare_parameter(source + ".data_type", "LaserScan")
            self.declare_parameter(source + ".min_obstacle_height", 0.0)
            self.declare_parameter(source + ".max_obstacle_height", 0.0)
            self.declare_parameter(source + ".inf_is_valid", false)
            self.declare_parameter(source + ".marking", true)
            self.declare_parameter(source + ".clearing", false)
            self.declare_parameter(source + ".obstacle_max_range", 2.5)
            self.declare_parameter(source + ".obstacle_min_range", 0.0)
            self.declare_parameter(source + ".raytrace_max_range", 3.0)
            self.declare_parameter(source + ".raytrace_min_range", 0.0)
            let topic: str = self.param(source + ".topic")
            let sensor_frame: str = self.param(source + ".sensor_frame")
            let data_type: str = self.param(source + ".data_type")
            let inf_is_valid: bool = self.param(source + ".inf_is_valid")
            if not (data_type == "PointCloud2" or data_type == "LaserScan") {
                self.logger.fatal(
                    "Only topics that use point cloud2s or laser scans are currently supported"
                )
                throw RuntimeError(
                    "Only topics that use point cloud2s or laser scans are currently supported"
                )
            }
            self.logger.info(
                f"Creating an observation buffer for source {source}, topic {topic}, frame {sensor_frame}"
            )
            let buf = ObservationBuffer(
                self.node,
                topic,
                self.param(source + ".observation_persistence"),
                self.param(source + ".expected_update_rate"),
                self.param(source + ".min_obstacle_height"),
                self.param(source + ".max_obstacle_height"),
                self.param(source + ".obstacle_max_range"),
                self.param(source + ".obstacle_min_range"),
                self.param(source + ".raytrace_max_range"),
                self.param(source + ".raytrace_min_range"),
                self.tf,
                self.global_frame,
                sensor_frame,
                tf_tol
            )
            self.observation_buffers.push(buf)
            if self.param(source + ".marking") { self.marking_buffers.push(buf) }
            if self.param(source + ".clearing") { self.clearing_buffers.push(buf) }
            let f = if data_type == "LaserScan" {
                if inf_is_valid {
                    MessageFilter(self.tf, self.global_frame, 50, |m| self.laser_scan_valid_inf_callback(m, buf))
                } else {
                    MessageFilter(self.tf, self.global_frame, 50, |m| self.laser_scan_callback(m, buf))
                }
            } else {
                if inf_is_valid {
                    self.logger.warn("obstacle_layer: inf_is_valid option is not applicable to PointCloud observations.")
                }
                MessageFilter(self.tf, self.global_frame, 50, |m| self.point_cloud2_callback(m, buf))
            }
            if sensor_frame != "" { f.set_target_frames([self.global_frame, sensor_frame]) }
            self.observation_notifiers.push(f)
            self.source_topics.push(topic)
            self.source_types.push(data_type)
            self.observation_subscribers.push(null)
        }
    }

    pub fn laser_scan_callback(self, msg: LaserScan, buffer: ObservationBuffer) -> void {
        buffer.buffer_cloud(project_laser(msg))
    }

    pub fn laser_scan_valid_inf_callback(self, raw: LaserScan, buffer: ObservationBuffer) -> void {
        let eps = __prim__.f32_round(0.0001)
        var ranges: list[float] = raw.ranges[:]
        for i in 0..ranges.len() {
            let r = ranges[i]
            if not is_nan(r) and r == INF { ranges[i] = __prim__.f32_round(raw.range_max - eps) }
        }
        let m = LaserScan(
            raw.header,
            raw.angle_min,
            raw.angle_max,
            raw.angle_increment,
            raw.time_increment,
            raw.scan_time,
            raw.range_min,
            raw.range_max,
            ranges,
            raw.intensities
        )
        buffer.buffer_cloud(project_laser(m))
    }

    pub fn point_cloud2_callback(self, msg: PointCloud2, buffer: ObservationBuffer) -> void {
        buffer.buffer_cloud(Cloud.from_msg(msg))
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        let n = self.name + "."
        for p in parameters {
            let pname: str = p.name
            if p.type_ == ParameterType.DOUBLE {
                if pname == n + "min_obstacle_height" {
                    self.min_obstacle_height = p.value
                } elif pname == n + "max_obstacle_height" {
                    self.max_obstacle_height = p.value
                }
            } elif p.type_ == ParameterType.BOOL {
                if pname == n + "enabled" and self.enabled != p.value {
                    self.enabled = p.value
                    if self.enabled { self.current = false }
                } elif pname == n + "footprint_clearing_enabled" {
                    self.footprint_clearing_enabled = p.value
                }
            } elif p.type_ == ParameterType.INTEGER {
                if pname == n + "combination_method" {
                    self.combination_method = self.combination_method_from_int(p.value)
                }
            }
        }
        return SetParametersResult(successful: true)
    }

    pub fn get_marking_observations(self, out: list[Observation]) -> bool {
        var current = true
        for b in self.marking_buffers {
            b.get_observations(out)
            current = b.is_current() and current
        }
        for o in self.static_marking_observations { out.push(o) }
        return current
    }

    pub fn get_clearing_observations(self, out: list[Observation]) -> bool {
        var current = true
        for b in self.clearing_buffers {
            b.get_observations(out)
            current = b.is_current() and current
        }
        for o in self.static_clearing_observations { out.push(o) }
        return current
    }

    pub fn add_static_observation(self, obs: Observation, marking: bool, clearing: bool) -> void {
        if marking { self.static_marking_observations.push(obs) }
        if clearing { self.static_clearing_observations.push(obs) }
    }

    pub fn clear_static_observations(self, marking: bool, clearing: bool) -> void {
        if marking { self.static_marking_observations = [] }
        if clearing { self.static_clearing_observations = [] }
    }

    pub fn flush_filters(self) -> void { for f in self.observation_notifiers { f.flush() } }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if self.rolling_window {
            self.grid.update_origin(
                robot_x - self.grid.get_size_in_meters_x() / 2.0,
                robot_y - self.grid.get_size_in_meters_y() / 2.0
            )
        }
        if not self.enabled { return }
        self.flush_filters()
        self.use_extra_bounds(b)
        var observations: list[Observation] = []
        var clearing: list[Observation] = []
        var current = true
        current = current and self.get_marking_observations(observations)
        current = current and self.get_clearing_observations(clearing)
        self.current = current
        for c in clearing { self.raytrace_freespace(c, b) }
        let g = self.grid
        for obs in observations {
            let max_cells = g.cell_distance(obs.obstacle_max_range)
            let min_cells = g.cell_distance(obs.obstacle_min_range)
            let o = g.world_to_map(obs.origin.x, obs.origin.y)
            if o is null { continue }
            let (x0, y0) = o ?? (0, 0)
            let bl = bounds_list(b)
            k_mark(
                g.costmap,
                g.size_x,
                g.size_y,
                g.origin_x,
                g.origin_y,
                g.resolution,
                obs.cloud.xs,
                obs.cloud.ys,
                obs.cloud.zs,
                obs.cloud.size(),
                obs.origin.x,
                obs.origin.y,
                x0,
                y0,
                self.min_obstacle_height,
                self.max_obstacle_height,
                obs.obstacle_max_range,
                obs.obstacle_min_range,
                max_cells,
                min_cells,
                bl
            )
            bounds_back(b, bl)
        }
        self.update_footprint(robot_x, robot_y, robot_yaw, b)
    }

    pub fn update_footprint(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if not self.footprint_clearing_enabled { return }
        self.transformed_footprint = transform_footprint(
            robot_x,
            robot_y,
            robot_yaw,
            self.get_footprint()
        )
        for p in self.transformed_footprint { self.touch(p.x, p.y, b) }
    }

    pub fn update_costs(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int
    ) -> void {
        if not self.enabled { return }
        if not self.current and self.was_reset {
            self.was_reset = false
            self.current = true
        }
        if self.footprint_clearing_enabled {
            self.grid.set_convex_polygon_cost(self.transformed_footprint, FREE_SPACE)
        }
        self.combine(self.combination_method, master, min_i, min_j, max_i, max_j)
    }

    pub fn raytrace_freespace(self, obs: Observation, b: Bounds) -> void {
        let g = self.grid
        let ox = obs.origin.x
        let oy = obs.origin.y
        let o = g.world_to_map(ox, oy)
        if o is null {
            self.logger.warn(
                f"Sensor origin at ({ox:.2f}, {oy:.2f}) is out of map bounds ({g.origin_x:.2f}, {g.origin_y:.2f}) to ({g.origin_x + g.get_size_in_meters_x():.2f}, {g.origin_y + g.get_size_in_meters_y():.2f}). The costmap cannot raytrace for it."
            )
            return
        }
        let (x0, y0) = o ?? (0, 0)
        self.touch(ox, oy, b)
        let bl = bounds_list(b)
        k_raytrace_free(
            g.costmap,
            g.size_x,
            g.size_y,
            g.origin_x,
            g.origin_y,
            g.resolution,
            obs.cloud.xs,
            obs.cloud.ys,
            obs.cloud.size(),
            ox,
            oy,
            x0,
            y0,
            g.cell_distance(obs.raytrace_max_range),
            g.cell_distance(obs.raytrace_min_range),
            obs.raytrace_max_range,
            obs.raytrace_min_range,
            bl
        )
        bounds_back(b, bl)
    }

    #: Subscribe every source (Nav2 creates them unsubscribed and subscribes on activate).
    pub fn activate(self) -> void {
        for f in self.observation_notifiers { f.clear() }
        for i in 0..self.source_topics.len() {
            if self.observation_subscribers[i] is null {
                let f = self.observation_notifiers[i]
                let t = if self.source_types[i] == "LaserScan" { LaserScan } else { PointCloud2 }
                self.observation_subscribers[i] = self.node.subscribe(
                    t,
                    self.source_topics[i],
                    |m| f.add(m),
                    qos: observation_qos()
                )
            }
        }
        self.reset_buffers_last_updated()
    }

    pub fn deactivate(self) -> void {
        for i in 0..self.observation_subscribers.len() {
            let s = self.observation_subscribers[i]
            if s is not null { self.node.destroy_subscription(s) }
            self.observation_subscribers[i] = null
        }
    }

    pub fn reset(self) -> void {
        self.grid.reset_maps()
        self.reset_buffers_last_updated()
        self.current = false
        self.was_reset = true
    }

    pub fn is_clearable(self) -> bool { return true }

    pub fn reset_buffers_last_updated(self) -> void {
        for b in self.observation_buffers { b.reset_last_updated() }
    }
}
