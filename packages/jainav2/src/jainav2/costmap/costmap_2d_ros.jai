#: nav2_costmap_2d::Costmap2DROS: the costmap lifecycle node (parameters, plugin layers and filters, footprint,
#: periodic update and publish, clear and get_cost services) plus Costmap2DPublisher and ClearCostmapService.
#: The update loop is a wall timer at update_frequency instead of a thread.
from std.math import atan2
from std.time import monotonic_ns
from jairos import QoS, Context, NodeOptions, TransitionCallbackReturn, LifecycleState, SetParametersResult, ParameterType
from jairos.tf2 import BufferCore
from jairos.tf2.ros import TransformListener
from jairos.msg.nav_msgs import OccupancyGrid
from jairos.msg.geometry_msgs import Point, Polygon, PolygonStamped, PoseStamped, Pose, Quaternion
from jainav2.msg.nav2_msgs import Costmap as CostmapMsg, CostmapUpdate, GetCostmap, GetCost
from jainav2.msg.nav2_msgs import ClearCostmapExceptRegion, ClearCostmapAroundRobot, ClearCostmapAroundPose, ClearEntireCostmap
from jainav2.msg.map_msgs import OccupancyGridUpdate
from ..util.lifecycle_node import Nav2LifecycleNode, declare_parameter_if_not_declared
from ..util.robot_utils import get_current_pose, transform_pose_in_target_frame, yaw_of
from .costmap_2d import Costmap2D
from .layers import LayeredCostmap, CostmapLayer
from .footprint import make_footprint_from_radius, make_footprint_from_string, pad_footprint, transform_footprint
from .footprint import to_point_vector, to_polygon
from .collision import FootprintCollisionChecker
from .registry import create_layer

let SUCCESS = TransitionCallbackReturn.SUCCESS

#: OccupancyGrid values for costs 0..255 (0 free, 253 -> 99, 254 -> 100, 255 -> -1, the rest scaled to 1..98).
pub let COST_TRANSLATION_TABLE: list[int] = _table()

fn _table() -> list[int] {
    var t: list[int] = __prim__.list_filled(256, 0)
    t[253] = 99
    t[254] = 100
    t[255] = -1
    for i in 1..253 { t[i] = 1 + 97 * (i - 1) // 251 }
    return t
}

@compile
fn k_translate(src: list[int], dst: list[int], table: list[int], n: int) -> void {
    for i in 0..n { dst[i] = table[src[i]] }
}

pub class Costmap2DPublisher {
    pub var node: any
    pub var costmap: Costmap2D
    pub var layer: any
    pub var global_frame: str
    pub var topic_name: str
    pub var always_send_full_costmap: bool
    pub var map_vis_z: float
    pub var costmap_pub: any
    pub var costmap_raw_pub: any
    pub var costmap_update_pub: any
    pub var costmap_raw_update_pub: any
    pub var costmap_service: any
    pub var x0: int
    pub var xn: int
    pub var y0: int
    pub var yn: int
    pub var saved_origin_x: float
    pub var saved_origin_y: float
    pub var grid_resolution: float
    pub var grid_width: int
    pub var grid_height: int
    pub var published_once: bool

    #: Publish `costmap` (a Costmap2D, or a CostmapLayer whose grid is published) on `topic_name` and friends.
    pub fn init(
        self,
        node: any,
        costmap: any,
        global_frame: str,
        topic_name: str,
        always_send_full_costmap: bool,
        map_vis_z: float
    ) {
        self.node = node
        self.layer = if costmap is CostmapLayer { costmap } else { null }
        self.costmap = if costmap is CostmapLayer { costmap.grid } else { costmap }
        self.global_frame = global_frame
        self.topic_name = topic_name
        self.always_send_full_costmap = always_send_full_costmap
        self.map_vis_z = map_vis_z
        let q = QoS.latched(1)
        self.costmap_pub = node.create_lifecycle_publisher(OccupancyGrid, topic_name, qos: q)
        self.costmap_raw_pub = node.create_lifecycle_publisher(
            CostmapMsg,
            topic_name + "_raw",
            qos: q
        )
        self.costmap_update_pub = node.create_lifecycle_publisher(
            OccupancyGridUpdate,
            topic_name + "_updates",
            qos: q
        )
        self.costmap_raw_update_pub = node.create_lifecycle_publisher(
            CostmapUpdate,
            topic_name + "_raw_updates",
            qos: q
        )
        self.costmap_service = node.service(
            GetCostmap,
            "get_" + topic_name,
            |req, rsp| self.costmap_service_callback(req, rsp)
        )
        self.xn = 0
        self.yn = 0
        self.x0 = self.cm().size_x
        self.y0 = self.cm().size_y
        self.saved_origin_x = 0.0
        self.saved_origin_y = 0.0
        self.grid_resolution = 0.0
        self.grid_width = 0
        self.grid_height = 0
        self.published_once = false
    }

    pub fn cm(self) -> Costmap2D {
        return if self.layer is not null { self.layer.grid } else { self.costmap }
    }

    pub fn update_bounds(self, x0: int, xn: int, y0: int, yn: int) -> void {
        self.x0 = min(x0, self.x0)
        self.xn = max(xn, self.xn)
        self.y0 = min(y0, self.y0)
        self.yn = max(yn, self.yn)
    }

    pub fn update_grid_params(self) -> void {
        let c = self.cm()
        self.saved_origin_x = c.origin_x
        self.saved_origin_y = c.origin_y
        self.grid_resolution = __prim__.f32_round(c.resolution)
        self.grid_width = c.size_x
        self.grid_height = c.size_y
    }

    pub fn prepare_grid(self) -> OccupancyGrid {
        let c = self.cm()
        let g = OccupancyGrid()
        g.header.frame_id = self.global_frame
        g.header.stamp = self.node.now().to_msg()
        g.info.resolution = self.grid_resolution
        g.info.width = self.grid_width
        g.info.height = self.grid_height
        let (wx, wy) = c.map_to_world(0, 0)
        g.info.origin.position.x = wx - self.grid_resolution / 2.0
        g.info.origin.position.y = wy - self.grid_resolution / 2.0
        g.info.origin.position.z = self.map_vis_z
        g.info.origin.orientation.w = 1.0
        var data: list[int] = __prim__.list_filled(g.info.width * g.info.height, 0)
        k_translate(c.costmap, data, COST_TRANSLATION_TABLE, data.len())
        g.data = data
        return g
    }

    pub fn prepare_costmap(self) -> CostmapMsg {
        let c = self.cm()
        let m = CostmapMsg()
        m.header.frame_id = self.global_frame
        m.header.stamp = self.node.now().to_msg()
        m.metadata.layer = "master"
        m.metadata.resolution = __prim__.f32_round(c.resolution)
        m.metadata.size_x = c.size_x
        m.metadata.size_y = c.size_y
        let (wx, wy) = c.map_to_world(0, 0)
        m.metadata.origin.position.x = wx - c.resolution / 2.0
        m.metadata.origin.position.y = wy - c.resolution / 2.0
        m.metadata.origin.orientation.w = 1.0
        m.data = __prim__.bytes_new(c.costmap)
        return m
    }

    pub fn create_grid_update_msg(self) -> OccupancyGridUpdate {
        let c = self.cm()
        let u = OccupancyGridUpdate()
        u.header.stamp = self.node.now().to_msg()
        u.header.frame_id = self.global_frame
        u.x = self.x0
        u.y = self.y0
        u.width = self.xn - self.x0
        u.height = self.yn - self.y0
        var d: list[int] = []
        for y in self.y0..self.yn {
            for x in self.x0..self.xn { d.push(COST_TRANSLATION_TABLE[c.get_cost(x, y)]) }
        }
        u.data = d
        return u
    }

    pub fn create_costmap_update_msg(self) -> CostmapUpdate {
        let c = self.cm()
        let u = CostmapUpdate()
        u.header.stamp = self.node.now().to_msg()
        u.header.frame_id = self.global_frame
        u.x = self.x0
        u.y = self.y0
        u.size_x = self.xn - self.x0
        u.size_y = self.yn - self.y0
        var d: list[int] = []
        for y in self.y0..self.yn {
            for x in self.x0..self.xn { d.push(c.get_cost(x, y)) }
        }
        u.data = __prim__.bytes_new(d)
        return u
    }

    pub fn publish_costmap(self) -> void {
        if self.layer is not null and not self.layer.is_enabled() { return }
        let c = self.cm()
        let resolution = __prim__.f32_round(c.resolution)
        if self.always_send_full_costmap or
            self.grid_resolution != resolution or
            self.grid_width != c.size_x or
            self.grid_height != c.size_y or
            self.saved_origin_x != c.origin_x or
            self.saved_origin_y != c.origin_y or
            not self.published_once {
            self.update_grid_params()
            if self.costmap_pub.get_subscription_count() > 0 or not self.published_once {
                self.costmap_pub.publish(self.prepare_grid())
            }
            if self.costmap_raw_pub.get_subscription_count() > 0 or not self.published_once {
                self.costmap_raw_pub.publish(self.prepare_costmap())
            }
            self.published_once = true
        } elif self.x0 < self.xn {
            if self.costmap_update_pub.get_subscription_count() > 0 {
                self.costmap_update_pub.publish(self.create_grid_update_msg())
            }
            if self.costmap_raw_update_pub.get_subscription_count() > 0 {
                self.costmap_raw_update_pub.publish(self.create_costmap_update_msg())
            }
        }
        self.xn = 0
        self.yn = 0
        self.x0 = c.size_x
        self.y0 = c.size_y
    }

    pub fn costmap_service_callback(self, req: any, rsp: any) -> any {
        let c = self.cm()
        let now = self.node.now().to_msg()
        rsp.map.header.stamp = now
        rsp.map.header.frame_id = self.global_frame
        rsp.map.metadata.size_x = c.size_x
        rsp.map.metadata.size_y = c.size_y
        rsp.map.metadata.resolution = __prim__.f32_round(c.resolution)
        rsp.map.metadata.layer = "master"
        rsp.map.metadata.map_load_time = now
        rsp.map.metadata.update_time = now
        rsp.map.metadata.origin.position.x = c.origin_x
        rsp.map.metadata.origin.position.y = c.origin_y
        rsp.map.metadata.origin.orientation = Quaternion(x: 0.0, y: 0.0, z: 0.0, w: 1.0)
        rsp.map.data = __prim__.bytes_new(c.costmap)
        return rsp
    }

    pub fn activate(self) -> void { }

    pub fn destroy(self) -> void {
        for p in [
            self.costmap_pub,
            self.costmap_raw_pub,
            self.costmap_update_pub,
            self.costmap_raw_update_pub,
        ] {
            self.node.destroy_publisher(p)
        }
        self.node.destroy_service(self.costmap_service)
    }
}

pub class ClearCostmapService {
    pub var costmap: any
    pub var services: list[any]
    pub var reset_value: int

    pub fn init(self, node: any, costmap: any) {
        self.costmap = costmap
        self.reset_value = costmap.get_costmap().default_value
        let n: str = costmap.get_name()
        self.services = [
            node.service(
                ClearCostmapExceptRegion,
                "clear_except_" + n,
                |req, rsp| self.clear_except(req, rsp)
            ),
            node.service(
                ClearCostmapAroundRobot,
                "clear_around_" + n,
                |req, rsp| self.clear_around(req, rsp)
            ),
            node.service(
                ClearCostmapAroundPose,
                "clear_around_pose_" + n,
                |req, rsp| self.clear_around_pose_cb(req, rsp)
            ),
            node.service(
                ClearEntireCostmap,
                "clear_entirely_" + n,
                |req, rsp| self.clear_entire(req, rsp)
            ),
        ]
    }

    pub fn clear_except(self, req: any, rsp: any) -> any {
        self.costmap.get_logger().info(
            "Received request to clear except a region the " + self.costmap.get_name()
        )
        self.clear_region(req.reset_distance, true)
        return rsp
    }

    pub fn clear_around(self, req: any, rsp: any) -> any {
        self.clear_region(req.reset_distance, false)
        return rsp
    }

    pub fn clear_around_pose_cb(self, req: any, rsp: any) -> any {
        self.costmap.get_logger().info(
            "Received request to clear around pose for " + self.costmap.get_name()
        )
        self.clear_around_pose(req.pose, req.reset_distance)
        return rsp
    }

    pub fn clear_entire(self, req: any, rsp: any) -> any {
        self.costmap.get_logger().info(
            "Received request to clear entirely the " + self.costmap.get_name()
        )
        self.clear_entirely()
        return rsp
    }

    pub fn clear_around_pose(self, pose: PoseStamped, reset_distance: float) -> void {
        var gp = pose
        if pose.header.frame_id != self.costmap.get_global_frame_id() {
            let t = transform_pose_in_target_frame(
                pose,
                self.costmap.tf_buffer,
                self.costmap.get_global_frame_id(),
                0.0
            )
            if t is null {
                self.costmap.get_logger().error(
                    "Cannot clear map around pose because pose cannot be transformed to costmap frame"
                )
                return
            }
            gp = t ?? pose
        }
        for layer in self.costmap.layered_costmap.plugins {
            if layer.is_clearable() {
                self.clear_layer_region(
                    layer,
                    gp.pose.position.x,
                    gp.pose.position.y,
                    reset_distance,
                    false
                )
            }
        }
    }

    pub fn clear_region(self, reset_distance: float, invert: bool) -> void {
        let p = self.costmap.get_robot_pose()
        if p is null {
            self.costmap.get_logger().error(
                "Cannot clear map because robot pose cannot be retrieved."
            )
            return
        }
        let pose: PoseStamped = p ?? PoseStamped()
        for layer in self.costmap.layered_costmap.plugins {
            if layer.is_clearable() {
                self.clear_layer_region(
                    layer,
                    pose.pose.position.x,
                    pose.pose.position.y,
                    reset_distance,
                    invert
                )
            }
        }
    }

    pub fn clear_layer_region(
        self,
        layer: any,
        px: float,
        py: float,
        reset_distance: float,
        invert: bool
    ) -> void {
        let g: Costmap2D = layer.grid
        let sx = px - reset_distance / 2.0
        let sy = py - reset_distance / 2.0
        let ex = sx + reset_distance
        let ey = sy + reset_distance
        let (start_x, start_y) = g.world_to_map_enforce_bounds(sx, sy)
        let (end_x, end_y) = g.world_to_map_enforce_bounds(ex, ey)
        layer.clear_area(start_x, start_y, end_x, end_y, invert)
        layer.add_extra_bounds(
            g.origin_x,
            g.origin_y,
            g.origin_x + g.get_size_in_meters_x(),
            g.origin_y + g.get_size_in_meters_y()
        )
    }

    pub fn clear_entirely(self) -> void { self.costmap.reset_layers() }

    pub fn destroy(self, node: any) -> void { for s in self.services { node.destroy_service(s) } }
}

pub let DEFAULT_PLUGINS: list[str] = ["static_layer", "obstacle_layer", "inflation_layer"]
pub let DEFAULT_TYPES: list[str] = [
    "nav2_costmap_2d::StaticLayer",
    "nav2_costmap_2d::ObstacleLayer",
    "nav2_costmap_2d::InflationLayer",
]

pub class Costmap2DROS extends Nav2LifecycleNode {
    pub var costmap_name: str
    pub var parent_namespace: str
    pub var layered_costmap: LayeredCostmap?
    pub var tf_buffer: any
    pub var tf_listener: any
    pub var own_tf: bool
    pub var plugin_names: list[str]
    pub var plugin_types: list[str]
    pub var filter_names: list[str]
    pub var filter_types: list[str]
    pub var always_send_full_costmap: bool
    pub var map_vis_z: float
    pub var footprint_str: str
    pub var footprint_padding: float
    pub var global_frame: str
    pub var map_height_meters: int
    pub var map_width_meters: int
    pub var origin_x: float
    pub var origin_y: float
    pub var map_publish_frequency: float
    pub var resolution: float
    pub var robot_base_frame: str
    pub var robot_radius: float
    pub var rolling_window: bool
    pub var track_unknown_space: bool
    pub var transform_tolerance: float
    pub var initial_transform_timeout: float
    pub var map_update_frequency: float
    pub var use_radius: bool
    pub var publish_cycle: float
    pub var unpadded_footprint: list[Point]
    pub var padded_footprint: list[Point]
    pub var footprint_sub: any
    pub var footprint_pub: any
    pub var costmap_publisher: Costmap2DPublisher?
    pub var layer_publishers: list[Costmap2DPublisher]
    pub var get_cost_service: any
    pub var clear_costmap_service: ClearCostmapService?
    pub var update_timer: any
    pub var last_publish_ns: int
    pub var stopped: bool
    pub var stop_updates: bool
    pub var initialized: bool
    pub var dyn_params_handler: any
    pub var update_times_ns: list[int]

    #: A costmap node named `name` under `parent_namespace` (Nav2's `Costmap2DROS(name, parent_namespace, local_namespace)`).
    #: `tf_buffer` shares an existing buffer; otherwise the node keeps its own with a listener.
    pub fn init(
        self,
        name: str = "costmap",
        parent_namespace: str = "/",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {},
        tf_buffer: any = null,
        use_sim_time: bool = false
    ) {
        let ns = if parent_namespace == "/" or parent_namespace == "" {
            "/" + name
        } else {
            parent_namespace + "/" + name
        }
        var overrides = parameter_overrides
        if use_sim_time and not overrides.has("use_sim_time") {
            overrides = overrides.copy()
            overrides["use_sim_time"] = true
        }
        super.init(name, ns, context, overrides)
        self.costmap_name = name
        self.parent_namespace = parent_namespace
        self.layered_costmap = null
        self.tf_buffer = tf_buffer
        self.own_tf = tf_buffer is null
        self.tf_listener = null
        self.plugin_names = []
        self.plugin_types = []
        self.filter_names = []
        self.filter_types = []
        self.unpadded_footprint = []
        self.padded_footprint = []
        self.footprint_sub = null
        self.footprint_pub = null
        self.costmap_publisher = null
        self.layer_publishers = []
        self.get_cost_service = null
        self.clear_costmap_service = null
        self.update_timer = null
        self.last_publish_ns = 0
        self.stopped = true
        self.stop_updates = false
        self.initialized = false
        self.dyn_params_handler = null
        self.update_times_ns = []
        self.use_radius = true
        self.publish_cycle = -1.0
        let map_topic = (if parent_namespace == "/" { "/" } else { parent_namespace + "/" }) + "map"
        self.declare_parameter("map_topic", map_topic)
        self.get_logger().info("Creating Costmap")
        self.declare_parameter("always_send_full_costmap", false)
        self.declare_parameter("map_vis_z", 0.0)
        self.declare_parameter("footprint_padding", __prim__.f32_round(0.01))
        self.declare_parameter("footprint", "[]")
        self.declare_parameter("global_frame", "map")
        self.declare_parameter("height", 5)
        self.declare_parameter("width", 5)
        self.declare_parameter("lethal_cost_threshold", 100)
        self.declare_parameter("observation_sources", "")
        self.declare_parameter("origin_x", 0.0)
        self.declare_parameter("origin_y", 0.0)
        self.declare_parameter("plugins", DEFAULT_PLUGINS)
        self.declare_parameter("filters", ParameterType.STRING_ARRAY)
        self.declare_parameter("publish_frequency", 1.0)
        self.declare_parameter("resolution", 0.1)
        self.declare_parameter("robot_base_frame", "base_link")
        self.declare_parameter("robot_radius", 0.1)
        self.declare_parameter("rolling_window", false)
        self.declare_parameter("track_unknown_space", false)
        self.declare_parameter("transform_tolerance", 0.3)
        self.declare_parameter("initial_transform_timeout", 60.0)
        self.declare_parameter("trinary_costmap", true)
        self.declare_parameter("unknown_cost_value", 255)
        self.declare_parameter("update_frequency", 5.0)
        self.declare_parameter("use_maximum", false)
    }

    pub fn get_costmap(self) -> Costmap2D { return self.lc().get_costmap() }

    pub fn lc(self) -> LayeredCostmap {
        return self.layered_costmap ?? (throw RuntimeError("costmap is not configured"))
    }

    pub fn get_layered_costmap(self) -> LayeredCostmap { return self.lc() }

    pub fn get_global_frame_id(self) -> str { return self.global_frame }

    pub fn get_base_frame_id(self) -> str { return self.robot_base_frame }

    pub fn get_robot_footprint(self) -> list[Point] { return self.padded_footprint }

    pub fn get_unpadded_robot_footprint(self) -> list[Point] { return self.unpadded_footprint }

    pub fn get_transform_tolerance(self) -> float { return self.transform_tolerance }

    pub fn get_use_radius(self) -> bool { return self.use_radius }

    pub fn get_tf_buffer(self) -> any { return self.tf_buffer }

    pub fn is_current(self) -> bool { return self.lc().is_current() }

    pub fn get_update_frequency(self) -> float { return self.map_update_frequency }

    pub fn read_costmap_parameters(self) -> void {
        self.always_send_full_costmap = self.get_parameter("always_send_full_costmap").value
        self.map_vis_z = self.get_parameter("map_vis_z").value
        self.footprint_str = self.get_parameter("footprint").value
        self.footprint_padding = self.get_parameter("footprint_padding").value
        self.global_frame = self.get_parameter("global_frame").value
        self.map_height_meters = self.get_parameter("height").value
        self.origin_x = self.get_parameter("origin_x").value
        self.origin_y = self.get_parameter("origin_y").value
        self.map_publish_frequency = self.get_parameter("publish_frequency").value
        self.resolution = self.get_parameter("resolution").value
        self.robot_base_frame = self.get_parameter("robot_base_frame").value
        self.robot_radius = self.get_parameter("robot_radius").value
        self.rolling_window = self.get_parameter("rolling_window").value
        self.track_unknown_space = self.get_parameter("track_unknown_space").value
        self.transform_tolerance = self.get_parameter("transform_tolerance").value
        self.initial_transform_timeout = self.get_parameter("initial_transform_timeout").value
        self.map_update_frequency = self.get_parameter("update_frequency").value
        self.map_width_meters = self.get_parameter("width").value
        self.plugin_names = self.get_parameter("plugins").value
        self.filter_names = self.param_or("filters", [])
        if self.plugin_names == DEFAULT_PLUGINS {
            for i in 0..DEFAULT_PLUGINS.len() {
                declare_parameter_if_not_declared(
                    self,
                    DEFAULT_PLUGINS[i] + ".plugin",
                    DEFAULT_TYPES[i]
                )
            }
        }
        self.plugin_types = self.plugin_names.map(|n| self.plugin_type_param(n))
        self.filter_types = self.filter_names.map(|n| self.plugin_type_param(n))
        self.publish_cycle = if self.map_publish_frequency > 0.0 {
            1.0 / self.map_publish_frequency
        } else {
            -1.0
        }
        self.use_radius = true
        if self.footprint_str != "" and self.footprint_str != "[]" {
            if make_footprint_from_string(self.footprint_str) is not null {
                self.use_radius = false
            } else {
                self.get_logger().error(
                    f"The footprint parameter is invalid: \"{self.footprint_str}\", using radius ({self.robot_radius:.6f}) instead"
                )
            }
        }
        if self.map_width_meters <= 0 {
            self.get_logger().error(
                "You try to set width of map to be negative or zero, this isn't allowed, please give a positive value."
            )
        }
        if self.map_height_meters <= 0 {
            self.get_logger().error(
                "You try to set height of map to be negative or zero, this isn't allowed, please give a positive value."
            )
        }
    }

    #: nav2_util::get_plugin_type_param: `<name>.plugin`, which must be set.
    pub fn plugin_type_param(self, name: str) -> str {
        declare_parameter_if_not_declared(self, name + ".plugin", ParameterType.STRING)
        let v = self.param_or(name + ".plugin", null)
        if v is null {
            self.get_logger().fatal(f"Can not get 'plugin' param value for {name}")
            throw RuntimeError(f"No 'plugin' param for param ns {name}!")
        }
        return v
    }

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Configuring")
        try {
            self.read_costmap_parameters()
        } catch e: Error {
            self.get_logger().error(f"Failed to configure costmap! {e.message}.")
            return TransitionCallbackReturn.FAILURE
        }
        let lc = LayeredCostmap(self.global_frame, self.rolling_window, self.track_unknown_space)
        self.layered_costmap = lc
        if not lc.is_size_locked() {
            lc.resize_map(
                int(float(self.map_width_meters) / self.resolution),
                int(float(self.map_height_meters) / self.resolution),
                self.resolution,
                self.origin_x,
                self.origin_y
            )
        }
        if self.own_tf and self.tf_buffer is null {
            self.tf_buffer = BufferCore()
            self.tf_listener = TransformListener(self.tf_buffer, self)
        }
        for i in 0..self.plugin_names.len() {
            self.get_logger().info(f"Using plugin \"{self.plugin_names[i]}\"")
            let plugin = create_layer(self.plugin_types[i])
            lc.add_plugin(plugin)
            try {
                plugin.initialize(lc, self.plugin_names[i], self.tf_buffer, self)
            } catch e: Error {
                self.get_logger().error(
                    f"Failed to initialize costmap plugin {self.plugin_names[i]}! {e.message}."
                )
                return TransitionCallbackReturn.FAILURE
            }
            self.get_logger().info(f"Initialized plugin \"{self.plugin_names[i]}\"")
        }
        for i in 0..self.filter_names.len() {
            self.get_logger().info(f"Using costmap filter \"{self.filter_names[i]}\"")
            let f = create_layer(self.filter_types[i])
            lc.add_filter(f)
            f.initialize(lc, self.filter_names[i], self.tf_buffer, self)
            self.get_logger().info(f"Initialized costmap filter \"{self.filter_names[i]}\"")
        }
        self.footprint_sub = self.subscribe(
            Polygon,
            "footprint",
            |m| self.set_robot_footprint_polygon(m),
            qos: QoS.system_default()
        )
        self.footprint_pub = self.create_lifecycle_publisher(
            PolygonStamped,
            "published_footprint",
            qos: QoS.system_default()
        )
        self.costmap_publisher = Costmap2DPublisher(
            self,
            lc.get_costmap(),
            self.global_frame,
            "costmap",
            self.always_send_full_costmap,
            self.map_vis_z
        )
        self.layer_publishers = []
        for layer in lc.plugins {
            if layer is CostmapLayer {
                self.layer_publishers.push(
                    Costmap2DPublisher(
                        self,
                        layer,
                        self.global_frame,
                        layer.get_name(),
                        self.always_send_full_costmap,
                        self.map_vis_z
                    )
                )
            }
        }
        if self.use_radius {
            self.set_robot_footprint(make_footprint_from_radius(self.robot_radius))
        } else {
            self.set_robot_footprint(make_footprint_from_string(self.footprint_str) ?? [])
        }
        self.get_cost_service = self.service(
            GetCost,
            "get_cost_" + self.get_name(),
            |req, rsp| self.get_cost_callback(req, rsp)
        )
        self.clear_costmap_service = ClearCostmapService(self, self)
        return SUCCESS
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Activating")
        self.get_logger().info("Checking transform")
        if not self.tf_buffer.can_transform(self.global_frame, self.robot_base_frame, 0) {
            self.get_logger().info(
                f"Timed out waiting for transform from {self.robot_base_frame} to {self.global_frame} to become available, tf error: {self.tf_buffer.can_transform_reason(self.global_frame, self.robot_base_frame, 0)[1]}"
            )
        }
        self.stopped = true
        self.stop_updates = false
        self.start()
        if self.map_update_frequency > 0.0 {
            self.update_timer = self.create_wall_timer(
                1.0 / self.map_update_frequency,
                || self.map_update_cycle()
            )
        }
        self.dyn_params_handler = self.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
        self.create_bond()
        return SUCCESS
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Deactivating")
        self.destroy_bond()
        if self.dyn_params_handler is not null {
            self.remove_on_set_parameters_callback(self.dyn_params_handler)
        }
        self.dyn_params_handler = null
        self.stop()
        if self.update_timer is not null { self.destroy_timer(self.update_timer) }
        self.update_timer = null
        return SUCCESS
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Cleaning up")
        if self.costmap_publisher is not null { self.costmap_publisher?.destroy() }
        for p in self.layer_publishers { p.destroy() }
        self.costmap_publisher = null
        self.layer_publishers = []
        if self.clear_costmap_service is not null { self.clear_costmap_service?.destroy(self) }
        self.clear_costmap_service = null
        if self.get_cost_service is not null { self.destroy_service(self.get_cost_service) }
        self.get_cost_service = null
        for layer in self.lc().plugins { layer.deactivate() }
        self.layered_costmap = null
        if self.footprint_sub is not null { self.destroy_subscription(self.footprint_sub) }
        if self.footprint_pub is not null { self.destroy_publisher(self.footprint_pub) }
        self.footprint_sub = null
        self.footprint_pub = null
        return SUCCESS
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Shutting down")
        return SUCCESS
    }

    pub fn set_robot_footprint(self, points: list[Point]) -> void {
        if points.len() == 0 {
            self.get_logger().error(
                "You try to set an empty footprint this isn't allowed, a footprint must contain at least one point."
            )
            return
        }
        self.unpadded_footprint = points
        self.padded_footprint = points.map(|p| Point(x: p.x, y: p.y, z: p.z))
        pad_footprint(self.padded_footprint, self.footprint_padding)
        self.lc().set_footprint(self.padded_footprint)
    }

    pub fn set_robot_footprint_polygon(self, msg: Polygon) -> void {
        self.set_robot_footprint(to_point_vector(msg))
    }

    #: The robot pose in the global frame, or null when tf cannot give it.
    pub fn get_robot_pose(self) -> PoseStamped? {
        return get_current_pose(
            self.tf_buffer,
            self.global_frame,
            self.robot_base_frame,
            self.transform_tolerance
        )
    }

    pub fn transform_pose_to_global_frame(self, input: PoseStamped) -> PoseStamped? {
        if input.header.frame_id == self.global_frame { return input }
        return transform_pose_in_target_frame(
            input,
            self.tf_buffer,
            self.global_frame,
            self.transform_tolerance
        )
    }

    pub fn get_oriented_footprint(self) -> list[Point] {
        let p = self.get_robot_pose()
        if p is null { return [] }
        let pose: PoseStamped = p ?? PoseStamped()
        return transform_footprint(
            pose.pose.position.x,
            pose.pose.position.y,
            yaw_of(pose.pose.orientation),
            self.padded_footprint
        )
    }

    #: One iteration of mapUpdateLoop: update from the current pose, then publish at publish_frequency.
    pub fn map_update_cycle(self) -> void {
        if self.stopped { return }
        let t0 = monotonic_ns()
        self.update_map()
        self.update_times_ns.push(monotonic_ns() - t0)
        let lc = self.lc()
        if self.publish_cycle > 0.0 and lc.is_initialized() {
            let (x0, xn, y0, yn) = lc.get_bounds()
            self.costmap_publisher?.update_bounds(x0, xn, y0, yn)
            for lp in self.layer_publishers { lp.update_bounds(x0, xn, y0, yn) }
            let now = self.now().nanoseconds
            if self.last_publish_ns + int(self.publish_cycle * 1e9) < now or
                now < self.last_publish_ns {
                self.costmap_publisher?.publish_costmap()
                for lp in self.layer_publishers { lp.publish_costmap() }
                self.last_publish_ns = now
            }
        }
    }

    pub fn update_map(self) -> void {
        if self.stop_updates { return }
        let p = self.get_robot_pose()
        if p is null { return }
        let pose: PoseStamped = p ?? PoseStamped()
        let x = pose.pose.position.x
        let y = pose.pose.position.y
        let yaw = yaw_of(pose.pose.orientation)
        self.lc().update_map(x, y, yaw)
        let fp = PolygonStamped()
        fp.header = pose.header
        fp.polygon = to_polygon(transform_footprint(x, y, yaw, self.padded_footprint))
        if self.footprint_pub is not null { self.footprint_pub.publish(fp) }
        self.initialized = true
    }

    pub fn start(self) -> void {
        self.get_logger().info("start")
        let lc = self.lc()
        if self.stopped {
            for p in lc.plugins { p.activate() }
            for f in lc.filters { f.activate() }
            self.stopped = false
        }
        self.stop_updates = false
    }

    pub fn stop(self) -> void {
        self.stop_updates = true
        if self.layered_costmap is not null {
            for p in self.lc().plugins { p.deactivate() }
            for f in self.lc().filters { f.deactivate() }
        }
        self.initialized = false
        self.stopped = true
    }

    pub fn pause(self) -> void {
        self.stop_updates = true
        self.initialized = false
    }

    pub fn resume(self) -> void { self.stop_updates = false }

    pub fn reset_layers(self) -> void {
        let top = self.lc().get_costmap()
        top.reset_map(0, 0, top.size_x, top.size_y)
        for p in self.lc().plugins { p.reset() }
        for f in self.lc().filters { f.reset() }
    }

    pub fn get_cost_callback(self, req: any, rsp: any) -> any {
        let c = self.lc().get_costmap()
        if req.use_footprint {
            self.get_logger().info(
                f"Received request to get cost at footprint pose ({req.x:.2f}, {req.y:.2f}, {req.theta:.2f})"
            )
            rsp.cost = __prim__.f32_round(
                FootprintCollisionChecker(c).footprint_cost_at_pose(
                    req.x,
                    req.y,
                    req.theta,
                    self.lc().get_footprint()
                )
            )
        } else {
            let m = c.world_to_map(req.x, req.y)
            if m is not null {
                let (mx, my) = m ?? (0, 0)
                self.get_logger().info(
                    f"Received request to get cost at point ({req.x:.6f}, {req.y:.6f})"
                )
                rsp.cost = float(c.get_cost(mx, my))
            } else {
                self.get_logger().warn(f"Point ({req.x:.6f}, {req.y:.6f}) is out of bounds")
                rsp.cost = -1.0
            }
        }
        return rsp
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        var resize = false
        for p in parameters {
            let n: str = p.name
            if p.type_ == ParameterType.DOUBLE {
                if n == "robot_radius" {
                    self.robot_radius = p.value
                    if self.use_radius {
                        self.set_robot_footprint(make_footprint_from_radius(self.robot_radius))
                    }
                } elif n == "footprint_padding" {
                    self.footprint_padding = p.value
                    self.padded_footprint = self.unpadded_footprint.map(
                        |q| Point(x: q.x, y: q.y, z: q.z)
                    )
                    pad_footprint(self.padded_footprint, self.footprint_padding)
                    self.lc().set_footprint(self.padded_footprint)
                } elif n == "transform_tolerance" {
                    self.transform_tolerance = p.value
                } elif n == "publish_frequency" {
                    self.map_publish_frequency = p.value
                    self.publish_cycle = if self.map_publish_frequency > 0.0 {
                        1.0 / self.map_publish_frequency
                    } else {
                        -1.0
                    }
                } elif n == "resolution" {
                    resize = true
                    self.resolution = p.value
                } elif n == "origin_x" {
                    resize = true
                    self.origin_x = p.value
                } elif n == "origin_y" {
                    resize = true
                    self.origin_y = p.value
                }
            } elif p.type_ == ParameterType.INTEGER {
                if n == "width" or n == "height" {
                    let v: int = p.value
                    if v <= 0 {
                        self.get_logger().error(
                            f"You try to set {n} of map to be negative or zero, this isn't allowed, please give a positive value."
                        )
                        return SetParametersResult(successful: false)
                    }
                    resize = true
                    if n == "width" {
                        self.map_width_meters = v
                    } else {
                        self.map_height_meters = v
                    }
                }
            } elif p.type_ == ParameterType.STRING {
                if n == "footprint" {
                    self.footprint_str = p.value
                    let fp = make_footprint_from_string(self.footprint_str)
                    if fp is not null { self.set_robot_footprint(fp ?? []) }
                } elif n == "robot_base_frame" {
                    if not self.tf_buffer.can_transform(self.global_frame, p.value, 0) {
                        self.get_logger().warn(
                            f"Rejecting robot_base_frame change to {p.value} , leaving it to its original value of {self.robot_base_frame}"
                        )
                        return SetParametersResult(successful: false)
                    }
                    self.robot_base_frame = p.value
                }
            }
        }
        if resize and not self.lc().is_size_locked() {
            self.lc().resize_map(
                int(float(self.map_width_meters) / self.resolution),
                int(float(self.map_height_meters) / self.resolution),
                self.resolution,
                self.origin_x,
                self.origin_y
            )
            self.update_map()
        }
        return SetParametersResult(successful: true)
    }
}
