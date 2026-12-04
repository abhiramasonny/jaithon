#: nav2_map_server's lifecycle nodes: map_server (map topic, map_server/map and map_server/load_map services),
#: map_saver (map_saver/save_map), costmap_filter_info_server, and the map_saver_cli program.
from jairos import QoS, Future, SingleThreadedExecutor, Context, NodeOptions, TransitionCallbackReturn, LifecycleState

from jairos.log import get_logger
from jairos.msg.nav_msgs import OccupancyGrid, GetMap
from jainav2.msg.nav2_msgs import LoadMap, SaveMap, CostmapFilterInfo
from ..util.lifecycle_node import Nav2LifecycleNode, PRIMARY_STATE_ACTIVE
from .map_io import load_map_from_yaml, save_map_to_file, SaveParameters, MapMode, map_mode_from_string
from .map_io import MAP_DOES_NOT_EXIST, INVALID_MAP_METADATA, INVALID_MAP_DATA, LOAD_MAP_SUCCESS

let SUCCESS = TransitionCallbackReturn.SUCCESS

#: The map QoS Nav2 uses: keep last 1, transient local, reliable.
pub fn map_qos() -> QoS { return QoS.latched(1) }

pub class MapServer extends Nav2LifecycleNode {
    pub var msg: OccupancyGrid
    pub var map_available: bool
    pub var frame_id: str
    pub var occ_pub: any
    pub var occ_service: any
    pub var load_map_service: any

    pub fn init(
        self,
        name: str = "map_server",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {},
        options: NodeOptions? = null
    ) {
        super.init(name, namespace, context, parameter_overrides, options)
        self.get_logger().info("Creating")
        self.msg = OccupancyGrid()
        self.map_available = false
        self.frame_id = "map"
        self.occ_pub = null
        self.occ_service = null
        self.load_map_service = null
        self.declare_parameter("yaml_filename", "")
        self.declare_parameter("topic_name", "map")
        self.declare_parameter("frame_id", "map")
    }

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Configuring")
        let yaml: str = self.get_parameter("yaml_filename").value
        let topic: str = self.get_parameter("topic_name").value
        self.frame_id = self.get_parameter("frame_id").value
        if yaml != "" {
            let rsp = LoadMap.Response()
            if not self.load_map_response_from_yaml(yaml, rsp) {
                throw RuntimeError(f"Failed to load map yaml file: {yaml}")
            }
        } else {
            self.get_logger().info(
                "yaml-filename parameter is empty, set map through 'load_map'-service"
            )
        }
        let prefix = self.get_name() + "/"
        self.occ_service = self.service(
            GetMap,
            prefix + "map",
            |req, rsp| self.get_map_callback(req, rsp)
        )
        self.occ_pub = self.create_lifecycle_publisher(OccupancyGrid, topic, qos: map_qos())
        self.load_map_service = self.service(
            LoadMap,
            prefix + "load_map",
            |req, rsp| self.load_map_callback(req, rsp)
        )
        return SUCCESS
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Activating")
        if self.map_available { self.occ_pub.publish(self.msg) }
        self.create_bond()
        return SUCCESS
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Deactivating")
        self.destroy_bond()
        return SUCCESS
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Cleaning up")
        if self.occ_pub is not null { self.destroy_publisher(self.occ_pub) }
        if self.occ_service is not null { self.destroy_service(self.occ_service) }
        if self.load_map_service is not null { self.destroy_service(self.load_map_service) }
        self.occ_pub = null
        self.occ_service = null
        self.load_map_service = null
        self.map_available = false
        self.msg = OccupancyGrid()
        return SUCCESS
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Shutting down")
        return SUCCESS
    }

    pub fn get_map_callback(self, req: any, rsp: any) -> any {
        if self.get_current_state().id != PRIMARY_STATE_ACTIVE {
            self.get_logger().warn("Received GetMap request but not in ACTIVE state, ignoring!")
            return rsp
        }
        self.get_logger().info("Handling GetMap request")
        rsp.map = self.msg
        return rsp
    }

    pub fn load_map_callback(self, req: any, rsp: any) -> any {
        if self.get_current_state().id != PRIMARY_STATE_ACTIVE {
            self.get_logger().warn("Received LoadMap request but not in ACTIVE state, ignoring!")
            rsp.result = LoadMap.Response.RESULT_UNDEFINED_FAILURE
            return rsp
        }
        self.get_logger().info("Handling LoadMap request")
        if self.load_map_response_from_yaml(req.map_url, rsp) { self.occ_pub.publish(self.msg) }
        return rsp
    }

    pub fn load_map_response_from_yaml(self, yaml_file: str, rsp: any) -> bool {
        let (status, grid) = load_map_from_yaml(yaml_file)
        if status == MAP_DOES_NOT_EXIST {
            rsp.result = LoadMap.Response.RESULT_MAP_DOES_NOT_EXIST
            return false
        }
        if status == INVALID_MAP_METADATA {
            rsp.result = LoadMap.Response.RESULT_INVALID_MAP_METADATA
            return false
        }
        if status == INVALID_MAP_DATA {
            rsp.result = LoadMap.Response.RESULT_INVALID_MAP_DATA
            return false
        }
        self.msg = grid ?? (throw RuntimeError("map"))
        self.update_msg_header()
        self.map_available = true
        rsp.map = self.msg
        rsp.result = LoadMap.Response.RESULT_SUCCESS
        return true
    }

    pub fn update_msg_header(self) -> void {
        let t = self.now().to_msg()
        self.msg.info.map_load_time = t
        self.msg.header.frame_id = self.frame_id
        self.msg.header.stamp = t
    }
}

pub class MapSaver extends Nav2LifecycleNode {
    pub var save_map_timeout: float
    pub var free_thresh_default: float
    pub var occupied_thresh_default: float
    pub var map_subscribe_transient_local: bool
    pub var save_map_service: any

    pub fn init(
        self,
        name: str = "map_saver",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {},
        options: NodeOptions? = null
    ) {
        super.init(name, namespace, context, parameter_overrides, options)
        self.get_logger().info("Creating")
        self.save_map_service = null
        self.save_map_timeout = 2.0
        self.free_thresh_default = 0.25
        self.occupied_thresh_default = 0.65
        self.map_subscribe_transient_local = true
        self.declare_parameter("save_map_timeout", 2.0)
        self.declare_parameter("free_thresh_default", 0.25)
        self.declare_parameter("occupied_thresh_default", 0.65)
        self.declare_parameter("map_subscribe_transient_local", true)
    }

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Configuring")
        self.save_map_timeout = self.get_parameter("save_map_timeout").value
        self.free_thresh_default = self.get_parameter("free_thresh_default").value
        self.occupied_thresh_default = self.get_parameter("occupied_thresh_default").value
        self.map_subscribe_transient_local = self.get_parameter("map_subscribe_transient_local").value
        self.save_map_service = self.service(
            SaveMap,
            self.get_name() + "/save_map",
            |req, rsp| self.save_map_callback(req, rsp)
        )
        return SUCCESS
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Activating")
        self.create_bond()
        return SUCCESS
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Deactivating")
        self.destroy_bond()
        return SUCCESS
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Cleaning up")
        if self.save_map_service is not null { self.destroy_service(self.save_map_service) }
        self.save_map_service = null
        return SUCCESS
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Shutting down")
        return SUCCESS
    }

    pub fn save_map_callback(self, req: any, rsp: any) -> any {
        var mode = MapMode.Trinary
        try {
            mode = map_mode_from_string(req.map_mode)
        } catch e: Error {
            self.get_logger().warn(
                f"Map mode parameter not recognized: '{req.map_mode}', using default value (trinary)"
            )
        }
        let p = SaveParameters(
            req.map_url,
            req.image_format,
            req.free_thresh,
            req.occupied_thresh,
            mode
        )
        let out = Future()
        self.save_map_topic_to_file(req.map_topic, p).then(
            |ok| out.set_result(SaveMap.Response(result: ok))
        )
        return out
    }

    #: Wait (without blocking the executor) for one map on `map_topic`, save it, and resolve to success.
    pub fn save_map_topic_to_file(self, map_topic: str, params: SaveParameters) -> Future {
        var topic = map_topic
        let p = SaveParameters(
            params.map_file_name,
            params.image_format,
            params.free_thresh,
            params.occupied_thresh,
            params.mode
        )
        let log = self.get_logger()
        log.info(f"Saving map from '{topic}' topic to '{p.map_file_name}' file")
        if topic == "" {
            topic = "map"
            log.warn(f"Map topic unspecified. Map messages will be read from '{topic}' topic")
        }
        if p.free_thresh == 0.0 {
            log.warn(
                f"Free threshold unspecified. Setting it to default value: {self.free_thresh_default:.6f}"
            )
            p.free_thresh = self.free_thresh_default
        }
        if p.occupied_thresh == 0.0 {
            log.warn(
                f"Occupied threshold unspecified. Setting it to default value: {self.occupied_thresh_default:.6f}"
            )
            p.occupied_thresh = self.occupied_thresh_default
        }
        let qos = if self.map_subscribe_transient_local { map_qos() } else { QoS(10) }
        let done = Future()
        let job = _SaveJob(self, done, p)
        job.sub = self.subscribe(OccupancyGrid, topic, |m| job.on_map(m), qos: qos)
        job.timer = self.create_wall_timer(self.save_map_timeout, || job.on_timeout())
        return done
    }
}

class _SaveJob {
    pub let node: MapSaver
    pub let done: Future
    pub let params: SaveParameters
    pub var sub: any
    pub var timer: any

    pub fn init(self, node: MapSaver, done: Future, params: SaveParameters) {
        self.node = node
        self.done = done
        self.params = params
        self.sub = null
        self.timer = null
    }

    fn _finish(self) -> void {
        if self.timer is not null { self.node.destroy_timer(self.timer) }
        if self.sub is not null { self.node.destroy_subscription(self.sub) }
        self.timer = null
        self.sub = null
    }

    pub fn on_map(self, msg: OccupancyGrid) -> void {
        if self.done.done() { return }
        self._finish()
        if save_map_to_file(msg, self.params) {
            self.node.get_logger().info("Map saved successfully")
            self.done.set_result(true)
        } else {
            self.node.get_logger().error("Failed to save the map")
            self.done.set_result(false)
        }
    }

    pub fn on_timeout(self) -> void {
        if self.done.done() { return }
        self._finish()
        self.node.get_logger().error("Failed to spin map subscription")
        self.done.set_result(false)
    }
}

pub class CostmapFilterInfoServer extends Nav2LifecycleNode {
    pub var msg: CostmapFilterInfo
    pub var publisher_: any

    pub fn init(
        self,
        name: str = "costmap_filter_info_server",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {},
        options: NodeOptions? = null
    ) {
        super.init(name, namespace, context, parameter_overrides, options)
        self.msg = CostmapFilterInfo()
        self.publisher_ = null
        self.declare_parameter("filter_info_topic", "costmap_filter_info")
        self.declare_parameter("type", 0)
        self.declare_parameter("mask_topic", "filter_mask")
        self.declare_parameter("base", 0.0)
        self.declare_parameter("multiplier", 1.0)
    }

    pub fn on_configure(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Configuring")
        let topic: str = self.get_parameter("filter_info_topic").value
        self.publisher_ = self.create_lifecycle_publisher(CostmapFilterInfo, topic, qos: map_qos())
        self.msg = CostmapFilterInfo()
        self.msg.header.frame_id = ""
        self.msg.header.stamp = self.now().to_msg()
        self.msg.type_ = self.get_parameter("type").value
        self.msg.filter_mask_topic = self.get_parameter("mask_topic").value
        self.msg.base = __prim__.f32_round(self.get_parameter("base").value)
        self.msg.multiplier = __prim__.f32_round(self.get_parameter("multiplier").value)
        return SUCCESS
    }

    pub fn on_activate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Activating")
        self.publisher_.publish(self.msg)
        self.create_bond()
        return SUCCESS
    }

    pub fn on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Deactivating")
        self.destroy_bond()
        return SUCCESS
    }

    pub fn on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Cleaning up")
        if self.publisher_ is not null { self.destroy_publisher(self.publisher_) }
        self.publisher_ = null
        return SUCCESS
    }

    pub fn on_shutdown(self, state: LifecycleState) -> TransitionCallbackReturn {
        self.get_logger().info("Shutting down")
        return SUCCESS
    }
}

pub let MAP_SAVER_CLI_USAGE: str = "Usage:\n  map_saver_cli [arguments] [--ros-args ROS remapping args]\n\nArguments:\n  -h/--help\n  -t <map_topic>\n  -f <mapname>\n  --occ <threshold_occupied>\n  --free <threshold_free>\n  --fmt <image_format>\n  --mode trinary(default)/scale/raw\n\nNOTE: --ros-args should be passed at the end of command line"

fn _atof(s: str) -> float { return s.to_float() ?? 0.0 }

#: Parse map_saver_cli arguments: ("valid" | "invalid" | "help", map topic, parameters).
pub fn parse_map_saver_arguments(args: list[str]) -> (str, str, SaveParameters) {
    let log = get_logger("map_saver_cli")
    let p = SaveParameters()
    var topic = "map"
    let names = ["-t", "-f", "--occ", "--free", "--mode", "--fmt"]
    var i = 0
    while i < args.len() {
        let a = args[i]
        if a == "-h" or a == "--help" {
            print(MAP_SAVER_CLI_USAGE)
            return ("help", topic, p)
        }
        if a == "--ros-args" { break }
        if not names.contains(a) {
            log.error(f"Wrong argument: {a}")
            return ("invalid", topic, p)
        }
        if i + 1 >= args.len() {
            log.error(f"Wrong argument: {a} should be followed by a value.")
            return ("invalid", topic, p)
        }
        let v = args[i + 1]
        if a == "-t" {
            topic = v
        } elif a == "-f" {
            p.map_file_name = v
        } elif a == "--occ" {
            p.occupied_thresh = _atof(v)
        } elif a == "--free" {
            p.free_thresh = _atof(v)
        } elif a == "--fmt" {
            p.image_format = v
        } else {
            try {
                p.mode = map_mode_from_string(v)
            } catch e: Error {
                p.mode = MapMode.Trinary
                log.warn(f"Map mode parameter not recognized: {v}, using default value (trinary)")
            }
        }
        i += 2
    }
    return ("valid", topic, p)
}

#: map_saver_cli: save one map from a topic; the exit code is 0 on success, 1 on failure, -1 on bad arguments.
pub fn map_saver_cli(args: list[str], context: Context? = null) -> int {
    let (status, topic, p) = parse_map_saver_arguments(args)
    if status == "invalid" { return -1 }
    if status == "help" { return 0 }
    let saver = MapSaver(context: context)
    let ex = SingleThreadedExecutor(saver.context)
    ex.add_node(saver)
    saver.on_configure(LifecycleState(1, "unconfigured"))
    let result = saver.save_map_topic_to_file(topic, p)
    ex.spin_until_future_complete(result)
    let ok: bool = result.result()
    saver.destroy_node()
    return if ok { 0 } else { 1 }
}
