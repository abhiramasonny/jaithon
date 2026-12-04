#: nav2_costmap_2d::StaticLayer: the map topic (and its _updates) interpreted into costs, merged by overwrite or max,
#: with footprint clearing and rolling-window lookup through tf.
from jairos import QoS, SetParametersResult, ParameterType
from jairos.msg.nav_msgs import OccupancyGrid
from jainav2.msg.map_msgs import OccupancyGridUpdate
from jairos.tf2 import Transform, Vector3 as TfVector3
from .costmap_2d import Costmap2D, NO_INFORMATION, LETHAL_OBSTACLE, FREE_SPACE
from .layers import CostmapLayer, Bounds
from .footprint import transform_footprint
from ..util.validate import validate_occupancy_grid

const EPSILON: float = 1e-5

fn _is_equal(a: float, b: float) -> bool { return abs(a - b) < EPSILON }

@compile
fn k_interpret(
    src: list[int],
    dst: list[int],
    n: int,
    track_unknown: int,
    unknown_value: int,
    lethal: int,
    trinary: int
) -> void {
    for i in 0..n {
        let v: int = src[i] & 255
        var c: int = 0
        if v == unknown_value {
            if track_unknown == 1 { c = 255 } else { c = 0 }
        } elif v >= lethal {
            c = 254
        } elif trinary == 1 {
            c = 0
        } else {
            c = int(float(v) / float(lethal) * 254.0)
        }
        dst[i] = c
    }
}

pub class StaticLayer extends CostmapLayer {
    pub var global_frame: str
    pub var map_frame: str
    pub var map_topic: str
    pub var subscribe_to_updates: bool
    pub var map_subscribe_transient_local: bool
    pub var footprint_clearing_enabled: bool
    pub var track_unknown_space: bool
    pub var use_maximum: bool
    pub var lethal_threshold: int
    pub var unknown_cost_value: int
    pub var trinary_costmap: bool
    pub var transform_tolerance: float
    pub var map_received: bool
    pub var map_received_in_update_bounds: bool
    pub var has_updated_data: bool
    pub var map_buffer: OccupancyGrid?
    pub var x: int
    pub var y: int
    pub var width: int
    pub var height: int
    pub var transformed_footprint: list[any]
    pub var map_sub: any
    pub var map_update_sub: any
    pub var dyn_params_handler: any
    var _no_map_count: int

    pub fn init(self) {
        super.init()
        self.global_frame = ""
        self.map_frame = ""
        self.map_topic = ""
        self.subscribe_to_updates = false
        self.map_subscribe_transient_local = true
        self.footprint_clearing_enabled = false
        self.track_unknown_space = false
        self.use_maximum = false
        self.lethal_threshold = 100
        self.unknown_cost_value = 255
        self.trinary_costmap = true
        self.transform_tolerance = 0.0
        self.map_received = false
        self.map_received_in_update_bounds = false
        self.has_updated_data = false
        self.map_buffer = null
        self.x = 0
        self.y = 0
        self.width = 0
        self.height = 0
        self.transformed_footprint = []
        self.map_sub = null
        self.map_update_sub = null
        self.dyn_params_handler = null
        self._no_map_count = 0
    }

    pub fn on_initialize(self) -> void {
        self.global_frame = self.layered_costmap.get_global_frame_id()
        self.get_parameters()
        let qos = if self.map_subscribe_transient_local { QoS.latched(1) } else { QoS(10) }
        self.logger.info(
            f"Subscribing to the map topic ({self.map_topic}) with {if self.map_subscribe_transient_local { "transient local" } else { "volatile" }} durability"
        )
        self.map_sub = self.node.subscribe(
            OccupancyGrid,
            self.map_topic,
            |m| self.incoming_map(m),
            qos: qos
        )
        if self.subscribe_to_updates {
            self.logger.info("Subscribing to updates")
            self.map_update_sub = self.node.subscribe(
                OccupancyGridUpdate,
                self.map_topic + "_updates",
                |u| self.incoming_update(u),
                qos: QoS.system_default()
            )
        }
    }

    pub fn deactivate(self) -> void {
        if self.dyn_params_handler is not null {
            self.node.remove_on_set_parameters_callback(self.dyn_params_handler)
        }
        self.dyn_params_handler = null
    }

    pub fn reset(self) -> void {
        self.has_updated_data = true
        self.current = false
    }

    pub fn get_parameters(self) -> void {
        self.declare_parameter("enabled", true)
        self.declare_parameter("subscribe_to_updates", false)
        self.declare_parameter("map_subscribe_transient_local", true)
        self.declare_parameter("transform_tolerance", 0.0)
        self.declare_parameter("map_topic", "")
        self.declare_parameter("footprint_clearing_enabled", false)
        self.enabled = self.param("enabled")
        self.subscribe_to_updates = self.param("subscribe_to_updates")
        self.footprint_clearing_enabled = self.param("footprint_clearing_enabled")
        let private_topic: str = self.param("map_topic")
        let global_topic: str = self.node.get_parameter("map_topic").value
        self.map_topic = if private_topic != "" { private_topic } else { global_topic }
        self.map_subscribe_transient_local = self.param("map_subscribe_transient_local")
        self.track_unknown_space = self.node.get_parameter("track_unknown_space").value
        self.use_maximum = self.node.get_parameter("use_maximum").value
        let lethal: int = self.node.get_parameter("lethal_cost_threshold").value
        self.unknown_cost_value = self.node.get_parameter("unknown_cost_value").value
        self.trinary_costmap = self.node.get_parameter("trinary_costmap").value
        self.transform_tolerance = self.node.get_parameter("transform_tolerance").value
        self.lethal_threshold = max(min(lethal, 100), 0)
        self.map_received = false
        self.map_received_in_update_bounds = false
        self.dyn_params_handler = self.node.add_on_set_parameters_callback(
            |ps| self.dynamic_parameters_callback(ps)
        )
    }

    pub fn interpret_value(self, value: int) -> int {
        let v = value & 255
        if self.track_unknown_space and v == self.unknown_cost_value { return NO_INFORMATION }
        if not self.track_unknown_space and v == self.unknown_cost_value { return FREE_SPACE }
        if v >= self.lethal_threshold { return LETHAL_OBSTACLE }
        if self.trinary_costmap { return FREE_SPACE }
        return int(float(v) / float(self.lethal_threshold) * 254.0)
    }

    pub fn process_map(self, new_map: OccupancyGrid) -> void {
        let sx = new_map.info.width
        let sy = new_map.info.height
        let res = new_map.info.resolution
        let ox = new_map.info.origin.position.x
        let oy = new_map.info.origin.position.y
        let master: Costmap2D = self.layered_costmap.get_costmap()
        if not self.layered_costmap.is_rolling() and
            (master.size_x != sx or master.size_y != sy or not _is_equal(master.resolution, res) or not _is_equal(master.origin_x, ox) or not _is_equal(master.origin_y, oy) or not self.layered_costmap.is_size_locked()) {
            self.logger.info(f"StaticLayer: Resizing costmap to {sx} X {sy} at {res:.6f} m/pix")
            self.layered_costmap.resize_map(sx, sy, res, ox, oy, true)
        } elif self.grid.size_x != sx or
            self.grid.size_y != sy or
            not _is_equal(self.grid.resolution, res) or
            not _is_equal(self.grid.origin_x, ox) or
            not _is_equal(self.grid.origin_y, oy) {
            self.logger.info(
                f"StaticLayer: Resizing static layer to {sx} X {sy} at {res:.6f} m/pix"
            )
            self.grid.resize_map(sx, sy, res, ox, oy)
        }
        k_interpret(new_map.data, self.grid.costmap, sx * sy, if self.track_unknown_space {
            1
        } else {
            0
        }, self.unknown_cost_value, self.lethal_threshold, if self.trinary_costmap {
            1
        } else {
            0
        })
        self.map_frame = new_map.header.frame_id
        self.x = 0
        self.y = 0
        self.width = self.grid.size_x
        self.height = self.grid.size_y
        self.has_updated_data = true
        self.current = true
    }

    pub fn match_size(self) -> void {
        if not self.layered_costmap.is_rolling() {
            let m: Costmap2D = self.layered_costmap.get_costmap()
            self.grid.resize_map(m.size_x, m.size_y, m.resolution, m.origin_x, m.origin_y)
        }
    }

    pub fn incoming_map(self, new_map: OccupancyGrid) -> void {
        if not validate_occupancy_grid(new_map) {
            self.logger.error("Received map message is malformed. Rejecting.")
            return
        }
        if not self.map_received {
            self.process_map(new_map)
            self.map_received = true
            return
        }
        self.map_buffer = new_map
    }

    pub fn incoming_update(self, u: OccupancyGridUpdate) -> void {
        if u.y < self.y or
            self.y + self.height < u.y + u.height or
            u.x < self.x or
            self.x + self.width < u.x + u.width {
            self.logger.warn(
                f"StaticLayer: Map update ignored. Exceeds bounds of static layer.\nStatic layer origin: {self.x}, {self.y}   bounds: {self.width} X {self.height}\nUpdate origin: {u.x}, {u.y}   bounds: {u.width} X {u.height}"
            )
            return
        }
        if u.header.frame_id != self.map_frame {
            self.logger.warn(
                f"StaticLayer: Map update ignored. Current map is in frame {self.map_frame} but update was in frame {u.header.frame_id}"
            )
            return
        }
        var di = 0
        for yy in 0..u.height {
            let base = (u.y + yy) * self.grid.size_x
            for xx in 0..u.width {
                self.grid.costmap[base + xx + u.x] = self.interpret_value(u.data[di])
                di += 1
            }
        }
        self.has_updated_data = true
    }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if not self.map_received {
            self.map_received_in_update_bounds = false
            return
        }
        self.map_received_in_update_bounds = true
        let buffered = self.map_buffer
        if buffered is not null {
            self.process_map(buffered)
            self.map_buffer = null
        }
        if not self.layered_costmap.is_rolling() {
            if not (self.has_updated_data or self.has_extra_bounds) { return }
        }
        self.use_extra_bounds(b)
        if self.layered_costmap.is_rolling() {
            let m: Costmap2D = self.layered_costmap.get_costmap()
            let hw = m.get_size_in_meters_x() / 2.0
            let hh = m.get_size_in_meters_y() / 2.0
            b.min_x = min(robot_x - hw, b.min_x)
            b.min_y = min(robot_y - hh, b.min_y)
            b.max_x = max(robot_x + hw, b.max_x)
            b.max_y = max(robot_y + hh, b.max_y)
        } else {
            let (wx0, wy0) = self.grid.map_to_world(self.x, self.y)
            b.min_x = min(wx0, b.min_x)
            b.min_y = min(wy0, b.min_y)
            let (wx1, wy1) = self.grid.map_to_world(self.x + self.width, self.y + self.height)
            b.max_x = max(wx1, b.max_x)
            b.max_y = max(wy1, b.max_y)
        }
        self.has_updated_data = false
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
        if not self.map_received_in_update_bounds {
            self._no_map_count += 1
            if self._no_map_count == 10 {
                self.logger.warn("Can't update static costmap layer, no map received")
                self._no_map_count = 0
            }
            return
        }
        if self.footprint_clearing_enabled {
            self.grid.set_convex_polygon_cost(self.transformed_footprint, FREE_SPACE)
        }
        if not self.layered_costmap.is_rolling() {
            if not self.use_maximum {
                self.update_with_true_overwrite(master, min_i, min_j, max_i, max_j)
            } else {
                self.update_with_max(master, min_i, min_j, max_i, max_j)
            }
        } else {
            var t: Transform? = null
            try {
                t = Transform.from_msg(
                    self.tf.lookup_transform(self.map_frame, self.global_frame, 0).transform
                )
            } catch e: Error {
                self.logger.error(f"StaticLayer: {e.message}")
                return
            }
            let tf = t ?? (throw ValueError("tf"))
            let lc: Costmap2D = self.layered_costmap.get_costmap()
            for i in min_i..max_i {
                for j in min_j..max_j {
                    let (wx, wy) = lc.map_to_world(i, j)
                    let pt = tf.apply_point(TfVector3(wx, wy, 0.0))
                    let m = self.grid.world_to_map(pt.x, pt.y)
                    if m is not null {
                        let (mx, my) = m ?? (0, 0)
                        let c = self.grid.get_cost(mx, my)
                        if not self.use_maximum {
                            master.set_cost(i, j, c)
                        } else {
                            master.set_cost(i, j, max(c, master.get_cost(i, j)))
                        }
                    }
                }
            }
        }
        self.current = true
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        let n = self.name + "."
        for p in parameters {
            let pname: str = p.name
            if pname == n + "map_subscribe_transient_local" or
                pname == n + "map_topic" or
                pname == n + "subscribe_to_updates" {
                self.logger.warn(
                    f"{pname} is not a dynamic parameter cannot be changed while running. Rejecting parameter update."
                )
            } elif p.type_ == ParameterType.DOUBLE {
                if pname == n + "transform_tolerance" { self.transform_tolerance = p.value }
            } elif p.type_ == ParameterType.BOOL {
                if pname == n + "enabled" and self.enabled != p.value {
                    self.enabled = p.value
                    self.x = 0
                    self.y = 0
                    self.width = self.grid.size_x
                    self.height = self.grid.size_y
                    self.has_updated_data = true
                    self.current = false
                } elif pname == n + "footprint_clearing_enabled" {
                    self.footprint_clearing_enabled = p.value
                }
            }
        }
        return SetParametersResult(successful: true)
    }
}
