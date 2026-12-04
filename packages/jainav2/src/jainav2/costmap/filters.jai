#: nav2_costmap_2d costmap filters: the CostmapFilter base (filter info + mask topics, toggle service) and the
#: KeepoutFilter, SpeedFilter and BinaryFilter plugins.
from std.math import floor
from jairos import QoS
from jairos.msg.nav_msgs import OccupancyGrid
from jairos.msg.geometry_msgs import Pose2D
from jairos.msg.std_msgs import Bool
from jairos.msg.std_srvs import SetBool
from jairos.tf2 import Transform, Vector3 as TfVector3
from jainav2.msg.nav2_msgs import CostmapFilterInfo, SpeedLimit
from .costmap_2d import Costmap2D, NO_INFORMATION, LETHAL_OBSTACLE, INSCRIBED_INFLATED_OBSTACLE, MAX_NON_OBSTACLE
from .layers import Layer, Bounds

pub let KEEPOUT_FILTER: int = 0
pub let SPEED_FILTER_PERCENT: int = 1
pub let SPEED_FILTER_ABSOLUTE: int = 2
pub let BINARY_FILTER: int = 3
pub let BASE_DEFAULT: float = 0.0
pub let MULTIPLIER_DEFAULT: float = 1.0
pub let SPEED_MASK_NO_LIMIT: int = 0
pub let SPEED_MASK_UNKNOWN: int = -1
pub let NO_SPEED_LIMIT: float = 0.0

#: The mask cell for a world point, or null outside the mask.
pub fn world_to_mask(mask: OccupancyGrid, wx: float, wy: float) -> (int, int)? {
    let ox = mask.info.origin.position.x
    let oy = mask.info.origin.position.y
    let res = mask.info.resolution
    if wx < ox or wy < oy { return null }
    let mx = int((wx - ox) / res)
    let my = int((wy - oy) / res)
    if mx >= mask.info.width or my >= mask.info.height { return null }
    return (mx, my)
}

pub fn get_mask_data(mask: OccupancyGrid, mx: int, my: int) -> int {
    return mask.data[my * mask.info.width + mx]
}

#: The mask value as a cost: unknown -> NO_INFORMATION, 0..100 scaled to 0..254 with std::round.
pub fn get_mask_cost(mask: OccupancyGrid, mx: int, my: int) -> int {
    let d = get_mask_data(mask, mx, my)
    if d == -1 { return NO_INFORMATION }
    return int(floor(float(d) * 254.0 / 100.0 + 0.5))
}

pub class CostmapFilter extends Layer {
    pub var filter_info_topic: str
    pub var mask_topic: str
    pub var transform_tolerance: float
    pub var latest_pose: Pose2D
    pub var enable_service: any
    pub var filter_mask: OccupancyGrid?
    pub var filter_info_sub: any
    pub var mask_sub: any
    pub var global_frame: str

    pub fn init(self) {
        super.init()
        self.filter_info_topic = ""
        self.mask_topic = ""
        self.transform_tolerance = 0.1
        self.latest_pose = Pose2D()
        self.enable_service = null
        self.filter_mask = null
        self.filter_info_sub = null
        self.mask_sub = null
        self.global_frame = ""
    }

    pub fn kind(self) -> str { return "CostmapFilter" }

    pub fn on_initialize(self) -> void {
        self.declare_parameter("enabled", true)
        self.declare_parameter("filter_info_topic", "")
        self.declare_parameter("transform_tolerance", 0.1)
        self.enabled = self.param("enabled")
        self.filter_info_topic = self.param("filter_info_topic")
        self.transform_tolerance = self.param("transform_tolerance")
        self.enable_service = self.node.service(
            SetBool,
            self.name + "/toggle_filter",
            |req, rsp| self.enable_callback(req, rsp)
        )
    }

    pub fn activate(self) -> void { self.initialize_filter(self.filter_info_topic) }

    pub fn deactivate(self) -> void { self.reset_filter() }

    pub fn reset(self) -> void {
        self.reset_filter()
        self.initialize_filter(self.filter_info_topic)
        self.current = false
    }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if not self.enabled { return }
        self.latest_pose = Pose2D(x: robot_x, y: robot_y, theta: robot_yaw)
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
        self.process(master, min_i, min_j, max_i, max_j, self.latest_pose)
        self.current = true
    }

    pub fn process(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int,
        pose: Pose2D
    ) -> void {
    }

    pub fn initialize_filter(self, topic: str) -> void { }

    pub fn reset_filter(self) -> void {
        if self.filter_info_sub is not null { self.node.destroy_subscription(self.filter_info_sub) }
        if self.mask_sub is not null { self.node.destroy_subscription(self.mask_sub) }
        self.filter_info_sub = null
        self.mask_sub = null
    }

    pub fn is_active(self) -> bool { return self.filter_mask is not null }

    pub fn enable_callback(self, req: any, rsp: any) -> any {
        self.enabled = req.data
        rsp.success = true
        rsp.message = if self.enabled { "Enabled" } else { "Disabled" }
        return rsp
    }

    #: The robot pose in the mask frame (only x and y are transformed), or null.
    pub fn transform_pose(self, global_frame: str, pose: Pose2D, mask_frame: str) -> Pose2D? {
        if mask_frame == global_frame { return pose }
        try {
            let t = Transform.from_msg(
                self.tf.lookup_transform(mask_frame, global_frame, 0).transform
            )
            let p = t.apply_point(TfVector3(pose.x, pose.y, 0.0))
            return Pose2D(x: p.x, y: p.y, theta: pose.theta)
        } catch e: Error {
            self.logger.error(
                f"CostmapFilter: failed to get costmap frame ({global_frame}) transformation to mask frame ({mask_frame}) with error: {e.message}"
            )
            return null
        }
    }

    pub fn subscribe_info(self, cb: any) -> void {
        self.logger.info(
            f"{self.kind()}: Subscribing to \"{self.filter_info_topic}\" topic for filter info..."
        )
        self.filter_info_sub = self.node.subscribe(
            CostmapFilterInfo,
            self.filter_info_topic,
            cb,
            qos: QoS.latched(1)
        )
    }

    pub fn subscribe_mask(self) -> void {
        if self.mask_sub is null {
            self.logger.info(
                f"{self.kind()}: Received filter info from {self.filter_info_topic} topic."
            )
        } else {
            self.logger.warn(
                f"{self.kind()}: New costmap filter info arrived from {self.filter_info_topic} topic. Updating old filter info."
            )
            self.node.destroy_subscription(self.mask_sub)
            self.mask_sub = null
        }
    }

    pub fn start_mask_subscription(self) -> void {
        self.logger.info(
            f"{self.kind()}: Subscribing to \"{self.mask_topic}\" topic for filter mask..."
        )
        self.mask_sub = self.node.subscribe(
            OccupancyGrid,
            self.mask_topic,
            |m| self.mask_callback(m),
            qos: QoS.latched(1)
        )
    }

    pub fn mask_callback(self, msg: OccupancyGrid) -> void {
        if self.filter_mask is null {
            self.logger.info(f"{self.kind()}: Received filter mask from {self.mask_topic} topic.")
        } else {
            self.logger.warn(
                f"{self.kind()}: New filter mask arrived from {self.mask_topic} topic. Updating old filter mask."
            )
        }
        self.filter_mask = msg
    }
}

pub class KeepoutFilter extends CostmapFilter {
    pub var override_lethal_cost: bool
    pub var lethal_override_cost: int
    pub var last_pose_lethal: bool
    pub var has_updated_data: bool
    pub var x: int
    pub var y: int
    pub var width: int
    pub var height: int
    pub var ls_min_x: int
    pub var ls_min_y: int
    pub var ls_max_x: int
    pub var ls_max_y: int

    pub fn init(self) {
        super.init()
        self.override_lethal_cost = false
        self.lethal_override_cost = MAX_NON_OBSTACLE
        self.last_pose_lethal = false
        self.has_updated_data = false
        self.x = 0
        self.y = 0
        self.width = 0
        self.height = 0
        self.ls_min_x = 4294967295
        self.ls_min_y = 4294967295
        self.ls_max_x = 0
        self.ls_max_y = 0
    }

    pub fn kind(self) -> str { return "KeepoutFilter" }

    pub fn initialize_filter(self, topic: str) -> void {
        self.filter_info_topic = topic
        self.subscribe_info(|m| self.filter_info_callback(m))
        self.global_frame = self.layered_costmap.get_global_frame_id()
        self.declare_parameter("override_lethal_cost", false)
        self.override_lethal_cost = self.param("override_lethal_cost")
        self.declare_parameter("lethal_override_cost", MAX_NON_OBSTACLE)
        self.lethal_override_cost = max(
            0,
            min(MAX_NON_OBSTACLE, self.param("lethal_override_cost"))
        )
    }

    pub fn filter_info_callback(self, msg: CostmapFilterInfo) -> void {
        self.subscribe_mask()
        if msg.base != BASE_DEFAULT or msg.multiplier != MULTIPLIER_DEFAULT {
            self.logger.error(
                f"KeepoutFilter: For proper use of keepout filter base and multiplier in CostmapFilterInfo message should be set to their default values ({BASE_DEFAULT:.6f} and {MULTIPLIER_DEFAULT:.6f})"
            )
        }
        self.mask_topic = msg.filter_mask_topic
        self.start_mask_subscription()
    }

    pub fn mask_callback(self, msg: OccupancyGrid) -> void {
        super.mask_callback(msg)
        self.has_updated_data = true
        self.x = 0
        self.y = 0
        self.width = msg.info.width
        self.height = msg.info.height
    }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if not self.enabled { return }
        super.update_bounds(robot_x, robot_y, robot_yaw, b)
        if not self.has_updated_data { return }
        let c: Costmap2D = self.layered_costmap.get_costmap()
        let (wx0, wy0) = c.map_to_world(self.x, self.y)
        b.min_x = min(wx0, b.min_x)
        b.min_y = min(wy0, b.min_y)
        let (wx1, wy1) = c.map_to_world(self.x + self.width, self.y + self.height)
        b.max_x = max(wx1, b.max_x)
        b.max_y = max(wy1, b.max_y)
        self.has_updated_data = false
    }

    pub fn process(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int,
        pose: Pose2D
    ) -> void {
        let fm = self.filter_mask
        if fm is null {
            self.logger.warn("KeepoutFilter: Filter mask was not received")
            return
        }
        let mask: OccupancyGrid = fm ?? OccupancyGrid()
        let mask_frame = mask.header.frame_id
        var tf: Transform? = null
        var gx0 = 0
        var gy0 = 0
        var gx1 = 0
        var gy1 = 0
        if mask_frame != self.global_frame {
            try {
                tf = Transform.from_msg(
                    self.tf.lookup_transform(mask_frame, self.global_frame, 0).transform
                )
            } catch e: Error {
                self.logger.error(
                    f"KeepoutFilter: Failed to get costmap frame ({self.global_frame}) transformation to mask frame ({mask_frame}) with error: {e.message}"
                )
                return
            }
            gx0 = min_i
            gy0 = min_j
            gx1 = max_i
            gy1 = max_j
        } else {
            let half = 0.5 * mask.info.resolution
            let (a, b) = master.world_to_map_no_bounds(
                mask.info.origin.position.x + half,
                mask.info.origin.position.y + half
            )
            if a >= max_i or b >= max_j { return }
            gx0 = max(min_i, a)
            gy0 = max(min_j, b)
            let (c, d) = master.world_to_map_no_bounds(
                mask.info.origin.position.x +
                    float(mask.info.width) * mask.info.resolution +
                    half,
                mask.info.origin.position.y +
                    float(mask.info.height) * mask.info.resolution +
                    half
            )
            if c <= min_i or d <= min_j { return }
            gx1 = min(max_i, c)
            gy1 = min(max_j, d)
        }
        var is_pose_lethal = false
        if self.override_lethal_cost {
            let mp = self.transform_pose(self.global_frame, pose, mask_frame)
            if mp is not null {
                let p: Pose2D = mp ?? pose
                let cell = world_to_mask(mask, p.x, p.y)
                if cell is not null {
                    let (ri, rj) = cell ?? (0, 0)
                    let data = get_mask_cost(mask, ri, rj)
                    is_pose_lethal = data == INSCRIBED_INFLATED_OBSTACLE or data == LETHAL_OBSTACLE
                    if is_pose_lethal {
                        self.logger.warn(
                            "KeepoutFilter: Pose is in keepout zone, reducing cost override to navigate out."
                        )
                    }
                }
            }
            if is_pose_lethal or self.last_pose_lethal and not is_pose_lethal {
                self.ls_min_x = min(gx0, self.ls_min_x)
                gx0 = self.ls_min_x
                self.ls_min_y = min(gy0, self.ls_min_y)
                gy0 = self.ls_min_y
                self.ls_max_x = max(gx1, self.ls_max_x)
                gx1 = self.ls_max_x
                self.ls_max_y = max(gy1, self.ls_max_y)
                gy1 = self.ls_max_y
            } else {
                self.ls_min_x = master.size_x
                self.ls_min_y = master.size_y
                self.ls_max_x = 0
                self.ls_max_y = 0
            }
        }
        let arr = master.costmap
        for i in gx0..gx1 {
            for j in gy0..gy1 {
                let index = j * master.size_x + i
                let old = arr[index]
                let (gwx, gwy) = master.map_to_world(i, j)
                var mwx = gwx
                var mwy = gwy
                if tf is not null {
                    let t: Transform = tf ?? Transform()
                    let pt = t.apply_point(TfVector3(gwx, gwy, 0.0))
                    mwx = pt.x
                    mwy = pt.y
                }
                let cell = world_to_mask(mask, mwx, mwy)
                if cell is not null {
                    let (mx, my) = cell ?? (0, 0)
                    let data = get_mask_cost(mask, mx, my)
                    if data == NO_INFORMATION { continue }
                    if data > old or old == NO_INFORMATION {
                        arr[index] = if self.override_lethal_cost and is_pose_lethal {
                            self.lethal_override_cost
                        } else {
                            data
                        }
                    }
                }
            }
        }
        self.last_pose_lethal = is_pose_lethal
    }
}

pub class SpeedFilter extends CostmapFilter {
    pub var base: float
    pub var multiplier: float
    pub var percentage: bool
    pub var speed_limit: float
    pub var speed_limit_prev: float
    pub var speed_limit_pub: any

    pub fn init(self) {
        super.init()
        self.base = BASE_DEFAULT
        self.multiplier = MULTIPLIER_DEFAULT
        self.percentage = false
        self.speed_limit = NO_SPEED_LIMIT
        self.speed_limit_prev = NO_SPEED_LIMIT
        self.speed_limit_pub = null
    }

    pub fn kind(self) -> str { return "SpeedFilter" }

    pub fn initialize_filter(self, topic: str) -> void {
        self.declare_parameter("speed_limit_topic", "speed_limit")
        let speed_topic: str = self.param("speed_limit_topic")
        self.filter_info_topic = topic
        self.subscribe_info(|m| self.filter_info_callback(m))
        self.global_frame = self.layered_costmap.get_global_frame_id()
        self.speed_limit_pub = self.node.publisher(SpeedLimit, speed_topic, qos: QoS(10))
        self.base = BASE_DEFAULT
        self.multiplier = MULTIPLIER_DEFAULT
        self.percentage = false
    }

    pub fn filter_info_callback(self, msg: CostmapFilterInfo) -> void {
        self.subscribe_mask()
        self.base = msg.base
        self.multiplier = msg.multiplier
        if msg.type_ == SPEED_FILTER_PERCENT {
            self.percentage = true
        } elif msg.type_ == SPEED_FILTER_ABSOLUTE {
            self.percentage = false
        } else {
            self.logger.error("SpeedFilter: Mode is not supported")
            return
        }
        self.mask_topic = msg.filter_mask_topic
        self.start_mask_subscription()
    }

    pub fn process(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int,
        pose: Pose2D
    ) -> void {
        let fm = self.filter_mask
        if fm is null {
            self.logger.warn("SpeedFilter: Filter mask was not received")
            return
        }
        let mask: OccupancyGrid = fm ?? OccupancyGrid()
        let mp = self.transform_pose(self.global_frame, pose, mask.header.frame_id)
        if mp is null { return }
        let p: Pose2D = mp ?? pose
        let cell = world_to_mask(mask, p.x, p.y)
        if cell is null { return }
        let (ri, rj) = cell ?? (0, 0)
        let data = get_mask_data(mask, ri, rj)
        if data == SPEED_MASK_NO_LIMIT {
            self.speed_limit = NO_SPEED_LIMIT
        } elif data == SPEED_MASK_UNKNOWN {
            self.logger.error(
                f"SpeedFilter: Found unknown cell in filter_mask[{ri}, {rj}], which is invalid for this kind of filter"
            )
            return
        } else {
            self.speed_limit = float(data) * self.multiplier + self.base
            if self.percentage {
                if self.speed_limit < 0.0 or self.speed_limit > 100.0 {
                    self.logger.warn(
                        f"SpeedFilter: Speed limit in filter_mask[{ri}, {rj}] is {self.speed_limit:.6f}%, out of bounds of [0, 100]. Setting it to no-limit value."
                    )
                    self.speed_limit = NO_SPEED_LIMIT
                }
            } elif self.speed_limit < 0.0 {
                self.logger.warn(
                    f"SpeedFilter: Speed limit in filter_mask[{ri}, {rj}] is less than 0 m/s, which can not be true. Setting it to no-limit value."
                )
                self.speed_limit = NO_SPEED_LIMIT
            }
        }
        if self.speed_limit != self.speed_limit_prev {
            let m = SpeedLimit()
            m.header.frame_id = self.global_frame
            m.header.stamp = self.clock.now().to_msg()
            m.percentage = self.percentage
            m.speed_limit = self.speed_limit
            self.speed_limit_pub.publish(m)
            self.speed_limit_prev = self.speed_limit
        }
    }

    pub fn reset_filter(self) -> void {
        super.reset_filter()
        if self.speed_limit_pub is not null { self.node.destroy_publisher(self.speed_limit_pub) }
        self.speed_limit_pub = null
    }
}

pub class BinaryFilter extends CostmapFilter {
    pub var base: float
    pub var multiplier: float
    pub var default_state: bool
    pub var binary_state: bool
    pub var flip_threshold: float
    pub var binary_state_pub: any

    pub fn init(self) {
        super.init()
        self.base = BASE_DEFAULT
        self.multiplier = MULTIPLIER_DEFAULT
        self.default_state = false
        self.binary_state = false
        self.flip_threshold = 50.0
        self.binary_state_pub = null
    }

    pub fn kind(self) -> str { return "BinaryFilter" }

    pub fn initialize_filter(self, topic: str) -> void {
        self.declare_parameter("default_state", false)
        self.default_state = self.param("default_state")
        self.declare_parameter("binary_state_topic", "binary_state")
        let state_topic: str = self.param("binary_state_topic")
        self.declare_parameter("flip_threshold", 50.0)
        self.flip_threshold = self.param("flip_threshold")
        self.filter_info_topic = topic
        self.subscribe_info(|m| self.filter_info_callback(m))
        self.global_frame = self.layered_costmap.get_global_frame_id()
        self.binary_state_pub = self.node.publisher(Bool, state_topic, qos: QoS(10))
        self.base = BASE_DEFAULT
        self.multiplier = MULTIPLIER_DEFAULT
        self.change_state(self.binary_state)
    }

    pub fn filter_info_callback(self, msg: CostmapFilterInfo) -> void {
        self.subscribe_mask()
        if msg.type_ != BINARY_FILTER {
            self.logger.error(f"BinaryFilter: Mode {msg.type_} is not supported")
            return
        }
        self.base = msg.base
        self.multiplier = msg.multiplier
        self.mask_topic = msg.filter_mask_topic
        self.start_mask_subscription()
    }

    pub fn process(
        self,
        master: Costmap2D,
        min_i: int,
        min_j: int,
        max_i: int,
        max_j: int,
        pose: Pose2D
    ) -> void {
        let fm = self.filter_mask
        if fm is null {
            self.logger.warn("BinaryFilter: Filter mask was not received")
            return
        }
        let mask: OccupancyGrid = fm ?? OccupancyGrid()
        let mp = self.transform_pose(self.global_frame, pose, mask.header.frame_id)
        if mp is null { return }
        let p: Pose2D = mp ?? pose
        let cell = world_to_mask(mask, p.x, p.y)
        if cell is null {
            self.logger.warn(
                "BinaryFilter: Robot is outside of filter mask. Resetting binary state to default."
            )
            self.change_state(self.default_state)
            return
        }
        let (ri, rj) = cell ?? (0, 0)
        let data = get_mask_data(mask, ri, rj)
        if data == -1 {
            self.logger.warn(f"BinaryFilter: Filter mask [{ri}, {rj}] data is unknown. Do nothing.")
            return
        }
        if self.base + float(data) * self.multiplier > self.flip_threshold {
            if self.binary_state == self.default_state { self.change_state(not self.default_state) }
        } elif self.binary_state != self.default_state {
            self.change_state(self.default_state)
        }
    }

    pub fn reset_filter(self) -> void {
        if self.binary_state_pub is not null {
            self.binary_state_pub.publish(Bool(data: self.binary_state))
        }
        super.reset_filter()
        if self.binary_state_pub is not null { self.node.destroy_publisher(self.binary_state_pub) }
        self.binary_state_pub = null
    }

    pub fn change_state(self, state: bool) -> void {
        self.binary_state = state
        self.logger.info(if state {
            "BinaryFilter: Switched on"
        } else {
            "BinaryFilter: Switched off"
        })
        self.binary_state_pub.publish(Bool(data: state))
    }
}
