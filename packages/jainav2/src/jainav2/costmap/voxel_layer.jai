#: nav2_costmap_2d::VoxelLayer: the obstacle layer over a 3D voxel grid (16 z cells per column), marking voxels and
#: clearing them along 3D rays; a cell is lethal when its column has more marked voxels than mark_threshold.
from std.math import sqrt, hypot
from jairos import QoS, SetParametersResult, ParameterType
from jainav2.msg.nav2_msgs import VoxelGrid as VoxelGridMsg
from jairos.msg.sensor_msgs import PointCloud2
from .costmap_2d import Costmap2D, NO_INFORMATION, LETHAL_OBSTACLE, FREE_SPACE, k_copy_region
from .layers import Bounds
from .obstacle_layer import ObstacleLayer, bounds_list, bounds_back
from .observation import Observation, Cloud
from .voxel_grid import VoxelGrid
from ..util.fmath import fma

const VOXEL_BITS: int = 16

pub class VoxelLayer extends ObstacleLayer {
    pub var voxel_grid: VoxelGrid
    pub var size_z: int
    pub var origin_z: float
    pub var z_resolution: float
    pub var unknown_threshold: int
    pub var mark_threshold: int
    pub var publish_voxel: bool
    pub var voxel_pub: any
    pub var clearing_endpoints_pub: any

    pub fn init(self) {
        super.init()
        self.voxel_grid = VoxelGrid(0, 0, 0)
        self.size_z = 10
        self.origin_z = 0.0
        self.z_resolution = 0.2
        self.unknown_threshold = 15
        self.mark_threshold = 0
        self.publish_voxel = false
        self.voxel_pub = null
        self.clearing_endpoints_pub = null
    }

    pub fn on_initialize(self) -> void {
        super.on_initialize()
        self.declare_parameter("enabled", true)
        self.declare_parameter("footprint_clearing_enabled", true)
        self.declare_parameter("min_obstacle_height", 0.0)
        self.declare_parameter("max_obstacle_height", 2.0)
        self.declare_parameter("z_voxels", 10)
        self.declare_parameter("origin_z", 0.0)
        self.declare_parameter("z_resolution", 0.2)
        self.declare_parameter("unknown_threshold", 15)
        self.declare_parameter("mark_threshold", 0)
        self.declare_parameter("combination_method", 1)
        self.declare_parameter("publish_voxel_map", false)
        self.enabled = self.param("enabled")
        self.footprint_clearing_enabled = self.param("footprint_clearing_enabled")
        self.min_obstacle_height = self.param("min_obstacle_height")
        self.max_obstacle_height = self.param("max_obstacle_height")
        self.size_z = self.param("z_voxels")
        self.origin_z = self.param("origin_z")
        self.z_resolution = self.param("z_resolution")
        self.unknown_threshold = self.param("unknown_threshold")
        self.mark_threshold = self.param("mark_threshold")
        self.publish_voxel = self.param("publish_voxel_map")
        self.combination_method = self.combination_method_from_int(self.param("combination_method"))
        if self.publish_voxel {
            self.voxel_pub = self.node.publisher(VoxelGridMsg, "voxel_grid", qos: QoS.latched(1))
        }
        self.clearing_endpoints_pub = self.node.publisher(
            PointCloud2,
            "clearing_endpoints",
            qos: QoS.latched(1)
        )
        self.unknown_threshold += VOXEL_BITS - self.size_z
        self.match_size()
    }

    pub fn dynamic_parameters_callback(self, parameters: list[any]) -> SetParametersResult {
        let n = self.name + "."
        var resize = false
        for p in parameters {
            let pname: str = p.name
            if p.type_ == ParameterType.DOUBLE {
                if pname == n + "min_obstacle_height" {
                    self.min_obstacle_height = p.value
                } elif pname == n + "max_obstacle_height" {
                    self.max_obstacle_height = p.value
                } elif pname == n + "origin_z" {
                    self.origin_z = p.value
                    resize = true
                } elif pname == n + "z_resolution" {
                    self.z_resolution = p.value
                    resize = true
                }
            } elif p.type_ == ParameterType.BOOL {
                if pname == n + "enabled" {
                    self.enabled = p.value
                    self.current = false
                } elif pname == n + "footprint_clearing_enabled" {
                    self.footprint_clearing_enabled = p.value
                } elif pname == n + "publish_voxel_map" {
                    self.logger.warn(
                        "publish voxel map is not a dynamic parameter cannot be changed while running. Rejecting parameter update."
                    )
                }
            } elif p.type_ == ParameterType.INTEGER {
                if pname == n + "z_voxels" {
                    self.size_z = p.value
                    resize = true
                } elif pname == n + "unknown_threshold" {
                    self.unknown_threshold = p.value + (VOXEL_BITS - self.size_z)
                } elif pname == n + "mark_threshold" {
                    self.mark_threshold = p.value
                } elif pname == n + "combination_method" {
                    self.combination_method = self.combination_method_from_int(p.value)
                }
            }
        }
        if resize { self.match_size() }
        return SetParametersResult(successful: true)
    }

    pub fn match_size(self) -> void {
        super.match_size()
        self.voxel_grid.resize(self.grid.size_x, self.grid.size_y, self.size_z)
    }

    pub fn reset(self) -> void {
        super.reset()
        self.reset_maps()
    }

    pub fn reset_maps(self) -> void {
        self.grid.reset_maps()
        self.voxel_grid.reset()
    }

    pub fn get_size_in_meters_z(self) -> float {
        return (float(self.size_z) - 1.0 + 0.5) * self.z_resolution
    }

    fn _to_map3d(self, wx: float, wy: float, wz: float) -> (int, int, int)? {
        let g = self.grid
        if wx < g.origin_x or wy < g.origin_y or wz < self.origin_z { return null }
        let mx = int((wx - g.origin_x) / g.resolution)
        let my = int((wy - g.origin_y) / g.resolution)
        let mz = int((wz - self.origin_z) / self.z_resolution)
        if mx < g.size_x and my < g.size_y and mz < self.size_z { return (mx, my, mz) }
        return null
    }

    fn _to_map3d_float(self, wx: float, wy: float, wz: float) -> (float, float, float)? {
        let g = self.grid
        if wx < g.origin_x or wy < g.origin_y or wz < self.origin_z { return null }
        let mx = (wx - g.origin_x) / g.resolution
        let my = (wy - g.origin_y) / g.resolution
        let mz = (wz - self.origin_z) / self.z_resolution
        if mx < float(g.size_x) and my < float(g.size_y) and mz < float(self.size_z) {
            return (mx, my, mz)
        }
        return null
    }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if self.rolling_window {
            self.update_origin(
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
        current = self.get_marking_observations(observations) and current
        current = self.get_clearing_observations(clearing) and current
        self.current = current
        for c in clearing { self.raytrace_freespace(c, b) }
        for obs in observations {
            let sq_max = obs.obstacle_max_range * obs.obstacle_max_range
            let sq_min = obs.obstacle_min_range * obs.obstacle_min_range
            let cl = obs.cloud
            for i in 0..cl.size() {
                let px = cl.xs[i]
                let py = cl.ys[i]
                let pz = cl.zs[i]
                if pz < self.min_obstacle_height or pz > self.max_obstacle_height { continue }
                let sq = (px - obs.origin.x) * (px - obs.origin.x) +
                    (py - obs.origin.y) * (py - obs.origin.y) +
                    (pz - obs.origin.z) * (pz - obs.origin.z)
                if sq >= sq_max or sq < sq_min { continue }
                let m = if pz < self.origin_z {
                    self._to_map3d(px, py, self.origin_z)
                } else {
                    self._to_map3d(px, py, pz)
                }
                if m is null { continue }
                let (mx, my, mz) = m ?? (0, 0, 0)
                if self.voxel_grid.mark_voxel_in_map(mx, my, mz, self.mark_threshold) {
                    self.grid.costmap[my * self.grid.size_x + mx] = LETHAL_OBSTACLE
                    self.touch(px, py, b)
                }
            }
        }
        if self.publish_voxel and self.voxel_pub is not null {
            let m = VoxelGridMsg()
            m.size_x = self.voxel_grid.size_x
            m.size_y = self.voxel_grid.size_y
            m.size_z = self.voxel_grid.size_z
            m.data = self.voxel_grid.data[:]
            m.origin.x = __prim__.f32_round(self.grid.origin_x)
            m.origin.y = __prim__.f32_round(self.grid.origin_y)
            m.origin.z = __prim__.f32_round(self.origin_z)
            m.resolutions.x = __prim__.f32_round(self.grid.resolution)
            m.resolutions.y = __prim__.f32_round(self.grid.resolution)
            m.resolutions.z = __prim__.f32_round(self.z_resolution)
            m.header.frame_id = self.global_frame
            m.header.stamp = self.clock.now().to_msg()
            self.voxel_pub.publish(m)
        }
        self.update_footprint(robot_x, robot_y, robot_yaw, b)
    }

    pub fn raytrace_freespace(self, obs: Observation, b: Bounds) -> void {
        let cloud = obs.cloud
        if cloud.size() == 0 { return }
        let g = self.grid
        let ox = obs.origin.x
        let oy = obs.origin.y
        let oz = obs.origin.z
        let sensor = self._to_map3d_float(ox, oy, oz)
        if sensor is null {
            self.logger.warn(
                f"Sensor origin at ({ox:.2f}, {oy:.2f} {oz:.2f}) is out of map bounds ({g.origin_x:.2f}, {g.origin_y:.2f}, {self.origin_z:.2f}) to ({g.origin_x + g.get_size_in_meters_x():.2f}, {g.origin_y + g.get_size_in_meters_y():.2f}, {self.origin_z + self.get_size_in_meters_z():.2f}). The costmap cannot raytrace for it."
            )
            return
        }
        let (sx, sy, sz) = sensor ?? (0.0, 0.0, 0.0)
        let publish = self.clearing_endpoints_pub is not null and
            self.clearing_endpoints_pub.get_subscription_count() > 0
        let endpoints = Cloud(self.global_frame, cloud.stamp_ns)
        let map_end_x = g.origin_x + g.get_size_in_meters_x()
        let map_end_y = g.origin_y + g.get_size_in_meters_y()
        let map_end_z = self.origin_z + self.get_size_in_meters_z()
        let cell_max = g.cell_distance(obs.raytrace_max_range)
        let cell_min = g.cell_distance(obs.raytrace_min_range)
        for i in 0..cloud.size() {
            var wpx = cloud.xs[i]
            var wpy = cloud.ys[i]
            var wpz = cloud.zs[i]
            let distance = sqrt(
                (wpx - ox) * (wpx - ox) +
                    (wpy - oy) * (wpy - oy) +
                    (wpz - oz) * (wpz - oz)
            )
            let scaling = max(min(1.0, (distance - 2.0 * g.resolution) / distance), 0.0)
            wpx = scaling * (wpx - ox) + ox
            wpy = scaling * (wpy - oy) + oy
            wpz = scaling * (wpz - oz) + oz
            let a = wpx - ox
            let bb = wpy - oy
            let c = wpz - oz
            var t = 1.0
            var outside = false
            if wpz > map_end_z {
                t = max(0.0, min(t, (map_end_z - 0.01 - oz) / c))
                outside = true
            } elif wpz < self.origin_z {
                t = min(t, (self.origin_z - oz) / c)
                outside = true
            }
            if wpx < g.origin_x {
                t = min(t, (g.origin_x - ox) / a)
                outside = true
            }
            if wpy < g.origin_y {
                t = min(t, (g.origin_y - oy) / bb)
                outside = true
            }
            if wpx > map_end_x {
                t = min(t, (map_end_x - ox) / a)
                outside = true
            }
            if wpy > map_end_y {
                t = min(t, (map_end_y - oy) / bb)
                outside = true
            }
            if outside {
                if t > 0.0 {
                    t -= 1e-5
                } elif t < 0.0 {
                    t += 1e-5
                }
            }
            wpx = ox + a * t
            wpy = oy + bb * t
            wpz = oz + c * t
            let p = self._to_map3d_float(wpx, wpy, wpz)
            if p is not null {
                let (px, py, pz) = p ?? (0.0, 0.0, 0.0)
                self.voxel_grid.clear_voxel_line_in_map(
                    sx,
                    sy,
                    sz,
                    px,
                    py,
                    pz,
                    g.costmap,
                    self.unknown_threshold,
                    self.mark_threshold,
                    FREE_SPACE,
                    NO_INFORMATION,
                    cell_max,
                    cell_min
                )
                self.update_raytrace_bounds(
                    ox,
                    oy,
                    wpx,
                    wpy,
                    obs.raytrace_max_range,
                    obs.raytrace_min_range,
                    b
                )
                if publish {
                    endpoints.push(
                        __prim__.f32_round(wpx),
                        __prim__.f32_round(wpy),
                        __prim__.f32_round(wpz)
                    )
                }
            }
        }
        if publish { self.clearing_endpoints_pub.publish(endpoints.to_msg()) }
    }

    pub fn update_raytrace_bounds(
        self,
        ox: float,
        oy: float,
        wx: float,
        wy: float,
        max_range: float,
        min_range: float,
        b: Bounds
    ) -> void {
        let dx = wx - ox
        let dy = wy - oy
        let full = hypot(dx, dy)
        if full < min_range { return }
        let scale = min(1.0, max_range / full)
        self.touch(ox + dx * scale, oy + dy * scale, b)
    }

    #: Shift the 2D grid and the voxel columns together (VoxelLayer::updateOrigin).
    pub fn update_origin(self, new_origin_x: float, new_origin_y: float) -> void {
        let g = self.grid
        let cell_ox = int((new_origin_x - g.origin_x) / g.resolution)
        let cell_oy = int((new_origin_y - g.origin_y) / g.resolution)
        let new_grid_ox = fma(float(cell_ox), g.resolution, g.origin_x)
        let new_grid_oy = fma(float(cell_oy), g.resolution, g.origin_y)
        let sx = g.size_x
        let sy = g.size_y
        let llx = min(max(cell_ox, 0), sx)
        let lly = min(max(cell_oy, 0), sy)
        let urx = min(max(cell_ox + sx, 0), sx)
        let ury = min(max(cell_oy + sy, 0), sy)
        let csx = urx - llx
        let csy = ury - lly
        var local: list[int] = __prim__.list_filled(csx * csy, 0)
        var local_vox: list[int] = __prim__.list_filled(csx * csy, 0)
        k_copy_region(g.costmap, llx, lly, sx, local, 0, 0, csx, csx, csy)
        k_copy_region(self.voxel_grid.data, llx, lly, sx, local_vox, 0, 0, csx, csx, csy)
        self.reset_maps()
        g.origin_x = new_grid_ox
        g.origin_y = new_grid_oy
        k_copy_region(local, 0, 0, csx, g.costmap, llx - cell_ox, lly - cell_oy, sx, csx, csy)
        k_copy_region(
            local_vox,
            0,
            0,
            csx,
            self.voxel_grid.data,
            llx - cell_ox,
            lly - cell_oy,
            sx,
            csx,
            csy
        )
    }
}
