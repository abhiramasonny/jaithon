#: nav2_costmap_2d::RangeSensorLayer: sonar/IR `sensor_msgs/Range` readings folded into an occupancy probability
#: grid with Nav2's cone sensor model, then marked lethal or free by thresholds.
from std.math import atan2, sqrt, cos, sin, tan, tanh, fmod, copysign, PI, is_inf, is_nan
from jairos import QoS, Reliability, ParameterType
from jairos.msg.sensor_msgs import Range
from jairos.tf2 import Transform, Vector3 as TfVector3
from .costmap_2d import Costmap2D, NO_INFORMATION, LETHAL_OBSTACLE, FREE_SPACE
from .layers import CostmapLayer, Bounds, DBL_MAX

pub fn to_prob(c: int) -> float { return float(c) / 254.0 }

pub fn to_cost(p: float) -> int { return int(p * 254.0) }

#: angles::normalize_angle.
pub fn normalize_angle(a: float) -> float {
    let r = fmod(a + PI, 2.0 * PI)
    if r <= 0.0 { return r + PI }
    return r - PI
}

fn _area(x1: int, y1: int, x2: int, y2: int, x3: int, y3: int) -> float {
    return __prim__.f32_round(abs(float(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2)) / 2.0))
}

fn _orient2d(ax: int, ay: int, bx: int, by: int, cx: int, cy: int) -> int {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
}

pub class RangeSensorLayer extends CostmapLayer {
    pub var phi_v: float
    pub var inflate_cone: float
    pub var no_readings_timeout: float
    pub var clear_threshold: float
    pub var mark_threshold: float
    pub var clear_on_max_reading: bool
    pub var transform_tolerance: float
    pub var max_angle: float
    pub var global_frame: str
    pub var input_sensor_type: str
    pub var buffer: list[Range]
    pub var buffered_readings: int
    pub var last_reading_ns: int
    pub var was_reset: bool
    pub var min_x: float
    pub var min_y: float
    pub var max_x: float
    pub var max_y: float
    pub var subs: list[any]

    pub fn init(self) {
        super.init()
        self.phi_v = 1.2
        self.inflate_cone = 1.0
        self.no_readings_timeout = 0.0
        self.clear_threshold = 0.2
        self.mark_threshold = 0.8
        self.clear_on_max_reading = false
        self.transform_tolerance = 0.0
        self.max_angle = 0.0
        self.global_frame = ""
        self.input_sensor_type = "ALL"
        self.buffer = []
        self.buffered_readings = 0
        self.last_reading_ns = 0
        self.was_reset = false
        self.subs = []
        self.reset_range()
    }

    pub fn on_initialize(self) -> void {
        self.current = true
        self.was_reset = false
        self.buffered_readings = 0
        self.last_reading_ns = self.clock.now().nanoseconds
        self.grid.default_value = to_cost(0.5)
        self.match_size()
        self.reset_range()
        self.declare_parameter("enabled", true)
        self.enabled = self.param("enabled")
        self.declare_parameter("phi", 1.2)
        self.phi_v = self.param("phi")
        self.declare_parameter("inflate_cone", 1.0)
        self.inflate_cone = self.param("inflate_cone")
        self.declare_parameter("no_readings_timeout", 0.0)
        self.no_readings_timeout = self.param("no_readings_timeout")
        self.declare_parameter("clear_threshold", 0.2)
        self.clear_threshold = self.param("clear_threshold")
        self.declare_parameter("mark_threshold", 0.8)
        self.mark_threshold = self.param("mark_threshold")
        self.declare_parameter("clear_on_max_reading", false)
        self.clear_on_max_reading = self.param("clear_on_max_reading")
        self.transform_tolerance = self.node.get_parameter("transform_tolerance").value
        if not self.has_parameter("topics") {
            self.node.declare_parameter(self.get_full_name("topics"), ParameterType.STRING_ARRAY)
        }
        self.local_params.push("topics")
        let topics: list[str] = self.node.param_or(self.get_full_name("topics"), [])
        self.declare_parameter("input_sensor_type", "ALL")
        var kind: str = self.param("input_sensor_type")
        kind = kind.upper()
        self.logger.info(f"{self.name}: {kind} as input_sensor_type given")
        if kind != "VARIABLE" and kind != "FIXED" and kind != "ALL" {
            self.logger.error(f"{self.name}: Invalid input sensor type: {kind}. Defaulting to ALL.")
            kind = "ALL"
        }
        self.input_sensor_type = kind
        if topics.len() == 0 {
            self.logger.fatal("Invalid topic names list: itmust be a non-empty list of strings")
            return
        }
        for t in topics {
            self.subs.push(
                self.node.subscribe(
                    Range,
                    t,
                    |m| self.buffer_incoming_range_msg(m),
                    qos: QoS(5, reliability: Reliability.BEST_EFFORT)
                )
            )
            self.logger.info(f"RangeSensorLayer: subscribed to topic {t}")
        }
        self.global_frame = self.layered_costmap.get_global_frame_id()
    }

    pub fn gamma(self, theta: float) -> float {
        if abs(theta) > self.max_angle { return 0.0 }
        let q = theta / self.max_angle
        return 1.0 - q * q
    }

    pub fn delta(self, phi: float) -> float {
        return 1.0 - (1.0 + tanh(2.0 * (phi - self.phi_v))) / 2.0
    }

    pub fn sensor_model(self, r: float, phi: float, theta: float) -> float {
        let lbda = self.delta(phi) * self.gamma(theta)
        let d = self.grid.resolution
        if phi >= 0.0 and phi < r - 2.0 * d * r { return (1.0 - lbda) * 0.5 }
        if phi < r - d * r {
            let q = (phi - (r - 2.0 * d * r)) / (d * r)
            return lbda * 0.5 * (q * q) + (1.0 - lbda) * 0.5
        }
        if phi < r + d * r {
            let j = (r - phi) / (d * r)
            return lbda * (1.0 - 0.5 * (j * j) - 0.5) + 0.5
        }
        return 0.5
    }

    pub fn buffer_incoming_range_msg(self, m: Range) -> void { self.buffer.push(m) }

    pub fn update_costmap_from_buffer(self) -> void {
        let copy = self.buffer
        self.buffer = []
        for m in copy {
            if self.input_sensor_type == "VARIABLE" {
                self.process_variable_range_msg(m)
            } elif self.input_sensor_type == "FIXED" {
                self.process_fixed_range_msg(m)
            } else {
                self.process_range_msg(m)
            }
        }
    }

    pub fn process_range_msg(self, m: Range) -> void {
        if m.min_range == m.max_range {
            self.process_fixed_range_msg(m)
        } else {
            self.process_variable_range_msg(m)
        }
    }

    pub fn process_fixed_range_msg(self, m: Range) -> void {
        if is_nan(m.range) or not is_inf(m.range) {
            self.logger.error(
                f"Fixed distance ranger (min_range == max_range) in frame {m.header.frame_id} sent invalid value. Only -Inf (== object detected) and Inf (== no object detected) are valid."
            )
            return
        }
        var clear = false
        if m.range > 0.0 {
            if not self.clear_on_max_reading { return }
            clear = true
        }
        let r = Range(
            m.header,
            m.radiation_type,
            m.field_of_view,
            m.min_range,
            m.max_range,
            m.min_range,
            m.variance
        )
        self.update_costmap(r, clear)
    }

    pub fn process_variable_range_msg(self, m: Range) -> void {
        if is_nan(m.range) or m.range < m.min_range or m.range > m.max_range { return }
        let clear = m.range >= m.max_range and self.clear_on_max_reading
        self.update_costmap(m, clear)
    }

    pub fn update_costmap(self, m: Range, clear: bool) -> void {
        self.max_angle = m.field_of_view / 2.0
        let stamp = m.header.stamp.sec * 1000000000 + m.header.stamp.nanosec
        if not self.tf.can_transform(m.header.frame_id, self.global_frame, stamp) {
            self.logger.info(
                f"Range sensor layer can't transform from {self.global_frame} to {m.header.frame_id}"
            )
            return
        }
        let t = Transform.from_msg(
            self.tf.lookup_transform(self.global_frame, m.header.frame_id, stamp).transform
        )
        let o = t.apply_point(TfVector3(0.0, 0.0, 0.0))
        let tp = t.apply_point(TfVector3(m.range, 0.0, 0.0))
        let ox = o.x
        let oy = o.y
        let tx = tp.x
        let ty = tp.y
        let dx = tx - ox
        let dy = ty - oy
        let theta = atan2(dy, dx)
        let d = sqrt(dx * dx + dy * dy)
        let g = self.grid
        let (cx, cy) = g.world_to_map_no_bounds(ox, oy)
        var bx0 = cx
        var bx1 = cx
        var by0 = cy
        var by1 = cy
        let b = Bounds(self.min_x, self.min_y, self.max_x, self.max_y)
        self.touch(ox, oy, b)
        let tm = g.world_to_map(tx, ty)
        if tm is not null {
            let (aa, ab) = tm ?? (0, 0)
            g.set_cost(aa, ab, 233)
            self.touch(tx, ty, b)
        }
        let max_a = self.max_angle
        var mx = ox + cos(theta - max_a) * d * 1.2
        var my = oy + sin(theta - max_a) * d * 1.2
        let (ax, ay) = g.world_to_map_no_bounds(mx, my)
        bx0 = min(bx0, ax)
        bx1 = max(bx1, ax)
        by0 = min(by0, ay)
        by1 = max(by1, ay)
        self.touch(mx, my, b)
        mx = ox + cos(theta + max_a) * d * 1.2
        my = oy + sin(theta + max_a) * d * 1.2
        let (bx, byy) = g.world_to_map_no_bounds(mx, my)
        bx0 = min(bx0, bx)
        bx1 = max(bx1, bx)
        by0 = min(by0, byy)
        by1 = max(by1, byy)
        self.touch(mx, my, b)
        bx0 = max(0, bx0)
        by0 = max(0, by0)
        bx1 = min(g.size_x - 1, bx1)
        by1 = min(g.size_y - 1, by1)
        for x in bx0..=bx1 {
            for y in by0..=by1 {
                var update = true
                if self.inflate_cone < 1.0 {
                    let w0 = _orient2d(ax, ay, bx, byy, x, y)
                    let w1 = _orient2d(bx, byy, cx, cy, x, y)
                    let w2 = _orient2d(cx, cy, ax, ay, x, y)
                    let bcciath = __prim__.f32_round(
                        -__prim__.f32_round(self.inflate_cone) *
                            _area(ax, ay, bx, byy, cx, cy)
                    )
                    update = float(w0) >= bcciath and float(w1) >= bcciath and float(w2) >= bcciath
                }
                if update {
                    let (wx, wy) = g.map_to_world(x, y)
                    self.update_cell(ox, oy, theta, m.range, wx, wy, clear)
                }
            }
        }
        self.min_x = b.min_x
        self.min_y = b.min_y
        self.max_x = b.max_x
        self.max_y = b.max_y
        self.buffered_readings += 1
        self.last_reading_ns = self.clock.now().nanoseconds
    }

    pub fn update_cell(
        self,
        ox: float,
        oy: float,
        ot: float,
        r: float,
        nx: float,
        ny: float,
        clear: bool
    ) -> void {
        let m = self.grid.world_to_map(nx, ny)
        if m is null { return }
        let (x, y) = m ?? (0, 0)
        let dx = nx - ox
        let dy = ny - oy
        let theta = normalize_angle(atan2(dy, dx) - ot)
        let phi = sqrt(dx * dx + dy * dy)
        let sensor = if clear { 0.0 } else { self.sensor_model(r, phi, theta) }
        let prior = to_prob(self.grid.get_cost(x, y))
        let occ = sensor * prior
        let not_occ = (1.0 - sensor) * (1.0 - prior)
        self.grid.set_cost(x, y, to_cost(occ / (occ + not_occ)))
    }

    pub fn reset_range(self) -> void {
        self.min_x = DBL_MAX
        self.min_y = DBL_MAX
        self.max_x = -DBL_MAX
        self.max_y = -DBL_MAX
    }

    pub fn update_bounds(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        b: Bounds
    ) -> void {
        if self.layered_costmap.is_rolling() {
            self.grid.update_origin(
                robot_x - self.grid.get_size_in_meters_x() / 2.0,
                robot_y - self.grid.get_size_in_meters_y() / 2.0
            )
        }
        self.update_costmap_from_buffer()
        b.min_x = min(b.min_x, self.min_x)
        b.min_y = min(b.min_y, self.min_y)
        b.max_x = max(b.max_x, self.max_x)
        b.max_y = max(b.max_y, self.max_y)
        self.reset_range()
        if not self.enabled {
            self.current = true
            return
        }
        if self.buffered_readings == 0 {
            let dt = float(self.clock.now().nanoseconds - self.last_reading_ns) / 1e9
            if self.no_readings_timeout > 0.0 and dt > self.no_readings_timeout {
                self.logger.warn(
                    f"No range readings received for {dt:.2f} seconds, while expected at least every {self.no_readings_timeout:.2f} seconds."
                )
                self.current = false
            }
        }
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
        let clear = to_cost(self.clear_threshold)
        let mark = to_cost(self.mark_threshold)
        let span = master.size_x
        for j in min_j..max_j {
            var it = j * span + min_i
            for _i in min_i..max_i {
                let prob = self.grid.costmap[it]
                if prob != NO_INFORMATION and (prob > mark or prob < clear) {
                    let cur = if prob > mark { LETHAL_OBSTACLE } else { FREE_SPACE }
                    let old = master.costmap[it]
                    if old == NO_INFORMATION or old < cur { master.costmap[it] = cur }
                }
                it += 1
            }
        }
        self.buffered_readings = 0
        if not self.current and self.was_reset {
            self.was_reset = false
            self.current = true
        }
    }

    pub fn reset(self) -> void {
        self.deactivate()
        self.grid.reset_maps()
        self.was_reset = true
        self.activate()
    }

    pub fn deactivate(self) -> void { self.buffer = [] }

    pub fn activate(self) -> void { self.buffer = [] }
}
