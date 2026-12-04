#: Sensor data for the obstacle and voxel layers: laser_geometry's projection, tf2_sensor_msgs' float32 cloud
#: transform, nav2's Observation and ObservationBuffer, and a small tf message filter that holds messages until
#: their transform is available.
from std.math import cos, sin, is_nan
from jairos.msg.sensor_msgs import LaserScan, PointCloud2, PointField
from jairos.msg.geometry_msgs import Point, TransformStamped
from jairos.time import Time, Duration
from jairos.tf2 import Transform, Vector3 as TfVector3

fn _f32(x: float) -> float { return __prim__.f32_round(x) }

#: A point cloud as three float32 coordinate lists, in `frame_id` at `stamp_ns`.
pub class Cloud {
    pub var xs: list[float]
    pub var ys: list[float]
    pub var zs: list[float]
    pub var frame_id: str
    pub var stamp_ns: int

    pub fn init(self, frame_id: str = "", stamp_ns: int = 0) {
        self.xs = []
        self.ys = []
        self.zs = []
        self.frame_id = frame_id
        self.stamp_ns = stamp_ns
    }

    pub fn size(self) -> int { return self.xs.len() }

    pub fn push(self, x: float, y: float, z: float) -> void {
        self.xs.push(x)
        self.ys.push(y)
        self.zs.push(z)
    }

    #: The x, y, z float32 fields of a PointCloud2 (little endian).
    pub static fn from_msg(msg: PointCloud2) -> Cloud {
        let c = Cloud(
            msg.header.frame_id,
            msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
        )
        var ox = -1
        var oy = -1
        var oz = -1
        for f in msg.fields {
            if f.name == "x" { ox = f.offset }
            if f.name == "y" { oy = f.offset }
            if f.name == "z" { oz = f.offset }
        }
        if ox < 0 or oy < 0 or oz < 0 { throw RuntimeError("Field x, y or z does not exist") }
        let n = msg.width * msg.height
        let step = msg.point_step
        for i in 0..n {
            let base = i * step
            let x: list[float] = __prim__.bytes_f32_le(msg.data, base + ox, 1)
            let y: list[float] = __prim__.bytes_f32_le(msg.data, base + oy, 1)
            let z: list[float] = __prim__.bytes_f32_le(msg.data, base + oz, 1)
            c.push(x[0], y[0], z[0])
        }
        return c
    }

    pub fn to_msg(self) -> PointCloud2 {
        let m = PointCloud2()
        m.header.frame_id = self.frame_id
        m.header.stamp.sec = self.stamp_ns // 1000000000
        m.header.stamp.nanosec = self.stamp_ns % 1000000000
        m.height = 1
        m.width = self.size()
        m.fields = [PointField("x", 0, 7, 1), PointField("y", 4, 7, 1), PointField("z", 8, 7, 1)]
        m.point_step = 12
        m.row_step = 12 * m.width
        var vals: list[any] = []
        for i in 0..self.size() {
            vals.push(self.xs[i])
            vals.push(self.ys[i])
            vals.push(self.zs[i])
        }
        m.data = __prim__.bytes_pack(0, f"{self.size() * 3}f", [vals])
        m.is_dense = false
        return m
    }
}

#: laser_geometry's projectLaser: double products cast to float32, kept where range_min <= r < cutoff.
pub fn project_laser(scan: LaserScan, range_cutoff: float = -1.0) -> Cloud {
    let c = Cloud(
        scan.header.frame_id,
        scan.header.stamp.sec * 1000000000 + scan.header.stamp.nanosec
    )
    let cutoff = if range_cutoff < 0.0 { scan.range_max } else { range_cutoff }
    let n = scan.ranges.len()
    for i in 0..n {
        let r = scan.ranges[i]
        if not is_nan(r) and r < cutoff and r >= scan.range_min {
            let a = scan.angle_min + float(i) * scan.angle_increment
            c.push(_f32(r * cos(a)), _f32(r * sin(a)), 0.0)
        }
    }
    return c
}

#: Eigen's float32 Affine3f(translation * quaternion) applied to every point (tf2_sensor_msgs doTransform).
pub fn transform_cloud(c: Cloud, t: TransformStamped) -> Cloud {
    let tx = _f32(t.transform.translation.x)
    let ty = _f32(t.transform.translation.y)
    let tz = _f32(t.transform.translation.z)
    let qw = _f32(t.transform.rotation.w)
    let qx = _f32(t.transform.rotation.x)
    let qy = _f32(t.transform.rotation.y)
    let qz = _f32(t.transform.rotation.z)
    let txx = _f32(2.0 * qx)
    let tyy2 = _f32(2.0 * qy)
    let tzz2 = _f32(2.0 * qz)
    let twx = _f32(txx * qw)
    let twy = _f32(tyy2 * qw)
    let twz = _f32(tzz2 * qw)
    let txx2 = _f32(txx * qx)
    let txy = _f32(tyy2 * qx)
    let txz = _f32(tzz2 * qx)
    let tyy = _f32(tyy2 * qy)
    let tyz = _f32(tzz2 * qy)
    let tzz = _f32(tzz2 * qz)
    let r00 = _f32(1.0 - _f32(tyy + tzz))
    let r01 = _f32(txy - twz)
    let r02 = _f32(txz + twy)
    let r10 = _f32(txy + twz)
    let r11 = _f32(1.0 - _f32(txx2 + tzz))
    let r12 = _f32(tyz - twx)
    let r20 = _f32(txz - twy)
    let r21 = _f32(tyz + twx)
    let r22 = _f32(1.0 - _f32(txx2 + tyy))
    let out = Cloud(t.header.frame_id, c.stamp_ns)
    for i in 0..c.size() {
        let x = c.xs[i]
        let y = c.ys[i]
        let z = c.zs[i]
        out.push(
            _f32(_f32(_f32(_f32(r00 * x) + _f32(r01 * y)) + _f32(r02 * z)) + tx),
            _f32(_f32(_f32(_f32(r10 * x) + _f32(r11 * y)) + _f32(r12 * z)) + ty),
            _f32(_f32(_f32(_f32(r20 * x) + _f32(r21 * y)) + _f32(r22 * z)) + tz)
        )
    }
    return out
}

#: One sensor reading in the global frame: origin, points and ranges.
pub class Observation {
    pub var origin: Point
    pub var cloud: Cloud
    pub var obstacle_max_range: float
    pub var obstacle_min_range: float
    pub var raytrace_max_range: float
    pub var raytrace_min_range: float

    pub fn init(
        self,
        origin: Point? = null,
        cloud: Cloud? = null,
        obstacle_max_range: float = 0.0,
        obstacle_min_range: float = 0.0,
        raytrace_max_range: float = 0.0,
        raytrace_min_range: float = 0.0
    ) {
        self.origin = origin ?? Point()
        self.cloud = cloud ?? Cloud()
        self.obstacle_max_range = obstacle_max_range
        self.obstacle_min_range = obstacle_min_range
        self.raytrace_max_range = raytrace_max_range
        self.raytrace_min_range = raytrace_min_range
    }
}

pub class ObservationBuffer {
    pub var tf: any
    pub var clock: any
    pub var logger: any
    pub var observation_keep_time_ns: int
    pub var expected_update_rate_ns: int
    pub var global_frame: str
    pub var sensor_frame: str
    pub var topic_name: str
    pub var min_obstacle_height: float
    pub var max_obstacle_height: float
    pub var obstacle_max_range: float
    pub var obstacle_min_range: float
    pub var raytrace_max_range: float
    pub var raytrace_min_range: float
    pub var tf_tolerance: float
    pub var last_updated_ns: int
    pub var observations: list[Observation]

    pub fn init(
        self,
        node: any,
        topic_name: str,
        observation_keep_time: float,
        expected_update_rate: float,
        min_obstacle_height: float,
        max_obstacle_height: float,
        obstacle_max_range: float,
        obstacle_min_range: float,
        raytrace_max_range: float,
        raytrace_min_range: float,
        tf: any,
        global_frame: str,
        sensor_frame: str,
        tf_tolerance: float
    ) {
        self.tf = tf
        self.clock = node.get_clock()
        self.logger = node.get_logger()
        self.observation_keep_time_ns = int(observation_keep_time * 1e9)
        self.expected_update_rate_ns = int(expected_update_rate * 1e9)
        self.global_frame = global_frame
        self.sensor_frame = sensor_frame
        self.topic_name = topic_name
        self.min_obstacle_height = min_obstacle_height
        self.max_obstacle_height = max_obstacle_height
        self.obstacle_max_range = obstacle_max_range
        self.obstacle_min_range = obstacle_min_range
        self.raytrace_max_range = raytrace_max_range
        self.raytrace_min_range = raytrace_min_range
        self.tf_tolerance = tf_tolerance
        self.last_updated_ns = self.clock.now().nanoseconds
        self.observations = []
    }

    #: Transform `cloud` to the global frame, keep points within the height band, and store it newest first.
    pub fn buffer_cloud(self, cloud: Cloud) -> void {
        let origin_frame = if self.sensor_frame == "" { cloud.frame_id } else { self.sensor_frame }
        var obs = Observation()
        try {
            let ot = self.tf.lookup_transform(self.global_frame, origin_frame, cloud.stamp_ns)
            let o = Transform.from_msg(ot.transform).apply_point(TfVector3(0.0, 0.0, 0.0))
            obs.origin = Point(x: o.x, y: o.y, z: o.z)
            obs.raytrace_max_range = self.raytrace_max_range
            obs.raytrace_min_range = self.raytrace_min_range
            obs.obstacle_max_range = self.obstacle_max_range
            obs.obstacle_min_range = self.obstacle_min_range
            let ct = self.tf.lookup_transform(self.global_frame, cloud.frame_id, cloud.stamp_ns)
            let g = transform_cloud(cloud, ct)
            let kept = Cloud(g.frame_id, cloud.stamp_ns)
            for i in 0..g.size() {
                let z = g.zs[i]
                if z <= self.max_obstacle_height and z >= self.min_obstacle_height {
                    kept.push(g.xs[i], g.ys[i], z)
                }
            }
            obs.cloud = kept
        } catch e: Error {
            self.logger.error(
                f"TF Exception that should never happen for sensor frame: {self.sensor_frame}, cloud frame: {cloud.frame_id}, {e.message}"
            )
            return
        }
        self.observations.insert(0, obs)
        self.last_updated_ns = self.clock.now().nanoseconds
        self.purge_stale_observations()
    }

    pub fn get_observations(self, out: list[Observation]) -> void {
        self.purge_stale_observations()
        for o in self.observations { out.push(o) }
    }

    pub fn purge_stale_observations(self) -> void {
        if self.observations.len() == 0 { return }
        if self.observation_keep_time_ns == 0 {
            self.observations = self.observations[:1]
            return
        }
        let now = self.clock.now().nanoseconds
        for (i, o) in self.observations.enumerate() {
            if now - o.cloud.stamp_ns > self.observation_keep_time_ns {
                self.observations = self.observations[:i]
                return
            }
        }
    }

    pub fn is_current(self) -> bool {
        if self.expected_update_rate_ns == 0 { return true }
        let dt = self.clock.now().nanoseconds - self.last_updated_ns
        let current = dt <= self.expected_update_rate_ns
        if not current {
            self.logger.warn(
                f"The {self.topic_name} observation buffer has not been updated for {float(dt) / 1e9:.2f} seconds, and it should be updated every {float(self.expected_update_rate_ns) / 1e9:.2f} seconds."
            )
        }
        return current
    }

    pub fn reset_last_updated(self) -> void { self.last_updated_ns = self.clock.now().nanoseconds }
}

fn _stamp_ns(msg: any) -> int {
    return msg.header.stamp.sec * 1000000000 + msg.header.stamp.nanosec
}

#: tf2_ros::MessageFilter: deliver a message once every target frame can be looked up at its stamp
#: (the newest `queue_size` messages wait; older ones are dropped).
pub class MessageFilter {
    pub var tf: any
    pub var targets: list[str]
    pub var queue_size: int
    pub var callback: any
    pub var queue: list[any]
    pub var dropped: int

    pub fn init(self, tf: any, target: str, queue_size: int, callback: any) {
        self.tf = tf
        self.targets = [target]
        self.queue_size = queue_size
        self.callback = callback
        self.queue = []
        self.dropped = 0
    }

    pub fn set_target_frames(self, targets: list[str]) -> void { self.targets = targets }

    pub fn clear(self) -> void { self.queue = [] }

    fn _ready(self, msg: any) -> bool {
        for t in self.targets {
            if not self.tf.can_transform(t, msg.header.frame_id, _stamp_ns(msg)) { return false }
        }
        return true
    }

    pub fn add(self, msg: any) -> void {
        self.queue.push(msg)
        if self.queue.len() > self.queue_size {
            self.queue = self.queue[1:]
            self.dropped += 1
        }
        self.flush()
    }

    pub fn flush(self) -> void {
        var keep: list[any] = []
        let pending = self.queue
        self.queue = []
        for m in pending {
            if self._ready(m) { self.callback(m) } else { keep.push(m) }
        }
        self.queue = keep + self.queue
    }
}
