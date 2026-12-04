#: Camera models for std.render: pinhole intrinsics with plumb-bob distortion, poses in the ROS body
#: frame (X forward, Y left, Z up), the view a renderer draws from, and an orbit controller.
from std.linalg import quat, transform, vec3
import std.math

#: Pinhole intrinsics in pixels, OpenCV conventions (pixel centers at integer coordinates), with
#: plumb-bob (radtan) distortion `k1 k2 p1 p2 k3`.
#:
#: ```
#: let k = Intrinsics(640, 480, 500.0, 500.0, 319.5, 239.5)
#: k.project(vec3(2.0, 0.0, 0.0))    # [319.5, 239.5]
#: ```
pub class Intrinsics {
    pub var width: int
    pub var height: int
    pub var fx: float
    pub var fy: float
    pub var cx: float
    pub var cy: float
    pub var k1: float
    pub var k2: float
    pub var p1: float
    pub var p2: float
    pub var k3: float

    #: Intrinsics for a `width` by `height` image; distortion defaults to none.
    pub fn init(
        self,
        width: int,
        height: int,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        k1: float = 0.0,
        k2: float = 0.0,
        p1: float = 0.0,
        p2: float = 0.0,
        k3: float = 0.0
    ) {
        if width <= 0 or height <= 0 {
            throw ValueError(f"image size must be positive, got {width}x{height}")
        }
        if fx <= 0.0 or fy <= 0.0 { throw ValueError("focal lengths must be positive") }
        self.width = width
        self.height = height
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.k1 = k1
        self.k2 = k2
        self.p1 = p1
        self.p2 = p2
        self.k3 = k3
    }

    #: Square pixels with a horizontal field of view of `hfov` radians, centered principal point.
    pub static fn from_fov(width: int, height: int, hfov: float) -> Intrinsics {
        let f = width / 2.0 / math.tan(hfov / 2.0)
        return Intrinsics(width, height, f, f, (width - 1) / 2.0, (height - 1) / 2.0)
    }

    #: Whether any distortion coefficient is nonzero.
    pub fn distorted(self) -> bool {
        return self.k1 != 0.0 or
            self.k2 != 0.0 or
            self.p1 != 0.0 or
            self.p2 != 0.0 or
            self.k3 != 0.0
    }

    #: The horizontal field of view in radians.
    pub fn hfov(self) -> float { return 2.0 * math.atan2(self.width / 2.0, self.fx) }

    #: Normalized image coordinates `[x, y]` moved by the plumb-bob model.
    pub fn distort(self, x: float, y: float) -> list[float] {
        let r2 = x * x + y * y
        let radial = 1.0 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
        let dx = 2.0 * self.p1 * x * y + self.p2 * (r2 + 2.0 * x * x)
        let dy = self.p1 * (r2 + 2.0 * y * y) + 2.0 * self.p2 * x * y
        return [x * radial + dx, y * radial + dy]
    }

    #: The pixel `[u, v]` a point in the camera body frame lands on, or null behind the camera.
    pub fn project(self, p: vec3) -> list[float]? {
        let z = p.x
        if z <= 0.0 { return null }
        let d = self.distort(-p.y / z, -p.z / z)
        return [self.fx * d[0] + self.cx, self.fy * d[1] + self.cy]
    }

    #: The pixel a world point lands on for a camera at `pose` (body to world), or null.
    pub fn project_world(self, pose: transform, p: vec3) -> list[float]? {
        return self.project(pose.inverse().apply(p))
    }

    #: The unit ray in the body frame through undistorted pixel `(u, v)`.
    pub fn ray(self, u: float, v: float) -> vec3 {
        let x = (u - self.cx) / self.fx
        let y = (v - self.cy) / self.fy
        return vec3(1.0, -x, -y).normalized()
    }
}

#: The row-major 4x4 of a pose (body to world), as 16 floats.
pub fn pose16(t: transform) -> list[float] {
    let q = t.q
    let x = q.x
    let y = q.y
    let z = q.z
    let w = q.w
    return [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        t.p.x,
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        t.p.y,
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
        t.p.z,
        0.0,
        0.0,
        0.0,
        1.0,
    ]
}

#: The unit quaternion of a rotation matrix given by its columns.
pub fn quat_from_columns(c0: vec3, c1: vec3, c2: vec3) -> quat {
    let trace = c0.x + c1.y + c2.z
    if trace > 0.0 {
        let s = (trace + 1.0) ** 0.5 * 2.0
        return quat((c1.z - c2.y) / s, (c2.x - c0.z) / s, (c0.y - c1.x) / s, 0.25 * s).normalized()
    }
    if c0.x > c1.y and c0.x > c2.z {
        let s = (1.0 + c0.x - c1.y - c2.z) ** 0.5 * 2.0
        return quat(0.25 * s, (c1.x + c0.y) / s, (c2.x + c0.z) / s, (c1.z - c2.y) / s).normalized()
    }
    if c1.y > c2.z {
        let s = (1.0 + c1.y - c0.x - c2.z) ** 0.5 * 2.0
        return quat((c1.x + c0.y) / s, 0.25 * s, (c2.y + c1.z) / s, (c2.x - c0.z) / s).normalized()
    }
    let s = (1.0 + c2.z - c0.x - c1.y) ** 0.5 * 2.0
    return quat((c2.x + c0.z) / s, (c2.y + c1.z) / s, 0.25 * s, (c0.y - c1.x) / s).normalized()
}

#: The pose at `eye` whose body X axis points at `target`, keeping Z as close to `up` as it can.
pub fn look_at(eye: vec3, target: vec3, up: vec3 = vec3(0.0, 0.0, 1.0)) -> transform {
    let fwd = (target - eye).normalized()
    var left = up.cross(fwd)
    if left.length() < 1e-6 { left = vec3(0.0, 1.0, 0.0).cross(fwd) }
    left = left.normalized()
    let top = fwd.cross(left)
    return transform(quat_from_columns(fwd, left, top), eye)
}

#: Number of floats in the view record the render primitives take.
pub const VIEW_FLOATS: int = 33

#: The view record: pose, intrinsics, clip range, exposure, distortion, size, projection and samples.
pub fn view_record(
    pose: transform,
    k: Intrinsics,
    near: float,
    far: float,
    exposure: float = 1.0,
    ortho_height: float = 0.0,
    samples: int = 4
) -> list[float] {
    var out = pose16(pose)
    out.extend(
        [k.fx, k.fy, k.cx, k.cy, near, far, ortho_height, exposure, k.k1, k.k2, k.k3, k.p1, k.p2]
    )
    out.extend([float(k.width), float(k.height), if ortho_height > 0.0 {
        1.0
    } else {
        0.0
    }, float(samples)])
    return out
}

#: A viewpoint for a window or offscreen target: a pose, a vertical field of view (or an orthographic
#: height when `ortho_height > 0`), clip distances and exposure.
pub class Camera {
    pub var pose: transform
    pub var fov_y: float
    pub var near: float
    pub var far: float
    pub var ortho_height: float
    pub var exposure: float
    pub var lens: Intrinsics?

    #: A perspective camera with vertical field of view `fov_y` radians.
    pub fn init(
        self,
        pose: transform = transform(),
        fov_y: float = 0.9,
        near: float = 0.05,
        far: float = 500.0,
        ortho_height: float = 0.0,
        exposure: float = 1.0
    ) {
        self.pose = pose
        self.fov_y = fov_y
        self.near = near
        self.far = far
        self.ortho_height = ortho_height
        self.exposure = exposure
        self.lens = null
    }

    #: Square-pixel intrinsics for a `width` by `height` target, or the pinhole part of `lens` when set.
    pub fn intrinsics(self, width: int, height: int) -> Intrinsics {
        let k = self.lens
        if k is not null { return Intrinsics(width, height, k.fx, k.fy, k.cx, k.cy) }
        let f = height / 2.0 / math.tan(self.fov_y / 2.0)
        return Intrinsics(width, height, f, f, (width - 1) / 2.0, (height - 1) / 2.0)
    }

    #: The view record for a `width` by `height` target.
    pub fn record(self, width: int, height: int, samples: int = 4) -> list[float] {
        return view_record(
            self.pose,
            self.intrinsics(width, height),
            self.near,
            self.far,
            self.exposure,
            self.ortho_height,
            samples
        )
    }
}

#: Mouse-driven orbit, pan and zoom around a target point, Z up: drag with the left button to
#: orbit, with the right or middle button to pan, scroll to zoom.
pub class OrbitCamera {
    pub var target: vec3
    pub var distance: float
    pub var yaw: float
    pub var pitch: float
    pub var camera: Camera
    var _drag: int
    var _lx: float
    var _ly: float

    #: An orbit `distance` meters from `target`, at `yaw` and `pitch` radians.
    pub fn init(
        self,
        target: vec3 = vec3(),
        distance: float = 8.0,
        yaw: float = 0.8,
        pitch: float = 0.45
    ) {
        self.target = target
        self.distance = distance
        self.yaw = yaw
        self.pitch = pitch
        self.camera = Camera()
        self._drag = -1
        self._lx = 0.0
        self._ly = 0.0
        self._update()
    }

    fn _update(self) -> void {
        let cp = math.cos(self.pitch)
        let off = vec3(cp * math.cos(self.yaw), cp * math.sin(self.yaw), math.sin(self.pitch)) *
            self.distance
        self.camera.pose = look_at(self.target + off, self.target)
    }

    #: Feed one mouse event: `kind` is "down", "up", "move" or "wheel"; `a`, `b` are the position or
    #: the wheel deltas and `button` the button for down and up.
    pub fn feed(self, kind: str, a: float, b: float, button: int = 0) -> void {
        if kind == "down" {
            self._drag = button
            self._lx = a
            self._ly = b
        } elif kind == "up" {
            self._drag = -1
        } elif kind == "move" and self._drag >= 0 {
            let dx = a - self._lx
            let dy = b - self._ly
            self._lx = a
            self._ly = b
            if self._drag == 0 {
                self.yaw -= dx * 0.008
                self.pitch = min(max(self.pitch + dy * 0.008, -1.5), 1.5)
            } else {
                let rot = self.camera.pose.q
                let scale = self.distance * 0.0015
                self.target = self.target + rot.rotate(vec3(0.0, dx * scale, dy * scale))
            }
        } elif kind == "wheel" {
            self.distance = min(max(self.distance * 0.9 ** b, 0.2), 5000.0)
        }
        self._update()
    }
}
