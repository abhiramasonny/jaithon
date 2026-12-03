#: View controllers: RViz's Orbit (left drag orbits, middle or shift drag pans, right drag and the
#: wheel zoom) and TopDownOrtho (looking down the fixed frame's Z axis), plus picking rays.
from std.linalg import quat, transform, vec3
from std.render import Camera, look_at
import std.math

#: The camera the 3D view draws from, steered by the mouse.
pub class ViewController {
    pub var kind: str
    pub var focal: list[float]
    pub var distance: float
    pub var yaw: float
    pub var pitch: float
    pub var scale: float
    pub var angle: float
    pub var fov_y: float
    pub var near: float
    var _drag: int
    var _lx: float
    var _ly: float
    var _shift: bool

    #: An orbit view `distance` meters from `focal`, at `yaw` and `pitch` radians.
    pub fn init(
        self,
        kind: str = "Orbit",
        focal: list[float] = [0.0, 0.0, 0.0],
        distance: float = 10.0,
        yaw: float = 0.785,
        pitch: float = 0.785
    ) {
        self.kind = kind
        self.focal = focal
        self.distance = distance
        self.yaw = yaw
        self.pitch = pitch
        self.scale = 10.0
        self.angle = 0.0
        self.fov_y = 0.785
        self.near = 0.01
        self._drag = -1
        self._lx = 0.0
        self._ly = 0.0
        self._shift = false
    }

    #: Whether the view is orthographic (TopDownOrtho).
    pub fn ortho(self) -> bool { return self.kind == "TopDownOrtho" }

    #: The camera for this view.
    pub fn camera(self) -> Camera {
        let f = vec3(self.focal[0], self.focal[1], self.focal[2])
        if self.ortho() {
            let height = 50.0
            let up = vec3(math.cos(self.angle), math.sin(self.angle), 0.0)
            let pose = look_at(f + vec3(0.0, 0.0, height), f, up)
            return Camera(pose, near: 0.01, far: 1000.0, ortho_height: self.scale)
        }
        let cp = math.cos(self.pitch)
        let off = vec3(cp * math.cos(self.yaw), cp * math.sin(self.yaw), math.sin(self.pitch)) *
            self.distance
        return Camera(look_at(f + off, f), fov_y: self.fov_y, near: self.near, far: 2000.0)
    }

    #: The eye position in the fixed frame.
    pub fn eye(self) -> list[float] {
        let p = self.camera().pose.p
        return [p.x, p.y, p.z]
    }

    #: Feed a mouse event: `kind` is "down", "up", "move" or "wheel"; `a`, `b` are the position (or the
    #: wheel deltas); `button` 0 left, 1 right, 2 middle; `shift` pans with the left button.
    pub fn feed(
        self,
        kind: str,
        a: float,
        b: float,
        button: int = 0,
        shift: bool = false,
        height: int = 1080
    ) -> void {
        if kind == "down" {
            self._drag = button
            self._shift = shift
            self._lx = a
            self._ly = b
        } elif kind == "up" {
            self._drag = -1
        } elif kind == "move" and self._drag >= 0 {
            let dx = a - self._lx
            let dy = b - self._ly
            self._lx = a
            self._ly = b
            let pan = self._drag == 2 or self._drag == 0 and self._shift
            if self._drag == 1 {
                self.zoom(dy * 0.02)
            } elif pan {
                self.pan(dx, dy, height)
            } elif self.ortho() {
                self.angle += dx * 0.005
            } else {
                self.yaw -= dx * 0.005
                self.pitch = min(max(self.pitch + dy * 0.005, -1.57), 1.57)
            }
        } elif kind == "wheel" {
            self.zoom(-b * 0.1)
        }
    }

    #: Zoom by `amount` (positive moves away).
    pub fn zoom(self, amount: float) -> void {
        let k = math.exp(amount)
        if self.ortho() {
            self.scale = min(max(self.scale * k, 0.05), 10000.0)
        } else {
            self.distance = min(max(self.distance * k, 0.01), 10000.0)
        }
    }

    #: Move the focal point by `(dx, dy)` pixels in the image plane of a `height` pixel view.
    pub fn pan(self, dx: float, dy: float, height: int) -> void {
        let cam = self.camera()
        let per_pixel = if self.ortho() {
            self.scale / height
        } else {
            2.0 * self.distance * math.tan(self.fov_y / 2.0) / height
        }
        let move = cam.pose.q.rotate(vec3(0.0, dx * per_pixel, dy * per_pixel))
        self.focal = [self.focal[0] + move.x, self.focal[1] + move.y, self.focal[2] + move.z]
    }

    #: The pixel `[u, v]` a fixed-frame point lands on in a `width` by `height` view, or null behind
    #: the camera.
    pub fn project(self, x: float, y: float, z: float, width: int, height: int) -> list[float]? {
        let cam = self.camera()
        let k = cam.intrinsics(width, height)
        let local = cam.pose.inverse().apply(vec3(x, y, z))
        if self.ortho() {
            let s = height / self.scale
            return [k.cx - local.y * s, k.cy - local.z * s]
        }
        return k.project(local)
    }

    #: The ray through pixel `(u, v)` as `(origin, unit direction)` in the fixed frame.
    pub fn ray(
        self,
        u: float,
        v: float,
        width: int,
        height: int
    ) -> tuple[list[float], list[float]] {
        let cam = self.camera()
        let k = cam.intrinsics(width, height)
        if self.ortho() {
            let s = self.scale / height
            let o = cam.pose.apply(vec3(0.0, -(u - k.cx) * s, -(v - k.cy) * s))
            let d = cam.pose.q.rotate(vec3(1.0, 0.0, 0.0))
            return ([o.x, o.y, o.z], [d.x, d.y, d.z])
        }
        let d = cam.pose.q.rotate(k.ray(u, v))
        let o = cam.pose.p
        return ([o.x, o.y, o.z], [d.x, d.y, d.z])
    }

    #: Where the ray through pixel `(u, v)` meets the plane z = `z0` of the fixed frame, or null.
    pub fn ground_point(
        self,
        u: float,
        v: float,
        width: int,
        height: int,
        z0: float = 0.0
    ) -> list[float]? {
        let (o, d) = self.ray(u, v, width, height)
        if math.fabs(d[2]) < 1e-9 { return null }
        let t = (z0 - o[2]) / d[2]
        if t < 0.0 { return null }
        return [o[0] + d[0] * t, o[1] + d[1] * t, z0]
    }
}
