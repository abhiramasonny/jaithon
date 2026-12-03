#: Headless test rig for jaiviz: a hermetic app on a manual clock, a publisher node beside it,
#: static transforms, and pixel probes on the rendered frame.
from jairos import Context, Node, QoS, TimeSource
from jairos.msg.geometry_msgs import Quaternion, Transform, TransformStamped, Vector3
from jairos.msg.std_msgs import Header
from jairos.msg.tf2_msgs import TFMessage
from jairos.tf2 import make_stamp
from std.gpu.launch import array
from std.render import is_available
from jaiviz import VizApp
import std.math as math

#: Whether the GPU tests can run here.
pub fn gpu() -> bool { return is_available() }

#: A test rig: an app (panels hidden) and a publisher node sharing a manual-clock context.
pub class Rig {
    pub let ctx: Context
    pub let app: VizApp
    pub let node: Node
    pub var pixels: array[any]?
    var _pubs: dict[str, any]

    #: A `width` by `height` rig with `fixed_frame`.
    pub fn init(self, width: int = 320, height: int = 240, fixed_frame: str = "map") {
        self.ctx = Context(args: [], time: TimeSource.manual_at(5_000_000_000))
        self.app = VizApp(width, height, fixed_frame: fixed_frame, context: self.ctx)
        self.app.show_panels = false
        self.node = Node("rig", context: self.ctx, start_parameter_event_publisher: false)
        self.app.executor.add_node(self.node)
        self.pixels = null
        self._pubs = {}
    }

    #: The publisher of `msg_type` on `topic` (made once).
    pub fn publisher(self, msg_type: any, topic: str, qos: QoS? = null) -> any {
        let hit = self._pubs.get(topic)
        if hit is not null { return hit }
        let p = self.node.publisher(msg_type, topic, qos: qos ?? QoS.reliable(100))
        self._pubs[topic] = p
        return p
    }

    #: Publish `child` at `(x, y, z)` with yaw `yaw` in `parent` on `/tf_static`.
    pub fn static_tf(
        self,
        parent: str,
        child: str,
        x: float,
        y: float,
        z: float,
        yaw: float = 0.0
    ) -> void {
        let t = TransformStamped(Header(make_stamp(0), parent), child)
        t.transform = Transform(
            Vector3(x, y, z),
            Quaternion(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        )
        self.publisher(TFMessage, "/tf_static", QoS.latched(100)).publish(TFMessage([t]))
    }

    #: Advance the clock by `ms` milliseconds.
    pub fn advance(self, ms: int) -> void { self.ctx.domain.time.advance(ms * 1_000_000) }

    #: Render `n` frames (waiting for the GPU) and capture the last.
    pub fn render(self, n: int = 2) -> void {
        for _i in 0..n { self.app.frame([], wait: true) }
        self.pixels = self.app.capture()
    }

    #: The `[r, g, b]` at pixel `(x, y)` of the last capture.
    pub fn rgb(self, x: int, y: int) -> list[int] {
        let px = self.pixels ?? (throw RuntimeError("render first"))
        let v = px[y * self.app.width + x]
        return [v & 0xFF, v >> 8 & 0xFF, v >> 16 & 0xFF]
    }

    #: The pixel a fixed-frame point projects to, rounded.
    pub fn at(self, x: float, y: float, z: float) -> list[int] {
        let p = self.app.project(x, y, z) ?? (throw RuntimeError("point is behind the camera"))
        return [int(p[0] + 0.5), int(p[1] + 0.5)]
    }

    #: The `[r, g, b]` where the fixed-frame point `(x, y, z)` lands.
    pub fn rgb_at(self, x: float, y: float, z: float) -> list[int] {
        let p = self.at(x, y, z)
        return self.rgb(p[0], p[1])
    }

    #: Switch to RViz's TopDownOrtho view centered on `(x, y)`, `scale` meters tall.
    pub fn top_view(self, x: float = 0.0, y: float = 0.0, scale: float = 10.0) -> void {
        self.app.view.kind = "TopDownOrtho"
        self.app.view.focal = [x, y, 0.0]
        self.app.view.scale = scale
        self.app.view.angle = 0.0
    }

    #: Release the app.
    pub fn close(self) -> void {
        self.app.close()
        self.ctx.shutdown()
    }
}

#: Whether `c` is the 48 gray background, within `tol`.
pub fn is_background(c: list[int], tol: int = 8) -> bool {
    return abs(c[0] - 48) <= tol and abs(c[1] - 48) <= tol and abs(c[2] - 48) <= tol
}

#: Whether channel `k` of `c` beats both others by `margin`.
pub fn dominant(c: list[int], k: int, margin: int = 40) -> bool {
    for j in 0..3 {
        if j != k and c[k] < c[j] + margin { return false }
    }
    return true
}
