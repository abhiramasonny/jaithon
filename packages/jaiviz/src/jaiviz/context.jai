#: What every display shares: the ROS node, the tf2 buffer fed from `/tf` and `/tf_static`, the scene,
#: the fixed frame, the shared unit meshes, and the per-frame text labels and pickable objects.
from jairos import Node
from jairos.tf2.ros import TransformListener
from jairos.tf2 import BufferCore, TransformException, stamp_ns
from std.render import Scene
from jaiviz.geom import Shapes, identity, msg_transform_matrix

#: A text label anchored at a point in the fixed frame, drawn facing the viewer.
pub class Label {
    pub let x: float
    pub let y: float
    pub let z: float
    pub let text: str
    pub let color: int
    pub let size: int
    pub let meters: float

    #: `text` at `(x, y, z)` in `color` (0xAARRGGBB) at glyph scale `size`, or `meters` tall in the
    #: world when `meters` is positive.
    pub fn init(
        self,
        x: float,
        y: float,
        z: float,
        text: str,
        color: int = 0xFFFFFFFF,
        size: int = 1,
        meters: float = 0.0
    ) {
        self.x = x
        self.y = y
        self.z = z
        self.text = text
        self.color = color
        self.size = size
        self.meters = meters
    }
}

#: Something the Select, Focus and Interact tools can hit: a sphere around `center` in the fixed
#: frame, owned by a display, with properties to show.
pub class Pickable {
    pub let display: str
    pub let name: str
    pub let center: list[float]
    pub let radius: float
    pub let props: dict[str, str]
    pub let handle: any

    #: An object `name` of `display` around `center` with `radius`.
    pub fn init(
        self,
        display: str,
        name: str,
        center: list[float],
        radius: float,
        props: dict[str, str] = {},
        handle: any = null
    ) {
        self.display = display
        self.name = name
        self.center = center
        self.radius = radius
        self.props = props
        self.handle = handle
    }
}

#: The state displays read and write each frame.
pub class VizContext {
    pub let node: Node
    pub let tf: BufferCore
    pub let listener: TransformListener
    pub let scene: Scene
    pub let shapes: Shapes
    pub var fixed_frame: str
    pub var now_ns: int
    pub var labels: list[Label]
    pub var pickables: list[Pickable]
    pub var frame_count: int
    pub var last_error: str
    pub var width: int
    pub var height: int
    pub var panel_bottom: int
    var _cache: dict[str, list[float]]

    #: A context for `node` drawing into `scene`, with `fixed_frame` as the world.
    pub fn init(self, node: Node, scene: Scene, fixed_frame: str = "map") {
        self.node = node
        self.scene = scene
        self.tf = BufferCore()
        self.listener = TransformListener(self.tf, node)
        self.shapes = Shapes()
        self.fixed_frame = fixed_frame
        self.now_ns = node.get_clock().now_ns()
        self.labels = []
        self.pickables = []
        self.frame_count = 0
        self.last_error = ""
        self.width = 0
        self.height = 0
        self.panel_bottom = 0
        self._cache = {}
    }

    #: Start a frame: read the clock and drop last frame's labels and pickables.
    pub fn begin_frame(self) -> void {
        self._cache = {}
        self.now_ns = self.node.get_clock().now_ns()
        self.labels = []
        self.pickables = []
        self.frame_count += 1
    }

    #: The pose of `frame` in the fixed frame at `stamp` nanoseconds (0 means latest), as a row-major
    #: matrix, falling back to the latest transform when `stamp` is outside the buffer. Throws
    #: `TransformException` with tf2's message when the frames are not connected.
    pub fn frame_matrix(self, frame: str, stamp: int = 0) -> list[float] {
        let source = if frame.len() == 0 { self.fixed_frame } else { frame }
        if source == self.fixed_frame or source == "/" + self.fixed_frame { return identity() }
        let key = f"{source}@{stamp}"
        let hit = self._cache.get(key)
        if hit is not null { return hit }
        let m = self._lookup(source, stamp)
        self._cache[key] = m
        return m
    }

    fn _lookup(self, source: str, stamp: int) -> list[float] {
        if not self.tf.frame_exists(self.fixed_frame) {
            throw TransformException(f"Fixed frame [{self.fixed_frame}] does not exist")
        }
        if stamp != 0 {
            try {
                let t = self.tf.lookup_transform(self.fixed_frame, source, stamp)
                return msg_transform_matrix(t.transform)
            } catch e: TransformException {
                if not self.tf.frame_exists(source) {
                    throw TransformException(f"Frame [{source}] does not exist")
                }
            }
        }
        if not self.tf.frame_exists(source) {
            throw TransformException(f"Frame [{source}] does not exist")
        }
        let t = self.tf.lookup_transform(self.fixed_frame, source, 0)
        return msg_transform_matrix(t.transform)
    }

    #: `frame_matrix` for a message header, or null with the error text in `error`.
    pub fn header_matrix(self, header: any) -> list[float]? {
        try {
            return self.frame_matrix(header.frame_id, stamp_ns(header.stamp))
        } catch e: TransformException {
            self.last_error = e.message
            return null
        }
    }

    #: Reserve a `w` by `h` image panel stacked up from the bottom-right corner; returns its top-left.
    pub fn take_panel(self, w: int, h: int) -> list[int] {
        let y = self.panel_bottom - h - 8
        self.panel_bottom = y
        return [self.width - w - 8, y]
    }

    #: Add a text label for this frame.
    pub fn label(self, l: Label) -> void { self.labels.push(l) }

    #: Add a pickable object for this frame.
    pub fn pickable(self, p: Pickable) -> void { self.pickables.push(p) }
}
