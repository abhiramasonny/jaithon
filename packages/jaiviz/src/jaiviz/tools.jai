#: RViz's tools: Interact, Move Camera, Select, Focus Camera, Measure, 2D Pose Estimate (`/initialpose`),
#: 2D Goal Pose (`/goal_pose`) and Publish Point (`/clicked_point`), with keyboard shortcuts.
from jairos import Node, QoS
from jairos.msg.geometry_msgs import Point, PointStamped, Pose, PoseStamped, PoseWithCovariance
from jairos.msg.geometry_msgs import PoseWithCovarianceStamped, Quaternion
from jairos.msg.std_msgs import Header
from jairos.tf2 import make_stamp
from std.gui.input import Key
from std.render import Material
import std.math
from jaiviz.context import Label
from jaiviz.geom import Batch, along_matrix

#: One tool: a name, a shortcut and mouse handling. `mouse` returns true when it used the event;
#: otherwise the view gets it.
pub class Tool {
    pub let name: str
    pub let shortcut: Key?

    #: A tool called `name` selected by `shortcut`.
    pub fn init(self, name: str, shortcut: Key? = null) {
        self.name = name
        self.shortcut = shortcut
    }

    #: Handle a mouse event in the 3D view.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool { return false }

    #: Per-frame work (previews).
    pub fn update(self, app: any) -> void { }

    #: Called when the tool stops being the active one.
    pub fn deactivate(self, app: any) -> void { }
}

#: Move Camera: every event goes to the view.
pub class MoveCameraTool extends Tool {
    #: The Move Camera tool.
    pub fn init(self) { super.init("Move Camera", Key.M) }
}

#: Interact: drags controls of interactive markers; anything else moves the camera.
pub class InteractTool extends Tool {
    var _grab: any

    #: The Interact tool.
    pub fn init(self) {
        self._grab = null
        super.init("Interact", Key.I)
    }

    #: Grab a control under the cursor, drag it, release it.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        if kind == "down" and button == 0 {
            let hit = app.pick(float(x), float(y), true)
            if hit is not null {
                let (p, point) = hit
                let h = p.handle
                if h is not null and h.is_control() {
                    self._grab = h
                    h.press(app, x, y, point)
                    return true
                }
            }
            return false
        }
        let g = self._grab
        if g is null { return false }
        if kind == "move" {
            g.drag(app, x, y)
            return true
        }
        if kind == "up" {
            g.release(app, x, y)
            self._grab = null
            return true
        }
        return false
    }
}

#: Select: a left click picks the object under the cursor and shows its properties.
pub class SelectTool extends Tool {
    #: The Select tool.
    pub fn init(self) { super.init("Select", Key.S) }

    #: Pick on left click.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        if button != 0 { return false }
        if kind == "down" {
            let hit = app.pick(float(x), float(y))
            app.selection = if hit is null { null } else { hit[0] }
            return true
        }
        return kind == "up"
    }
}

#: Focus Camera: a left click moves the view's focal point to what was clicked (or the ground).
pub class FocusTool extends Tool {
    #: The Focus Camera tool.
    pub fn init(self) { super.init("Focus", Key.F) }

    #: Focus on left click.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        if button != 0 { return false }
        if kind == "down" {
            let hit = app.pick(float(x), float(y))
            if hit is not null {
                app.view.focal = hit[0].center
            } else {
                let g = app.view.ground_point(float(x), float(y), app.width, app.height)
                if g is not null { app.view.focal = g }
            }
            return true
        }
        return kind == "up"
    }
}

#: Measure: two clicks on the ground plane (or objects) report the distance between them.
pub class MeasureTool extends Tool {
    pub var start: list[float]?
    pub var end: list[float]?

    #: The Measure tool.
    pub fn init(self) {
        self.start = null
        self.end = null
        super.init("Measure", Key.N)
    }

    #: Set the start, then the end.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        if button != 0 or kind != "down" { return kind == "up" and button == 0 }
        let hit = app.pick(float(x), float(y))
        let p = if hit is not null {
            hit[1]
        } else {
            app.view.ground_point(float(x), float(y), app.width, app.height)
        }
        if p is null { return true }
        if self.start is null or self.end is not null {
            self.start = p
            self.end = null
        } else {
            self.end = p
        }
        return true
    }

    #: The measured distance in meters, or -1 before two points are set.
    pub fn distance(self) -> float {
        let a = self.start
        let b = self.end
        if a is null or b is null { return -1.0 }
        return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
    }

    #: Label the measurement.
    pub fn update(self, app: any) -> void {
        let a = self.start
        let b = self.end
        if a is null or b is null { return }
        app.ctx.label(
            Label(
                (a[0] + b[0]) / 2.0,
                (a[1] + b[1]) / 2.0,
                (a[2] + b[2]) / 2.0,
                f"{self.distance():.3f} m",
                0xFFFFFF00,
                2
            )
        )
    }
}

#: 2D Pose Estimate and 2D Goal Pose: press on the ground for the position, drag for the heading,
#: release to publish.
pub class PoseTool extends Tool {
    pub let topic: str
    pub let estimate: bool
    pub var published: int
    var _pub: any
    var _at: list[float]?
    var _yaw: float
    var _preview: Batch?

    #: The tool publishing on `topic`: `PoseWithCovarianceStamped` when `estimate`, else `PoseStamped`.
    pub fn init(self, node: Node, topic: str, estimate: bool) {
        self.topic = topic
        self.estimate = estimate
        self.published = 0
        self._at = null
        self._yaw = 0.0
        self._preview = null
        self._pub = if estimate {
            node.publisher(PoseWithCovarianceStamped, topic, qos: QoS.reliable(10))
        } else {
            node.publisher(PoseStamped, topic, qos: QoS.reliable(10))
        }
        super.init(if estimate {
            "2D Pose Estimate"
        } else {
            "2D Goal Pose"
        }, if estimate {
            Key.P
        } else {
            Key.G
        })
    }

    #: Press, drag, release.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        if kind == "down" {
            if button != 0 { return false }
            self._at = app.view.ground_point(float(x), float(y), app.width, app.height)
            self._yaw = 0.0
            return true
        }
        let at = self._at
        if at is null { return false }
        let g = app.view.ground_point(float(x), float(y), app.width, app.height)
        if g is not null {
            let dx = g[0] - at[0]
            let dy = g[1] - at[1]
            if dx * dx + dy * dy > 1e-8 { self._yaw = math.atan2(dy, dx) }
        }
        if kind == "up" {
            self.publish(app, at[0], at[1], self._yaw)
            self._at = null
            app.tools.finish(app)
        }
        return true
    }

    #: Publish a pose at `(x, y)` with heading `yaw` in the fixed frame.
    pub fn publish(self, app: any, x: float, y: float, yaw: float) -> void {
        let header = Header(make_stamp(app.ctx.now_ns), app.ctx.fixed_frame)
        let pose = Pose(
            Point(x, y, 0.0),
            Quaternion(0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))
        )
        if self.estimate {
            var cov = [0.0] * 36
            cov[0] = 0.25
            cov[7] = 0.25
            cov[35] = 0.06853891945200942
            self._pub.publish(PoseWithCovarianceStamped(header, PoseWithCovariance(pose, cov)))
        } else {
            self._pub.publish(PoseStamped(header, pose))
        }
        self.published += 1
    }

    #: Draw the arrow being dragged.
    pub fn update(self, app: any) -> void {
        var b = self._preview
        if b is null {
            b = Batch(
                app.scene,
                app.ctx.shapes.cylinder,
                Material([1.0, 1.0, 1.0, 1.0], unlit: true, cast_shadows: false),
                2
            )
            self._preview = b
        }
        let preview = b ?? (throw RuntimeError("no preview"))
        preview.clear()
        let at = self._at
        if at is not null {
            let dx = math.cos(self._yaw)
            let dy = math.sin(self._yaw)
            let color = if self.estimate { [0.2, 1.0, 0.2] } else { [1.0, 0.25, 0.9] }
            preview.push(
                along_matrix(
                    at[0] + dx * 0.5,
                    at[1] + dy * 0.5,
                    at[2] + 0.02,
                    dx,
                    dy,
                    0.0,
                    0.08,
                    0.08
                ),
                color[0],
                color[1],
                color[2],
                1.0
            )
        }
        preview.commit()
    }
}

#: Publish Point: a click publishes the point under the cursor (object or ground) as `PointStamped`.
pub class PublishPointTool extends Tool {
    pub let topic: str
    pub var published: int
    var _pub: any

    #: The tool publishing on `topic`.
    pub fn init(self, node: Node, topic: str = "/clicked_point") {
        self.topic = topic
        self.published = 0
        self._pub = node.publisher(PointStamped, topic, qos: QoS.reliable(10))
        super.init("Publish Point", Key.C)
    }

    #: Publish on left click.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        if button != 0 { return false }
        if kind != "down" { return kind == "up" }
        let hit = app.pick(float(x), float(y))
        let p = if hit is not null {
            hit[1]
        } else {
            app.view.ground_point(float(x), float(y), app.width, app.height)
        }
        if p is null { return true }
        let header = Header(make_stamp(app.ctx.now_ns), app.ctx.fixed_frame)
        self._pub.publish(PointStamped(header, Point(p[0], p[1], p[2])))
        self.published += 1
        return true
    }
}

#: The tool bar: every tool, the active one, and the default (Interact) to fall back to.
pub class ToolManager {
    pub var tools: list[Tool]
    pub var active: int
    let _node: Node

    #: The standard tools for `node`.
    pub fn init(self, node: Node) {
        self._node = node
        self.tools = [
            InteractTool(),
            MoveCameraTool(),
            SelectTool(),
            FocusTool(),
            MeasureTool(),
            PoseTool(node, "/initialpose", true),
            PoseTool(node, "/goal_pose", false),
            PublishPointTool(node, "/clicked_point"),
        ]
        self.active = 0
    }

    #: Publish the tool called `name` ("2D Pose Estimate", "2D Goal Pose" or "Publish Point") on `topic`.
    pub fn set_topic(self, name: str, topic: str) -> void {
        for (i, t) in self.tools.enumerate() {
            if t.name != name { continue }
            if name == "Publish Point" {
                self.tools[i] = PublishPointTool(self._node, topic)
            } else {
                self.tools[i] = PoseTool(self._node, topic, name == "2D Pose Estimate")
            }
        }
    }

    #: The topic of the tool called `name`, or "".
    pub fn topic_of(self, name: str) -> str {
        let t = self.find(name)
        if t is null { return "" }
        let tool: any = t
        return tool.topic
    }

    #: The active tool.
    pub fn current(self) -> Tool { return self.tools[self.active] }

    #: The tool called `name`, or null.
    pub fn find(self, name: str) -> Tool? {
        for t in self.tools {
            if t.name == name { return t }
        }
        return null
    }

    #: Make the tool called `name` active.
    pub fn select(self, app: any, name: str) -> void {
        for (i, t) in self.tools.enumerate() {
            if t.name == name {
                self.current().deactivate(app)
                self.active = i
                return
            }
        }
        throw ValueError(f"no tool named {name}")
    }

    #: Go back to the default tool after a one-shot tool finishes.
    pub fn finish(self, app: any) -> void { self.active = 0 }

    #: Select the tool bound to `key`.
    pub fn shortcut(self, app: any, key: Key) -> void {
        for (i, t) in self.tools.enumerate() {
            if t.shortcut == key { self.active = i }
        }
    }

    #: Route a mouse event to the active tool.
    pub fn mouse(self, app: any, kind: str, x: int, y: int, button: int) -> bool {
        return self.current().mouse(app, kind, x, y, button)
    }

    #: Per-frame tool work.
    pub fn update(self, app: any) -> void {
        for t in self.tools { t.update(app) }
    }
}
