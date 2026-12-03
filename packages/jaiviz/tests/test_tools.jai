#: Tools driven by synthetic mouse events on a headless app: 2D Goal Pose, 2D Pose Estimate and Publish
#: Point publish what the click means on the ground plane, Select and Focus pick objects, and the
#: Interact tool drags an interactive marker control and sends feedback.
from jairos.msg.geometry_msgs import Point, PointStamped, Pose, PoseStamped, PoseWithCovarianceStamped, Quaternion, Vector3
from jairos.msg.std_msgs import ColorRGBA, Header
from jairos.msg.visualization_msgs import InteractiveMarker, InteractiveMarkerControl, InteractiveMarkerFeedback
from jairos.msg.visualization_msgs import InteractiveMarkerUpdate, Marker
from jairos.tf2 import make_stamp
from std.gui import Event
from std.test import assert_eq, assert_near, assert_true
import std.math as math
from jaiviz.testing import Rig, gpu

class Inbox {
    pub var items: list[any]

    pub fn init(self) { self.items = [] }

    pub fn take(self, m: any) -> void { self.items.push(m) }
}

fn _click(rig: Rig, x: float, y: float, z: float) -> list[Event] {
    let p = rig.at(x, y, z)
    return [Event.MouseDown(0, p[0], p[1]), Event.MouseUp(0, p[0], p[1])]
}

fn test_goal_pose_tool_publishes_the_dragged_pose() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.view.distance = 8.0
    let inbox = Inbox()
    rig.node.subscribe(PoseStamped, "/goal_pose", inbox.take, qos: 10)
    rig.app.tools.select(rig.app, "2D Goal Pose")
    let a = rig.at(1.0, 2.0, 0.0)
    let b = rig.at(1.0, 3.0, 0.0)
    rig.app.frame(
        [Event.MouseDown(0, a[0], a[1]), Event.MouseMove(b[0], b[1]), Event.MouseUp(0, b[0], b[1])],
        wait: true
    )
    rig.render()
    assert_eq(inbox.items.len(), 1)
    let g: PoseStamped = inbox.items[0]
    assert_eq(g.header.frame_id, "map")
    assert_near(g.pose.position.x, 1.0, 0.03)
    assert_near(g.pose.position.y, 2.0, 0.03)
    let yaw = 2.0 * math.atan2(g.pose.orientation.z, g.pose.orientation.w)
    assert_near(yaw, math.PI / 2.0, 0.05)
    assert_eq(rig.app.tools.current().name, "Interact")
    rig.close()
}

fn test_pose_estimate_and_publish_point() -> void {
    if not gpu() { return }
    let rig = Rig()
    let poses = Inbox()
    let points = Inbox()
    rig.node.subscribe(PoseWithCovarianceStamped, "/initialpose", poses.take, qos: 10)
    rig.node.subscribe(PointStamped, "/clicked_point", points.take, qos: 10)
    rig.app.tools.select(rig.app, "2D Pose Estimate")
    let a = rig.at(-1.0, -0.5, 0.0)
    let b = rig.at(-2.0, -0.5, 0.0)
    rig.app.frame(
        [Event.MouseDown(0, a[0], a[1]), Event.MouseMove(b[0], b[1]), Event.MouseUp(0, b[0], b[1])],
        wait: true
    )
    rig.app.tools.select(rig.app, "Publish Point")
    rig.app.frame(_click(rig, 0.5, 1.5, 0.0), wait: true)
    rig.render()
    assert_eq(poses.items.len(), 1)
    let p: PoseWithCovarianceStamped = poses.items[0]
    assert_near(p.pose.pose.position.x, -1.0, 0.03)
    assert_near(
        math.fabs(2.0 * math.atan2(p.pose.pose.orientation.z, p.pose.pose.orientation.w)),
        math.PI,
        0.05
    )
    assert_near(p.pose.covariance[0], 0.25, 1e-9)
    assert_eq(points.items.len(), 1)
    let q: PointStamped = points.items[0]
    assert_near(q.point.x, 0.5, 0.03)
    assert_near(q.point.y, 1.5, 0.03)
    rig.close()
}

fn test_select_and_focus_pick_a_marker() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display("Marker")
    var m = Marker(Header(make_stamp(0), "map"), "picks", 7, Marker.SPHERE, Marker.ADD)
    m.pose = Pose(Point(1.5, -1.0, 0.5), Quaternion())
    m.scale = Vector3(0.6, 0.6, 0.6)
    m.color = ColorRGBA(0.2, 0.9, 0.2, 1.0)
    rig.publisher(Marker, "/visualization_marker").publish(m)
    rig.render()
    rig.app.tools.select(rig.app, "Select")
    rig.app.frame(_click(rig, 1.5, -1.0, 0.5), wait: true)
    let s = rig.app.selection ?? (throw RuntimeError("nothing selected"))
    assert_eq(s.name, "picks/7")
    assert_eq(s.props["ns"], "picks")
    rig.app.frame(_click(rig, -3.0, 3.0, 0.0), wait: true)
    assert_true(rig.app.selection is null, "clicking empty space clears the selection")
    rig.app.tools.select(rig.app, "Focus")
    rig.app.frame(_click(rig, 1.5, -1.0, 0.5), wait: true)
    assert_near(rig.app.view.focal[0], 1.5, 1e-6)
    assert_near(rig.app.view.focal[1], -1.0, 1e-6)
    rig.close()
}

fn test_interact_drags_a_move_axis_control() -> void {
    if not gpu() { return }
    let rig = Rig()
    let d: any = rig.app.add_display("InteractiveMarkers", props: {"topic_ns": "/im"})
    let feedback = Inbox()
    rig.node.subscribe(InteractiveMarkerFeedback, "/im/feedback", feedback.take, qos: 100)
    var im = InteractiveMarker(
        Header(make_stamp(0), "map"),
        Pose(Point(0.0, 0.0, 0.5), Quaternion()),
        "box",
        "",
        1.0
    )
    im.controls = [
        InteractiveMarkerControl(
            "move_x",
            Quaternion(),
            0,
            InteractiveMarkerControl.MOVE_AXIS
        ),
    ]
    rig.publisher(InteractiveMarkerUpdate, "/im/update").publish(
        InteractiveMarkerUpdate("s", 1, InteractiveMarkerUpdate.UPDATE, [im])
    )
    rig.app.view.distance = 5.0
    rig.render()
    let a = rig.at(0.65, 0.0, 0.5)
    let b = rig.at(1.15, 0.0, 0.5)
    rig.app.frame([Event.MouseDown(0, a[0], a[1])], wait: true)
    rig.app.frame([Event.MouseMove(b[0], b[1])], wait: true)
    rig.app.frame([Event.MouseUp(0, b[0], b[1])], wait: true)
    rig.render()
    assert_near(d.markers["box"].pose.position.x, 0.5, 0.03)
    assert_near(d.markers["box"].pose.position.y, 0.0, 1e-6)
    var kinds: list[int] = [f.event_type for f in feedback.items]
    assert_eq(
        kinds,
        [
            InteractiveMarkerFeedback.MOUSE_DOWN,
            InteractiveMarkerFeedback.POSE_UPDATE,
            InteractiveMarkerFeedback.MOUSE_UP,
        ]
    )
    assert_eq(feedback.items[1].marker_name, "box")
    assert_eq(feedback.items[1].control_name, "move_x")
    rig.close()
}
