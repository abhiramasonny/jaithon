#: Marker and TF displays rendered headless: a cube at a known pose lands where the camera projects
#: it, TF axes point the right way, and DELETE, DELETEALL and lifetimes remove markers.
from jairos.msg.builtin_interfaces import Duration
from jairos.msg.geometry_msgs import Point, Pose, Quaternion, Vector3
from jairos.msg.std_msgs import ColorRGBA, Header
from jairos.msg.visualization_msgs import Marker, MarkerArray
from jairos.tf2 import make_stamp
from std.test import assert_eq, assert_true
from jaiviz.testing import Rig, dominant, gpu, is_background

fn _marker(
    id: int,
    t: int,
    x: float,
    y: float,
    z: float,
    size: float,
    color: list[float],
    frame: str = "map"
) -> Marker {
    let m = Marker(Header(make_stamp(0), frame), "test", id, t, Marker.ADD)
    m.pose = Pose(Point(x, y, z), Quaternion(0.0, 0.0, 0.0, 1.0))
    m.scale = Vector3(size, size, size)
    m.color = ColorRGBA(color[0], color[1], color[2], 1.0)
    return m
}

fn test_cube_marker_lands_on_its_projection() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display("Marker")
    rig.app.view.focal = [0.0, 0.0, 0.0]
    rig.app.view.distance = 6.0
    rig.publisher(Marker, "/visualization_marker").publish(
        _marker(1, Marker.CUBE, 1.0, -0.5, 0.25, 0.5, [1.0, 0.1, 0.1])
    )
    rig.render()
    let c = rig.rgb_at(1.0, -0.5, 0.25)
    assert_true(dominant(c, 0), f"cube center should be red, got {c}")
    let p = rig.at(1.0, -0.5, 0.25)
    assert_true(
        is_background(rig.rgb(min(p[0] + 60, 319), p[1])),
        "60 px right of the cube is background"
    )
    assert_true(
        is_background(rig.rgb(max(p[0] - 60, 0), p[1])),
        "60 px left of the cube is background"
    )
    let d = rig.app.display("Marker") ?? (throw RuntimeError("no display"))
    assert_eq(d.level(), 0)
    rig.close()
}

fn test_marker_in_a_child_frame_follows_tf() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display("Marker")
    rig.app.view.distance = 7.0
    rig.static_tf("map", "base_link", -1.0, 1.0, 0.0, 1.5707963)
    rig.publisher(Marker, "/visualization_marker").publish(
        _marker(2, Marker.SPHERE, 1.0, 0.0, 0.3, 0.4, [0.1, 0.2, 1.0], "base_link")
    )
    rig.render(3)
    assert_true(
        dominant(rig.rgb_at(-1.0, 2.0, 0.3), 2),
        f"sphere sits at base_link + yaw 90 deg * (1, 0): {rig.rgb_at(-1.0, 2.0, 0.3)}"
    )
    assert_true(
        is_background(rig.rgb_at(0.0, 1.0, 0.3)),
        "nothing where the untransformed pose would be"
    )
    rig.close()
}

fn test_tf_display_draws_frame_axes() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display(
        "TF",
        props: {"marker_scale": 4.0, "show_names": false, "show_arrows": false}
    )
    rig.static_tf("map", "laser", 0.5, 0.5, 0.0, 1.5707963)
    rig.top_view(0.5, 0.5, 3.0)
    rig.render(3)
    assert_true(
        dominant(rig.rgb_at(0.5, 0.9, 0.0), 0),
        f"laser X axis points along map +Y: {rig.rgb_at(0.5, 0.9, 0.0)}"
    )
    assert_true(
        dominant(rig.rgb_at(0.1, 0.5, 0.0), 1),
        f"laser Y axis points along map -X: {rig.rgb_at(0.1, 0.5, 0.0)}"
    )
    assert_true(is_background(rig.rgb_at(0.9, 0.5, 0.0)), "nothing along map +X")
    rig.close()
}

fn test_delete_deleteall_and_lifetime() -> void {
    if not gpu() { return }
    let rig = Rig()
    let d = rig.app.add_display("MarkerArray")
    rig.top_view(0.0, 0.0, 8.0)
    let p = rig.publisher(MarkerArray, "/visualization_marker_array")
    var a = _marker(1, Marker.CUBE, -2.0, 0.0, 0.0, 0.6, [1.0, 0.0, 0.0])
    var b = _marker(2, Marker.CUBE, 0.0, 0.0, 0.0, 0.6, [0.0, 1.0, 0.0])
    var c = _marker(3, Marker.CUBE, 2.0, 0.0, 0.0, 0.6, [0.0, 0.0, 1.0])
    c.lifetime = Duration(1, 0)
    var other = _marker(4, Marker.CUBE, 0.0, 2.0, 0.0, 0.6, [1.0, 1.0, 0.0])
    other.ns = "other"
    p.publish(MarkerArray([a, b, c, other]))
    rig.render()
    assert_true(dominant(rig.rgb_at(-2.0, 0.0, 0.3), 0), "red cube")
    assert_true(dominant(rig.rgb_at(0.0, 0.0, 0.3), 1), "green cube")
    assert_true(dominant(rig.rgb_at(2.0, 0.0, 0.3), 2), "blue cube")
    let del = Marker(Header(make_stamp(0), "map"), "test", 1, Marker.CUBE, Marker.DELETE)
    p.publish(MarkerArray([del]))
    rig.advance(1500)
    rig.render()
    assert_true(is_background(rig.rgb_at(-2.0, 0.0, 0.3)), "DELETE removed the red cube")
    assert_true(is_background(rig.rgb_at(2.0, 0.0, 0.3)), "the 1 s lifetime expired")
    assert_true(dominant(rig.rgb_at(0.0, 0.0, 0.3), 1), "green cube stays")
    p.publish(MarkerArray([Marker(Header(make_stamp(0), "map"), "test", 0, 0, Marker.DELETEALL)]))
    rig.render()
    assert_true(
        is_background(rig.rgb_at(0.0, 0.0, 0.3)),
        "DELETEALL in ns test removed the green cube"
    )
    let y = rig.rgb_at(0.0, 2.0, 0.3)
    assert_true(y[0] > 120 and y[1] > 120 and y[2] < 90, f"ns other survives: {y}")
    p.publish(MarkerArray([Marker(Header(make_stamp(0), "map"), "", 0, 0, Marker.DELETEALL)]))
    rig.render()
    assert_true(is_background(rig.rgb_at(0.0, 2.0, 0.3)), "DELETEALL with no ns removes everything")
    assert_eq(d.messages, 4)
    rig.close()
}

fn test_every_marker_type_builds() -> void {
    if not gpu() { return }
    let rig = Rig()
    let d = rig.app.add_display("Marker")
    let p = rig.publisher(Marker, "/visualization_marker")
    for t in [
        Marker.ARROW,
        Marker.CUBE,
        Marker.SPHERE,
        Marker.CYLINDER,
        Marker.LINE_STRIP,
        Marker.LINE_LIST,
        Marker.CUBE_LIST,
        Marker.SPHERE_LIST,
        Marker.POINTS,
        Marker.TEXT_VIEW_FACING,
        Marker.TRIANGLE_LIST,
        Marker.ARROW_STRIP,
    ] {
        var m = _marker(t, t, t * 0.5 - 3.0, 0.0, 0.0, 0.3, [0.8, 0.8, 0.2])
        m.points = [
            Point(0.0, 0.0, 0.0),
            Point(0.3, 0.0, 0.0),
            Point(0.0, 0.3, 0.0),
            Point(0.3, 0.3, 0.2),
        ]
        m.text = "label"
        p.publish(m)
    }
    rig.render()
    assert_eq(d.level(), 0, f"{d.status_lines()}")
    assert_eq(rig.app.ctx.labels.len(), 1)
    var bad = _marker(99, 42, 0.0, 0.0, 0.0, 1.0, [1.0, 1.0, 1.0])
    p.publish(bad)
    rig.render()
    assert_eq(d.level(), 2)
    rig.close()
}
