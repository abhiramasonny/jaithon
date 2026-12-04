#: Sensor displays rendered headless and probed at projected pixels: LaserScan points, a PointCloud2
#: patch (flat and rainbow colors), an OccupancyGrid's free and occupied cells, an Image panel and the
#: geometry displays (Path, Pose, Odometry, PointStamped).
from jairos import QoS
from jairos.msg.geometry_msgs import Point, PointStamped, Pose, PoseStamped, Quaternion
from jairos.msg.nav_msgs import MapMetaData, OccupancyGrid, Path
from jairos.msg.sensor_msgs import Image, LaserScan, PointCloud2, PointField
from jairos.msg.std_msgs import Header
from jairos.tf2 import make_stamp
from std.test import assert_eq, assert_true
import std.math as math
from jaiviz.testing import Rig, dominant, gpu, is_background

fn _fields() -> list[PointField] {
    return [
        PointField("x", 0, 7, 1),
        PointField("y", 4, 7, 1),
        PointField("z", 8, 7, 1),
        PointField("intensity", 12, 7, 1),
    ]
}

fn _patch(cx: float, cy: float, side: int, step: float) -> bytes {
    var vals: list[float] = []
    for i in 0..side {
        for j in 0..side {
            vals.extend([cx + (i - side / 2) * step, cy + (j - side / 2) * step, 0.0, float(i)])
        }
    }
    return __prim__.bytes_pack(0, "f" * vals.len(), vals)
}

fn test_laser_scan_points_land_at_their_ranges() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display(
        "LaserScan",
        props: {"color_transformer": "FlatColor", "color": [255, 0, 0], "point_size": 6.0}
    )
    rig.static_tf("map", "laser", 0.5, 0.0, 0.2)
    rig.top_view(0.5, 0.0, 8.0)
    var ranges: list[float] = []
    for k in 0..181 { ranges.push(2.0) }
    rig.publisher(LaserScan, "/scan").publish(
        LaserScan(
            Header(make_stamp(0), "laser"),
            -math.PI / 2.0,
            math.PI / 2.0,
            math.PI / 180.0,
            0.0,
            0.1,
            0.1,
            10.0,
            ranges,
            []
        )
    )
    rig.render()
    assert_true(
        dominant(rig.rgb_at(2.5, 0.0, 0.2), 0),
        f"the beam straight ahead hits 2 m out: {rig.rgb_at(2.5, 0.0, 0.2)}"
    )
    assert_true(dominant(rig.rgb_at(0.5, 2.0, 0.2), 0), "the left-most beam")
    assert_true(is_background(rig.rgb_at(0.5, -2.0 - 0.6, 0.2)), "nothing past the range")
    assert_true(is_background(rig.rgb_at(1.5, 0.0, 0.2)), "nothing inside the range")
    let d = rig.app.display("LaserScan") ?? (throw RuntimeError("missing"))
    assert_eq(d.level(), 0, f"{d.status_lines()}")
    rig.close()
}

fn test_point_cloud_patch_flat_and_rainbow() -> void {
    if not gpu() { return }
    let rig = Rig()
    let d = rig.app.add_display(
        "PointCloud2",
        props: {"color_transformer": "FlatColor", "color": [0, 255, 0], "point_size": 4.0}
    )
    rig.top_view(0.0, 0.0, 6.0)
    let n = 40
    let pc = rig.publisher(PointCloud2, "/points", QoS.sensor_data())
    pc.publish(
        PointCloud2(
            Header(make_stamp(0), "map"),
            n,
            n,
            _fields(),
            false,
            16,
            16 * n,
            _patch(1.0, 1.0, n, 0.02),
            true
        )
    )
    rig.render()
    assert_true(dominant(rig.rgb_at(1.0, 1.0, 0.0), 1), f"green patch: {rig.rgb_at(1.0, 1.0, 0.0)}")
    assert_true(is_background(rig.rgb_at(-1.0, -1.0, 0.0)), "empty elsewhere")
    d.set_prop("color_transformer", "Intensity")
    pc.publish(
        PointCloud2(
            Header(make_stamp(0), "map"),
            n,
            n,
            _fields(),
            false,
            16,
            16 * n,
            _patch(1.0, 1.0, n, 0.02),
            true
        )
    )
    rig.render()
    let low = rig.rgb_at(1.0 - 0.36, 1.0, 0.0)
    let high = rig.rgb_at(1.0 + 0.36, 1.0, 0.0)
    assert_true(low[2] > 150 and low[1] < 80, f"low intensity is magenta-blue: {low}")
    assert_true(high[0] > 150 and high[2] < 80, f"high intensity is red: {high}")
    rig.close()
}

fn test_occupancy_grid_cells() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display("Map", props: {"alpha": 1.0})
    rig.top_view(0.0, 0.0, 6.0)
    var cells: list[int] = []
    for r in 0..20 {
        for c in 0..20 { cells.push(if r < 10 { 100 } elif c < 10 { 0 } else { -1 }) }
    }
    let info = MapMetaData(make_stamp(0), 0.1, 20, 20, Pose(Point(-1.0, -1.0, 0.0), Quaternion()))
    rig.publisher(OccupancyGrid, "/map", QoS.latched(1)).publish(
        OccupancyGrid(Header(make_stamp(0), "map"), info, cells)
    )
    rig.render()
    let occupied = rig.rgb_at(0.0, -0.5, 0.0)
    let free = rig.rgb_at(-0.5, 0.5, 0.0)
    let unknown = rig.rgb_at(0.5, 0.5, 0.0)
    assert_true(
        occupied[0] < 30 and occupied[1] < 30 and occupied[2] < 30,
        f"rows below y = 0 are occupied (black): {occupied}"
    )
    assert_true(free[0] > 200 and free[1] > 200 and free[2] > 200, f"free cells are white: {free}")
    assert_true(
        unknown[1] > unknown[0] + 10 and unknown[1] > 100,
        f"unknown cells are gray-green: {unknown}"
    )
    assert_true(is_background(rig.rgb_at(1.5, 1.5, 0.0)), "outside the map")
    rig.close()
}

fn test_image_panel_shows_the_image() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display("Image", props: {"max_width": 64, "max_height": 48})
    var px: list[int] = []
    for y in 0..48 {
        for x in 0..64 { px.extend(if x < 32 { [255, 0, 0] } else { [0, 0, 255] }) }
    }
    rig.publisher(Image, "/image", QoS.sensor_data()).publish(
        Image(Header(make_stamp(0), "cam"), 48, 64, "bgr8", 0, 192, __prim__.bytes_new(px))
    )
    rig.render()
    let x0 = 320 - 64 - 8
    let y0 = 240 - 48 - 8
    let left = rig.rgb(x0 + 10, y0 + 20)
    let right = rig.rgb(x0 + 50, y0 + 20)
    assert_eq(left, [0, 0, 255], "bgr8 blue on the left")
    assert_eq(right, [255, 0, 0], "bgr8 red on the right")
    rig.close()
}

fn test_geometry_displays_draw_and_report() -> void {
    if not gpu() { return }
    let rig = Rig()
    rig.app.add_display("Path", props: {"color": [0, 255, 0], "line_width": 0.1})
    rig.app.add_display("PointStamped", props: {"color": [255, 0, 255], "radius": 0.4})
    rig.app.add_display("Pose", props: {"color": [255, 255, 0]})
    rig.top_view(0.0, 0.0, 6.0)
    var path = Path(Header(make_stamp(0), "map"))
    for k in 0..5 {
        path.poses.push(PoseStamped(Header(), Pose(Point(-2.0 + k * 0.5, -1.5, 0.0), Quaternion())))
    }
    rig.publisher(Path, "/plan").publish(path)
    rig.publisher(PointStamped, "/clicked_point").publish(
        PointStamped(Header(make_stamp(0), "map"), Point(1.5, 1.5, 0.0))
    )
    rig.publisher(PoseStamped, "/pose").publish(
        PoseStamped(Header(make_stamp(0), "map"), Pose(Point(-1.0, 1.0, 0.0), Quaternion()))
    )
    rig.render()
    assert_true(
        dominant(rig.rgb_at(-1.25, -1.5, 0.0), 1),
        f"path segment: {rig.rgb_at(-1.25, -1.5, 0.0)}"
    )
    let ps = rig.rgb_at(1.5, 1.5, 0.0)
    assert_true(ps[0] > 100 and ps[2] > 100 and ps[1] < 80, f"point sphere: {ps}")
    let arrow = rig.rgb_at(-0.6, 1.0, 0.0)
    assert_true(
        arrow[0] > 100 and arrow[1] > 100 and arrow[2] < 80,
        f"pose arrow along +x: {arrow}"
    )
    for d in rig.app.displays { assert_eq(d.level(), 0, f"{d.name}: {d.status_lines()}") }
    rig.close()
}

fn test_missing_frame_is_an_error_status() -> void {
    if not gpu() { return }
    let rig = Rig()
    let d = rig.app.add_display("PointStamped")
    rig.static_tf("map", "odom", 0.0, 0.0, 0.0)
    rig.publisher(PointStamped, "/clicked_point").publish(
        PointStamped(Header(make_stamp(0), "nowhere"), Point(1.0, 0.0, 0.0))
    )
    rig.render()
    assert_eq(d.level(), 2)
    assert_true(d.status_lines()[0].contains("nowhere"), f"{d.status_lines()}")
    rig.close()
}
