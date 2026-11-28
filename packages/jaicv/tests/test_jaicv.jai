#: Unit tests for the parts of jaicv that do not need OpenCV to check them:
#: `Mat` semantics, arithmetic and statistics, and codec round trips.
#:
#: The differential comparison against OpenCV itself lives in
#: `test_against_opencv.jai`.
import std.gpu as gpu
import std.math
from std.io import Path, write_bytes
from std.os import temp_dir
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaicv.imgproc.filter import filter_2d, sep_filter_2d
from jaicv.imgproc.morph import dilate, erode, get_structuring_element, MORPH_RECT
from jaicv.imgproc.misc import mean_shift_on_host, pyr_mean_shift_filtering
from jaicv.ml.models import k_nearest_create
from jaicv.imgproc.features import corner_min_eigen_val, good_features_to_track
from jaicv.imgproc.features import hough_circles
from jaicv.core.types import BORDER_CONSTANT, BORDER_REFLECT, BORDER_REFLECT_101
from jaicv.core.types import BORDER_REPLICATE
from jaicv.core.mat import Mat, flip, merge
from jaicv.core.types import CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC3, CV_32FC1, CV_32FC3
from jaicv.core.types import CV_MAKETYPE, CV_MAT_CN, CV_MAT_DEPTH, CV_8U, CV_32F
from jaicv.core.types import CMP_GT, Point, Range, Rect, Scalar, Size, type_to_string
from jaicv.core.arith import add, absdiff, bitwise_not, compare_scalar, divide, in_range
from jaicv.core.arith import lut, multiply, subtract
from jaicv.core.stats import count_non_zero, mean, min_max_loc, norm, normalize, sum_mat
from jaicv.core.types import NORM_INF, NORM_L1, NORM_L2, NORM_L2SQR, NORM_MINMAX
from jaicv.core.cluster import kmeans, PCA
from jaicv.core.dft import dft, idft, DFT_COMPLEX_OUTPUT, DFT_REAL_OUTPUT, DFT_SCALE
from jaicv.imgcodecs.codecs import imdecode, imencode, sniff
from jaicv.imgcodecs.codecs import IMREAD_COLOR, IMREAD_GRAYSCALE, IMREAD_UNCHANGED
from jaicv.imgproc.geometric import get_perspective_transform, perspective_transform
from jaicv.imgproc.drawing import circle, fill_poly, line, rectangle
from jaicv.videoio.capture import VideoCapture, CAP_PROP_FRAME_COUNT, CAP_PROP_FPS
from jaicv.videoio.capture import CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH
from jaicv.videoio.capture import CAP_PROP_POS_FRAMES
from jaicv.videoio.writer import fourcc, VideoWriter
from jaicv.core.types import Point2f
from jaicv.imgproc.shape import min_enclosing_circle

fn have_gpu() -> bool { return gpu.is_available() }

fn ramp(rows: int, cols: int, type_code: int, seed: int) -> Mat {
    let channels = CV_MAT_CN(type_code)
    var values: list[float] = []
    for index in 0..rows * cols * channels {
        values.push(float((index * 37 + seed * 11) % 251))
    }
    return Mat.from_list(rows, cols, type_code, values)
}

fn test_split_and_merge_are_inverses() -> void {
    if not have_gpu() { return }
    let image = ramp(5, 7, CV_8UC3, 3)
    let planes = image.split()
    assert_eq(planes.len(), 3)
    let joined = merge(planes)
    let before = image.to_list()
    let after = joined.to_list()
    for index in 0..before.len() { assert_near(after[index], before[index], 1e-6) }
}

fn test_arithmetic_saturates_in_the_destination_depth() -> void {
    if not have_gpu() { return }
    let a = Mat.from_list(1, 3, CV_8UC1, [10.0, 200.0, 30.0])
    let b = Mat.from_list(1, 3, CV_8UC1, [5.0, 100.0, 60.0])
    assert_eq(add(a, b).to_list(), [15.0, 255.0, 90.0])
    assert_eq(subtract(a, b).to_list(), [5.0, 100.0, 0.0])
    assert_eq(absdiff(a, b).to_list(), [5.0, 100.0, 30.0])
    assert_eq(multiply(a, b, 0.01).to_list(), [0.0, 200.0, 18.0])
    assert_eq(divide(a, b).to_list(), [2.0, 2.0, 0.0])
    assert_eq(bitwise_not(a).to_list(), [245.0, 55.0, 225.0])
}

fn test_compare_and_in_range_produce_masks() -> void {
    if not have_gpu() { return }
    let values = Mat.from_list(1, 4, CV_8UC1, [10.0, 200.0, 30.0, 40.0])
    assert_eq(compare_scalar(values, 50.0, CMP_GT).to_list(), [0.0, 255.0, 0.0, 0.0])
    let colour = Mat.from_list(1, 2, CV_8UC3, [10.0, 120.0, 200.0, 250.0, 5.0, 5.0])
    let mask = in_range(colour, Scalar(0.0, 100.0, 100.0), Scalar(50.0, 255.0, 255.0))
    assert_eq(mask.channels(), 1)
    assert_eq(mask.to_list(), [255.0, 0.0])
}

fn test_a_lookup_table_maps_every_element() -> void {
    if not have_gpu() { return }
    var table_values: list[float] = []
    for index in 0..256 { table_values.push(float(255 - index)) }
    let table = Mat.from_list(1, 256, CV_8UC1, table_values)
    let values = Mat.from_list(1, 3, CV_8UC1, [0.0, 128.0, 255.0])
    assert_eq(lut(values, table).to_list(), [255.0, 127.0, 0.0])
}

fn test_statistics_agree_with_the_definitions() -> void {
    if not have_gpu() { return }
    let m = Mat.from_list(2, 3, CV_32FC1, [1.0, 5.0, 3.0, -2.0, 9.0, 0.0])
    let (low, high, low_at, high_at) = min_max_loc(m)
    assert_near(low, -2.0, 1e-6)
    assert_near(high, 9.0, 1e-6)
    assert_eq(low_at, Point(0, 1))
    assert_eq(high_at, Point(1, 1))
    assert_near(sum_mat(m)[0], 16.0, 1e-4)
    assert_near(mean(m)[0], 16.0 / 6.0, 1e-6)
    assert_eq(count_non_zero(m), 5)
    assert_near(norm(m), math.sqrt(120.0), 1e-4)
}

fn test_flip_mirrors_each_axis() -> void {
    if not have_gpu() { return }
    let m = Mat.from_list(2, 3, CV_8UC1, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    assert_eq(flip(m, 1).to_list(), [3.0, 2.0, 1.0, 6.0, 5.0, 4.0])
    assert_eq(flip(m, 0).to_list(), [4.0, 5.0, 6.0, 1.0, 2.0, 3.0])
    assert_eq(flip(m, -1).to_list(), [6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
}

fn round_trip(extension: str, image: Mat) -> Mat {
    let encoded = imencode(extension, image)
    return imdecode(encoded, IMREAD_UNCHANGED)
}

fn test_the_reader_recognises_each_format_from_its_bytes() -> void {
    if not have_gpu() { return }
    let image = ramp(4, 6, CV_8UC3, 8)
    assert_eq(sniff(imencode("png", image)), "png")
    assert_eq(sniff(imencode("bmp", image)), "bmp")
    assert_eq(sniff(imencode("ppm", image)), "pnm")
    assert_eq(sniff(imencode("jpg", image)), "jpeg")
    assert_eq(sniff(bytes([1, 2, 3, 4, 5, 6, 7, 8, 9])), "")
}

fn test_a_perspective_transform_maps_its_own_corners() -> void {
    if not have_gpu() { return }
    let source = [Point2f(0.0, 0.0), Point2f(9.0, 0.0), Point2f(9.0, 7.0), Point2f(0.0, 7.0)]
    let target = [Point2f(1.0, 1.0), Point2f(8.0, 0.5), Point2f(9.0, 6.0), Point2f(0.5, 7.0)]
    let matrix = get_perspective_transform(source, target)
    let mapped = perspective_transform(source, matrix)
    for index in 0..4 {
        assert_near(mapped[index].x, target[index].x, 1e-3)
        assert_near(mapped[index].y, target[index].y, 1e-3)
    }
}

#: Five frames with a bar that moves and brightens, so a reader that dropped
#: one, repeated one or reordered them shows it in the pixels rather than only
#: in the count.
fn clip_frames(size: Size) -> list[Mat] {
    var frames: list[Mat] = []
    for n in 0..5 {
        let frame = Mat.zeros(size.height, size.width, CV_8UC3)
        rectangle(
            frame,
            Point(2 + n * 4, 2),
            Point(20 + n * 4, 24),
            Scalar(20.0 * float(n), 200.0, 40.0),
            -1
        )
        frames.push(frame)
    }
    return frames
}

fn write_clip(path: str, codec: int, size: Size, frames: list[Mat]) -> void {
    let writer = VideoWriter(path, codec, 12.0, size)
    for frame in frames { writer.write(frame) }
    writer.release()
}

#: Motion JPEG is lossy, so this asks only that every frame arrives, is the
#: right shape, and is near what went in.
fn test_a_motion_jpeg_video_round_trips_within_its_quantisation() -> void {
    if not have_gpu() { return }
    let size = Size(48, 32)
    let frames = clip_frames(size)
    let path = Path(temp_dir()).join("jaicv_video_mjpg.avi").to_str()
    write_clip(path, fourcc("M", "J", "P", "G"), size, frames)

    let clip = VideoCapture(path)
    assert_eq(int(clip.get(CAP_PROP_FRAME_COUNT)), 5)
    var seen = 0
    loop {
        let (ok, frame) = clip.read()
        if not ok { break }
        assert_eq(frame.rows, size.height)
        assert_eq(frame.cols, size.width)
        let want = mean(frames[seen])
        let got = mean(frame)
        for channel in 0..3 { assert_near(got[channel], want[channel], 6.0) }
        seen += 1
    }
    assert_eq(seen, 5)
    clip.release()
    Path(path).remove()
}

#: Drawing puts the same pixels down whether the picture is on the host or
#: still on the device.
#:
#: The two are different code paths: one writes boxed numbers into a host
#: mirror, the other writes floats straight into the device buffer's own
#: memory, which is shared. They have to agree exactly, because which one runs
#: depends only on whether something happened to pull the picture over
#: earlier -- a difference between them would show up as a frame that looks
#: subtly wrong only sometimes.
fn drawn_on(force_host: bool) -> list[float] {
    var frame = Mat.zeros(90, 120, CV_8UC3)
    #: Reading the pixels is what settles the picture on the host, and the
    #: painter draws wherever it finds them.
    if force_host { let _pull = frame.values() }
    rectangle(frame, Point(4, 4), Point(40, 30), Scalar(10.0, 200.0, 30.0), -1)
    rectangle(frame, Point(50, 8), Point(110, 50), Scalar(200.0, 10.0, 30.0), 3)
    circle(frame, Point(70, 62), 20, Scalar(0.0, 0.0, 255.0), -1)
    circle(frame, Point(25, 62), 14, Scalar(255.0, 255.0, 0.0), 2)
    line(frame, Point(0, 0), Point(119, 89), Scalar(255.0, 255.0, 255.0), 1)
    #: Off the edge at both ends, so the clipping is exercised too.
    line(frame, Point(-30, 45), Point(150, 20), Scalar(90.0, 90.0, 250.0), 2)
    fill_poly(frame, [[Point(90, 55), Point(118, 62), Point(100, 88)]], Scalar(40.0, 180.0, 180.0))
    return frame.values()
}

#: Shapes that fall off the picture, or have no area, or are absurdly far
#: away, put down the same pixels on either surface and none outside it.
#:
#: The raster primitives write into a host mirror or into a device buffer's own
#: memory, and the second has no list bounds behind it -- a coordinate that got
#: past the clipping would be a stray write into whatever the allocator handed
#: out next. These are the cases where the clipping has to hold.
fn awkwardly_drawn(force_host: bool, channels: int) -> list[float] {
    var frame = Mat.zeros(17, 23, CV_MAKETYPE(CV_8U, channels))
    if force_host { let _pull = frame.values() }
    let ink = Scalar(200.0, 30.0, 90.0, 255.0)
    #: Wholly outside, on each side in turn.
    rectangle(frame, Point(-90, -90), Point(-40, -40), ink, -1)
    rectangle(frame, Point(400, 400), Point(500, 500), ink, -1)
    line(frame, Point(-50, -50), Point(-10, -60), ink, 1)
    line(frame, Point(90, 3), Point(120, 9), ink, 2)
    #: Straddling every edge.
    rectangle(frame, Point(-8, -8), Point(9, 9), ink, -1)
    rectangle(frame, Point(15, 10), Point(60, 60), ink, 2)
    line(frame, Point(-40, 8), Point(70, 12), ink, 1)
    line(frame, Point(11, -30), Point(13, 50), ink, 3)
    #: No area at all.
    rectangle(frame, Point(5, 5), Point(5, 5), ink, -1)
    line(frame, Point(7, 7), Point(7, 7), ink, 1)
    circle(frame, Point(8, 8), 0, ink, -1)
    #: Collinear corners, which give the scanline fill nothing to walk.
    fill_poly(frame, [[Point(2, 2), Point(9, 2), Point(16, 2)]], ink)
    #: Far enough out that the clipping arithmetic has room to go wrong.
    line(frame, Point(-100000, -100000), Point(100000, 100000), ink, 1)
    circle(frame, Point(4, 4), 40000, ink, 1)
    return frame.values()
}

#: Rescaling, which nothing called until now.
#:
#: `normalize` is exported and reaches no test: `test_against_opencv` only
#: covers what OpenCV was asked to record, and `test_reachable` calls what it
#: knows about. Both of its modes are checked here against the definition --
#: minmax puts the extremes exactly on the bounds it was given, and a norm mode
#: leaves the picture with the length it asked for.
fn test_normalize_rescales_both_ways() -> void {
    if not gpu.is_available() { return }
    var values: list[float] = []
    for index in 0..40 { values.push(float(index * 17 % 23) - 7.0) }
    let source = Mat.from_list(5, 8, CV_32FC1, values)
    defer { source.release() }

    let spread = normalize(source, 0.0, 100.0, NORM_MINMAX)
    defer { spread.release() }
    let got = spread.to_list()
    var low = got[0]
    var high = got[0]
    for value in got {
        if value < low { low = value }
        if value > high { high = value }
    }
    assert_near(low, 0.0, 1e-4, "the smallest value should land on the lower bound")
    assert_near(high, 100.0, 1e-4, "the largest should land on the upper one")
    #: The order has to survive, or it is not the same picture rescaled.
    for index in 1..got.len() {
        if values[index] > values[index - 1] {
            assert_true(got[index] > got[index - 1], f"order changed at {index}")
        }
    }

    let unit = normalize(source, 1.0, 0.0, NORM_L2)
    defer { unit.release() }
    var total = 0.0
    for value in unit.to_list() { total += value * value }
    assert_near(math.sqrt(total), 1.0, 1e-4, "an L2 normalise should leave length one")

    #: A flat picture has nothing to spread, and must not divide by zero.
    let flat = Mat.from_list(2, 2, CV_32FC1, [3.0, 3.0, 3.0, 3.0])
    defer { flat.release() }
    let spread_flat = normalize(flat, 0.0, 1.0, NORM_MINMAX)
    defer { spread_flat.release() }
    for value in spread_flat.to_list() {
        assert_true(math.is_finite(value), "a flat picture must not produce infinities")
    }
}

#: The radius a circle at `(cx, cy)` needs to hold every point.
fn radius_needed(points: list[Point], cx: float, cy: float) -> float {
    var worst = 0.0
    for point in points {
        let dx = float(point.x) - cx
        let dy = float(point.y) - cy
        let squared = dx * dx + dy * dy
        if squared > worst { worst = squared }
    }
    return math.sqrt(worst)
}

#: The smallest enclosing circle worked out from the definition.
#:
#: The centre of the smallest circle is the midpoint of some pair of the points
#: or the circumcentre of some triple of them, so trying every one of those and
#: keeping whichever needs the smallest radius answers the question outright.
#: Cubic in the number of points and quite unlike the walk it is checking,
#: which is the point of it.
fn smallest_circle_by_search(points: list[Point]) -> list[float] {
    let count = points.len()
    if count == 0 { return [0.0, 0.0, 0.0] }
    if count == 1 { return [float(points[0].x), float(points[0].y), 0.0] }

    var best_x = 0.0
    var best_y = 0.0
    var best_radius = 1e300
    for i in 0..count {
        for j in i + 1..count {
            let cx = (float(points[i].x) + float(points[j].x)) * 0.5
            let cy = (float(points[i].y) + float(points[j].y)) * 0.5
            let radius = radius_needed(points, cx, cy)
            if radius < best_radius {
                best_x = cx
                best_y = cy
                best_radius = radius
            }
        }
    }
    for i in 0..count {
        for j in i + 1..count {
            for k in j + 1..count {
                let ax = float(points[i].x)
                let ay = float(points[i].y)
                let bx = float(points[j].x)
                let by = float(points[j].y)
                let px = float(points[k].x)
                let py = float(points[k].y)
                let d = 2.0 * (ax * (by - py) + bx * (py - ay) + px * (ay - by))
                if math.fabs(d) <= 1e-9 { continue }
                let a2 = ax * ax + ay * ay
                let b2 = bx * bx + by * by
                let p2 = px * px + py * py
                let cx = (a2 * (by - py) + b2 * (py - ay) + p2 * (ay - by)) / d
                let cy = (a2 * (px - bx) + b2 * (ax - px) + p2 * (bx - ax)) / d
                let radius = radius_needed(points, cx, cy)
                if radius < best_radius {
                    best_x = cx
                    best_y = cy
                    best_radius = radius
                }
            }
        }
    }
    return [best_x, best_y, best_radius]
}

#: A deterministic scatter, so a failure can be reproduced from the seed alone.
fn scattered(count: int, seed: int, span: int) -> list[Point] {
    var state = seed * 2 + 1
    var out: list[Point] = []
    for _index in 0..count {
        state = (state * 1103515245 + 12345) % 2147483648
        let x = state % span
        state = (state * 1103515245 + 12345) % 2147483648
        let y = state % span
        out.push(Point(x, y))
    }
    return out
}
