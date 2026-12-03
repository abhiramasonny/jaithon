#: The line segment detector.
#:
#: The images are drawn from formulas rather than by `line` and `rectangle`, so
#: the same pixels can be handed to OpenCV without a codec or a rasteriser in
#: between. What is asserted is of two kinds. Most of it is geometry the image
#: fixes on its own -- a rectangle outline is four segments, they sit on the
#: four edges, rotating the image by a right angle rotates them with it -- and
#: the tolerances are stated where they are used. The rest is the comparison
#: against OpenCV 5.0.0's own `cv2.createLineSegmentDetector`, run on these
#: exact images and written out below.
#:
#: Measured over the images here at all three refinement settings, every
#: segment this finds matches one of OpenCV's with every endpoint inside 0.011
#: of a pixel, and the counts agree except on noise: OpenCV's
#: `LSD_REFINE_NONE` and `LSD_REFINE_STD` skip the a-contrario test and report
#: nine segments on the noise image below where this reports none. OpenCV's own
#: `LSD_REFINE_ADV`, which does run the test, also reports none. The module's
#: own doc comment carries the wider measurement and what is behind it.
import std.gpu as gpu
import std.math
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaicv.core.mat import Mat
from jaicv.core.types import CV_8UC1, CV_8UC3, Size
from jaicv.imgproc.lsd import create_line_segment_detector, LineSegmentDetector
from jaicv.imgproc.lsd import LSD_REFINE_ADV, LSD_REFINE_NONE, LSD_REFINE_STD

#: A filled rectangle, `left` to `right` and `top` to `bottom` inclusive.
fn filled_rectangle(rows: int, cols: int, left: int, top: int, right: int, bottom: int) -> Mat {
    var values: list[float] = []
    for y in 0..rows {
        for x in 0..cols {
            let inside = x >= left and x <= right and y >= top and y <= bottom
            values.push(if inside { 255.0 } else { 0.0 })
        }
    }
    return Mat.from_list(rows, cols, CV_8UC1, values)
}

#: A three-pixel band along `y = x`, from column `first` to column `last`.
fn diagonal_band(rows: int, cols: int, first: int, last: int) -> Mat {
    var values: list[float] = []
    for y in 0..rows {
        for x in 0..cols {
            let on = x >= first and x <= last and abs(x - y) <= 1
            values.push(if on { 255.0 } else { 0.0 })
        }
    }
    return Mat.from_list(rows, cols, CV_8UC1, values)
}

#: Two three-pixel bars crossing at (45, 45).
fn cross(rows: int, cols: int) -> Mat {
    var values: list[float] = []
    for y in 0..rows {
        for x in 0..cols {
            let horizontal = y >= 44 and y <= 46 and x >= 10 and x <= 80
            let vertical = x >= 44 and x <= 46 and y >= 10 and y <= 80
            values.push(if horizontal or vertical { 255.0 } else { 0.0 })
        }
    }
    return Mat.from_list(rows, cols, CV_8UC1, values)
}

#: Uniform noise from a congruential generator, so the same image can be
#: rebuilt anywhere -- including in Python, where OpenCV saw it.
fn noise(rows: int, cols: int, seed: int) -> Mat {
    var state = seed
    var values: list[float] = []
    for _index in 0..rows * cols {
        state = (state * 1103515245 + 12345) % 2147483648
        values.push(float(state // 65536 % 256))
    }
    return Mat.from_list(rows, cols, CV_8UC1, values)
}

#: The image turned a quarter turn clockwise, which sends `(x, y)` to
#: `(rows - 1 - y, x)`.
fn quarter_turn(image: Mat) -> Mat {
    let values = image.values()
    var out: list[float] = []
    for y in 0..image.cols {
        for x in 0..image.rows { out.push(values[(image.rows - 1 - x) * image.cols + y]) }
    }
    return Mat.from_list(image.cols, image.rows, CV_8UC1, out)
}

#: How far the worse of a segment's two ends is from `want`, taking the segment
#: either way round: LSD reports an end order that follows the gradient, which
#: is not something a caller should have to know.
fn endpoint_error(segment: list[float], want: list[float]) -> float {
    var forward = 0.0
    var backward = 0.0
    for index in 0..4 {
        forward = max(forward, math.fabs(segment[index] - want[index]))
        backward = max(backward, math.fabs(segment[index] - want[(index + 2) % 4]))
    }
    return min(forward, backward)
}

#: The closest segment in `lines` to `want`, by that measure.
fn closest(lines: list[list[float]], want: list[float]) -> float {
    var best = 1e30
    for segment in lines { best = min(best, endpoint_error(segment, want)) }
    return best
}

fn length_of(segment: list[float]) -> float {
    let dx = segment[2] - segment[0]
    let dy = segment[3] - segment[1]
    return math.sqrt(dx * dx + dy * dy)
}

#: The segment's direction in degrees, folded into `[0, 180)` because a segment
#: has no head or tail.
fn heading_of(segment: list[float]) -> float {
    var degrees = math.degrees(math.atan2(segment[3] - segment[1], segment[2] - segment[0]))
    while degrees < 0.0 { degrees += 180.0 }
    while degrees >= 180.0 { degrees -= 180.0 }
    return degrees
}

#: The four sides of the rectangle `filled_rectangle(80, 80, 15, 20, 60, 55)`
#: draws, as corner-to-corner segments. The edge a detector can see runs
#: between the last background pixel and the first foreground one, which is
#: half a pixel outside the filled block.
let RECTANGLE_SIDES = [
    [14.5, 19.5, 14.5, 55.5],
    [60.5, 19.5, 60.5, 55.5],
    [14.5, 19.5, 60.5, 19.5],
    [14.5, 55.5, 60.5, 55.5],
]

#: What OpenCV 5.0.0 reports for `filled_rectangle(80, 80, 15, 20, 60, 55)`,
#: from `cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV).detect(image)`.
let OPENCV_RECTANGLE = [
    [14.3627, 20.6249, 14.3649, 54.3750],
    [15.6249, 55.4572, 59.3750, 55.4546],
    [59.3750, 19.3683, 15.6250, 19.3666],
    [60.4589, 54.3750, 60.4622, 20.6249],
]

#: And for `cross(90, 90)`, which is the harder case: eight segments that all
#: end where another edge crosses them.
let OPENCV_CROSS = [
    [10.6196, 46.5567, 41.8779, 46.4484],
    [41.8786, 43.3107, 10.6205, 43.2048],
    [43.2048, 10.6205, 43.3107, 41.8786],
    [43.3108, 48.1214, 43.2064, 79.3794],
    [46.4484, 41.8779, 46.5567, 10.6196],
    [46.5548, 79.3803, 46.4489, 48.1222],
    [48.1222, 46.4489, 79.3803, 46.5548],
    [79.3794, 43.2064, 48.1214, 43.3108],
]

fn test_compare_segments_counts_where_two_sets_disagree() -> void {
    if not gpu.is_available() { return }
    let detector = create_line_segment_detector()
    let (lines, _w, _p, _n) = detector.detect(filled_rectangle(80, 80, 15, 20, 60, 55))
    let size = Size(80, 80)

    let (same, _canvas) = detector.compare_segments(size, lines, lines, Mat(0, 0, CV_8UC3))
    assert_eq(same, 0, f"a set compared with itself disagrees nowhere, got {same}")

    let (all, canvas) = detector.compare_segments(size, lines, [], Mat(0, 0, CV_8UC3))
    assert_true(all > 120, f"against nothing, every drawn pixel disagrees, got {all}")
    assert_eq(canvas.rows, 80)
    assert_eq(canvas.channels(), 3)
    let painted = canvas.values()
    var blue = 0
    for index in 0..80 * 80 {
        if painted[index * 3] == 255.0 and painted[index * 3 + 2] == 0.0 { blue += 1 }
    }
    assert_eq(blue, all, "the first set is the blue one")

    #: One segment in common and one in each set alone: the shared one cancels.
    let shared = [10.0, 5.0, 70.0, 5.0]
    let only_first = [10.0, 20.0, 70.0, 20.0]
    let only_second = [10.0, 40.0, 70.0, 40.0]
    let (differing, mixed) = detector.compare_segments(
        size,
        [shared, only_first],
        [shared, only_second],
        Mat(0, 0, CV_8UC3)
    )
    assert_eq(differing, 122, f"two 61-pixel rows differ, got {differing}")
    let colours = mixed.values()
    let common = (5 * 80 + 40) * 3
    assert_eq(colours[common], 255.0, "a pixel both sets cover is blue")
    assert_eq(colours[common + 2], 255.0, "and red, which is to say magenta")
}
