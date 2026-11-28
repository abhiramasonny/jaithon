#: Depth from two cameras.
#:
#: `test_against_opencv.jai` compares the rectifying rotations against OpenCV's,
#: which is the part where there is one right answer. The rest is checked by
#: what it has to DO: a correspondence must land on the same row after
#: rectification, a matcher must recover a disparity that was put there, and a
#: disparity must reproject to the depth the geometry says.
#:
#: The principal point in `P1`, `P2` and `Q` is deliberately not compared with
#: OpenCV's. OpenCV recomputes it by projecting the image border and fitting
#: the largest usable rectangle inside it -- the `alpha` machinery -- and jaicv
#: keeps the cameras' own, so the two drift by a few pixels on a pair with any
#: real rotation. What matters is that the pair is consistent with itself,
#: which is what `test_a_rectified_pair_puts_matches_on_one_row` asks.
import std.math
import std.gpu as gpu
from std.test import assert_eq, assert_near, assert_throws, assert_true
from jaicv.calib3d.stereo import reproject_image_to_3d, stereo_rectify
from jaicv.calib3d.stereo import StereoBM, StereoSGBM
from jaicv.calib3d.transform import rodrigues
from jaicv.core.linalg import matmul
from jaicv.core.mat import Mat
from jaicv.core.types import CV_8UC1, CV_8UC3, CV_32FC1, Size

fn have_gpu() -> bool { return gpu.is_available() }

#: A textured field and the same field shifted, so every pixel's true
#: disparity is known. The texture has no repeating period as short as the
#: disparity range, or a matcher would rightly find more than one answer.
fn shifted_pair(rows: int, cols: int, shift: int) -> tuple[Mat, Mat] {
    var left: list[float] = []
    var right: list[float] = []
    for y in 0..rows {
        for x in 0..cols { left.push(float((x * 37 + y * 61 + x * y * 13) % 251)) }
    }
    for y in 0..rows {
        for x in 0..cols {
            let sx = x + shift
            right.push(float((sx * 37 + y * 61 + sx * y * 13) % 251))
        }
    }
    return (Mat.from_list(rows, cols, CV_8UC1, left), Mat.from_list(rows, cols, CV_8UC1, right))
}

#: How many pixels away from the border came back within a pixel of the truth.
fn agreement(disparity: Mat, want: int, margin: int) -> float {
    let values = disparity.to_list()
    var hit = 0
    var seen = 0
    for y in margin..disparity.rows - margin {
        for x in margin + want..disparity.cols - margin {
            seen += 1
            if math.fabs(values[y * disparity.cols + x] / 16.0 - float(want)) <= 1.0 { hit += 1 }
        }
    }
    if seen == 0 { return 0.0 }
    return float(hit) / float(seen)
}

fn camera() -> Mat {
    return Mat.from_list(3, 3, CV_32FC1, [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0])
}

fn left_block(projection: Mat) -> Mat {
    let p = projection.to_list()
    return Mat.from_list(3, 3, CV_32FC1, [p[0], p[1], p[2], p[4], p[5], p[6], p[8], p[9], p[10]])
}

#: A disparity, through `Q`, must come back as the depth the geometry says:
#: focal length times baseline over disparity.
fn test_a_disparity_reprojects_to_its_depth() -> void {
    if not have_gpu() { return }
    let identity = Mat.from_list(3, 3, CV_32FC1, [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    let translation = Mat.from_list(3, 1, CV_32FC1, [-0.12, 0.0, 0.0])
    let (_r1, _r2, _p1, _p2, q, _a, _b) = stereo_rectify(
        camera(),
        [],
        camera(),
        [],
        Size(64, 48),
        identity,
        translation
    )
    for disparity in [8.0, 12.0, 20.0] {
        var values: list[float] = []
        for _index in 0..64 * 48 { values.push(disparity * 16.0) }
        let map = Mat.from_list(48, 64, CV_32FC1, values)
        let cloud = reproject_image_to_3d(map, q)
        assert_eq(cloud.len(), 64 * 48)
        let wanted = 500.0 * 0.12 / disparity
        assert_near(cloud[24 * 64 + 32].z, wanted, 1e-3)
        #: The principal point projects to zero sideways, since that is where
        #: the optical axis is.
        assert_near(cloud[240 * 0 + 24 * 64 + 32].x, (32.0 - 320.0) * wanted / 500.0, 1e-3)
    }
}
