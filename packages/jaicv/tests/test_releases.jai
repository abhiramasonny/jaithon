#: Every operation gives back the device memory it borrowed.
#:
#: Device memory is not garbage collected, so an intermediate an operation
#: forgets to release outlives the call for good. That is not only a leak: the
#: allocator comes under pressure and everything slows. good-features leaked
#: about 74 MB a call at 1080p and ran at half speed for it; canny, the
#: adaptive threshold, the compound morphology, the edge-preserving filter and
#: optical flow all leaked frames, and every filter leaked its taps.
#:
#: Each case calls an operation a few times, releasing what it returns, and
#: asserts the device holds exactly the buffers it held before. The first call
#: is outside the count, so anything an operation caches once is allowed.
import std.gpu as gpu
from std.test import assert_eq
import jaicv as cv
from jaicv import Mat, Size
from jaicv.core.arith import convert_scale_abs, magnitude, phase
from jaicv.core.stats import norm
from jaicv.core.types import Point2f
from jaicv.imgproc.geometric import get_rotation_matrix_2d, warp_affine
from jaicv.imgproc.hist import equalize_hist
from jaicv.imgproc.misc import phase_correlate
from jaicv.calib3d.calibrate import undistort
from jaicv.imgproc.morph import get_structuring_element, morphology_ex, MORPH_RECT
from jaicv.imgproc.threshold import adaptive_threshold
from jaicv.photo.denoise import detail_enhance, edge_preserving_filter
from jaicv.video.optflow import calc_optical_flow_farneback, calc_optical_flow_pyr_lk
from jaicv.calib3d.stereo import StereoBM, StereoSGBM
from jaicv.objdetect.cascade import CascadeClassifier
from jaicv.objdetect.qr import qr_encode, QRCodeDetector
from jaicv.features2d.detect import BRIEF, ORB, SimpleBlobDetector, SimpleBlobDetectorParams

let ROWS = 48
let COLS = 64

fn picture(kind: int) -> Mat {
    let channels = cv.CV_MAT_CN(kind)
    var values: list[float] = []
    for index in 0..ROWS * COLS * channels { values.push(float(index * 37 % 251)) }
    return Mat.from_list(ROWS, COLS, kind, values)
}

#: Run `work` once to settle any cache, then three more times, and report how
#: many device buffers those three left behind.
fn growth(work: fn() -> Mat) -> int {
    work().release()
    gpu.synchronize()
    let before = gpu.live_buffers()
    for _round in 0..3 { work().release() }
    gpu.synchronize()
    return gpu.live_buffers() - before
}

fn growth_of_points(work: fn() -> int) -> int {
    let _ = work()
    gpu.synchronize()
    let before = gpu.live_buffers()
    for _round in 0..3 { let _ = work() }
    gpu.synchronize()
    return gpu.live_buffers() - before
}

fn test_detectors_flow_and_stereo_release_their_intermediates() -> void {
    if not gpu.is_available() { return }
    let bytes = picture(cv.CV_8UC1)
    let other = picture(cv.CV_8UC1)
    let orb = ORB(40)
    assert_eq(growth_of_points(fn() -> int {
        let (found, described) = orb.detect_and_compute(bytes)
        described.release()
        return found.len()
    }), 0)
    let keys = orb.detect(bytes)
    let brief = BRIEF()
    assert_eq(growth(|| brief.compute(bytes, keys)[1]), 0)
    assert_eq(
        growth_of_points(|| SimpleBlobDetector(SimpleBlobDetectorParams()).detect(bytes).len()),
        0
    )
    assert_eq(growth(|| calc_optical_flow_farneback(bytes, other)), 0)
    let bm = StereoBM(16, 9)
    assert_eq(growth(|| bm.compute(bytes, other)), 0)
    let sgbm = StereoSGBM()
    assert_eq(growth(|| sgbm.compute(bytes, other)), 0)
    let cascade = CascadeClassifier("packages/jaicv/tests/oracle/synthetic_cascade.xml")
    assert_eq(growth_of_points(|| cascade.detect_multi_scale(bytes, 1.1, 0).len()), 0)
    let symbol = qr_encode("jaicv", 0, 2, 4)
    let reader = QRCodeDetector()
    assert_eq(growth_of_points(|| reader.detect_and_decode(symbol)[0].len()), 0)
    bytes.release()
    other.release()
}
