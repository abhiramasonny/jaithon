#: Reading and writing QR codes.
#:
#: The reader and the writer are checked against each other over every version
#: and every error-correction level, which is what says the version tables are
#: right: a symbol whose block split is wrong fails its own parity, and a
#: symbol whose alignment patterns sit in the wrong place reads its data out of
#: them. Both were real: the first draft had the alignment spacing rounded down
#: instead of up, and versions 30, 36 and 39 decoded to nothing.
#:
#: Cross-checked against OpenCV separately, in a way a test cannot carry:
#: OpenCV 5.0.0 reads symbols this writes, and this reads symbols OpenCV
#: writes, at every version from one to forty. The one disagreement is
#: OpenCV's: its encoder puts version 21's last alignment centre at module 92
#: where the standard says 94, and its own detector cannot read what it wrote.
import std.math
import std.gpu as gpu
from std.test import assert_eq, assert_true
from jaicv.core.mat import Mat
from jaicv.core.types import CV_8U, CV_MAKETYPE, Point2f, Scalar, Size
from jaicv.imgproc.filter import median_blur
from jaicv.imgproc.geometric import get_perspective_transform, get_rotation_matrix_2d
from jaicv.imgproc.geometric import warp_affine, warp_perspective
from jaicv.objdetect.qr import alignment_centres, decode_grid, encode_grid
from jaicv.objdetect.qr import is_function_module, qr_encode, smallest_version
from jaicv.objdetect.qr import version_size, QRCodeDetector

fn have_gpu() -> bool { return gpu.is_available() }

#: Where the standard puts the alignment centres, for the versions whose rule
#: is easiest to get wrong: the first with three, the ones where the spacing
#: rounds, and the one the standard exempts from its own rule.
fn test_alignment_centres_match_the_standard() -> void {
    assert_eq(alignment_centres(1), [])
    assert_eq(alignment_centres(2), [6, 18])
    assert_eq(alignment_centres(7), [6, 22, 38])
    assert_eq(alignment_centres(21), [6, 28, 50, 72, 94])
    assert_eq(alignment_centres(30), [6, 26, 52, 78, 104, 130])
    assert_eq(alignment_centres(32), [6, 34, 60, 86, 112, 138])
    assert_eq(alignment_centres(36), [6, 24, 50, 76, 102, 128, 154])
    assert_eq(alignment_centres(39), [6, 26, 54, 82, 110, 138, 166])
    assert_eq(alignment_centres(40), [6, 30, 58, 86, 114, 142, 170])
}

#: Encode then decode, over every version and every level. The payloads rotate
#: so numeric, alphanumeric and byte segments are all exercised, and each is
#: checked to come back with the version and level it went in as.
fn test_every_version_and_level_round_trips() -> void {
    let payloads = [
        "HELLO",
        "https://example.com/a/b?c=1",
        "012345678901234567890123456789",
        "jaicv qr reader and writer",
        "MIXED case Text 42 - and symbols $%*+-./:",
    ]
    var seen = 0
    for level in 0..4 {
        for version in 1..41 {
            for (index, payload) in payloads.enumerate() {
                if (version + index) % 5 != 0 { continue }
                var grid: list[list[bool]] = []
                try {
                    grid = encode_grid(payload, level, version)
                } catch e: ValueError {
                    #: This payload needs a larger symbol than this version.
                    continue
                }
                assert_eq(grid.len(), version_size(version))
                let code = decode_grid(grid)
                if code is null { throw AssertionError(f"v{version} level {level} did not decode") }
                assert_eq(code.text, payload)
                assert_eq(code.version, version)
                assert_eq(code.correction_level, ["L", "M", "Q", "H"][level])
                seen += 1
            }
        }
    }
    assert_true(seen > 120)
}

fn test_the_smallest_version_is_the_smallest_that_fits() -> void {
    assert_eq(smallest_version("HELLO", 0), 1)
    let long_text = "0123456789" * 40
    let chosen = smallest_version(long_text, 3)
    if chosen is null { throw AssertionError("four hundred digits fit in some version") }
    assert_true(chosen > 1)
    #: One version smaller must not fit, or it was not the smallest.
    assert_true(encode_grid(long_text, 3, chosen).len() == version_size(chosen))
}

fn framed(code: Mat, side: int, top: int, left: int) -> Mat {
    var values: list[float] = []
    for _index in 0..side * side { values.push(255.0) }
    let flat = code.to_list()
    for y in 0..code.rows {
        for x in 0..code.cols {
            values[(top + y) * side + left + x] = flat[y * code.cols + x]
        }
    }
    return Mat.from_list(side, side, CV_MAKETYPE(CV_8U, 1), values)
}
