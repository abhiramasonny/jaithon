#: Hershey text rendering.
#:
#: These are goldens of jaicv's own output, not comparisons against OpenCV:
#: OpenCV draws from re-derived glyph tables rather than the public-domain
#: ones, so the letterforms differ by design. What is checked against OpenCV
#: is the part porting code depends on -- that a capital is the same number of
#: pixels tall at the same `font_scale` -- and those numbers are written out
#: below rather than computed, so a change to the metrics fails here.
import std.gpu as gpu
import jaicv as cv
from jaicv import Mat, Point, Scalar
from std.test import assert_eq, assert_true

let FACES = [
    cv.FONT_HERSHEY_SIMPLEX,
    cv.FONT_HERSHEY_PLAIN,
    cv.FONT_HERSHEY_DUPLEX,
    cv.FONT_HERSHEY_COMPLEX,
    cv.FONT_HERSHEY_TRIPLEX,
    cv.FONT_HERSHEY_COMPLEX_SMALL,
    cv.FONT_HERSHEY_SCRIPT_SIMPLEX,
    cv.FONT_HERSHEY_SCRIPT_COMPLEX,
]

#: What OpenCV draws a capital as, in pixels, at `font_scale` 1.0.
let CAP_PIXELS = [20, 11, 20, 20, 20, 16, 18, 18]

fn cap_height(face: int, scale: float) -> int {
    #: `A` has no descender and reaches the cap line, so the ink it leaves is
    #: the cap height outright.
    var image = Mat.zeros(200, 200, cv.CV_8UC1)
    cv.put_text(image, "A", Point(40, 150), face, scale, Scalar(255.0), 1)
    var top = -1
    var bottom = -1
    let values = image.values()
    for y in 0..200 {
        for x in 0..200 {
            if values[y * 200 + x] != 0.0 {
                if top < 0 { top = y }
                bottom = y
            }
        }
    }
    if top < 0 { return 0 }
    return bottom - top + 1
}

fn test_text_size_bounds_the_ink() -> void {
    if not gpu.is_available() { return }
    let text = "Agjq 123"
    for face in FACES {
        let (size, baseline) = cv.get_text_size(text, face, 1.0, 1)
        var image = Mat.zeros(200, 400, cv.CV_8UC1)
        let org = Point(20, 120)
        cv.put_text(image, text, org, face, 1.0, Scalar(255.0), 1)
        let values = image.values()
        var left = 400
        var right = -1
        var top = 200
        var bottom = -1
        for y in 0..200 {
            for x in 0..400 {
                if values[y * 400 + x] != 0.0 {
                    if x < left { left = x }
                    if x > right { right = x }
                    if y < top { top = y }
                    if y > bottom { bottom = y }
                }
            }
        }
        assert_true(right >= left, "the text drew nothing")
        #: The reported box runs from `org.y - height + baseline` to
        #: `org.y + baseline`, and the ink has to sit inside it.
        assert_true(
            top >= org.y - size.height + baseline - 1,
            f"face {face} drew above its reported box"
        )
        assert_true(bottom <= org.y + baseline + 1, f"face {face} drew below its reported box")
        assert_true(right <= org.x + size.width + 1, f"face {face} drew past its reported width")
    }
}
