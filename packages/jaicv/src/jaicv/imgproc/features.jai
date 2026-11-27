#: Finding things in an image: template matching, corner responses, and the
#: Hough transforms.
#:
#: The three template-matching sums and the two corner responses run on the
#: device, because both are a fixed window swept over every pixel and that is
#: what a kernel is for. The Hough transforms build an accumulator and then
#: read peaks out of it, which is a scatter followed by a sort, and both halves
#: are on the host.
#:
#: ```
#: let scores = match_template(scene, patch, TM_CCOEFF_NORMED)
#: let (_low, best, _at_low, at_best) = min_max_loc(scores)
#:
#: let corners = good_features_to_track(gray, 50, 0.01, 8.0)
#: let lines = hough_lines(edges, 1.0, PI / 180.0, 90)
#: ```
import std.math
from ..core.mat import Mat
from ..core.types import CV_32F, CV_MAKETYPE
from .common import cached_weights
from .features.kernels import kernel_for
from .features.hough import HoughLine, hough_lines, HoughSegment, hough_lines_p, HoughCircle
from .features.hough import hough_circles
from .features.corners import corner_harris, corner_min_eigen_val, good_features_to_track
from .features.corners import corner_sub_pix
export { HoughLine, hough_lines, HoughSegment, hough_lines_p, HoughCircle, hough_circles }
export { corner_harris, corner_min_eigen_val, good_features_to_track, corner_sub_pix }

#: Sum of squared differences, where less is a better match.
pub const TM_SQDIFF = 0
#: Sum of squared differences over the energy of both, in `[0, 1]`.
pub const TM_SQDIFF_NORMED = 1
#: Cross-correlation, where more is a better match.
pub const TM_CCORR = 2
#: Cross-correlation over the energy of both, in `[0, 1]`.
pub const TM_CCORR_NORMED = 3
#: Cross-correlation after both have had their mean taken out.
pub const TM_CCOEFF = 4
#: The same, scaled into `[-1, 1]`.
pub const TM_CCOEFF_NORMED = 5

#: The classic Hough transform, over a line's distance and angle.
pub const HOUGH_STANDARD = 0
#: The probabilistic Hough transform, which returns segments.
pub const HOUGH_PROBABILISTIC = 1
#: The gradient method, which is what circles are found with.
pub const HOUGH_GRADIENT = 3

#: Slide a template over an image and score every position.
#:
#: The result is `(image.rows - templ.rows + 1)` by `(image.cols - templ.cols
#: + 1)` and `CV_32F`. Which end of it is the best match depends on the method:
#: the two squared-difference forms are best at their smallest, the other four
#: at their largest.
pub fn match_template(image: Mat, templ: Mat, method: int = TM_CCOEFF_NORMED) -> Mat {
    if image.channels() != templ.channels() {
        throw ValueError("the template has to have as many channels as the image")
    }
    if templ.rows > image.rows or templ.cols > image.cols {
        throw ValueError("the template does not fit inside the image")
    }
    if method < 0 or method > 5 {
        throw ValueError(f"template matching method {method} is not one OpenCV defines")
    }
    image.flush()
    templ.flush()

    let rows = image.rows - templ.rows + 1
    let cols = image.cols - templ.cols + 1
    let out = Mat.zeros(rows, cols, CV_MAKETYPE(CV_32F, 1))
    let count = rows * cols
    if count == 0 { return out }

    let cn = templ.channels()
    let area = float(templ.rows * templ.cols)
    var sums = [0.0, 0.0, 0.0, 0.0]
    var energy = 0.0
    let flat = templ.values()
    for index in 0..flat.len() {
        sums[index % cn] += flat[index]
        energy += flat[index] * flat[index]
    }
    #: The norm the centred methods divide by is the template's spread over
    #: every channel at once, taken about each channel's own mean.
    var spread = energy
    for channel in 0..cn { spread -= sums[channel] * sums[channel] / area }
    if spread < 0.0 { spread = 0.0 }
    #: Shared, not made per call: a matrix dropped here was a device buffer
    #: leaked on every match.
    let stats = cached_weights(
        1,
        6,
        [sums[0], sums[1], sums[2], sums[3], energy, math.sqrt(spread)]
    )

    kernel_for("feature_match").dispatch_async(
        [image.storage, templ.storage, out.storage, stats.storage],
        count,
        [
            count,
            cols,
            image.channels(),
            image.offset,
            image.step_,
            templ.rows,
            templ.cols,
            templ.offset,
            templ.step_,
            out.offset,
            out.step_,
            method,
        ]
    )
    out.invalidate()
    return out
}
