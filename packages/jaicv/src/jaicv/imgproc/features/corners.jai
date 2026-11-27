import std.math
from std.gpu import Buffer
from std.os import env_or
from ...core.mat import Mat, f32_bits
from ...core.stats import min_max
from ...core.types import BORDER_DEFAULT, CV_32F, CV_MAKETYPE, Point2f, Size
from ..filter import box_filter, sobel
from .kernels import kernel_for

fn structure_tensor(src: Mat, block_size: int, aperture_size: int) -> Mat {
    #: OpenCV scales the derivatives so the response does not depend on the
    #: aperture, the block, or the depth, and the constant below is that
    #: scaling written out.
    var scale = float(1 << aperture_size - 1) * float(block_size)
    if src.depth() < CV_32F { scale *= 255.0 }
    scale = 1.0 / scale

    let dx = sobel(
        src,
        CV_32F,
        1,
        0,
        ksize: aperture_size,
        scale: scale,
        border_mode: BORDER_DEFAULT
    )
    let dy = sobel(
        src,
        CV_32F,
        0,
        1,
        ksize: aperture_size,
        scale: scale,
        border_mode: BORDER_DEFAULT
    )
    #: Not zeroed: the covariance kernel writes every element.
    let cov = Mat(src.rows, src.cols, CV_MAKETYPE(CV_32F, 3))
    let count = src.rows * src.cols
    if count == 0 {
        dx.release()
        dy.release()
        return cov
    }
    kernel_for("feature_covariance").dispatch_async(
        [dx.storage, dy.storage, cov.storage],
        count,
        [count, src.cols, dx.offset, dx.step_, dy.offset, dy.step_, cov.offset, cov.step_]
    )
    cov.invalidate()
    dx.release()
    dy.release()
    #: The window sums rather than averages, which is why this asks the box
    #: filter not to normalise.
    let summed = box_filter(
        cov,
        CV_32F,
        Size(block_size, block_size),
        normalize: false,
        border_mode: BORDER_DEFAULT
    )
    cov.release()
    return summed
}

#: Harris's corner response.
#:
#: High where the image bends in two directions at once, negative along an
#: edge, near zero on flat ground. `k` trades corners against edges; OpenCV's
#: examples use values between 0.04 and 0.06.
pub fn corner_harris(
    src: Mat,
    block_size: int = 3,
    aperture_size: int = 3,
    k: float = 0.04
) -> Mat {
    if src.channels() != 1 { throw ValueError("corner_harris needs a single-channel Mat") }
    src.flush()
    let cov = structure_tensor(src, block_size, aperture_size)
    let out = Mat(src.rows, src.cols, CV_MAKETYPE(CV_32F, 1))
    let count = src.rows * src.cols
    if count == 0 {
        cov.release()
        return out
    }
    kernel_for("feature_harris").dispatch_async(
        [cov.storage, out.storage],
        count,
        [count, src.cols, cov.offset, cov.step_, out.offset, out.step_, f32_bits(k)]
    )
    out.invalidate()
    cov.release()
    return out
}

#: The smaller eigenvalue of the structure tensor, which is Shi and Tomasi's
#: corner measure.
pub fn corner_min_eigen_val(src: Mat, block_size: int = 3, aperture_size: int = 3) -> Mat {
    if src.channels() != 1 { throw ValueError("corner_min_eigen_val needs a single-channel Mat") }
    src.flush()
    let cov = structure_tensor(src, block_size, aperture_size)
    let out = Mat(src.rows, src.cols, CV_MAKETYPE(CV_32F, 1))
    let count = src.rows * src.cols
    if count == 0 {
        cov.release()
        return out
    }
    kernel_for("feature_min_eigen").dispatch_async(
        [cov.storage, out.storage],
        count,
        [count, src.cols, cov.offset, cov.step_, out.offset, out.step_]
    )
    out.invalidate()
    cov.release()
    return out
}

#: The strongest corners, spread out.
#:
#: Corners weaker than `quality_level` times the strongest are dropped, then
#: the rest are taken in order of strength, skipping any that fall within
#: `min_distance` of one already taken. `use_harris` picks Harris's response
#: instead of Shi and Tomasi's.
#: How many threads a corner-hunting group runs, which is also how the
#: groups' finds are numbered off against each other.
#: Matched by `CORNER_SCAN_GROUP` in the kernel source.
const CORNER_GROUP = 256

#: Slices of the response range the candidates are counted into.
const CORNER_BUCKETS = 1024

#: How many candidates to bring back for every corner asked for. The greedy
#: spacing pass throws away everything too near a corner it already has, so
#: it reads well past `max_corners` before it fills; this is the margin, and
#: running out of it falls back to the whole frame rather than a short answer.
const CORNER_MARGIN = 32

#: Keep the strongest corners that are far enough apart, in the order given.
#:
#: A body of its own because the tier declines a whole function for one call
#: it cannot compile, and `good_features_to_track` is nothing but calls --
#: dispatches, downloads, buffer frees. Left inline this loop ran interpreted
#: at about eighty nanoseconds a distance check, which on a textured 1080p
#: frame was longer than finding the corners had taken. Nothing in here is a
#: call: the answer is written into room the caller set aside rather than
#: pushed, and the positions arrive as plain floats so no conversion is
#: needed.
#:
#: `flat` holds the kept positions as x, y pairs and `spots` the candidates
#: the same way. The return is how many pairs of `flat` were written.
fn space_out(spots: list[float], ordered: list[int], squared: float, flat: list[float]) -> int {
    var taken = 0
    let room = flat.len() // 2
    for index in ordered {
        if taken >= room { break }
        let x = spots[index * 2]
        let y = spots[index * 2 + 1]
        var clear = true
        var at = 0
        while at < taken {
            let dx = flat[at * 2] - x
            let dy = flat[at * 2 + 1] - y
            if dx * dx + dy * dy < squared {
                clear = false
                break
            }
            at += 1
        }
        if clear {
            flat[taken * 2] = x
            flat[taken * 2 + 1] = y
            taken += 1
        }
    }
    return taken
}

#: Slices of the float bit pattern the survey counts corners into: the top
#: sixteen bits of every non-negative float.
const CORNER_SLICES = 32768

#: Whether `good_features_to_track` surveys the response in one pass for its
#: strongest value and its corner counts. `JAICV_GF_SURVEY=0` takes the
#: maximum with `min_max` and then counts against the floor, two read backs;
#: the answer is the same either way.
let _GF_SURVEY = env_or("JAICV_GF_SURVEY", "1") != "0"

#: Dispatch the survey; the returned buffer holds the count in every slice and
#: then the strongest response, all as floats, once the work has run.
fn survey_corners(response: Mat, plane: Mat, opened: int) -> Buffer {
    let top = Buffer(1)
    top.fill_zero()
    let counts = Buffer(CORNER_SLICES)
    counts.fill_zero()
    kernel_for("corner_survey").dispatch_async(
        [response.storage, plane.storage, top, counts],
        response.rows * response.cols,
        [
            response.rows,
            response.cols,
            response.offset,
            response.step_,
            plane.offset,
            plane.step_,
            opened,
        ]
    )
    let read = Buffer(CORNER_SLICES + 1)
    kernel_for("corner_survey_read").dispatch_async(
        [top, counts, read],
        CORNER_SLICES + 1,
        [CORNER_SLICES]
    )
    top.free()
    counts.free()
    return read
}

#: Whether `strongest_first` may select the strongest few instead of ranking
#: every candidate. `JAICV_GF_SELECT=0` always ranks them all; the answer is the
#: same either way.
let _GF_SELECT = env_or("JAICV_GF_SELECT", "1") != "0"

#: Candidate indices strongest first, equal strengths in the order found --
#: but only the first `wanted` of that order, or all of it when `wanted` is
#: zero.
#:
#: Ranking everything costs a key call per candidate, and on a frame with large
#: flat or repeating stretches tens of thousands of candidates tie at the cut:
#: 57,608 of them, with four distinct strengths, for 6,400 wanted, which was
#: 2.3 ms of an 8 ms call. Every candidate stronger than the `wanted`-th
#: strongest is in the prefix, so those are ranked, and the rest of the prefix
#: is candidates equal to it, in the order found. Finding that strength is a
#: sort of the bare values, which needs no key call.
#:
#: When there are only a handful of distinct strengths -- the frame where ties
#: are the problem -- even that sort is more than is needed: the candidates
#: are dealt into one list per strength as they come, which keeps each list in
#: the order found, and the lists read strongest first are the ranking.
fn strongest_first(strengths: list[float], found: int, wanted: int) -> list[int] {
    if wanted <= 0 or found <= wanted * 2 or not _GF_SELECT {
        var order: list[int] = []
        for index in 0..found { order.push(index) }
        return order.sort(key: |index| strengths[index], reverse: true)
    }
    var levels: list[float] = []
    var members: list[list[int]] = []
    if deal_by_strength(strengths, found, levels, members) {
        var by_level = [at for at in 0..levels.len()]
        by_level.sort(key: |at| levels[at], reverse: true)
        var ordered: list[int] = []
        for at in by_level {
            for index in members[at] {
                if ordered.len() >= wanted { return ordered }
                ordered.push(index)
            }
        }
        return ordered
    }
    let level = strengths.sorted(reverse: true)[wanted - 1]
    var above: list[int] = []
    var tied: list[int] = []
    split_at_level(strengths, found, level, wanted, above, tied)
    var ordered = above.sort(key: |index| strengths[index], reverse: true)
    var at = 0
    while ordered.len() < wanted {
        ordered.push(tied[at])
        at += 1
    }
    return ordered
}

#: Most distinct strengths `deal_by_strength` keeps lists for.
const FEW_STRENGTHS = 8

#: Deal candidate indices into one list per distinct strength, in the order
#: found, or give up and return false once there are more than `FEW_STRENGTHS`
#: of them. A body of its own so the loop compiles.
fn deal_by_strength(
    strengths: list[float],
    found: int,
    levels: list[float],
    members: list[list[int]]
) -> bool {
    #: No return inside the loop: the tier will not enter a loop that has one.
    var dealt = true
    for index in 0..found {
        let strength = strengths[index]
        var at = 0
        while at < levels.len() and levels[at] != strength { at += 1 }
        if at == levels.len() {
            if at == FEW_STRENGTHS {
                dealt = false
                break
            }
            levels.push(strength)
            members.push([])
        }
        members[at].push(index)
    }
    return dealt
}

#: The candidates stronger than `level`, and the first `limit` equal to it,
#: each in the order found. A body of its own so the loop compiles.
fn split_at_level(
    strengths: list[float],
    found: int,
    level: float,
    limit: int,
    above: list[int],
    tied: list[int]
) -> void {
    for index in 0..found {
        let strength = strengths[index]
        if strength > level {
            above.push(index)
        } elif strength == level and tied.len() < limit {
            tied.push(index)
        }
    }
}

pub fn good_features_to_track(
    image: Mat,
    max_corners: int,
    quality_level: float,
    min_distance: float,
    mask: Mat? = null,
    block_size: int = 3,
    use_harris: bool = false,
    k: float = 0.04,
    all_candidates: bool = false
) -> list[Point2f] {
    if quality_level <= 0.0 { throw ValueError("the quality level has to be positive") }
    if min_distance < 0.0 { throw ValueError("the minimum distance cannot be negative") }
    let response = if use_harris {
        corner_harris(image, block_size, 3, k)
    } else {
        corner_min_eigen_val(image, block_size, 3)
    }
    let rows = response.rows
    let cols = response.cols
    if rows * cols == 0 {
        response.release()
        return []
    }
    response.flush()
    let mask_image = mask
    if mask_image is not null { mask_image.flush() }
    let plane = if mask_image is null { response } else { mask_image }
    #: Every pixel could be a peak -- a flat response above the floor makes
    #: them all one -- so the room set aside is the whole frame.
    let limit = rows * cols
    let groups = (limit + CORNER_GROUP - 1) // CORNER_GROUP
    let opened = if mask_image is null { 0 } else { 1 }

    #: The strongest response sets the floor. The survey finds it and counts
    #: the corners in every slice above zero in the same pass, so one read back
    #: serves both the floor and the cut below.
    var strongest = 0.0
    var survey: Buffer? = null
    if _GF_SURVEY {
        let read = survey_corners(response, plane, opened)
        strongest = read.download(CORNER_SLICES, 1)[0]
        survey = read
    } else {
        let (_low, high) = min_max(response)
        strongest = high
    }
    #: A quality level above one puts the floor above the strongest, which
    #: leaves nothing, as it does in OpenCV.
    if strongest <= 0.0 or quality_level > 1.0 and strongest * quality_level > strongest {
        let surveyed = survey
        if surveyed is not null { surveyed.free() }
        response.release()
        return []
    }
    let floor_value = strongest * quality_level

    #: Whether a pixel is a peak does not depend on the floor, so raising the
    #: floor takes away exactly the weakest candidates and leaves the rest
    #: untouched. That makes it safe to ask only for the strongest few
    #: thousand: on a textured frame there are tens of thousands, and ranking
    #: and walking all of them costs more than finding them did.
    let wanted = if max_corners > 0 and not all_candidates {
        max_corners * CORNER_MARGIN
    } else {
        0
    }
    var emit_bits = f32_bits(floor_value)
    var room = limit
    var whole_frame = true
    let surveyed = survey
    if wanted > 0 and surveyed is not null {
        #: Slices are whole: a cut strictly above the floor's own slice starts
        #: above the floor, and every corner counted from there down to it is
        #: one the emit will find.
        let low_slice = f32_bits(floor_value) >> 16
        let high_slice = f32_bits(strongest) >> 16
        let tally = surveyed.download(low_slice, high_slice - low_slice + 1)
        var running = 0
        var cut = 0
        for index in 0..tally.len() {
            let at = tally.len() - 1 - index
            running += int(tally[at] + 0.5)
            if running >= wanted {
                cut = at
                break
            }
        }
        if cut > 0 {
            let cut_slice = low_slice + cut
            emit_bits = cut_slice << 16
            room = running
            whole_frame = false
        }
    } elif wanted > 0 {
        let low_bits = f32_bits(floor_value)
        let slice = (f32_bits(strongest) - low_bits) // CORNER_BUCKETS + 1
        let counts = Buffer(CORNER_BUCKETS)
        counts.fill_zero()
        kernel_for("corner_bucket").dispatch_async(
            [response.storage, plane.storage, counts],
            limit,
            [
                rows,
                cols,
                response.offset,
                response.step_,
                plane.offset,
                plane.step_,
                opened,
                f32_bits(floor_value),
                slice,
                CORNER_BUCKETS,
            ]
        )
        let read = Buffer(CORNER_BUCKETS)
        kernel_for("hough_collect").dispatch_async([counts, read], CORNER_BUCKETS, [CORNER_BUCKETS])
        let tally = read.download()
        counts.free()
        read.free()

        var running = 0
        var cut = 0
        for index in 0..CORNER_BUCKETS {
            let at = CORNER_BUCKETS - 1 - index
            running += int(tally[at] + 0.5)
            if running >= wanted {
                cut = at
                break
            }
        }
        #: `running` is exactly how many candidates sit at or above the cut,
        #: so the room set aside is the answer's size rather than the frame's.
        if cut > 0 {
            emit_bits = low_bits + cut * slice
            room = running
            whole_frame = false
        }
    }

    if surveyed is not null { surveyed.free() }

    let where = [
        rows,
        cols,
        response.offset,
        response.step_,
        plane.offset,
        plane.step_,
        opened,
        emit_bits,
    ]
    let tallies = Buffer(groups)
    let bases = Buffer(groups)
    let total = Buffer(1)
    kernel_for("corner_count").dispatch_async(
        [response.storage, plane.storage, tallies],
        groups * CORNER_GROUP,
        where,
        group_size: CORNER_GROUP
    )
    kernel_for("corner_scan").dispatch_async(
        [tallies, bases, total],
        CORNER_GROUP,
        [groups],
        group_size: CORNER_GROUP
    )
    let spots = Buffer(room * 2)
    let scores = Buffer(room)
    kernel_for("corner_emit").dispatch_async(
        [response.storage, plane.storage, bases, spots, scores],
        groups * CORNER_GROUP,
        where + [room],
        group_size: CORNER_GROUP
    )
    let found = min(room, int(total.download()[0]))
    let candidates = if found == 0 { [] } else { spots.download(count: found * 2) }
    let strengths = if found == 0 { [] } else { scores.download(count: found) }
    tallies.free()
    bases.free()
    total.free()
    spots.free()
    scores.free()
    #: `plane` is either this or the caller's mask, and only this is ours.
    response.release()

    #: Strongest first, and equal strengths in the order they were found --
    #: which is raster order, because that is how the device laid them out.
    #: Inserting each candidate into a sorted list instead makes the work grow
    #: with the square of how many there are, and on a textured frame there
    #: are tens of thousands: 640 by 480 took 28 seconds that way, nearly all
    #: of it shuffling a list along.
    var ordered = strongest_first(strengths, found, wanted)

    let room_for = if max_corners > 0 { min(max_corners, found) } else { found }
    var flat = [0.0 for _slot in 0..room_for * 2]
    let squared = min_distance * min_distance
    var taken = space_out(candidates, ordered, squared, flat)
    if taken < room_for and ordered.len() < found {
        #: The strongest few did not fill the answer, so rank every candidate
        #: and walk them again from the top.
        ordered = strongest_first(strengths, found, 0)
        taken = space_out(candidates, ordered, squared, flat)
    }
    var kept: list[Point2f] = []
    for index in 0..taken { kept.push(Point2f(flat[index * 2], flat[index * 2 + 1])) }
    #: Reading every candidate without filling the answer means the margin
    #: was not enough, and the ones left out might have filled it. Nothing
    #: about the frame says how wide the margin has to be, so the honest way
    #: out is to go back and do the whole frame.
    if not whole_frame and kept.len() < max_corners {
        return good_features_to_track(
            image,
            max_corners,
            quality_level,
            min_distance,
            mask,
            block_size,
            use_harris,
            k,
            all_candidates: true
        )
    }
    return kept
}

#: Move corner estimates onto their true sub-pixel positions.
#:
#: Around a real corner every image gradient is perpendicular to the vector
#: from the corner, so the point where that holds best is found by solving a
#: small system, and iterating on it converges within a pixel or so.
pub fn corner_sub_pix(
    image: Mat,
    corners: list[Point2f],
    window: Size = Size(5, 5),
    iterations: int = 20,
    epsilon: float = 0.03
) -> list[Point2f] {
    if image.channels() != 1 { throw ValueError("corner_sub_pix needs a single-channel Mat") }
    image.flush()
    let values = image.to_list()
    let rows = image.rows
    let cols = image.cols
    var out: list[Point2f] = []

    for corner in corners {
        var cx = corner.x
        var cy = corner.y
        for _pass in 0..iterations {
            var a = 0.0
            var b = 0.0
            var c = 0.0
            var bx = 0.0
            var by = 0.0
            for dy in -window.height..window.height + 1 {
                for dx in -window.width..window.width + 1 {
                    let x = int(cx) + dx
                    let y = int(cy) + dy
                    if x < 1 or y < 1 or x >= cols - 1 or y >= rows - 1 { continue }
                    let gx = (values[y * cols + x + 1] - values[y * cols + x - 1]) * 0.5
                    let gy = (values[(y + 1) * cols + x] - values[(y - 1) * cols + x]) * 0.5
                    let weight = gx * gx + gy * gy
                    if weight <= 0.0 { continue }
                    a += gx * gx
                    b += gx * gy
                    c += gy * gy
                    bx += gx * gx * float(x) + gx * gy * float(y)
                    by += gx * gy * float(x) + gy * gy * float(y)
                }
            }
            let determinant = a * c - b * b
            if math.fabs(determinant) < 1e-12 { break }
            let nx = (c * bx - b * by) / determinant
            let ny = (a * by - b * bx) / determinant
            let moved = (nx - cx) * (nx - cx) + (ny - cy) * (ny - cy)
            cx = nx
            cy = ny
            if moved < epsilon * epsilon { break }
        }
        out.push(Point2f(cx, cy))
    }
    return out
}
