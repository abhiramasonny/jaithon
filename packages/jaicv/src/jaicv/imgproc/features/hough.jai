import std.math
from std.core import Printable
from std.gpu import Buffer
from ...core.mat import Mat, f32_bits
from ...core.types import CV_32F, Point, Point2f, Size
from ..filter import blur, sobel
from .kernels import kernel_for

#: A line as the Hough transform reports it: how far it passes from the origin
#: and at what angle.
pub class HoughLine: Printable {
    pub let rho: float
    pub let theta: float
    pub let votes: int

    pub fn init(self, rho: float, theta: float, votes: int) {
        self.rho = rho
        self.theta = theta
        self.votes = votes
    }

    pub fn to_str(self) -> str {
        return f"HoughLine(rho={self.rho}, theta={self.theta}, votes={self.votes})"
    }

    fn __str__(self) -> str { return self.to_str() }
}

#: Find lines by the classic Hough transform.
#:
#: `rho` and `theta` are the resolution of the accumulator; a pixel votes for
#: every line through it, and a cell with more than `threshold` votes that also
#: beats its four neighbours is reported. Lines come back strongest first.
pub fn hough_lines(
    image: Mat,
    rho: float,
    theta: float,
    threshold: int,
    lines_max: int = 0
) -> list[HoughLine] {
    if image.channels() != 1 { throw ValueError("hough_lines needs a single-channel Mat") }
    if rho <= 0.0 or theta <= 0.0 {
        throw ValueError("the accumulator resolution has to be positive")
    }
    image.flush()
    let rows = image.rows
    let cols = image.cols
    let values = image.to_list()

    let angles = int(math.floor(math.PI / theta + 0.5))
    let distances = int(math.floor(float((cols + rows) * 2 + 1) / rho + 0.5))
    if angles <= 0 or distances <= 0 { return [] }
    let inverse = 1.0 / rho

    var table_sin: list[float] = []
    var table_cos: list[float] = []
    for index in 0..angles {
        let angle = float(index) * theta
        table_sin.push(math.sin(angle) * inverse)
        table_cos.push(math.cos(angle) * inverse)
    }

    #: A one-cell border round the accumulator means the peak test never has to
    #: check whether it is at an edge.
    let width = distances + 2
    var accumulator: list[int] = []
    for _index in 0..(angles + 2) * width { accumulator.push(0) }
    let centre = (distances - 1) // 2

    let cells = (angles + 2) * width
    let votes_buffer = Buffer(cells)
    votes_buffer.fill_zero()
    let cos_buffer = Buffer(angles)
    cos_buffer.upload(table_cos)
    let sin_buffer = Buffer(angles)
    sin_buffer.upload(table_sin)
    kernel_for("hough_accumulate").dispatch_async(
        [image.storage, votes_buffer, cos_buffer, sin_buffer],
        rows * cols,
        [rows * cols, cols, angles, distances, width, centre, image.offset, image.step_]
    )
    let counted_buffer = Buffer(cells)
    kernel_for("hough_collect").dispatch_async([votes_buffer, counted_buffer], cells, [cells])
    let counted = counted_buffer.download()
    for index in 0..cells { accumulator[index] = int(counted[index] + 0.5) }
    counted_buffer.free()
    votes_buffer.free()
    cos_buffer.free()
    sin_buffer.free()

    var found: list[HoughLine] = []
    for index in 0..angles {
        for distance in 0..distances {
            let base = (index + 1) * width + distance + 1
            let votes = accumulator[base]
            if votes <= threshold { continue }
            #: Strictly greater on the two neighbours behind and merely at
            #: least as great on the two ahead, which is what stops a plateau
            #: of equal votes being reported twice.
            if votes <= accumulator[base - 1] or votes < accumulator[base + 1] { continue }
            if votes <= accumulator[base - width] or votes < accumulator[base + width] { continue }
            found.push(
                HoughLine(
                    (float(distance) - float(distances - 1) * 0.5) * rho,
                    float(index) * theta,
                    votes
                )
            )
        }
    }

    #: Most votes first, sorted rather than inserted one at a time: a busy
    #: edge map produces thousands of lines, and placing each into an ordered
    #: list costs the square of that.
    let ordered = found.sort(key: |line| line.votes, reverse: true)
    if lines_max > 0 and ordered.len() > lines_max {
        var trimmed: list[HoughLine] = []
        for index in 0..lines_max { trimmed.push(ordered[index]) }
        return trimmed
    }
    return ordered
}

#: A line segment, as the probabilistic Hough transform reports it.
pub class HoughSegment: Printable {
    pub let start: Point
    pub let end: Point

    pub fn init(self, start: Point, end: Point) {
        self.start = start
        self.end = end
    }

    pub fn to_str(self) -> str { return f"HoughSegment({self.start}, {self.end})" }

    fn __str__(self) -> str { return self.to_str() }
}

#: Find line segments rather than infinite lines.
#:
#: The accumulator is filled the same way, but a peak is then walked back along
#: the image to find where the line actually starts and stops, and its pixels
#: are removed so the next peak is a different line.
#:
#: OpenCV shuffles the edge pixels with its own generator before doing this, so
#: which of several equally good segments it finds first is not reproducible
#: here; this walks the pixels in raster order instead, which is deterministic.
pub fn hough_lines_p(
    image: Mat,
    rho: float,
    theta: float,
    threshold: int,
    min_line_length: float = 0.0,
    max_line_gap: float = 0.0
) -> list[HoughSegment] {
    if image.channels() != 1 { throw ValueError("hough_lines_p needs a single-channel Mat") }
    image.flush()
    let rows = image.rows
    let cols = image.cols
    var alive = image.to_list()
    var out: list[HoughSegment] = []

    loop {
        let remaining = Mat.from_list(rows, cols, image.type_(), alive)
        let lines = hough_lines(remaining, rho, theta, threshold, 1)
        if lines.len() == 0 { break }
        let line = lines[0]
        let (start, end, cleared) = trace_segment(alive, rows, cols, line, max_line_gap)
        if not cleared { break }
        let dx = float(end.x - start.x)
        let dy = float(end.y - start.y)
        if math.sqrt(dx * dx + dy * dy) >= min_line_length { out.push(HoughSegment(start, end)) }
    }
    return out
}

fn trace_segment(
    alive: list[float],
    rows: int,
    cols: int,
    line: HoughLine,
    max_gap: float
) -> tuple[Point, Point, bool] {
    #: Every lit pixel within half a cell of the line belongs to it; the run
    #: between the first and last of them, allowing gaps up to `max_gap`, is
    #: the segment.
    let ct = math.cos(line.theta)
    let st = math.sin(line.theta)
    var on_line: list[int] = []
    for y in 0..rows {
        for x in 0..cols {
            if alive[y * cols + x] == 0.0 { continue }
            if math.fabs(float(x) * ct + float(y) * st - line.rho) > 0.71 { continue }
            on_line.push(y * cols + x)
        }
    }
    if on_line.len() == 0 { return (Point(0, 0), Point(0, 0), false) }

    var best_first = 0
    var best_last = 0
    var first = 0
    var previous = on_line[0]
    var best_length = -1.0
    for index in 0..on_line.len() {
        let cell = on_line[index]
        if index > 0 {
            let py = previous // cols
            let px = previous - py * cols
            let cy = cell // cols
            let cx = cell - cy * cols
            let gap = math.sqrt(float((cx - px) * (cx - px) + (cy - py) * (cy - py)))
            if gap > max_gap + 1.5 {
                let length = run_length(on_line[first], on_line[index - 1], cols)
                if length > best_length {
                    best_length = length
                    best_first = first
                    best_last = index - 1
                }
                first = index
            }
        }
        previous = cell
    }
    let length = run_length(on_line[first], on_line[on_line.len() - 1], cols)
    if length > best_length {
        best_first = first
        best_last = on_line.len() - 1
    }

    for index in best_first..best_last + 1 { alive[on_line[index]] = 0.0 }
    let a = on_line[best_first]
    let b = on_line[best_last]
    return (Point(a - a // cols * cols, a // cols), Point(b - b // cols * cols, b // cols), true)
}

fn run_length(from_cell: int, to_cell: int, cols: int) -> float {
    let ay = from_cell // cols
    let ax = from_cell - ay * cols
    let by = to_cell // cols
    let bx = to_cell - by * cols
    return math.sqrt(float((bx - ax) * (bx - ax) + (by - ay) * (by - ay)))
}

#: A circle the Hough transform found.
pub class HoughCircle: Printable {
    pub let centre: Point2f
    pub let radius: float
    pub let votes: int

    pub fn init(self, centre: Point2f, radius: float, votes: int) {
        self.centre = centre
        self.radius = radius
        self.votes = votes
    }

    pub fn to_str(self) -> str {
        return f"HoughCircle({self.centre}, r={self.radius}, votes={self.votes})"
    }

    fn __str__(self) -> str { return self.to_str() }
}

#: Find circles by the gradient Hough method.
#:
#: Each edge pixel votes along its own gradient, so centres accumulate where
#: the gradients point at each other; the radius is then chosen by a second
#: vote over the distances from the centre to the edge pixels around it.
#:
#: `dp` is how much coarser the centre accumulator is than the image,
#: `min_dist` how far apart two circles have to be, `param1` the upper Canny
#: threshold used to find the edges, and `param2` how many votes a centre
#: needs. This follows OpenCV's method but not its exact peak bookkeeping, so
#: the circles agree in position and radius rather than to the last decimal.
pub fn hough_circles(
    image: Mat,
    dp: float = 1.0,
    min_dist: float = 10.0,
    param1: float = 100.0,
    param2: float = 30.0,
    min_radius: int = 0,
    max_radius: int = 0
) -> list[HoughCircle] {
    if image.channels() != 1 { throw ValueError("hough_circles needs a single-channel Mat") }
    if dp <= 0.0 { throw ValueError("the accumulator scale has to be positive") }
    let smoothed = blur(image, Size(3, 3))
    let dx = sobel(smoothed, CV_32F, 1, 0, ksize: 3)
    let dy = sobel(smoothed, CV_32F, 0, 1, ksize: 3)

    let rows = image.rows
    let cols = image.cols
    let acc_rows = int(float(rows) / dp) + 1
    let acc_cols = int(float(cols) / dp) + 1
    var accumulator: list[int] = []
    for _index in 0..acc_rows * acc_cols { accumulator.push(0) }

    let upper = if max_radius > 0 { max_radius } else { max(rows, cols) }
    let lower = max(min_radius, 1)
    let edge_floor = param1 * 0.5

    let cells = acc_rows * acc_cols
    let votes_buffer = Buffer(cells)
    votes_buffer.fill_zero()
    let mask_buffer = Buffer(rows * cols)
    kernel_for("hough_circle_vote").dispatch_async(
        [dx.storage, dy.storage, votes_buffer, mask_buffer],
        rows * cols,
        [rows * cols, cols, acc_rows, acc_cols, lower, upper, f32_bits(dp), f32_bits(edge_floor)]
    )
    smoothed.release()
    dx.release()
    dy.release()
    let counted_buffer = Buffer(cells)
    kernel_for("hough_collect").dispatch_async([votes_buffer, counted_buffer], cells, [cells])
    let counted = counted_buffer.download()
    for index in 0..cells { accumulator[index] = int(counted[index] + 0.5) }
    let flags = mask_buffer.download()
    var edges: list[int] = []
    for index in 0..rows * cols {
        if flags[index] != 0.0 { edges.push(index) }
    }
    votes_buffer.free()
    counted_buffer.free()

    var centres: list[int] = []
    for y in 1..acc_rows - 1 {
        for x in 1..acc_cols - 1 {
            let here = accumulator[y * acc_cols + x]
            if float(here) < param2 { continue }
            var peak = true
            for dy2 in -1..2 {
                for dx2 in -1..2 {
                    if dy2 == 0 and dx2 == 0 { continue }
                    if accumulator[(y + dy2) * acc_cols + x + dx2] > here {
                        peak = false
                        break
                    }
                }
                if not peak { break }
            }
            if peak { centres.push(y * acc_cols + x) }
        }
    }

    #: Strongest first, sorted rather than inserted one at a time -- the same
    #: point as in `good_features_to_track`.
    let ordered = centres.sort(key: |cell| accumulator[cell], reverse: true)

    #: One pair of buffers for every centre rather than a pair each: a busy
    #: frame produces hundreds of candidates, and allocating and releasing two
    #: buffers apiece costs more than the votes do.
    let radius_buffer = Buffer(upper + 1)
    let radius_counts = Buffer(upper + 1)
    var out: list[HoughCircle] = []
    for cell in ordered {
        let ay = cell // acc_cols
        let ax = cell - ay * acc_cols
        let cx = (float(ax) + 0.5) * dp
        let cy = (float(ay) + 0.5) * dp
        var clear = true
        for existing in out {
            let ex = existing.centre.x - cx
            let ey = existing.centre.y - cy
            if math.sqrt(ex * ex + ey * ey) < min_dist {
                clear = false
                break
            }
        }
        if not clear { continue }

        #: The radius is whichever distance the most edge pixels around this
        #: centre agree on.
        radius_buffer.fill_zero()
        kernel_for("hough_radius_vote").dispatch_async(
            [mask_buffer, radius_buffer],
            rows * cols,
            [rows * cols, cols, lower, upper, f32_bits(cx), f32_bits(cy)]
        )
        kernel_for("hough_collect").dispatch_async(
            [radius_buffer, radius_counts],
            upper + 1,
            [upper + 1]
        )
        let votes = radius_counts.download()
        var best = lower
        for radius in lower..upper + 1 {
            if votes[radius] > votes[best] { best = radius }
        }
        if votes[best] == 0.0 { continue }
        out.push(HoughCircle(Point2f(cx, cy), float(best), accumulator[cell]))
    }
    radius_buffer.free()
    radius_counts.free()
    mask_buffer.free()
    return out
}
