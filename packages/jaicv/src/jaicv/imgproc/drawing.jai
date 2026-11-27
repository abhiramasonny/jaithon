#: Lines, rectangles, circles, ellipses, and polygons.
#:
#: These are the one family in jaicv that runs on the host rather than the
#: device. A shape touches a handful of pixels scattered across the image, so a
#: kernel launch per shape would cost more than the drawing does; instead the
#: rasteriser writes into the host mirror and one upload puts the result back.
#: A `Mat` that is only drawn on never leaves the host at all.
#:
#: The algorithms are OpenCV's, down to the rounding: Bresenham for `LINE_8`
#: and `LINE_4`, the midpoint circle, `ellipse2Poly` followed by a polygon
#: fill, and a thick line as a filled quadrilateral with a disc at each end.
#: Coordinates are carried in fixed point with sixteen fractional bits, which
#: is the space `shift` selects into.
#:
#: Everything one pixel wide, every filled polygon, and every filled rectangle
#: or circle comes out pixel for pixel identical to OpenCV. Two cases do not
#: quite: a stroke wider than one pixel and a filled ellipse, both of which go
#: through the fixed-point convex fill, land in the same place and at the same
#: width but disagree on a boundary pixel here and there — OpenCV's span
#: rounding along the two long edges does not follow from its algorithm as
#: published. `tests/test_against_opencv.jai` measures how far, and holds the
#: gap where it is.
#:
#: `LINE_AA` departs further: coverage here comes from the distance to the
#: ideal shape rather than from OpenCV's slope-correction tables, so an
#: anti-aliased shape agrees in position and width but not in every
#: intermediate coverage level.
#:
#: ```
#: rectangle(frame, Point(10, 10), Point(90, 60), Scalar(0.0, 255.0, 0.0), 2)
#: circle(frame, Point(50, 35), 12, Scalar(0.0, 0.0, 255.0), FILLED)
#: ```
import std.math
from ..core.mat import Mat
from ..core.types import LINE_4, LINE_8, LINE_AA, Point, Rect, RotatedRect, Scalar, Size
from .drawing.raster import XY_SHIFT, XY_ONE, CAP_START, CAP_END, cv_round, to_fixed
from .drawing.raster import _native_lines, _native_fill, Painter, clip_line, line_points, PolyEdge
from .drawing.raster import collect_edges, fill_edges, fill_convex, draw_circle, draw_thick
from .drawing.raster import poly_line, ellipse_2_poly, draw_ellipse
export { XY_SHIFT, XY_ONE, CAP_START, CAP_END, Painter, clip_line, line_points, ellipse_2_poly }

#: A crosshair.
pub const MARKER_CROSS = 0
#: A crosshair rotated by forty-five degrees.
pub const MARKER_TILTED_CROSS = 1
#: A star, which is both crosses at once.
pub const MARKER_STAR = 2
#: A diamond.
pub const MARKER_DIAMOND = 3
#: A square.
pub const MARKER_SQUARE = 4
#: A triangle pointing up.
pub const MARKER_TRIANGLE_UP = 5
#: A triangle pointing down.
pub const MARKER_TRIANGLE_DOWN = 6

#: Largest `thickness` any of these accept, which is OpenCV's cap.
pub const MAX_THICKNESS = 32767

#: Draw a line segment.
pub fn line(
    img: Mat,
    pt1: Point,
    pt2: Point,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8,
    shift: int = 0
) -> Mat {
    if thickness <= 0 { throw ValueError("a line needs a thickness of at least one") }
    if thickness > MAX_THICKNESS { throw ValueError(f"a thickness of {thickness} is too large") }
    let painter = Painter(img, colour)
    draw_thick(
        painter,
        to_fixed(pt1, shift),
        to_fixed(pt2, shift),
        thickness,
        line_type,
        CAP_START | CAP_END
    )
    painter.finish()
    return img
}

#: Draw a rectangle between two opposite corners.
#:
#: A negative `thickness`, which `FILLED` spells, fills it instead.
pub fn rectangle(
    img: Mat,
    pt1: Point,
    pt2: Point,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8,
    shift: int = 0
) -> Mat {
    if thickness > MAX_THICKNESS { throw ValueError(f"a thickness of {thickness} is too large") }
    let corners = [pt1, Point(pt2.x, pt1.y), pt2, Point(pt1.x, pt2.y)]
    let painter = Painter(img, colour)
    if thickness >= 0 {
        poly_line(painter, corners, true, thickness, line_type, shift)
    } else {
        fill_convex(painter, corners, line_type, shift)
    }
    painter.finish()
    return img
}

#: Draw a rectangle given as a `Rect`.
pub fn rectangle_rect(
    img: Mat,
    rect: Rect,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8,
    shift: int = 0
) -> Mat {
    let far = Point(rect.x + rect.width - 1, rect.y + rect.height - 1)
    return rectangle(img, Point(rect.x, rect.y), far, colour, thickness, line_type, shift)
}

#: Draw a circle.
pub fn circle(
    img: Mat,
    centre: Point,
    radius: int,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8,
    shift: int = 0
) -> Mat {
    if radius < 0 { throw ValueError("a circle needs a radius of at least zero") }
    if thickness > MAX_THICKNESS { throw ValueError(f"a thickness of {thickness} is too large") }
    let painter = Painter(img, colour)
    if thickness > 1 or line_type == LINE_AA or shift > 0 {
        #: Anything but a hairline is the ellipse path, so a thick ring comes
        #: out the same width all the way round.
        let scaled = radius << XY_SHIFT - shift
        draw_ellipse(
            painter,
            to_fixed(centre, shift),
            Size(scaled, scaled),
            0,
            0,
            360,
            thickness,
            line_type
        )
    } else {
        draw_circle(painter, centre, radius, thickness < 0, line_type)
    }
    painter.finish()
    return img
}

#: Draw an ellipse or an elliptical arc.
pub fn ellipse(
    img: Mat,
    centre: Point,
    axes: Size,
    angle: float,
    start_angle: float,
    end_angle: float,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8,
    shift: int = 0
) -> Mat {
    let painter = Painter(img, colour)
    draw_ellipse(
        painter,
        to_fixed(centre, shift),
        Size(axes.width << XY_SHIFT - shift, axes.height << XY_SHIFT - shift),
        cv_round(angle),
        cv_round(start_angle),
        cv_round(end_angle),
        thickness,
        line_type
    )
    painter.finish()
    return img
}

#: Draw an ellipse described by a `RotatedRect`.
pub fn ellipse_rotated(
    img: Mat,
    box: RotatedRect,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8
) -> Mat {
    let axes = Size(cv_round(box.size.width * 0.5), cv_round(box.size.height * 0.5))
    let centre = Point(cv_round(box.center.x), cv_round(box.center.y))
    return ellipse(img, centre, axes, box.angle, 0.0, 360.0, colour, thickness, line_type, 0)
}

#: Draw one or more open or closed polylines.
pub fn polylines(
    img: Mat,
    polygons: list[list[Point]],
    closed: bool,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8,
    shift: int = 0
) -> Mat {
    if thickness > MAX_THICKNESS { throw ValueError(f"a thickness of {thickness} is too large") }
    let painter = Painter(img, colour)
    #: Whole points and hard edges go over in one call: the strokes
    #: `draw_contours` draws, which are these segment for segment. A call a
    #: segment, a quadrilateral and a disc each, was 6.8 ms for 800 small
    #: contours at a width of two, against OpenCV's 0.65.
    if _native_lines and shift == 0 and line_type != LINE_AA {
        let connectivity = if line_type == LINE_4 { 4 } else { 8 }
        let drawn = if thickness > 1 {
            painter.thick_outlines(polygons, 0, 0, thickness, closed)
        } else {
            painter.thin_outlines(polygons, 0, 0, connectivity, closed)
        }
        if drawn {
            painter.finish()
            return img
        }
    }
    #: An anti-aliased hairline blends into the host mirror, which the first
    #: partial blend below would bring over anyway; the primitive blends every
    #: run there in one call, four reads, mixes and roundings a step.
    if _native_lines and shift == 0 and line_type == LINE_AA {
        let drawn = if thickness > 1 {
            painter.blend_strokes(polygons, closed, thickness)
        } else {
            painter.blend_outlines(polygons, closed)
        }
        if drawn {
            painter.finish()
            return img
        }
    }
    for polygon in polygons { poly_line(painter, polygon, closed, thickness, line_type, shift) }
    painter.finish()
    return img
}

#: Fill a convex polygon.
pub fn fill_convex_poly(
    img: Mat,
    points: list[Point],
    colour: Scalar,
    line_type: int = LINE_8,
    shift: int = 0
) -> Mat {
    let painter = Painter(img, colour)
    fill_convex(painter, points, line_type, shift)
    painter.finish()
    return img
}

#: Fill one or more polygons, which may be concave and may overlap.
pub fn fill_poly(
    img: Mat,
    polygons: list[list[Point]],
    colour: Scalar,
    line_type: int = LINE_8,
    shift: int = 0,
    offset: Point = Point(0, 0)
) -> Mat {
    let painter = Painter(img, colour)
    #: All of the below in one primitive call when every point is a plain
    #: one. The edge sort below is an insertion into a list kept in order,
    #: which is quadratic: 8239 contours drawn filled took 4.6 seconds against
    #: OpenCV's 4.5 milliseconds. `JAICV_NATIVE_FILL=0` keeps this path.
    if _native_fill and painter.fill_polygons(polygons, offset.x, offset.y, shift, line_type) {
        painter.finish()
        return img
    }
    var edges: list[PolyEdge] = []
    for polygon in polygons {
        if polygon.len() == 0 { continue }
        var moved: list[Point] = []
        for point in polygon { moved.push(Point(point.x + offset.x, point.y + offset.y)) }
        collect_edges(painter, moved, edges, line_type, shift)
    }
    fill_edges(painter, edges)
    painter.finish()
    return img
}

#: Draw a line with an arrowhead at its far end.
pub fn arrowed_line(
    img: Mat,
    pt1: Point,
    pt2: Point,
    colour: Scalar,
    thickness: int = 1,
    line_type: int = LINE_8,
    shift: int = 0,
    tip_length: float = 0.1
) -> Mat {
    let dx = float(pt1.x - pt2.x)
    let dy = float(pt1.y - pt2.y)
    let tip = math.sqrt(dx * dx + dy * dy) * tip_length
    line(img, pt1, pt2, colour, thickness, line_type, shift)
    let angle = math.atan2(dy, dx)
    for side in 0..2 {
        let turn = angle + (if side == 0 { math.PI * 0.25 } else { -math.PI * 0.25 })
        let barb = Point(
            cv_round(float(pt2.x) + tip * math.cos(turn)),
            cv_round(float(pt2.y) + tip * math.sin(turn))
        )
        line(img, barb, pt2, colour, thickness, line_type, shift)
    }
    return img
}

#: Draw one of the predefined markers, centred on a point.
pub fn draw_marker(
    img: Mat,
    position: Point,
    colour: Scalar,
    marker_type: int = MARKER_CROSS,
    marker_size: int = 20,
    thickness: int = 1,
    line_type: int = LINE_8
) -> Mat {
    let half = marker_size // 2
    let x = position.x
    let y = position.y
    if marker_type == MARKER_CROSS or marker_type == MARKER_STAR {
        line(img, Point(x - half, y), Point(x + half, y), colour, thickness, line_type)
        line(img, Point(x, y - half), Point(x, y + half), colour, thickness, line_type)
    }
    if marker_type == MARKER_TILTED_CROSS {
        line(
            img,
            Point(x - half, y - half),
            Point(x + half, y + half),
            colour,
            thickness,
            line_type
        )
        line(
            img,
            Point(x + half, y - half),
            Point(x - half, y + half),
            colour,
            thickness,
            line_type
        )
        return img
    }
    if marker_type == MARKER_STAR {
        line(
            img,
            Point(x - half, y - half),
            Point(x + half, y + half),
            colour,
            thickness,
            line_type
        )
        line(
            img,
            Point(x + half, y - half),
            Point(x - half, y + half),
            colour,
            thickness,
            line_type
        )
        return img
    }
    if marker_type == MARKER_CROSS { return img }
    if marker_type == MARKER_DIAMOND {
        line(img, Point(x, y - half), Point(x + half, y), colour, thickness, line_type)
        line(img, Point(x + half, y), Point(x, y + half), colour, thickness, line_type)
        line(img, Point(x, y + half), Point(x - half, y), colour, thickness, line_type)
        line(img, Point(x - half, y), Point(x, y - half), colour, thickness, line_type)
        return img
    }
    if marker_type == MARKER_SQUARE {
        line(
            img,
            Point(x - half, y - half),
            Point(x + half, y - half),
            colour,
            thickness,
            line_type
        )
        line(
            img,
            Point(x + half, y - half),
            Point(x + half, y + half),
            colour,
            thickness,
            line_type
        )
        line(
            img,
            Point(x + half, y + half),
            Point(x - half, y + half),
            colour,
            thickness,
            line_type
        )
        line(
            img,
            Point(x - half, y + half),
            Point(x - half, y - half),
            colour,
            thickness,
            line_type
        )
        return img
    }
    if marker_type == MARKER_TRIANGLE_UP {
        line(
            img,
            Point(x - half, y + half),
            Point(x + half, y + half),
            colour,
            thickness,
            line_type
        )
        line(img, Point(x + half, y + half), Point(x, y - half), colour, thickness, line_type)
        line(img, Point(x, y - half), Point(x - half, y + half), colour, thickness, line_type)
        return img
    }
    if marker_type == MARKER_TRIANGLE_DOWN {
        line(
            img,
            Point(x - half, y - half),
            Point(x + half, y - half),
            colour,
            thickness,
            line_type
        )
        line(img, Point(x + half, y - half), Point(x, y + half), colour, thickness, line_type)
        line(img, Point(x, y + half), Point(x - half, y - half), colour, thickness, line_type)
        return img
    }
    throw ValueError(f"marker type {marker_type} is not one jaicv defines")
}
