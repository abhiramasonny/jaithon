import std.math
from ..geom import Point, Rect
from ..metrics import text_width
from ..primitive import Primitive
from ..scale import Scale, scale_named
from ..style import Color, Paint

#: Fewest ticks thinning will leave on an axis.
#:
#: Two, because an axis showing one number says nothing about the direction it
#: runs in, and `linear_ticks` will not accept a hint below two anyway.
pub const MIN_TICK_HINT = 2

#: Fraction of the data range left as breathing room when ranging automatically.
#:
#: matplotlib's `axes.xmargin` and `axes.ymargin`, and the same 0.05. Without it
#: a scatter over 0..1 ranges to exactly 0..1 and the clip round the panel takes
#: three quarters of the marker standing in each corner.
pub const AUTO_PAD: float = 0.05

#: Everything the furniture needs, settled once per render.
#:
#: `_measure` produces one of these and `_render_range` reads it. Passing the
#: ticks, their names and the panel together is what stops `plot_area` and
#: `render` from each running the layout and quietly disagreeing about where the
#: panel is -- the window backend turns a cursor position back into data through
#: the first and draws through the second.
pub class _Furniture {
    #: Labelled positions along the horizontal axis.
    pub let x_ticks: list[float]

    #: What is written beside each of them.
    pub let x_labels: list[str]

    #: Unlabelled positions along the horizontal axis.
    pub let x_minor: list[float]

    #: Whether the horizontal minor positions get tick marks as well as rules.
    pub let x_marks: bool

    #: Labelled positions along the vertical axis.
    pub let y_ticks: list[float]

    #: What is written beside each of them.
    pub let y_labels: list[str]

    #: Unlabelled positions along the vertical axis.
    pub let y_minor: list[float]

    #: Whether the vertical minor positions get tick marks as well as rules.
    pub let y_marks: bool

    #: The rectangle the data is drawn into.
    pub let plot: Rect

    pub fn init(
        self,
        x_ticks: list[float],
        x_labels: list[str],
        x_minor: list[float],
        x_marks: bool,
        y_ticks: list[float],
        y_labels: list[str],
        y_minor: list[float],
        y_marks: bool,
        plot: Rect
    ) {
        self.x_ticks = x_ticks
        self.x_labels = x_labels
        self.x_minor = x_minor
        self.x_marks = x_marks
        self.y_ticks = y_ticks
        self.y_labels = y_labels
        self.y_minor = y_minor
        self.y_marks = y_marks
        self.plot = plot
    }
}

#: The width of the longest label in `labels`, at scale one.
pub fn _widest(labels: list[str]) -> float {
    var widest = 0.0
    for label in labels { widest = max(widest, text_width(label, 1)) }
    return widest
}

#: How many labels of `per_label` pixels fit across `span`, capped at `hint`.
#:
#: Ticks bound a run of gaps rather than filling them, so `n` labels need only
#: `n - 1` gaps between them and one more fits than the division suggests.
#: Never returns fewer than `MIN_TICK_HINT`: a panel too small even for two
#: labels is going to look wrong whatever is done, and the tick rule refuses a
#: hint below two outright.
pub fn _fitted(span: float, per_label: float, hint: int) -> int {
    if per_label <= 0.0 or span <= 0.0 { return hint }
    let room = int(span / per_label) + 1
    return max(MIN_TICK_HINT, min(hint, room))
}

#: Where each of `values` falls along the axis, from 0 at `low` to 1 at `high`.
#:
#: In warped space, so a tick at 100 on a decade from 1 to 1000 comes out at two
#: thirds and the label overhang is measured where the label actually lands.
pub fn _fractions(scale: Scale, values: list[float], low: float, high: float) -> list[float] {
    let start = scale.forward(low)
    let span = scale.forward(high) - start
    if span == 0.0 { return [0.0 for _value in values] }
    return [(scale.forward(value) - start) / span for value in values]
}

#: Positions between `ticks`, for an axis whose scale supplies none.
#:
#: A linear axis has no intermediate positions of its own -- the labelled ones
#: are already evenly spaced -- so `minorticks_on` has to invent them. Refuses
#: unevenly spaced input, which is the honest answer for a log axis whose own
#: minor rule declined the range: subdividing 1, 10, 100 by arithmetic would put
#: marks at 5.5 and 55, positions that mean nothing on that axis.
pub fn _subdivide(ticks: list[float], low: float, high: float) -> list[float] {
    if ticks.len() < 2 { return [] }
    let step = ticks[1] - ticks[0]
    if not math.is_finite(step) or step <= 0.0 { return [] }
    for index in 1..ticks.len() {
        if math.fabs(ticks[index] - ticks[index - 1] - step) > step * 1e-6 { return [] }
    }

    let parts = _division_count(step)
    let fine = step / parts.to_float()
    # One whole step past each end, since the labelled ticks stop inside the
    # limits and the space beyond the last one is still axis.
    let last = (ticks.len() - 1) * parts + parts
    var values = []
    var index = -parts
    while index <= last {
        if index % parts != 0 {
            let value = ticks[0] + fine * index.to_float()
            if value >= low and value <= high { values.push(value) }
        }
        index += 1
    }
    return values
}

#: How many parts a labelled step is split into for its minor ticks.
#:
#: Matplotlib's rule, and it is the right one: a step of 1 splits five ways so
#: the minors land on tenths, and a step of 2 splits four ways so they land on
#: halves. Splitting a step of 2 five ways would put a mark at 0.4, a position
#: no reader can name.
fn _division_count(step: float) -> int {
    let mantissa = step / 10.0 ** math.floor(math.log10(step))
    if mantissa < 1.5 { return 5 }
    if mantissa < 3.5 { return 4 }
    return 5
}

#: Copy fixed tick positions, checking they can carry the names given.
pub fn _checked_ticks(values: list[float], labels: list[str]?, axis: str) -> list[float] {
    if labels != null and labels.len() != values.len() {
        throw ValueError(
            f"the {axis} axis was given {values.len()} ticks and {labels.len()} labels"
        )
    }
    return [value for value in values]
}

#: Copy tick names, checking that positions were fixed for them to sit on.
pub fn _checked_names(fixed: list[float]?, labels: list[str], axis: str) -> list[str] {
    if fixed == null {
        throw ValueError(
            f"set_{axis}ticks must fix the positions before set_{axis}ticklabels names them"
        )
    }
    if fixed.len() != labels.len() {
        throw ValueError(
            f"the {axis} axis has {fixed.len()} fixed ticks and was given {labels.len()} labels"
        )
    }
    return [label for label in labels]
}

#: Accept a tick-count cap, or keep the one in force.
pub fn _checked_hint(wanted: int?, current: int, axis: str) -> int {
    if wanted == null { return current }
    if wanted < MIN_TICK_HINT {
        throw ValueError(f"the {axis} axis needs at least {MIN_TICK_HINT} ticks, got {wanted}")
    }
    return wanted
}

#: A filled rectangle covering `box`.
pub fn _fill(box: Rect, color: Color) -> Primitive {
    let corners = [
        Point(box.left(), box.bottom()),
        Point(box.right(), box.bottom()),
        Point(box.right(), box.top()),
        Point(box.left(), box.top()),
    ]
    return Primitive.Polygon(corners, Paint.solid(color), null)
}

#: The part of `[low, high]` this scale can place, or null when none of it is.
#:
#: A log axis has no position for zero or for a negative number, and a series
#: drops those samples rather than inventing one for them. Ranging has to drop
#: them the same way. Throwing the whole range away instead is what put a y of
#: `[1, 10, 0, 10, 100]` on an axis running 1 to 10, with the hundred drawn
#: above the top of a picture that otherwise looked perfectly finished.
#:
#: The top comes through masking unchanged: the scale accepts it, so it is a
#: real sample. The bottom cannot be recovered from a bounding box at all -- a
#: box that reaches zero says nothing about the smallest positive sample inside
#: it -- so the origin of the space the axis is linear in stands in for it,
#: which on a log axis of any base is one. Erring wide is the safe direction,
#: since a view taller than the data only wastes space while a view shorter than
#: it hides a sample, so a top above one keeps one rather than guessing at a
#: nearer decade. Data that lives below one gets the decade under its top.
#:
#: The exact answer is the smallest positive sample, which every series knows
#: and none of them can be asked for: `Series.extent` hands back a box.
pub fn _drawable(low: float, high: float, scale: Scale) -> tuple[float, float]? {
    if scale.accepts(low) and scale.accepts(high) { return (low, high) }
    if not scale.accepts(high) { return null }
    let origin = scale.inverse(0.0)
    if scale.accepts(origin) and origin < high { return (origin, high) }
    return (scale.inverse(scale.forward(high) - 1.0), high)
}

#: `low` and `high` moved apart by `AUTO_PAD` of the span between them.
#:
#: The span is measured in the space the scale is linear in, so the margin means
#: the same thing on every axis: a twentieth of the panel either way, rather
#: than a twentieth of the difference between two numbers that may be three
#: decades apart. On a log axis running 1 to 100 that is a tenth of a decade at
#: each end, which is what matplotlib's `axes.ymargin` gives as well.
pub fn _padded(low: float, high: float, scale: Scale) -> tuple[float, float] {
    let near = scale.forward(low)
    let far = scale.forward(high)
    let room = (far - near) * AUTO_PAD
    return (scale.inverse(near - room), scale.inverse(far + room))
}

#: Limits for an axis with nothing plottable on it.
#:
#: A log axis cannot use the unit square, since it would have to place zero.
pub fn _fallback(scale: Scale) -> tuple[float, float] {
    if scale.accepts(0.0) { return (0.0, 1.0) }
    return (1.0, 10.0)
}

#: Accept a scale either as an instance or by name.
pub fn _as_scale(scale: any) -> Scale {
    if scale is str { return scale_named(scale) }
    if scale is Scale { return scale }
    throw ValueError(f"a scale must be a Scale or its name, got {type_of(scale)}")
}
