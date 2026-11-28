#: Tests for `jaiplot`: generators, ticks, scales, geometry and both backends.
#:
#: The raster tests render onto an offscreen `Image`, so they need no display
#: and run anywhere the rest of the suite does.
import std.math
import jaiplot
from std.test import assert_eq, assert_near, assert_true, assert_false, assert_throws, assert_ne
from std.gui.canvas import Canvas
from std.gui.color import red_of, rgb
from std.gui.image import Image
from std.gui.path import Path, Winding

from jaiplot import Figure, MarkerShape, Theme
from jaiplot.backend.png import encode
from jaiplot.backend.raster import render_image
from jaiplot.backend.svg import to_svg
from jaiplot.data import arange, extent, linspace, logspace, minmax, percentile
from jaiplot.frame import Frame, runs
from jaiplot.geom import Point, Rect, Transform
from jaiplot.metrics import text_height, text_width
from jaiplot.primitive import DisplayList, Primitive, describe
from jaiplot.scale import LinearScale, LogScale, scale_named
from jaiplot.series import Bar, FillBetween, Grid, Hist, Line, PoseCloud, Rays, Scatter, Step
from jaiplot.style import Color
from jaiplot.ticks import decimals_for_step, format_tick, linear_ticks, log_ticks, nice_bounds
from jaiplot.ticks import log_minor_ticks, tick_step

#: Assert `body` raises `kind`, as a statement.
#:
#: `assert_throws` returns the error it caught, and a test that calls it several
#: times would otherwise need a fresh throwaway binding for each one.
fn expect_error(kind: any, body: fn() -> any) -> void {
    let _caught = assert_throws(kind, body)
}

#: Assert two float series agree elementwise.
#:
#: `std.test.assert_near` takes two scalars only, so comparing a series is not
#: expressible without this.
fn assert_series_near(actual: list[float], expected: list[float], tolerance: float = 1e-9) -> void {
    assert_eq(actual.len(), expected.len())
    for (index, value) in actual.enumerate() {
        assert_near(value, expected[index], tolerance)
    }
}

pub fn test_a_marker_shape_renders_in_both_backends() -> void {
    let figure = Figure(width: 120, height: 100)
    let axes = figure.axes()
    axes.scatter([0.0, 1.0], [0.0, 1.0], shape: MarkerShape.Star)
    let list = figure.render()
    assert_true(to_svg(list, 120, 100).contains("polygon"))
    let image = render_image(list, 120, 100)
    assert_eq(image.width(), 120)
}

pub fn test_freezing_splits_the_layers() -> void {
    let figure = Figure(width: 200, height: 160)
    let axes = figure.axes()
    let _map = axes.grid_of([0.0, 1.0, 1.0, 0.0], 2, 2, Rect(0.0, 0.0, 2.0, 2.0))
    let _frozen = figure.freeze()
    let _cloud = axes.poses([0.5, 1.5], [0.5, 1.5])

    assert_true(figure.is_frozen())
    let (background, foreground) = figure.render_layers()
    assert_true(background.len() > foreground.len())
    assert_eq(foreground.render(), figure.render_dynamic().render())
    assert_true(figure.render_dynamic().len() > 0)
}
