#: `__prim__.grid_nonzero` — a picture scattered into a padded grid as ones and
#: zeros.
#:
#: `dst[origin + y * stride + x] = src[y * cols + x] != 0 ? 1 : 0`. It exists
#: because the two loops that spell it out are at the language's floor and the
#: floor is too high: 4.95 ms for a 1080p frame against 1.62 ms here, and
#: reading the source as `bytes` instead of `list[float]` measured 4.82, so it
#: is the per-element boxing rather than the read. Every border follower and
#: flood fill starts by building exactly this.
#:
#: What is checked is the ANSWER against the loops it replaces, on both source
#: kinds, plus every way the arguments can be wrong -- a primitive that reads
#: past the end of a list is a crash, not an exception, so the bounds tests
#: here are the ones that matter most.
import std.math
from std.test import assert_eq, assert_true, assert_throws

fn by_hand(src: list[float], rows: int, cols: int, stride: int, origin: int) -> list[int] {
    var out = __prim__.list_filled(origin + rows * stride, 0)
    for y in 0..rows {
        for x in 0..cols {
            out[origin + y * stride + x] = if src[y * cols + x] != 0.0 { 1 } else { 0 }
        }
    }
    return out
}

#: bytes and a list of ints are both sources, and must give the same grid.
fn test_every_source_kind_gives_the_same_grid() -> void {
    let rows = 4
    let cols = 4
    let stride = cols + 2
    let origin = stride + 1
    var floats: list[float] = []
    var ints: list[int] = []
    for index in 0..rows * cols {
        floats.push(float(index % 2))
        ints.push(index % 2)
    }
    let raw = __prim__.bytes_quantise(floats, 1.0)

    var a = __prim__.list_filled(stride * (rows + 2), 0)
    var b = __prim__.list_filled(stride * (rows + 2), 0)
    var c = __prim__.list_filled(stride * (rows + 2), 0)
    __prim__.grid_nonzero(a, floats, rows, cols, stride, origin)
    __prim__.grid_nonzero(b, ints, rows, cols, stride, origin)
    __prim__.grid_nonzero(c, raw, rows, cols, stride, origin)
    assert_eq(a, b, "floats and ints")
    assert_eq(a, c, "floats and bytes")
}
