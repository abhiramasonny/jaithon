#: `Canvas.fill_triangle`: every vertex order and winding fills the same pixels, flat and degenerate
#: triangles fill their span, and clipping holds. It used to sort tuples, which lists cannot do.
from std.gui.canvas import Canvas
from std.gui.image import Image
from std.test import assert_eq, assert_true

let INK = 0xFF102030

fn _filled(points: list[int]) -> list[int] {
    let image = Image(24, 24, 0xFF000000)
    let c = Canvas(image)
    c.fill_triangle(points[0], points[1], points[2], points[3], points[4], points[5], INK)
    var out: list[int] = []
    for (i, p) in image.pixels().enumerate() {
        if p == INK { out.push(i) }
    }
    return out
}

fn test_every_vertex_order_fills_the_same_pixels() -> void {
    let a = [2, 3]
    let b = [20, 8]
    let c = [7, 21]
    let want = _filled(a + b + c)
    assert_true(want.len() > 100)
    for order in [a + c + b, b + a + c, b + c + a, c + a + b, c + b + a] {
        assert_eq(_filled(order), want)
    }
    assert_true(want.contains(10 * 24 + 10))
    assert_true(not want.contains(0))
}

fn test_flat_degenerate_and_clipped_triangles() -> void {
    assert_eq(
        _filled([3, 5, 9, 5, 15, 5]),
        [
            5 * 24 + 3,
            5 * 24 + 4,
            5 * 24 + 5,
            5 * 24 + 6,
            5 * 24 + 7,
            5 * 24 + 8,
            5 * 24 + 9,
            5 * 24 + 10,
            5 * 24 + 11,
            5 * 24 + 12,
            5 * 24 + 13,
            5 * 24 + 14,
            5 * 24 + 15,
        ]
    )
    assert_eq(_filled([4, 4, 4, 4, 4, 4]), [4 * 24 + 4])
    let clipped = _filled([-30, -30, 40, 2, 2, 40])
    assert_true(clipped.len() > 200)
    assert_true(clipped.all(|i| i >= 0 and i < 24 * 24))
}
