#: What the rqt tools share: CPU canvases (no GPU, so they render headless on any machine), arrows,
#: clipped text, and writing a canvas image to PNG through the native codec.
from std.math import sqrt
from std.gui.canvas import Canvas
from std.gui.color import rgb
from std.gui.image import Image
from std.io import write_bytes
from ..msg.sensor_msgs import Image as ImageMsg
from ..image.codecs import encode_png

pub let BACKGROUND = rgb(250, 250, 250)
pub let INK = rgb(30, 30, 30)
pub let MUTED = rgb(120, 120, 120)
pub let RULE = rgb(210, 210, 210)
pub let ACCENT = rgb(40, 110, 200)
pub let SELECTED = rgb(215, 230, 250)

@compile
fn argb_to_rgba(px: list[int], out: list[int]) -> void {
    for i in 0..px.len() {
        let p: int = px[i]
        let o: int = i * 4
        out[o] = p >> 16 & 255
        out[o + 1] = p >> 8 & 255
        out[o + 2] = p & 255
        out[o + 3] = p >> 24 & 255
    }
}

#: `image` as PNG bytes.
pub fn png_bytes(image: Image) -> bytes {
    let px = image.pixels()
    var out: list[int] = [0] * (px.len() * 4)
    argb_to_rgba(px, out)
    let w = image.width()
    let msg = ImageMsg(
        height: image.height(),
        width: w,
        encoding: "rgba8",
        step: w * 4,
        data: bytes(out)
    )
    return encode_png(msg, 3)
}

#: Write `image` to `path` as PNG.
pub fn save_png(image: Image, path: str) -> void { write_bytes(path, png_bytes(image)) }

#: A fresh image filled with the tool background, and its canvas.
pub fn blank(width: int, height: int) -> (Image, Canvas) {
    let image = Image(width, height, BACKGROUND)
    return (image, Canvas(image))
}

#: `text` cut to `width` pixels at `scale`, ending in `~` when cut.
pub fn fit(c: Canvas, text: str, width: int, scale: int = 1) -> str {
    if c.text_width(text, scale) <= width { return text }
    var n = text.len()
    while n > 0 and c.text_width(text.slice(0, n) + "~", scale) > width { n -= 1 }
    return text.slice(0, n) + "~"
}

#: A line from `(x0, y0)` to `(x1, y1)` with a filled arrow head at the end.
pub fn arrow(
    c: Canvas,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color: int,
    head: float = 9.0
) -> void {
    c.line(int(x0), int(y0), int(x1), int(y1), color)
    let dx = x1 - x0
    let dy = y1 - y0
    let length = sqrt(dx * dx + dy * dy)
    if length < 1.0 { return }
    let ux = dx / length
    let uy = dy / length
    let bx = x1 - ux * head
    let by = y1 - uy * head
    let half = head * 0.45
    c.fill_triangle(
        int(x1),
        int(y1),
        int(bx - uy * half),
        int(by + ux * half),
        int(bx + uy * half),
        int(by - ux * half),
        color
    )
}
