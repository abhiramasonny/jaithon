#: 2D layers over the 3D view: cached text sprites for labels, and helpers that composite an
#: `Image` or a `U32` pixel array onto a render target inside a frame.
from std.gui.canvas import Canvas
from std.gui.image import Image
from std.render import Frame

#: Draw `image` onto the frame's target with its top-left corner at `(x, y)`.
pub fn blit(f: Frame, image: Image, x: int, y: int) -> void {
    __prim__.render_pass_overlay(
        f.target.handle,
        image.pixels(),
        image.width(),
        image.height(),
        x,
        y
    )
}

#: Draw `pixels` (a list of 0xAARRGGBB ints, `width` by `height`) onto the frame's target at `(x, y)`.
pub fn blit_pixels(f: Frame, pixels: list[any], width: int, height: int, x: int, y: int) -> void {
    __prim__.render_pass_overlay(f.target.handle, pixels, width, height, x, y)
}

#: Text rendered once into small transparent images and reused.
pub class TextCache {
    var _images: dict[str, Image]

    #: An empty cache.
    pub fn init(self) { self._images = {} }

    #: The sprite for `text` in `color` at glyph scale `size`, with a dark outline for contrast.
    pub fn get(self, text: str, color: int, size: int) -> Image {
        let key = f"{color}:{size}:{text}"
        let hit = self._images.get(key)
        if hit is not null { return hit }
        let probe = Canvas(Image(1, 1, 0))
        let w = max(probe.text_width(text, size), 1) + 2
        let h = probe.text_height(text, size) + 2
        let img = Image(w, h, 0x00000000)
        let c = Canvas(img)
        for (ox, oy) in [(0, 1), (2, 1), (1, 0), (1, 2)] { c.text(ox, oy, text, 0xC0000000, size) }
        c.text(1, 1, text, color, size)
        if self._images.len() > 2000 { self._images = {} }
        self._images[key] = img
        return img
    }
}
