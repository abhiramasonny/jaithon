#: PNG encoding of sensor and capture arrays: RGBA8 color, 16-bit depth and colorized ids.
from std.gpu.launch import array
from std.io import write_bytes

#: PNG bytes for `pixels`, packed RGBA8 per element (red in the low byte); alpha is dropped unless `alpha`.
#: `offset` skips that many pixels first (one image of a world-major batch).
pub fn encode_rgba(
    pixels: array[any],
    width: int,
    height: int,
    alpha: bool = false,
    offset: int = 0
) -> bytes {
    return __prim__.render_png(pixels.raw(), width, height, if alpha {
        3
    } else {
        0
    }, 0.0, 0.0, offset)
}

#: 16-bit grayscale PNG bytes for float `values`, `low` black and `high` (and anything beyond,
#: infinite or NaN) white.
pub fn encode_depth(
    values: array[any],
    width: int,
    height: int,
    low: float = 0.0,
    high: float = 10.0
) -> bytes {
    return __prim__.render_png(values.raw(), width, height, 1, low, high)
}

#: PNG bytes coloring each id in `ids` by a hash of it, background (0) black.
pub fn encode_ids(ids: array[any], width: int, height: int) -> bytes {
    return __prim__.render_png(ids.raw(), width, height, 2, 0.0, 0.0)
}

#: Write `data` (from one of the encoders) to `path`.
pub fn save_png(path: str, data: bytes) -> void { write_bytes(path, data) }
