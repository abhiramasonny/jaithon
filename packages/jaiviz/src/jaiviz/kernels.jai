#: GPU kernels for jaiviz: point colors from a cloud field (rainbow, two-color ramp, packed RGB) and
#: image conversion (rgb8, bgr8, rgba8, bgra8, mono8, mono16, 32FC1) into 0xAARRGGBB pixels.
from std.gpu import F32, GPU, I32, array, kernel, launch, tid, tid2
from std.linalg import float32, i32, vec4
from jaiviz.display import unlit_color

#: Color mode: RViz's rainbow over `[lo, hi]`.
pub const RAINBOW: int = 0
#: Color mode: a ramp from the min color to the max color.
pub const RAMP: int = 1
#: Color mode: the rainbow reversed.
pub const RAINBOW_INVERTED: int = 2

#: Image encodings `image_kernel` understands.
pub let ENCODINGS: dict[str, int] = {
    "rgb8": 0,
    "bgr8": 1,
    "rgba8": 2,
    "bgra8": 3,
    "mono8": 4,
    "8UC1": 4,
    "mono16": 5,
    "16UC1": 5,
    "32FC1": 6,
}

fn _rainbow(value: float32) -> vec4 {
    let v = min(max(value, 0.0), 1.0)
    let h = v * 5.0 + 1.0
    let i = int(h)
    var f = h - float(i)
    if i % 2 == 0 { f = 1.0 - f }
    let n = 1.0 - f
    if i <= 1 { return vec4(n, 0.0, 1.0, 1.0) }
    if i == 2 { return vec4(0.0, n, 1.0, 1.0) }
    if i == 3 { return vec4(0.0, 1.0, n, 1.0) }
    if i == 4 { return vec4(n, 1.0, 0.0, 1.0) }
    return vec4(1.0, n, 0.0, 1.0)
}

fn _lut(lut: array[float32], c: float32) -> float32 {
    let k = int(min(max(c, 0.0), 1.0) * 255.0 + 0.5)
    return lut[k]
}

@kernel
fn cloud_colors(
    data: array[float32],
    colors: array[vec4],
    lut: array[float32],
    stride: int,
    offset: int,
    lo: float32,
    hi: float32,
    mode: int,
    c0: vec4,
    c1: vec4
) {
    let i = tid()
    let v = data[i * stride + offset]
    let span = hi - lo
    var t = 0.0
    if span > 0.0 { t = (v - lo) / span }
    t = min(max(t, 0.0), 1.0)
    var c = vec4(0.0, 0.0, 0.0, 1.0)
    if mode == 0 {
        c = _rainbow(t)
    } elif mode == 2 {
        c = _rainbow(1.0 - t)
    } else {
        c = vec4(c0.x + (c1.x - c0.x) * t, c0.y + (c1.y - c0.y) * t, c0.z + (c1.z - c0.z) * t, 1.0)
    }
    colors[i] = vec4(_lut(lut, c.x), _lut(lut, c.y), _lut(lut, c.z), 1.0)
}

@kernel
fn cloud_rgb(
    words: array[i32],
    colors: array[vec4],
    lut: array[float32],
    stride: int,
    offset: int
) {
    let i = tid()
    let w = words[i * stride + offset]
    let r = float(w >> 16 & 255) / 255.0
    let g = float(w >> 8 & 255) / 255.0
    let b = float(w & 255) / 255.0
    colors[i] = vec4(_lut(lut, r), _lut(lut, g), _lut(lut, b), 1.0)
}

fn _byte(words: array[i32], off: int) -> int { return words[off >> 2] >> (off & 3) * 8 & 255 }

@kernel
fn image_kernel(
    words: array[i32],
    floats: array[float32],
    out: array[i32],
    src_w: int,
    src_h: int,
    step: int,
    out_w: int,
    out_h: int,
    enc: int,
    lo: float32,
    hi: float32
) {
    let (x, y) = tid2()
    let sx = x * src_w // out_w
    let sy = y * src_h // out_h
    let row = sy * step
    var r = 0
    var g = 0
    var b = 0
    if enc == 0 or enc == 2 {
        let px = if enc == 0 { row + sx * 3 } else { row + sx * 4 }
        r = _byte(words, px)
        g = _byte(words, px + 1)
        b = _byte(words, px + 2)
    } elif enc == 1 or enc == 3 {
        let px = if enc == 1 { row + sx * 3 } else { row + sx * 4 }
        b = _byte(words, px)
        g = _byte(words, px + 1)
        r = _byte(words, px + 2)
    } elif enc == 4 {
        r = _byte(words, row + sx)
        g = r
        b = r
    } else {
        var v = 0.0
        if enc == 5 {
            v = float(_byte(words, row + sx * 2) + _byte(words, row + sx * 2 + 1) * 256)
        } else {
            v = floats[(row >> 2) + sx]
        }
        var t = 0.0
        if hi > lo { t = (v - lo) / (hi - lo) }
        if not v == v { t = 0.0 }
        let k = int(min(max(t, 0.0), 1.0) * 255.0)
        r = k
        g = k
        b = k
    }
    out[y * out_w + x] = 255 << 24 | r << 16 | g << 8 | b
}

@kernel
fn blend_kernel(render: array[i32], image: array[i32], out: array[i32], alpha: float32, bg: int) {
    let i = tid()
    let p = render[i]
    let q = image[i]
    let rr = p & 255
    let rg = p >> 8 & 255
    let rb = p >> 16 & 255
    let ir = q >> 16 & 255
    let ig = q >> 8 & 255
    let ib = q & 255
    var a = alpha
    let d = abs(rr - bg) + abs(rg - bg) + abs(rb - bg)
    if d < 10 { a = 0.0 }
    let r = int(float(ir) * (1.0 - a) + float(rr) * a)
    let g = int(float(ig) * (1.0 - a) + float(rg) * a)
    let b = int(float(ib) * (1.0 - a) + float(rb) * a)
    out[i] = 255 << 24 | r << 16 | g << 8 | b
}

var _lut_array: array[any]? = null

#: The 256-entry table from an sRGB channel byte to the HDR value an unlit point needs to show it.
pub fn display_lut() -> array[any] {
    let hit = _lut_array
    if hit is not null { return hit }
    let a = array(F32, 256, device: GPU)
    let raw = a.raw()
    for k in 0..256 { raw[k] = unlit_color([k / 255.0, 0.0, 0.0, 1.0])[0] }
    _lut_array = a
    return a
}

#: Launch `cloud_colors` over `n` points.
pub fn color_points(
    data: array[any],
    colors: array[any],
    n: int,
    stride: int,
    offset: int,
    lo: float,
    hi: float,
    mode: int,
    c0: vec4,
    c1: vec4
) -> void {
    launch(cloud_colors, n, [data, colors, display_lut(), stride, offset, lo, hi, mode, c0, c1])
}

#: Launch `cloud_rgb` over `n` points.
pub fn color_points_rgb(
    words: array[any],
    colors: array[any],
    n: int,
    stride: int,
    offset: int
) -> void {
    launch(cloud_rgb, n, [words, colors, display_lut(), stride, offset])
}

#: Convert an image (bytes in `words`, or floats in `floats` for 32FC1) of `src_w` by `src_h` with
#: row `step` bytes into `out` (`out_w` by `out_h` 0xAARRGGBB, nearest sampling); waits for the GPU.
pub fn convert_image(
    words: array[any],
    floats: array[any],
    out: array[any],
    src_w: int,
    src_h: int,
    step: int,
    out_w: int,
    out_h: int,
    enc: int,
    lo: float,
    hi: float
) -> void {
    launch(image_kernel, (out_w, out_h), [words, floats, out, src_w, src_h, step, out_w, out_h, enc, lo, hi]).wait()
}

#: Blend a captured render (packed RGBA8) over an image (0xAARRGGBB) with `alpha` where the render is
#: not background gray `bg`; waits for the GPU.
pub fn blend(
    render: array[any],
    image: array[any],
    out: array[any],
    n: int,
    alpha: float,
    bg: int
) -> void {
    launch(blend_kernel, n, [render, image, out, alpha, bg]).wait()
}
