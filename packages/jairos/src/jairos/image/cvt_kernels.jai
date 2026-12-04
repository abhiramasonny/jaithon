#: Typed-tier ports of the OpenCV colour conversions cv_bridge uses, on interleaved values in flat lists:
#: channel reorders, grey, YUV 4:2:2 (BT.601, 20-bit fixed point), bilinear Bayer demosaicing and convertTo.
@compile
fn floor_of(x: float) -> float {
    let t: float = float(int(x))
    if t > x { return t - 1.0 }
    return t
}

@compile
fn round_even(x: float) -> float {
    let f: float = floor_of(x)
    let d: float = x - f
    if d > 0.5 { return f + 1.0 }
    if d < 0.5 { return f }
    let half: float = f * 0.5
    if floor_of(half) == half { return f }
    return f + 1.0
}

#: `convertTo`: `v * scale` rounded half to even and saturated to `[lo, hi]` when `integral`.
@compile
fn convert_depth(
    src: list[float],
    dst: list[float],
    scale: float,
    lo: float,
    hi: float,
    integral: bool
) -> void {
    for i in 0..src.len() {
        var v: float = src[i] * scale
        if integral {
            v = round_even(v)
            if v < lo { v = lo }
            if v > hi { v = hi }
        }
        dst[i] = v
    }
}

#: Reorder `scn` channels to `dcn`: `swap` exchanges the first and third, a missing alpha becomes `alpha`.
@compile
fn reorder_channels(
    src: list[float],
    dst: list[float],
    pixels: int,
    scn: int,
    dcn: int,
    swap: bool,
    alpha: float
) -> void {
    for p in 0..pixels {
        let s: int = p * scn
        let d: int = p * dcn
        var a: float = src[s]
        let b: float = src[s + 1]
        var c: float = src[s + 2]
        if swap {
            let t: float = a
            a = c
            c = t
        }
        dst[d] = a
        dst[d + 1] = b
        dst[d + 2] = c
        if dcn == 4 { dst[d + 3] = if scn == 4 { src[s + 3] } else { alpha } }
    }
}

#: Grey to `dcn` channels with `alpha` for the fourth.
@compile
fn gray_to_color(src: list[float], dst: list[float], pixels: int, dcn: int, alpha: float) -> void {
    for p in 0..pixels {
        let g: float = src[p]
        dst[p * dcn] = g
        dst[p * dcn + 1] = g
        dst[p * dcn + 2] = g
        if dcn == 4 { dst[p * dcn + 3] = alpha }
    }
}

#: OpenCV's RGB2Gray: fixed point (R 9798, G 19235, B 3735, shift 15) for integers, 0.299/0.587/0.114 for
#: floats; `blue_first` when the source is BGR(A).
@compile
fn color_to_gray(
    src: list[float],
    dst: list[float],
    pixels: int,
    scn: int,
    blue_first: bool,
    integral: bool
) -> void {
    for p in 0..pixels {
        let s: int = p * scn
        var r: float = src[s]
        let g: float = src[s + 1]
        var b: float = src[s + 2]
        if blue_first {
            let t: float = r
            r = b
            b = t
        }
        if integral {
            dst[p] = float(int(r) * 9798 + int(g) * 19235 + int(b) * 3735 + 16384 >> 15)
        } else {
            dst[p] = r * 0.299 + g * 0.587 + b * 0.114
        }
    }
}

@compile
fn sat_u8(v: int) -> float {
    if v < 0 { return 0.0 }
    if v > 255 { return 255.0 }
    return float(v)
}

#: YUV 4:2:2 (`uyvy` U Y0 V Y1, else Y0 U Y1 V) to RGB, BGR with `bgr`, `dcn` 3 or 4 (alpha 255).
@compile
fn yuv422_to_color(
    src: list[float],
    dst: list[float],
    width: int,
    height: int,
    uyvy: bool,
    dcn: int,
    bgr: bool
) -> void {
    let half: int = 1 << 19
    for y in 0..height {
        var x: int = 0
        while x + 1 < width {
            let s: int = (y * width + x) * 2
            var y0: int = int(src[s])
            var u: int = int(src[s + 1])
            var y1: int = int(src[s + 2])
            var v: int = int(src[s + 3])
            if uyvy {
                u = int(src[s])
                y0 = int(src[s + 1])
                v = int(src[s + 2])
                y1 = int(src[s + 3])
            }
            let uu: int = u - 128
            let vv: int = v - 128
            let ruv: int = half + 1673527 * vv
            let guv: int = half - 852492 * vv - 409993 * uu
            let buv: int = half + 2116026 * uu
            for k in 0..2 {
                let yy: int = if k == 0 { y0 } else { y1 }
                var yc: int = yy - 16
                if yc < 0 { yc = 0 }
                yc = yc * 1220542
                let d: int = (y * width + x + k) * dcn
                let r: float = sat_u8(yc + ruv >> 20)
                let g: float = sat_u8(yc + guv >> 20)
                let b: float = sat_u8(yc + buv >> 20)
                dst[d] = if bgr { b } else { r }
                dst[d + 1] = g
                dst[d + 2] = if bgr { r } else { b }
                if dcn == 4 { dst[d + 3] = 255.0 }
            }
            x += 2
        }
    }
}

#: The Y samples of YUV 4:2:2.
@compile
fn yuv422_to_gray(src: list[float], dst: list[float], pixels: int, uyvy: bool) -> void {
    for p in 0..pixels { dst[p] = src[p * 2 + (if uyvy { 1 } else { 0 })] }
}

#: OpenCV's bilinear Bayer to BGR (`Bayer2RGB_`): `blue` -1 for the BG and GB codes, `green_first` for GB
#: and GR; border rows and columns copy their neighbours, images under 3x3 come out black.
@compile
fn bayer_to_bgr(
    src: list[float],
    dst: list[float],
    w: int,
    h: int,
    blue0: int,
    green_first0: bool
) -> void {
    for i in 0..dst.len() { dst[i] = 0.0 }
    if w < 3 or h < 3 { return }
    var blue: int = blue0
    var green_first: bool = green_first0
    let width: int = w - 2
    for i in 0..h - 2 {
        var p: int = i * w
        let end: int = p + width
        let d0: int = ((i + 1) * w + 1) * 3 + 1
        var d: int = d0
        if green_first {
            let t0: float = float(int(src[p + 1]) + int(src[p + 2 * w + 1]) + 1 >> 1)
            let t1: float = float(int(src[p + w]) + int(src[p + w + 2]) + 1 >> 1)
            dst[d - blue] = t0
            dst[d] = src[p + w + 1]
            dst[d + blue] = t1
            p += 1
            d += 3
        }
        while p <= end - 2 {
            let t0: float = float(
                int(src[p]) + int(src[p + 2]) + int(src[p + 2 * w]) + int(src[p + 2 * w + 2]) + 2 >>
                    2
            )
            let t1: float = float(
                int(src[p + 1]) + int(src[p + w]) + int(src[p + w + 2]) + int(src[p + 2 * w + 1]) + 2 >>
                    2
            )
            let t2: float = float(int(src[p + 2]) + int(src[p + 2 * w + 2]) + 1 >> 1)
            let t3: float = float(int(src[p + w + 1]) + int(src[p + w + 3]) + 1 >> 1)
            if blue > 0 {
                dst[d - 1] = t0
                dst[d] = t1
                dst[d + 1] = src[p + w + 1]
                dst[d + 2] = t2
                dst[d + 3] = src[p + w + 2]
                dst[d + 4] = t3
            } else {
                dst[d + 1] = t0
                dst[d] = t1
                dst[d - 1] = src[p + w + 1]
                dst[d + 4] = t2
                dst[d + 3] = src[p + w + 2]
                dst[d + 2] = t3
            }
            p += 2
            d += 6
        }
        if p < end {
            let t0: float = float(
                int(src[p]) + int(src[p + 2]) + int(src[p + 2 * w]) + int(src[p + 2 * w + 2]) + 2 >>
                    2
            )
            let t1: float = float(
                int(src[p + 1]) + int(src[p + w]) + int(src[p + w + 2]) + int(src[p + 2 * w + 1]) + 2 >>
                    2
            )
            dst[d - blue] = t0
            dst[d] = t1
            dst[d + blue] = src[p + w + 1]
        }
        dst[d0 - 4] = dst[d0 - 1]
        dst[d0 - 3] = dst[d0]
        dst[d0 - 2] = dst[d0 + 1]
        dst[d0 + width * 3 - 1] = dst[d0 + width * 3 - 4]
        dst[d0 + width * 3] = dst[d0 + width * 3 - 3]
        dst[d0 + width * 3 + 1] = dst[d0 + width * 3 - 2]
        blue = -blue
        green_first = not green_first
    }
    let row: int = w * 3
    for k in 0..row {
        dst[k] = dst[k + row]
        dst[k + (h - 1) * row] = dst[k + (h - 2) * row]
    }
}

#: OpenCV's Bayer to grey (`Bayer2Gray_`), with the blue and red weights `bcoeff` and `rcoeff`.
@compile
fn bayer_to_gray(
    src: list[float],
    dst: list[float],
    w: int,
    h: int,
    bcoeff0: int,
    rcoeff0: int,
    green_first0: bool
) -> void {
    for i in 0..dst.len() { dst[i] = 0.0 }
    if w < 3 or h < 3 { return }
    var bc: int = bcoeff0
    var rc: int = rcoeff0
    var green_first: bool = green_first0
    let width: int = w - 2
    let g2y: int = 9617
    for i in 0..h - 2 {
        var p: int = i * w
        let end: int = p + width
        let d0: int = (i + 1) * w + 1
        var d: int = d0
        if green_first {
            let t0: int = (int(src[p + 1]) + int(src[p + 2 * w + 1])) * rc
            let t1: int = (int(src[p + w]) + int(src[p + w + 2])) * bc
            let t2: int = int(src[p + w + 1]) * (2 * g2y)
            dst[d] = float(t0 + t1 + t2 + (1 << 14) >> 15)
            p += 1
            d += 1
        }
        while p <= end - 2 {
            var t0: int = (int(src[p]) + int(src[p + 2]) + int(src[p + 2 * w]) + int(src[p + 2 * w + 2])) *
                rc
            var t1: int = (int(src[p + 1]) + int(src[p + w]) + int(src[p + w + 2]) + int(src[p + 2 * w + 1])) *
                g2y
            var t2: int = int(src[p + w + 1]) * (4 * bc)
            dst[d] = float(t0 + t1 + t2 + (1 << 15) >> 16)
            t0 = (int(src[p + 2]) + int(src[p + 2 * w + 2])) * rc
            t1 = (int(src[p + w + 1]) + int(src[p + w + 3])) * bc
            t2 = int(src[p + w + 2]) * (2 * g2y)
            dst[d + 1] = float(t0 + t1 + t2 + (1 << 14) >> 15)
            p += 2
            d += 2
        }
        if p < end {
            let t0: int = (int(src[p]) + int(src[p + 2]) + int(src[p + 2 * w]) + int(src[p + 2 * w + 2])) *
                rc
            let t1: int = (int(src[p + 1]) + int(src[p + w]) + int(src[p + w + 2]) + int(src[p + 2 * w + 1])) *
                g2y
            let t2: int = int(src[p + w + 1]) * (4 * bc)
            dst[d] = float(t0 + t1 + t2 + (1 << 15) >> 16)
        }
        dst[d0 - 1] = dst[d0]
        dst[d0 + width] = dst[d0 + width - 1]
        let t: int = bc
        bc = rc
        rc = t
        green_first = not green_first
    }
    for k in 0..w {
        dst[k] = dst[k + w]
        dst[k + (h - 1) * w] = dst[k + (h - 2) * w]
    }
}
