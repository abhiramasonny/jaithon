#: The image formats map_server reads and writes (PGM P2/P5, PNG of any colour type at 8 or 16 bits, BMP 24/32),
#: decoded to 8-bit channels the way GraphicsMagick (Q16) hands them to Nav2's map_io.
from std.io import read_bytes, write_bytes

pub class MapImageError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: A decoded image: `channels` interleaved 8-bit samples per pixel (1 gray, 2 gray+alpha, 3 RGB, 4 RGBA), rows top first.
pub class RasterImage {
    pub var width: int
    pub var height: int
    pub var channels: int
    pub var pixels: list[int]

    pub fn init(self, width: int, height: int, channels: int, pixels: list[int]) {
        self.width = width
        self.height = height
        self.channels = channels
        self.pixels = pixels
    }

    #: Whether the image carries an alpha channel (GraphicsMagick's `matte()`).
    pub fn has_alpha(self) -> bool { return self.channels == 2 or self.channels == 4 }
}

fn _be32(d: bytes, at: int) -> int {
    return d[at] << 24 | d[at + 1] << 16 | d[at + 2] << 8 | d[at + 3]
}

fn _le32(d: bytes, at: int) -> int {
    return d[at] | d[at + 1] << 8 | d[at + 2] << 16 | d[at + 3] << 24
}

fn _le16(d: bytes, at: int) -> int { return d[at] | d[at + 1] << 8 }

fn _scale_to_8(v: int, maxval: int) -> int {
    if maxval == 255 { return v }
    let q16 = (v * 65535 + maxval // 2) // maxval
    return (q16 + 128) // 257
}

fn _pnm_token(d: bytes, at: int) -> (str, int) {
    var i = at
    while i < d.len() {
        let c = d[i]
        if c == 35 {
            while i < d.len() and d[i] != 10 { i += 1 }
        } elif c == 32 or c == 9 or c == 10 or c == 13 {
            i += 1
        } else {
            break
        }
    }
    let start = i
    while i < d.len() and not (d[i] == 32 or d[i] == 9 or d[i] == 10 or d[i] == 13) { i += 1 }
    return (d.slice(start, i).decode(), i)
}

fn _decode_pnm(d: bytes) -> RasterImage {
    let magic = d.slice(0, 2).decode()
    var at = 2
    let (ws, a1) = _pnm_token(d, at)
    let (hs, a2) = _pnm_token(d, a1)
    let (ms, a3) = _pnm_token(d, a2)
    let w = ws.to_int() ?? (throw MapImageError("bad PNM width"))
    let h = hs.to_int() ?? (throw MapImageError("bad PNM height"))
    let maxval = ms.to_int() ?? (throw MapImageError("bad PNM maxval"))
    let ch = if magic == "P6" or magic == "P3" { 3 } else { 1 }
    let n = w * h * ch
    var px: list[int] = __prim__.list_filled(n, 0)
    if magic == "P5" or magic == "P6" {
        at = a3 + 1
        if maxval < 256 {
            let raw: list[int] = __prim__.bytes_to_list(d.slice(at, at + n))
            if raw.len() < n { throw MapImageError("truncated PNM") }
            for i in 0..n { px[i] = _scale_to_8(raw[i], maxval) }
        } else {
            for i in 0..n { px[i] = _scale_to_8(d[at + 2 * i] << 8 | d[at + 2 * i + 1], maxval) }
        }
    } elif magic == "P2" or magic == "P3" {
        at = a3
        for i in 0..n {
            let (t, nx) = _pnm_token(d, at)
            at = nx
            px[i] = _scale_to_8(t.to_int() ?? 0, maxval)
        }
    } else {
        throw MapImageError(f"unsupported PNM type {magic}")
    }
    return RasterImage(w, h, ch, px)
}

fn _paeth(a: int, b: int, c: int) -> int {
    let p = a + b - c
    let pa = abs(p - a)
    let pb = abs(p - b)
    let pc = abs(p - c)
    if pa <= pb and pa <= pc { return a }
    if pb <= pc { return b }
    return c
}

fn _decode_png(d: bytes) -> RasterImage {
    var at = 8
    var w = 0
    var h = 0
    var depth = 0
    var colour = 0
    var interlace = 0
    var palette: list[int] = []
    var trns: list[int] = []
    var idat: list[bytes] = []
    while at + 8 <= d.len() {
        let n = _be32(d, at)
        let kind = d.slice(at + 4, at + 8).decode()
        let body = d.slice(at + 8, at + 8 + n)
        if kind == "IHDR" {
            w = _be32(body, 0)
            h = _be32(body, 4)
            depth = body[8]
            colour = body[9]
            interlace = body[12]
        } elif kind == "PLTE" {
            palette = __prim__.bytes_to_list(body)
        } elif kind == "tRNS" {
            trns = __prim__.bytes_to_list(body)
        } elif kind == "IDAT" {
            idat.push(body)
        } elif kind == "IEND" {
            break
        }
        at += 12 + n
    }
    if interlace != 0 { throw MapImageError("interlaced PNG is not supported") }
    let samples = match colour {
        0 => 1,
        2 => 3,
        3 => 1,
        4 => 2,
        6 => 4,
        _ => throw MapImageError(f"bad PNG colour type {colour}"),
    }
    let bits_pp = samples * depth
    let row_bytes = (w * bits_pp + 7) // 8
    let bpp = max(1, bits_pp // 8)
    let raw: list[int] = __prim__.bytes_to_list(
        __prim__.inflate(__prim__.bytes_join(idat), (row_bytes + 1) * h)
    )
    var cur: list[int] = __prim__.list_filled(row_bytes * h, 0)
    for y in 0..h {
        let f = raw[y * (row_bytes + 1)]
        let src = y * (row_bytes + 1) + 1
        let row = y * row_bytes
        for i in 0..row_bytes {
            let left = if i >= bpp { cur[row + i - bpp] } else { 0 }
            let up = if y > 0 { cur[row - row_bytes + i] } else { 0 }
            let corner = if i >= bpp and y > 0 { cur[row - row_bytes + i - bpp] } else { 0 }
            let pred = match f {
                0 => 0,
                1 => left,
                2 => up,
                3 => (left + up) // 2,
                4 => _paeth(left, up, corner),
                _ => throw MapImageError(f"bad PNG filter {f}"),
            }
            cur[row + i] = raw[src + i] + pred & 255
        }
    }
    let out_ch = if colour == 3 { if trns.len() > 0 { 4 } else { 3 } } else { samples }
    var px: list[int] = __prim__.list_filled(w * h * out_ch, 0)
    let maxv = (1 << depth) - 1
    for y in 0..h {
        let row = y * row_bytes
        for x in 0..w {
            for s in 0..samples {
                let k = x * samples + s
                var v = 0
                if depth == 8 {
                    v = cur[row + k]
                } elif depth == 16 {
                    v = (cur[row + 2 * k] << 8 | cur[row + 2 * k + 1]) * 255
                    v = ((cur[row + 2 * k] << 8 | cur[row + 2 * k + 1]) + 128) // 257
                } else {
                    let bit = k * depth
                    v = cur[row + bit // 8] >> 8 - depth - bit % 8 & maxv
                    if colour != 3 { v = v * 255 // maxv }
                }
                if colour == 3 {
                    let o = (y * w + x) * out_ch
                    px[o] = palette[3 * v]
                    px[o + 1] = palette[3 * v + 1]
                    px[o + 2] = palette[3 * v + 2]
                    if out_ch == 4 { px[o + 3] = if v < trns.len() { trns[v] } else { 255 } }
                } else {
                    px[(y * w + x) * out_ch + s] = v
                }
            }
        }
    }
    return RasterImage(w, h, out_ch, px)
}

fn _decode_bmp(d: bytes) -> RasterImage {
    let off = _le32(d, 10)
    let w = _le32(d, 18)
    var h = _le32(d, 22)
    if h >= 0x80000000 { h = h - 0x100000000 }
    let bpp = _le16(d, 28)
    if _le32(d, 30) != 0 and _le32(d, 30) != 3 {
        throw MapImageError("compressed BMP is not supported")
    }
    let top_down = h < 0
    let hh = abs(h)
    let stride = (w * bpp // 8 + 3) // 4 * 4
    let ch = if bpp == 32 { 4 } elif bpp == 24 { 3 } elif bpp == 8 { 3 } else { 0 }
    if ch == 0 { throw MapImageError(f"BMP with {bpp} bits per pixel is not supported") }
    var px: list[int] = __prim__.list_filled(w * hh * ch, 0)
    for y in 0..hh {
        let sy = if top_down { y } else { hh - 1 - y }
        let row = off + sy * stride
        for x in 0..w {
            let o = (y * w + x) * ch
            if bpp == 8 {
                let p = 54 + 4 * d[row + x]
                px[o] = d[p + 2]
                px[o + 1] = d[p + 1]
                px[o + 2] = d[p]
            } else {
                let p = row + x * bpp // 8
                px[o] = d[p + 2]
                px[o + 1] = d[p + 1]
                px[o + 2] = d[p]
                if ch == 4 { px[o + 3] = d[p + 3] }
            }
        }
    }
    return RasterImage(w, hh, ch, px)
}

#: Decode PGM/PPM, PNG or BMP data, chosen by its signature.
pub fn decode_image(d: bytes) -> RasterImage {
    if d.len() >= 8 and d[0] == 0x89 and d[1] == 0x50 and d[2] == 0x4E and d[3] == 0x47 {
        return _decode_png(d)
    }
    if d.len() >= 2 and d[0] == 80 and d[1] >= 49 and d[1] <= 54 { return _decode_pnm(d) }
    if d.len() >= 54 and d[0] == 66 and d[1] == 77 { return _decode_bmp(d) }
    throw MapImageError("unknown image format")
}

#: Read and decode the image at `path`.
pub fn read_image(path: str) -> RasterImage { return decode_image(read_bytes(path)) }

fn _u32be(v: int) -> bytes {
    return __prim__.bytes_new([v >> 24 & 255, v >> 16 & 255, v >> 8 & 255, v & 255])
}

fn _chunk(kind: str, body: bytes) -> bytes {
    let kb = bytes(kind)
    let crc = __prim__.crc32(__prim__.bytes_join([kb, body]))
    return __prim__.bytes_join([_u32be(body.len()), kb, body, _u32be(crc)])
}

#: Encode 8-bit `channels`-channel pixels as PNG (gray, gray+alpha, RGB or RGBA).
pub fn encode_png(img: RasterImage) -> bytes {
    let colour = match img.channels {
        1 => 0,
        2 => 4,
        3 => 2,
        _ => 6,
    }
    let rb = img.width * img.channels
    var raw: list[int] = __prim__.list_filled((rb + 1) * img.height, 0)
    for y in 0..img.height {
        for i in 0..rb { raw[y * (rb + 1) + 1 + i] = img.pixels[y * rb + i] }
    }
    let ihdr = __prim__.bytes_join(
        [_u32be(img.width), _u32be(img.height), __prim__.bytes_new([8, colour, 0, 0, 0])]
    )
    return __prim__.bytes_join(
        [
            __prim__.bytes_new([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]),
            _chunk("IHDR", ihdr),
            _chunk("IDAT", __prim__.deflate(__prim__.bytes_new(raw), 6)),
            _chunk("IEND", __prim__.bytes_new([])),
        ]
    )
}

#: Encode a gray image as binary PGM with GraphicsMagick's header layout.
pub fn encode_pgm(img: RasterImage) -> bytes {
    var g: list[int] = __prim__.list_filled(img.width * img.height, 0)
    for i in 0..g.len() { g[i] = img.pixels[i * img.channels] }
    return __prim__.bytes_join(
        [bytes(f"P5\n{img.width} {img.height}\n255\n"), __prim__.bytes_new(g)]
    )
}

#: Encode as an uncompressed 24-bit (or 32-bit with alpha) bottom-up BMP.
pub fn encode_bmp(img: RasterImage) -> bytes {
    let bpp = if img.has_alpha() { 32 } else { 24 }
    let stride = (img.width * bpp // 8 + 3) // 4 * 4
    let size = 54 + stride * img.height
    var out: list[int] = __prim__.list_filled(size, 0)
    let head = [66, 77]
    for (i, v) in head.enumerate() { out[i] = v }
    fn put32(o: list[int], at: int, v: int) -> void {
        for k in 0..4 { o[at + k] = v >> 8 * k & 255 }
    }
    put32(out, 2, size)
    put32(out, 10, 54)
    put32(out, 14, 40)
    put32(out, 18, img.width)
    put32(out, 22, img.height)
    out[26] = 1
    out[28] = bpp
    put32(out, 34, stride * img.height)
    for y in 0..img.height {
        let row = 54 + (img.height - 1 - y) * stride
        for x in 0..img.width {
            let s = (y * img.width + x) * img.channels
            let g = img.channels <= 2
            let r = img.pixels[s]
            let gg = if g { r } else { img.pixels[s + 1] }
            let b = if g { r } else { img.pixels[s + 2] }
            let p = row + x * bpp // 8
            out[p] = b
            out[p + 1] = gg
            out[p + 2] = r
            if bpp == 32 { out[p + 3] = img.pixels[s + img.channels - 1] }
        }
    }
    return __prim__.bytes_new(out)
}

#: Write `img` to `path` in `format` ("pgm", "png" or "bmp").
pub fn write_image(path: str, img: RasterImage, format: str) -> void {
    let data = match format {
        "pgm" => encode_pgm(img),
        "png" => encode_png(img),
        "bmp" => encode_bmp(img),
        _ => throw MapImageError(f"cannot write .{format} images"),
    }
    write_bytes(path, data)
}
