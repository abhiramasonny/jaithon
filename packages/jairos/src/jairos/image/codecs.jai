#: Image codecs for image_transport: PNG (native deflate, inflate and CRC, typed-tier unfiltering),
#: JPEG (jaicv's baseline codec, imported on first use) and zstd, between `sensor_msgs/Image` and bytes.
from ..msg.sensor_msgs import Image
from .kernels import swap_channels, swap_bytes16, unfilter, depth_to_inverse, inverse_to_depth, clip_depth16
from .kernels import rvl_encode, rvl_decode

let _SIG: bytes = bytes([137, 80, 78, 71, 13, 10, 26, 10])

#: An image that cannot be encoded or decoded.
pub class CodecError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

#: Channels and bytes per channel of a ROS image encoding, or (0, 0) when unknown.
pub fn encoding_layout(encoding: str) -> (int, int) {
    let e = encoding.lower()
    if e == "mono8" or e == "8uc1" or e.starts_with("bayer_") { return (1, 1) }
    if e == "mono16" or e == "16uc1" { return (1, 2) }
    if e == "rgb8" or e == "bgr8" or e == "8uc3" { return (3, 1) }
    if e == "rgba8" or e == "bgra8" or e == "8uc4" { return (4, 1) }
    if e == "rgb16" or e == "bgr16" or e == "16uc3" { return (3, 2) }
    if e == "rgba16" or e == "bgra16" or e == "16uc4" { return (4, 2) }
    return (0, 0)
}

fn _u32(v: int) -> bytes { return bytes([v >> 24 & 255, v >> 16 & 255, v >> 8 & 255, v & 255]) }

fn _chunk(kind: str, payload: bytes) -> bytes {
    let tagged = __prim__.bytes_join([kind.to_bytes(), payload])
    return __prim__.bytes_join([_u32(payload.len()), tagged, _u32(__prim__.crc32(tagged))])
}

fn _be32(b: bytes, at: int) -> int {
    return b[at] << 24 | b[at + 1] << 16 | b[at + 2] << 8 | b[at + 3]
}

fn _tight(img: Image, row_bytes: int) -> bytes {
    if img.step == row_bytes and img.data.len() == row_bytes * img.height { return img.data }
    var rows: list[bytes] = []
    for y in 0..img.height { rows.push(img.data.slice(y * img.step, y * img.step + row_bytes)) }
    return __prim__.bytes_join(rows)
}

#: Pixel data of `img` without row padding, in PNG's channel order (RGB) and byte order (big endian).
pub fn png_pixels(img: Image) -> bytes {
    let (channels, depth) = encoding_layout(img.encoding)
    if channels == 0 { throw CodecError(f"PNG cannot hold encoding '{img.encoding}'") }
    let row_bytes = img.width * channels * depth
    var data = _tight(img, row_bytes)
    let e = img.encoding.lower()
    let swap = e.starts_with("bgr")
    let wide = depth == 2 and img.is_bigendian == 0
    if swap or wide {
        var px: list[int] = __prim__.bytes_to_list(data)
        if wide { swap_bytes16(px) }
        if swap {
            if depth == 1 { swap_channels(px, channels) } else { _swap16(px, channels) }
        }
        data = bytes(px)
    }
    return data
}

fn _swap16(px: list[int], channels: int) -> void {
    var i = 0
    let stride = channels * 2
    while i + stride <= px.len() {
        for k in 0..2 {
            let t = px[i + k]
            px[i + k] = px[i + 4 + k]
            px[i + 4 + k] = t
        }
        i += stride
    }
}

#: Encode `img` as PNG at zlib `level` (0 to 9). 8-bit images go through the platform codec (ImageIO on
#: macOS; filtering in C and libdeflate or zlib elsewhere); 16-bit rows use filter 0 and one native deflate.
pub fn encode_png(img: Image, level: int = 3) -> bytes {
    let (channels, depth) = encoding_layout(img.encoding)
    if depth == 1 and channels != 2 {
        try {
            return __prim__.render_image_encode(_tight(img, img.width * channels), img.width, img.height, channels, if img.encoding.lower().starts_with("bgr") {
                1
            } else {
                0
            }, 1, float(level))
        } catch err: RuntimeError {
        }
    }
    let data = png_pixels(img)
    let row_bytes = img.width * channels * depth
    let zero = bytes([0])
    var parts: list[bytes] = []
    for y in 0..img.height {
        parts.push(zero)
        parts.push(data.slice(y * row_bytes, (y + 1) * row_bytes))
    }
    let colour = if channels == 1 { 0 } elif channels == 3 { 2 } else { 6 }
    let ihdr = __prim__.bytes_join(
        [_u32(img.width), _u32(img.height), bytes([depth * 8, colour, 0, 0, 0])]
    )
    let idat = __prim__.deflate(__prim__.bytes_join(parts), max(0, min(9, level)))
    return __prim__.bytes_join(
        [_SIG, _chunk("IHDR", ihdr), _chunk("IDAT", idat), _chunk("IEND", bytes([]))]
    )
}

#: Decode a PNG into an Image with `encoding` (default: mono8/mono16/rgb8/rgba8 by the file's colour type;
#: bgr8 and bgra8 are converted). Every PNG filter type is accepted; palettes and interlacing are not.
pub fn decode_png(data: bytes, encoding: str = "") -> Image {
    if data.len() < 33 or data.slice(0, 8) != _SIG { throw CodecError("not a PNG") }
    let want = encoding.lower()
    let file_ch = if data[25] == 0 {
        1
    } elif data[25] == 2 {
        3
    } elif data[25] == 6 {
        4
    } else {
        0
    }
    let ch = if want == "" { file_ch } else { encoding_layout(encoding)[0] }
    let named = want == "" or
        want == "mono8" or
        want == "8uc1" or
        want == "rgb8" or
        want == "bgr8" or
        want == "8uc3" or
        want == "rgba8" or
        want == "bgra8" or
        want == "8uc4"
    if data[24] == 8 and file_ch > 0 and ch == file_ch and named {
        try {
            let img = Image()
            img.data = __prim__.render_image_decode(data, ch, if want.starts_with("bgr") {
                1
            } else {
                0
            })
            let size: list[int] = __prim__.render_image_size(data)
            img.width = size[0]
            img.height = size[1]
            img.encoding = if want != "" {
                encoding
            } elif ch == 1 {
                "mono8"
            } elif ch == 3 {
                "rgb8"
            } else {
                "rgba8"
            }
            img.step = size[0] * ch
            return img
        } catch err: Error {
        }
    }
    var at = 8
    var width = 0
    var height = 0
    var bits = 0
    var colour = 0
    var interlace = 0
    var idat: list[bytes] = []
    while at + 8 <= data.len() {
        let n = _be32(data, at)
        let kind = data.slice(at + 4, at + 8).decode()
        let body = data.slice(at + 8, at + 8 + n)
        if kind == "IHDR" {
            width = _be32(body, 0)
            height = _be32(body, 4)
            bits = body[8]
            colour = body[9]
            interlace = body[12]
        } elif kind == "IDAT" {
            idat.push(body)
        } elif kind == "IEND" {
            break
        }
        at += 12 + n
    }
    if interlace != 0 { throw CodecError("interlaced PNG is not supported") }
    if width <= 0 or height <= 0 or width > 1 << 24 or height > 1 << 24 or width * height > 1 << 28 {
        throw CodecError(f"PNG size {width}x{height} is out of range")
    }
    if bits != 8 and bits != 16 { throw CodecError(f"PNG bit depth {bits} is not supported") }
    let channels = if colour == 0 {
        1
    } elif colour == 2 {
        3
    } elif colour == 4 {
        2
    } elif colour == 6 {
        4
    } else {
        0
    }
    if channels == 0 or channels == 2 {
        throw CodecError(f"PNG colour type {colour} is not supported")
    }
    let depth = bits // 8
    let row_bytes = width * channels * depth
    let raw = __prim__.inflate(
        __prim__.bytes_join(idat),
        (row_bytes + 1) * height,
        (row_bytes + 1) * height + 1
    )
    if raw.len() < (row_bytes + 1) * height { throw CodecError("PNG image data is short") }
    var filtered = false
    for y in 0..height {
        if raw[y * (row_bytes + 1)] != 0 { filtered = true }
    }
    var pixels: bytes = bytes([])
    var px: list[int] = []
    if filtered {
        let rl: list[int] = __prim__.bytes_to_list(raw)
        px = [0] * (row_bytes * height)
        if unfilter(rl, px, height, row_bytes, channels * depth) != 0 {
            throw CodecError("unknown PNG filter type")
        }
    } else {
        var rows: list[bytes] = []
        for y in 0..height {
            rows.push(raw.slice(y * (row_bytes + 1) + 1, (y + 1) * (row_bytes + 1)))
        }
        pixels = __prim__.bytes_join(rows)
    }
    var enc = encoding
    if enc == "" {
        enc = if channels == 1 {
            if depth == 1 {
                "mono8"
            } else {
                "mono16"
            }
        } elif channels == 3 {
            if depth == 1 {
                "rgb8"
            } else {
                "rgb16"
            }
        } else {
            if depth == 1 {
                "rgba8"
            } else {
                "rgba16"
            }
        }
    }
    let swap = enc.lower().starts_with("bgr") and channels >= 3
    if swap or depth == 2 {
        if not filtered { px = __prim__.bytes_to_list(pixels) }
        if depth == 2 { swap_bytes16(px) }
        if swap {
            if depth == 1 { swap_channels(px, channels) } else { _swap16(px, channels) }
        }
        filtered = true
    }
    if filtered { pixels = bytes(px) }
    let img = Image()
    img.width = width
    img.height = height
    img.encoding = enc
    img.is_bigendian = 0
    img.step = row_bytes
    img.data = pixels
    return img
}

fn _jaicv() -> list[any] {
    return [
        __prim__.import_module("jaicv.core.mat"),
        __prim__.import_module("jaicv.core.types"),
        __prim__.import_module("jaicv.imgcodecs.jpeg"),
    ]
}

#: Encode an 8-bit `img` (mono8, rgb8, bgr8, rgba8, bgra8; alpha is dropped) as baseline JPEG at `quality`,
#: through ImageIO on Apple platforms (about 0.5 ms at 640x480) and jaicv's encoder elsewhere.
pub fn encode_jpeg(img: Image, quality: int = 95) -> bytes {
    let (channels, depth) = encoding_layout(img.encoding)
    if depth != 1 or channels == 0 {
        throw CodecError(
            f"JPEG compression requires 8-bit mono or colour images (input format is: {img.encoding})"
        )
    }
    let row_bytes = img.width * channels
    var data = _tight(img, row_bytes)
    let e = img.encoding.lower()
    try {
        return __prim__.render_image_encode(data, img.width, img.height, channels, if e.starts_with("bgr") {
            1
        } else {
            0
        }, 0, float(quality) / 100.0)
    } catch err: RuntimeError {
        data = _tight(img, row_bytes)
    }
    var out_ch = if channels == 1 { 1 } else { 3 }
    if channels == 4 or e.starts_with("rgb") {
        let px: list[int] = __prim__.bytes_to_list(data)
        if e.starts_with("rgb") { swap_channels(px, channels) }
        if channels == 4 {
            var packed: list[int] = []
            var i = 0
            while i < px.len() {
                packed.push(px[i])
                packed.push(px[i + 1])
                packed.push(px[i + 2])
                i += 4
            }
            data = bytes(packed)
        } else {
            data = bytes(px)
        }
    }
    let m = _jaicv()
    let mat = m[0].Mat.from_bytes(img.height, img.width, m[1].CV_MAKETYPE(m[1].CV_8U, out_ch), data)
    return m[2].encode(mat, quality: quality)
}

#: Decode a JPEG into an Image with `encoding` (default bgr8 for colour, mono8 for grey; rgb8 is converted),
#: through ImageIO on Apple platforms (about 1.2 ms at 640x480) and jaicv's decoder elsewhere.
pub fn decode_jpeg(data: bytes, encoding: str = "") -> Image {
    try {
        let size: list[int] = __prim__.render_image_size(data)
        let channels = if size[2] <= 2 { 1 } else { 3 }
        var enc = encoding
        if enc == "" { enc = if channels == 1 { "mono8" } else { "bgr8" } }
        let wanted = encoding_layout(enc)[0]
        let ch = if wanted == 1 or wanted == 4 { wanted } else { 3 }
        let img = Image()
        img.width = size[0]
        img.height = size[1]
        img.encoding = enc
        img.step = size[0] * ch
        img.data = __prim__.render_image_decode(data, ch, if enc.lower().starts_with("bgr") {
            1
        } else {
            0
        })
        return img
    } catch err: Error {
        if not err.message.contains("render_image_") { throw err }
    }
    let m = _jaicv()
    let mat = m[2].decode(data)
    let channels = mat.channels()
    var pixels: bytes = mat.to_bytes()
    var enc = encoding
    if enc == "" { enc = if channels == 1 { "mono8" } else { "bgr8" } }
    if channels == 3 and enc.lower().starts_with("rgb") {
        let px: list[int] = __prim__.bytes_to_list(pixels)
        swap_channels(px, 3)
        pixels = bytes(px)
    }
    let img = Image()
    img.width = mat.cols
    img.height = mat.rows
    img.encoding = enc
    img.step = mat.cols * channels
    img.data = pixels
    return img
}

#: zstd-compress the pixel data (the jaiROS `zstd` transport).
pub fn encode_zstd(img: Image, level: int = 3) -> bytes {
    return __prim__.bytes_zstd(img.data, level)
}

#: compressed_depth_image_transport's encoding of a 32FC1 (metres) or 16UC1 (millimetres) depth image:
#: a 12-byte header (format 0, two float32 quantization parameters) and a 16-bit PNG, or with `format`
#: `rvl` the width, height and RVL words. Float depth is stored as quantized inverse depth `a / d + b` with
#: `a = q (q + 1)`, `b = 1 - a / depth_max`; 16-bit depth beyond `depth_max` metres is zeroed. Returns the
#: data and the `format` string.
pub fn encode_compressed_depth(
    img: Image,
    depth_max: float = 10.0,
    depth_quantization: float = 100.0,
    png_level: int = 9,
    format: str = "png"
) -> (bytes, str) {
    if format != "png" and format != "rvl" {
        throw CodecError(f"unknown compressedDepth format '{format}'")
    }
    let e = img.encoding.upper()
    let n = img.width * img.height
    var a = 0.0
    var b = 0.0
    var inv: list[int] = [0] * n
    if e == "32FC1" {
        let unpacked: list[any] = __prim__.bytes_unpack(f"{n}f", _tight(img, img.width * 4), 0, 0)
        let depth: list[float] = unpacked[0]
        a = depth_quantization * (depth_quantization + 1.0)
        b = 1.0 - a / depth_max
        depth_to_inverse(depth, inv, a, b, depth_max)
    } elif e == "16UC1" or e == "MONO16" {
        let unpacked: list[any] = __prim__.bytes_unpack(f"{n}H", _tight(img, img.width * 2), 0, 0)
        inv = unpacked[0]
        clip_depth16(inv, int(depth_max * 1000.0))
    } else {
        throw CodecError(
            f"Compression requires single-channel 32bit-floating point or 16bit raw depth images (input format is: {img.encoding})."
        )
    }
    let fields: list[any] = [0, a, b]
    let header = __prim__.bytes_pack(0, "iff", fields)
    if format == "rvl" {
        var words: list[int] = [0] * (n + 8)
        let count = rvl_encode(inv, words, [0, 0, 0])
        let size: list[any] = [img.width, img.height]
        let body = __prim__.bytes_pack(0, f"II{count}I", size + [words.slice(0, count)])
        return (__prim__.bytes_join([header, body]), img.encoding + "; compressedDepth rvl")
    }
    let m = Image(height: img.height, width: img.width, encoding: "mono16", step: img.width * 2)
    m.data = __prim__.bytes_pack(0, f"{n}H", [inv])
    return (
        __prim__.bytes_join([header, encode_png(m, png_level)]),
        img.encoding + "; compressedDepth png"
    )
}

#: Decode compressedDepth `data` (`format` `png` or `rvl`) back to an Image of `encoding` (32FC1 gets NaN
#: where the depth was invalid).
pub fn decode_compressed_depth(data: bytes, encoding: str, format: str = "png") -> Image {
    if data.len() <= 12 { throw CodecError("compressedDepth data is shorter than its header") }
    let head: list[any] = __prim__.bytes_unpack("iff", data, 0, 0)
    var raw: list[int] = []
    var png = Image()
    if format == "rvl" {
        if data.len() < 20 { throw CodecError("Received malformed RVL-encoded image.") }
        let dims: list[any] = __prim__.bytes_unpack("II", data, 12, 0)
        png.width = dims[0]
        png.height = dims[1]
        let pixels = png.width * png.height
        if pixels == 0 or pixels > (data.len() - 12) * 5 {
            throw CodecError(
                f"Received malformed RVL-encoded image. It reports size {png.width}x{png.height}."
            )
        }
        let count = (data.len() - 20) // 4
        let body: list[any] = __prim__.bytes_unpack(f"{count}I", data, 20, 0)
        raw = [0] * pixels
        if not rvl_decode(body[0], raw, [0, 0, 0]) {
            throw CodecError("Received malformed RVL-encoded image.")
        }
    } else {
        png = decode_png(data.slice(12, data.len()))
        let unpacked: list[any] = __prim__.bytes_unpack(
            f"{png.width * png.height}H",
            png.data,
            0,
            0
        )
        raw = unpacked[0]
    }
    let n = png.width * png.height
    let out = Image(height: png.height, width: png.width, encoding: encoding)
    if encoding.upper() == "32FC1" {
        var depth: list[float] = [0.0] * n
        inverse_to_depth(raw, depth, head[1], head[2], float("nan"))
        out.step = png.width * 4
        out.data = __prim__.bytes_pack(0, f"{n}f", [depth])
    } else {
        out.step = png.width * 2
        out.data = __prim__.bytes_pack(0, f"{n}H", [raw])
    }
    return out
}
