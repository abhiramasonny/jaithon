#: cv_bridge for jaicv: `sensor_msgs/Image` and `CompressedImage` to and from jaicv `Mat`s, with Jazzy
#: cv_bridge's encoding rules and conversions (colour, YUV 4:2:2, Bayer, depth) computed on the host.
from ..msg.sensor_msgs import Image, CompressedImage
from ..msg.std_msgs import Header
from .codecs import encode_jpeg, encode_png, CodecError
from .transport import decompress
from .cvt_kernels import convert_depth, reorder_channels, gray_to_color, color_to_gray, yuv422_to_color
from .cvt_kernels import yuv422_to_gray, bayer_to_bgr, bayer_to_gray

#: A conversion cv_bridge cannot do (unknown or incompatible encodings).
pub class CvBridgeError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

let _DEPTHS = ["8U", "8S", "16U", "16S", "32S", "32F", "64F"]
let _FORMATS = ["B", "b", "H", "h", "i", "f", "d"]
let _SIZES = [1, 1, 2, 2, 4, 4, 8]
let _NAMED: dict[str, int] = {
    "bgr8": 16,
    "mono8": 0,
    "rgb8": 16,
    "mono16": 2,
    "bgr16": 18,
    "rgb16": 18,
    "bgra8": 24,
    "rgba8": 24,
    "bgra16": 26,
    "rgba16": 26,
    "bayer_rggb8": 0,
    "bayer_bggr8": 0,
    "bayer_gbrg8": 0,
    "bayer_grbg8": 0,
    "bayer_rggb16": 2,
    "bayer_bggr16": 2,
    "bayer_gbrg16": 2,
    "bayer_grbg16": 2,
    "yuv422": 8,
    "yuv422_yuy2": 8,
}
let _COLOR = [
    "rgb8",
    "bgr8",
    "rgba8",
    "bgra8",
    "rgb16",
    "bgr16",
    "rgba16",
    "bgra16",
    "yuv422",
    "yuv422_yuy2",
    "uyvy",
    "yuyv",
    "nv21",
    "nv24",
]
let _BAYER = [
    "bayer_rggb8",
    "bayer_bggr8",
    "bayer_gbrg8",
    "bayer_grbg8",
    "bayer_rggb16",
    "bayer_bggr16",
    "bayer_gbrg16",
    "bayer_grbg16",
]

fn _generic(encoding: str) -> (int, int)? {
    for (d, name) in _DEPTHS.enumerate() {
        if encoding == name { return (d, 1) }
        if encoding.starts_with(name + "C") {
            let n = encoding.slice(name.len() + 1, encoding.len()).to_int()
            if n != null and (n ?? 0) > 0 { return (d, n ?? 1) }
        }
    }
    return null
}

#: The OpenCV type code (`depth + (channels - 1) * 8`) of a ROS image encoding, as cv_bridge's `getCvType`.
pub fn encoding_to_cvtype(encoding: str) -> int {
    let named = _NAMED.get(encoding)
    if named != null { return named ?? 0 }
    let g = _generic(encoding)
    if g == null { throw CvBridgeError(f"Unrecognized image encoding [{encoding}]") }
    let (d, ch) = g ?? (0, 1)
    return d + (ch - 1) * 8
}

fn _is_color(e: str) -> bool { return _COLOR.contains(e) }

fn _is_mono(e: str) -> bool { return e == "mono8" or e == "mono16" }

fn _is_bayer(e: str) -> bool { return _BAYER.contains(e) }

fn _num_channels(e: str) -> int {
    if _is_mono(e) or _is_bayer(e) { return 1 }
    if e == "bgr8" or e == "rgb8" or e == "bgr16" or e == "rgb16" { return 3 }
    if e == "bgra8" or e == "rgba8" or e == "bgra16" or e == "rgba16" { return 4 }
    if e == "yuv422" or
        e == "yuv422_yuy2" or
        e == "uyvy" or
        e == "yuyv" or
        e == "nv21" or
        e == "nv24" {
        return 2
    }
    let g = _generic(e)
    if g != null { return (g ?? (0, 1))[1] }
    throw CvBridgeError(f"Unknown encoding {e}")
}

fn _bit_depth(e: str) -> int {
    if e.ends_with("16") and (_is_mono(e) or _is_color(e) or _is_bayer(e)) { return 16 }
    if _is_mono(e) or _is_color(e) or _is_bayer(e) { return 8 }
    let g = _generic(e)
    if g != null { return _SIZES[(g ?? (0, 1))[0]] * 8 }
    throw CvBridgeError(f"Unknown encoding {e}")
}

fn _family(e: str) -> str {
    if _is_mono(e) { return "GRAY" }
    if e == "bgr8" or e == "bgr16" { return "BGR" }
    if e == "rgb8" or e == "rgb16" { return "RGB" }
    if e == "bgra8" or e == "bgra16" { return "BGRA" }
    if e == "rgba8" or e == "rgba16" { return "RGBA" }
    if e == "yuv422" { return "YUV422" }
    if e == "yuv422_yuy2" { return "YUV422_YUY2" }
    if e.starts_with("bayer_") { return "BAYER_" + e.slice(6, 10).upper() }
    return ""
}

fn _table() -> dict[str, str] {
    var t: dict[str, str] = {}
    for f in ["GRAY", "RGB", "BGR", "RGBA", "BGRA", "YUV422"] { t[f + ">" + f] = "SAME" }
    for (s, ds) in [
        ("GRAY", ["RGB", "BGR", "RGBA", "BGRA"]),
        ("RGB", ["GRAY", "BGR", "RGBA", "BGRA"]),
        ("BGR", ["GRAY", "RGB", "RGBA", "BGRA"]),
        ("RGBA", ["GRAY", "RGB", "BGR", "BGRA"]),
        ("BGRA", ["GRAY", "RGB", "BGR", "RGBA"]),
        ("YUV422", ["GRAY", "RGB", "BGR", "RGBA", "BGRA"]),
        ("YUV422_YUY2", ["GRAY", "RGB", "BGR", "RGBA", "BGRA"]),
    ] {
        for d in ds { t[s + ">" + d] = s + "|" + d }
    }
    for (pattern, code) in [("RGGB", "BG"), ("BGGR", "RG"), ("GBRG", "GR"), ("GRBG", "GB")] {
        for d in ["GRAY", "RGB", "BGR"] {
            t["BAYER_" + pattern + ">" + d] = "BAYER" + code + "|" + d
        }
    }
    return t
}

let _CODES = _table()

fn _conversion_codes(src: str, dst: str) -> list[str] {
    let src_color = _is_color(src) or
        _is_mono(src) or
        _is_bayer(src) or
        src == "yuv422" or
        src == "yuv422_yuy2"
    let dst_color = _is_color(dst) or
        _is_mono(dst) or
        _is_bayer(dst) or
        dst == "yuv422" or
        dst == "yuv422_yuy2"
    let same_channels = _num_channels(src) == _num_channels(dst)
    if not src_color {
        if dst_color {
            throw CvBridgeError(
                f"[{src}] is not a color format. but [{dst}] is. The conversion does not make sense"
            )
        }
        if not same_channels {
            throw CvBridgeError(f"[{src}] and [{dst}] do not have the same number of channel")
        }
        return ["SAME"]
    }
    if not dst_color {
        if not same_channels {
            throw CvBridgeError(
                f"[{src}] is a color format but [{dst}] is not so they must have the same OpenCV type, CV_8UC3, CV16UC1 ...."
            )
        }
        return ["SAME"]
    }
    let code = _CODES.get(_family(src) + ">" + _family(dst))
    if code == null { throw CvBridgeError(f"Unsupported conversion from [{src}] to [{dst}]") }
    var out = [code ?? ""]
    if _bit_depth(src) != _bit_depth(dst) and _family(src) != _family(dst) { out.push("SAME") }
    return out
}

fn _max_of(depth: int) -> float {
    return [255.0, 127.0, 65535.0, 32767.0, 2147483647.0, 1.0, 1.0][depth]
}

fn _min_of(depth: int) -> float {
    return [0.0, -128.0, 0.0, -32768.0, -2147483648.0, 0.0, 0.0][depth]
}

#: Pixels on the host: `rows` x `cols` x `channels` values of OpenCV depth `depth` (0 8U ... 6 64F).
pub class HostPixels {
    pub var rows: int
    pub var cols: int
    pub var channels: int
    pub var depth: int
    pub var values: list[float]

    pub fn init(self, rows: int, cols: int, channels: int, depth: int, values: list[float]) {
        self.rows = rows
        self.cols = cols
        self.channels = channels
        self.depth = depth
        self.values = values
    }

    #: Zeroed pixels of the same size and depth with `channels` channels.
    pub fn like(self, channels: int) -> HostPixels {
        return HostPixels(
            self.rows,
            self.cols,
            channels,
            self.depth,
            [0.0] * (self.rows * self.cols * channels)
        )
    }
}

fn _apply(code: str, img: HostPixels, dst_depth: int, src: str, dst: str) -> HostPixels {
    let n = img.rows * img.cols
    let alpha = _max_of(img.depth)
    let integral = img.depth < 5
    if code == "SAME" {
        let out = HostPixels(img.rows, img.cols, img.channels, dst_depth, [0.0] * img.values.len())
        let sd = _bit_depth(src)
        let dd = _bit_depth(dst)
        let scale = if sd == 8 and dd == 16 {
            65535.0 / 255.0
        } elif sd == 16 and dd == 8 {
            255.0 / 65535.0
        } else {
            1.0
        }
        convert_depth(
            img.values,
            out.values,
            scale,
            _min_of(dst_depth),
            _max_of(dst_depth),
            dst_depth < 5
        )
        return out
    }
    let parts = code.split("|")
    let source = parts[0]
    let to = parts[1]
    let dcn = if to == "GRAY" { 1 } elif to == "RGB" or to == "BGR" { 3 } else { 4 }
    let out = img.like(dcn)
    if source.starts_with("BAYER") {
        let pattern = source.slice(5, 7)
        if to == "GRAY" {
            let flip = pattern != "BG" and pattern != "GB"
            bayer_to_gray(img.values, out.values, img.cols, img.rows, if flip {
                4899
            } else {
                1868
            }, if flip {
                1868
            } else {
                4899
            }, pattern == "GB" or pattern == "GR")
        } else {
            let mirrored: dict[str, str] = {"RG": "BG", "GR": "GB", "BG": "RG", "GB": "GR"}
            let bgr_code = if to == "BGR" { pattern } else { mirrored[pattern] }
            let blue = if bgr_code == "BG" or bgr_code == "GB" { -1 } else { 1 }
            bayer_to_bgr(
                img.values,
                out.values,
                img.cols,
                img.rows,
                blue,
                bgr_code == "GB" or bgr_code == "GR"
            )
        }
        return out
    }
    if source.starts_with("YUV422") {
        let uyvy = source == "YUV422"
        if to == "GRAY" {
            yuv422_to_gray(img.values, out.values, n, uyvy)
        } else {
            yuv422_to_color(
                img.values,
                out.values,
                img.cols,
                img.rows,
                uyvy,
                dcn,
                to.starts_with("BGR")
            )
        }
        return out
    }
    if source == "GRAY" {
        gray_to_color(img.values, out.values, n, dcn, alpha)
    } elif to == "GRAY" {
        color_to_gray(img.values, out.values, n, img.channels, source.starts_with("BGR"), integral)
    } else {
        reorder_channels(
            img.values,
            out.values,
            n,
            img.channels,
            dcn,
            source.slice(0, 3) != to.slice(0, 3),
            alpha
        )
    }
    return out
}

#: Convert `img` from encoding `src` to `dst` as cv_bridge's `toCvCopyImpl` does.
pub fn convert_pixels(img: HostPixels, src: str, dst: str) -> HostPixels {
    if dst == "" or dst == src { return img }
    let dst_depth = encoding_to_cvtype(dst) % 8
    var cur = img
    for code in _conversion_codes(src, dst) { cur = _apply(code, cur, dst_depth, src, dst) }
    return cur
}

#: The pixels of `msg` (rows without padding, byte order fixed), as cv_bridge's `matFromImage`.
pub fn pixels_of(msg: Image) -> HostPixels {
    let t = encoding_to_cvtype(msg.encoding)
    let depth = t % 8
    let ch = t // 8 + 1
    let size = _SIZES[depth]
    let row = msg.width * ch * size
    if msg.step < row {
        throw CvBridgeError(
            f"Image is wrongly formed: step < width * byte_depth * num_channels  or  {msg.step} != {msg.width} * {size} * {ch}"
        )
    }
    if msg.height * msg.step != msg.data.len() {
        throw CvBridgeError(
            f"Image is wrongly formed: height * step != size  or  {msg.height} * {msg.step} != {msg.data.len()}"
        )
    }
    var rows: list[bytes] = []
    for y in 0..msg.height { rows.push(msg.data.slice(y * msg.step, y * msg.step + row)) }
    let n = msg.width * msg.height * ch
    var data = __prim__.bytes_join(rows)
    if msg.is_bigendian != 0 and size > 1 {
        var b: list[int] = __prim__.bytes_to_list(data)
        var i = 0
        while i + size <= b.len() {
            for k in 0..size // 2 {
                let t = b[i + k]
                b[i + k] = b[i + size - 1 - k]
                b[i + size - 1 - k] = t
            }
            i += size
        }
        data = bytes(b)
    }
    if depth < 2 {
        let octets: list[int] = __prim__.bytes_to_list(data)
        return HostPixels(msg.height, msg.width, ch, depth, octets.map(|v| float(if depth == 1 and v > 127 {
            v - 256
        } else {
            v
        })))
    }
    let unpacked: list[any] = __prim__.bytes_unpack(f"{n}{_FORMATS[depth]}", data, 0, 0)
    let raw: list[any] = unpacked[0]
    return HostPixels(msg.height, msg.width, ch, depth, raw.map(|v| float(v)))
}

fn _mat_of(p: HostPixels) -> any {
    let m = __prim__.import_module("jaicv.core.mat")
    return m.Mat.from_list(p.rows, p.cols, p.depth + (p.channels - 1) * 8, p.values)
}

fn _pixels_of_mat(mat: any) -> HostPixels {
    return HostPixels(mat.rows, mat.cols, mat.channels(), mat.depth(), mat.to_list())
}

fn _type_name(type_code: int) -> str { return f"{_DEPTHS[type_code % 8]}C{type_code // 8 + 1}" }

fn _mat_bytes(mat: any) -> bytes {
    let depth = mat.depth()
    if depth == 0 { return mat.to_bytes() }
    let vals = mat.to_list()
    let n = vals.len()
    if depth < 5 { return __prim__.bytes_pack(0, f"{n}{_FORMATS[depth]}", [vals.map(|v| int(v))]) }
    return __prim__.bytes_pack(0, f"{n}{_FORMATS[depth]}", [vals])
}

#: Convert `mat` from `src` encoding to `dst` as cv_bridge's `cvtColor2` does.
pub fn cvt_color2(mat: any, src: str, dst: str) -> any {
    return _mat_of(convert_pixels(_pixels_of_mat(mat), src, dst))
}

#: rclpy's CvBridge for jaicv.
#:
#: ```
#: let bridge = CvBridge()
#: let mat = bridge.imgmsg_to_cv2(msg, "bgr8")
#: let back = bridge.cv2_to_imgmsg(mat, "bgr8")
#: ```
pub class CvBridge {
    pub fn init(self) { }

    #: The image in `msg` as a `Mat`, converted to `desired_encoding` unless it is `passthrough`.
    pub fn imgmsg_to_cv2(self, msg: Image, desired_encoding: str = "passthrough") -> any {
        let p = pixels_of(msg)
        if desired_encoding == "passthrough" { return _mat_of(p) }
        return _mat_of(convert_pixels(p, msg.encoding, desired_encoding))
    }

    #: `mat` as a `sensor_msgs/Image`; `encoding` must match the Mat's type (`passthrough` names the type, as `8UC3`).
    pub fn cv2_to_imgmsg(
        self,
        mat: any,
        encoding: str = "passthrough",
        header: Header? = null
    ) -> Image {
        let name = _type_name(mat.type_())
        let msg = Image()
        msg.height = mat.rows
        msg.width = mat.cols
        if header != null { msg.header = header ?? Header() }
        if encoding == "passthrough" {
            msg.encoding = name
        } else {
            msg.encoding = encoding
            if _type_name(encoding_to_cvtype(encoding)) != name {
                throw CvBridgeError(
                    f"encoding specified as {encoding}, but image has incompatible type {name}"
                )
            }
        }
        msg.data = _mat_bytes(mat)
        msg.step = if mat.rows > 0 { msg.data.len() // mat.rows } else { 0 }
        return msg
    }

    #: The image in a `CompressedImage` as a `Mat` (decoded as bgr8, as OpenCV does), converted to `desired_encoding`.
    pub fn compressed_imgmsg_to_cv2(
        self,
        msg: CompressedImage,
        desired_encoding: str = "passthrough"
    ) -> any {
        let img = decompress(CompressedImage(format: "image", data: msg.data))
        var mat = self.imgmsg_to_cv2(img)
        var enc = img.encoding
        if _family(enc) == "RGB" or _family(enc) == "RGBA" {
            let target = if _family(enc) == "RGB" { "bgr8" } else { "bgra8" }
            mat = cvt_color2(mat, enc, target)
            enc = target
        }
        if desired_encoding == "passthrough" { return mat }
        return cvt_color2(mat, enc, desired_encoding)
    }

    #: `mat` (8-bit BGR, BGRA or grey) encoded as `dst_format` (`jpg`, `jpeg` or `png`) in a `CompressedImage`.
    pub fn cv2_to_compressed_imgmsg(self, mat: any, dst_format: str = "jpg") -> CompressedImage {
        let ch = mat.channels()
        let enc = if ch == 1 { "mono8" } elif ch == 3 { "bgr8" } else { "bgra8" }
        let img = self.cv2_to_imgmsg(mat, enc)
        let out = CompressedImage()
        out.format = dst_format
        let f = dst_format.lower()
        if f == "jpg" or f == "jpeg" {
            out.data = encode_jpeg(img)
        } elif f == "png" {
            out.data = encode_png(img)
        } else {
            throw CvBridgeError(f"Format {dst_format} is not supported")
        }
        return out
    }
}
