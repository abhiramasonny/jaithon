#: cv_bridge for jaicv: `sensor_msgs/Image` and `CompressedImage` to and from jaicv `Mat`s, with the
#: colour and depth conversions cv_bridge's `cvtColor2` performs between the standard encodings.
from ..msg.sensor_msgs import Image, CompressedImage
from ..msg.std_msgs import Header
from .codecs import encoding_layout, encode_jpeg, encode_png, CodecError
from .transport import decompress
from .kernels import swap_bytes16

#: A conversion cv_bridge cannot do (unknown or incompatible encodings).
pub class CvBridgeError extends ValueError {
    pub fn init(self, message: str) { ValueError.init(self, message) }
}

let _CV_8U = 0
let _CV_16U = 2
let _CV_32F = 5

fn _jaicv() -> list[any] {
    return [__prim__.import_module("jaicv.core.mat"), __prim__.import_module("jaicv.imgproc.color")]
}

fn _family(encoding: str) -> str {
    let e = encoding.lower()
    if e == "mono8" or e == "mono16" or e == "8uc1" or e == "16uc1" { return "gray" }
    if e.starts_with("rgba") { return "rgba" }
    if e.starts_with("bgra") { return "bgra" }
    if e.starts_with("rgb") { return "rgb" }
    if e.starts_with("bgr") { return "bgr" }
    return ""
}

let _CODES: dict[str, int] = {
    "bgr>rgb": 4,
    "rgb>bgr": 4,
    "bgra>rgba": 5,
    "rgba>bgra": 5,
    "bgr>bgra": 0,
    "rgb>rgba": 0,
    "bgra>bgr": 1,
    "rgba>rgb": 1,
    "bgr>rgba": 2,
    "rgb>bgra": 2,
    "rgba>bgr": 3,
    "bgra>rgb": 3,
    "bgr>gray": 6,
    "rgb>gray": 7,
    "gray>bgr": 8,
    "gray>rgb": 8,
    "gray>bgra": 9,
    "gray>rgba": 9,
    "bgra>gray": 10,
    "rgba>gray": 11,
}

#: The jaicv type code of a ROS image encoding (`mono8` is CV_8UC1, `32FC1` CV_32FC1, ...).
pub fn encoding_to_cvtype(encoding: str) -> int {
    let e = encoding.upper()
    if e.starts_with("32FC") {
        let ch = e.slice(4, e.len()).to_int() ?? 1
        return _CV_32F + (ch - 1) * 8
    }
    let (ch, depth) = encoding_layout(encoding)
    if ch == 0 { throw CvBridgeError(f"Unrecognized image encoding [{encoding}]") }
    return (if depth == 2 { _CV_16U } else { _CV_8U }) + (ch - 1) * 8
}

fn _type_name(type_code: int) -> str {
    let depth = type_code % 8
    let ch = type_code // 8 + 1
    let d = if depth == _CV_8U {
        "8U"
    } elif depth == _CV_16U {
        "16U"
    } elif depth == _CV_32F {
        "32F"
    } else {
        "64F"
    }
    return f"{d}C{ch}"
}

fn _mat_from(rows: int, cols: int, type_code: int, data: bytes) -> any {
    let m = _jaicv()[0]
    let depth = type_code % 8
    let ch = type_code // 8 + 1
    let n = rows * cols * ch
    if depth == _CV_8U { return m.Mat.from_bytes(rows, cols, type_code, data) }
    let fmt = if depth == _CV_16U { f"{n}H" } else { f"{n}f" }
    let vals: list[any] = __prim__.bytes_unpack(fmt, data, 0, 0)
    let fl: list[float] = vals[0].map(|v| float(v))
    return m.Mat.from_list(rows, cols, type_code, fl)
}

fn _mat_bytes(mat: any) -> bytes {
    let depth = mat.depth()
    if depth == _CV_8U { return mat.to_bytes() }
    let vals = mat.to_list()
    let n = vals.len()
    if depth == _CV_16U { return __prim__.bytes_pack(0, f"{n}H", [vals.map(|v| int(v))]) }
    return __prim__.bytes_pack(0, f"{n}f", [vals])
}

fn _tight(msg: Image) -> bytes {
    let (ch, depth) = encoding_layout(msg.encoding)
    let px = if msg.encoding.upper().starts_with("32FC") { 4 } else { max(1, ch * depth) }
    let row = msg.width * px
    if msg.step == row or msg.height == 0 { return msg.data.slice(0, row * msg.height) }
    var rows: list[bytes] = []
    for y in 0..msg.height { rows.push(msg.data.slice(y * msg.step, y * msg.step + row)) }
    return __prim__.bytes_join(rows)
}

#: Convert `mat` from `src` encoding to `dst` as cv_bridge's `cvtColor2` does: colour order and channel
#: changes through jaicv's `cvt_color`, 16-bit to 8-bit by dividing by 256, 8-bit to 16-bit by multiplying.
pub fn cvt_color2(mat: any, src: str, dst: str) -> any {
    if src == dst or src.lower() == dst.lower() { return mat }
    let sf = _family(src)
    let df = _family(dst)
    if sf == "" or df == "" {
        throw CvBridgeError(f"Unsupported conversion from [{src}] to [{dst}]")
    }
    let m = _jaicv()
    let (_sc, sd) = encoding_layout(src)
    let (_dc, dd) = encoding_layout(dst)
    var cur = mat
    var cur_depth = sd
    if sd == 2 and dd == 1 or sd == 2 and sf != df {
        cur = m[0].Mat.from_bytes(
            mat.rows,
            mat.cols,
            _CV_8U + (mat.channels() - 1) * 8,
            mat.to_bytes(1.0 / 256.0)
        )
        cur_depth = 1
    }
    if sf != df {
        let code = _CODES.get(sf + ">" + df) ?? (throw CvBridgeError(f"Unsupported conversion from [{src}] to [{dst}]"))
        cur = m[1].cvt_color(cur, code)
    }
    if dd == 2 and cur_depth == 1 {
        let vals = cur.to_list().map(|v| v * 256.0)
        cur = m[0].Mat.from_list(cur.rows, cur.cols, _CV_16U + (cur.channels() - 1) * 8, vals)
    }
    return cur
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
        let t = encoding_to_cvtype(msg.encoding)
        var data = _tight(msg)
        if msg.is_bigendian != 0 and t % 8 == _CV_16U {
            let px: list[int] = __prim__.bytes_to_list(data)
            swap_bytes16(px)
            data = bytes(px)
        }
        let mat = _mat_from(msg.height, msg.width, t, data)
        if desired_encoding == "passthrough" { return mat }
        return cvt_color2(mat, msg.encoding, desired_encoding)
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
        if _family(enc) == "rgb" or _family(enc) == "rgba" {
            let target = if _family(enc) == "rgb" { "bgr8" } else { "bgra8" }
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
