#: image_transport and message_filters: PNG/JPEG against OpenCV files (tests/golden/image), round trips through
#: every transport, camera pairing, and the synchronizers against rclpy on the same scripted stamps.
import std.os as os
from std.io import Path, read_file, read_bytes
from std.json import parse
import jairos as ros
from jairos import Context, TimeSource, SingleThreadedExecutor, Node, Time
from jairos.image import encode_png, decode_png, encode_jpeg, decode_jpeg, ImagePublisher, ImageSubscriber
from jairos.image import CameraPublisher, CameraSubscriber, camera_info_topic, compress, decompress, list_transports
from jairos.image import encode_compressed_depth, decode_compressed_depth, CvBridge, CvBridgeError, CodecError
from jairos.message_filters import SimpleFilter, Cache, TimeSynchronizer, ApproximateTimeSynchronizer, Chain, PassThrough
from jairos.msg.sensor_msgs import Image, CameraInfo
from jairos.msg.std_msgs import Header
from jairos.msg.builtin_interfaces import Time as TimeMsg
from std.test import assert_eq, assert_true, assert_false, assert_throws, assert_near

fn golden(name: str) -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_image_transport.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = os.cwd() + "/" + dir }
            return dir + "golden/image/" + name
        }
    }
    return Path(os.cwd()).join("packages", "jairos", "tests", "golden", "image", name).to_str()
}

fn pixels() -> dict[str, any] { return parse(read_file(golden("pixels.json"))) }

fn rgb_image() -> Image {
    let p = pixels()
    let img = Image()
    img.width = p["width"]
    img.height = p["height"]
    img.encoding = "rgb8"
    img.step = img.width * 3
    let vals: list[any] = p["rgb8"]
    img.data = bytes(vals.map(|v| int(v)))
    return img
}

fn mean_diff(a: bytes, b: bytes) -> float {
    var total = 0
    for i in 0..a.len() {
        total += if a[i] > b[i] { a[i] - b[i] } else { b[i] - a[i] }
    }
    return float(total) / float(a.len())
}

fn test_png_matches_opencv_both_ways() -> void {
    let want = rgb_image()
    let theirs = decode_png(read_bytes(golden("cv2_rgb.png")))
    assert_eq((theirs.width, theirs.height, theirs.encoding), (32, 24, "rgb8"))
    assert_eq(theirs.data, want.data)
    let as_bgr = decode_png(read_bytes(golden("cv2_rgb.png")), "bgr8")
    assert_eq(as_bgr.data.slice(0, 3), bytes([want.data[2], want.data[1], want.data[0]]))
    let ours = encode_png(want, 6)
    assert_eq(decode_png(ours).data, want.data)
    assert_eq(decode_png(encode_png(as_bgr, 1), "bgr8").data, as_bgr.data)
    let p = pixels()
    let m16 = decode_png(read_bytes(golden("cv2_mono16.png")))
    assert_eq(m16.encoding, "mono16")
    let vals: list[any] = p["mono16"]
    assert_eq(m16.data[2] | m16.data[3] << 8, int(vals[1]))
    assert_eq(decode_png(encode_png(m16)).data, m16.data)
}

fn test_jpeg_against_opencv() -> void {
    let want = rgb_image()
    let theirs = decode_jpeg(read_bytes(golden("cv2_rgb.jpg")), "rgb8")
    assert_eq((theirs.width, theirs.height), (32, 24))
    assert_true(mean_diff(theirs.data, want.data) < 6.0, f"{mean_diff(theirs.data, want.data)}")
    let ours = decode_jpeg(encode_jpeg(want, 95), "rgb8")
    assert_true(mean_diff(ours.data, want.data) < 6.0, f"{mean_diff(ours.data, want.data)}")
    let mono = Image(height: 8, width: 8, encoding: "mono8", step: 8, data: bytes([128] * 64))
    assert_eq(decode_jpeg(encode_jpeg(mono)).encoding, "mono8")
    let deep = Image(height: 2, width: 2, encoding: "mono16", step: 4, data: bytes([0] * 8))
    assert_throws(Error, || encode_jpeg(deep))
}

fn test_compressed_format_strings() -> void {
    let img = rgb_image()
    let j = compress(img, "jpeg", 90, 3)
    assert_eq(j.format, "rgb8; jpeg compressed bgr8")
    let p = compress(img, "png", 90, 3)
    assert_eq(p.format, "rgb8; png compressed bgr8")
    assert_eq(decompress(p).data, img.data)
    assert_eq(decompress(p).encoding, "rgb8")
    assert_eq(
        list_transports(),
        [
            "image_transport/raw",
            "image_transport/compressed",
            "image_transport/zstd",
            "image_transport/compressedDepth",
        ]
    )
    assert_eq(camera_info_topic("/camera/image_raw"), "/camera/camera_info")
}

fn test_transports_round_trip_and_camera_pairs() -> void {
    let ctx = Context(args: [], time: TimeSource.manual_at(5_000_000_000))
    let ex = SingleThreadedExecutor(ctx)
    let a = Node("camera", context: ctx, enable_rosout: false)
    let b = Node("viewer", context: ctx, enable_rosout: false, parameter_overrides: {})
    ex.add_node(a)
    ex.add_node(b)
    a.declare_parameter("camera.image_raw.compressed.format", "png")
    let cam = CameraPublisher(a, "camera/image_raw")
    var raw: list[Image] = []
    var png: list[Image] = []
    var zst: list[Image] = []
    var pairs: list[(Image, CameraInfo)] = []
    ImageSubscriber(b, "camera/image_raw", |m| raw.push(m))
    ImageSubscriber(b, "camera/image_raw", |m| png.push(m), transport: "compressed")
    ImageSubscriber(b, "camera/image_raw", |m| zst.push(m), transport: "zstd")
    CameraSubscriber(b, "camera/image_raw", fn(i: Image, c: CameraInfo) -> void {
        pairs.push((i, c))
    }, transport: "compressed")
    assert_eq(cam.image.get_num_subscribers(), 4)
    let img = rgb_image()
    img.header = Header(TimeMsg(5, 0), "cam_optical")
    let info = CameraInfo(width: 32, height: 24, distortion_model: "plumb_bob")
    cam.publish(img, info)
    for k in 0..20 { ex.spin_some() }
    assert_eq(raw[0].data, img.data)
    assert_eq(png[0].data, img.data)
    assert_eq(png[0].header.frame_id, "cam_optical")
    assert_eq(zst[0].data, img.data)
    assert_eq(zst[0].encoding, "rgb8")
    assert_eq(pairs.len(), 1)
    assert_eq(pairs[0][1].header.stamp, TimeMsg(5, 0))
    assert_eq(pairs[0][0].data, img.data)
    ctx.shutdown()
}

class Stamped {
    pub var header: Header
    pub var tag: str

    fn init(self, ns: int, tag: str) {
        self.header = Header(TimeMsg(ns // 1_000_000_000, ns % 1_000_000_000), "")
        self.tag = tag
    }
}

fn run_sync(kind: str, slop: float) -> list[list[str]] {
    let g = parse(read_file(golden("sync.json")))
    let inputs = [SimpleFilter(), SimpleFilter(), SimpleFilter()]
    let sync: any = if kind == "exact" {
        TimeSynchronizer(inputs, 5)
    } else {
        ApproximateTimeSynchronizer(inputs, 5, slop)
    }
    var got: list[list[str]] = []
    sync.register_callback(fn(a: any, b: any, c: any) -> void { got.push([a.tag, b.tag, c.tag]) })
    for e in g["events"] { inputs[int(e[0])].signal_message(Stamped(int(e[1]), str(e[2]))) }
    return got
}

fn test_synchronizers_match_rclpy() -> void {
    let g = parse(read_file(golden("sync.json")))
    assert_eq(run_sync("approx", 0.025), g["approx_slop_25ms"])
    assert_eq(run_sync("approx", 0.05), g["approx_slop_50ms"])
    assert_eq(run_sync("exact", 0.0), g["exact"])
}

fn test_cache_and_chain() -> void {
    let src = SimpleFilter()
    let cache = Cache(src, 3)
    for ms in [30, 10, 20, 40] { src.signal_message(Stamped(ms * 1_000_000, f"m{ms}")) }
    assert_eq(cache.cache.map(|m| m.tag), ["m20", "m30", "m40"])
    assert_eq(cache.get_interval(15_000_000, 35_000_000).map(|m| m.tag), ["m20", "m30"])
    assert_eq(cache.get_elem_after_time(Time(nanoseconds: 25_000_000)).tag, "m30")
    assert_eq(cache.get_elem_before_time(25_000_000).tag, "m20")
    assert_eq(cache.get_oldest_time(), Time(nanoseconds: 20_000_000))
    let chain = Chain()
    chain.add_filter(PassThrough())
    chain.add_filter(Cache(null, 2))
    var out: list[str] = []
    chain.register_callback(|m| out.push(m.tag))
    chain.add(Stamped(1, "x"))
    assert_eq(out, ["x"])
    assert_eq(chain.get_filter(1).cache.len(), 1)
}

fn test_compressed_depth_both_kinds() -> void {
    let w = 4
    let h = 2
    let depths = [0.5, 1.0, 2.0, 9.5, 12.0, 0.25, 3.0, 4.0]
    let img = Image(height: h, width: w, encoding: "32FC1", step: w * 4)
    img.data = __prim__.bytes_pack(0, "8f", [depths])
    let (data, format) = encode_compressed_depth(img)
    assert_eq(format, "32FC1; compressedDepth png")
    let head: list[any] = __prim__.bytes_unpack("iff", data, 0, 0)
    assert_eq(head[0], 0)
    assert_true(head[1] == 10100.0)
    let back = decode_compressed_depth(data, "32FC1")
    let got: list[any] = __prim__.bytes_unpack("8f", back.data, 0, 0)
    let vals: list[float] = got[0]
    for i in 0..8 {
        if depths[i] >= 10.0 {
            assert_true(vals[i] != vals[i], f"{i} should be NaN")
        } else {
            let rel = (vals[i] - depths[i]) / depths[i]
            assert_true(rel < 0.002 and rel > -0.002, f"{i}: {vals[i]} vs {depths[i]}")
        }
    }
    let mm = Image(height: 1, width: 3, encoding: "16UC1", step: 6)
    mm.data = __prim__.bytes_pack(0, "3H", [[500, 12000, 9999]])
    let (d16, f16) = encode_compressed_depth(mm)
    assert_eq(f16, "16UC1; compressedDepth png")
    let b16 = decode_compressed_depth(d16, "16UC1")
    let raw: list[any] = __prim__.bytes_unpack("3H", b16.data, 0, 0)
    assert_eq(raw[0], [500, 0, 9999])
}

fn test_cv_bridge_round_trips_and_conversions() -> void {
    let bridge = CvBridge()
    let img = rgb_image()
    let mat = bridge.imgmsg_to_cv2(img)
    assert_eq((mat.rows, mat.cols, mat.channels()), (24, 32, 3))
    let back = bridge.cv2_to_imgmsg(mat, "rgb8")
    assert_eq(back.data, img.data)
    assert_eq(bridge.cv2_to_imgmsg(mat).encoding, "8UC3")
    let bgr = bridge.imgmsg_to_cv2(img, "bgr8").to_bytes()
    assert_eq(
        bgr.slice(0, 6),
        bytes([img.data[2], img.data[1], img.data[0], img.data[5], img.data[4], img.data[3]])
    )
    let gray = bridge.imgmsg_to_cv2(img, "mono8")
    assert_eq(gray.channels(), 1)
    let px = img.data
    let want = int(0.299 * float(px[3]) + 0.587 * float(px[4]) + 0.114 * float(px[5]) + 0.5)
    let g = gray.to_bytes()[1]
    assert_true(g - want <= 1 and want - g <= 1, f"{g} vs {want}")
    assert_throws(CvBridgeError, || bridge.cv2_to_imgmsg(mat, "mono16"))
    let depth = Image(height: 1, width: 2, encoding: "32FC1", step: 8)
    depth.data = __prim__.bytes_pack(0, "2f", [[1.5, -2.0]])
    let dm = bridge.imgmsg_to_cv2(depth)
    assert_eq(dm.to_list(), [1.5, -2.0])
    assert_eq(bridge.cv2_to_imgmsg(dm, "32FC1").data, depth.data)
    let c = bridge.cv2_to_compressed_imgmsg(bridge.imgmsg_to_cv2(img, "bgr8"), "png")
    assert_eq(c.format, "png")
    let again = bridge.compressed_imgmsg_to_cv2(c, "rgb8")
    assert_eq(bridge.cv2_to_imgmsg(again, "rgb8").data, img.data)
}

fn test_png_round_trips_every_8bit_layout() -> void {
    for (enc, ch) in [("mono8", 1), ("rgb8", 3), ("bgr8", 3), ("rgba8", 4), ("bgra8", 4)] {
        var px: list[int] = []
        for i in 0..37 * 23 * ch { px.push(i * 7919 % 256) }
        let img = Image(height: 23, width: 37, encoding: enc, step: 37 * ch, data: bytes(px))
        for level in [1, 3] {
            let p = encode_png(img, level)
            assert_eq(decode_png(p, enc).data, img.data)
            assert_eq(decode_png(p).encoding, if ch == 1 {
                "mono8"
            } elif ch == 3 {
                "rgb8"
            } else {
                "rgba8"
            })
        }
    }
}

fn test_compressed_depth_rvl() -> void {
    let tiny = Image(height: 1, width: 3, encoding: "16UC1", step: 6)
    tiny.data = __prim__.bytes_pack(0, "3H", [[0, 0, 5]])
    let (t, tf) = encode_compressed_depth(tiny, format: "rvl")
    assert_eq(tf, "16UC1; compressedDepth rvl")
    assert_eq(t.slice(12, t.len()), bytes([3, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0xA1, 0x21]))
    var px: list[int] = []
    for i in 0..64 * 48 { px.push(if i % 7 == 0 { 0 } else { 500 + i % 97 * 13 }) }
    let mm = Image(height: 48, width: 64, encoding: "16UC1", step: 128)
    mm.data = __prim__.bytes_pack(0, f"{px.len()}H", [px])
    let (d16, f16) = encode_compressed_depth(mm, format: "rvl")
    assert_eq(decode_compressed_depth(d16, "16UC1", "rvl").data, mm.data)
    let depth = Image(height: 1, width: 4, encoding: "32FC1", step: 16)
    depth.data = __prim__.bytes_pack(0, "4f", [[0.5, 2.0, 12.0, 3.25]])
    let (df, ff) = encode_compressed_depth(depth, format: "rvl")
    assert_eq(ff, "32FC1; compressedDepth rvl")
    let back: list[any] = __prim__.bytes_unpack(
        "4f",
        decode_compressed_depth(df, "32FC1", "rvl").data,
        0,
        0
    )
    let vals: list[float] = back[0]
    assert_near(vals[0], 0.5, 0.001)
    assert_near(vals[3], 3.25, 0.01)
    assert_true(vals[2] != vals[2])
    assert_throws(CodecError, || decode_compressed_depth(df.slice(0, 20), "32FC1", "rvl"))
}

fn test_malformed_depth_and_png_are_refused() -> void {
    assert_eq(__prim__.inflate(bytes([]), 1000).len(), 0)
    assert_throws(ValueError, || __prim__.inflate(__prim__.deflate(bytes([0] * 5000), 6), 100, 200))
    var px: list[int] = []
    for i in 0..16 * 12 { px.push(if i % 5 == 0 { 0 } else { 400 + i * 37 % 3000 }) }
    let img = Image(height: 12, width: 16, encoding: "16UC1", step: 32)
    img.data = __prim__.bytes_pack(0, f"{px.len()}H", [px])
    var seed = 7
    for round in 0..400 {
        let kind = if round % 2 == 0 { "rvl" } else { "png" }
        let (data, _f) = encode_compressed_depth(img, format: kind)
        var b: list[int] = __prim__.bytes_to_list(data)
        for e in 0..3 {
            seed = (seed * 1103515245 + 12345) % 2147483648
            let at = seed % b.len()
            if seed % 5 == 0 { b = b.slice(0, max(1, at)) } else { b[at] = seed // 7 % 256 }
        }
        try {
            decode_compressed_depth(bytes(b), "16UC1", kind)
        } catch err: Error {
        }
        try {
            decode_png(bytes(b).slice(12, b.len()))
        } catch err: Error {
        }
    }
}

fn test_png_parallel_strips_round_trip_at_every_level() -> void {
    var px: list[int] = []
    var seed = 12345
    for y in 0..300 {
        for x in 0..256 {
            seed = (seed * 1103515245 + 12345) % 2147483648
            let noise = if y < 100 {
                seed % 256
            } elif y < 200 {
                (x + y) % 256
            } else {
                (x // 16 * 40 + seed % 5) % 256
            }
            px.push(noise)
            px.push((x * 3 + y) % 256)
            px.push(if y % 37 == 0 { 255 } else { x % 7 })
        }
    }
    for enc in ["rgb8", "bgr8"] {
        let img = Image(height: 300, width: 256, encoding: enc, step: 768, data: bytes(px))
        for level in 0..10 {
            let png = encode_png(img, level)
            assert_eq(decode_png(png, enc).data, img.data, f"{enc} level {level}")
        }
    }
}

fn _golden_message(src: str, values: list[any], width: int, height: int) -> Image {
    let wide = src.ends_with("16") or src == "16UC1"
    let fmt = if src == "32FC1" { "f" } elif wide { "H" } else { "B" }
    let size = if src == "32FC1" { 4 } elif wide { 2 } else { 1 }
    let ch = values.len() // (width * height)
    let msg = Image(height: height, width: width, encoding: src, step: width * ch * size)
    let data: list[any] = if fmt == "f" { values.map(|v| float(v)) } else { values.map(|v| int(v)) }
    msg.data = __prim__.bytes_pack(0, f"{values.len()}{fmt}", [data])
    return msg
}

fn test_cv_bridge_matches_jazzy_on_every_encoding_pair() -> void {
    let table = parse(read_file(golden("../cv_bridge.json")))
    let w: int = table["width"]
    let h: int = table["height"]
    let bridge = CvBridge()
    var failures: list[str] = []
    var checked = 0
    for entry in table["cases"] {
        let src: str = entry["src"]
        let dst: str = entry["dst"]
        let msg = _golden_message(src, entry["input"], w, h)
        if entry.has("error") {
            try {
                bridge.imgmsg_to_cv2(msg, dst)
                failures.push(f"{src}->{dst}: expected error {entry["error"]}")
            } catch err: CvBridgeError {
                if err.message != entry["error"] {
                    failures.push(f"{src}->{dst}: error '{err.message}'")
                }
            }
            continue
        }
        let mat = bridge.imgmsg_to_cv2(msg, dst)
        let shape: list[any] = entry["shape"]
        if [mat.rows, mat.cols, mat.channels()] != shape.map(|v| int(v)) {
            failures.push(f"{src}->{dst}: shape {[mat.rows, mat.cols, mat.channels()]} vs {shape}")
            continue
        }
        let got = mat.to_list()
        let want: list[any] = entry["output"]
        var bad = -1
        for i in 0..want.len() {
            let d = got[i] - float(want[i])
            let tolerance = if want[i] is float { 1e-6 * max(1.0, float(want[i])) } else { 0.0 }
            if d > tolerance or d < -tolerance {
                bad = i
                break
            }
        }
        if bad >= 0 { failures.push(f"{src}->{dst}: [{bad}] {got[bad]} vs {want[bad]}") }
        checked += 1
    }
    assert_eq(failures.slice(0, min(12, failures.len())), [])
    assert_true(checked > 200)
}
