#: image_transport: one publish serves raw `<base>`, JPEG/PNG `<base>/compressed` and `<base>/zstd` (encoded only
#: while subscribed); subscribers for each transport; camera publishers and subscribers pairing Image and CameraInfo.
from ..node import Node
from ..qos import QoS
from ..msg.sensor_msgs import Image, CompressedImage, CameraInfo
from ..message_filters import Subscriber as FilterSubscriber, PassThrough, TimeSynchronizer
from .codecs import encode_png, decode_png, encode_jpeg, decode_jpeg, encode_zstd, CodecError, encode_compressed_depth, decode_compressed_depth

#: The transports this build provides, as `image_transport/<name>` (`list_transports`).
pub fn list_transports() -> list[str] {
    return [
        "image_transport/raw",
        "image_transport/compressed",
        "image_transport/zstd",
        "image_transport/compressedDepth",
    ]
}

#: The CameraInfo topic that goes with image topic `base` (`/cam/image_raw` -> `/cam/camera_info`).
pub fn camera_info_topic(base: str) -> str {
    let cut = base.rfind("/")
    if cut < 0 { return "camera_info" }
    return base.slice(0, cut + 1) + "camera_info"
}

fn _param_prefix(node: Node, base: str) -> str {
    var t = node.resolve_topic_name(base)
    while t.starts_with("/") { t = t.slice(1, t.len()) }
    return t.replace("/", ".")
}

#: Encode `img` for the compressed transport: `format` is `jpeg` or `png`.
pub fn compress(
    img: Image,
    format: str = "jpeg",
    jpeg_quality: int = 95,
    png_level: int = 3
) -> CompressedImage {
    let out = CompressedImage()
    out.header = img.header
    let enc = img.encoding.lower()
    let colour = not (enc == "mono8" or enc == "mono16" or enc == "8uc1" or enc == "16uc1")
    if format == "png" {
        out.data = encode_png(img, png_level)
        let depth = if enc.ends_with("16") { "16" } else { "8" }
        let alpha = enc.starts_with("rgba") or enc.starts_with("bgra") or enc == "8uc4"
        let target = if colour {
            (if alpha {
                "bgra"
            } else {
                "bgr"
            }) + depth
        } else {
            "mono" + depth
        }
        out.format = img.encoding + "; png compressed " + target
    } elif format == "jpeg" {
        out.data = encode_jpeg(img, jpeg_quality)
        out.format = img.encoding + "; jpeg compressed " + (if colour { "bgr8" } else { "mono8" })
    } else {
        throw CodecError(f"unknown compressed format '{format}'; use jpeg or png")
    }
    return out
}

#: Decode a compressed transport message back into an Image in its original encoding.
pub fn decompress(msg: CompressedImage) -> Image {
    let parts = msg.format.split(";")
    let original = if parts.len() > 1 { parts[0].strip() } else { "" }
    let d = msg.data
    let is_png = d.len() > 4 and d[0] == 137 and d[1] == 80
    var img = if is_png { decode_png(d, original) } else { decode_jpeg(d, original) }
    img.header = msg.header
    return img
}

#: Undo the zstd transport.
pub fn unzstd(msg: CompressedImage) -> Image {
    let parts = msg.format.split(";")
    let fields = parts[0].strip().split(" ")
    let img = Image()
    img.header = msg.header
    img.encoding = fields[0]
    img.width = fields[1].to_int() ?? 0
    img.height = fields[2].to_int() ?? 0
    img.step = fields[3].to_int() ?? 0
    img.data = __prim__.bytes_unzstd(msg.data)
    return img
}

#: image_transport's Publisher: `publish(image)` sends the raw image on `base_topic` and, only while they
#: have subscribers, a compressed one on `<base>/compressed` (parameters `<base>.compressed.format`,
#: `.jpeg_quality`, `.png_level`) and a zstd one on `<base>/zstd` (`<base>.zstd.level`).
pub class ImagePublisher {
    pub var node: Node
    pub var base: str
    pub var raw: any
    pub var compressed: any
    pub var zstd: any
    pub var depth: any
    pub var prefix: str

    pub fn init(self, node: Node, base_topic: str, qos: any = null) {
        self.node = node
        self.base = base_topic
        let q = qos ?? QoS(10)
        self.raw = node.publisher(Image, base_topic, qos: q)
        self.compressed = node.publisher(CompressedImage, base_topic + "/compressed", qos: q)
        self.zstd = node.publisher(CompressedImage, base_topic + "/zstd", qos: q)
        self.depth = node.publisher(CompressedImage, base_topic + "/compressedDepth", qos: q)
        self.prefix = _param_prefix(node, base_topic)
        self.param(".compressed.format", "jpeg")
        self.param(".compressed.jpeg_quality", 95)
        self.param(".compressed.png_level", 3)
        self.param(".zstd.level", 3)
        self.param(".compressedDepth.depth_max", 10.0)
        self.param(".compressedDepth.depth_quantization", 100.0)
        self.param(".compressedDepth.png_level", 9)
        self.param(".compressedDepth.format", "png")
    }

    fn param(self, suffix: str, default: any) -> any {
        return self.node.param(self.prefix + suffix, default)
    }

    #: The topic of the raw transport.
    pub fn get_topic(self) -> str { return self.raw.get_topic_name() }

    #: Subscribers over all transports.
    pub fn get_num_subscribers(self) -> int {
        return self.raw.get_subscription_count() +
            self.compressed.get_subscription_count() +
            self.zstd.get_subscription_count() +
            self.depth.get_subscription_count()
    }

    #: Publish `img` on every transport that has subscribers.
    pub fn publish(self, img: Image) -> void {
        self.raw.publish(img)
        if self.compressed.get_subscription_count() > 0 {
            self.compressed.publish(
                compress(
                    img,
                    self.param(".compressed.format", "jpeg"),
                    self.param(".compressed.jpeg_quality", 95),
                    self.param(".compressed.png_level", 3)
                )
            )
        }
        if self.zstd.get_subscription_count() > 0 {
            let m = CompressedImage()
            m.header = img.header
            m.format = f"{img.encoding} {img.width} {img.height} {img.step}; zstd compressed"
            m.data = encode_zstd(img, self.param(".zstd.level", 3))
            self.zstd.publish(m)
        }
        let enc = img.encoding.upper()
        if self.depth.get_subscription_count() > 0 and
            (enc == "32FC1" or enc == "16UC1" or enc == "MONO16") {
            let (data, format) = encode_compressed_depth(
                img,
                self.param(".compressedDepth.depth_max", 10.0),
                self.param(".compressedDepth.depth_quantization", 100.0),
                self.param(".compressedDepth.png_level", 9),
                self.param(".compressedDepth.format", "png")
            )
            let m = CompressedImage()
            m.header = img.header
            m.format = format
            m.data = data
            self.depth.publish(m)
        }
    }
}

#: image_transport's Subscriber: `callback(image)` gets Images through `transport` (`raw`, `compressed`
#: or `zstd`), decoded.
pub class ImageSubscriber {
    pub var node: Node
    pub var callback: any
    pub var transport: str
    pub var sub: any

    pub fn init(
        self,
        node: Node,
        base_topic: str,
        callback: any,
        transport: str = "raw",
        qos: any = null
    ) {
        self.node = node
        self.callback = callback
        self.transport = transport
        let q = qos ?? QoS(10)
        if transport == "raw" {
            self.sub = node.subscribe(Image, base_topic, callback, qos: q)
        } elif transport == "compressed" {
            self.sub = node.subscribe(
                CompressedImage,
                base_topic + "/compressed",
                self.on_compressed,
                qos: q
            )
        } elif transport == "zstd" {
            self.sub = node.subscribe(CompressedImage, base_topic + "/zstd", self.on_zstd, qos: q)
        } elif transport == "compressedDepth" {
            self.sub = node.subscribe(
                CompressedImage,
                base_topic + "/compressedDepth",
                self.on_depth,
                qos: q
            )
        } else {
            throw CodecError(
                f"unknown transport '{transport}'; available: raw, compressed, zstd, compressedDepth"
            )
        }
    }

    fn on_compressed(self, msg: CompressedImage) -> void { self.callback(decompress(msg)) }

    fn on_zstd(self, msg: CompressedImage) -> void { self.callback(unzstd(msg)) }

    fn on_depth(self, msg: CompressedImage) -> void {
        let parts = msg.format.split(";")
        let kind = if parts.len() > 1 and parts[1].contains("compressedDepth rvl") {
            "rvl"
        } else {
            "png"
        }
        self.callback(decode_compressed_depth(msg.data, parts[0].strip(), kind))
    }

    #: The transport in use.
    pub fn get_transport(self) -> str { return self.transport }

    #: The subscribed topic.
    pub fn get_topic(self) -> str { return self.sub.get_topic_name() }
}

#: Publishes an Image through `ImagePublisher` and its CameraInfo on the matching `camera_info` topic,
#: both with the image's header.
pub class CameraPublisher {
    pub var image: ImagePublisher
    pub var info: any

    pub fn init(self, node: Node, base_topic: str, qos: any = null) {
        self.image = ImagePublisher(node, base_topic, qos)
        self.info = node.publisher(CameraInfo, camera_info_topic(base_topic), qos: qos ?? QoS(10))
    }

    #: Publish both; `info.header` is set to `img.header`.
    pub fn publish(self, img: Image, info: CameraInfo) -> void {
        info.header = img.header
        self.image.publish(img)
        self.info.publish(info)
    }

    #: The CameraInfo topic.
    pub fn get_info_topic(self) -> str { return self.info.get_topic_name() }
}

#: Subscribes to an image topic through a transport and to its CameraInfo, and calls
#: `callback(image, info)` for each pair with the same stamp.
pub class CameraSubscriber {
    pub var images: PassThrough
    pub var info_in: FilterSubscriber
    pub var sync: TimeSynchronizer
    pub var image_sub: ImageSubscriber
    pub var callback: any

    pub fn init(
        self,
        node: Node,
        base_topic: str,
        callback: any,
        transport: str = "raw",
        qos: any = null,
        queue_size: int = 10
    ) {
        self.callback = callback
        self.info_in = FilterSubscriber(
            node,
            CameraInfo,
            camera_info_topic(base_topic),
            qos ?? QoS(10)
        )
        self.images = PassThrough()
        self.image_sub = ImageSubscriber(node, base_topic, self.images.add, transport, qos)
        self.sync = TimeSynchronizer([self.images, self.info_in], queue_size)
        self.sync.register_callback(callback)
    }
}
