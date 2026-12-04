#: ROS 2's intra_process_demo image pipeline with a rendered camera instead of a webcam:
#: `camera_node` renders a small scene through a `std.render` `CameraSensor` and publishes bgr8
#: frames, `watermark_node` writes the process id and message identity on each frame and passes the
#: same message on, and `image_view_node` (headless) counts frames and can save them as PNG
#: (`JAIROS_IMAGE_VIEW_DIR`). The all-in-one and two-view executables put the nodes in one process.
import jairos as ros
import std.os as os
from std.math import cos, sin
from std.linalg import vec3
from std.render import CameraSensor, Intrinsics, Material, Scene, box, encode_rgba, look_at, plane, sphere
from std.io import write_bytes
from jairos import Node, QoS
from jairos.component import register_component
from jairos.image.cv_bridge import CvBridge
from jairos.image.codecs import encode_png, decode_png
from jairos.msg.sensor_msgs import Image
import jaicv as cv

fn _ptr(msg: any) -> str { return f"0x{id(msg):x}" }

fn _draw(img: Image, text: str, height: int) -> Image {
    let bridge = CvBridge()
    let mat = bridge.imgmsg_to_cv2(img)
    cv.put_text(
        mat,
        text,
        cv.Point(10, height),
        cv.FONT_HERSHEY_SIMPLEX,
        0.5,
        cv.Scalar(0.0, 255.0, 0.0)
    )
    let out = bridge.cv2_to_imgmsg(mat, encoding: img.encoding)
    img.data = out.data
    return img
}

#: Renders a turning view of a floor with a few shapes and publishes it as bgr8 on `output`.
pub class CameraNode extends Node {
    pub var pub_: any
    pub var scene: Scene
    pub var camera: CameraSensor
    pub var width: int
    pub var height: int
    pub var watermark: bool
    pub var frame: int

    pub fn init(
        self,
        output: str = "image",
        node_name: str = "camera_node",
        watermark: bool = true,
        width: int = 640,
        height: int = 480
    ) {
        super.init(node_name)
        self.width = width
        self.height = height
        self.watermark = watermark
        self.frame = 0
        self.scene = Scene()
        self.scene.add_mesh(plane(20.0, 20.0), Material(base_color: [0.55, 0.55, 0.5, 1.0]))
        self.scene.add_mesh(
            box(1.0, 1.0, 1.0),
            Material(base_color: [0.8, 0.2, 0.2, 1.0]),
            pose: look_at(vec3(1.5, 0.0, 0.5), vec3(2.5, 0.0, 0.5))
        )
        self.scene.add_mesh(
            sphere(0.6),
            Material(base_color: [0.2, 0.4, 0.9, 1.0]),
            pose: look_at(vec3(-1.0, 1.2, 0.6), vec3(0.0, 1.2, 0.6))
        )
        self.scene.add_mesh(
            box(0.5, 2.0, 0.3),
            Material(base_color: [0.9, 0.8, 0.2, 1.0]),
            pose: look_at(vec3(0.0, -1.5, 0.15), vec3(1.0, -1.5, 0.15))
        )
        let f = float(width) * 0.8
        self.camera = CameraSensor(
            Intrinsics(
                width,
                height,
                f,
                f,
                float(width - 1) / 2.0,
                float(height - 1) / 2.0
            ),
            samples: 1
        )
        self.pub_ = self.publisher(Image, output, qos: QoS.sensor_data())
        self.create_wall_timer(ros.ms(33), self.on_timer)
    }

    #: Render and publish one frame.
    pub fn on_timer(self) -> void {
        let a = float(self.frame) * 0.03
        self.frame += 1
        self.camera.render(
            self.scene,
            look_at(vec3(6.0 * cos(a), 6.0 * sin(a), 2.5), vec3(0.0, 0.0, 0.5))
        )
        let rgb = decode_png(encode_rgba(self.camera.rgb(), self.width, self.height))
        let bridge = CvBridge()
        let bgr = bridge.cv2_to_imgmsg(
            bridge.imgmsg_to_cv2(rgb, desired_encoding: "bgr8"),
            encoding: "bgr8"
        )
        let msg = Image(
            height: self.height,
            width: self.width,
            encoding: "bgr8",
            step: self.width * 3,
            data: bgr.data
        )
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera_frame"
        if self.watermark { _draw(msg, f"pid: {os.pid()}, ptr: {_ptr(msg)}", 20) }
        self.pub_.publish(msg)
    }
}

#: Writes "pid: <pid>, ptr: <message> <text>" on each image and republishes the same message.
pub class WatermarkNode extends Node {
    pub var pub_: any
    pub var text: str

    pub fn init(
        self,
        input: str = "image",
        output: str = "watermarked_image",
        text: str = "Hello world!",
        node_name: str = "watermark_node"
    ) {
        super.init(node_name)
        self.text = text
        self.pub_ = self.publisher(Image, output, qos: QoS.sensor_data())
        self.subscribe(Image, input, self.on_image, qos: QoS.sensor_data())
    }

    #: Watermark and pass on.
    pub fn on_image(self, msg: Image) -> void {
        self.pub_.publish(_draw(msg, f"pid: {os.pid()}, ptr: {_ptr(msg)} {self.text}", 40))
    }
}

#: Headless image view: watermarks like the ROS node, counts frames, and with
#: `JAIROS_IMAGE_VIEW_DIR` set writes `<node>_<n>.png` once a second.
pub class ImageViewNode extends Node {
    pub var frames: int
    pub var watermark: bool
    pub var dir: str?

    pub fn init(
        self,
        input: str = "watermarked_image",
        node_name: str = "image_view_node",
        watermark: bool = true
    ) {
        super.init(node_name)
        self.frames = 0
        self.watermark = watermark
        self.dir = os.env("JAIROS_IMAGE_VIEW_DIR")
        self.subscribe(Image, input, self.on_image, qos: QoS.sensor_data())
    }

    #: One frame.
    pub fn on_image(self, msg: Image) -> void {
        self.frames += 1
        let d = self.dir
        if d == null or self.frames % 30 != 1 { return }
        var shown = Image(
            height: msg.height,
            width: msg.width,
            encoding: msg.encoding,
            step: msg.step,
            data: msg.data
        )
        if self.watermark { shown = _draw(shown, f"pid: {os.pid()}, ptr: {_ptr(msg)}", 60) }
        let path = f"{d}/{self.get_name()}_{self.frames}.png"
        write_bytes(path, encode_png(shown))
    }
}

#: `image_pipeline_all_in_one`: camera -> watermark -> view in one process.
pub class ImagePipelineAllInOne extends CameraNode {
    pub var rest: list[Node]

    pub fn init(self) {
        super.init("image")
        self.rest = [
            WatermarkNode("image", "watermarked_image", "Hello world!"),
            ImageViewNode("watermarked_image", "image_pipeline_all_in_one"),
        ]
    }

    #: The other nodes spin in the same executor.
    pub fn spin_driver(self, executor: any) -> bool {
        for n in self.rest { executor.add_node(n) }
        return false
    }
}

#: `image_pipeline_with_two_image_view`: one camera, one watermark, two views.
pub class ImagePipelineTwoViews extends CameraNode {
    pub var rest: list[Node]

    pub fn init(self) {
        super.init("image")
        self.rest = [
            WatermarkNode("image", "watermarked_image", "Hello world!"),
            ImageViewNode("watermarked_image", "image_pipeline_with_two_image_view"),
            ImageViewNode("watermarked_image", "image_pipeline_with_two_image_view2"),
        ]
    }

    #: The other nodes spin in the same executor.
    pub fn spin_driver(self, executor: any) -> bool {
        for n in self.rest { executor.add_node(n) }
        return false
    }
}

register_component("intra_process_demo::CameraNode", CameraNode)
register_component("intra_process_demo::WatermarkNode", WatermarkNode)
register_component("intra_process_demo::ImageViewNode", ImageViewNode)
register_component("intra_process_demo::ImagePipelineAllInOne", ImagePipelineAllInOne)
register_component("intra_process_demo::ImagePipelineTwoViews", ImagePipelineTwoViews)
