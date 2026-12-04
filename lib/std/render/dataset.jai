#: Synthetic data from `BatchCamera` renders: 2D labels from instance masks, COCO run-length masks, oriented
#: 3D boxes, and `DatasetWriter`, which saves frames and labels in COCO JSON and KITTI layouts.
from std.io import Path, write_file
from std.json import stringify
from std.linalg import quat, transform, vec3
from std.render.camera import Intrinsics
from std.render.image import encode_rgba, save_png
from std.render.scene import Mesh
from std.render.sensors import BatchCamera
import std.math as math

#: One instance visible in one world's image: `box` is `[x0, y0, x1, y1]` in pixels with `x1`, `y1`
#: exclusive, and `area` counts its pixels.
pub class Label2D {
    pub let instance: int
    pub let cls: int
    pub let box: list[int]
    pub let area: int

    #: A label.
    pub fn init(self, instance: int, cls: int, box: list[int], area: int) {
        self.instance = instance
        self.cls = cls
        self.box = box
        self.area = area
    }
}

#: The instances visible in world `world` of the last render of `cams` (made with `segmentation`; with
#: `semantic` too, labels carry their class), in order of first appearance.
pub fn labels_2d(cams: BatchCamera, world: int) -> list[Label2D] {
    let k = cams.intrinsics
    let cls = if cams.has("semantic") { cams.classes().raw() } else { null }
    let flat = __prim__.render_labels(cams.instances().raw(), cls, k.width, k.height, world)
    var out: list[Label2D] = []
    var i = 0
    while i + 6 < flat.len() {
        out.push(
            Label2D(
                flat[i],
                flat[i + 1],
                [flat[i + 2], flat[i + 3], flat[i + 4] + 1, flat[i + 5] + 1],
                flat[i + 6]
            )
        )
        i += 7
    }
    return out
}

#: The COCO uncompressed run-length mask of `instance` in world `world`: column-major runs starting with
#: background, as `{"counts": [...], "size": [height, width]}`.
pub fn coco_rle(cams: BatchCamera, world: int, instance: int) -> dict[str, any] {
    let k = cams.intrinsics
    return {
        "counts": __prim__.render_rle(cams.instances().raw(), k.width, k.height, world, instance),
        "size": [k.height, k.width],
    }
}

#: An object's oriented 3D box: `pose` (box frame to world) puts its center, and `size` is its extent along
#: the box frame's x (length), y (width) and z (height) axes.
pub class Object3D {
    pub let instance: int
    pub let cls: int
    pub let name: str
    pub let pose: transform
    pub let size: vec3

    #: An object.
    pub fn init(self, instance: int, cls: int, name: str, pose: transform, size: vec3) {
        self.instance = instance
        self.cls = cls
        self.name = name
        self.pose = pose
        self.size = size
    }

    #: The box around `mesh` placed at `pose` (mesh frame to world, unscaled).
    pub static fn of_mesh(
        mesh: Mesh,
        pose: transform,
        instance: int,
        cls: int,
        name: str
    ) -> Object3D {
        let b = mesh.bounds()
        let c = vec3((b[0] + b[3]) * 0.5, (b[1] + b[4]) * 0.5, (b[2] + b[5]) * 0.5)
        return Object3D(
            instance,
            cls,
            name,
            pose.mul(transform(quat(), c)),
            vec3(b[3] - b[0], b[4] - b[1], b[5] - b[2])
        )
    }

    #: The eight corners in world coordinates.
    pub fn corners(self) -> list[vec3] {
        var out: list[vec3] = []
        for i in 0..8 {
            let s = vec3(if i & 1 == 0 {
                -0.5
            } else {
                0.5
            }, if i & 2 == 0 {
                -0.5
            } else {
                0.5
            }, if i & 4 == 0 {
                -0.5
            } else {
                0.5
            })
            out.push(self.pose.apply(vec3(s.x * self.size.x, s.y * self.size.y, s.z * self.size.z)))
        }
        return out
    }
}

fn _optical(camera: transform, p: vec3) -> vec3 {
    let b = camera.inverse().apply(p)
    return vec3(-b.y, -b.z, b.x)
}

fn _fmt(x: float) -> str { return f"{x:.2f}" }

#: Saves frames of `BatchCamera` worlds with their labels. `categories` names the semantic classes
#: (class id to name; ids start at 1, 0 is background). With "coco" in `formats`, frames go to
#: `root/images` (plus `depth`, `instances`, `normals` for the outputs the cameras make) and `close()`
#: writes `root/annotations.json`. With "kitti", frames go to `root/kitti/{image_2, label_2, calib}` plus
#: `depth_2` (uint16 PNG of meters x 256, 0 for nothing) and `flow` (KITTI's 16-bit encoding of the cameras' backward flow, previous
#: frame to this one) when present. Id images (`instances`, `semantic`) hold each 32-bit id in RGBA, red lowest.
pub class DatasetWriter {
    pub let root: str
    pub let categories: dict[int, str]
    pub let formats: list[str]
    pub var frames: int
    var _images: list[any]
    var _annotations: list[any]

    #: A writer into `root`, created if missing.
    pub fn init(
        self,
        root: str,
        categories: dict[int, str],
        formats: list[str] = ["coco", "kitti"]
    ) {
        self.root = root
        self.categories = categories
        self.formats = formats
        self.frames = 0
        self._images = []
        self._annotations = []
        for f in formats {
            if f != "coco" and f != "kitti" { throw ValueError(f"unknown dataset format {f}") }
        }
        let dirs = if "kitti" in formats {
            ["images", "kitti/image_2", "kitti/label_2", "kitti/calib"]
        } else {
            ["images"]
        }
        for d in dirs { Path(f"{root}/{d}").mkdir(parents: true, exist_ok: true) }
    }

    fn _dir(self, d: str) -> str {
        Path(f"{self.root}/{d}").mkdir(parents: true, exist_ok: true)
        return f"{self.root}/{d}"
    }

    #: Save world `world` of the last render of `cams` as the next frame, labeling every visible instance and
    #: giving 3D boxes to those in `objects` (KITTI). The camera pose comes from that render. Returns the
    #: frame number.
    pub fn write(self, cams: BatchCamera, world: int, objects: list[Object3D] = []) -> int {
        let k = cams.intrinsics_of(world)
        let w = k.width
        let h = k.height
        let n = w * h
        let id = self.frames
        let name = f"{id:06d}"
        let png = encode_rgba(cams.rgb(), w, h, offset: world * n)
        let labels = labels_2d(cams, world)
        let depth = if cams.has("depth") { cams.depth().raw() } else { null }
        if "coco" in self.formats {
            save_png(f"{self.root}/images/{name}.png", png)
            if depth is not null {
                save_png(
                    f"{self._dir("depth")}/{name}.png",
                    __prim__.render_png(depth, w, h, 4, 0.0, 256.0, world * n)
                )
            }
            save_png(
                f"{self._dir("instances")}/{name}.png",
                encode_rgba(cams.instances(), w, h, alpha: true, offset: world * n)
            )
            if cams.has("semantic") {
                save_png(
                    f"{self._dir("semantic")}/{name}.png",
                    encode_rgba(cams.classes(), w, h, alpha: true, offset: world * n)
                )
            }
            if cams.has("normals") {
                save_png(
                    f"{self._dir("normals")}/{name}.png",
                    encode_rgba(cams.normals(), w, h, offset: world * n)
                )
            }
            self._images.push(
                {"id": id, "file_name": f"images/{name}.png", "width": w, "height": h}
            )
            for l in labels {
                if l.cls <= 0 { continue }
                self._annotations.push(
                    {
                        "id": self._annotations.len() + 1,
                        "image_id": id,
                        "category_id": l.cls,
                        "instance_id": l.instance,
                        "bbox": [l.box[0], l.box[1], l.box[2] - l.box[0], l.box[3] - l.box[1]],
                        "area": l.area,
                        "iscrowd": 0,
                        "segmentation": coco_rle(cams, world, l.instance),
                    }
                )
            }
        }
        if "kitti" in self.formats {
            save_png(f"{self.root}/kitti/image_2/{name}.png", png)
            if depth is not null {
                save_png(
                    f"{self._dir("kitti/depth_2")}/{name}.png",
                    __prim__.render_png(depth, w, h, 4, 0.0, 256.0, world * n)
                )
            }
            if cams.has("flow") {
                let fl = cams.flow().raw()
                save_png(
                    f"{self._dir("kitti/flow")}/{name}.png",
                    __prim__.render_png(fl, w, h, 5, 0.0, 0.0, world * n)
                )
            }
            let p = f"{_fmt(k.fx)} 0.00 {_fmt(k.cx)} 0.00 0.00 {_fmt(k.fy)} {_fmt(k.cy)} 0.00 0.00 0.00 1.00 0.00"
            var calib = ""
            for c in ["P0", "P1", "P2", "P3"] { calib += f"{c}: {p}\n" }
            calib += "R0_rect: 1 0 0 0 1 0 0 0 1\nTr_velo_to_cam: 1 0 0 0 0 1 0 0 0 0 1 0\nTr_imu_to_velo: 1 0 0 0 0 1 0 0 0 0 1 0\n"
            write_file(f"{self.root}/kitti/calib/{name}.txt", calib)
            write_file(
                f"{self.root}/kitti/label_2/{name}.txt",
                self._kitti(cams, world, k, labels, objects)
            )
        }
        self.frames += 1
        return id
    }

    fn _kitti(
        self,
        cams: BatchCamera,
        world: int,
        k: Intrinsics,
        labels: list[Label2D],
        objects: list[Object3D]
    ) -> str {
        let cam = cams.camera_pose(world)
        var text = ""
        for l in labels {
            if l.cls <= 0 { continue }
            var obj: Object3D? = null
            for o in objects {
                if o.instance == l.instance and o.cls == l.cls { obj = o }
            }
            let bb = f"{l.box[0]:.2f} {l.box[1]:.2f} {float(l.box[2] - 1):.2f} {float(l.box[3] - 1):.2f}"
            let o = obj
            if o is null {
                let kind = self.categories.get(l.cls) ?? "DontCare"
                text += f"{kind} -1 -1 -10 {bb} -1 -1 -1 -1000 -1000 -1000 -10\n"
                continue
            }
            var x0 = 1.0e9
            var y0 = 1.0e9
            var x1 = -1.0e9
            var y1 = -1.0e9
            var behind = false
            for c in o.corners() {
                let q = _optical(cam, c)
                if q.z <= 0.01 {
                    behind = true
                    continue
                }
                let u = k.fx * q.x / q.z + k.cx
                let v = k.fy * q.y / q.z + k.cy
                x0 = min(x0, u)
                y0 = min(y0, v)
                x1 = max(x1, u)
                y1 = max(y1, v)
            }
            let full = max((x1 - x0) * (y1 - y0), 1.0)
            let cw = max(0.0, min(x1, float(k.width)) - max(x0, 0.0))
            let ch = max(0.0, min(y1, float(k.height)) - max(y0, 0.0))
            let truncated = if behind { 1.0 } else { max(0.0, min(1.0, 1.0 - cw * ch / full)) }
            let seen = float(l.area) / max(cw * ch, 1.0)
            let occluded = if seen >= 0.6 { 0 } elif seen >= 0.3 { 1 } else { 2 }
            let up = o.pose.q.rotate(vec3(0.0, 0.0, 1.0))
            let bottom = _optical(cam, o.pose.p - up * (o.size.z * 0.5))
            let head = _optical(cam, o.pose.p + o.pose.q.rotate(vec3(1.0, 0.0, 0.0))) -
                _optical(cam, o.pose.p)
            let ry = -math.atan2(head.z, head.x)
            var alpha = ry - math.atan2(bottom.x, bottom.z)
            while alpha > math.PI { alpha -= 2.0 * math.PI }
            while alpha < -math.PI { alpha += 2.0 * math.PI }
            let dims = f"{o.size.z:.2f} {o.size.y:.2f} {o.size.x:.2f}"
            let loc = f"{bottom.x:.2f} {bottom.y:.2f} {bottom.z:.2f}"
            text += f"{o.name} {truncated:.2f} {occluded} {alpha:.2f} {bb} {dims} {loc} {ry:.2f}\n"
        }
        return text
    }

    #: Write the COCO annotation file for the frames so far.
    pub fn close(self) -> void {
        if "coco" not in self.formats { return }
        var cats: list[any] = []
        for (id, name) in self.categories.items() { cats.push({"id": id, "name": name}) }
        let doc = {"images": self._images, "annotations": self._annotations, "categories": cats}
        write_file(f"{self.root}/annotations.json", stringify(doc))
    }
}
