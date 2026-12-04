#: nav2_map_server map_io: map YAML and image loading into OccupancyGrid, and saving grids as image plus YAML.
#: Pixel arithmetic follows map_io.cpp (Eigen float math) and GraphicsMagick Q16 gray conversion bit for bit.
from std.io import Path, read_file, write_file
from std.os import env
from std.math import sin, cos, atan2, asin, floor
from jairos.yaml import parse_yaml
from jairos.log import get_logger
from jairos.time import Clock, ClockType
from jairos.msg.nav_msgs import OccupancyGrid
from jairos.msg.geometry_msgs import Quaternion
from .image import RasterImage, read_image, write_image

pub enum MapMode { Trinary, Scale, Raw }

pub let LOAD_MAP_SUCCESS: int = 0
pub let MAP_DOES_NOT_EXIST: int = 1
pub let INVALID_MAP_METADATA: int = 2
pub let INVALID_MAP_DATA: int = 3

pub let OCC_GRID_UNKNOWN: int = -1
pub let OCC_GRID_FREE: int = 0
pub let OCC_GRID_OCCUPIED: int = 100

pub class MapIoError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: "trinary", "scale" or "raw" for `mode`.
pub fn map_mode_to_string(mode: MapMode) -> str {
    return match mode {
        MapMode.Trinary => "trinary",
        MapMode.Scale => "scale",
        MapMode.Raw => "raw",
    }
}

#: The mode named `s`; anything else raises like Nav2's `map_mode_from_string`.
pub fn map_mode_from_string(s: str) -> MapMode {
    if s == "trinary" { return MapMode.Trinary }
    if s == "scale" { return MapMode.Scale }
    if s == "raw" { return MapMode.Raw }
    throw MapIoError(f"map_mode_from_string: Invalid mode string {s}")
}

#: What a map YAML file says.
pub class LoadParameters {
    pub var image_file_name: str
    pub var resolution: float
    pub var origin: list[float]
    pub var free_thresh: float
    pub var occupied_thresh: float
    pub var mode: MapMode
    pub var negate: int

    pub fn init(self) {
        self.image_file_name = ""
        self.resolution = 0.0
        self.origin = [0.0, 0.0, 0.0]
        self.free_thresh = 0.0
        self.occupied_thresh = 0.0
        self.mode = MapMode.Trinary
        self.negate = 0
    }
}

#: What `save_map_to_file` is asked to do; zero thresholds and an empty name or format take Nav2's defaults.
pub class SaveParameters {
    pub var map_file_name: str
    pub var image_format: str
    pub var free_thresh: float
    pub var occupied_thresh: float
    pub var mode: MapMode

    pub fn init(
        self,
        map_file_name: str = "",
        image_format: str = "",
        free_thresh: float = 0.0,
        occupied_thresh: float = 0.0,
        mode: MapMode = MapMode.Trinary
    ) {
        self.map_file_name = map_file_name
        self.image_format = image_format
        self.free_thresh = free_thresh
        self.occupied_thresh = occupied_thresh
        self.mode = mode
    }
}

fn _f32(x: float) -> float { return __prim__.f32_round(x) }

fn _number(doc: dict[str, any], key: str) -> float {
    if not doc.has(key) {
        throw MapIoError(f"Failed to parse YAML tag '{key}' for reason: key not found")
    }
    let v = doc[key]
    if v is int { return float(v) }
    if v is float { return v }
    if v is str {
        let parsed = v.to_float()
        if parsed is not null { return parsed ?? 0.0 }
    }
    throw MapIoError(f"Failed to parse YAML tag '{key}' for reason: bad conversion")
}

#: `~/` at the start of `name` expanded with `home`, as map_io does (only when HOME is set).
pub fn expand_user_home_dir_if_needed(name: str, home: str) -> str {
    if name.len() < 2 or not name.starts_with("~/") { return name }
    if home == "" { return name }
    return home + name[1:]
}

#: Parse a map YAML file.
pub fn load_map_yaml(yaml_filename: str) -> LoadParameters {
    let path = expand_user_home_dir_if_needed(yaml_filename, env("HOME") ?? "")
    let doc: dict[str, any] = parse_yaml(read_file(path), path)
    let p = LoadParameters()
    if not doc.has("image") {
        throw MapIoError("Failed to parse YAML tag 'image' for reason: key not found")
    }
    var image: str = f"{doc["image"] ?? ""}"
    if image == "" { throw MapIoError("The image tag was empty.") }
    if not image.starts_with("/") {
        let cut = path.rfind("/") ?? -1
        let dir = if cut < 0 { "." } elif cut == 0 { "/" } else { path[:cut] }
        image = dir + "/" + image
    }
    p.image_file_name = image
    p.resolution = _number(doc, "resolution")
    let origin: list[any] = doc.get("origin", null) ?? (throw MapIoError("Failed to parse YAML tag 'origin'"))
    if origin.len() != 3 {
        throw MapIoError(f"value of the 'origin' tag should have 3 elements, not {origin.len()}")
    }
    p.origin = origin.map(|v| float(v))
    p.free_thresh = _number(doc, "free_thresh")
    p.occupied_thresh = _number(doc, "occupied_thresh")
    p.mode = if doc.has("mode") { map_mode_from_string(f"{doc["mode"]}") } else { MapMode.Trinary }
    let neg = doc.get("negate", null)
    p.negate = if neg is bool {
        if neg {
            1
        } else {
            0
        }
    } elif neg is int {
        neg
    } else {
        throw MapIoError("Failed to parse YAML tag 'negate' for reason: bad conversion")
    }
    let log = get_logger("map_io")
    log.info(f"resolution: {p.resolution}")
    log.info(f"origin[0]: {p.origin[0]}")
    log.info(f"origin[1]: {p.origin[1]}")
    log.info(f"origin[2]: {p.origin[2]}")
    log.info(f"free_thresh: {p.free_thresh}")
    log.info(f"occupied_thresh: {p.occupied_thresh}")
    log.info(f"mode: {map_mode_to_string(p.mode)}")
    log.info(f"negate: {p.negate}")
    return p
}

#: GraphicsMagick (Q8, as Ubuntu ships it) `type(GrayscaleType)` of one RGB pixel: truncated Rec.601 luma.
pub fn gm_gray(r: int, g: int, b: int) -> int {
    return int(0.299 * float(r) + 0.587 * float(g) + 0.114 * float(b))
}

#: The image's gray channel as GraphicsMagick exports it ("I", CharPixel).
pub fn gray_channel(img: RasterImage) -> list[int] {
    let n = img.width * img.height
    var out: list[int] = __prim__.list_filled(n, 0)
    let c = img.channels
    if c <= 2 {
        for i in 0..n { out[i] = img.pixels[i * c] }
    } else {
        for i in 0..n {
            out[i] = gm_gray(img.pixels[i * c], img.pixels[i * c + 1], img.pixels[i * c + 2])
        }
    }
    return out
}

@compile
fn _classify(
    gray: list[int],
    alpha: list[int],
    out: list[int],
    w: int,
    h: int,
    mode: int,
    negate: int,
    free_t: float,
    occ_t: float,
    span: float,
    use_alpha: int
) -> void {
    for y in 0..h {
        let fy: int = h - 1 - y
        for x in 0..w {
            let i: int = y * w + x
            var v: int = 0
            if mode == 2 {
                v = gray[i]
                if v > 127 { v = v - 256 }
                if v < 0 or v > 100 { v = -1 }
            } else {
                var n: float = __prim__.f32_round(float(gray[i]) / 255.0)
                if negate == 0 { n = __prim__.f32_round(1.0 - n) }
                v = -1
                if n >= occ_t { v = 100 }
                if n <= free_t { v = 0 }
                if mode == 1 and n > free_t and n < occ_t {
                    let s: float = __prim__.f32_round(
                        __prim__.f32_round(__prim__.f32_round(n - free_t) / span) *
                            100.0
                    )
                    var r: float = s + 0.5
                    if s < 0.0 { r = s - 0.5 }
                    v = int(r)
                    if v > 127 or v < -128 { v = (v + 128 & 255) - 128 }
                }
                if use_alpha == 1 and alpha[i] < 255 { v = -1 }
            }
            out[fy * w + x] = v
        }
    }
}

#: The orientation of a yaw about +Z, as `orientationAroundZAxis` builds it.
pub fn orientation_around_z(yaw: float) -> Quaternion {
    let half = yaw * 0.5
    return Quaternion(x: 0.0, y: 0.0, z: sin(half), w: cos(half))
}

#: Load the image named by `p` into an OccupancyGrid.
pub fn load_map_from_file(p: LoadParameters) -> OccupancyGrid {
    get_logger("map_io").info(f"Loading image_file: {p.image_file_name}")
    let img = read_image(p.image_file_name)
    let msg = OccupancyGrid()
    msg.info.width = img.width
    msg.info.height = img.height
    msg.info.resolution = _f32(p.resolution)
    msg.info.origin.position.x = p.origin[0]
    msg.info.origin.position.y = p.origin[1]
    msg.info.origin.position.z = 0.0
    msg.info.origin.orientation = orientation_around_z(p.origin[2])
    let n = img.width * img.height
    let gray = gray_channel(img)
    let use_alpha = img.has_alpha() and p.mode != MapMode.Raw
    var alpha: list[int] = __prim__.list_filled(if use_alpha { n } else { 1 }, 255)
    if use_alpha {
        for i in 0..n { alpha[i] = img.pixels[i * img.channels + img.channels - 1] }
    }
    var data: list[int] = __prim__.list_filled(n, 0)
    let mode = match p.mode {
        MapMode.Trinary => 0,
        MapMode.Scale => 1,
        MapMode.Raw => 2,
    }
    let free_t = _f32(p.free_thresh)
    let occ_t = _f32(p.occupied_thresh)
    let span = _f32(p.occupied_thresh - p.free_thresh)
    _classify(gray, alpha, data, img.width, img.height, mode, p.negate, free_t, occ_t, span, if use_alpha {
        1
    } else {
        0
    })
    msg.data = data
    let now = Clock(ClockType.SYSTEM_TIME).now().to_msg()
    msg.info.map_load_time = now
    msg.header.frame_id = "map"
    msg.header.stamp = now
    get_logger("map_io").info(
        f"Read map {p.image_file_name}: {img.width} X {img.height} map @ {msg.info.resolution} m/cell"
    )
    return msg
}

#: Load the map described by `yaml_file`: (status, grid). Status is one of the LOAD_MAP_* / *_MAP_* codes.
pub fn load_map_from_yaml(yaml_file: str) -> (int, OccupancyGrid?) {
    let log = get_logger("map_io")
    if yaml_file == "" {
        log.error("YAML file name is empty, can't load!")
        return (MAP_DOES_NOT_EXIST, null)
    }
    log.info(f"Loading yaml file: {yaml_file}")
    var p = LoadParameters()
    try {
        p = load_map_yaml(yaml_file)
    } catch e: Error {
        log.error(f"Failed processing YAML file {yaml_file} for reason: {e.message}")
        return (INVALID_MAP_METADATA, null)
    }
    try {
        return (LOAD_MAP_SUCCESS, load_map_from_file(p))
    } catch e: Error {
        log.error(f"Failed to load image file {p.image_file_name} for reason: {e.message}")
        return (INVALID_MAP_DATA, null)
    }
}

#: Validate and complete `p` as Nav2's `checkSaveParameters` does (defaults, threshold checks, format).
pub fn check_save_parameters(p: SaveParameters) -> void {
    let log = get_logger("map_io")
    if p.map_file_name == "" {
        p.map_file_name = f"map_{int(Clock(ClockType.SYSTEM_TIME).now().seconds())}"
        log.warn(f"Map file unspecified. Map will be saved to {p.map_file_name} file")
    }
    if p.occupied_thresh == 0.0 {
        p.occupied_thresh = 0.65
        log.warn(
            f"Occupied threshold unspecified. Setting it to default value: {p.occupied_thresh}"
        )
    }
    if p.free_thresh == 0.0 {
        p.free_thresh = 0.25
        log.warn(f"Free threshold unspecified. Setting it to default value: {p.free_thresh}")
    }
    if 1.0 < p.occupied_thresh {
        log.error("Threshold_occupied must be 1.0 or less")
        throw MapIoError("Incorrect thresholds")
    }
    if p.free_thresh < 0.0 {
        log.error("Free threshold must be 0.0 or greater")
        throw MapIoError("Incorrect thresholds")
    }
    if p.occupied_thresh <= p.free_thresh {
        log.error("Threshold_free must be smaller than threshold_occupied")
        throw MapIoError("Incorrect thresholds")
    }
    if p.image_format == "" {
        p.image_format = if p.mode == MapMode.Scale { "png" } else { "pgm" }
        log.warn(f"Image format unspecified. Setting it to: {p.image_format}")
    }
    p.image_format = p.image_format.lower()
    if not ["bmp", "pgm", "png"].contains(p.image_format) {
        log.warn(
            f"Requested image format '{p.image_format}' is not one of the recommended formats: 'bmp', 'pgm', 'png'"
        )
        log.warn(f"Format '{p.image_format}' is not writable. Using 'png' instead")
        p.image_format = "png"
    }
    if p.mode == MapMode.Scale and p.image_format == "pgm" {
        log.warn(
            f"Map mode 'scale' requires transparency, but format '{p.image_format}' does not support it. Consider switching image format to 'png'."
        )
    }
}

fn _rint(x: float) -> int {
    let f = floor(x)
    let d = x - f
    if d > 0.5 { return int(f) + 1 }
    if d < 0.5 { return int(f) }
    return if int(f) % 2 == 0 { int(f) } else { int(f) + 1 }
}

#: GraphicsMagick's ColorGray(v) as a Q8 quantum.
fn _gray8(v: float) -> int { return int(v * 255.0) }

#: Yaw of `q` as tf2's Matrix3x3::getEulerYPR computes it.
pub fn yaw_of(q: Quaternion) -> float {
    let d = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
    let s = 2.0 / d
    let xs = q.x * s
    let ys = q.y * s
    let zs = q.z * s
    let wz = q.w * zs
    let xy = q.x * ys
    let xx = q.x * xs
    let yy = q.y * ys
    let zz = q.z * zs
    let xz = q.x * zs
    let wy = q.w * ys
    let m20 = xz - wy
    let m10 = xy + wz
    let m00 = 1.0 - (yy + zz)
    if m20 >= 1.0 or m20 <= -1.0 {
        return 0.0
    }
    return atan2(m10, m00)
}

fn _fixed3(x: float) -> str { return f"{x:.3f}" }

fn _g7(x: float) -> str { return f"{x:.7g}" }

#: Write `map` as `<map_file_name>.<format>` plus `<map_file_name>.yaml`, like `tryWriteMapToFile`.
pub fn try_write_map_to_file(map: OccupancyGrid, p: SaveParameters) -> void {
    let log = get_logger("map_io")
    let w = map.info.width
    let h = map.info.height
    log.info(f"Received a {w} X {h} map @ {map.info.resolution} m/pix")
    let image_file = p.map_file_name + "." + p.image_format
    let scale = p.mode == MapMode.Scale
    let ch = if scale { 4 } else { 1 }
    var px: list[int] = __prim__.list_filled(w * h * ch, 0)
    let free_i = _rint(p.free_thresh * 100.0)
    let occ_i = _rint(p.occupied_thresh * 100.0)
    for y in 0..h {
        for x in 0..w {
            let cell = map.data[w * (h - y - 1) + x]
            let o = (y * w + x) * ch
            if p.mode == MapMode.Trinary {
                px[o] = if cell < 0 or 100 < cell {
                    205
                } elif cell <= free_i {
                    254
                } elif occ_i <= cell {
                    0
                } else {
                    205
                }
            } elif scale {
                if cell < 0 or 100 < cell {
                    let g = _gray8(0.5)
                    px[o] = g
                    px[o + 1] = g
                    px[o + 2] = g
                    px[o + 3] = 0
                } else {
                    let g = _gray8((100.0 - float(cell)) / 100.0)
                    px[o] = g
                    px[o + 1] = g
                    px[o + 2] = g
                    px[o + 3] = 255
                }
            } else {
                px[o] = if cell < 0 or 100 < cell { 255 } else { int(float(cell) / 255.0 * 255.0) }
            }
        }
    }
    log.info(f"Writing map occupancy data to {image_file}")
    write_image(image_file, RasterImage(w, h, ch, px), p.image_format)
    let yaml_file = p.map_file_name + ".yaml"
    let cut = image_file.rfind("/") ?? -1
    let image_name = image_file[cut + 1:]
    let yaw = yaw_of(map.info.origin.orientation)
    var lines = [
        f"image: {image_name}",
        f"mode: {map_mode_to_string(p.mode)}",
        f"resolution: {_fixed3(map.info.resolution)}",
        f"origin: [{_fixed3(map.info.origin.position.x)}, {_fixed3(map.info.origin.position.y)}, {_g7(yaw)}]",
        "negate: 0",
    ]
    if p.mode == MapMode.Trinary {
        lines.push("occupied_thresh: 0.65")
        lines.push("free_thresh: 0.196")
    } else {
        lines.push(f"occupied_thresh: {_fixed3(p.occupied_thresh)}")
        lines.push(f"free_thresh: {_fixed3(p.free_thresh)}")
    }
    log.info(f"Writing map metadata to {yaml_file}")
    write_file(yaml_file, "\n".join(lines))
    log.info("Map saved")
}

#: Save `map` with `p` (a copy is completed with defaults); false and an error log on failure.
pub fn save_map_to_file(map: OccupancyGrid, p: SaveParameters) -> bool {
    let local = SaveParameters(
        p.map_file_name,
        p.image_format,
        p.free_thresh,
        p.occupied_thresh,
        p.mode
    )
    try {
        check_save_parameters(local)
        try_write_map_to_file(map, local)
    } catch e: Error {
        get_logger("map_io").error(f"Failed to write map for reason: {e.message}")
        return false
    }
    return true
}
