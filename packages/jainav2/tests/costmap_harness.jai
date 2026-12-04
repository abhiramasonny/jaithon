#: Runs the costmap oracle scenarios (tests/golden/costmap/scenarios) on jainav2's Costmap2DROS the way
#: tools/oracle/costmap/harness.cpp runs them on Nav2, and compares every dump with the recorded one.
from std.io import read_file, read_bytes
from std.json import parse
from std.math import sin, cos, INF, NAN
from jairos import Context
from jairos.yaml import parse_yaml
from jairos.msg.sensor_msgs import LaserScan, Range
from jairos.msg.geometry_msgs import TransformStamped
from jainav2.costmap.costmap_2d_ros import Costmap2DROS
from jainav2.costmap.static_layer import StaticLayer
from jainav2.costmap.obstacle_layer import ObstacleLayer
from jainav2.costmap.layers import CostmapLayer
from jainav2.costmap.observation import Cloud
from jainav2.map_server.map_io import load_map_from_yaml

pub let GOLDEN: str = "packages/jainav2/tests/golden/costmap"

fn _f32(x: any) -> float {
    if x is str {
        if x == "inf" { return INF }
        if x == "nan" { return NAN }
        return __prim__.f32_round(x.to_float() ?? 0.0)
    }
    return __prim__.f32_round(float(x))
}

fn _num(x: any) -> float { return if x is str { x.to_float() ?? 0.0 } else { float(x) } }

fn _tf(f: dict[str, any]) -> TransformStamped {
    let t = TransformStamped()
    t.header.frame_id = f["parent"]
    t.child_frame_id = f["child"]
    t.transform.translation.x = _num(f.get("x", 0.0))
    t.transform.translation.y = _num(f.get("y", 0.0))
    t.transform.translation.z = _num(f.get("z", 0.0))
    let half = _num(f.get("yaw", 0.0)) * 0.5
    t.transform.rotation.z = sin(half)
    t.transform.rotation.w = cos(half)
    return t
}

#: A zlib-compressed golden file as text.
pub fn read_golden(path: str) -> str {
    let raw: bytes = __prim__.inflate(read_bytes(path), 1 << 30)
    return raw.decode()
}

fn _path(p: str) -> str {
    return if p.starts_with("/w/") { "packages/jainav2/" + p[3:] } else { p }
}

#: Decode "v*n,v*n," into a list of n-repeated values.
pub fn rle_decode(s: str) -> list[int] {
    var out: list[int] = []
    for part in s.split(",") {
        if part == "" { continue }
        let kv = part.split("*")
        let v = kv[0].to_int() ?? 0
        let n = kv[1].to_int() ?? 0
        for _i in 0..n { out.push(v) }
    }
    return out
}

#: A mismatch summary of `ours` against the encoded golden `rle`: "" when equal.
pub fn compare_grid(what: str, ours: list[int], rle: str, size_x: int) -> str {
    let want = rle_decode(rle)
    if want.len() != ours.len() { return f"{what}: size {ours.len()} vs golden {want.len()}" }
    var bad = 0
    var first = -1
    for i in 0..want.len() {
        if want[i] != ours[i] {
            bad += 1
            if first < 0 { first = i }
        }
    }
    if bad == 0 { return "" }
    return f"{what}: {bad} cells differ, first at ({first % size_x}, {first // size_x}): ours {ours[first]} nav2 {want[first]}"
}

#: Run scenario `name`; returns the list of mismatch messages (empty when every dump matches Nav2).
pub fn run_scenario(name: str) -> list[str] {
    let sc: dict[str, any] = parse_yaml(read_file(f"{GOLDEN}/scenarios/{name}.yaml"))
    var golden: list[dict[str, any]] = []
    for line in read_golden(f"{GOLDEN}/{name}.jsonl.z").split("\n") {
        if line.strip() != "" { golden.push(parse(line)) }
    }
    let ctx = Context(args: [])
    let params: dict[str, any] = sc["params"]
    let cm = Costmap2DROS("costmap", "/", context: ctx, parameter_overrides: params)
    cm.configure()
    let lc = cm.get_layered_costmap()
    for f in sc["frames"] { cm.tf_buffer.set_transform(_tf(f), "harness", true) }
    for f in lc.filters { f.activate() }
    var problems: list[str] = []
    var dump = 0
    for (step, s) in sc["steps"].enumerate() {
        let op: str = s["op"]
        if op == "map" {
            let (_st, g) = load_map_from_yaml(_path(s["yaml"]))
            let grid = g ?? (throw ValueError("map"))
            grid.header.frame_id = s.get("frame", "map")
            for layer in lc.plugins {
                if layer is StaticLayer and (not s.has("layer") or s["layer"] == layer.get_name()) {
                    layer.incoming_map(grid)
                }
            }
        } elif op == "tf" {
            cm.tf_buffer.set_transform(_tf(s), "harness", true)
        } elif op == "scan" {
            let m = LaserScan()
            m.header.frame_id = s["frame"]
            let stamp = _num(s.get("stamp", 0.0))
            m.header.stamp.sec = int(stamp)
            m.angle_min = _f32(s["angle_min"])
            m.angle_max = _f32(s["angle_max"])
            m.angle_increment = _f32(s["angle_increment"])
            m.range_min = _f32(s["range_min"])
            m.range_max = _f32(s["range_max"])
            m.ranges = s["ranges"].map(|r| _f32(r))
            let src: int = s.get("source", 0)
            for layer in lc.plugins {
                if layer.get_name() == s["layer"] {
                    let buf = layer.observation_buffers[src]
                    if s.get("inf_is_valid", false) {
                        layer.laser_scan_valid_inf_callback(m, buf)
                    } else {
                        layer.laser_scan_callback(m, buf)
                    }
                }
            }
        } elif op == "cloud" {
            let pts: list[any] = s["points"]
            let c = Cloud(s["frame"], 0)
            var k = 0
            while k + 2 < pts.len() {
                c.push(_f32(pts[k]), _f32(pts[k + 1]), _f32(pts[k + 2]))
                k += 3
            }
            let src: int = s.get("source", 0)
            for layer in lc.plugins {
                if layer.get_name() == s["layer"] {
                    layer.point_cloud2_callback(c.to_msg(), layer.observation_buffers[src])
                }
            }
        } elif op == "range" {
            let r = Range()
            r.header.frame_id = s["frame"]
            r.field_of_view = _f32(s["fov"])
            r.min_range = _f32(s["min_range"])
            r.max_range = _f32(s["max_range"])
            let rv = s["range"]
            r.range = if rv == "-inf" { -INF } else { _f32(rv) }
            for layer in lc.plugins {
                if layer.get_name() == s["layer"] { layer.buffer_incoming_range_msg(r) }
            }
        } elif op == "mask" {
            let (_st, g) = load_map_from_yaml(_path(s["yaml"]))
            let grid = g ?? (throw ValueError("mask"))
            grid.header.frame_id = s.get("frame", "map")
            for f in lc.filters {
                if f.get_name() == s["layer"] { f.mask_callback(grid) }
            }
        } elif op == "update" {
            lc.update_map(_num(s["x"]), _num(s["y"]), _num(s["yaw"]))
        } elif op == "reset" {
            cm.reset_layers()
        } elif op == "dump" {
            let g = golden[dump]
            dump += 1
            let c = lc.get_costmap()
            let size: list[int] = g["size"]
            if c.size_x != size[0] or c.size_y != size[1] {
                problems.push(f"{name} step {step}: size {c.size_x}x{c.size_y} vs {size}")
                continue
            }
            let origin: list[float] = g["origin"]
            if c.origin_x != origin[0] or c.origin_y != origin[1] {
                problems.push(
                    f"{name} step {step}: origin ({c.origin_x}, {c.origin_y}) vs {origin}"
                )
            }
            let (x0, xn, y0, yn) = lc.get_bounds()
            let b: list[int] = g["bounds"]
            if [x0, xn, y0, yn] != b {
                problems.push(f"{name} step {step}: bounds {[x0, xn, y0, yn]} vs {b}")
            }
            let layers: dict[str, str] = g["layers"]
            for layer in lc.plugins {
                if layer is CostmapLayer and layers.has(layer.get_name()) {
                    let m = compare_grid(
                        f"{name} step {step} {layer.get_name()}",
                        layer.grid.costmap,
                        layers[layer.get_name()],
                        layer.grid.size_x
                    )
                    if m != "" { problems.push(m) }
                }
            }
            let m = compare_grid(f"{name} step {step} master", c.costmap, g["master"], c.size_x)
            if m != "" { problems.push(m) }
        }
    }
    cm.destroy_node()
    ctx.shutdown()
    return problems
}
