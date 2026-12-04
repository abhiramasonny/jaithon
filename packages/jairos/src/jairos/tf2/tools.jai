#: The tf2 command line tools of ROS 2 Jazzy, as components: `tf2_ros static_transform_publisher`,
#: `tf2_ros tf2_echo` and `tf2_tools view_frames`, with the same arguments and output.
import jairos as ros
import std.os as os
from std.io import stdout, write_file
from std.random import int_range
from std.math import atan2, asin, cos
from jairos import Node
from jairos.component import register_component
from jairos.msg.geometry_msgs import TransformStamped
from .buffer import BufferCore
from .ros import TransformListener, StaticTransformBroadcaster
from .math import quaternion_from_euler
from .errors import TransformException

let _ALNUM = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

fn _random_suffix() -> str {
    var s = ""
    for _ in range(16) { s += _ALNUM[int_range(0, _ALNUM.len() - 1)] }
    return s
}

let _STATIC_USAGE = "usage: static_transform_publisher [--x X] [--y Y] [--z Z] [--qx QX] [--qy QY] [--qz QZ] [--qw QW] [--roll ROLL] [--pitch PITCH] [--yaw YAW] --frame-id FRAME_ID --child-frame-id CHILD_FRAME_ID\n\nA command line utility for manually sending a static transform.\n\nIf no translation or orientation is provided, the identity transform will be published.\n\nThe translation offsets are in meters.\n\nThe rotation may be provided with roll, pitch, yaw euler angles in radians, or as a quaternion.\n\nrequired arguments:\n  --frame-id FRAME_ID parent frame\n  --child-frame-id CHILD_FRAME_ID child frame id\n\noptional arguments:\n  --x X                 x component of translation\n  --y Y                 y component of translation\n  --z Z                 z component of translation\n  --qx QX               x component of quaternion rotation\n  --qy QY               y component of quaternion rotation\n  --qz QZ               z component of quaternion rotation\n  --qw QW               w component of quaternion rotation\n  --roll ROLL           roll component Euler rotation\n  --pitch PITCH         pitch component Euler rotation\n  --yaw YAW             yaw component Euler rotation"

let _FLOAT_FLAGS: list[str] = [
    "--x",
    "--y",
    "--z",
    "--qx",
    "--qy",
    "--qz",
    "--qw",
    "--roll",
    "--pitch",
    "--yaw",
]

#: The parsed command line of `static_transform_publisher`.
pub class StaticArgs {
    pub var values: dict[str, float]
    pub var frame_id: str
    pub var child_frame_id: str
    pub var help: bool
    pub var error: str
    pub var old_style: bool

    pub fn init(self, args: list[str]) {
        self.values = {"x": 0.0, "y": 0.0, "z": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}
        self.frame_id = ""
        self.child_frame_id = ""
        self.help = false
        self.old_style = false
        self.error = self.parse(args)
    }

    fn number(self, name: str, text: str) -> str {
        let v = text.to_float()
        if v == null { return f"Failed to parse {name} argument as float" }
        self.values[name] = v
        return ""
    }

    fn parse(self, args: list[str]) -> str {
        var saw_frame = false
        var saw_quat = false
        var saw_rpy = false
        var saw_trans = false
        var rpy = [0.0, 0.0, 0.0]
        var loose: list[str] = []
        var i = 0
        while i < args.len() {
            let a = args[i]
            if a == "--help" or a == "-h" {
                self.help = true
            } elif _FLOAT_FLAGS.contains(a) or a == "--frame-id" or a == "--child-frame-id" {
                if i == args.len() - 1 { return f"Not enough arguments for {a}" }
                i += 1
                let v = args[i]
                if a == "--frame-id" {
                    self.frame_id = v
                    saw_frame = true
                } elif a == "--child-frame-id" {
                    self.child_frame_id = v
                    saw_frame = true
                } else {
                    let f = v.to_float()
                    if f == null { return f"Failed to parse {a} argument as float" }
                    let key = a.slice(2, a.len())
                    if key == "roll" {
                        rpy[0] = f
                        saw_rpy = true
                    } elif key == "pitch" {
                        rpy[1] = f
                        saw_rpy = true
                    } elif key == "yaw" {
                        rpy[2] = f
                        saw_rpy = true
                    } else {
                        self.values[key] = f
                        if key.starts_with("q") { saw_quat = true } else { saw_trans = true }
                    }
                }
            } else {
                loose.push(a)
            }
            i += 1
        }
        if self.help { return "" }
        if saw_rpy and saw_quat { return "Cannot specify both quaternion and Euler rotations" }
        if saw_rpy { self.set_rpy(rpy[0], rpy[1], rpy[2]) }
        if loose.len() == 8 or loose.len() == 9 {
            self.old_style = true
            if saw_frame or saw_trans or saw_quat {
                return "Cannot specify both new-style (flags) and old-style (arguments)"
            }
            for (k, idx) in [("x", 0), ("y", 1), ("z", 2)] {
                let r = self.number(k, loose[idx])
                if r != "" { return r }
            }
            if loose.len() == 8 {
                for (k, idx) in [("yaw", 3), ("pitch", 4), ("roll", 5)] {
                    let r = self.number(k, loose[idx])
                    if r != "" { return r }
                }
                self.set_rpy(self.values["roll"], self.values["pitch"], self.values["yaw"])
                self.frame_id = loose[6]
                self.child_frame_id = loose[7]
            } else {
                for (k, idx) in [("qx", 3), ("qy", 4), ("qz", 5), ("qw", 6)] {
                    let r = self.number(k, loose[idx])
                    if r != "" { return r }
                }
                self.frame_id = loose[7]
                self.child_frame_id = loose[8]
            }
        } elif loose.len() != 0 {
            return "Extra unparsed arguments on command-line"
        }
        if self.frame_id == "" { return "Frame id must not be empty" }
        if self.child_frame_id == "" { return "Child frame id must not be empty" }
        return ""
    }

    fn set_rpy(self, roll: float, pitch: float, yaw: float) -> void {
        let q = quaternion_from_euler(roll, pitch, yaw)
        self.values["qx"] = q[0]
        self.values["qy"] = q[1]
        self.values["qz"] = q[2]
        self.values["qw"] = q[3]
    }
}

#: `static_transform_publisher`: publishes one static transform until stopped.
pub class StaticTransformPublisher extends Node {
    pub var broadcaster: StaticTransformBroadcaster?

    pub fn init(self) {
        let a = StaticArgs(ros.default_context().args.unparsed)
        if a.old_style {
            ros.get_logger("").warn(
                "Old-style arguments are deprecated; see --help for new-style arguments"
            )
        }
        super.init(f"static_transform_publisher_{_random_suffix()}")
        self.broadcaster = null
        if a.error != "" or a.help {
            if a.error != "" {
                ros.get_logger("").error(f"error parsing command line arguments: {a.error}")
            }
            print(_STATIC_USAGE)
            stdout.flush()
            self.context.shutdown("static_transform_publisher: bad arguments")
            return
        }
        let v = a.values
        let t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = a.frame_id
        t.child_frame_id = a.child_frame_id
        t.transform.translation.x = v["x"]
        t.transform.translation.y = v["y"]
        t.transform.translation.z = v["z"]
        t.transform.rotation.x = v["qx"]
        t.transform.rotation.y = v["qy"]
        t.transform.rotation.z = v["qz"]
        t.transform.rotation.w = v["qw"]
        let b = StaticTransformBroadcaster(self)
        b.send_transform(t)
        self.broadcaster = b
        self.get_logger().info(
            f"Spinning until stopped - publishing transform\ntranslation: ('{v["x"]:.6f}', '{v["y"]:.6f}', '{v["z"]:.6f}')\nrotation: ('{v["qx"]:.6f}', '{v["qy"]:.6f}', '{v["qz"]:.6f}', '{v["qw"]:.6f}')\nfrom '{a.frame_id}' to '{a.child_frame_id}'"
        )
    }
}

#: tf2's `Matrix3x3` of a quaternion `[x, y, z, w]`, row major.
pub fn rotation_matrix(q: list[float]) -> list[list[float]] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3])
    let d = x * x + y * y + z * z + w * w
    let s = 2.0 / d
    let (xs, ys, zs) = (x * s, y * s, z * s)
    let (wx, wy, wz) = (w * xs, w * ys, w * zs)
    let (xx, xy, xz) = (x * xs, x * ys, x * zs)
    let (yy, yz, zz) = (y * ys, y * zs, z * zs)
    return [
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ]
}

#: tf2's `Matrix3x3::getEulerYPR`: `[roll, pitch, yaw]`.
pub fn euler_ypr(m: list[list[float]]) -> list[float] {
    if abs(m[2][0]) >= 1.0 {
        let delta = atan2(m[2][1], m[2][2])
        if m[2][0] < 0.0 { return [delta, 3.141592653589793 / 2.0, 0.0] }
        return [delta, -3.141592653589793 / 2.0, 0.0]
    }
    let pitch = -asin(m[2][0])
    let c = cos(pitch)
    return [atan2(m[2][1] / c, m[2][2] / c), pitch, atan2(m[1][0] / c, m[0][0] / c)]
}

fn _fixed(v: float, p: int) -> str { return v.__format__(f".{p}f") }

fn _cell(v: float, p: int) -> str { return v.__format__(f"6.{p}f") }

#: `tf2_echo source_frame target_frame [-r rate] [-t time] [-p precision]`: prints the transform
#: from target_frame into source_frame at the echo rate.
pub class Tf2Echo extends Node {
    pub var buffer: BufferCore
    pub var listener: TransformListener
    pub var source: str
    pub var target: str
    pub var precision: int
    pub var fixed_ns: int
    pub var ready: bool
    pub var last_wait_ns: int

    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        super.init("tf2_echo")
        self.buffer = BufferCore()
        self.listener = TransformListener(self.buffer, self)
        self.source = if args.len() > 0 { args[0] } else { "" }
        self.target = if args.len() > 1 { args[1] } else { "" }
        var rate = 1.0
        self.precision = 3
        self.fixed_ns = 0
        var i = 2
        while i + 1 < args.len() {
            if args[i] == "-r" { rate = args[i + 1].to_float() ?? 1.0 }
            if args[i] == "-p" { self.precision = args[i + 1].to_int() ?? 3 }
            if args[i] == "-t" { self.fixed_ns = int((args[i + 1].to_float() ?? 0.0) * 1e9) }
            i += 2
        }
        if args.len() < 2 {
            print(
                "Usage: tf2_echo source_frame target_frame [options]\n\nThis will echo the transform from the coordinate frame of the source_frame\nto the coordinate frame of the target_frame. \nNote: This is the transform to get data from target_frame into the source_frame.\n\nOptions:\n  -r <rate>       Echo rate in Hz (default: 1.0)\n  -t <time>       Fixed time to do the lookup (in seconds)\n  -p <precision>  Output precision (default: 3)\n"
            )
            stdout.flush()
            self.context.shutdown("tf2_echo: missing frames")
            return
        }
        self.ready = false
        self.last_wait_ns = -1
        self.tick()
        self.create_wall_timer(ros.sec(1.0 / rate), self.tick)
    }

    #: Wait for the first transform, then print one per tick.
    pub fn tick(self) -> void {
        if not self.ready {
            let (ok, why) = self.buffer.can_transform_reason(
                self.source,
                self.target,
                self.fixed_ns
            )
            if not ok {
                let now = self.get_clock().now().nanoseconds
                if self.last_wait_ns < 0 or now - self.last_wait_ns >= 1_000_000_000 {
                    self.last_wait_ns = now
                    self.get_logger().info(
                        f"Waiting for transform {self.source} ->  {self.target}: {why}"
                    )
                }
                return
            }
            self.ready = true
        }
        let p = self.precision
        try {
            let t = self.buffer.lookup_transform(self.source, self.target, self.fixed_ns)
            let tr = t.transform.translation
            let r = t.transform.rotation
            let m = rotation_matrix([r.x, r.y, r.z, r.w])
            let e = euler_ypr(m)
            let deg = 180.0 / 3.141592653589793
            let xyz = [tr.x, tr.y, tr.z]
            var out = f"At time {t.header.stamp.sec}.{t.header.stamp.nanosec}\n"
            out += f"- Translation: [{_fixed(tr.x, p)}, {_fixed(tr.y, p)}, {_fixed(tr.z, p)}]\n"
            out += f"- Rotation: in Quaternion (xyzw) [{_fixed(r.x, p)}, {_fixed(r.y, p)}, {_fixed(r.z, p)}, {_fixed(r.w, p)}]\n"
            out += f"- Rotation: in RPY (radian) [{_fixed(e[0], p)}, {_fixed(e[1], p)}, {_fixed(e[2], p)}]\n"
            out += f"- Rotation: in RPY (degree) [{_fixed(e[0] * deg, p)}, {_fixed(e[1] * deg, p)}, {_fixed(e[2] * deg, p)}]\n"
            out += "- Matrix:\n"
            for row in 0..3 {
                for col in 0..3 { out += " " + _cell(m[row][col], p) }
                out += " " + _cell(xyz[row], p) + "\n"
            }
            for _ in 0..3 { out += " " + _cell(0.0, p) }
            out += " " + _cell(1.0, p) + "\n"
            stdout.write(out)
        } catch ex: TransformException {
            let now = self.get_clock().now().nanoseconds
            stdout.write(
                f"Failure at {now / 1e9}\nException thrown:{ex.message}\nThe current list of frames is:\n{self.buffer.all_frames_as_string()}\n"
            )
        }
        stdout.flush()
    }
}

fn _py_repr(text: str) -> str {
    let quote = if text.contains("'") and not text.contains("\"") { "\"" } else { "'" }
    var body = text.replace("\\", "\\\\").replace("\n", "\\n")
    if quote == "'" { body = body.replace("'", "\\'") }
    return quote + body + quote
}

fn _yaml_scalar(text: str) -> str {
    let t = text.strip()
    if t.starts_with("'") and t.ends_with("'") { return t.slice(1, t.len() - 1) }
    return t
}

#: `view_frames [-t wait] [-o name]`: listens to tf, logs the frame graph and writes it as
#: Graphviz (`.gv`) and PDF through `dot`.
pub class ViewFrames extends Node {
    pub var buffer: BufferCore
    pub var listener: TransformListener
    pub var output: str?

    pub fn init(self) {
        let args = ros.default_context().args.unparsed
        super.init("view_frames")
        self.buffer = BufferCore()
        self.listener = TransformListener(self.buffer, self)
        var wait = 5.0
        self.output = null
        var i = 0
        while i + 1 < args.len() {
            if args[i] == "-t" or args[i] == "--wait-time" { wait = args[i + 1].to_float() ?? 5.0 }
            if args[i] == "-o" or args[i] == "--output" { self.output = args[i + 1] }
            i += 2
        }
        self.get_logger().info(f"Listening to tf data for {wait} seconds...")
        self.create_wall_timer(ros.sec(wait), self.finish)
    }

    #: Render the graph and shut down.
    pub fn finish(self) -> void {
        self.get_logger().info("Generating graph...")
        let yaml = self.buffer.all_frames_as_yaml()
        self.get_logger().info(
            "Result:tf2_msgs.srv.FrameGraph_Response(frame_yaml=" + _py_repr(yaml) + ")"
        )
        let stamp = __prim__.time_wall() / 1e9
        let name = self.output ?? "frames_" + _strftime(stamp)
        let gv = f"{name}.gv"
        let pdf = f"{name}.pdf"
        self.get_logger().info(f"Exporting graph in {pdf} file...")
        write_file(gv, self.dot(yaml, stamp))
        let dot = os.which("dot")
        if dot != null { os.run([dot, "-Tpdf", gv, "-o", pdf]) }
        self.context.shutdown("view_frames is done")
    }

    #: The Graphviz text view_frames writes.
    pub fn dot(self, yaml: str, stamp: float) -> str {
        var frames: list[(str, dict[str, str])] = []
        for line in yaml.split("\n") {
            if line == "" { continue }
            if not line.starts_with(" ") {
                frames.push((line.slice(0, line.find(":")), {}))
            } else {
                let at = line.find(":")
                frames[frames.len() - 1][1][line.slice(0, at).strip()] = _yaml_scalar(
                    line.slice(
                        at + 1,
                        line.len()
                    )
                )
            }
        }
        if frames.len() == 0 { return "digraph G { \"No tf data received\" }" }
        var names: list[str] = frames.map(|f| f[0])
        var root = ""
        var out = "digraph G {\n"
        for (child, d) in frames {
            out += f"\"{d["parent"]}\" -> \"{child}\"[label=\" Broadcaster: {d["broadcaster"]}\\nAverage rate: {d["rate"]}\\nBuffer length: {d["buffer_length"]}\\nMost recent transform: {d["most_recent_transform"]}\\nOldest transform: {d["oldest_transform"]}\\n\"];\n"
            if not names.contains(d["parent"]) { root = d["parent"] }
        }
        out += "edge [style=invis];\n"
        out += " subgraph cluster_legend { style=bold; color=black; label =\"view_frames Result\";\n"
        out += f"\"Recorded at time: {stamp}\"[ shape=plaintext ] ;\n"
        out += f"}}->\"{root}\";\n}}"
        return out
    }
}

fn _strftime(stamp: float) -> str {
    let r = os.run(["/bin/date", "-r", str(int(stamp)), "+%Y-%m-%d_%H.%M.%S"])
    return r.stdout.strip()
}

register_component("tf2_ros::StaticTransformPublisher", StaticTransformPublisher)
register_component("tf2_ros::Tf2Echo", Tf2Echo)
register_component("tf2_tools::ViewFrames", ViewFrames)
