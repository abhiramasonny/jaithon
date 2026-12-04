#: ROS 2's turtlesim, headless: the `turtlesim_node` simulation with the same topics, services,
#: action, parameters and logs, a 500x500 pen canvas behind `color_sensor`, and optional PNG frames
#: (`JAIROS_TURTLESIM_PNG=<path>` rewrites the image once a second). Also the `mimic` and
#: `draw_square` tutorials.
import jairos as ros
import std.os as os
from std.math import cos, sin, sqrt, floor, atan2
from std.io import read_bytes
from std.random import int_range
from jairos.image.codecs import decode_png
from jairos.launch.packages import package_index
from std.gpu.launch import CPU, U32, array
from std.render import encode_rgba, save_png
from jairos import Node, QoS, Reliability, Parameter, ParameterDescriptor, ActionServer
from jairos import GoalResponse, CancelResponse, ServerGoalHandle, ActionClient
from std.tty import isatty, with_cbreak, read_key
from std.io import stdout, stderr
from jairos.component import register_component
from jairos.msg.geometry_msgs import Twist
from jairos.msg.std_srvs import Empty
from jairos.msg.rcl_interfaces import ParameterEvent, IntegerRange
from jairos.msg.turtlesim import Pose, Color, Spawn, Kill, SetPen, TeleportAbsolute
from jairos.msg.turtlesim import TeleportRelative, RotateAbsolute

let PI: float = 3.14159265358979323846
let TWO_PI: float = 2.0 * PI
let SIZE: int = 500
let METER: float = 45.0
let CLEAR: int = 0x00FFFFFF
let DT: float = 0.016

fn f32(x: float) -> float { return __prim__.f32_round(x) }

fn normalize_angle(angle: float) -> float { return angle - TWO_PI * floor((angle + PI) / TWO_PI) }

#: turtlesim's topic QoS: keep last 7, reliable.
pub fn topic_qos() -> QoS { return QoS(7) }

fn _round(v: float) -> int { return int(floor(v + 0.5)) }

#: The 500x500 ARGB path image the pens draw on; transparent white when clear, as Qt's.
pub class Canvas {
    pub var pixels: list[int]

    pub fn init(self) {
        self.pixels = []
        self.clear()
    }

    #: Back to transparent white.
    pub fn clear(self) -> void { self.pixels = [CLEAR] * (SIZE * SIZE) }

    #: The pixel at `(x, y)`, or transparent white outside.
    pub fn pixel(self, x: int, y: int) -> int {
        if x < 0 or y < 0 or x >= SIZE or y >= SIZE { return CLEAR }
        return self.pixels[y * SIZE + x]
    }

    fn dot(self, x: int, y: int, width: int, argb: int) -> void {
        let lo = -(width // 2)
        for dy in lo..lo + width {
            for dx in lo..lo + width {
                let px = x + dx
                let py = y + dy
                if px >= 0 and py >= 0 and px < SIZE and py < SIZE {
                    self.pixels[py * SIZE + px] = argb
                }
            }
        }
    }

    #: An aliased line of `width` pixels between two points in pixel coordinates.
    pub fn line(
        self,
        x0f: float,
        y0f: float,
        x1f: float,
        y1f: float,
        width: int,
        argb: int
    ) -> void {
        var x0 = _round(x0f)
        var y0 = _round(y0f)
        let x1 = _round(x1f)
        let y1 = _round(y1f)
        let dx = abs(x1 - x0)
        let dy = -abs(y1 - y0)
        let sx = if x0 < x1 { 1 } else { -1 }
        let sy = if y0 < y1 { 1 } else { -1 }
        var err = dx + dy
        loop {
            self.dot(x0, y0, max(1, width), argb)
            if x0 == x1 and y0 == y1 { break }
            let e2 = 2 * err
            if e2 >= dy {
                err += dy
                x0 += sx
            }
            if e2 <= dx {
                err += dx
                y0 += sy
            }
        }
    }
}

#: One teleport request, applied on the next update.
pub class Teleport {
    pub let x: float
    pub let y: float
    pub let theta: float
    pub let linear: float
    pub let relative: bool

    pub fn init(self, x: float, y: float, theta: float, linear: float, relative: bool) {
        self.x = x
        self.y = y
        self.theta = theta
        self.linear = linear
        self.relative = relative
    }
}

#: One turtle: its pose in canvas coordinates (y down, meters), velocities, pen and endpoints.
pub class Turtle {
    pub let sim: any
    pub let name: str
    pub var x: float
    pub var y: float
    pub var orient: float
    pub var lin_x: float
    pub var lin_y: float
    pub var ang: float
    pub var pen_on: bool
    pub var pen_argb: int
    pub var pen_width: int
    pub var last_command_ns: int
    pub var teleports: list[Teleport]
    pub var goal: ServerGoalHandle?
    pub var goal_start: float
    pub var delta: float
    pub var entities: list[any]
    pub var pose_pub: any
    pub var color_pub: any
    pub var action: ActionServer?
    pub var image: int

    pub fn init(self, sim: any, name: str, x: float, y: float, orient: float) {
        self.sim = sim
        self.name = name
        self.x = x
        self.y = y
        self.orient = orient
        self.lin_x = 0.0
        self.lin_y = 0.0
        self.ang = 0.0
        self.pen_on = true
        self.pen_argb = 0xFF000000 | 0xB3 << 16 | 0xB8 << 8 | 0xFF
        self.pen_width = 3
        self.teleports = []
        self.goal = null
        self.goal_start = 0.0
        self.delta = 0.0
        let node: Node = sim
        let q = topic_qos()
        self.entities = []
        self.entities.push(node.subscribe(Twist, f"{name}/cmd_vel", self.on_cmd_vel, qos: q))
        self.pose_pub = node.publisher(Pose, f"{name}/pose", qos: q)
        self.color_pub = node.publisher(Color, f"{name}/color_sensor", qos: q)
        self.entities.push(node.service(SetPen, f"{name}/set_pen", self.on_set_pen))
        self.entities.push(
            node.service(TeleportRelative, f"{name}/teleport_relative", self.on_teleport_relative)
        )
        self.entities.push(
            node.service(TeleportAbsolute, f"{name}/teleport_absolute", self.on_teleport_absolute)
        )
        self.image = int_range(0, _IMAGE_NAMES.len() - 1)
        self.action = ActionServer(node, RotateAbsolute, f"{name}/rotate_absolute", fn(h: ServerGoalHandle) -> any {
            return null
        }, goal_callback: fn(g: any) -> GoalResponse {
            return GoalResponse.ACCEPT
        }, cancel_callback: fn(h: ServerGoalHandle) -> CancelResponse {
            return CancelResponse.ACCEPT
        }, handle_accepted_callback: self.on_goal)
        self.last_command_ns = node.get_clock().now().nanoseconds
    }

    #: A velocity command.
    pub fn on_cmd_vel(self, vel: Twist) -> void {
        let node: Node = self.sim
        self.last_command_ns = node.get_clock().now().nanoseconds
        self.lin_x = vel.linear.x
        if node.get_parameter("holonomic").value == true { self.lin_y = vel.linear.y }
        self.ang = vel.angular.z
        let g = self.goal
        if g != null {
            node.get_logger().warn("Velocity command received during rotation goal. Aborting goal")
            g.abort(RotateAbsolute.Result(delta: self.delta))
            self.goal = null
        }
    }

    #: `set_pen`.
    pub fn on_set_pen(self, req: any, resp: any) -> any {
        self.pen_on = req.off == 0
        if req.off != 0 { return resp }
        self.pen_argb = 0xFF000000 | req.r << 16 | req.g << 8 | req.b
        self.pen_width = if req.width != 0 { req.width } else { 1 }
        return resp
    }

    #: `teleport_relative`.
    pub fn on_teleport_relative(self, req: any, resp: any) -> any {
        self.teleports.push(Teleport(0.0, 0.0, req.angular, req.linear, true))
        return resp
    }

    #: `teleport_absolute`.
    pub fn on_teleport_absolute(self, req: any, resp: any) -> any {
        self.teleports.push(Teleport(req.x, req.y, req.theta, 0.0, false))
        return resp
    }

    #: A rotate_absolute goal was accepted; it runs from the updates.
    pub fn on_goal(self, h: ServerGoalHandle) -> void {
        let old = self.goal
        if old != null {
            self.sim.get_logger().warn(
                "Rotation goal received before a previous goal finished. Aborting previous goal"
            )
            old.abort(RotateAbsolute.Result(delta: self.delta))
        }
        h.execute(fn(g: ServerGoalHandle) -> any { return null })
        self.goal = h
        self.delta = 0.0
        self.goal_start = self.orient
    }

    fn draw(self, ox: float, oy: float) -> void {
        if self.pen_on {
            self.sim.canvas.line(
                self.x * METER,
                self.y * METER,
                ox * METER,
                oy * METER,
                self.pen_width,
                self.pen_argb
            )
        }
    }

    #: Advance by `dt`: teleports, the rotation goal, then velocity integration; publish pose and
    #: color.
    pub fn update(self, dt: float, width: float, height: float) -> void {
        let node: Node = self.sim
        for t in self.teleports {
            let ox = self.x
            let oy = self.y
            if t.relative {
                self.orient += t.theta
                self.x += cos(self.orient) * t.linear
                self.y += -sin(self.orient) * t.linear
            } else {
                self.x = t.x
                self.y = max(0.0, height - t.y)
                self.orient = t.theta
            }
            self.draw(ox, oy)
        }
        self.teleports = []
        let g = self.goal
        if g != null {
            if g.is_canceling() {
                node.get_logger().info("Rotation goal canceled")
                g.canceled(RotateAbsolute.Result(delta: self.delta))
                self.goal = null
                self.stop()
            } else {
                let theta = normalize_angle(g.request.theta)
                let remaining = normalize_angle(theta - f32(self.orient))
                self.delta = normalize_angle(f32(self.goal_start - self.orient))
                g.publish_feedback(RotateAbsolute.Feedback(remaining: remaining))
                if abs(normalize_angle(f32(self.orient) - theta)) < 0.02 {
                    node.get_logger().info("Rotation goal completed successfully")
                    g.succeed(RotateAbsolute.Result(delta: self.delta))
                    self.goal = null
                    self.stop()
                } else {
                    self.lin_x = 0.0
                    self.lin_y = 0.0
                    self.ang = if remaining < 0.0 { -1.0 } else { 1.0 }
                    self.last_command_ns = node.get_clock().now().nanoseconds
                }
            }
        }
        if node.get_clock().now().nanoseconds - self.last_command_ns > 1_000_000_000 { self.stop() }
        let ox = self.x
        let oy = self.y
        self.orient = normalize_angle(self.orient + self.ang * dt)
        self.x += cos(self.orient) * self.lin_x * dt - sin(self.orient) * self.lin_y * dt
        self.y -= cos(self.orient) * self.lin_y * dt + sin(self.orient) * self.lin_x * dt
        if self.x < 0.0 or self.x > width or self.y < 0.0 or self.y > height {
            node.get_logger().warn(
                f"Oh no! I hit the wall! (Clamping from [x={self.x:.6f}, y={self.y:.6f}])"
            )
        }
        self.x = min(max(self.x, 0.0), width)
        self.y = min(max(self.y, 0.0), height)
        self.pose_pub.publish(
            Pose(
                x: f32(self.x),
                y: f32(height - self.y),
                theta: f32(self.orient),
                linear_velocity: f32(sqrt(self.lin_x * self.lin_x + self.lin_y * self.lin_y)),
                angular_velocity: f32(self.ang)
            )
        )
        let px = self.sim.canvas.pixel(_round(self.x * METER), _round(self.y * METER))
        self.color_pub.publish(Color(r: px >> 16 & 255, g: px >> 8 & 255, b: px & 255))
        if self.x != ox or self.y != oy { self.draw(ox, oy) }
    }

    fn stop(self) -> void {
        self.lin_x = 0.0
        self.lin_y = 0.0
        self.ang = 0.0
    }

    #: Remove this turtle's topics, services and action.
    pub fn destroy(self) -> void {
        let node: Node = self.sim
        for e in self.entities { node.destroy_owned(e) }
        node.destroy_publisher(self.pose_pub)
        node.destroy_publisher(self.color_pub)
        let a = self.action
        if a != null { node.destroy_owned(a) }
    }
}

fn _channel(name: str, default: int, what: str) -> any {
    return [
        name,
        default,
        ParameterDescriptor(
            description: f"{what} channel of the background color",
            integer_range: [IntegerRange(0, 255, 1)]
        ),
    ]
}

let _IMAGE_NAMES: list[str] = [
    "ardent",
    "bouncy",
    "crystal",
    "dashing",
    "eloquent",
    "foxy",
    "galactic",
    "humble",
    "iron",
    "jazzy",
    "rolling",
]
var _images: dict[int, any] = {}

#: Turtle image `index` (ROS turtlesim's PNGs, BSD, in `share/turtlesim/images`) as rgba8.
fn _turtle_image(index: int) -> any {
    let known = _images.get(index)
    if known != null { return known }
    let dir = package_index().get("turtlesim").share
    let img = decode_png(read_bytes(f"{dir}/images/{_IMAGE_NAMES[index]}.png"), "rgba8")
    _images[index] = img
    return img
}

#: Draw `img` rotated by `degrees` (Qt's `QTransform::rotate`, clockwise on the y-down canvas) with
#: its center at `(cx, cy)`, alpha-blended over `out` (packed RGBA8, red in the low byte).
fn _blit_rotated(out: list[int], img: any, cx: float, cy: float, degrees: float) -> void {
    let a = degrees * PI / 180.0
    let ca = cos(a)
    let sa = sin(a)
    let w = img.width
    let h = img.height
    let half = sqrt(float(w * w + h * h)) / 2.0
    let data: bytes = img.data
    for oy in _round(cy - half).._round(cy + half) + 1 {
        if oy < 0 or oy >= SIZE { continue }
        for ox in _round(cx - half).._round(cx + half) + 1 {
            if ox < 0 or ox >= SIZE { continue }
            let dx = float(ox) - cx
            let dy = float(oy) - cy
            let sx = int(floor(dx * ca + dy * sa + float(w) / 2.0))
            let sy = int(floor(-dx * sa + dy * ca + float(h) / 2.0))
            if sx < 0 or sy < 0 or sx >= w or sy >= h { continue }
            let i = (sy * w + sx) * 4
            let alpha = data[i + 3]
            if alpha == 0 { continue }
            let k = oy * SIZE + ox
            let under = out[k]
            var mixed = 0
            for (c, shift) in [(0, 0), (1, 8), (2, 16)] {
                let u = under >> shift & 255
                let v = (data[i + c] * alpha + u * (255 - alpha) + 127) // 255
                mixed |= v << shift
            }
            out[k] = 0xFF000000 | mixed
        }
    }
}

#: `turtlesim_node`: the turtle frame of ROS 2 turtlesim, without a window.
pub class Turtlesim extends Node {
    pub var canvas: Canvas
    pub var turtles: dict[str, Turtle]
    pub var order: list[str]
    pub var id_counter: int
    pub var width_m: float
    pub var height_m: float
    pub var started: bool
    pub var png: str?
    pub var frames: int

    pub fn init(self) {
        super.init("turtlesim")
        self.canvas = Canvas()
        self.turtles = {}
        self.order = []
        self.id_counter = 0
        self.started = false
        self.frames = 0
        self.png = os.env("JAIROS_TURTLESIM_PNG")
        self.create_wall_timer(ros.ms(16), self.on_update)
        for c in [
            _channel("background_r", 0x45, "Red"),
            _channel("background_g", 0x56, "Green"),
            _channel("background_b", 0xFF, "Blue"),
        ] {
            self.declare_parameter(c[0], c[1], c[2])
        }
        self.declare_parameter(
            "holonomic",
            false,
            ParameterDescriptor(description: "If true, then turtles will be holonomic")
        )
        self.service(Empty, "clear", self.on_clear)
        self.service(Empty, "reset", self.on_reset)
        self.service(Spawn, "spawn", self.on_spawn)
        self.service(Kill, "kill", self.on_kill)
        self.subscribe(
            ParameterEvent,
            "/parameter_events",
            fn(e: ParameterEvent) -> void {},
            qos: QoS(100, reliability: Reliability.BEST_EFFORT)
        )
        self.get_logger().info(
            f"Starting turtlesim with node name {self.get_fully_qualified_name()}"
        )
        self.width_m = f32(float(SIZE - 1) / METER)
        self.height_m = f32(float(SIZE - 1) / METER)
        self.spawn_turtle("", f32(self.width_m / 2.0), f32(self.height_m / 2.0), 0.0)
    }

    #: Spawn a turtle; an empty name picks `turtle<n>`. Returns "" when the name is taken.
    pub fn spawn_turtle(self, name: str, x: float, y: float, angle: float) -> str {
        var real = name
        if real == "" {
            loop {
                self.id_counter += 1
                real = f"turtle{self.id_counter}"
                if not self.turtles.has(real) { break }
            }
        } elif self.turtles.has(real) {
            return ""
        }
        self.turtles[real] = Turtle(self, real, x, self.height_m - y, angle)
        self.order.push(real)
        self.get_logger().info(
            f"Spawning turtle [{real}] at x=[{x:.6f}], y=[{y:.6f}], theta=[{angle:.6f}]"
        )
        return real
    }

    #: `spawn`.
    pub fn on_spawn(self, req: any, resp: any) -> any {
        let name = self.spawn_turtle(req.name, req.x, req.y, req.theta)
        if name == "" { self.get_logger().error(f"A turtle named [{req.name}] already exists") }
        resp.name = name
        return resp
    }

    #: `kill`.
    pub fn on_kill(self, req: any, resp: any) -> any {
        let t = self.turtles.get(req.name)
        if t == null {
            self.get_logger().error(f"Tried to kill turtle [{req.name}], which does not exist")
            return resp
        }
        t.destroy()
        self.turtles.remove(req.name)
        self.order = self.order.filter(|n| n != req.name)
        return resp
    }

    #: `clear`.
    pub fn on_clear(self, req: any, resp: any) -> any {
        self.get_logger().info("Clearing turtlesim.")
        self.canvas.clear()
        return resp
    }

    #: `reset`.
    pub fn on_reset(self, req: any, resp: any) -> any {
        self.get_logger().info("Resetting turtlesim.")
        for name in self.order { self.turtles[name].destroy() }
        self.turtles = {}
        self.order = []
        self.id_counter = 0
        self.spawn_turtle("", f32(self.width_m / 2.0), f32(self.height_m / 2.0), 0.0)
        self.canvas.clear()
        return resp
    }

    #: The 16 ms frame: the first one only starts the clock, as turtlesim's.
    pub fn on_update(self) -> void {
        if not self.started {
            self.started = true
            return
        }
        for name in self.order { self.turtles[name].update(DT, self.width_m, self.height_m) }
        self.frames += 1
        let path = self.png
        if path != null and self.frames % 62 == 0 { save_png(path, self.render()) }
    }

    #: A PNG of the frame: background, pen paths, and each turtle's image rotated to its heading.
    pub fn render(self) -> bytes {
        let r: int = self.get_parameter("background_r").value
        let g: int = self.get_parameter("background_g").value
        let b: int = self.get_parameter("background_b").value
        let bg = 0xFF000000 | b << 16 | g << 8 | r
        var out: list[int] = []
        for argb in self.canvas.pixels {
            if argb >> 24 & 255 == 0 {
                out.push(bg)
            } else {
                out.push(0xFF000000 | (argb & 255) << 16 | argb & 0xFF00 | argb >> 16 & 255)
            }
        }
        for name in self.order {
            let t = self.turtles[name]
            _blit_rotated(
                out,
                _turtle_image(t.image),
                t.x * METER,
                t.y * METER,
                -t.orient * 180.0 / PI + 90.0
            )
        }
        return encode_rgba(array.of(U32, out, device: CPU), SIZE, SIZE)
    }
}

#: turtlesim `mimic`: repeats `input/pose` as `output/cmd_vel`.
pub class Mimic extends Node {
    pub var pub_: any

    pub fn init(self) {
        super.init("turtle_mimic")
        self.pub_ = self.publisher(Twist, "output/cmd_vel", qos: topic_qos())
        self.subscribe(Pose, "input/pose", self.on_pose, qos: topic_qos())
    }

    #: Mirror one pose.
    pub fn on_pose(self, pose: Pose) -> void {
        let t = Twist()
        t.angular.z = pose.angular_velocity
        t.linear.x = pose.linear_velocity
        self.pub_.publish(t)
    }
}

let SQUARE_PI: float = f32(3.141592)

#: turtlesim `draw_square`: resets the simulation and drives turtle1 around a 2 m square.
pub class DrawSquare extends Node {
    pub var twist_pub: any
    pub var reset_done: any
    pub var state: int
    pub var pose: Pose
    pub var goal: Pose
    pub var have_pose: bool
    pub var first_goal_set: bool

    pub fn init(self) {
        super.init("draw_square")
        self.twist_pub = self.publisher(Twist, "turtle1/cmd_vel", qos: topic_qos())
        self.subscribe(Pose, "turtle1/pose", self.on_pose, qos: topic_qos())
        self.state = 0
        self.pose = Pose()
        self.goal = Pose()
        self.have_pose = false
        self.first_goal_set = false
        let reset = self.client(Empty, "reset")
        self.reset_done = reset.call_async(Empty.Request())
        self.create_wall_timer(ros.ms(16), self.on_timer)
    }

    #: Latest pose.
    pub fn on_pose(self, pose: Pose) -> void {
        self.pose = pose
        self.have_pose = true
    }

    fn reached(self) -> bool {
        return abs(self.pose.x - self.goal.x) < 0.1 and
            abs(self.pose.y - self.goal.y) < 0.1 and
            abs(self.pose.theta - self.goal.theta) < 0.01
    }

    fn stopped(self) -> bool {
        return self.pose.angular_velocity < 0.0001 and self.pose.linear_velocity < 0.0001
    }

    fn print_goal(self) -> void {
        self.get_logger().info(
            f"New goal [{self.goal.x:.6f} {self.goal.y:.6f}, {self.goal.theta:.6f}]"
        )
    }

    fn command(self, linear: float, angular: float) -> void {
        let t = Twist()
        t.linear.x = linear
        t.angular.z = angular
        self.twist_pub.publish(t)
    }

    #: The 16 ms control step.
    pub fn on_timer(self) -> void {
        if not self.have_pose { return }
        if not self.first_goal_set {
            self.first_goal_set = true
            self.state = 0
            self.goal = Pose(
                x: f32(cos(self.pose.theta) * 2.0 + self.pose.x),
                y: f32(sin(self.pose.theta) * 2.0 + self.pose.y),
                theta: self.pose.theta
            )
            self.print_goal()
        }
        if self.state == 0 {
            if self.reached() {
                self.state = 1
                self.command(0.0, 0.0)
            } else {
                self.command(1.0, 0.0)
            }
        } elif self.state == 1 {
            if self.stopped() {
                self.get_logger().info("Reached goal")
                self.state = 2
                var theta = f32((self.pose.theta + SQUARE_PI / 2.0) % (2.0 * SQUARE_PI))
                if theta >= SQUARE_PI { theta = f32(theta - 2.0 * SQUARE_PI) }
                self.goal = Pose(x: self.pose.x, y: self.pose.y, theta: theta)
                self.print_goal()
            } else {
                self.command(0.0, 0.0)
            }
        } elif self.state == 2 {
            if self.reached() {
                self.state = 3
                self.command(0.0, 0.0)
            } else {
                self.command(0.0, 0.4)
            }
        } else {
            if self.stopped() {
                self.get_logger().info("Reached goal")
                self.state = 0
                self.goal = Pose(
                    x: f32(cos(self.pose.theta) * 2.0 + self.pose.x),
                    y: f32(sin(self.pose.theta) * 2.0 + self.pose.y),
                    theta: self.pose.theta
                )
                self.print_goal()
            } else {
                self.command(0.0, 0.0)
            }
        }
    }
}

let _GOALS: dict[str, float] = {
    "g": 0.0,
    "t": 0.7854,
    "r": 1.5708,
    "e": 2.3562,
    "d": 3.1416,
    "c": -2.3562,
    "v": -1.5708,
    "b": -0.7854,
}

#: turtlesim `turtle_teleop_key`: arrow keys drive turtle1, g|b|v|c|d|e|r|t rotate it to absolute
#: headings through `rotate_absolute`, f cancels the rotation and q quits. Reads keys from a
#: terminal on standard input.
pub class TeleopTurtle extends Node {
    pub var twist_pub: any
    pub var rotate: ActionClient
    pub var goal: any

    pub fn init(self) {
        super.init("teleop_turtle")
        self.declare_parameter("scale_angular", 2.0)
        self.declare_parameter("scale_linear", 2.0)
        self.twist_pub = self.publisher(Twist, "turtle1/cmd_vel", qos: topic_qos())
        self.rotate = ActionClient(self, RotateAbsolute, "turtle1/rotate_absolute")
        self.goal = null
    }

    #: The key loop, with the node's callbacks served between keys.
    pub fn spin_driver(self, executor: any) -> bool {
        print("Reading from keyboard")
        print("---------------------------")
        print("Use arrow keys to move the turtle.")
        print(
            "Use g|b|v|c|d|e|r|t keys to rotate to absolute orientations. 'f' to cancel a rotation."
        )
        print("'q' to quit.")
        stdout.flush()
        if not isatty(0) {
            stderr.write("read():: Inappropriate ioctl for device\n")
            self.context.shutdown("no terminal")
            return true
        }
        with_cbreak(fn() -> any {
            loop {
                if not self.context.ok() {
                    break
                }
                executor.spin_once(0.0)
                let key = read_key(timeout_ms: 100)
                if key == null {
                    continue
                }
                var linear = 0.0
                var angular = 0.0
                if key == "left" {
                    angular = 1.0
                } elif key == "right" {
                    angular = -1.0
                } elif key == "up" {
                    linear = 1.0
                } elif key == "down" {
                    linear = -1.0
                } elif _GOALS.has(key) {
                    self.send_goal(_GOALS[key])
                } elif key == "f" {
                    self.cancel_goal()
                } elif key == "q" {
                    break
                }
                if linear != 0.0 or angular != 0.0 {
                    let t = Twist()
                    t.angular.z = self.get_parameter("scale_angular").value * angular
                    t.linear.x = self.get_parameter("scale_linear").value * linear
                    self.twist_pub.publish(t)
                }
            }
            return null
        })
        self.context.shutdown("teleop quit")
        return true
    }

    fn send_goal(self, theta: float) -> void {
        self.rotate.send_goal_async(RotateAbsolute.Goal(theta: f32(theta)), goal_response_callback: fn(h: any) -> void {
            self.goal = h
        })
    }

    fn cancel_goal(self) -> void {
        let g = self.goal
        if g != null { g.cancel_goal_async() }
    }
}

register_component("turtlesim::Turtlesim", Turtlesim)
register_component("turtlesim::TeleopTurtle", TeleopTurtle)
register_component("turtlesim::Mimic", Mimic)
register_component("turtlesim::DrawSquare", DrawSquare)
