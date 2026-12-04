#: Ported demos that have no ROS 2 golden (a rendered camera instead of a webcam, the turtle tf2
#: follower, the turtlesim tutorials): their behaviour checked directly, in one process.
import jairos as ros
from std.time import monotonic_ns
from std.test import assert_true, assert_eq
from jairos import Context, SingleThreadedExecutor
from jairos.runtime import reset_default
from jairos.msg.sensor_msgs import Image
from jairos.msg.turtlesim import Pose
from jairos.demos.image_pipeline import ImagePipelineAllInOne
from jairos.demos.turtlesim import Turtlesim, Mimic
from jairos.demos.turtle_tf2 import FramePublisher, FrameListener
from jairos.testing import claim_test_domain, release_test_domain

#: Spin until `done` holds, or for at most `limit_s`: the checks wait for what happened, not for
#: how long it took, so a slowed run (`--gc-stress`, a loaded machine) checks the same thing.
fn _spin_until(ex: SingleThreadedExecutor, done: fn() -> bool, limit_s: float = 120.0) -> void {
    let end = monotonic_ns() + int(limit_s * 1e9)
    while not done() and monotonic_ns() < end { ex.spin_once(0.02) }
}

fn test_rendered_camera_pipeline_hands_one_message_through() -> void {
    let domain = claim_test_domain()
    let ctx = Context(domain_id: domain)
    ros.init(context: ctx)
    try {
        let p = ImagePipelineAllInOne()
        let ex = SingleThreadedExecutor(ctx)
        ex.add_node(p)
        p.spin_driver(ex)
        var seen: list[Image] = []
        let probe = ros.Node("probe", context: ctx)
        probe.subscribe(Image, "watermarked_image", fn(m: Image) -> void {
            seen.push(m)
        }, qos: ros.QoS.sensor_data())
        ex.add_node(probe)
        _spin_until(ex, || p.frame >= 5 and seen.len() >= 3)
        assert_true(p.frame >= 5, f"only {p.frame} frames rendered")
        assert_true(seen.len() >= 3, f"only {seen.len()} watermarked frames")
        let img = seen[seen.len() - 1]
        assert_eq(
            (img.width, img.height, img.encoding, img.data.len()),
            (640, 480, "bgr8", 640 * 480 * 3)
        )
        var green = 0
        for x in 10..200 {
            let i = (40 * 640 + x) * 3
            if img.data[i + 1] > 200 and img.data[i] < 60 and img.data[i + 2] < 60 { green += 1 }
        }
        assert_true(green > 0, "the watermark text is missing")
    } finally {
        ctx.shutdown()
        reset_default()
        release_test_domain(domain)
    }
}

fn test_turtle_tf2_listener_drives_turtle2_to_turtle1() -> void {
    let domain = claim_test_domain()
    let ctx = Context(domain_id: domain)
    ros.init(context: ctx)
    try {
        let sim = Turtlesim()
        let b1 = ros.with_node_options(
            ros.NodeOptions(
                ["--ros-args", "-p", "turtlename:=turtle1", "-r", "__node:=broadcaster1"],
                {},
                ctx
            ),
            FramePublisher
        )
        let b2 = ros.with_node_options(
            ros.NodeOptions(
                ["--ros-args", "-p", "turtlename:=turtle2", "-r", "__node:=broadcaster2"],
                {},
                ctx
            ),
            FramePublisher
        )
        let listener = FrameListener()
        let ex = SingleThreadedExecutor(ctx)
        for n in [sim, b1, b2, listener] { ex.add_node(n) }
        let start = 1.6
        let near = fn() -> bool {
            if not sim.turtles.has("turtle2") {
                return false
            }
            let a = sim.turtles["turtle1"]
            let b = sim.turtles["turtle2"]
            return (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) < start * start
        }
        _spin_until(ex, near)
        assert_true(sim.turtles.has("turtle2"), "turtle2 was not spawned")
        let t1 = sim.turtles["turtle1"]
        let t2 = sim.turtles["turtle2"]
        let dx = t1.x - t2.x
        let dy = t1.y - t2.y
        assert_true(
            dx * dx + dy * dy < start * start,
            f"turtle2 at ({t2.x}, {t2.y}) did not approach turtle1 at ({t1.x}, {t1.y})"
        )
    } finally {
        ctx.shutdown()
        reset_default()
        release_test_domain(domain)
    }
}

fn test_mimic_repeats_pose_as_velocity() -> void {
    let domain = claim_test_domain()
    let ctx = Context(domain_id: domain)
    ros.init(context: ctx)
    try {
        let mimic = ros.with_node_options(
            ros.NodeOptions(
                [
                    "--ros-args",
                    "-r",
                    "input/pose:=/turtle1/pose",
                    "-r",
                    "output/cmd_vel:=/turtle2/cmd_vel",
                ],
                {},
                ctx
            ),
            Mimic
        )
        var got: list[any] = []
        let probe = ros.Node("probe", context: ctx)
        let pub_ = probe.publisher(Pose, "/turtle1/pose", qos: 7)
        probe.subscribe(ros.lookup("geometry_msgs/msg/Twist"), "/turtle2/cmd_vel", fn(t: any) -> void {
            got.push(t)
        }, qos: 7)
        let ex = SingleThreadedExecutor(ctx)
        ex.add_node(mimic)
        ex.add_node(probe)
        pub_.publish(
            Pose(x: 1.0, y: 2.0, theta: 0.5, linear_velocity: 1.5, angular_velocity: -0.25)
        )
        _spin_until(ex, || got.len() >= 1)
        _spin_until(ex, || false, 0.1)
        assert_eq(got.len(), 1)
        assert_eq((got[0].linear.x, got[0].angular.z), (1.5, -0.25))
    } finally {
        ctx.shutdown()
        reset_default()
        release_test_domain(domain)
    }
}
