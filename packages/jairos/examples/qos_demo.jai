#: Port of ROS 2 quality_of_service_demo: deadline, lifespan, liveliness and an incompatible pair,
#: each event reported by its callback. Runs on a manual clock so it finishes at once.
#:     ./jaithon run packages/jairos/examples/qos_demo.jai
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, Liveliness, Durability, SingleThreadedExecutor, QoSIncompatibleError
from jairos.msg.std_msgs import String

let ctx = Context(args: [], time: TimeSource.manual_at())
let talker = Node("qos_talker", context: ctx)
let listener = Node("qos_listener", context: ctx)
let log = listener.get_logger()
let ex = SingleThreadedExecutor(ctx)
ex.add_node(talker)
ex.add_node(listener)

fn step(ms: int) -> void {
    ctx.domain.time.advance(ros.ms(ms))
    ex.spin_all()
}

let deadline = QoS(deadline: ros.ms(100))
let fast = talker.publisher(
    String,
    "deadline_demo",
    qos: deadline,
    on_deadline_missed: |s| log.warn(f"offered deadline missed, total {s.total_count}")
)
let slow = listener.subscribe(
    String,
    "deadline_demo",
    |m| log.info(f"deadline_demo got '{m.data}'"),
    qos: deadline,
    on_deadline_missed: |s| log.warn(f"requested deadline missed, total {s.total_count}")
)
fast.publish(String(data: "on time"))
step(50)
step(200)
talker.destroy_publisher(fast)
listener.destroy_subscription(slow)

let latched = QoS.latched(depth: 3).replace(lifespan: ros.ms(150))
let lp = talker.publisher(String, "lifespan_demo", qos: latched)
for i in 0..3 {
    lp.publish(String(data: f"sample {i}"))
    step(100)
}
listener.subscribe(
    String,
    "lifespan_demo",
    |m| log.info(f"late joiner got '{m.data}' (older samples expired)"),
    qos: QoS.latched(depth: 3)
)
step(1)

let manual = QoS(liveliness: Liveliness.MANUAL_BY_TOPIC, lease: ros.ms(100))
let alive = talker.publisher(
    String,
    "liveliness_demo",
    qos: manual,
    on_liveliness_lost: |s| log.warn(f"publisher lost liveliness, total {s.total_count}")
)
listener.subscribe(
    String,
    "liveliness_demo",
    |m| null,
    qos: manual,
    on_liveliness_changed: |s| log.info(f"liveliness changed: alive {s.alive_count}, not alive {s.not_alive_count}")
)
step(1)
step(150)
alive.assert_liveliness()
step(1)

talker.publisher(String, "incompatible_demo", qos: QoS.sensor_data())
try {
    listener.subscribe(String, "incompatible_demo", |m| null, qos: QoS.reliable())
} catch e: QoSIncompatibleError {
    log.error(e.message)
}
ctx.shutdown()
