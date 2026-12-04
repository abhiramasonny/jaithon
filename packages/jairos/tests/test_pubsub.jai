#: Publish and subscribe in one isolate: history, depth, back-pressure, transient local late joiners,
#: deadline, lifespan, liveliness, content filters, serialized, loaned and adapted messages.
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, Durability, Liveliness, History, SingleThreadedExecutor
from jairos import SerializedMessage, TypeAdapter, MessageInfo, BackPressureError, MessageMutatedError, LoanError
from jairos.msg.std_msgs import String, Int32
from jairos.msg.geometry_msgs import Twist, Vector3
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh(debug: bool = false) -> Context {
    return Context(args: [], time: TimeSource.manual_at(), debug: debug)
}

fn setup(ctx: Context) -> (Node, SingleThreadedExecutor) {
    let n = Node("n", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    return (n, ex)
}

fn test_same_isolate_hands_over_the_object() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var got: list[any] = []
    n.subscribe(Twist, "cmd", |m| got.push(m))
    let p = n.publisher(Twist, "cmd")
    let msg = Twist(Vector3(1.0, 2.0, 3.0), Vector3())
    p.publish(msg)
    assert_eq(ex.spin_all(), 1)
    assert_true(id(got[0]) == id(msg))
    assert_eq(p.get_publish_count(), 1)
    assert_eq(p.link_stats()[0].transport, "same-isolate")
    assert_throws(TypeError, || p.publish(String(data: "x")))
    ctx.shutdown()
}

fn test_keep_last_drops_oldest_and_reports_loss() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var got: list[int] = []
    var lost: list[int] = []
    let s = n.subscribe(
        Int32,
        "k",
        |m| got.push(m.data),
        qos: QoS(depth: 3),
        on_message_lost: |st| lost.push(st.total_count)
    )
    let p = n.publisher(Int32, "k")
    for i in 0..5 { p.publish(Int32(data: i)) }
    ex.spin_all()
    assert_eq(got, [2, 3, 4])
    assert_eq(lost, [1, 2])
    assert_eq(s.counts()["lost"], 2)
    assert_eq(p.link_stats()[0].dropped, 2)
    assert_eq(s.link_stats()[0].dropped, 2)
    ctx.shutdown()
}

fn test_keep_all_back_pressure_raises_in_the_same_isolate() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var got: list[int] = []
    n.subscribe(Int32, "all", |m| got.push(m.data), qos: QoS(depth: 4, history: History.KEEP_ALL))
    let p = n.publisher(Int32, "all")
    for i in 0..4 { p.publish(Int32(data: i)) }
    assert_throws(BackPressureError, || p.publish(Int32(data: 9)))
    ex.spin_all()
    assert_eq(got, [0, 1, 2, 3])
    p.publish(Int32(data: 4))
    ex.spin_all()
    assert_eq(got.len(), 5)
    ctx.shutdown()
}

fn test_transient_local_late_joiner_gets_history() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    let p = n.publisher(String, "latched", qos: QoS.latched(depth: 2))
    for w in ["a", "b", "c"] { p.publish(String(data: w)) }
    var got: list[str] = []
    n.subscribe(String, "latched", |m| got.push(m.data), qos: QoS.latched(depth: 5))
    var volatile: list[str] = []
    n.subscribe(String, "latched", |m| volatile.push(m.data))
    ex.spin_all()
    assert_eq(got, ["b", "c"])
    assert_eq(volatile, [])
    p.publish(String(data: "d"))
    ex.spin_all()
    assert_eq(got, ["b", "c", "d"])
    assert_eq(volatile, ["d"])
    ctx.shutdown()
}

fn test_lifespan_expires_queued_and_latched_samples() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var got: list[str] = []
    let p = n.publisher(String, "life", qos: QoS.latched(depth: 5).replace(lifespan: ros.ms(100)))
    let s = n.subscribe(String, "life", |m| got.push(m.data), qos: QoS.latched(depth: 5))
    p.publish(String(data: "old"))
    ctx.domain.time.advance(ros.ms(150))
    p.publish(String(data: "new"))
    ex.spin_all()
    assert_eq(got, ["new"])
    assert_eq(s.counts()["expired"], 1)
    ctx.domain.time.advance(ros.ms(150))
    var late: list[str] = []
    n.subscribe(String, "life", |m| late.push(m.data), qos: QoS.latched(depth: 5))
    ex.spin_all()
    assert_eq(late, [])
    ctx.shutdown()
}

fn test_deadline_missed_on_both_sides() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var offered: list[int] = []
    var requested: list[int] = []
    let q = QoS(deadline: ros.ms(100))
    let p = n.publisher(Int32, "dl", qos: q, on_deadline_missed: |st| offered.push(st.total_count))
    n.subscribe(
        Int32,
        "dl",
        |m| null,
        qos: q,
        on_deadline_missed: |st| requested.push(st.total_count)
    )
    ctx.domain.time.advance(ros.ms(50))
    p.publish(Int32(data: 1))
    ex.spin_all()
    assert_eq((offered, requested), ([], []))
    ctx.domain.time.advance(ros.ms(120))
    ex.spin_all()
    assert_eq((offered, requested), ([1], [1]))
    ctx.domain.time.advance(ros.ms(120))
    ex.spin_all()
    assert_eq((offered, requested), ([1, 2], [1, 2]))
    ctx.shutdown()
}

fn test_manual_liveliness_lost_and_regained() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var lost: list[int] = []
    var changes: list[(int, int)] = []
    let q = QoS(liveliness: Liveliness.MANUAL_BY_TOPIC, lease: ros.ms(100))
    let p = n.publisher(Int32, "live", qos: q, on_liveliness_lost: |st| lost.push(st.total_count))
    n.subscribe(
        Int32,
        "live",
        |m| null,
        qos: q,
        on_liveliness_changed: |st| changes.push((st.alive_count, st.not_alive_count))
    )
    ex.spin_all()
    assert_eq(changes, [(1, 0)])
    ctx.domain.time.advance(ros.ms(150))
    ex.spin_all()
    assert_eq(lost, [1])
    assert_eq(changes, [(1, 0), (0, 1)])
    p.assert_liveliness()
    ex.spin_all()
    assert_eq(changes, [(1, 0), (0, 1), (1, 0)])
    ctx.domain.time.advance(ros.ms(50))
    p.publish(Int32(data: 1))
    ctx.domain.time.advance(ros.ms(60))
    ex.spin_all()
    assert_eq(lost, [1])
    n.destroy_publisher(p)
    ex.spin_all()
    assert_eq(changes[changes.len() - 1], (0, 0))
    ctx.shutdown()
}

fn test_content_filter_with_parameters() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var got: list[int] = []
    let s = n.subscribe(
        Int32,
        "cf",
        |m| got.push(m.data),
        content_filter: ("data > %0 AND data <> %1", ["2", "5"])
    )
    let p = n.publisher(Int32, "cf")
    for i in 0..8 { p.publish(Int32(data: i)) }
    ex.spin_all()
    assert_eq(got, [3, 4, 6, 7])
    assert_eq(p.link_stats()[0].filtered, 4)
    assert_true(s.is_cft_enabled())
    s.set_content_filter("data BETWEEN 0 AND 1")
    p.publish(Int32(data: 1))
    p.publish(Int32(data: 9))
    ex.spin_all()
    assert_eq(got, [3, 4, 6, 7, 1])
    assert_eq(s.get_content_filter(), ("data BETWEEN 0 AND 1", []))
    assert_throws(
        ros.FilterError,
        || n.subscribe(Int32, "cf", |m| null, content_filter: "nope > 1")
    )
    ctx.shutdown()
}

fn test_serialized_publish_and_raw_subscription() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var raw: list[SerializedMessage] = []
    var typed: list[str] = []
    n.subscribe(String, "ser", |m| raw.push(m), raw: true)
    n.create_generic_subscription("std_msgs/msg/String", "ser", |m| raw.push(m))
    n.subscribe(String, "ser", |m| typed.push(m.data))
    let p = n.create_generic_publisher("std_msgs/msg/String", "ser")
    p.publish(SerializedMessage(String(data: "wire").to_cdr()))
    ex.spin_all()
    assert_eq(typed, ["wire"])
    assert_eq(raw.len(), 2)
    assert_eq(String.from_cdr(raw[0].data).data, "wire")
    ctx.shutdown()
}

fn test_loan_for_plain_types_only() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var got: list[float] = []
    n.subscribe(Twist, "loan", |m| got.push(m.linear.x))
    let p = n.publisher(Twist, "loan")
    assert_true(p.can_loan_messages())
    let m = p.loan()
    m.linear.x = 4.5
    p.publish(m)
    ex.spin_all()
    assert_eq(got, [4.5])
    let ps = n.publisher(String, "noloan")
    assert_false(ps.can_loan_messages())
    assert_throws(LoanError, || ps.loan())
    ctx.shutdown()
}

class Celsius {
    pub var value: float

    fn init(self, value: float) { self.value = value }
}

fn test_type_adaptation_skips_conversion_in_one_isolate() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var conversions = 0
    let adapter = TypeAdapter(Int32, fn(c: Celsius) -> Int32 {
        conversions += 1
        return Int32(data: int(c.value))
    }, |m| Celsius(float(m.data)))
    var custom: list[any] = []
    var plain: list[int] = []
    n.subscribe(Celsius, "temp", |c| custom.push(c), adapter: adapter)
    let p = n.publisher(Celsius, "temp", adapter: adapter)
    let c = Celsius(21.0)
    p.publish(c)
    ex.spin_all()
    assert_true(id(custom[0]) == id(c))
    assert_eq(conversions, 0)
    n.subscribe(Int32, "temp", |m| plain.push(m.data))
    p.publish(Celsius(22.0))
    ex.spin_all()
    assert_eq(plain, [22])
    assert_eq(conversions, 1)
    p.publish(Int32(data: 5))
    ex.spin_all()
    assert_eq(custom[custom.len() - 1].value, 5.0)
    ctx.shutdown()
}

fn test_message_info_and_ignore_local() -> void {
    let ctx = fresh()
    let (n, ex) = setup(ctx)
    var infos: list[MessageInfo] = []
    var ignored: list[int] = []
    n.subscribe(Int32, "info", |m, info| infos.push(info), with_info: true)
    n.subscribe(Int32, "info", |m| ignored.push(m.data), ignore_local_publications: true)
    let other = Node("other", context: ctx, enable_rosout: false)
    let p = n.publisher(Int32, "info")
    let q = other.publisher(Int32, "info")
    ctx.domain.time.advance(1)
    p.publish(Int32(data: 1))
    q.publish(Int32(data: 2))
    ex.spin_all()
    assert_eq(infos.len(), 2)
    assert_eq(infos[0].publication_sequence_number, 1)
    assert_eq(infos[0].publisher_gid, p.gid)
    assert_eq(infos[0].source_timestamp, ctx.domain.time.system_ns())
    assert_eq(ignored, [2])
    ctx.shutdown()
}

fn test_debug_mode_detects_mutation_after_publish() -> void {
    let ctx = fresh(debug: true)
    let (n, ex) = setup(ctx)
    n.subscribe(Twist, "frozen", |m| null)
    let p = n.publisher(Twist, "frozen")
    let msg = Twist()
    p.publish(msg)
    msg.linear.x = 1.0
    assert_throws(MessageMutatedError, || ex.spin_all())
    n.subscribe(Twist, "frozen2", fn(m: Twist) -> void { m.linear.y = 2.0 })
    n.publisher(Twist, "frozen2").publish(Twist())
    assert_throws(MessageMutatedError, || ex.spin_all())
    ctx.shutdown()
}

fn test_take_without_callbacks() -> void {
    let ctx = fresh()
    let (n, _ex) = setup(ctx)
    let s = n.subscribe(Int32, "take", |m| null)
    let p = n.publisher(Int32, "take")
    assert_eq(s.take(), null)
    p.publish(Int32(data: 7))
    p.publish(Int32(data: 8))
    assert_eq(s.take().data, 7)
    let (m, info) = s.take_with_info()
    assert_eq((m.data, info.publication_sequence_number), (8, 2))
    ctx.shutdown()
}
