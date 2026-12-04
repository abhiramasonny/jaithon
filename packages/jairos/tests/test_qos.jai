#: QoS profiles, every compatibility rule, the mismatch error, BEST_AVAILABLE, and QoS events.
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, Reliability, Durability, Liveliness, History, PolicyKind
from jairos import QoSIncompatibleError, SingleThreadedExecutor
from jairos.msg.std_msgs import String, Int32
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn test_named_profiles() -> void {
    let sd = QoS.sensor_data()
    assert_eq(
        (sd.reliability, sd.durability, sd.depth),
        (Reliability.BEST_EFFORT, Durability.VOLATILE, 5)
    )
    let d = QoS()
    assert_eq(
        (d.reliability, d.durability, d.history, d.depth),
        (Reliability.RELIABLE, Durability.VOLATILE, History.KEEP_LAST, 10)
    )
    assert_eq(QoS.parameters().depth, 1000)
    assert_eq(QoS.parameter_events().depth, 1000)
    assert_eq(QoS.services().depth, 10)
    let st = QoS.action_status()
    assert_eq((st.durability, st.depth), (Durability.TRANSIENT_LOCAL, 1))
    assert_eq(QoS.clock().reliability, Reliability.BEST_EFFORT)
    let r = QoS.rosout()
    assert_eq(
        (r.durability, r.depth, r.lifespan_ns),
        (Durability.TRANSIENT_LOCAL, 1000, 10_000_000_000)
    )
    let sys = QoS.system_default().resolve()
    assert_eq(
        (sys.history, sys.depth, sys.reliability, sys.durability, sys.liveliness),
        (History.KEEP_LAST, 1, Reliability.RELIABLE, Durability.VOLATILE, Liveliness.AUTOMATIC)
    )
    assert_eq(QoS.best_available().reliability, Reliability.BEST_AVAILABLE)
    assert_eq(QoS.keep_all().history, History.KEEP_ALL)
    let q = QoS.reliable(depth: 3).replace(
        durability: Durability.TRANSIENT_LOCAL,
        deadline: ros.ms(100),
        lease: 2
    )
    assert_eq(
        (q.depth, q.durability, q.deadline_ns, q.lease_ns),
        (3, Durability.TRANSIENT_LOCAL, 100_000_000, 2_000_000_000)
    )
    assert_eq(QoS.from_dict(q.to_dict()), q)
    assert_throws(ValueError, || QoS(0))
    assert_eq(ros.policy_name(PolicyKind.RELIABILITY), "RELIABILITY_QOS_POLICY")
}

fn kinds(offered: QoS, requested: QoS) -> list[PolicyKind] {
    return ros.check_compatible(offered.resolve(), requested.resolve()).map(|r| r.policy)
}

fn test_compatibility_matrix() -> void {
    let be = QoS.best_effort()
    let rel = QoS.reliable()
    assert_eq(kinds(rel, rel), [])
    assert_eq(kinds(rel, be), [])
    assert_eq(kinds(be, be), [])
    assert_eq(kinds(be, rel), [PolicyKind.RELIABILITY])
    let tl = QoS(durability: Durability.TRANSIENT_LOCAL)
    let vol = QoS(durability: Durability.VOLATILE)
    assert_eq(kinds(tl, tl), [])
    assert_eq(kinds(tl, vol), [])
    assert_eq(kinds(vol, vol), [])
    assert_eq(kinds(vol, tl), [PolicyKind.DURABILITY])
    assert_eq(kinds(QoS(deadline: 1), QoS(deadline: 2)), [])
    assert_eq(kinds(QoS(deadline: 1), QoS(deadline: 1)), [])
    assert_eq(kinds(QoS(deadline: 2), QoS(deadline: 1)), [PolicyKind.DEADLINE])
    assert_eq(kinds(QoS(), QoS(deadline: 1)), [PolicyKind.DEADLINE])
    assert_eq(kinds(QoS(deadline: 1), QoS()), [])
    let auto = QoS(liveliness: Liveliness.AUTOMATIC)
    let manual = QoS(liveliness: Liveliness.MANUAL_BY_TOPIC)
    assert_eq(kinds(manual, auto), [])
    assert_eq(kinds(manual, manual), [])
    assert_eq(kinds(auto, auto), [])
    assert_eq(kinds(auto, manual), [PolicyKind.LIVELINESS])
    assert_eq(kinds(QoS(lease: 1), QoS(lease: 2)), [])
    assert_eq(kinds(QoS(lease: 2), QoS(lease: 1)), [PolicyKind.LIVELINESS_LEASE_DURATION])
    assert_eq(kinds(QoS(depth: 1, lifespan: 1), QoS.keep_all()), [])
    assert_eq(
        kinds(
            be.replace(durability: Durability.VOLATILE),
            rel.replace(durability: Durability.TRANSIENT_LOCAL)
        ),
        [PolicyKind.RELIABILITY, PolicyKind.DURABILITY]
    )
    assert_eq(kinds(be, QoS.best_available()), [])
}

fn test_mismatch_is_an_error_naming_both_sides_and_the_fix() -> void {
    let ctx = fresh()
    let a = Node("camera", context: ctx)
    let b = Node("viewer", context: ctx)
    a.publisher(String, "image", qos: QoS.sensor_data())
    var message = ""
    try {
        b.subscribe(String, "image", |m| null, qos: QoS.reliable())
    } catch e: QoSIncompatibleError {
        message = e.message
        assert_eq(e.policy, PolicyKind.RELIABILITY)
    }
    assert_true(message.contains("/camera"))
    assert_true(message.contains("/viewer"))
    assert_true(message.contains("BEST_EFFORT"))
    assert_true(message.contains("Fix:"))
    assert_eq(b.count_subscribers("image"), 0)
    b.subscribe(String, "image", |m| null, qos: QoS.sensor_data())
    a.publisher(String, "dl", qos: QoS(deadline: 2))
    assert_throws(
        QoSIncompatibleError,
        || b.subscribe(String, "dl", |m| null, qos: QoS(deadline: 1))
    )
    ctx.shutdown()
}

fn test_incompatible_events_fire_on_both_sides_when_handled() -> void {
    let ctx = fresh()
    let n = Node("n", context: ctx)
    var pub_events: list[any] = []
    var sub_events: list[any] = []
    let p = n.publisher(
        String,
        "t",
        qos: QoS.best_effort(),
        on_incompatible_qos: |s| pub_events.push(s)
    )
    let s = n.subscribe(
        String,
        "t",
        |m| null,
        qos: QoS.reliable(),
        on_incompatible_qos: |st| sub_events.push(st)
    )
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ex.spin_all()
    assert_eq(sub_events.len(), 1)
    assert_eq(sub_events[0].last_policy_kind, PolicyKind.RELIABILITY)
    assert_eq(pub_events.len(), 1)
    assert_eq(pub_events[0].total_count, 1)
    assert_eq(p.get_subscription_count(), 0)
    assert_eq(s.get_publisher_count(), 0)
    ctx.shutdown()
}

fn test_type_mismatch_is_an_error() -> void {
    let ctx = fresh()
    let n = Node("n", context: ctx)
    n.publisher(String, "t")
    assert_throws(ros.TypeMismatchError, || n.subscribe(Int32, "t", |m| null))
    assert_throws(ros.TypeMismatchError, || n.publisher(Int32, "t"))
    ctx.shutdown()
}

fn test_incompatible_type_callback_replaces_the_error() -> void {
    let ctx = fresh()
    let n = Node("n", context: ctx)
    let p = n.publisher(String, "t")
    var sub_events: list[any] = []
    var pub_events: list[any] = []
    let s = n.subscribe(Int32, "t", fn(m: any) -> void {
        throw RuntimeError("no message may cross types")
    }, on_incompatible_type: fn(st: any) -> void {
        sub_events.push(st)
    })
    let p2 = n.publisher(Int32, "t", on_incompatible_type: fn(st: any) -> void {
        pub_events.push(st)
    })
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    p.publish(String(data: "x"))
    ex.spin_some()
    ex.spin_some()
    assert_eq(sub_events.len(), 1)
    assert_eq((sub_events[0].total_count, sub_events[0].total_count_change), (1, 1))
    assert_eq(pub_events.len(), 1)
    assert_eq(pub_events[0].total_count, 1)
    assert_eq(s.get_publisher_count(), 1)
    assert_eq(p.get_subscription_count(), 0)
    assert_throws(ros.TypeMismatchError, || n.publisher(String, "t"))
    n.publisher(String, "t", on_incompatible_type: |st| null)
    ex.spin_some()
    assert_eq(sub_events.len(), 2)
    assert_eq((sub_events[1].total_count, sub_events[1].total_count_change), (2, 1))
    p2.publish(Int32(data: 3))
    ctx.shutdown()
}

fn test_best_available_matches_any_offer() -> void {
    let ctx = fresh()
    let n = Node("n", context: ctx)
    let s = n.subscribe(String, "ba", |m| null, qos: QoS.best_available())
    n.publisher(String, "ba", qos: QoS.sensor_data())
    let q = s.get_actual_qos()
    assert_eq(
        (q.reliability, q.durability, q.liveliness),
        (Reliability.BEST_EFFORT, Durability.VOLATILE, Liveliness.AUTOMATIC)
    )
    let p2 = n.publisher(String, "ba2", qos: QoS.best_available())
    assert_eq(
        (p2.qos.reliability, p2.qos.durability),
        (Reliability.RELIABLE, Durability.TRANSIENT_LOCAL)
    )
    ctx.shutdown()
}

fn test_matched_events_and_counts() -> void {
    let ctx = fresh()
    let n = Node("n", context: ctx)
    var seen: list[(int, int)] = []
    let p = n.publisher(
        String,
        "m",
        on_matched: |st| seen.push((st.current_count, st.current_count_change))
    )
    let s1 = n.subscribe(String, "m", |m| null)
    let s2 = n.subscribe(String, "m", |m| null)
    assert_eq(p.get_subscription_count(), 2)
    n.destroy_subscription(s1)
    assert_eq(p.get_subscription_count(), 1)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ex.spin_all()
    assert_eq(seen, [(1, 1), (2, 1), (1, -1)])
    assert_eq(s2.get_publisher_count(), 1)
    ctx.shutdown()
}

fn test_preset_profiles_by_short_key() -> void {
    assert_eq(ros.preset_short_keys().len(), 9)
    let sd = ros.qos_profile_from_short_key("SENSOR_DATA")
    assert_eq((sd.reliability, sd.depth), (Reliability.BEST_EFFORT, 5))
    assert_eq(
        ros.preset_profile(ros.QoSPresetProfiles.ACTION_STATUS_DEFAULT).durability,
        Durability.TRANSIENT_LOCAL
    )
    assert_eq(ros.preset_profile(ros.QoSPresetProfiles.UNKNOWN).reliability, Reliability.UNKNOWN)
    assert_eq(
        ros.preset_profile(ros.QoSPresetProfiles.SYSTEM_DEFAULT).history,
        History.SYSTEM_DEFAULT
    )
    assert_eq(
        ros.qos_profile_from_short_key("best_available").reliability,
        Reliability.BEST_AVAILABLE
    )
    assert_throws(ValueError, || ros.qos_profile_from_short_key("fast"))
}
