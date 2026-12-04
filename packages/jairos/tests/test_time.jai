#: Time, Duration, clocks, jump callbacks, timers (cancel, reset, catch-up) and sim time over /clock.
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, Time, Duration, Clock, ClockType, ClockChange, JumpThreshold
from jairos import SingleThreadedExecutor, TimerInfo, ClockMismatchError
from jairos.msg.rosgraph_msgs import Clock as ClockMsg
from jairos.msg.builtin_interfaces import Time as TimeMsg
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at(5_000_000_000)) }

fn test_duration_and_time_arithmetic() -> void {
    let d = Duration(seconds: 1.5)
    assert_eq(d.nanoseconds, 1_500_000_000)
    assert_eq((d + ros.ms(500)).seconds(), 2.0)
    assert_eq((d - ros.sec(2.0)).nanoseconds, -500_000_000)
    assert_eq((d * 2).nanoseconds, 3_000_000_000)
    assert_true(ros.ms(1) < ros.ms(2))
    assert_eq(ros.hz(200).nanoseconds, 5_000_000)
    let m = Duration(nanoseconds: -1).to_msg()
    assert_eq((m.sec, m.nanosec), (-1, 999_999_999))
    assert_eq(Duration.from_msg(m).nanoseconds, -1)
    let t = Time(3, 5, ClockType.ROS_TIME)
    assert_eq((t + d).nanoseconds, 4_500_000_005)
    assert_eq((t - Time(1, 0, ClockType.ROS_TIME)).nanoseconds, 2_000_000_005)
    assert_eq(t.seconds_nanoseconds(), (3, 5))
    assert_eq(Time.from_msg(TimeMsg(sec: 2, nanosec: 7)).nanoseconds, 2_000_000_007)
    assert_throws(ClockMismatchError, || t < Time(1, 0, ClockType.SYSTEM_TIME))
    assert_throws(ValueError, || Time(-1))
}

fn test_clocks_read_the_injected_source() -> void {
    let src = TimeSource.manual_at(100)
    let steady = Clock(ClockType.STEADY_TIME, src)
    let ros_clock = Clock(ClockType.ROS_TIME, src)
    src.advance(ros.ms(1))
    assert_eq(steady.now().nanoseconds, 1_000_100)
    assert_eq(ros_clock.now().clock_type, ClockType.ROS_TIME)
    var pre = 0
    var posts: list[(ClockChange, int)] = []
    ros_clock.add_jump_callback(JumpThreshold(min_forward: 1, min_backward: ros.ms(1), on_clock_change: true), fn() -> void {
        pre += 1
    }, |j| posts.push((j.clock_change, j.delta.nanoseconds)))
    ros_clock.set_ros_time_override(50)
    assert_eq(pre, 0)
    ros_clock.set_ros_time_override_enabled(true)
    assert_eq(ros_clock.now().nanoseconds, 50)
    ros_clock.set_ros_time_override(2_000_000_050)
    ros_clock.set_ros_time_override(1_000_000_050)
    ros_clock.set_ros_time_override(1_000_000_051)
    ros_clock.set_ros_time_override_enabled(false)
    assert_eq(pre, 4)
    assert_eq(posts[0][0], ClockChange.ROS_TIME_ACTIVATED)
    assert_eq(posts[1], (ClockChange.ROS_TIME_NO_CHANGE, 2_000_000_000))
    assert_eq(posts[2], (ClockChange.ROS_TIME_NO_CHANGE, -1_000_000_000))
    assert_eq(posts[3][0], ClockChange.ROS_TIME_DEACTIVATED)
    assert_throws(ValueError, || steady.add_jump_callback(JumpThreshold(), null, null))
}

fn test_timer_controls_and_skipped_periods() -> void {
    let ctx = fresh()
    let n = Node("t", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    var ticks = 0
    let t = n.every(ros.ms(100), fn() -> void { ticks += 1 })
    assert_false(t.is_ready())
    assert_eq(t.time_until_trigger(), ros.ms(100))
    ctx.domain.time.advance(ros.ms(100))
    assert_true(t.is_ready())
    ex.spin_all()
    assert_eq(ticks, 1)
    ctx.domain.time.advance(ros.ms(350))
    ex.spin_all()
    assert_eq(ticks, 2)
    assert_eq(t.time_until_trigger(), ros.ms(50))
    t.cancel()
    assert_true(t.is_canceled())
    assert_eq(t.time_until_trigger(), null)
    ctx.domain.time.advance(ros.sec(1.0))
    ex.spin_all()
    assert_eq(ticks, 2)
    t.reset()
    ctx.domain.time.advance(ros.ms(100))
    ex.spin_all()
    assert_eq(ticks, 3)
    var infos: list[TimerInfo] = []
    let w = n.create_wall_timer(0.05, || null)
    n.every(ros.ms(50), |info| infos.push(info), info: true)
    let idle = n.create_timer(0.05, fn() -> void { ticks += 100 }, autostart: false)
    ctx.domain.time.advance(ros.ms(60))
    ex.spin_all()
    assert_eq(infos.len(), 1)
    assert_eq(infos[0].actual_call_time - infos[0].expected_call_time, 10_000_000)
    assert_eq(w.call_count(), 1)
    assert_eq(ticks, 3)
    assert_true(idle.is_canceled())
    ctx.shutdown()
}

fn test_sim_time_follows_clock_topic() -> void {
    let ctx = fresh()
    let n = Node(
        "sim",
        context: ctx,
        enable_rosout: false,
        parameter_overrides: {"use_sim_time": true}
    )
    let clock_pub = Node("bag", context: ctx, enable_rosout: false).publisher(
        ClockMsg,
        "/clock",
        qos: QoS.clock()
    )
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    assert_true(n.get_clock().ros_time_is_active())
    assert_eq(n.now().nanoseconds, 0)
    var ticks: list[int] = []
    n.every(ros.sec(1.0), || ticks.push(n.now().nanoseconds))
    ctx.domain.time.advance(ros.sec(5.0))
    ex.spin_all()
    assert_eq(ticks, [])
    clock_pub.publish(ClockMsg(TimeMsg(sec: 1, nanosec: 0)))
    ex.spin_all()
    ex.spin_all()
    assert_eq(n.now().nanoseconds, 1_000_000_000)
    assert_eq(ticks, [1_000_000_000])
    clock_pub.publish(ClockMsg(TimeMsg(sec: 1, nanosec: 500_000_000)))
    ex.spin_all()
    ex.spin_all()
    assert_eq(ticks.len(), 1)
    n.set_parameters([ros.Parameter("use_sim_time", false)])
    assert_false(n.get_clock().ros_time_is_active())
    assert_eq(n.now().nanoseconds, ctx.domain.time.system_ns())
    ctx.shutdown()
}

fn test_rate_on_a_manual_clock_returns_at_once() -> void {
    let src = TimeSource.manual_at(0)
    let r = ros.Rate(10.0, Clock(ClockType.STEADY_TIME, src))
    src.advance(ros.ms(100))
    r.sleep()
    assert_eq(r.period_ns, 100_000_000)
    let real = ros.Rate(1000.0)
    real.sleep()
}

fn test_clock_thread_and_clock_qos() -> void {
    let ctx = fresh()
    let fed = Node(
        "fed",
        context: ctx,
        enable_rosout: false,
        parameter_overrides: {"use_sim_time": true}
    )
    let opts = ros.NodeOptions(clock_qos: QoS.clock().replace(depth: 3), use_clock_thread: false)
    let unfed = Node(
        "unfed",
        context: ctx,
        enable_rosout: false,
        options: opts,
        parameter_overrides: {"use_sim_time": true}
    )
    let infos = fed.get_subscriptions_info_by_topic("/clock")
    assert_eq(sorted(infos.map(|i| i.qos_profile.depth)), [1, 3])
    let clock_pub = Node("bag", context: ctx, enable_rosout: false).publisher(
        ClockMsg,
        "/clock",
        qos: QoS.clock()
    )
    clock_pub.publish(ClockMsg(TimeMsg(sec: 7, nanosec: 0)))
    assert_eq(fed.now().nanoseconds, 7_000_000_000)
    assert_eq(unfed.now().nanoseconds, 0)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(unfed)
    ex.spin_all()
    assert_eq(unfed.now().nanoseconds, 7_000_000_000)
    clock_pub.publish(ClockMsg(TimeMsg(sec: 9, nanosec: 0)))
    assert_true(fed.get_clock().sleep_until(9_000_000_000, || false))
    assert_eq(fed.now().nanoseconds, 9_000_000_000)
    ctx.shutdown()
}
