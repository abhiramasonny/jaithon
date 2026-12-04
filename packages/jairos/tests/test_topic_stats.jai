#: Subscription topic statistics: message age and period on /statistics with rclcpp's message layout,
#: windows that reset, node defaults and options.
import jairos as ros
from jairos import Context, Node, QoS, TimeSource, SingleThreadedExecutor, TopicStatisticsOptions, TopicStatisticsState
from jairos.msg.std_msgs import String
from jairos.msg.statistics_msgs import MetricsMessage, StatisticDataType
from std.test import assert_eq, assert_true, assert_false, assert_throws

fn fresh() -> Context { return Context(args: [], time: TimeSource.manual_at()) }

fn quiet(ctx: Context, name: str, stats: bool = false) -> Node {
    return Node(
        name,
        context: ctx,
        enable_rosout: false,
        start_parameter_services: false,
        enable_topic_statistics: stats
    )
}

fn value(m: MetricsMessage, kind: int) -> float {
    for d in m.statistics { if d.data_type == kind { return d.data } }
    throw RuntimeError(f"no data point {kind}")
}

fn test_age_and_period_windows_match_rclcpp() -> void {
    let ctx = fresh()
    let talker = quiet(ctx, "talker")
    let listener = quiet(ctx, "listener")
    let p = talker.publisher(String, "chatter")
    listener.subscribe(
        String,
        "chatter",
        |m| null,
        topic_statistics: TopicStatisticsOptions(publish_period: 1.0)
    )
    var metrics: list[MetricsMessage] = []
    let probe = quiet(ctx, "probe")
    probe.subscribe(MetricsMessage, "/statistics", |m| metrics.push(m))
    let ex = SingleThreadedExecutor(ctx)
    for n in [talker, listener, probe] { ex.add_node(n) }
    let time = ctx.domain.time
    for i in 0..5 {
        p.publish(String(data: f"{i}"))
        time.advance(ros.ms(2 + i))
        ex.spin_all()
        time.advance(ros.ms(98 - i))
    }
    time.advance(ros.ms(500))
    ex.spin_all()
    ex.spin_all()
    assert_eq(metrics.len(), 2)
    let age = metrics[0]
    let period = metrics[1]
    assert_eq(age.measurement_source_name, "listener")
    assert_eq(age.metrics_source, "message_age")
    assert_eq(period.metrics_source, "message_period")
    assert_eq(age.unit, "ms")
    assert_eq(
        age.statistics.map(|d| d.data_type),
        [
            StatisticDataType.STATISTICS_DATA_TYPE_AVERAGE,
            StatisticDataType.STATISTICS_DATA_TYPE_MAXIMUM,
            StatisticDataType.STATISTICS_DATA_TYPE_MINIMUM,
            StatisticDataType.STATISTICS_DATA_TYPE_SAMPLE_COUNT,
            StatisticDataType.STATISTICS_DATA_TYPE_STDDEV,
        ]
    )
    assert_eq(value(age, StatisticDataType.STATISTICS_DATA_TYPE_SAMPLE_COUNT), 5.0)
    assert_eq(value(age, StatisticDataType.STATISTICS_DATA_TYPE_MINIMUM), 2.0)
    assert_eq(value(age, StatisticDataType.STATISTICS_DATA_TYPE_MAXIMUM), 6.0)
    assert_eq(value(age, StatisticDataType.STATISTICS_DATA_TYPE_AVERAGE), 4.0)
    assert_true(
        (value(age, StatisticDataType.STATISTICS_DATA_TYPE_STDDEV) - 2.0.sqrt()).abs() < 1e-9
    )
    assert_eq(value(period, StatisticDataType.STATISTICS_DATA_TYPE_SAMPLE_COUNT), 4.0)
    assert_eq(value(period, StatisticDataType.STATISTICS_DATA_TYPE_AVERAGE), 101.0)
    assert_eq(age.window_stop.sec - age.window_start.sec, 1)
    p.publish(String(data: "next"))
    time.advance(ros.ms(10))
    ex.spin_all()
    time.advance(ros.ms(990))
    ex.spin_all()
    ex.spin_all()
    assert_eq(metrics.len(), 4)
    assert_eq(value(metrics[2], StatisticDataType.STATISTICS_DATA_TYPE_SAMPLE_COUNT), 1.0)
    assert_eq(value(metrics[3], StatisticDataType.STATISTICS_DATA_TYPE_SAMPLE_COUNT), 1.0)
    assert_eq(metrics[2].window_start, age.window_stop)
    ctx.shutdown()
}

fn test_empty_window_reports_nan_and_zero_count() -> void {
    let ctx = fresh()
    let n = quiet(ctx, "idle")
    n.subscribe(
        String,
        "nothing",
        |m| null,
        topic_statistics: TopicStatisticsOptions(publish_period: 0.5)
    )
    var metrics: list[MetricsMessage] = []
    n.subscribe(MetricsMessage, "/statistics", |m| metrics.push(m))
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(n)
    ctx.domain.time.advance(ros.ms(500))
    ex.spin_all()
    ex.spin_all()
    assert_eq(metrics.len(), 2)
    let avg = value(metrics[0], StatisticDataType.STATISTICS_DATA_TYPE_AVERAGE)
    assert_true(avg != avg, "average is NaN")
    assert_eq(value(metrics[0], StatisticDataType.STATISTICS_DATA_TYPE_SAMPLE_COUNT), 0.0)
    ctx.shutdown()
}

fn test_node_default_options_and_validation() -> void {
    let ctx = fresh()
    let on = quiet(ctx, "on", stats: true)
    let off = quiet(ctx, "off")
    let a = on.subscribe(String, "a", |m| null)
    let b = on.subscribe(
        String,
        "b",
        |m| null,
        topic_statistics: TopicStatisticsOptions(TopicStatisticsState.DISABLE)
    )
    let c = off.subscribe(String, "c", |m| null)
    let d = off.subscribe(
        String,
        "d",
        |m| null,
        topic_statistics: TopicStatisticsOptions(publish_topic: "/my_stats")
    )
    assert_true(a.stats != null)
    assert_eq(b.stats, null)
    assert_eq(c.stats, null)
    assert_true(d.stats != null)
    assert_eq(on.count_publishers("/statistics"), 1)
    assert_eq(off.count_publishers("/my_stats"), 1)
    d.destroy()
    assert_eq(off.count_publishers("/my_stats"), 0)
    assert_throws(ValueError, || TopicStatisticsOptions(publish_period: 0.0))
    let opts = ros.NodeOptions(enable_topic_statistics: true, start_parameter_services: false)
    let via = Node("via", context: ctx, enable_rosout: false, options: opts)
    assert_true(via.subscribe(String, "e", |m| null).stats != null)
    ctx.shutdown()
}
