#: Subscription topic statistics as in rclcpp (Jazzy): message age and message period in milliseconds,
#: published as `statistics_msgs/MetricsMessage` on `/statistics` once per window.
from .qos import QoS
from .time import to_ns
from jairos.msg.statistics_msgs import MetricsMessage, StatisticDataPoint, StatisticDataType
from jairos.msg.builtin_interfaces import Time as StampMsg

#: Whether a subscription collects statistics: as its node says, or forced on or off.
pub enum TopicStatisticsState { NODE_DEFAULT, ENABLE, DISABLE }

#: rclcpp's `SubscriptionOptions::TopicStatisticsOptions`. The window is the publish period: every
#: `publish_period` the two metrics are published and the measurements start over.
pub class TopicStatisticsOptions {
    pub let state: TopicStatisticsState
    pub let publish_topic: str
    #: Seconds (or a `Duration`); must be greater than zero.
    pub let publish_period: any
    pub let qos: QoS

    pub fn init(
        self,
        state: TopicStatisticsState = TopicStatisticsState.ENABLE,
        publish_topic: str = "/statistics",
        publish_period: any = 1.0,
        qos: QoS? = null
    ) {
        if to_ns(publish_period) <= 0 {
            throw ValueError(
                f"topic statistics publish_period must be greater than 0, got {publish_period}"
            )
        }
        self.state = state
        self.publish_topic = publish_topic
        self.publish_period = publish_period
        self.qos = qos ?? QoS(10)
    }
}

#: Running mean, extremes and population standard deviation of one metric over the window.
pub class Moving {
    pub var count: int
    pub var mean: float
    pub var low: float
    pub var high: float
    var m2: float

    pub fn init(self) { self.reset() }

    #: Start the window over.
    pub fn reset(self) -> void {
        self.count = 0
        self.mean = 0.0
        self.low = 0.0
        self.high = 0.0
        self.m2 = 0.0
    }

    #: Add one sample.
    pub fn add(self, x: float) -> void {
        self.count += 1
        if self.count == 1 {
            self.low = x
            self.high = x
        } else {
            if x < self.low { self.low = x }
            if x > self.high { self.high = x }
        }
        let d = x - self.mean
        self.mean += d / float(self.count)
        self.m2 += d * (x - self.mean)
    }

    #: The population standard deviation (NaN without samples).
    pub fn stddev(self) -> float {
        if self.count == 0 { return float("nan") }
        return (self.m2 / float(self.count)).sqrt()
    }

    #: The window as `StatisticDataPoint`s in rclcpp's order: average, maximum, minimum, sample
    #: count, standard deviation (NaN for the first four values without samples).
    pub fn points(self) -> list[StatisticDataPoint] {
        let none = self.count == 0
        let nan = float("nan")
        return [StatisticDataPoint(StatisticDataType.STATISTICS_DATA_TYPE_AVERAGE, if none {
            nan
        } else {
            self.mean
        }), StatisticDataPoint(StatisticDataType.STATISTICS_DATA_TYPE_MAXIMUM, if none {
            nan
        } else {
            self.high
        }), StatisticDataPoint(StatisticDataType.STATISTICS_DATA_TYPE_MINIMUM, if none {
            nan
        } else {
            self.low
        }), StatisticDataPoint(StatisticDataType.STATISTICS_DATA_TYPE_SAMPLE_COUNT, float(self.count)), StatisticDataPoint(StatisticDataType.STATISTICS_DATA_TYPE_STDDEV, self.stddev())]
    }
}

fn _stamp(ns: int) -> any { return StampMsg(ns // 1_000_000_000, ns % 1_000_000_000) }

#: The statistics of one subscription: fed by the subscription after each callback, published by a
#: timer of its node.
pub class SubscriptionStatistics {
    pub let node_name: str
    pub let age: Moving
    pub let period: Moving
    pub let publisher: any
    pub var timer: any
    var last: int
    var window_start: int
    let clock: any

    pub fn init(self, node: any, options: TopicStatisticsOptions) {
        self.node_name = node.get_name()
        self.age = Moving()
        self.period = Moving()
        self.last = -1
        self.clock = node.rt.domain.time
        self.window_start = self.clock.system_ns()
        self.publisher = node.publisher(MetricsMessage, options.publish_topic, qos: options.qos)
        self.timer = node.every(options.publish_period, self.publish)
    }

    #: Count one message published at system time `source_ns` (0 when unknown) and received at
    #: `now_ns`.
    pub fn record(self, source_ns: int, now_ns: int) -> void {
        if source_ns > 0 and now_ns > 0 { self.age.add(float(now_ns - source_ns) / 1e6) }
        if self.last >= 0 { self.period.add(float(now_ns - self.last) / 1e6) }
        self.last = now_ns
    }

    #: The two metrics messages of the current window.
    pub fn messages(self, window_end: int) -> list[MetricsMessage] {
        var out: list[MetricsMessage] = []
        for (name, m) in [("message_age", self.age), ("message_period", self.period)] {
            out.push(
                MetricsMessage(
                    self.node_name,
                    name,
                    "ms",
                    _stamp(self.window_start),
                    _stamp(window_end),
                    m.points()
                )
            )
        }
        return out
    }

    #: Publish the window and start a new one (the timer callback).
    pub fn publish(self) -> void {
        let end = self.clock.system_ns()
        for msg in self.messages(end) { self.publisher.publish(msg) }
        self.age.reset()
        self.period.reset()
        self.window_start = end
    }

    #: Stop publishing.
    pub fn destroy(self) -> void {
        self.timer.cancel()
        self.publisher.destroy()
    }
}
