#: Timers on the three clocks: a ROS-time timer, a wall (steady) timer with TimerInfo, a one-shot
#: that cancels itself, and a Rate loop. Ends after about one second.
#:     ./jaithon run packages/jairos/examples/timer_demo.jai
import jairos as ros
from jairos import Node, Timer, TimerInfo, SingleThreadedExecutor

class Ticker extends Node {
    pub var fast_ticks: int
    var once: Timer?

    fn init(self) {
        super.init("ticker")
        self.fast_ticks = 0
        self.every(ros.hz(10), self.on_fast)
        self.create_wall_timer(ros.ms(250), self.on_wall)
        self.once = self.every(ros.ms(500), self.on_once)
        self.every(ros.ms(300), self.on_info, info: true)
    }

    fn on_fast(self) -> void { self.fast_ticks += 1 }

    fn on_wall(self) -> void {
        self.get_logger().info(f"wall timer: {self.fast_ticks} fast ticks so far")
    }

    fn on_once(self) -> void {
        self.get_logger().info("one-shot fired; cancelling it")
        let t = self.once
        if t != null { t.cancel() }
    }

    fn on_info(self, info: TimerInfo) -> void {
        let late_us = (info.actual_call_time - info.expected_call_time) // 1000
        self.get_logger().info(f"timer with info: {late_us} us late")
    }
}

ros.init()
let node = Ticker()
let ex = SingleThreadedExecutor()
ex.add_node(node)
let stop = node.get_clock().now() + ros.sec(1.05)
while node.get_clock().now() < stop { ex.spin_once(0.1) }
node.get_logger().info(f"{node.fast_ticks} ticks at 10 Hz in about one second")
let rate = node.create_rate(20.0)
for _i in 0..5 { rate.sleep() }
node.get_logger().info("rate loop done")
ros.shutdown()
