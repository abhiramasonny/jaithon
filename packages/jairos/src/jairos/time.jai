#: ROS time: Duration, Time bound to a clock type, clocks with sim time overrides and time-jump
#: callbacks, Rate, and the injectable TimeSource every executor reads.
from std.isolate import Atomic
from std.time import monotonic_ns, realtime_ns, sleep_until_ns
from jairos.msg.builtin_interfaces import Time as TimeMsg, Duration as DurationMsg

const NS: int = 1_000_000_000

#: Which clock a `Time` was read from. Times of different clock types cannot be compared.
pub enum ClockType { UNINITIALIZED, ROS_TIME, SYSTEM_TIME, STEADY_TIME }

#: What a time jump changed: whether ROS time switched source.
pub enum ClockChange {
    ROS_TIME_NO_CHANGE,
    ROS_TIME_ACTIVATED,
    ROS_TIME_DEACTIVATED,
    SYSTEM_TIME_NO_CHANGE,
}

#: Raised when times of different clock types meet in arithmetic or comparison.
pub class ClockMismatchError extends TypeError {
    pub fn init(self, message: str) { super(message) }
}

fn _to_ns(value: any) -> int {
    if value is Duration { return value.nanoseconds }
    if value is int { return value * NS }
    if value is float { return int(value * 1e9) }
    throw TypeError(f"expected a Duration or seconds, got {type_of(value)}")
}

#: A signed span of time in nanoseconds.
pub class Duration {
    #: The span in nanoseconds.
    pub let nanoseconds: int

    #: `Duration(seconds: 1.5)` or `Duration(nanoseconds: 1500)`; both add up.
    pub fn init(self, seconds: float = 0.0, nanoseconds: int = 0) {
        self.nanoseconds = int(seconds * 1e9) + nanoseconds
    }

    #: A duration of `ns` nanoseconds.
    pub static fn from_ns(ns: int) -> Duration { return Duration(nanoseconds: ns) }

    #: Convert a `Duration`, an int of seconds or a float of seconds.
    pub static fn of(value: any) -> Duration { return Duration(nanoseconds: _to_ns(value)) }

    #: Read a `builtin_interfaces/Duration`.
    pub static fn from_msg(msg: any) -> Duration {
        return Duration(nanoseconds: msg.sec * NS + msg.nanosec)
    }

    #: The span in seconds.
    pub fn seconds(self) -> float { return float(self.nanoseconds) / 1e9 }

    #: Convert to `builtin_interfaces/Duration` (nanosec always non-negative).
    pub fn to_msg(self) -> DurationMsg {
        let sec = self.nanoseconds // NS
        return DurationMsg(sec: sec, nanosec: self.nanoseconds - sec * NS)
    }

    #: True for the zero duration, which QoS reads as infinite.
    pub fn is_zero(self) -> bool { return self.nanoseconds == 0 }

    fn __add__(self, other: Duration) -> Duration {
        return Duration(nanoseconds: self.nanoseconds + other.nanoseconds)
    }

    fn __sub__(self, other: Duration) -> Duration {
        return Duration(nanoseconds: self.nanoseconds - other.nanoseconds)
    }

    fn __mul__(self, factor: any) -> Duration {
        return Duration(nanoseconds: int(float(self.nanoseconds) * float(factor)))
    }

    fn __div__(self, factor: any) -> Duration {
        return Duration(nanoseconds: int(float(self.nanoseconds) / float(factor)))
    }

    fn __neg__(self) -> Duration { return Duration(nanoseconds: -self.nanoseconds) }

    fn __eq__(self, other: any) -> bool {
        return other is Duration and other.nanoseconds == self.nanoseconds
    }

    fn __lt__(self, other: Duration) -> bool { return self.nanoseconds < other.nanoseconds }

    fn __le__(self, other: Duration) -> bool { return self.nanoseconds <= other.nanoseconds }

    fn __hash__(self) -> int { return hash(self.nanoseconds) }

    fn __repr__(self) -> str { return f"Duration(nanoseconds={self.nanoseconds})" }

    fn __str__(self) -> str { return f"{self.seconds()}s" }
}

#: A point in time on one clock type, in nanoseconds since that clock's epoch.
pub class Time {
    #: Nanoseconds since the epoch of `clock_type`.
    pub let nanoseconds: int
    #: The clock this time was read from.
    pub let clock_type: ClockType

    #: `Time(seconds: 3, nanoseconds: 5, clock_type: ClockType.ROS_TIME)`.
    pub fn init(
        self,
        seconds: int = 0,
        nanoseconds: int = 0,
        clock_type: ClockType = ClockType.SYSTEM_TIME
    ) {
        if seconds * NS + nanoseconds < 0 { throw ValueError("Time cannot be negative") }
        self.nanoseconds = seconds * NS + nanoseconds
        self.clock_type = clock_type
    }

    #: Read a `builtin_interfaces/Time`.
    pub static fn from_msg(msg: any, clock_type: ClockType = ClockType.ROS_TIME) -> Time {
        return Time(msg.sec, msg.nanosec, clock_type)
    }

    #: Convert to `builtin_interfaces/Time`.
    pub fn to_msg(self) -> TimeMsg {
        let sec = self.nanoseconds // NS
        return TimeMsg(sec: sec, nanosec: self.nanoseconds - sec * NS)
    }

    #: `(seconds, nanoseconds)` as rclpy's `seconds_nanoseconds`.
    pub fn seconds_nanoseconds(self) -> (int, int) {
        let sec = self.nanoseconds // NS
        return (sec, self.nanoseconds - sec * NS)
    }

    #: The time in seconds as a float.
    pub fn seconds(self) -> float { return float(self.nanoseconds) / 1e9 }

    fn _same(self, other: Time) -> void {
        if other.clock_type != self.clock_type {
            throw ClockMismatchError(
                f"cannot combine times of different clocks: {self.clock_type} and {other.clock_type}"
            )
        }
    }

    fn __add__(self, d: Duration) -> Time {
        return Time(nanoseconds: self.nanoseconds + d.nanoseconds, clock_type: self.clock_type)
    }

    fn __sub__(self, other: any) -> any {
        if other is Duration {
            return Time(
                nanoseconds: self.nanoseconds - other.nanoseconds,
                clock_type: self.clock_type
            )
        }
        self._same(other)
        return Duration(nanoseconds: self.nanoseconds - other.nanoseconds)
    }

    fn __eq__(self, other: any) -> bool {
        if not other is Time { return false }
        self._same(other)
        return other.nanoseconds == self.nanoseconds
    }

    fn __lt__(self, other: Time) -> bool {
        self._same(other)
        return self.nanoseconds < other.nanoseconds
    }

    fn __le__(self, other: Time) -> bool {
        self._same(other)
        return self.nanoseconds <= other.nanoseconds
    }

    fn __hash__(self) -> int { return hash(self.nanoseconds) }

    fn __repr__(self) -> str {
        return f"Time(nanoseconds={self.nanoseconds}, clock_type={self.clock_type})"
    }
}

#: The source every clock and executor reads: the real clocks, or a manual time that only moves
#: when told to, so tests and replays run exactly. A manual source is shared by every isolate it is
#: sent to.
pub class TimeSource {
    let manual: Atomic?

    #: The real clocks (the default).
    pub fn init(self, manual: Atomic? = null) { self.manual = manual }

    #: A manual source starting at `start_ns`; steady and system time both read it.
    pub static fn manual_at(start_ns: int = 1_000_000_000) -> TimeSource {
        return TimeSource(Atomic(start_ns))
    }

    #: True when time only moves through `advance` and `set`.
    pub fn is_manual(self) -> bool { return self.manual != null }

    #: Monotonic nanoseconds.
    pub fn steady_ns(self) -> int {
        let m = self.manual
        if m != null { return m.load() }
        return monotonic_ns()
    }

    #: Wall clock nanoseconds since the Unix epoch.
    pub fn system_ns(self) -> int {
        let m = self.manual
        if m != null { return m.load() }
        return realtime_ns()
    }

    #: Move a manual source forward by `d` (a Duration or seconds).
    pub fn advance(self, d: any) -> void {
        let m = self.manual
        if m == null { throw RuntimeError("advance() needs a manual TimeSource") }
        m.add(_to_ns(d))
    }

    #: Set a manual source to `ns`.
    pub fn set(self, ns: int) -> void {
        let m = self.manual
        if m == null { throw RuntimeError("set() needs a manual TimeSource") }
        m.store(ns)
    }

    #: Wait until the steady clock reaches `target_ns`; a manual source returns at once.
    pub fn sleep_until(self, target_ns: int) -> void {
        if self.manual == null { sleep_until_ns(target_ns) }
    }
}

#: Which jumps a jump callback wants: forward by at least `min_forward`, backward by at least
#: `min_backward` (zero disables either), and ROS time switching on or off.
pub class JumpThreshold {
    pub let min_forward_ns: int
    pub let min_backward_ns: int
    pub let on_clock_change: bool

    pub fn init(self, min_forward: any = 0, min_backward: any = 0, on_clock_change: bool = true) {
        self.min_forward_ns = _to_ns(min_forward)
        self.min_backward_ns = -abs(_to_ns(min_backward))
        self.on_clock_change = on_clock_change
    }
}

#: What `post_jump` receives: the change kind and the signed jump.
pub class TimeJump {
    pub let clock_change: ClockChange
    pub let delta: Duration

    pub fn init(self, clock_change: ClockChange, delta: Duration) {
        self.clock_change = clock_change
        self.delta = delta
    }
}

#: A registered pair of jump callbacks; pass it to `Clock.remove_jump_callback`.
pub class JumpHandle {
    pub let threshold: JumpThreshold
    pub let pre: any
    pub let post: any

    pub fn init(self, threshold: JumpThreshold, pre: any, post: any) {
        self.threshold = threshold
        self.pre = pre
        self.post = post
    }
}

#: A clock of one type. A ROS clock reads system time until a time source (sim time) overrides it.
pub class Clock {
    #: ROS_TIME, SYSTEM_TIME or STEADY_TIME.
    pub let clock_type: ClockType
    #: The injected time source.
    pub let source: TimeSource
    var override_active: bool
    var override_ns: int
    var handlers: list[JumpHandle]
    #: Called before reading an overridden ROS time, to apply pending time samples.
    pub var feeder: any
    var feeding: bool

    pub fn init(self, clock_type: ClockType = ClockType.SYSTEM_TIME, source: TimeSource? = null) {
        if clock_type == ClockType.UNINITIALIZED { throw ValueError("a Clock needs a clock type") }
        self.clock_type = clock_type
        self.source = source ?? TimeSource()
        self.override_active = false
        self.override_ns = 0
        self.handlers = []
        self.feeder = null
        self.feeding = false
    }

    #: The current time on this clock.
    pub fn now(self) -> Time {
        return Time(nanoseconds: self.now_ns(), clock_type: self.clock_type)
    }

    #: The current time in nanoseconds.
    pub fn now_ns(self) -> int {
        if self.clock_type == ClockType.STEADY_TIME { return self.source.steady_ns() }
        if self.override_active {
            if self.feeder != null and not self.feeding {
                self.feeding = true
                try {
                    self.feeder()
                } finally {
                    self.feeding = false
                }
            }
            return self.override_ns
        }
        return self.source.system_ns()
    }

    #: True when this ROS clock reads an override (sim time).
    pub fn ros_time_is_active(self) -> bool { return self.override_active }

    #: Register `pre_jump()` and `post_jump(TimeJump)` for jumps that pass `threshold`.
    pub fn add_jump_callback(
        self,
        threshold: JumpThreshold,
        pre: any = null,
        post: any = null
    ) -> JumpHandle {
        if self.clock_type != ClockType.ROS_TIME and self.clock_type != ClockType.SYSTEM_TIME {
            throw ValueError("jump callbacks need a ROS or system clock")
        }
        let h = JumpHandle(threshold, pre, post)
        self.handlers.push(h)
        return h
    }

    #: Unregister a handle returned by `add_jump_callback`.
    pub fn remove_jump_callback(self, handle: JumpHandle) -> void {
        self.handlers = self.handlers.filter(|h| id(h) != id(handle))
    }

    fn _pre_jump(self, change: ClockChange, delta: int) -> list[JumpHandle] {
        var chosen: list[JumpHandle] = []
        for h in self.handlers {
            let t = h.threshold
            if change != ClockChange.ROS_TIME_NO_CHANGE {
                if t.on_clock_change { chosen.push(h) }
            } elif t.min_forward_ns > 0 and delta >= t.min_forward_ns {
                chosen.push(h)
            } elif t.min_backward_ns < 0 and delta <= t.min_backward_ns {
                chosen.push(h)
            }
        }
        for h in chosen { if h.pre != null { h.pre() } }
        return chosen
    }

    fn _post_jump(self, chosen: list[JumpHandle], change: ClockChange, delta: int) -> void {
        let jump = TimeJump(change, Duration(nanoseconds: delta))
        for h in chosen { if h.post != null { h.post(jump) } }
    }

    #: Turn the override on (`true`) or off; fires clock-change jump callbacks.
    pub fn set_ros_time_override_enabled(self, enabled: bool) -> void {
        if self.clock_type != ClockType.ROS_TIME {
            throw ValueError("only a ROS clock takes an override")
        }
        if enabled == self.override_active { return }
        let before = self.now_ns()
        let change = if enabled {
            ClockChange.ROS_TIME_ACTIVATED
        } else {
            ClockChange.ROS_TIME_DEACTIVATED
        }
        let after = if enabled { self.override_ns } else { self.source.system_ns() }
        let chosen = self._pre_jump(change, after - before)
        self.override_active = enabled
        self._post_jump(chosen, change, after - before)
    }

    #: Set the override time; fires jump callbacks when the override is active.
    pub fn set_ros_time_override(self, ns: int) -> void {
        if self.clock_type != ClockType.ROS_TIME {
            throw ValueError("only a ROS clock takes an override")
        }
        if not self.override_active {
            self.override_ns = ns
            return
        }
        let delta = ns - self.override_ns
        let chosen = self._pre_jump(ClockChange.ROS_TIME_NO_CHANGE, delta)
        self.override_ns = ns
        self._post_jump(chosen, ClockChange.ROS_TIME_NO_CHANGE, delta)
    }

    #: Sleep until this clock reads `until` (a Time or nanoseconds). A ROS clock under an override
    #: waits for the override to advance, which needs another isolate spinning the time source.
    #: Returns false when `cancel()` turns true first.
    pub fn sleep_until(self, until: any, cancel: any = null) -> bool {
        let target = if until is Time { until.nanoseconds } else { until }
        loop {
            if cancel != null and cancel() { return false }
            let now = self.now_ns()
            if now >= target { return true }
            if self.clock_type == ClockType.ROS_TIME and self.override_active or
                self.source.is_manual() {
                sleep_until_ns(monotonic_ns() + 1_000_000)
            } else {
                let step = min(target - now, 50_000_000)
                sleep_until_ns(monotonic_ns() + step)
            }
        }
        return true
    }

    #: Sleep for `d` (a Duration or seconds) on this clock.
    pub fn sleep_for(self, d: any, cancel: any = null) -> bool {
        return self.sleep_until(self.now_ns() + _to_ns(d), cancel)
    }
}

#: A loop rate on a clock: `sleep()` waits for the next period boundary and skips missed ones.
pub class Rate {
    pub let period_ns: int
    let clock: Clock
    var next: int

    #: `Rate(10.0)` ticks ten times a second on `clock` (steady by default).
    pub fn init(self, hz: float, clock: Clock? = null) {
        if hz <= 0.0 { throw ValueError(f"Rate(): hz must be positive, got {hz}") }
        self.period_ns = int(1e9 / hz)
        self.clock = clock ?? Clock(ClockType.STEADY_TIME)
        self.next = self.clock.now_ns() + self.period_ns
    }

    #: Wait for the next tick.
    pub fn sleep(self) -> void {
        self.clock.sleep_until(self.next)
        let now = self.clock.now_ns()
        self.next += self.period_ns
        if self.next <= now { self.next = now + self.period_ns }
    }

    #: Restart the schedule one period from now.
    pub fn reset(self) -> void { self.next = self.clock.now_ns() + self.period_ns }
}

#: The period of a frequency: `hz(200)` is 5 ms.
pub fn hz(frequency: float) -> Duration {
    if frequency <= 0.0 { throw ValueError(f"hz(): frequency must be positive, got {frequency}") }
    return Duration(nanoseconds: int(1e9 / frequency))
}

#: `ms(5)` is five milliseconds.
pub fn ms(n: float) -> Duration { return Duration(nanoseconds: int(n * 1e6)) }

#: `sec(1.5)` is one and a half seconds.
pub fn sec(n: float) -> Duration { return Duration(seconds: n) }

#: Nanoseconds of a Duration, an int of seconds or a float of seconds.
pub fn to_ns(value: any) -> int { return _to_ns(value) }
