#: Nanosecond clocks and drift-free periodic loops.
from std.core import Printable

#: Read the raw monotonic clock in nanoseconds.
#:
#: It never goes backwards and ignores clock adjustments (`mach_absolute_time`
#: on macOS, `CLOCK_MONOTONIC_RAW` on Linux). The origin is arbitrary, but the
#: same on every process of one boot, so readings can be compared across
#: processes on one machine.
pub fn monotonic_ns() -> int { return __prim__.time_monotonic_ns() }

#: Read the wall clock in nanoseconds since the Unix epoch.
#:
#: It can jump backwards; use `monotonic_ns` to measure elapsed time.
pub fn realtime_ns() -> int { return __prim__.time_wall() }

#: Sleep until `monotonic_ns()` reaches `target` and return how late it woke, in nanoseconds.
#:
#: Sleeps in the kernel until 100 microseconds before the deadline, then spins,
#: so the wake is within a few microseconds on an idle machine at the cost of
#: up to 100 microseconds of busy CPU per call. A target in the past returns at
#: once with the positive lateness.
pub fn sleep_until_ns(target: int) -> int { return __prim__.time_sleep_until_ns(target) }

#: A fixed-frequency loop timer with deadlines that do not drift.
#:
#: Each `sleep` waits for the next multiple of the period from the start, not
#: for a period after the previous wake, so lateness never accumulates. If a
#: tick is missed by more than a whole period the schedule restarts from now
#: instead of firing a burst to catch up.
#:
#: ```
#: let rate = Rate(1000.0)
#: for _i in 0..3 { rate.sleep() }
#: rate.period_ns()               # 1000000
#: ```
pub class Rate: Printable {
    let period: int
    var next: int
    var misses: int

    #: Start a timer ticking `hz` times a second, first tick one period from now.
    pub fn init(self, hz: float) {
        if hz <= 0.0 { throw ValueError(f"Rate(): hz must be positive, got {hz}") }
        self.period = int(1000000000.0 / hz)
        self.next = monotonic_ns() + self.period
        self.misses = 0
    }

    #: Wait for the next tick and return how late it was in nanoseconds.
    pub fn sleep(self) -> int {
        let late = sleep_until_ns(self.next)
        if late > self.period {
            self.misses += 1
            self.next = monotonic_ns() + self.period
        } else {
            self.next += self.period
        }
        return late
    }

    #: The tick period in nanoseconds.
    pub fn period_ns(self) -> int { return self.period }

    #: How many ticks were missed by a whole period or more.
    pub fn missed(self) -> int { return self.misses }

    #: Restart the schedule, first tick one period from now.
    pub fn reset(self) -> void {
        self.next = monotonic_ns() + self.period
        self.misses = 0
    }

    #: Render the timer as `Rate(<period>ns)`.
    pub fn to_str(self) -> str { return f"Rate({self.period}ns)" }

    fn __str__(self) -> str { return self.to_str() }
}
