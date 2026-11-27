from std.core import Comparable, Printable
from std.time.duration import Duration

#: A reading of the monotonic clock, for measuring elapsed time.
#:
#: Its origin is arbitrary and differs between runs, so only compare it with
#: another `Instant` from the same process; it never moves backwards.
#:
#: ```
#: let start = Instant.now()
#: start.elapsed().is_negative()    # false
#: ```
pub class Instant: Comparable, Printable {
    let nanos: int

    #: Adopt a raw monotonic reading of `nanos` nanoseconds.
    #:
    #: For reconstructing a reading carried across a channel or checkpoint;
    #: use `Instant.now()` for a fresh one.
    pub fn init(self, nanos: int) { self.nanos = nanos }

    #: Read the monotonic clock.
    pub static fn now() -> Instant { return Instant(_mono_nanos()) }

    #: Return the raw monotonic reading in nanoseconds.
    pub fn to_nanos(self) -> int { return self.nanos }

    #: Return how long ago `self` was read.
    #:
    #: Never negative: the underlying clock never moves backwards.
    pub fn elapsed(self) -> Duration { return Duration(_mono_nanos() - self.nanos) }

    #: Return the span from `earlier` to `self`, negative when `earlier` is later.
    pub fn duration_since(self, earlier: Instant) -> Duration {
        return Duration(self.nanos - earlier.to_nanos())
    }

    #: Return the instant `duration` after `self`.
    pub fn plus(self, duration: Duration) -> Instant {
        return Instant(self.nanos + duration.to_nanos())
    }

    #: Return the instant `duration` before `self`.
    pub fn minus(self, duration: Duration) -> Instant {
        return Instant(self.nanos - duration.to_nanos())
    }

    #: Order two readings, the earlier one first.
    pub fn compare(self, other: Instant) -> int {
        if self.nanos < other.to_nanos() { return -1 }
        if self.nanos > other.to_nanos() { return 1 }
        return 0
    }

    #: Render the reading as `Instant(<nanos>ns)`.
    pub fn to_str(self) -> str { return f"Instant({self.nanos}ns)" }

    fn __sub__(self, other: Instant) -> Duration { return self.duration_since(other) }

    fn __eq__(self, other: any) -> bool {
        if not isinstance(other, Instant) { return false }
        return self.nanos == other.to_nanos()
    }

    fn __lt__(self, other: Instant) -> bool { return self.nanos < other.to_nanos() }

    fn __hash__(self) -> int { return hash(self.nanos) }

    fn __str__(self) -> str { return self.to_str() }
}

#: An accumulating timer that can be stopped, resumed, and split into laps.
#:
#: Unlike `Instant.elapsed` (one span), sums a total across several spans —
#: e.g. profiling a function called in a loop.
#:
#: ```
#: let watch = Stopwatch.start_new()
#: let first = watch.lap()
#: let second = watch.lap()
#: watch.laps().len()                          # 2
#: watch.elapsed().ge(first.add(second))       # true
#: ```
pub class Stopwatch: Printable {
    var started_at: Instant?
    var accumulated: Duration
    var splits: list[Duration]
    var lapped: Duration

    #: Create a stopwatch that is not running and reads zero.
    pub fn init(self) {
        self.started_at = null
        self.accumulated = Duration.zero()
        self.splits = []
        self.lapped = Duration.zero()
    }

    #: Create a stopwatch that is already running.
    pub static fn start_new() -> Stopwatch {
        let watch = Stopwatch()
        watch.start()
        return watch
    }

    #: Start counting, or keep counting if already running.
    pub fn start(self) -> void {
        if self.started_at is null { self.started_at = Instant.now() }
    }

    #: Stop counting and return the total elapsed so far.
    #:
    #: Stopping a stopped watch changes nothing and returns the same total.
    pub fn stop(self) -> Duration {
        let started = self.started_at
        if started is not null {
            self.accumulated = self.accumulated.add(started.elapsed())
            self.started_at = null
        }
        return self.accumulated
    }

    #: Return the total counted so far, whether running or stopped.
    pub fn elapsed(self) -> Duration {
        let started = self.started_at
        if started is null { return self.accumulated }
        return self.accumulated.add(started.elapsed())
    }

    #: Whether the stopwatch is currently counting.
    pub fn is_running(self) -> bool { return self.started_at is not null }

    #: Record a split and return the span since the previous lap.
    pub fn lap(self) -> Duration {
        let total = self.elapsed()
        let split = total.sub(self.lapped)
        self.lapped = total
        self.splits.push(split)
        return split
    }

    #: Return a copy of the splits recorded by `lap`, oldest first.
    pub fn laps(self) -> list[Duration] { return [split for split in self.splits] }

    #: Stop the stopwatch and clear the total and the laps.
    pub fn reset(self) -> void {
        self.started_at = null
        self.accumulated = Duration.zero()
        self.splits = []
        self.lapped = Duration.zero()
    }

    #: Return the total counted so far and restart from zero.
    pub fn restart(self) -> Duration {
        let total = self.elapsed()
        self.reset()
        self.start()
        return total
    }

    #: Render the current total the way `Duration.to_str` does.
    pub fn to_str(self) -> str { return self.elapsed().to_str() }

    fn __str__(self) -> str { return self.to_str() }
}

#: Pause this thread for `duration`, or return at once when it is not positive.
#:
#: The sleep is a lower bound: the scheduler decides when the thread runs again.
pub fn sleep(duration: Duration) -> void {
    if duration.to_nanos() <= 0 { return }
    _sleep_seconds(duration.to_seconds())
}

#: Run `action` and return its result together with how long it took.
#:
#: Duration comes from the monotonic clock, unaffected by wall-clock changes
#: during the call. An exception from `action` propagates and produces no duration.
#:
#: ```
#: let (value, spent) = timed(|| 6 * 7)
#: value                     # 42
#: spent.is_negative()       # false
#: ```
pub fn timed(action: fn() -> any) -> tuple[any, Duration] {
    let start = Instant.now()
    let result = action()
    return (result, start.elapsed())
}

fn _mono_nanos() -> int { return __prim__.time_mono() }

fn _sleep_seconds(seconds: float) -> void { __prim__.time_sleep(seconds) }
