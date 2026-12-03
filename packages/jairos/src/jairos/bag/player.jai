#: Playback timing for a bag with no publishing or sleeping: the caller passes the time and gets the messages and `/clock`
#: values due. Rate, start offset, looping, pause, step and seek are handled here.
from jairos.bag.bag import BagReader, BagMessage, BagMessages
from jairos.msg.builtin_interfaces import Time
from jairos.msg.rosgraph_msgs import Clock

let _MAX_TIME = 9223372036854775807

#: Something to publish: a recorded message (`kind` `"message"`) or a `/clock` value (`kind` `"clock"`, `bag_time` is
#: the simulated time in nanoseconds).
pub class PlayEvent {
    pub let kind: str
    pub let bag_time: int
    pub let message: BagMessage?

    fn init(self, kind: str, bag_time: int, message: BagMessage? = null) {
        self.kind = kind
        self.bag_time = bag_time
        self.message = message
    }

    #: The `rosgraph_msgs/msg/Clock` for a clock event.
    pub fn clock_message(self) -> Clock {
        return Clock(Time(self.bag_time // 1000000000, self.bag_time % 1000000000))
    }
}

#: Drives playback of one bag.
#:
#: ```
#: let player = Player(BagReader("/tmp/demo_bag"), rate: 2.0, clock_hz: 100.0)
#: player.start(now_ns)
#: for event in player.poll(now_ns) { publish(event) }
#: ```
pub class Player {
    pub let bag: BagReader
    pub let topics: list[str]?
    pub let begin: int
    pub let finish: int
    pub let repeat: bool
    pub let clock_period: int
    var rate: float
    var stream: BagMessages
    var head: BagMessage?
    var anchor_wall: int
    var anchor_bag: int
    var paused: bool
    var started: bool
    var done: bool
    var next_clock: int
    var plays: int

    #: Prepare to play `bag`. `rate` scales time, `start_offset` (ns) skips that much of the bag, `repeat` starts over
    #: at the end, `clock_hz` above zero adds `/clock` events, and `duration` (ns) or `until` (ns since the epoch) cut the
    #: bag short.
    pub fn init(
        self,
        bag: BagReader,
        topics: list[str]? = null,
        rate: float = 1.0,
        start_offset: int = 0,
        repeat: bool = false,
        clock_hz: float = 0.0,
        duration: int = -1,
        until: int = -1,
        start_paused: bool = false
    ) {
        if rate <= 0.0 { throw ValueError(f"playback rate must be positive, got {rate}") }
        self.bag = bag
        self.topics = topics
        self.rate = rate
        self.repeat = repeat
        self.clock_period = if clock_hz > 0.0 { int(1000000000.0 / clock_hz) } else { 0 }
        self.begin = bag.start_time() + start_offset
        var last = bag.end_time()
        if duration >= 0 and self.begin + duration < last { last = self.begin + duration }
        if until >= 0 and until < last { last = until }
        self.finish = last
        self.paused = start_paused
        self.started = false
        self.done = false
        self.anchor_wall = 0
        self.anchor_bag = self.begin
        self.next_clock = 0
        self.plays = 0
        self.stream = bag.messages(topics, self.begin, last + 1)
        self.head = self.stream.next()
        if self.head is null { self.done = true }
    }

    #: Start the clock at wall time `now`.
    pub fn start(self, now: int) -> void {
        self.started = true
        self.anchor_wall = now
        self.anchor_bag = self.begin
        self.next_clock = now
    }

    #: The playback rate.
    pub fn get_rate(self) -> float { return self.rate }

    #: Whether playback is paused.
    pub fn is_paused(self) -> bool { return self.paused }

    #: Whether every message has been played and `repeat` is off.
    pub fn is_done(self) -> bool { return self.done }

    #: How many times the bag has started over.
    pub fn loops(self) -> int { return self.plays }

    #: The bag time playback has reached at wall time `now`.
    pub fn bag_time(self, now: int) -> int {
        if self.paused or not self.started { return self.anchor_bag }
        return self.anchor_bag + int(float(now - self.anchor_wall) * self.rate)
    }

    fn _wall_of(self, bag_time: int) -> int {
        return self.anchor_wall + int(float(bag_time - self.anchor_bag) / self.rate)
    }

    #: Wall time of the next event, or null when paused or done. A caller sleeps until then.
    pub fn next_wall(self) -> int? {
        if self.paused or self.done or not self.started { return null }
        var due = if self.head is not null { self._wall_of(self.head.log_time) } else { _MAX_TIME }
        if self.clock_period > 0 and self.next_clock < due { due = self.next_clock }
        return due
    }

    fn _restart(self, at_wall: int) -> bool {
        self.stream = self.bag.messages(self.topics, self.begin, self.finish + 1)
        self.head = self.stream.next()
        if self.head is null {
            self.done = true
            return false
        }
        self.plays += 1
        self.anchor_wall = at_wall
        self.anchor_bag = self.begin
        return true
    }

    fn _advance(self, played_wall: int) -> void {
        self.head = self.stream.next()
        if self.head is null and not (self.repeat and self._restart(played_wall)) {
            self.done = true
        }
    }

    #: Every event due by wall time `now`, in order.
    pub fn poll(self, now: int) -> list[PlayEvent] {
        var out: list[PlayEvent] = []
        if self.paused or self.done or not self.started { return out }
        loop {
            if self.done { break }
            let message_wall = self._wall_of(self.head.log_time)
            let clock_due = self.clock_period > 0 and self.next_clock <= message_wall
            if clock_due {
                if self.next_clock > now { break }
                out.push(
                    PlayEvent(
                        "clock",
                        self.anchor_bag + int(float(self.next_clock - self.anchor_wall) * self.rate)
                    )
                )
                self.next_clock += self.clock_period
            } else {
                if message_wall > now { break }
                let m = self.head
                out.push(PlayEvent("message", m.log_time, m))
                self._advance(message_wall)
            }
        }
        return out
    }

    #: Pause at wall time `now`.
    pub fn pause(self, now: int) -> void {
        if self.paused { return }
        self.anchor_bag = self.bag_time(now)
        self.paused = true
    }

    #: Resume at wall time `now`, continuing from the bag time where playback paused.
    pub fn resume(self, now: int) -> void {
        if not self.paused { return }
        self.paused = false
        self.anchor_wall = now
        self.next_clock = now
        if not self.started { self.start(now) }
    }

    #: Pause when playing and resume when paused.
    pub fn toggle(self, now: int) -> void {
        if self.paused { self.resume(now) } else { self.pause(now) }
    }

    #: Change the rate at wall time `now` without a jump in bag time.
    pub fn set_rate(self, rate: float, now: int) -> void {
        if rate <= 0.0 { throw ValueError(f"playback rate must be positive, got {rate}") }
        self.anchor_bag = self.bag_time(now)
        self.anchor_wall = now
        self.rate = rate
    }

    #: Play the next message at once, whatever the clock says (the keyboard "play next"). Playback continues from there.
    pub fn step(self, now: int) -> PlayEvent? {
        if self.done { return null }
        let m = self.head
        self.anchor_bag = m.log_time
        self.anchor_wall = now
        self._advance(now)
        return PlayEvent("message", m.log_time, m)
    }

    #: Jump to bag time `bag_time` (clamped into the bag) at wall time `now`.
    pub fn seek(self, bag_time: int, now: int) -> void {
        var target = bag_time
        if target < self.begin { target = self.begin }
        if target > self.finish { target = self.finish }
        self.stream = self.bag.messages(self.topics, target, self.finish + 1)
        self.head = self.stream.next()
        self.done = self.head is null
        self.anchor_bag = target
        self.anchor_wall = now
        self.next_clock = now
        self.started = true
    }

    #: Play to the end by calling `sleep(ns)` until each event is due, passing each to `handle`. `now()` reads the
    #: wall clock in nanoseconds. Returns when done (never, with `repeat`).
    pub fn run(
        self,
        handle: fn(PlayEvent) -> void,
        now: fn() -> int,
        sleep: fn(int) -> void
    ) -> void {
        if not self.started { self.start(now()) }
        while not self.done {
            let t = now()
            for event in self.poll(t) { handle(event) }
            let due = self.next_wall()
            if due is null { break }
            let wait = due - now()
            if wait > 0 { sleep(wait) }
        }
    }
}
