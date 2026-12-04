#: The injectable clock and the tree's wake-up signal. Nothing here uses threads: `waitFor` sleeps on the clock
#: until the signal is set or the nearest scheduled deadline passes, which stands in for upstream's timer thread.
from std.time import monotonic_ns, sleep, Duration

#: Time source. The default reads the monotonic clock and really sleeps; tests use `ManualClock`.
pub class Clock {
    pub fn init(self) { }

    pub fn nowNs(self) -> int { return monotonic_ns() }

    pub fn sleepUntil(self, targetNs: int) -> void {
        let remaining = targetNs - monotonic_ns()
        if remaining > 0 { sleep(Duration(remaining)) }
    }
}

#: A clock that only moves when told to (or when something sleeps on it).
pub class ManualClock extends Clock {
    pub var current: int

    pub fn init(self, start: int = 0) { self.current = start }

    pub fn nowNs(self) -> int { return self.current }

    pub fn advanceMs(self, ms: int) -> void { self.current += ms * 1000000 }

    pub fn sleepUntil(self, targetNs: int) -> void {
        if targetNs > self.current { self.current = targetNs }
    }
}

var activeClock: Clock = Clock()

#: Replace the clock used by timing nodes and by `Tree.sleep` (pass `Clock()` to restore the default).
pub fn setClock(clock: Clock) -> void { activeClock = clock }

pub fn currentClock() -> Clock { return activeClock }

pub fn nowNs() -> int { return activeClock.nowNs() }

#: One-slot signal that wakes `tickWhileRunning`, plus deadlines that fire it when they pass.
pub class WakeUpSignal {
    pub var ready: bool
    pub var deadlines: dict[int, int]
    pub var nextId: int

    pub fn init(self) {
        self.ready = false
        self.deadlines = {}
        self.nextId = 1
    }

    pub fn emitSignal(self) -> void { self.ready = true }

    #: Fire the signal when the clock reaches `deadlineNs`; returns an id for `cancel`.
    pub fn schedule(self, deadlineNs: int) -> int {
        let id = self.nextId
        self.nextId += 1
        self.deadlines[id] = deadlineNs
        return id
    }

    pub fn cancel(self, id: int) -> void {
        if self.deadlines.has(id) { self.deadlines.remove(id) }
    }

    pub fn fireDue(self) -> void {
        let now = nowNs()
        for id in list(self.deadlines.keys()) {
            if self.deadlines[id] <= now {
                self.deadlines.remove(id)
                self.ready = true
            }
        }
    }

    #: True if the signal was (or became) set within `ms`; the flag is consumed.
    pub fn waitFor(self, ms: int) -> bool {
        self.fireDue()
        if not self.ready and ms > 0 {
            var target = nowNs() + ms * 1000000
            for id in self.deadlines.keys() {
                if self.deadlines[id] < target { target = self.deadlines[id] }
            }
            activeClock.sleepUntil(target)
            self.fireDue()
        }
        let result = self.ready
        self.ready = false
        return result
    }
}
