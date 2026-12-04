#: A single-threaded uORB for the sensor port: device nodes with PX4's queue and generation semantics
#: (uORBDeviceNode::copy, Subscription::update), callback gating and work queues drained in priority order.
from std.time import monotonic_ns

#: Work queue priorities of PX4's SITL build (`rate_ctrl`, `nav_and_controllers`, `INS0`).
pub const WQ_RATE_CTRL: int = 0
pub const WQ_NAV: int = -13
pub const WQ_INS0: int = -14

const MASK32: int = 0xFFFFFFFF

#: One topic instance: the queued messages, the generation counter and the registered callbacks.
pub class Topic {
    pub var name: str
    pub var instance: int
    pub var queue: int
    pub var gen: int
    pub var data: list[any]
    pub var advertised: bool
    pub var valid: bool
    pub var callbacks: list[CallbackSub]

    pub fn init(self, name: str, instance: int, queue: int) {
        self.name = name
        self.instance = instance
        self.queue = queue
        self.gen = 0
        self.data = []
        for _ in 0..queue { self.data.push(null) }
        self.advertised = false
        self.valid = false
        self.callbacks = []
    }
}

#: A PX4 work item: `run` is the module's `Run()`.
pub class Work {
    pub var bus: Bus
    pub var prio: int
    pub var queued: bool
    pub var deadline: int
    #: Whether the item is in the bus's timer list.
    pub var timed: bool

    pub fn init(self, bus: Bus, prio: int) {
        self.bus = bus
        self.prio = prio
        self.queued = false
        self.deadline = 0
        self.timed = false
    }

    pub fn run(self) -> void { }

    #: `ScheduleNow()`.
    pub fn schedule_now(self) -> void { self.bus.schedule(self) }

    #: `ScheduleDelayed(us)`: replaces any pending call.
    pub fn schedule_delayed(self, us: int) -> void { self.bus.timer(self, self.bus.now + us) }
}

#: The clock, the topics and the work queues.
pub class Bus {
    pub var now: int
    pub var topics: dict[str, Topic]
    pub var queue: list[Work]
    pub var timers: list[Work]
    pub var published: list[Topic]
    #: When not null, every publication as (topic, message).
    pub var log: list[tuple[Topic, any]]?
    #: When not null, wall nanoseconds spent in each work item's `run`, by work item.
    pub var profile_ns: dict[str, int]?

    pub fn init(self) {
        self.profile_ns = null
        self.now = 0
        self.topics = {}
        self.queue = []
        self.timers = []
        self.published = []
        self.log = null
    }

    #: The node of `name` instance `instance`, or null before it exists.
    pub fn find(self, name: str, instance: int) -> Topic? {
        return self.topics.get(f"{name}#{instance}")
    }

    #: Create (if needed) and advertise instance `instance`.
    pub fn advertise(self, name: str, instance: int, queue: int) -> Topic {
        let key = f"{name}#{instance}"
        var t = self.topics.get(key)
        if t is null {
            let n = Topic(name, instance, queue)
            self.topics[key] = n
            t = n
        }
        let tt: Topic = t
        tt.advertised = true
        return tt
    }

    #: Advertise the first free instance (`PublicationMulti`).
    pub fn advertise_multi(self, name: str, queue: int) -> Topic {
        var i = 0
        while i < 4 {
            let t = self.find(name, i)
            if t is null or not t.advertised { return self.advertise(name, i, queue) }
            i += 1
        }
        return self.advertise(name, 3, queue)
    }

    #: Number of advertised instances of `name` (`orb_group_count`).
    pub fn group_count(self, name: str) -> int {
        var n = 0
        for i in 0..4 {
            let t = self.find(name, i)
            if t is not null and t.advertised { n += 1 }
        }
        return n
    }

    #: `DeviceNode::write`: queue the message, bump the generation, call the callbacks.
    pub fn publish(self, t: Topic, msg: any) -> void {
        let g = t.gen
        t.gen = g + 1
        t.data[if t.queue > 1 {
            g % t.queue
        } else {
            0
        }] = msg
        self.published.push(t)
        let lg = self.log
        if lg is not null { lg.push((t, msg)) }
        for c in t.callbacks { c.call(g + 1) }
        t.valid = true
    }

    pub fn schedule(self, w: Work) -> void {
        if not w.queued {
            w.queued = true
            self.queue.push(w)
        }
    }

    pub fn timer(self, w: Work, deadline: int) -> void {
        w.deadline = deadline
        if not w.timed {
            w.timed = true
            self.timers.push(w)
        }
    }

    #: Advance the clock to `t` and fire the timers that are due.
    pub fn set_clock(self, t: int) -> void {
        if t > self.now { self.now = t }
        for w in self.timers {
            if w.deadline != 0 and w.deadline <= self.now {
                w.deadline = 0
                w.schedule_now()
            }
        }
    }

    #: Run queued work items, highest priority first and FIFO within a priority, until none is left.
    pub fn drain(self) -> void {
        while self.queue.len() > 0 {
            var best = 0
            for i in 1..self.queue.len() {
                if self.queue[i].prio > self.queue[best].prio { best = i }
            }
            let w = self.queue[best]
            self.queue.remove_at(best)
            w.queued = false
            let prof = self.profile_ns
            if prof is null {
                w.run()
            } else {
                let t = monotonic_ns()
                w.run()
                let key = f"{w}"
                prof[key] = (prof.get(key) ?? 0) + monotonic_ns() - t
            }
        }
    }
}

#: `uORB::Subscription`.
pub class Sub {
    pub var bus: Bus
    pub var name: str
    pub var instance: int
    pub var topic: Topic?
    pub var last: int

    pub fn init(self, bus: Bus, name: str, instance: int = 0) {
        self.bus = bus
        self.name = name
        self.instance = instance
        self.topic = null
        self.last = 0
        let _s = self.subscribe()
    }

    pub fn subscribe(self) -> bool {
        if self.topic is not null { return true }
        let t = self.bus.find(self.name, self.instance)
        if t is null { return false }
        let tt: Topic = t
        self.topic = tt
        self.last = tt.gen - (if tt.valid { 1 } else { 0 })
        return true
    }

    pub fn unsubscribe(self) -> void {
        self.topic = null
        self.last = 0
    }

    pub fn advertised(self) -> bool {
        let _s = self.subscribe()
        let t = self.topic
        if t is null { return false }
        return t.advertised
    }

    pub fn updated(self) -> bool {
        let _s = self.subscribe()
        let t = self.topic
        if t is null { return false }
        return t.advertised and t.gen - self.last & MASK32 != 0
    }

    fn _copy(self) -> any {
        let t = self.topic
        if t is null or not t.valid { return null }
        if t.queue == 1 {
            self.last = t.gen
            return t.data[0]
        }
        var g = self.last
        if t.gen == g { g -= 1 }
        let lo = t.gen - t.queue
        if g - lo & MASK32 > t.gen - 1 - lo & MASK32 { g = lo }
        let msg = t.data[g % t.queue]
        self.last = g + 1
        return msg
    }

    #: The next message when there is one, else null.
    pub fn update(self) -> any {
        if not self.updated() { return null }
        return self._copy()
    }

    #: The current message (null before the first publication).
    pub fn copy(self) -> any {
        if not self.advertised() { return null }
        return self._copy()
    }

    pub fn change_instance(self, instance: int) -> bool {
        if instance != self.instance {
            if self.bus.find(self.name, instance) is not null {
                self.unsubscribe()
                self.instance = instance
                let _s = self.subscribe()
                return true
            }
            return false
        }
        return true
    }

    pub fn last_generation(self) -> int { return if self.topic is null { 0 } else { self.last } }
}

#: `uORB::SubscriptionCallbackWorkItem` (no interval).
pub class CallbackSub extends Sub {
    pub var work: Work
    pub var required: int
    pub var last_sched: int
    pub var registered: bool

    pub fn init(self, bus: Bus, work: Work, name: str, instance: int = 0) {
        self.bus = bus
        self.name = name
        self.instance = instance
        self.topic = null
        self.last = 0
        let _s = self.subscribe()
        self.work = work
        self.required = 0
        self.last_sched = 0
        self.registered = false
    }

    pub fn register(self) -> bool {
        if not self.registered and self.subscribe() {
            let t = self.topic
            if t is not null { t.callbacks.push(self) }
            self.registered = true
        }
        return self.registered
    }

    pub fn unregister(self) -> void {
        let t = self.topic
        if self.registered and t is not null {
            var keep: list[CallbackSub] = []
            for c in t.callbacks {
                if c != self { keep.push(c) }
            }
            t.callbacks = keep
        }
        self.registered = false
    }

    pub fn call(self, generation: int) -> void {
        if generation - self.last_sched & MASK32 >= self.required {
            self.last_sched = generation
            self.work.schedule_now()
        }
    }

    pub fn change_instance(self, instance: int) -> bool {
        var ret = false
        if instance != self.instance {
            let was = self.registered
            if was { self.unregister() }
            if self.bus.find(self.name, instance) is not null {
                self.unsubscribe()
                self.instance = instance
                let _s = self.subscribe()
                ret = true
            }
            if was { let _r = self.register() }
        } else {
            return true
        }
        return ret
    }
}
