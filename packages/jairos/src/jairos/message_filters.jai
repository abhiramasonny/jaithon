#: message_filters: filters that pass messages on through callbacks, a subscriber source, a time cache,
#: exact and approximate time synchronizers, and chains, with rclpy's `message_filters` semantics.
from .node import Node
from .time import Time

#: The stamp of `msg` in nanoseconds (`header.stamp`), or null when it has no header.
pub fn stamp_ns(msg: any) -> int? {
    try {
        let s = msg.header.stamp
        return s.sec * 1_000_000_000 + s.nanosec
    } catch e: Error {
        return null
    }
    return null
}

#: A filter that holds callbacks and calls each with the messages it signals.
pub class SimpleFilter {
    pub var callbacks: list[any]

    pub fn init(self) { self.callbacks = [] }

    #: Call `callback(*messages)` for each signal; returns its index.
    pub fn register_callback(self, callback: any) -> int {
        self.callbacks.push(callback)
        return self.callbacks.len() - 1
    }

    #: Pass `msgs` to every callback.
    pub fn signal_message(self, ...msgs: any) -> void {
        for cb in self.callbacks { cb(...msgs) }
    }
}

#: The source of a filter chain: a subscription whose messages are signalled on.
pub class Subscriber extends SimpleFilter {
    pub var node: Node
    pub var topic: str
    pub var sub: any

    pub fn init(self, node: Node, msg_type: any, topic: str, qos: any = 10) {
        self.callbacks = []
        self.node = node
        self.topic = topic
        self.sub = node.subscribe(msg_type, topic, self.on_message, qos: qos)
    }

    fn on_message(self, msg: any) -> void { self.signal_message(msg) }

    #: The underlying subscription.
    pub fn get_subscription(self) -> any { return self.sub }

    #: Stop receiving.
    pub fn destroy(self) -> void { self.node.destroy_subscription(self.sub) }
}

#: Signals what it receives, unchanged; a fixed point to connect other filters to.
pub class PassThrough extends SimpleFilter {
    #: Feed `msg` in.
    pub fn add(self, msg: any) -> void { self.signal_message(msg) }

    #: Connect to `source`.
    pub fn connect_input(self, source: SimpleFilter) -> void { source.register_callback(self.add) }
}

#: The last `cache_size` messages of its input, ordered by stamp, passed on as they arrive.
pub class Cache extends SimpleFilter {
    pub var size: int
    pub var cache: list[any]
    pub var stamps: list[int]
    pub var allow_headerless: bool
    pub var clock: any

    pub fn init(
        self,
        source: SimpleFilter? = null,
        cache_size: int = 1,
        allow_headerless: bool = false,
        clock: any = null
    ) {
        self.callbacks = []
        self.size = cache_size
        self.cache = []
        self.stamps = []
        self.allow_headerless = allow_headerless
        self.clock = clock
        if source != null { (source ?? (throw RuntimeError("source"))).register_callback(self.add) }
    }

    #: Insert `msg` in stamp order, dropping the oldest beyond `cache_size`, then signal it.
    pub fn add(self, msg: any) -> void {
        var s = stamp_ns(msg)
        if s == null {
            if not self.allow_headerless or self.clock == null { return }
            s = self.clock.now().nanoseconds
        }
        let t = s ?? 0
        var at = self.stamps.len()
        while at > 0 and self.stamps[at - 1] > t { at -= 1 }
        self.stamps.insert(at, t)
        self.cache.insert(at, msg)
        while self.cache.len() > self.size {
            self.cache.remove_at(0)
            self.stamps.remove_at(0)
        }
        self.signal_message(msg)
    }

    #: Messages stamped within `[from_stamp, to_stamp]` (nanoseconds or `Time`).
    pub fn get_interval(self, from_stamp: any, to_stamp: any) -> list[any] {
        let a = _ns(from_stamp)
        let b = _ns(to_stamp)
        var out: list[any] = []
        for (i, s) in self.stamps.enumerate() {
            if s >= a and s <= b { out.push(self.cache[i]) }
        }
        return out
    }

    #: The first message stamped at or after `stamp`, or null.
    pub fn get_elem_after_time(self, stamp: any) -> any {
        let t = _ns(stamp)
        for (i, s) in self.stamps.enumerate() {
            if s >= t { return self.cache[i] }
        }
        return null
    }

    #: The last message stamped at or before `stamp`, or null.
    pub fn get_elem_before_time(self, stamp: any) -> any {
        let t = _ns(stamp)
        var out: any = null
        for (i, s) in self.stamps.enumerate() {
            if s <= t { out = self.cache[i] }
        }
        return out
    }

    #: The newest stamp, or null when empty.
    pub fn get_latest_time(self) -> Time? {
        if self.stamps.is_empty() { return null }
        return Time(nanoseconds: self.stamps[self.stamps.len() - 1])
    }

    #: The oldest stamp, or null when empty.
    pub fn get_oldest_time(self) -> Time? {
        if self.stamps.is_empty() { return null }
        return Time(nanoseconds: self.stamps[0])
    }

    #: Change the capacity.
    pub fn set_cache_size(self, size: int) -> void { self.size = size }
}

fn _ns(t: any) -> int {
    if t is int { return t }
    if t is Time { return t.nanoseconds }
    return t.sec * 1_000_000_000 + t.nanosec
}

#: Per-input queues keyed by stamp, shared by both synchronizers.
pub class StampQueues {
    pub var stamps: list[list[int]]
    pub var msgs: list[dict[int, any]]

    pub fn init(self, n: int) {
        self.stamps = []
        self.msgs = []
        for i in 0..n {
            self.stamps.push([])
            self.msgs.push({})
        }
    }

    #: Queue `msg` stamped `stamp` on input `i`, dropping the oldest beyond `limit`.
    pub fn put(self, i: int, stamp: int, msg: any, limit: int) -> void {
        if not self.msgs[i].has(stamp) { self.stamps[i].push(stamp) }
        self.msgs[i][stamp] = msg
        while self.stamps[i].len() > limit {
            var oldest = 0
            for (k, s) in self.stamps[i].enumerate() {
                if s < self.stamps[i][oldest] { oldest = k }
            }
            self.msgs[i].remove(self.stamps[i][oldest])
            self.stamps[i].remove_at(oldest)
        }
    }

    #: Remove and return input `i`'s message stamped `stamp`.
    pub fn take(self, i: int, stamp: int) -> any {
        let m = self.msgs[i][stamp]
        self.msgs[i].remove(stamp)
        self.stamps[i] = self.stamps[i].filter(|s| s != stamp)
        return m
    }
}

#: Calls its callbacks with one message per input when every input has a message with exactly the same stamp.
pub class TimeSynchronizer extends SimpleFilter {
    pub var queue_size: int
    pub var queues: StampQueues
    pub var n: int

    pub fn init(self, filters: list[SimpleFilter], queue_size: int) {
        self.callbacks = []
        self.queue_size = queue_size
        self.n = filters.len()
        self.queues = StampQueues(self.n)
        for (i, f) in filters.enumerate() { self.connect(f, i) }
    }

    fn connect(self, f: SimpleFilter, i: int) -> void {
        f.register_callback(fn(msg: any) -> void { self.add(msg, i) })
    }

    #: Feed `msg` arriving on input `index`.
    pub fn add(self, msg: any, index: int) -> void {
        let s = stamp_ns(msg)
        if s == null { return }
        self.queues.put(index, s ?? 0, msg, self.queue_size)
        var common: list[int] = sorted(self.queues.stamps[0])
        for i in 1..self.n { common = common.filter(|t| self.queues.msgs[i].has(t)) }
        for t in common {
            var msgs: list[any] = []
            for i in 0..self.n { msgs.push(self.queues.take(i, t)) }
            self.signal_message(...msgs)
        }
    }
}

#: rclpy's ApproximateTimeSynchronizer: signals one message per input whose stamps all lie within `slop`
#: seconds of each other, choosing the candidates closest to the newest message first. With
#: `allow_headerless`, messages without a header are stamped with the receive time.
pub class ApproximateTimeSynchronizer extends SimpleFilter {
    pub var queue_size: int
    pub var slop_ns: int
    pub var allow_headerless: bool
    pub var queues: StampQueues
    pub var n: int
    pub var clock: any

    pub fn init(
        self,
        filters: list[SimpleFilter],
        queue_size: int,
        slop: float,
        allow_headerless: bool = false,
        clock: any = null
    ) {
        self.callbacks = []
        self.queue_size = queue_size
        self.slop_ns = int(slop * 1e9)
        self.allow_headerless = allow_headerless
        self.clock = clock
        self.n = filters.len()
        self.queues = StampQueues(self.n)
        for (i, f) in filters.enumerate() { self.connect(f, i) }
    }

    fn connect(self, f: SimpleFilter, i: int) -> void {
        f.register_callback(fn(msg: any) -> void { self.add(msg, i) })
    }

    #: Feed `msg` arriving on input `index`.
    pub fn add(self, msg: any, index: int) -> void {
        var s = stamp_ns(msg)
        if s == null {
            if not self.allow_headerless or self.clock == null { return }
            s = self.clock.now().nanoseconds
        }
        let stamp = s ?? 0
        self.queues.put(index, stamp, msg, self.queue_size)
        var candidates: list[list[int]] = []
        for i in 0..self.n {
            if i == index {
                candidates.push([stamp])
                continue
            }
            var near: list[(int, int)] = []
            for t in self.queues.stamps[i] {
                let d = if t > stamp { t - stamp } else { stamp - t }
                if d <= self.slop_ns { near.push((t, d)) }
            }
            if near.is_empty() { return }
            candidates.push(sorted(near, |p| p[1]).map(|p| p[0]))
        }
        var pick: list[int] = [0] * self.n
        loop {
            var lo = candidates[0][pick[0]]
            var hi = lo
            for i in 0..self.n {
                let t = candidates[i][pick[i]]
                if t < lo { lo = t }
                if t > hi { hi = t }
            }
            if hi - lo < self.slop_ns {
                var msgs: list[any] = []
                for i in 0..self.n { msgs.push(self.queues.take(i, candidates[i][pick[i]])) }
                self.signal_message(...msgs)
                return
            }
            var k = self.n - 1
            while k >= 0 {
                pick[k] += 1
                if pick[k] < candidates[k].len() { break }
                pick[k] = 0
                k -= 1
            }
            if k < 0 { return }
        }
    }
}

#: Filters connected in sequence: each one's output is the next one's input.
pub class Chain extends SimpleFilter {
    pub var filters: list[any]

    pub fn init(self) {
        self.callbacks = []
        self.filters = []
    }

    #: Append `f` (a filter with `add(msg)`), connecting it to the previous one; returns its index.
    pub fn add_filter(self, f: any) -> int {
        if self.filters.is_empty() {
            f.register_callback(fn(msg: any) -> void { self.signal_message(msg) })
        } else {
            let last = self.filters[self.filters.len() - 1]
            last.callbacks = []
            last.register_callback(f.add)
            f.register_callback(fn(msg: any) -> void { self.signal_message(msg) })
        }
        self.filters.push(f)
        return self.filters.len() - 1
    }

    #: Feed `msg` into the first filter.
    pub fn add(self, msg: any) -> void {
        if self.filters.is_empty() {
            self.signal_message(msg)
        } else {
            self.filters[0].add(msg)
        }
    }

    #: The filter at `index`.
    pub fn get_filter(self, index: int) -> any { return self.filters[index] }
}
