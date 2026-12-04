#: Executors, wait sets and the spin functions. One executor runs in one isolate and never runs two
#: callbacks at once; a MultiThreadedExecutor is N isolates, each with its own nodes.
#:
#: Callback order is deterministic. Each pass takes the ready set once and runs, in this order:
#: timers by due time (ties in creation order), subscriptions in creation order (one message each),
#: guard conditions, QoS event callbacks, then tasks. The EventsExecutor instead runs messages in
#: arrival order across subscriptions. `spin_once` runs the next entry of the current pass.
from std.isolate import Isolate, Priority, spawn_with
from std.time import monotonic_ns
from .time import ClockType, to_ns
from .runtime import Context, Runtime, default_context
from .endpoint import Publisher, Subscription
from .entities import Timer, GuardCondition, CallbackGroup, Future, Waitable, enter_callback, exit_callback, set_spin_until, in_callback
from .node import Node

const KIND_TIMER: int = 0
const KIND_SUB: int = 1
const KIND_GUARD: int = 2
const KIND_EVENT: int = 3
const KIND_TASK: int = 4
const KIND_WAITABLE: int = 5

fn _timeout_ns(timeout: any) -> int {
    if timeout == null { return -1 }
    return to_ns(timeout)
}

class _Task {
    pub let future: Future
    pub let fn_: any
    pub let args: list[any]

    pub fn init(self, future: Future, fn_: any, args: list[any]) {
        self.future = future
        self.fn_ = fn_
        self.args = args
    }
}

#: The single-threaded executor: runs the callbacks of its nodes in the calling isolate.
pub class SingleThreadedExecutor {
    pub let context: Context
    let rt: Runtime
    var nodes: list[Node]
    var extra: list[CallbackGroup]
    var tasks: list[_Task]
    var canceled: bool
    var timers: list[Timer]
    var subs: list[any]
    pub var sub_index: dict[int, int]
    var guards: list[GuardCondition]
    var carriers: list[any]
    var waitables: list[Waitable]
    pub var built_for: int
    var pass_list: list[(int, any)]
    pub var static_mode: bool
    pub var by_arrival: bool

    pub fn init(self, context: Context? = null) {
        self.context = context ?? default_context()
        self.rt = self.context.runtime()
        self.nodes = []
        self.extra = []
        self.tasks = []
        self.canceled = false
        self.timers = []
        self.subs = []
        self.sub_index = {}
        self.guards = []
        self.carriers = []
        self.waitables = []
        self.built_for = -1
        self.pass_list = []
        self.static_mode = false
        self.by_arrival = false
    }

    #: Add a node; its callback groups that are added automatically come with it.
    pub fn add_node(self, node: Node) -> bool {
        if node.executor != null and id(node.executor) != id(self) {
            throw RuntimeError(f"{node.get_fully_qualified_name()} is already in another executor")
        }
        if id(node.rt) != id(self.rt) {
            throw RuntimeError(
                f"{node.get_fully_qualified_name()} belongs to another context or isolate; nodes cannot move between isolates"
            )
        }
        for n in self.nodes { if id(n) == id(node) { return false } }
        node.executor = self
        self.nodes.push(node)
        self.built_for = -1
        return true
    }

    #: Remove a node.
    pub fn remove_node(self, node: Node) -> void {
        self.nodes = self.nodes.filter(|n| id(n) != id(node))
        if node.executor != null and id(node.executor) == id(self) { node.executor = null }
        self.built_for = -1
    }

    #: The nodes in this executor.
    pub fn get_nodes(self) -> list[Node] { return self.nodes }

    #: Add a callback group that was not added with its node.
    pub fn add_callback_group(self, group: CallbackGroup, node: Node? = null) -> void {
        if group.executor != null and id(group.executor) != id(self) {
            throw RuntimeError("the callback group already belongs to an executor")
        }
        group.executor = self
        self.extra.push(group)
        self.built_for = -1
    }

    #: Remove a group added with `add_callback_group`.
    pub fn remove_callback_group(self, group: CallbackGroup) -> void {
        self.extra = self.extra.filter(|g| id(g) != id(group))
        group.executor = null
        self.built_for = -1
    }

    #: Every group this executor runs.
    pub fn get_all_callback_groups(self) -> list[CallbackGroup] {
        var out: list[CallbackGroup] = []
        for n in self.nodes {
            for g in n.callback_groups() {
                if g.automatically_add_to_executor_with_node and
                    (g.executor == null or id(g.executor) == id(self)) {
                    out.push(g)
                }
            }
        }
        for g in self.extra { out.push(g) }
        return out
    }

    fn build(self) -> void {
        let stamp = self.rt.structure
        if self.built_for >= 0 and (self.static_mode or self.built_for == stamp) { return }
        self.built_for = stamp
        var timers: list[Timer] = []
        var subs: list[any] = []
        var guards: list[GuardCondition] = []
        var carriers: list[any] = []
        var waitables: list[Waitable] = []
        for g in self.get_all_callback_groups() {
            for e in g.entities {
                if e is Timer {
                    timers.push(e)
                } elif e is Subscription {
                    subs.push(e)
                    carriers.push(e)
                } elif e is GuardCondition {
                    guards.push(e)
                } elif e is Publisher {
                    carriers.push(e)
                } elif e is Waitable {
                    waitables.push(e)
                }
            }
        }
        for n in self.nodes {
            if n.rosout != null { carriers.push(n.rosout) }
        }
        self.timers = timers
        self.subs = subs
        var index: dict[int, int] = {}
        for i in 0..subs.len() { index[id(subs[i])] = i }
        self.sub_index = index
        self.guards = guards
        self.carriers = carriers
        self.waitables = waitables
    }

    fn collect(self) -> list[(int, any)] {
        self.build()
        var out: list[(int, any)] = []
        var due: list[Timer] = []
        for t in self.timers { if t.is_ready() { due.push(t) } }
        if due.len() > 1 { due = sorted(due, |t| t.next_call_ns()) }
        for t in due { out.push((KIND_TIMER, t)) }
        let rt = self.rt
        if rt.backlog > 0 and rt.ready.len() > 0 {
            var ready: list[any] = []
            var others: list[any] = []
            for s in rt.ready {
                if s.queued() == 0 {
                    s.listed = false
                } elif self.sub_index.has(id(s)) {
                    s.listed = false
                    ready.push(s)
                } else {
                    others.push(s)
                }
            }
            rt.ready = others
            if ready.len() > 1 {
                ready = if self.by_arrival {
                    sorted(ready, |s| s.first_arrival())
                } else {
                    sorted(ready, |s| self.sub_index[id(s)])
                }
            }
            for s in ready { out.push((KIND_SUB, s)) }
        }
        for g in self.guards { if g.is_triggered() { out.push((KIND_GUARD, g)) } }
        if rt.event_backlog > 0 {
            for c in self.carriers { if c.has_events() { out.push((KIND_EVENT, c)) } }
        }
        for w in self.waitables { if w.is_ready() { out.push((KIND_WAITABLE, w)) } }
        for t in self.tasks { out.push((KIND_TASK, t)) }
        return out
    }

    fn run(self, item: (int, any)) -> bool {
        enter_callback()
        try {
            return self.run_item(item)
        } finally {
            exit_callback()
            if self.rt.port != null and not in_callback() { self.rt.port.flush_net() }
        }
    }

    fn run_item(self, item: (int, any)) -> bool {
        let kind = item[0]
        let e = item[1]
        if kind == KIND_TIMER { return e.execute() }
        if kind == KIND_SUB { return e.execute() }
        if kind == KIND_GUARD { return e.execute() }
        if kind == KIND_EVENT { return e.run_event() }
        if kind == KIND_WAITABLE {
            if not e.is_ready() { return false }
            e.execute()
            return true
        }
        self.tasks = self.tasks.filter(|t| id(t) != id(e))
        let task: _Task = e
        if task.future.done() { return false }
        try {
            task.future.set_result(task.fn_(...task.args))
        } catch err: Error {
            task.future.set_exception(err)
        }
        return true
    }

    fn next_from_pass(self) -> bool {
        while self.pass_list.len() > 0 {
            let item = self.pass_list[0]
            self.pass_list = self.pass_list.slice(1, self.pass_list.len())
            if self.run(item) { return true }
        }
        return false
    }

    fn wake_deadline(self) -> int {
        let time = self.context.domain.time
        let now = time.steady_ns()
        var deadline = -1
        for t in self.timers {
            let n = t.next_call_ns()
            if n < 0 { continue }
            var due = n
            if t.clock.clock_type != ClockType.STEADY_TIME {
                if t.clock.ros_time_is_active() { continue }
                due = now + (n - t.clock.now_ns())
            }
            if deadline < 0 or due < deadline { deadline = due }
        }
        let checks = self.rt.check_timing()
        if checks >= 0 and (deadline < 0 or checks < deadline) { deadline = checks }
        return deadline
    }

    #: Run one ready callback, waiting up to `timeout_sec` (Duration or seconds; null waits until
    #: something is ready). Returns whether a callback ran.
    pub fn spin_once(self, timeout_sec: any = null) -> bool {
        let rt = self.rt
        if not self.context.ok() { return false }
        if self.next_from_pass() { return true }
        let completed = rt.completions
        rt.pump()
        if rt.completions != completed { return true }
        rt.check_timing()
        self.pass_list = self.collect()
        if self.next_from_pass() { return true }
        let limit = _timeout_ns(timeout_sec)
        if limit == 0 { return false }
        let time = self.context.domain.time
        let start = time.steady_ns()
        let real_start = monotonic_ns()
        loop {
            if not self.context.ok() or self.canceled { return false }
            var until = self.wake_deadline()
            if limit > 0 {
                let end = start + limit
                if until < 0 or end < until { until = end }
            }
            if time.is_manual() {
                let left = if limit > 0 {
                    max(0, limit - (monotonic_ns() - real_start))
                } else {
                    50_000_000
                }
                rt.wait(until, min(left, 50_000_000))
            } else {
                rt.wait(until)
            }
            if rt.completions != completed { return true }
            rt.check_timing()
            self.pass_list = self.collect()
            if self.next_from_pass() { return true }
            if limit > 0 {
                if time.is_manual() and monotonic_ns() - real_start >= limit { return false }
                if not time.is_manual() and time.steady_ns() - start >= limit { return false }
            }
        }
    }

    #: Run every callback that is ready now, once, without waiting. Returns how many ran.
    pub fn spin_some(self, max_duration: any = null) -> int {
        let rt = self.rt
        rt.pump()
        rt.check_timing()
        let items = self.pass_list + self.collect()
        self.pass_list = []
        let limit = _timeout_ns(max_duration)
        let start = monotonic_ns()
        var n = 0
        for item in items {
            if limit > 0 and monotonic_ns() - start > limit { break }
            if self.run(item) { n += 1 }
        }
        return n
    }

    #: Keep running ready callbacks until none is left (or `max_duration` passes). Returns how many ran.
    pub fn spin_all(self, max_duration: any = null) -> int {
        let limit = _timeout_ns(max_duration)
        let start = monotonic_ns()
        var total = 0
        loop {
            let n = self.spin_some()
            total += n
            if n == 0 { return total }
            if limit > 0 and monotonic_ns() - start > limit { return total }
        }
    }

    #: Spin until the context shuts down or `cancel()` is called.
    pub fn spin(self) -> void {
        self.canceled = false
        while self.context.ok() and not self.canceled { self.spin_once(0.1) }
    }

    #: Spin until `future` is done or `timeout_sec` passes. Returns whether it completed.
    pub fn spin_until_future_complete(self, future: Future, timeout_sec: any = null) -> bool {
        let limit = _timeout_ns(timeout_sec)
        let time = self.context.domain.time
        let start = if time.is_manual() { monotonic_ns() } else { time.steady_ns() }
        while not future.done() and self.context.ok() and not self.canceled {
            var left: any = null
            if limit >= 0 {
                let now = if time.is_manual() { monotonic_ns() } else { time.steady_ns() }
                let rem = limit - (now - start)
                if rem <= 0 { return future.done() }
                left = rem / 1e9
            }
            self.spin_once(left)
        }
        return future.done()
    }

    #: Run ready callbacks of `node` only (others stay queued).
    pub fn spin_node_some(self, node: Node) -> int {
        let saved = self.nodes
        let saved_extra = self.extra
        self.nodes = [node]
        self.extra = []
        self.built_for = -1
        let n = self.spin_some()
        self.nodes = saved
        self.extra = saved_extra
        self.built_for = -1
        return n
    }

    #: Run `fn_(args...)` from the executor; the result completes the returned future.
    pub fn create_task(self, fn_: any, ...args: any) -> Future {
        let f = Future()
        self.tasks.push(_Task(f, fn_, args))
        return f
    }

    #: Make `spin` return after the current callback.
    pub fn cancel(self) -> void { self.canceled = true }

    #: Whether `cancel()` was called since the last `spin`.
    pub fn is_canceled(self) -> bool { return self.canceled }

    #: Remove every node.
    pub fn shutdown(self, timeout_sec: any = null) -> bool {
        for n in self.nodes { n.executor = null }
        self.nodes = []
        self.built_for = -1
        return true
    }
}

#: The static single-threaded executor: the set of callbacks is collected at the first spin and
#: only rebuilt by `add_node`, `remove_node` and the group calls, which makes each pass cheaper.
#: Entities created on its nodes after that are picked up after `refresh()`.
pub class StaticSingleThreadedExecutor extends SingleThreadedExecutor {
    pub fn init(self, context: Context? = null) {
        super(context)
        self.static_mode = true
    }

    #: Rebuild the callback collection now.
    pub fn refresh(self) -> void { self.built_for = -1 }
}

#: The events executor: messages run in the order they arrived across all subscriptions instead of
#: subscription creation order; timers that are due run first.
pub class EventsExecutor extends SingleThreadedExecutor {
    pub fn init(self, context: Context? = null) {
        super(context)
        self.by_arrival = true
    }
}

#: The multi-threaded executor: one isolate per `add_isolate` call, plus the calling isolate for the
#: nodes added with `add_node`. Nodes are built inside their isolate and never move, so callbacks of
#: one node never run concurrently and node state needs no locks.
#:
#: ```
#: fn camera_isolate(ctx: ros.Context) -> void {
#:     ros.init(context: ctx)
#:     ros.run(Camera())
#: }
#: let exec = ros.MultiThreadedExecutor()
#: exec.add_isolate(camera_isolate, name: "camera")
#: exec.add_node(Controller())
#: exec.spin()
#: ```
pub class MultiThreadedExecutor extends SingleThreadedExecutor {
    #: How many isolates `add_isolate` may start (rclpy's `num_threads`; 0 means no limit).
    pub let num_threads: int
    var workers: list[Isolate]

    pub fn init(self, num_threads: int = 0, context: Context? = null) {
        super(context)
        self.num_threads = num_threads
        self.workers = []
    }

    #: Start `entry(context, *args)` in a new isolate. `entry` is a top-level function that builds
    #: its nodes after `ros.init(context: ctx)` and spins them (for example with `ros.run`).
    pub fn add_isolate(
        self,
        entry: any,
        args: list[any] = [],
        name: str? = null,
        priority: Priority = Priority.NORMAL
    ) -> Isolate {
        if self.num_threads > 0 and self.workers.len() >= self.num_threads {
            throw RuntimeError(
                f"MultiThreadedExecutor(num_threads: {self.num_threads}) already started {self.num_threads} isolates"
            )
        }
        let w = spawn_with(entry, [self.context] + args, name: name, priority: priority)
        self.workers.push(w)
        return w
    }

    #: The isolates started so far.
    pub fn isolates(self) -> list[Isolate] { return self.workers }

    #: Wait for every isolate to finish (they stop when the context shuts down); re-raises the
    #: first isolate error.
    pub fn join(self, timeout_sec: float = 10.0) -> list[any] {
        var out: list[any] = []
        for w in self.workers {
            let (done, value) = w.join_timeout(int(timeout_sec * 1000.0))
            if not done {
                throw RuntimeError(f"isolate {w.name} did not stop within {timeout_sec} s")
            }
            out.push(value)
        }
        return out
    }
}

#: A set of entities to wait on without callbacks: wait, then `take()` from the ready ones.
pub class WaitSet {
    let rt: Runtime
    let context: Context
    pub var subscriptions: list[any]
    pub var timers: list[Timer]
    pub var guard_conditions: list[GuardCondition]
    pub var services: list[any]
    pub var clients: list[any]
    pub var events: list[any]
    pub var waitables: list[Waitable]
    var fixed: bool

    pub fn init(self, context: Context? = null) {
        self.context = context ?? default_context()
        self.rt = self.context.runtime()
        self.subscriptions = []
        self.timers = []
        self.guard_conditions = []
        self.services = []
        self.clients = []
        self.events = []
        self.waitables = []
        self.fixed = false
    }

    fn check_open(self) -> void {
        if self.fixed {
            throw RuntimeError("this StaticWaitSet's entities were fixed at construction")
        }
    }

    #: Wait on a service: its requests stay queued for `service.take_request()` instead of being
    #: answered by its callback when they arrive.
    pub fn add_service(self, s: any) -> void {
        self.check_open()
        s.waited = true
        self.services.push(s)
    }

    #: Wait on a client: its responses stay queued for `client.take_response()`.
    pub fn add_client(self, c: any) -> void {
        self.check_open()
        c.waited = true
        self.clients.push(c)
    }

    #: Stop waiting on a service; its callback answers requests again.
    pub fn remove_service(self, s: any) -> void {
        self.check_open()
        s.waited = false
        self.services = self.services.filter(|x| id(x) != id(s))
    }

    #: Stop waiting on a client; its futures complete again.
    pub fn remove_client(self, c: any) -> void {
        self.check_open()
        c.waited = false
        self.clients = self.clients.filter(|x| id(x) != id(c))
    }

    #: Wait on the QoS events of a publisher or subscription (run them with `run_event()`).
    pub fn add_event(self, entity: any) -> void {
        self.check_open()
        self.events.push(entity)
    }

    #: Wait on a custom `Waitable`.
    pub fn add_waitable(self, w: Waitable) -> void {
        self.check_open()
        w.attach(self.rt)
        self.waitables.push(w)
    }

    #: Wait on a subscription.
    pub fn add_subscription(self, s: any) -> void {
        self.check_open()
        self.subscriptions.push(s)
    }

    #: Wait on a timer.
    pub fn add_timer(self, t: Timer) -> void {
        self.check_open()
        self.timers.push(t)
    }

    #: Wait on a guard condition.
    pub fn add_guard_condition(self, g: GuardCondition) -> void {
        self.check_open()
        self.guard_conditions.push(g)
    }

    #: Forget every entity.
    pub fn clear(self) -> void {
        self.check_open()
        for s in self.services { s.waited = false }
        for c in self.clients { c.waited = false }
        self.subscriptions = []
        self.timers = []
        self.guard_conditions = []
        self.services = []
        self.clients = []
        self.events = []
        self.waitables = []
    }

    #: Fix the entities from now on (what `StaticWaitSet` does at construction).
    pub fn freeze(self) -> void { self.fixed = true }

    fn ready(self) -> WaitResult {
        let subs = self.subscriptions.filter(|s| s.queued() > 0)
        let timers = self.timers.filter(|t| t.is_ready())
        let guards = self.guard_conditions.filter(|g| g.is_triggered())
        let r = WaitResult(subs, timers, guards)
        r.services = self.services.filter(|s| s.request_sub.queued() > 0)
        r.clients = self.clients.filter(|c| c.reply_sub.queued() > 0)
        r.events = self.events.filter(|e| e.has_events())
        r.waitables = self.waitables.filter(|w| w.is_ready())
        return r
    }

    #: Wait until an entity is ready or `timeout_sec` passes. Ready timers are not advanced: call
    #: `timer.execute()` or `reset()`; triggered guards stay triggered until `execute()`.
    pub fn wait(self, timeout_sec: any = null) -> WaitResult {
        let limit = _timeout_ns(timeout_sec)
        let time = self.context.domain.time
        let start = time.steady_ns()
        let real_start = monotonic_ns()
        loop {
            self.rt.pump()
            let r = self.ready()
            if not r.is_empty() or limit == 0 { return r }
            var until = if limit > 0 { start + limit } else { -1 }
            for t in self.timers {
                let n = t.next_call_ns()
                if n < 0 { continue }
                let due = if t.clock.clock_type == ClockType.STEADY_TIME {
                    n
                } else {
                    time.steady_ns() + n - t.clock.now_ns()
                }
                if until < 0 or due < until { until = due }
            }
            self.rt.wait(until, if limit > 0 { limit } else { 50_000_000 })
            if limit > 0 {
                let spent = if time.is_manual() {
                    monotonic_ns() - real_start
                } else {
                    time.steady_ns() - start
                }
                if spent >= limit { return self.ready() }
            }
            if not self.context.ok() { return self.ready() }
        }
    }
}

#: What `WaitSet.wait` returns: the ready entities of each kind.
pub class WaitResult {
    pub let subscriptions: list[any]
    pub let timers: list[Timer]
    pub let guard_conditions: list[GuardCondition]
    pub var services: list[any]
    pub var clients: list[any]
    pub var events: list[any]
    pub var waitables: list[Waitable]

    pub fn init(
        self,
        subscriptions: list[any],
        timers: list[Timer],
        guard_conditions: list[GuardCondition]
    ) {
        self.subscriptions = subscriptions
        self.timers = timers
        self.guard_conditions = guard_conditions
        self.services = []
        self.clients = []
        self.events = []
        self.waitables = []
    }

    #: Nothing ready (a timeout)?
    pub fn is_empty(self) -> bool {
        return self.subscriptions.len() == 0 and
            self.timers.len() == 0 and
            self.guard_conditions.len() == 0 and
            self.services.len() == 0 and
            self.clients.len() == 0 and
            self.events.len() == 0 and
            self.waitables.len() == 0
    }
}

#: rclcpp's `StaticWaitSet`: the entities are given at construction and fixed afterwards.
pub fn static_wait_set(
    context: Context? = null,
    subscriptions: list[any] = [],
    timers: list[Timer] = [],
    guard_conditions: list[GuardCondition] = [],
    services: list[any] = [],
    clients: list[any] = [],
    waitables: list[Waitable] = []
) -> WaitSet {
    let w = WaitSet(context)
    for s in subscriptions { w.add_subscription(s) }
    for t in timers { w.add_timer(t) }
    for g in guard_conditions { w.add_guard_condition(g) }
    for s in services { w.add_service(s) }
    for c in clients { w.add_client(c) }
    for x in waitables { w.add_waitable(x) }
    w.freeze()
    return w
}

var _global_executor: SingleThreadedExecutor? = null

fn _executor_for(node: Node, executor: any) -> any {
    if executor != null { return executor }
    if node.executor != null { return node.executor }
    let g = _global_executor
    if g != null and id(g.context) == id(node.context) {
        g.add_node(node)
        return g
    }
    let e = SingleThreadedExecutor(node.context)
    _global_executor = e
    e.add_node(node)
    return e
}

fn _release(node: Node, e: any, borrowed: bool) -> void {
    if borrowed and node.executor != null and id(node.executor) == id(e) { e.remove_node(node) }
}

#: Spin `node` until the context shuts down (rclpy's `rclpy.spin`). A node that was in no executor
#: leaves the global one afterwards, as in rclpy and rclcpp.
pub fn spin(node: Node, executor: any = null) -> void {
    let borrowed = executor == null and node.executor == null
    let e = _executor_for(node, executor)
    try {
        e.spin()
    } finally {
        _release(node, e, borrowed)
    }
}

#: Run one callback of `node` (rclpy's `rclpy.spin_once`).
pub fn spin_once(node: Node, timeout_sec: any = null, executor: any = null) -> bool {
    let borrowed = executor == null and node.executor == null
    let e = _executor_for(node, executor)
    try {
        return e.spin_once(timeout_sec)
    } finally {
        _release(node, e, borrowed)
    }
}

#: Spin `node` until `future` completes (rclpy's `rclpy.spin_until_future_complete`).
pub fn spin_until_future_complete(
    node: Node,
    future: Future,
    timeout_sec: any = null,
    executor: any = null
) -> bool {
    let borrowed = executor == null and node.executor == null
    let e = _executor_for(node, executor)
    try {
        return e.spin_until_future_complete(future, timeout_sec)
    } finally {
        _release(node, e, borrowed)
    }
}

set_spin_until(spin_until_future_complete)

#: Run `nodes` (one node or a list) on a single-threaded executor until the context shuts down,
#: then destroy them.
pub fn run(nodes: any, context: Context? = null) -> void {
    let list_of: list[any] = if nodes is list { nodes } else { [nodes] }
    let first_ctx = if list_of.len() > 0 { list_of[0].context } else { default_context() }
    let ctx = context ?? first_ctx
    let exec = SingleThreadedExecutor(ctx)
    for n in list_of { exec.add_node(n) }
    try {
        exec.spin()
    } finally {
        for n in list_of { n.destroy_node() }
    }
}
