#: The executable entities that are not endpoints: timers, guard conditions, callback groups and
#: futures.
from std.isolate import Channel
from .time import Clock, ClockType, Duration, JumpThreshold, TimeJump, ClockChange, to_ns
from .runtime import GUARD
from .log import Logger

#: How the callbacks of a group may overlap. A node's callbacks never overlap in jaiROS: a
#: REENTRANT group runs in order like a mutually exclusive one, and parallelism comes from placing
#: nodes in different isolates.
pub enum CallbackGroupType { MUTUALLY_EXCLUSIVE, REENTRANT }

var _reentrant_noted = false

#: A set of callbacks an executor schedules together. Groups that are not added automatically with
#: their node can be given to another executor in the same isolate with `add_callback_group`.
pub class CallbackGroup {
    pub let group_type: CallbackGroupType
    pub let automatically_add_to_executor_with_node: bool
    #: The entities in the group, in creation order.
    pub var entities: list[any]
    #: The executor that owns this group, if any.
    pub var executor: any

    pub fn init(
        self,
        group_type: CallbackGroupType = CallbackGroupType.MUTUALLY_EXCLUSIVE,
        automatically_add_to_executor_with_node: bool = true
    ) {
        self.group_type = group_type
        self.automatically_add_to_executor_with_node = automatically_add_to_executor_with_node
        self.entities = []
        self.executor = null
        if group_type == CallbackGroupType.REENTRANT and not _reentrant_noted {
            _reentrant_noted = true
            Logger("jairos").info(
                "a REENTRANT callback group runs its callbacks one at a time in jaiROS; put nodes in separate isolates (MultiThreadedExecutor.add_isolate) for parallelism"
            )
        }
    }

    #: Add `entity` to the group.
    pub fn add(self, entity: any) -> void { self.entities.push(entity) }

    #: Remove `entity`.
    pub fn remove(self, entity: any) -> void {
        self.entities = self.entities.filter(|e| id(e) != id(entity))
    }

    #: Always true: callbacks of one isolate never run at the same time.
    pub fn can_execute(self, entity: any) -> bool { return true }
}

#: What a timer callback created with `info: true` receives.
pub class TimerInfo {
    #: When the call was due, in the timer clock's nanoseconds.
    pub let expected_call_time: int
    #: When it ran.
    pub let actual_call_time: int

    pub fn init(self, expected_call_time: int, actual_call_time: int) {
        self.expected_call_time = expected_call_time
        self.actual_call_time = actual_call_time
    }
}

#: A periodic callback on a clock. Missed periods are skipped, not queued, as in rcl.
pub class Timer {
    pub let id: int
    #: The period in nanoseconds.
    pub var period_ns: int
    pub let clock: Clock
    pub let callback: any
    pub var group: any
    let with_info: bool
    var next_ns: int
    var canceled: bool
    var calls: int

    pub fn init(
        self,
        id: int,
        period: any,
        callback: any,
        clock: Clock,
        autostart: bool = true,
        with_info: bool = false,
        group: any = null
    ) {
        let p = to_ns(period)
        if p <= 0 { throw ValueError(f"timer period must be positive, got {p} ns") }
        self.id = id
        self.period_ns = p
        self.clock = clock
        self.callback = callback
        self.group = group
        self.with_info = with_info
        self.next_ns = clock.now_ns() + p
        self.canceled = not autostart
        self.calls = 0
        if clock.clock_type == ClockType.ROS_TIME {
            clock.add_jump_callback(JumpThreshold(0, 1, true), null, |jump| self.on_jump(jump))
        }
    }

    #: A clock change or a backward jump restarts the period from the new time.
    pub fn on_jump(self, jump: TimeJump) -> void {
        if jump.clock_change != ClockChange.ROS_TIME_NO_CHANGE or jump.delta.nanoseconds < 0 {
            self.next_ns = self.clock.now_ns() + self.period_ns
        }
    }

    #: Is a call due now?
    pub fn is_ready(self) -> bool {
        return not self.canceled and self.clock.now_ns() >= self.next_ns
    }

    #: Time left until the next call (negative when overdue), or null when canceled.
    pub fn time_until_trigger(self) -> Duration? {
        if self.canceled { return null }
        return Duration.from_ns(self.next_ns - self.clock.now_ns())
    }

    #: The next due time on the timer's clock, or -1 when canceled.
    pub fn next_call_ns(self) -> int {
        if self.canceled { return -1 }
        return self.next_ns
    }

    #: Stop calling until `reset`.
    pub fn cancel(self) -> void { self.canceled = true }

    #: Is the timer canceled?
    pub fn is_canceled(self) -> bool { return self.canceled }

    #: Restart: the next call is one period from now.
    pub fn reset(self) -> void {
        self.canceled = false
        self.next_ns = self.clock.now_ns() + self.period_ns
    }

    #: Change the period; the next call is one new period from now.
    pub fn set_period(self, period: any) -> void {
        self.period_ns = to_ns(period)
        self.reset()
    }

    #: How many times the callback ran.
    pub fn call_count(self) -> int { return self.calls }

    #: rclpy's `timer_period_ns`.
    pub fn timer_period_ns(self) -> int { return self.period_ns }

    #: Run the callback if due. Returns whether it ran.
    pub fn execute(self) -> bool {
        if not self.is_ready() { return false }
        let now = self.clock.now_ns()
        let expected = self.next_ns
        self.next_ns += self.period_ns
        if self.next_ns <= now {
            self.next_ns += ((now - self.next_ns) // self.period_ns + 1) * self.period_ns
        }
        self.calls += 1
        if self.with_info { self.callback(TimerInfo(expected, now)) } else { self.callback() }
        return true
    }
}

#: A handle that can trigger a guard condition from another isolate (send it as a spawn argument).
pub class GuardHandle {
    pub let inbox: Channel[any]
    pub let guard_id: int

    pub fn init(self, inbox: Channel[any], guard_id: int) {
        self.inbox = inbox
        self.guard_id = guard_id
    }

    #: Wake the owning executor and mark the guard triggered.
    pub fn trigger(self) -> void { self.inbox.send([GUARD, self.guard_id, null, 0, 0, 0, 0]) }
}

#: A condition an executor waits on; `trigger()` wakes it and runs the callback once.
pub class GuardCondition {
    pub let id: int
    pub let callback: any
    pub var group: any
    let rt: any
    var triggered: bool

    pub fn init(self, rt: any, id: int, callback: any = null, group: any = null) {
        self.rt = rt
        self.id = id
        self.callback = callback
        self.group = group
        self.triggered = false
        rt.guards[id] = self
    }

    #: Mark triggered (from this isolate).
    pub fn trigger(self) -> void { self.triggered = true }

    #: Mark triggered (a remote trigger arrived through the inbox).
    pub fn set_triggered(self) -> void { self.triggered = true }

    #: Is it triggered and not yet handled?
    pub fn is_triggered(self) -> bool { return self.triggered }

    #: A sendable handle for triggering from another isolate.
    pub fn handle(self) -> GuardHandle { return GuardHandle(self.rt.inbox, self.id) }

    #: Clear the trigger and run the callback. Returns whether it was triggered.
    pub fn execute(self) -> bool {
        if not self.triggered { return false }
        self.triggered = false
        if self.callback != null { self.callback() }
        return true
    }

    #: Stop delivering triggers.
    pub fn destroy(self) -> void { self.rt.guards.remove(self.id) }
}

var _callback_depth = 0
var _spin_until: any = null

#: Mark that an executor is running a callback in this isolate (executors call this).
pub fn enter_callback() -> void { _callback_depth += 1 }

#: Mark that the callback started with `enter_callback` returned.
pub fn exit_callback() -> void { _callback_depth -= 1 }

#: Is an executor callback running in this isolate right now?
pub fn in_callback() -> bool { return _callback_depth > 0 }

#: Install the function blocking calls spin with: `fn(node, future, timeout_sec) -> bool`.
pub fn set_spin_until(spinner: any) -> void { _spin_until = spinner }

#: Spin `node` until `future` completes or `timeout_sec` passes, with the executor module's spinner.
pub fn spin_node_until(node: any, future: any, timeout_sec: any) -> bool {
    let spinner = _spin_until
    if spinner == null {
        throw RuntimeError("import jairos (the executor module) before making blocking calls")
    }
    return spinner(node, future, timeout_sec)
}

#: The result of an asynchronous operation, completed from a callback. `spin_until_future_complete`
#: spins until it is done.
#: A custom entity an executor or wait set can wait on (rclcpp's `Waitable`): subclass it, override
#: `is_ready` and `execute`, and add it with `node.add_waitable(w)` or `WaitSet.add_waitable(w)`.
#: Call `notify()` from code that makes it ready so a sleeping executor looks again.
pub class Waitable {
    var rt: any

    pub fn init(self) { self.rt = null }

    #: Whether `execute` has work to do now.
    pub fn is_ready(self) -> bool { return false }

    #: Do the work (runs as a callback of the node it was added to).
    pub fn execute(self) -> void { }

    #: Wake the executor or wait set of the isolate this waitable was added in.
    pub fn notify(self) -> void {
        if self.rt != null { self.rt.inbox.try_send([1, 0]) }
    }

    #: Bind to runtime `rt` (done by `add_waitable`).
    pub fn attach(self, rt: any) -> void { self.rt = rt }
}

pub class Future {
    var finished: bool
    var value: any
    var failure: any
    var canceled: bool
    var callbacks: list[any]

    pub fn init(self) {
        self.finished = false
        self.value = null
        self.failure = null
        self.canceled = false
        self.callbacks = []
    }

    #: Has it completed (with a result, an exception or a cancel)?
    pub fn done(self) -> bool { return self.finished }

    #: The result; raises the stored exception, or `RuntimeError` when not done.
    pub fn result(self) -> any {
        if not self.finished {
            throw RuntimeError("the future is not done yet; spin until it completes")
        }
        if self.failure != null { throw self.failure }
        return self.value
    }

    #: The stored exception or null.
    pub fn exception(self) -> any { return self.failure }

    #: Complete with `value` and run the done callbacks.
    pub fn set_result(self, value: any) -> void {
        self.value = value
        self.finish()
    }

    #: Complete with `error`.
    pub fn set_exception(self, error: any) -> void {
        self.failure = error
        self.finish()
    }

    #: Cancel; returns false when already done.
    pub fn cancel(self) -> bool {
        if self.finished { return false }
        self.canceled = true
        self.finish()
        return true
    }

    #: Was it canceled?
    pub fn cancelled(self) -> bool { return self.canceled }

    #: Run `callback(future)` once done (at once if it already is).
    pub fn add_done_callback(self, callback: any) -> void {
        if self.finished { callback(self) } else { self.callbacks.push(callback) }
    }

    #: A future of `callback(result)`, completed when this one is. When `callback` returns a
    #: `Future`, the new future follows it; an exception or a cancel passes through.
    pub fn then(self, callback: any) -> Future {
        let out = Future()
        self.add_done_callback(fn(f: Future) -> void { _chain(f, out, callback) })
        return out
    }

    fn finish(self) -> void {
        if self.finished { return }
        self.finished = true
        for cb in self.callbacks { cb(self) }
        self.callbacks = []
    }
}

fn _chain(f: Future, out: Future, callback: any) -> void {
    if f.cancelled() {
        out.cancel()
        return
    }
    if f.exception() != null {
        out.set_exception(f.exception())
        return
    }
    var next: any = null
    try {
        next = callback(f.result())
    } catch err: Error {
        out.set_exception(err)
        return
    }
    if next is Future {
        let inner: Future = next
        inner.add_done_callback(fn(g: Future) -> void { _forward(g, out) })
    } else {
        out.set_result(next)
    }
}

fn _forward(g: Future, out: Future) -> void {
    if g.cancelled() {
        out.cancel()
    } elif g.exception() != null {
        out.set_exception(g.exception())
    } else {
        out.set_result(g.result())
    }
}
