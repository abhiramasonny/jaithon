#: Isolates: Jaithon functions running in parallel, each on its own OS thread
#: with its own heap, talking through channels and shared objects.
#:
#: `spawn` starts a top-level function in a new isolate. The new isolate loads
#: the function's module itself, so the module's top level runs again there,
#: the same way Python's `spawn` start method works. Guard side effects that
#: belong to the program as a whole with `if is_main() { ... }`.
#:
#: Values cross between isolates by copy: null, bool, int, float, str, bytes,
#: lists, tuples, dicts, sets, enum values and instances of classes defined at
#: a module's top level. `Channel`, `Atomic`, `Mutex`, `Condition` and
#: `Isolate` are shared instead: every isolate that receives one talks to the
#: same object. Functions, closures, modules, files and iterators cannot be
#: sent, and trying raises `TypeError` naming the offending part of the value.
#:
#:     fn square_sum(n: int) -> int {
#:         var total = 0
#:         for i in 0..n { total += i * i }
#:         return total
#:     }
#:
#:     if is_main() {
#:         let workers = [spawn(square_sum, 1000000) for _ in 0..4]
#:         print([w.join() for w in workers])
#:     }
from std.core import Iterable, Iterator

#: How eagerly the operating system schedules an isolate's thread.
#:
#: On macOS `HIGH` and `REALTIME` use the user-interactive quality of service
#: and `REALTIME` adds a time-constraint policy; `BACKGROUND` uses the utility
#: class. On Linux `REALTIME` asks for `SCHED_FIFO` and falls back to a raised
#: nice value when that is not permitted.
pub enum Priority { NORMAL, HIGH, REALTIME, BACKGROUND }

#: Which kind of CPU core an isolate's thread should run on.
#:
#: macOS does not let a program pin threads, so there `PERFORMANCE` asks for
#: the user-interactive quality of service and `EFFICIENCY` for the background
#: class, which the scheduler keeps on the efficiency cores; this is applied
#: after `priority`. On Linux the thread is pinned to the fastest or the
#: slower cores when the kernel reports cores of different capacity, and left
#: alone otherwise. `ANY` changes nothing.
pub enum Cores { ANY, PERFORMANCE, EFFICIENCY }

#: What `Channel.send` does when the channel is full.
#:
#: `BLOCK` waits for room. `DROP_OLDEST` discards the oldest queued value to
#: make room, so a reader always sees the newest data. `DROP_NEWEST` discards
#: the value being sent.
pub enum Policy { BLOCK, DROP_OLDEST, DROP_NEWEST }

#: An exception raised inside an isolate, re-raised by `Isolate.join`.
#:
#: `message` is `"<RemoteType>: <remote message>"`; `remote_type` holds the
#: remote class name and `remote_traceback` the remote traceback as text.
pub class IsolateError extends Error {
    #: The class name of the exception the isolate raised.
    pub var remote_type: str

    #: The traceback of that exception, as text.
    pub var remote_traceback: str

    #: Raise with `message`.
    pub fn init(self, message: str) {
        Error.init(self, message)
        self.remote_type = ""
        self.remote_traceback = ""
    }
}

#: Raised by `recv` on a channel that is closed and empty, and by `send` on a
#: closed channel.
pub class ChannelClosed extends Error {
    #: Raise with `message`.
    pub fn init(self, message: str) { Error.init(self, message) }
}

__prim__.isolate_bind_errors(IsolateError, ChannelClosed)

#: A running or finished isolate.
#:
#: An `Isolate` can itself be sent to another isolate, which can then join it
#: too.
pub class Isolate {
    let handle: any

    #: The name given to `spawn`, or `isolate-<id>`.
    pub let name: str

    #: A process-wide number for this isolate; the main isolate is 0.
    pub let id: int

    #: Adopt a handle returned by `__prim__.isolate_spawn`.
    pub fn init(self, handle: any) {
        self.handle = handle
        self.name = __prim__.isolate_handle_name(handle)
        self.id = __prim__.isolate_handle_id(handle)
    }

    #: Wait for the isolate to finish and return a copy of its result.
    #:
    #: Raises `IsolateError` when the isolate's function raised. Joining twice
    #: returns the result again.
    pub fn join(self) -> any { return __prim__.isolate_join(self.handle) }

    #: Wait at most `ms` milliseconds.
    #:
    #: Returns `(true, result)` when the isolate finished in time and
    #: `(false, null)` otherwise.
    pub fn join_timeout(self, ms: int) -> (bool, any) {
        return __prim__.isolate_join_timeout(self.handle, ms)
    }

    #: Report whether the isolate is still running.
    pub fn is_alive(self) -> bool { return __prim__.isolate_alive(self.handle) }

    fn __str__(self) -> str { return f"Isolate({self.name}, id={self.id})" }
}

#: Run `f(args...)` in a new isolate and return its `Isolate`.
#:
#: `f` must be a function defined at a module's top level that captures
#: nothing. The arguments are copied (or shared, for shared objects) the same
#: way a channel message is. `spawn_with` takes the same function and a list
#: of arguments, plus a name, a priority and a stack size.
pub fn spawn(f: any, ...args: any) -> Isolate {
    return spawn_with(f, args)
}

#: `spawn` with options: `name` labels the thread, `priority` picks how the
#: operating system schedules it, `stack_mb` sets its stack size and `cores`
#: picks the kind of CPU core it runs on.
pub fn spawn_with(
    f: any,
    args: list[any],
    name: str? = null,
    priority: Priority = Priority.NORMAL,
    stack_mb: int = 8,
    cores: Cores = Cores.ANY
) -> Isolate {
    let handle = __prim__.isolate_spawn(
        f,
        args,
        name,
        priority.ordinal(),
        stack_mb,
        cores.ordinal()
    )
    return Isolate(handle)
}

#: The number of performance cores: on a Mac every core that is not an
#: efficiency core, on Linux the cores with the highest reported capacity, or
#: all cores when they are all alike.
pub fn performance_cores() -> int { return __prim__.isolate_performance_cores() }

#: Report whether this code runs in the first isolate of the process.
pub fn is_main() -> bool { return __prim__.isolate_is_main() }

#: The id of the isolate this code runs in; the main isolate is 0.
pub fn current_id() -> int { return __prim__.isolate_id() }

#: A bounded queue that carries copies of values between isolates.
#:
#: Any number of isolates may send and receive on one channel; each value goes
#: to exactly one receiver. Send the channel itself to another isolate (as a
#: `spawn` argument or inside a message) to share it.
#:
#: ```
#: let ch = Channel[int](capacity: 4)
#: ch.send(7)
#: ch.len()       # 1
#: ch.recv()      # 7
#: ```
pub class Channel[T]: Iterable[T] {
    #: The shared channel object the primitives operate on.
    pub let handle: any

    #: Create a channel holding at most `capacity` values.
    pub fn init(self, capacity: int = 64, policy: Policy = Policy.BLOCK) {
        self.handle = __prim__.chan_new(capacity, policy.ordinal())
    }

    #: Queue a copy of `value`, waiting for room under `Policy.BLOCK`.
    #:
    #: Raises `ChannelClosed` when the channel is closed.
    pub fn send(self, value: T) -> void { __prim__.chan_send(self.handle, value) }

    #: Queue `value` only if that can happen now, and report whether it was
    #: queued. Never blocks.
    pub fn try_send(self, value: T) -> bool { return __prim__.chan_try_send(self.handle, value) }

    #: Take the oldest value, waiting while the channel is empty.
    #:
    #: Raises `ChannelClosed` once the channel is closed and drained.
    pub fn recv(self) -> T { return __prim__.chan_recv(self.handle) }

    #: Take the oldest value if there is one: `(true, value)`, else
    #: `(false, null)`. Never blocks.
    pub fn try_recv(self) -> (bool, T?) { return __prim__.chan_try_recv(self.handle) }

    #: Like `recv`, but give up after `ms` milliseconds with `(false, null)`.
    pub fn recv_timeout(self, ms: int) -> (bool, T?) {
        return __prim__.chan_recv_timeout(self.handle, ms)
    }

    #: Refuse further sends. Queued values can still be received; closing
    #: twice is harmless.
    pub fn close(self) -> void { __prim__.chan_close(self.handle) }

    #: How many values are queued right now.
    pub fn len(self) -> int { return __prim__.chan_len(self.handle) }

    #: Receive values until the channel is closed and drained.
    #:
    #: A null value also ends the loop, so wrap nulls you need to send.
    pub fn iter(self) -> Iterator[T] { return _ChannelIter[T](self.handle) }

    fn __len__(self) -> int { return self.len() }
}

class _ChannelIter[T]: Iterator[T], Iterable[T] {
    let handle: any

    pub fn init(self, handle: any) { self.handle = handle }

    pub fn next(self) -> T? { return __prim__.chan_next(self.handle) }

    pub fn iter(self) -> Iterator[T] { return self }
}

#: Wait until one of `channels` has a value or is closed, and return its index.
#:
#: Returns -1 when `timeout_ms` passes first; a negative timeout waits
#: forever. Another receiver may take the value before this isolate calls
#: `recv`, so prefer `try_recv` on the returned channel when several isolates
#: read the same channels.
pub fn select(channels: list[any], timeout_ms: int = -1) -> int {
    let handles = [c.handle for c in channels]
    let timeout = if timeout_ms < 0 { null } else { timeout_ms }
    return __prim__.chan_select(handles, timeout)
}

#: An int or float that every isolate can update without a lock.
#:
#: The kind is fixed by the initial value: `Atomic(0)` holds ints and
#: `Atomic(0.0)` holds floats.
#:
#: ```
#: let hits = Atomic(0)
#: hits.add(5)     # 5
#: hits.load()     # 5
#: ```
pub class Atomic {
    let handle: any

    #: Create an atomic holding `initial`.
    pub fn init(self, initial: any = 0) { self.handle = __prim__.shared_atomic_new(initial) }

    #: Return the current value.
    pub fn load(self) -> any { return __prim__.shared_atomic_load(self.handle) }

    #: Replace the value.
    pub fn store(self, value: any) -> void { __prim__.shared_atomic_store(self.handle, value) }

    #: Add `delta` and return the value after the addition.
    pub fn add(self, delta: any) -> any { return __prim__.shared_atomic_add(self.handle, delta) }

    #: Store `desired` only if the value is `expected`; report whether it did.
    pub fn cas(self, expected: any, desired: any) -> bool {
        return __prim__.shared_atomic_cas(self.handle, expected, desired)
    }

    #: Store `value` and return the value it replaced.
    pub fn exchange(self, value: any) -> any {
        return __prim__.shared_atomic_exchange(self.handle, value)
    }

    fn __str__(self) -> str { return f"Atomic({self.load()})" }
}

#: A lock shared by every isolate that holds it. Not reentrant.
pub class Mutex {
    #: The shared lock object the primitives operate on.
    pub let handle: any

    #: Create an unlocked mutex.
    pub fn init(self) { self.handle = __prim__.shared_mutex_new() }

    #: Acquire the lock, waiting while another isolate holds it.
    pub fn lock(self) -> void { __prim__.shared_mutex_lock(self.handle) }

    #: Acquire the lock if it is free now, and report whether it was acquired.
    pub fn try_lock(self) -> bool { return __prim__.shared_mutex_try_lock(self.handle) }

    #: Release the lock. Raises `RuntimeError` if it is not locked.
    pub fn unlock(self) -> void { __prim__.shared_mutex_unlock(self.handle) }

    #: Run `body` with the lock held, releasing it even when `body` raises.
    pub fn locked(self, body: fn() -> any) -> any {
        self.lock()
        defer { self.unlock() }
        return body()
    }
}

#: A condition variable used with a `Mutex`, shared across isolates.
#:
#: Wake-ups can be spurious: wait in a loop that re-checks the condition.
pub class Condition {
    let handle: any

    #: Create a condition with no waiters.
    pub fn init(self) { self.handle = __prim__.shared_cond_new() }

    #: Release `mutex`, wait for a notification, and lock `mutex` again.
    pub fn wait(self, mutex: Mutex) -> void { __prim__.shared_cond_wait(self.handle, mutex.handle) }

    #: Like `wait`, giving up after `ms` milliseconds. Returns whether a
    #: notification arrived.
    pub fn wait_timeout(self, mutex: Mutex, ms: int) -> bool {
        return __prim__.shared_cond_wait_timeout(self.handle, mutex.handle, ms)
    }

    #: Wake one waiting isolate.
    pub fn notify(self) -> void { __prim__.shared_cond_notify(self.handle) }

    #: Wake every waiting isolate.
    pub fn notify_all(self) -> void { __prim__.shared_cond_notify_all(self.handle) }
}

#: A block of raw memory outside every isolate's heap, shared by reference.
#:
#: Sending a `SharedBuffer`, or a view of one, hands the receiver the same
#: bytes, not a copy. The memory is zeroed, page-aligned and freed when the
#: last buffer object and view in any isolate is collected. Typed views are
#: ordinary lists whose elements live in the buffer, so indexing them runs at
#: list speed in the interpreter and compiled code alike. A view cannot change
#: length: `push`, `pop`, `insert`, `remove`, `extend` and `clear` raise
#: `ValueError: fixed-size shared view`. Slicing a view copies into a new list.
#: Reads and writes from several isolates race unless the program orders them
#: (with a channel, `join`, or the atomic functions below).
#:
#: ```
#: let buf = SharedBuffer(64)
#: let xs = buf.f64(count: 4)
#: xs[1] = 2.5
#: buf.f64(offset: 8, count: 1)[0]    # 2.5
#: ```
pub class SharedBuffer {
    #: The shared block the primitives operate on.
    pub let handle: any

    #: Map `nbytes` of zeroed shared memory, or wrap `adopt`, a block another primitive mapped
    #: (such as `SharedMemory.buffer`), in which case `nbytes` is ignored.
    pub fn init(self, nbytes: int, adopt: any = null) {
        self.handle = if adopt == null { __prim__.shared_buffer_new(nbytes) } else { adopt }
    }

    #: The size in bytes.
    pub fn len(self) -> int { return __prim__.shared_buffer_len(self.handle) }

    #: A view of `count` 64-bit floats starting at byte `offset` (a multiple
    #: of 8). A negative `count` runs to the end of the buffer. Storing an int
    #: stores it as a float.
    pub fn f64(self, offset: int = 0, count: int = -1) -> list[float] {
        return __prim__.shared_view(self.handle, 2, offset, count)
    }

    #: A view of `count` 64-bit ints starting at byte `offset` (a multiple of
    #: 8). A negative `count` runs to the end of the buffer.
    pub fn i64(self, offset: int = 0, count: int = -1) -> list[int] {
        return __prim__.shared_view(self.handle, 1, offset, count)
    }

    #: A view of `count` bytes starting at byte `offset`, read and written as
    #: bools: a nonzero byte reads as `true`, and `true` stores 1.
    pub fn u8(self, offset: int = 0, count: int = -1) -> list[bool] {
        return __prim__.shared_view(self.handle, 3, offset, count)
    }

    fn __len__(self) -> int { return self.len() }
}

#: Read element `i` of an i64 or f64 shared view atomically.
pub fn atomic_load(view: list[any], i: int) -> any { return __prim__.shared_view_load(view, i) }

#: Write element `i` of an i64 or f64 shared view atomically.
pub fn atomic_store(view: list[any], i: int, value: any) -> void {
    __prim__.shared_view_store(view, i, value)
}

#: Add `delta` to element `i` of an i64 or f64 shared view atomically and
#: return the value after the addition. On an f64 view this retries a
#: compare-and-swap until no other isolate interferes.
pub fn atomic_add(view: list[any], i: int, delta: any) -> any {
    return __prim__.shared_view_add(view, i, delta)
}

#: Store `desired` into element `i` only if it holds `expected`, atomically,
#: and report whether it did. Floats compare by their bits.
pub fn atomic_cas(view: list[any], i: int, expected: any, desired: any) -> bool {
    return __prim__.shared_view_cas(view, i, expected, desired)
}

#: Store `value` into element `i` atomically and return the value it replaced.
pub fn atomic_exchange(view: list[any], i: int, value: any) -> any {
    return __prim__.shared_view_exchange(view, i, value)
}

#: The type of an atomic field in a `@shared` class: `atomic[int]` or
#: `atomic[float]`.
#:
#: Reading the field gives an `atomic` bound to the field's memory, and every
#: operation on it is atomic across isolates. Assigning an int or float to the
#: field stores it atomically.
#:
#:     @shared
#:     class Stats {
#:         pub var hits: atomic[int]
#:     }
#:
#:     let s = Stats()
#:     s.hits.add(2)
#:     s.hits.load()    # 2
pub class atomic[T] {
    let cell: list[any]

    #: Bind to a one-element shared view; `@shared` classes make these.
    pub fn init(self, cell: list[any]) { self.cell = cell }

    #: Return the current value.
    pub fn load(self) -> T { return __prim__.shared_view_load(self.cell, 0) }

    #: Replace the value.
    pub fn store(self, value: T) -> void { __prim__.shared_view_store(self.cell, 0, value) }

    #: Add `delta` and return the value after the addition.
    pub fn add(self, delta: T) -> T { return __prim__.shared_view_add(self.cell, 0, delta) }

    #: Store `desired` only if the value is `expected`; report whether it did.
    pub fn cas(self, expected: T, desired: T) -> bool {
        return __prim__.shared_view_cas(self.cell, 0, expected, desired)
    }

    #: Store `value` and return the value it replaced.
    pub fn exchange(self, value: T) -> T {
        return __prim__.shared_view_exchange(self.cell, 0, value)
    }

    fn __str__(self) -> str { return f"atomic({self.load()})" }
}
