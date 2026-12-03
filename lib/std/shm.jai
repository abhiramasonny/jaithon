#: POSIX shared memory shared between processes, with typed and atomic access
#: and a cross-process wait/wake on a 32-bit word.
#:
#: A segment is named (`"/jairos.0.camera"`: a leading slash, and under 31
#: characters to fit macOS). Offsets passed to every accessor count from the
#: start of the usable area; a 128-byte header in front holds a magic number,
#: the creator's pid and up to 13 owner pids, and is never exposed.
#:
#: `u64` values travel as `int` holding the same 64 bits, so a value above
#: 2^63 reads back negative. Typed reads and atomics need an aligned offset
#: (4 bytes for `u32`, 8 for `u64` and `f64`) and raise `ValueError` otherwise.
#: Out-of-range offsets raise `IndexError`.
#:
#: Segments are private to one user: every process sharing one must run as the
#: same user, because `open` rejects segments owned by someone else.
#:
#: Every process that opens a segment records its pid as an owner and removes
#: it on `close`. `reap` clears owners that died without closing, so a
#: registry can tell when a segment is orphaned and `unlink` it.
#:
#: Waking uses `os_sync_wait_on_address` on macOS 14.4 and later, falling back
#: to `__ulock_wait` before that (set `JAITHON_SHM_ULOCK=1` to force the
#: fallback), and `futex` on Linux, all in their cross-process forms.
#:
#: ```
#: let seg = SharedMemory.create("/jaithon.doc", 64)
#: seg.write_u64(0, 7)
#: seg.fetch_add_u64(0, 1)        # 7
#: seg.read_u64(0)                # 8
#: seg.close()
#: SharedMemory.unlink("/jaithon.doc")
#: ```

from std.isolate import SharedBuffer

#: Bytes in front of the usable area of every segment.
pub const HEADER_BYTES: int = 128

#: Whether a process with id `pid` exists (it may belong to another user).
pub fn pid_alive(pid: int) -> bool { return __prim__.shm_pid_alive(pid) }

#: A failed shared memory call. `errno` is the C error number.
pub class ShmError extends OSError {
    #: The C `errno` of the failed call.
    pub let errno: int

    #: Record `message` and the C error number `errno`.
    fn init(self, message: str, errno: int) {
        super(message)
        self.errno = errno
    }
}

fn _check(code: int, what: str) -> int {
    if code < 0 {
        let number = -code
        throw ShmError(f"{what}: {__prim__.net_strerror(number)} (errno {number})", number)
    }
    return code
}

#: One mapped shared memory segment.
pub class SharedMemory {
    var handle: int

    #: The segment name, with its leading slash.
    pub let name: str

    #: Adopt the open `handle`; use `create` or `open`.
    fn init(self, handle: int, name: str) {
        self.handle = handle
        self.name = name
    }

    #: Create a segment of `size` usable bytes, zero filled, and map it.
    #:
    #: If `name` already exists it is opened instead, unless `exclusive` is
    #: true, which raises `ShmError` (`EEXIST`) so a stale segment is noticed.
    #: A new segment is created with mode 0600 and `O_EXCL`. An existing one
    #: must belong to this user with no group or other permission bits, or
    #: `ShmError` (`EPERM`) is raised, unless `shared_with_group` is true.
    pub static fn create(
        name: str,
        size: int,
        exclusive: bool = false,
        shared_with_group: bool = false
    ) -> SharedMemory {
        var mode = 1
        if exclusive { mode = 2 }
        if shared_with_group { mode += 4 }
        let handle = _check(__prim__.shm_open(name, size, mode), f"create({name})")
        return SharedMemory(handle, name)
    }

    #: Map the existing segment `name`. Raises `ShmError` (`ENOENT`) if absent.
    #:
    #: Refuses a segment owned by another user or with group or other
    #: permission bits (`EPERM`), so a name cannot be squatted by someone
    #: else, unless `shared_with_group` is true. A header that does not fit the
    #: segment's real size raises `ShmError` (`EPROTO`).
    pub static fn open(name: str, shared_with_group: bool = false) -> SharedMemory {
        var mode = 0
        if shared_with_group { mode = 4 }
        let handle = _check(__prim__.shm_open(name, 0, mode), f"open({name})")
        return SharedMemory(handle, name)
    }

    #: Remove `name` from the system. Mappings stay valid until closed.
    pub static fn unlink(name: str) -> void {
        let _done = _check(__prim__.shm_unlink(name), f"unlink({name})")
    }

    #: Whether `name` exists right now.
    pub static fn exists(name: str) -> bool {
        let found = __prim__.shm_open(name, 0, 0)
        if found < 0 { return false }
        let _closed = __prim__.shm_close(found)
        return true
    }

    #: Unmap the segment and drop this process from its owners.
    pub fn close(self) -> void {
        if self.handle > 0 {
            let _done = __prim__.shm_close(self.handle)
            self.handle = 0
        }
    }

    #: Whether `close` has not been called.
    pub fn is_open(self) -> bool { return self.handle > 0 }

    #: The whole mapping, header included, as a `SharedBuffer` whose typed views read and write the
    #: segment in place: usable offset `o` is byte `HEADER_BYTES + o` of the buffer. It is a mapping of
    #: its own, so views stay valid after `close`.
    pub fn buffer(self) -> SharedBuffer {
        return SharedBuffer(0, adopt: __prim__.shm_buffer(self.handle))
    }

    #: The usable size in bytes.
    pub fn size(self) -> int { return __prim__.shm_size(self.handle) }

    #: The pid of the process that created the segment.
    pub fn creator_pid(self) -> int { return __prim__.shm_creator_pid(self.handle) }

    #: The pids recorded as owners, dead ones included until `reap`.
    pub fn owners(self) -> list[int] { return __prim__.shm_owners(self.handle) }

    #: Clear owners whose process is gone and return how many are still alive.
    pub fn reap(self) -> int { return __prim__.shm_reap(self.handle) }

    #: Read the `u32` at `offset`.
    pub fn read_u32(self, offset: int) -> int { return __prim__.shm_read_u32(self.handle, offset) }

    #: Write the `u32` `value` at `offset`.
    pub fn write_u32(self, offset: int, value: int) -> void {
        __prim__.shm_write_u32(self.handle, offset, value)
    }

    #: Read the `u64` at `offset`.
    pub fn read_u64(self, offset: int) -> int { return __prim__.shm_read_u64(self.handle, offset) }

    #: Write the `u64` `value` at `offset`.
    pub fn write_u64(self, offset: int, value: int) -> void {
        __prim__.shm_write_u64(self.handle, offset, value)
    }

    #: Read the `f64` at `offset`.
    pub fn read_f64(self, offset: int) -> float {
        return __prim__.shm_read_f64(self.handle, offset)
    }

    #: Write the `f64` `value` at `offset`.
    pub fn write_f64(self, offset: int, value: float) -> void {
        __prim__.shm_write_f64(self.handle, offset, value)
    }

    #: Read `count` bytes starting at `offset`.
    pub fn read_bytes(self, offset: int, count: int) -> bytes {
        return __prim__.shm_read_bytes(self.handle, offset, count)
    }

    #: Write `data` at `offset` and return the number of bytes written.
    pub fn write_bytes(self, offset: int, data: bytes) -> int {
        return __prim__.shm_write_bytes(self.handle, offset, data)
    }

    #: Load the `u64` at `offset` with acquire ordering.
    pub fn load_acquire_u64(self, offset: int) -> int {
        return __prim__.shm_load_u64(self.handle, offset)
    }

    #: Store the `u64` `value` at `offset` with release ordering.
    pub fn store_release_u64(self, offset: int, value: int) -> void {
        __prim__.shm_store_u64(self.handle, offset, value)
    }

    #: Atomically add `delta` to the `u64` at `offset` and return the old value.
    pub fn fetch_add_u64(self, offset: int, delta: int) -> int {
        return __prim__.shm_fetch_add_u64(self.handle, offset, delta)
    }

    #: Atomically set the `u64` at `offset` to `desired` if it equals `expected`.
    #:
    #: Returns whether the swap happened.
    pub fn cas_u64(self, offset: int, expected: int, desired: int) -> bool {
        return __prim__.shm_cas_u64(self.handle, offset, expected, desired)
    }

    #: Load the `u32` at `offset` with acquire ordering.
    pub fn load_acquire_u32(self, offset: int) -> int {
        return __prim__.shm_load_u32(self.handle, offset)
    }

    #: Store the `u32` `value` at `offset` with release ordering.
    pub fn store_release_u32(self, offset: int, value: int) -> void {
        __prim__.shm_store_u32(self.handle, offset, value)
    }

    #: Atomically add `delta` to the `u32` at `offset` and return the old value.
    pub fn fetch_add_u32(self, offset: int, delta: int) -> int {
        return __prim__.shm_fetch_add_u32(self.handle, offset, delta)
    }

    #: Atomically set the `u32` at `offset` to `desired` if it equals `expected`.
    pub fn cas_u32(self, offset: int, expected: int, desired: int) -> bool {
        return __prim__.shm_cas_u32(self.handle, offset, expected, desired)
    }

    #: Sleep while the `u32` at `offset` equals `expected`.
    #:
    #: Returns true when woken or when the word already differs, false when
    #: `timeout_ns` nanoseconds pass first (negative waits forever, 0 only
    #: checks). May also return true spuriously, so re-check the word in a loop.
    pub fn wait_u32(self, offset: int, expected: int, timeout_ns: int = -1) -> bool {
        return __prim__.shm_wait_u32(self.handle, offset, expected, timeout_ns)
    }

    #: Wake up to `count` processes waiting on the `u32` at `offset`.
    #:
    #: A `count` of 1 wakes one waiter; any other value wakes all of them on
    #: macOS and up to `count` on Linux (zero or negative means all).
    pub fn wake_u32(self, offset: int, count: int = 1) -> void {
        __prim__.shm_wake_u32(self.handle, offset, count)
    }
}
