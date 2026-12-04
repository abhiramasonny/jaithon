#: The host registry: one shared memory segment per domain (`/jairos.<domain>.registry`) where every
#: process lists its runtimes (each with a doorbell word), nodes and endpoints, reaped when they die.
from std.json import parse, stringify
from std.os import env
from std.shm import ShmError
from std.time import monotonic_ns

const MAGIC: int = 0x4A524731
const VERSION: int = 1
const H_CHANGE_WORD: int = 8
const H_CHANGES: int = 16
const H_RT_HWM: int = 24
const H_ENT_HWM: int = 32
const H_ENT_HINT: int = 40
const H_LAST_REAP: int = 48
const H_HOST_ID: int = 64
const HEADER: int = 4096
const RT_SLOTS: int = 1024
const RT_BYTES: int = 64
const RT_BASE: int = HEADER
const ENT_SLOTS: int = 4096
const ENT_BYTES: int = 2048
const ENT_HEAD: int = 32
const ENT_BASE: int = RT_BASE + RT_SLOTS * RT_BYTES
const SIZE: int = ENT_BASE + ENT_SLOTS * ENT_BYTES
const FREE: int = 0
const LIVE: int = 1
const BUSY: int = 2
const REAP_EVERY_NS: int = 50_000_000

#: Raised when the registry is full, damaged or from an incompatible build.
pub class RegistryError extends RuntimeError {
    pub fn init(self, message: str) { super(message) }
}

#: `/jairos.<domain>.registry`, or `/jairos.<domain>.<tag>.registry` for a host tag (several
#: simulated hosts on one machine, or a process kept to itself).
pub fn registry_name(domain_id: int, tag: str = "") -> str {
    if tag == "" { return f"/jairos.{domain_id}.registry" }
    return f"/jairos.{domain_id}.{tag}.registry"
}

#: Open (creating if needed) the shared memory segment `name` of `size` usable bytes; returns the
#: handle the `__prim__.shm_*` accessors take.
pub fn shm_open_handle(name: str, size: int, create: bool) -> int {
    let mode = if create { 1 } else { 0 }
    let code = __prim__.shm_open(name, size, mode)
    if code < 0 {
        let number = -code
        throw ShmError(f"open({name}): {__prim__.net_strerror(number)} (errno {number})", number)
    }
    return code
}

#: Whether host-wide discovery is on for a context: off when `ROS_AUTOMATIC_DISCOVERY_RANGE=OFF`
#: or `JAIROS_HOST=0`, and for contexts on a manual (injected) time source, which are hermetic.
pub fn host_enabled(requested: bool?, manual_time: bool) -> bool {
    if requested != null { return requested }
    if manual_time { return false }
    if (env("ROS_AUTOMATIC_DISCOVERY_RANGE") ?? "").upper() == "OFF" { return false }
    return (env("JAIROS_HOST") ?? "1") != "0"
}

fn _lease_ns() -> int {
    let ms = (env("JAIROS_LEASE_MS") ?? "60000").to_int() ?? 60000
    return ms * 1_000_000
}

#: This process's view of one domain's registry. Copies sent to other isolates use the same
#: mapping (the handle is process-wide).
pub class HostRegistry {
    pub let domain_id: int
    pub let name: str
    #: The `__prim__.shm_*` handle of the registry segment.
    pub let handle: int
    pub let pid: int
    #: A random number that tells this process's entries from those of an earlier process that
    #: had the same pid.
    pub let token: int
    pub let lease_ns: int
    #: This process's network data socket and address, used to wake an isolate that sleeps on its
    #: network receive socket instead of its doorbell; -1 when the process is off the network.
    pub var wake_fd: int
    pub var wake_ip: str

    pub fn init(self, domain_id: int, pid: int, tag: str = "") {
        self.domain_id = domain_id
        self.name = registry_name(domain_id, tag)
        self.pid = pid
        self.token = __prim__.random_u64() & 0x7FFFFFFFFFFFFFFF
        self.lease_ns = _lease_ns()
        self.wake_fd = -1
        self.wake_ip = ""
        let h = shm_open_handle(self.name, SIZE, true)
        self.handle = h
        if __prim__.shm_size(h) < SIZE {
            throw RegistryError(
                f"{self.name} is {__prim__.shm_size(h)} bytes, this build needs {SIZE}; stop every jaiROS process and remove it (std.shm SharedMemory.unlink(\"{self.name}\"))"
            )
        }
        if __prim__.shm_cas_u32(h, 0, 0, MAGIC) { __prim__.shm_store_u32(h, 4, VERSION) }
        let deadline = monotonic_ns() + 200_000_000
        while __prim__.shm_load_u32(h, 4) != VERSION and monotonic_ns() < deadline { }
        if __prim__.shm_load_u32(h, 0) != MAGIC or __prim__.shm_load_u32(h, 4) != VERSION {
            throw RegistryError(
                f"{self.name} has an unknown layout; stop every jaiROS process and remove it (std.shm SharedMemory.unlink(\"{self.name}\"))"
            )
        }
        self.reap(true)
    }

    #: The id every process on this host (registry) shares on the network, set by the first to ask.
    pub fn host_id(self) -> int {
        let h = self.handle
        let have = __prim__.shm_load_u64(h, H_HOST_ID)
        if have != 0 { return have }
        let mine = __prim__.random_u64() & 0x3FFFFFFFFFFFFFFF | 1
        __prim__.shm_cas_u64(h, H_HOST_ID, 0, mine)
        return __prim__.shm_load_u64(h, H_HOST_ID)
    }

    #: How many graph changes the registry has seen.
    pub fn changes(self) -> int { return __prim__.shm_load_u64(self.handle, H_CHANGES) }

    #: Record a graph change: bump the counter and ring every runtime's doorbell. Returns the
    #: counter value this bump set.
    pub fn bump(self) -> int {
        let h = self.handle
        let reached = __prim__.shm_fetch_add_u64(h, H_CHANGES, 1) + 1
        __prim__.shm_fetch_add_u32(h, H_CHANGE_WORD, 1)
        __prim__.shm_wake_u32(h, H_CHANGE_WORD, 0)
        let top = __prim__.shm_load_u64(h, H_RT_HWM)
        for i in 0..top {
            if __prim__.shm_load_u32(h, RT_BASE + i * RT_BYTES) == LIVE { self.ring(i) }
        }
        return reached
    }

    #: Wait until the change counter moves past `seen` or `timeout_ns` passes.
    pub fn wait_change(self, seen: int, timeout_ns: int) -> bool {
        let word = __prim__.shm_load_u32(self.handle, H_CHANGE_WORD)
        if self.changes() != seen { return true }
        __prim__.shm_wait_u32(self.handle, H_CHANGE_WORD, word, timeout_ns)
        return self.changes() != seen
    }

    #: Claim a runtime slot (a doorbell) for an isolate of this process; returns its index.
    pub fn claim_runtime(self) -> int {
        let h = self.handle
        for i in 0..RT_SLOTS {
            let at = RT_BASE + i * RT_BYTES
            if __prim__.shm_load_u32(h, at) != FREE { continue }
            if not __prim__.shm_cas_u32(h, at, FREE, BUSY) { continue }
            __prim__.shm_store_u32(h, at + 8, 0)
            __prim__.shm_store_u64(h, at + 16, self.pid)
            __prim__.shm_store_u64(h, at + 24, monotonic_ns())
            __prim__.shm_store_u64(h, at + 32, self.token)
            __prim__.shm_store_u32(h, at, LIVE)
            loop {
                let top = __prim__.shm_load_u64(h, H_RT_HWM)
                if top > i or __prim__.shm_cas_u64(h, H_RT_HWM, top, i + 1) { break }
            }
            return i
        }
        throw RegistryError(f"{self.name}: all {RT_SLOTS} runtime slots are taken")
    }

    #: Give a runtime slot back.
    pub fn release_runtime(self, slot: int) -> void {
        let at = RT_BASE + slot * RT_BYTES
        if __prim__.shm_load_u64(self.handle, at + 16) == self.pid {
            __prim__.shm_store_u32(self.handle, at, FREE)
        }
    }

    #: Whether runtime `slot` still belongs to this process.
    pub fn owns_runtime(self, slot: int) -> bool {
        let at = RT_BASE + slot * RT_BYTES
        let h = self.handle
        return __prim__.shm_load_u32(h, at) == LIVE and
            __prim__.shm_load_u64(h, at + 16) == self.pid and
            __prim__.shm_load_u64(h, at + 32) == self.token
    }

    #: Offset of runtime `slot`'s doorbell word.
    pub fn bell(self, slot: int) -> int { return RT_BASE + slot * RT_BYTES + 4 }

    #: Ring runtime `slot`'s doorbell: bump it and wake its isolate if it sleeps.
    pub fn ring(self, slot: int) -> void {
        let at = RT_BASE + slot * RT_BYTES
        __prim__.shm_fetch_add_u32(self.handle, at + 4, 1)
        let sleeping = __prim__.shm_load_u32(self.handle, at + 8)
        if sleeping == 1 {
            __prim__.shm_wake_u32(self.handle, at + 4, 0)
        } elif sleeping == 2 and self.wake_fd >= 0 {
            let _sent = __prim__.net_send_to(
                self.wake_fd,
                bytes("w"),
                self.wake_ip,
                __prim__.shm_load_u32(self.handle, at + 40)
            )
        }
    }

    #: Mark runtime `slot` as sleeping on its network receive socket (port `port`): rings from this
    #: process reach it with a datagram instead of a futex wake.
    pub fn sleep_on_socket(self, slot: int, port: int) -> void {
        let at = RT_BASE + slot * RT_BYTES
        __prim__.shm_store_u32(self.handle, at + 40, port)
        __prim__.shm_store_u32(self.handle, at + 8, 2)
    }

    #: Note that runtime `slot` is alive now.
    pub fn heartbeat(self, slot: int, now: int) -> void {
        __prim__.shm_store_u64(self.handle, RT_BASE + slot * RT_BYTES + 24, now)
    }

    #: List `record` (JSON-able) under this process, or with `shared` under no process (the network
    #: speaker's imports, which outlive the speaker and are never reaped); returns the entry slot.
    pub fn put(self, record: dict[str, any], shared: bool = false) -> int {
        let data = bytes(stringify(record))
        if data.len() > ENT_BYTES - ENT_HEAD {
            throw RegistryError(
                f"a graph record of {data.len()} bytes does not fit a registry entry ({ENT_BYTES - ENT_HEAD}); shorten the names"
            )
        }
        let h = self.handle
        let start = __prim__.shm_fetch_add_u64(h, H_ENT_HINT, 1) % ENT_SLOTS
        for k in 0..ENT_SLOTS {
            let i = (start + k) % ENT_SLOTS
            let at = ENT_BASE + i * ENT_BYTES
            if __prim__.shm_load_u32(h, at) != FREE { continue }
            if not __prim__.shm_cas_u32(h, at, FREE, BUSY) { continue }
            __prim__.shm_write_bytes(h, at + ENT_HEAD, data)
            __prim__.shm_store_u32(h, at + 4, data.len())
            __prim__.shm_store_u64(h, at + 8, if shared { 0 } else { self.pid })
            __prim__.shm_store_u64(h, at + 24, if shared { 0 } else { self.token })
            __prim__.shm_store_u32(h, at, LIVE)
            loop {
                let top = __prim__.shm_load_u64(h, H_ENT_HWM)
                if top > i or __prim__.shm_cas_u64(h, H_ENT_HWM, top, i + 1) { break }
            }
            return i
        }
        throw RegistryError(f"{self.name}: all {ENT_SLOTS} entries are taken")
    }

    #: Remove entry `slot` if this process owns it.
    pub fn drop(self, slot: int) -> void {
        let at = ENT_BASE + slot * ENT_BYTES
        let h = self.handle
        if __prim__.shm_load_u64(h, at + 8) == self.pid and
            __prim__.shm_load_u64(h, at + 24) == self.token {
            __prim__.shm_cas_u32(h, at, LIVE, FREE)
        }
    }

    #: Remove entry `slot` whoever listed it (for the shared entries of `put(shared: true)`).
    pub fn drop_any(self, slot: int) -> void {
        let at = ENT_BASE + slot * ENT_BYTES
        __prim__.shm_cas_u32(self.handle, at, LIVE, FREE)
    }

    #: Whether entry `slot` is still this process's.
    pub fn owns(self, slot: int) -> bool {
        let at = ENT_BASE + slot * ENT_BYTES
        let h = self.handle
        return __prim__.shm_load_u32(h, at) == LIVE and
            __prim__.shm_load_u64(h, at + 8) == self.pid and
            __prim__.shm_load_u64(h, at + 24) == self.token
    }

    #: Every live entry of other processes as `(slot, pid, record)`.
    pub fn others(self) -> list[(int, int, dict[str, any])] {
        let h = self.handle
        var out: list[(int, int, dict[str, any])] = []
        let top = __prim__.shm_load_u64(h, H_ENT_HWM)
        for i in 0..top {
            let at = ENT_BASE + i * ENT_BYTES
            if __prim__.shm_load_u32(h, at) != LIVE { continue }
            let owner = __prim__.shm_load_u64(h, at + 8)
            if owner == self.pid { continue }
            let n = __prim__.shm_load_u32(h, at + 4)
            let text = __prim__.shm_read_bytes(h, at + ENT_HEAD, n).decode()
            if __prim__.shm_load_u32(h, at) != LIVE { continue }
            out.push((i, owner, parse(text)))
        }
        return out
    }

    #: Every live entry, this process's included, as `(slot, pid, record)`.
    pub fn entries(self) -> list[(int, int, dict[str, any])] {
        let h = self.handle
        var out: list[(int, int, dict[str, any])] = []
        let top = __prim__.shm_load_u64(h, H_ENT_HWM)
        for i in 0..top {
            let at = ENT_BASE + i * ENT_BYTES
            if __prim__.shm_load_u32(h, at) != LIVE { continue }
            let owner = __prim__.shm_load_u64(h, at + 8)
            let n = __prim__.shm_load_u32(h, at + 4)
            let text = __prim__.shm_read_bytes(h, at + ENT_HEAD, n).decode()
            if __prim__.shm_load_u32(h, at) != LIVE { continue }
            out.push((i, owner, parse(text)))
        }
        return out
    }

    #: Free the runtime slots and entries of processes that died (or whose every runtime missed
    #: its heartbeat lease) and unlink the segments their publishers left. Runs at most every 50 ms
    #: host-wide unless `force`. Returns how many entries went.
    pub fn reap(self, force: bool = false) -> int {
        let h = self.handle
        let now = monotonic_ns()
        let last = __prim__.shm_load_u64(h, H_LAST_REAP)
        if not force and now - last < REAP_EVERY_NS { return 0 }
        if not __prim__.shm_cas_u64(h, H_LAST_REAP, last, now) and not force { return 0 }
        var alive_pids: dict[int, bool] = {}
        var dead_pids: dict[int, bool] = {}
        let top = __prim__.shm_load_u64(h, H_RT_HWM)
        for i in 0..top {
            let at = RT_BASE + i * RT_BYTES
            if __prim__.shm_load_u32(h, at) != LIVE { continue }
            let p = __prim__.shm_load_u64(h, at + 16)
            let fresh = now - __prim__.shm_load_u64(h, at + 24) < self.lease_ns
            if p == self.pid or __prim__.shm_pid_alive(p) and fresh {
                alive_pids[p] = true
                continue
            }
            if __prim__.shm_cas_u32(h, at, LIVE, BUSY) {
                dead_pids[p] = true
                __prim__.shm_store_u32(h, at, FREE)
            }
        }
        var gone = 0
        let etop = __prim__.shm_load_u64(h, H_ENT_HWM)
        for i in 0..etop {
            let at = ENT_BASE + i * ENT_BYTES
            if __prim__.shm_load_u32(h, at) != LIVE { continue }
            let p = __prim__.shm_load_u64(h, at + 8)
            if p == 0 or p == self.pid or alive_pids.has(p) { continue }
            if not dead_pids.has(p) and __prim__.shm_pid_alive(p) { continue }
            let n = __prim__.shm_load_u32(h, at + 4)
            let text = __prim__.shm_read_bytes(h, at + ENT_HEAD, n).decode()
            if not __prim__.shm_cas_u32(h, at, LIVE, BUSY) { continue }
            let rec = parse(text)
            if rec["k"] == "seg" { unlink_segments(rec["seg"]) }
            __prim__.shm_store_u32(h, at, FREE)
            gone += 1
        }
        if gone > 0 or dead_pids.len() > 0 { self.bump() }
        return gone
    }

    #: Unmap the registry.
    pub fn close(self) -> void { __prim__.shm_close(self.handle) }
}

#: Unlink a publisher's segment `name` and its large-message pools.
pub fn unlink_segments(name: str) -> void {
    __prim__.shm_unlink(name)
    for g in 1..LARGE_GENS { __prim__.shm_unlink(f"{name}L{g:x}") }
}

#: How many large-message pool generations a publisher may create.
pub const LARGE_GENS: int = 16
