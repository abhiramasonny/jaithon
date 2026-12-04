#: Same-host transport: per-publisher shared memory segments with a refcounted slot pool, a queue of
#: slot indices per subscriber, loans, doorbell wake-ups, and the per-isolate port that drives them.
from std.isolate import Channel, Policy
from std.time import monotonic_ns
from .host import HostRegistry, LARGE_GENS, shm_open_handle, unlink_segments
from .security.crypto import nonce as seq_nonce, gcm_seal_shm, gcm_open_shm
from .security.guard import ALG_GCM, link_cipher, seal_payload

const SEG_MAGIC: int = 0x4A525432
const SG_MAGIC: int = 0
#: Segment header: slots in the small pool, and their stride in bytes.
pub const SG_N: int = 8
pub const SG_STRIDE: int = 12
const SG_READERS_VER: int = 32
const SG_SPACE: int = 36
const SG_WAITING: int = 40
const SG_LAST_PUB: int = 64
const SG_PID: int = 72
const SG_RT: int = 80
#: Segment header word: how payloads are protected (0 none; see `jairos.security`).
pub const SG_PROTECT: int = 88
#: Bytes before the first reader slot.
pub const SG_HEADER: int = 256
#: Reader slots per segment.
pub const READERS: int = 32
#: Bytes per reader slot.
pub const RD_BYTES: int = 256
#: Reader slot word: 2 while the slot is attached.
pub const RD_STATE: int = 0
const RD_RT: int = 4
#: Reader slot: the subscriber's pid.
pub const RD_PID: int = 8
#: Reader slot: the subscriber's id in its process.
pub const RD_SUB: int = 16
const RD_HEAD: int = 24
const RD_TAIL: int = 32
const RD_CAP: int = 40
const RD_FLAGS: int = 44
#: Reader slot: samples queued for the reader.
pub const RD_SENT: int = 48
#: Reader slot: samples evicted or dropped before the reader took them.
pub const RD_DROPPED: int = 56
const RD_SPACE: int = 64
const RD_WAITING: int = 68
const RD_GEN: int = 72
#: Reader slot: samples the reader took.
pub const RD_TAKEN: int = 80
#: Reader slot: the sum of publish-to-take ages in nanoseconds.
pub const RD_AGE_SUM: int = 88
#: Reader slot: the largest publish-to-take age in nanoseconds.
pub const RD_AGE_MAX: int = 96
#: Reader slot: the system time of the first and the last take.
pub const RD_FIRST: int = 104
pub const RD_LAST: int = 112
#: Reader slot: samples the reader rejected (failed authentication or decryption).
pub const RD_REJECTED: int = 120
#: Reader slot: the data key wrapped for this reader (state word, then 48 bytes).
pub const RD_KEY_STATE: int = 128
pub const RD_KEY: int = 136
const QUEUE: int = 1024
const QUEUE_BASE: int = SG_HEADER + READERS * RD_BYTES
#: Where the small slot pool starts.
pub const CHUNK_BASE: int = QUEUE_BASE + READERS * QUEUE * 4
const CH_REF: int = 0
const CH_HOLD: int = 4
const CH_SEQ: int = 8
const CH_TS: int = 16
const CH_EXPIRES: int = 24
const CH_LEN: int = 32
#: Bytes of slot header before the payload.
pub const CH_HEAD: int = 64
const LARGE_BIT: int = 0x80000000
const LG_HEADER: int = 64
const SMALL_PAYLOAD: int = 4032
const SMALL_POOL_BYTES: int = 64 * 1024 * 1024
const LARGE_POOL_BYTES: int = 256 * 1024 * 1024
const R_FREE: int = 0
const R_CLAIM: int = 1
const R_ACTIVE: int = 2
const R_CLOSING: int = 3
const F_KEEP_ALL: int = 1
const F_RELIABLE: int = 2
const SPIN_MIN_NS: int = 2_000
const SPIN_MAX_NS: int = 50_000

#: Inbox entry encoding for a message that is a `Loan` on a shared memory slot.
pub const ENC_LOAN: int = 4
#: Inbox entry encoding for native bytes (the same value endpoint.jai uses).
pub const ENC_NATIVE_BYTES: int = 1
#: `push` result: delivered.
pub const PUSH_OK: int = 0
#: `push` result: delivered after evicting the subscriber's oldest sample.
pub const PUSH_EVICTED: int = 1
#: `push` result: a KEEP_ALL subscriber stayed full for the whole timeout.
pub const PUSH_FULL: int = 2
#: `push` result: no slot could be had (best effort) or the link went stale.
pub const PUSH_DROPPED: int = 3

fn _round(n: int, to: int) -> int { return (n + to - 1) // to * to }

fn _hold(h: int, at: int, bit: int, on: bool) -> void {
    loop {
        let old = __prim__.shm_load_u32(h, at + CH_HOLD)
        let new = if on { old | bit } else { old & (0xFFFFFFFF ^ bit) }
        if old == new or __prim__.shm_cas_u32(h, at + CH_HOLD, old, new) { return }
    }
}

#: The name of a publisher's segment: `/jairos.<domain>.<16 hex digits>`.
pub fn segment_name(domain_id: int, topic: str, pid: int, pub_id: int, token: int) -> str {
    let digest = __prim__.bytes_sha256(f"{topic}|{pid}|{pub_id}|{token}").hex()
    return f"/jairos.{domain_id}.{digest.slice(0, 16)}"
}

class _Pool {
    pub let handle: int
    pub let stride: int
    pub let count: int
    pub let base: int
    pub var buf: any

    pub fn init(self, handle: int, stride: int, count: int, base: int) {
        self.handle = handle
        self.stride = stride
        self.count = count
        self.base = base
        self.buf = null
    }

    pub fn buffer(self) -> any {
        if self.buf == null { self.buf = __prim__.shm_buffer(self.handle) }
        return self.buf
    }
}

#: A message slot lent out of a pool: the publisher writes it in place before `publish`, a
#: subscription reads it in place. Views (`f64`, `i64`, `u8`) are typed lists over the slot's bytes.
pub class Loan {
    #: Payload bytes.
    pub let size: int
    #: The slot reference (pool and index).
    pub let ref: int
    #: The segment name holding the slot.
    pub let segment: str
    #: The usable offset of the payload in that segment.
    pub let offset: int
    #: Bytes the message currently uses (set by `set`, `write` or the sender).
    pub var length: int
    let handle: int
    let buf: any
    let base: int
    let owner: any
    var released: bool
    var copy: any

    pub fn init(
        self,
        size: int,
        ref: int,
        segment: str,
        offset: int,
        handle: int,
        buf: any,
        base: int,
        owner: any,
        length: int
    ) {
        self.size = size
        self.ref = ref
        self.segment = segment
        self.offset = offset
        self.handle = handle
        self.buf = buf
        self.base = base
        self.owner = owner
        self.length = length
        self.released = false
        self.copy = null
    }

    #: A read-only loan over a private copy of `data` (a verified sample of a protected topic), with
    #: the same typed views as a slot in shared memory.
    pub static fn private(data: bytes, segment: str) -> Loan {
        let l = Loan(
            data.len(),
            -1,
            segment,
            0,
            -1,
            __prim__.shared_buffer_from_bytes(data),
            0,
            null,
            data.len()
        )
        l.copy = data
        return l
    }

    #: A view of `count` float64 values from byte `offset` of the payload (8-byte aligned).
    pub fn f64(self, offset: int = 0, count: int = -1) -> list[float] {
        let n = if count < 0 { (self.size - offset) // 8 } else { count }
        return __prim__.shared_view(self.buf, 2, self.base + offset, n)
    }

    #: A view of `count` int64 values from byte `offset` of the payload (8-byte aligned).
    pub fn i64(self, offset: int = 0, count: int = -1) -> list[int] {
        let n = if count < 0 { (self.size - offset) // 8 } else { count }
        return __prim__.shared_view(self.buf, 1, self.base + offset, n)
    }

    #: A view of `count` bytes from byte `offset`, read and written as bools.
    pub fn u8(self, offset: int = 0, count: int = -1) -> list[bool] {
        let n = if count < 0 { self.size - offset } else { count }
        return __prim__.shared_view(self.buf, 3, self.base + offset, n)
    }

    #: Copy `data` into the payload at `offset`.
    pub fn write(self, offset: int, data: bytes) -> void {
        if offset + data.len() > self.size {
            throw ValueError(f"{data.len()} bytes at {offset} overrun a {self.size}-byte loan")
        }
        __prim__.shm_write_bytes(self.handle, self.offset + offset, data)
        if offset + data.len() > self.length { self.length = offset + data.len() }
    }

    #: Write `msg` (its native encoding) into the payload.
    pub fn set(self, msg: any) -> void {
        let data = msg.to_native()
        self.length = 0
        self.write(0, data)
    }

    #: A copy of the payload's used bytes.
    pub fn bytes(self) -> bytes {
        if self.copy != null { return self.copy.slice(0, self.length) }
        return __prim__.shm_read_bytes(self.handle, self.offset, self.length)
    }

    #: Decode the payload as a `cls` message (a copy).
    pub fn get(self, cls: any) -> any { return cls.from_native(self.bytes()) }

    #: `"<segment>+<offset>"`: the same string in every process that sees this slot.
    pub fn address(self) -> str { return f"{self.segment}+{self.offset}" }

    #: Mark the loan as handed to `publish`, which owns the slot from then on.
    pub fn hand_off(self) -> void { self.released = true }

    #: Give the slot back (subscriptions do this after the callback). Safe to call twice.
    pub fn release(self) -> void {
        if self.released { return }
        self.released = true
        if self.owner != null and self.ref >= 0 { self.owner.release(self.ref) }
    }

    fn __repr__(self) -> str { return f"Loan({self.address()}, {self.length}/{self.size} bytes)" }
}

#: The pools shared by a writer and its readers: chunk lookup by reference and slot release.
class _Pools {
    pub let name: str
    pub let main: _Pool
    pub var large: dict[int, _Pool]

    pub fn init(self, name: str, main: _Pool) {
        self.name = name
        self.main = main
        self.large = {}
    }

    pub fn pool_of(self, ref: int) -> _Pool {
        if ref & LARGE_BIT == 0 { return self.main }
        let gen = ref >> 24 & 127
        let found = self.large.get(gen)
        if found != null { return found }
        let h = shm_open_handle(f"{self.name}L{gen:x}", 0, false)
        let stride = __prim__.shm_load_u64(h, 8)
        let count = __prim__.shm_load_u32(h, 16)
        let p = _Pool(h, stride, count, LG_HEADER)
        self.large[gen] = p
        return p
    }

    pub fn chunk_at(self, ref: int) -> int {
        let p = self.pool_of(ref)
        return p.base + (ref & 0xFFFFFF) * p.stride
    }

    pub fn release(self, ref: int) -> void {
        let p = self.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        let old = __prim__.shm_fetch_add_u32(p.handle, at + CH_REF, -1)
        if old == 1 and __prim__.shm_load_u32(self.main.handle, SG_WAITING) != 0 {
            __prim__.shm_fetch_add_u32(self.main.handle, SG_SPACE, 1)
            __prim__.shm_wake_u32(self.main.handle, SG_SPACE, 0)
        }
    }

    pub fn close(self) -> void {
        __prim__.shm_close(self.main.handle)
        for p in self.large.values() { __prim__.shm_close(p.handle) }
    }
}

#: The publisher end of a segment: allocates slots, writes samples, pushes slot indices to each
#: attached subscriber's queue and rings its doorbell.
pub class TopicWriter {
    pub let name: str
    pub let pools: _Pools
    let reg: HostRegistry
    let h: int
    let n: int
    let stride: int
    let depth: int
    var cursor: int
    var gens: int
    var bells: dict[int, bool]
    #: Bytes copied into the segment (loans published in place add nothing).
    pub var copied: int
    #: Loans published without a copy.
    pub var loans: int
    #: Payload protection (`security.guard.PROTECT_*`) and the data key, when protected.
    pub var mode: int
    pub var key: any
    pub var alg: int

    pub fn init(self, reg: HostRegistry, name: str, plain_size: int, depth: int, rt_slot: int) {
        self.mode = 0
        self.key = null
        self.alg = ALG_GCM
        self.reg = reg
        self.name = name
        let payload = if plain_size > 0 { _round(max(plain_size, 8), 8) } else { SMALL_PAYLOAD }
        let stride = _round(CH_HEAD + payload, 64)
        let want = min(4096, max(16, 2 * depth + 8))
        let n = max(4, min(want, SMALL_POOL_BYTES // stride))
        let size = CHUNK_BASE + n * stride
        let code = __prim__.shm_open(name, size, 2)
        if code < 0 { throw RuntimeError(f"cannot create {name}: {__prim__.net_strerror(-code)}") }
        self.h = code
        self.n = n
        self.stride = stride
        self.depth = depth
        self.pools = _Pools(name, _Pool(code, stride, n, CHUNK_BASE))
        __prim__.shm_store_u32(code, SG_N, n)
        __prim__.shm_store_u32(code, SG_STRIDE, stride)
        __prim__.shm_store_u64(code, SG_PID, reg.pid)
        __prim__.shm_store_u64(code, SG_RT, rt_slot)
        __prim__.shm_store_u32(code, SG_MAGIC, SEG_MAGIC)
        self.cursor = 0
        self.gens = 0
        self.bells = {}
        self.copied = 0
        self.loans = 0
    }

    #: The largest payload a small slot holds.
    pub fn small_payload(self) -> int { return self.stride - CH_HEAD }

    fn grab(self, p: _Pool, gen_bits: int) -> int {
        let h = p.handle
        for k in 0..p.count {
            let i = (self.cursor + k) % p.count
            let at = p.base + i * p.stride
            if __prim__.shm_load_u32(h, at + CH_REF) == 0 and
                __prim__.shm_cas_u32(h, at + CH_REF, 0, 1) {
                self.cursor = i + 1
                __prim__.shm_store_u32(h, at + CH_HOLD, 0)
                return gen_bits | i
            }
        }
        return -1
    }

    fn large_pool(self, length: int) -> int {
        var best = -1
        for (g, p) in self.pools.large.items() {
            if p.stride - CH_HEAD >= length and (best < 0 or g > best) { best = g }
        }
        if best >= 0 { return best }
        if self.gens + 1 >= LARGE_GENS {
            throw RuntimeError(
                f"{self.name}: too many large-message pools; message sizes grew {LARGE_GENS} times"
            )
        }
        self.gens += 1
        let g = self.gens
        let stride = _round(CH_HEAD + length + length // 4, 65536)
        let count = max(2, min(max(4, self.depth + 4), LARGE_POOL_BYTES // stride))
        let pname = f"{self.name}L{g:x}"
        let code = __prim__.shm_open(pname, LG_HEADER + count * stride, 2)
        if code < 0 { throw RuntimeError(f"cannot create {pname}: {__prim__.net_strerror(-code)}") }
        __prim__.shm_store_u64(code, 8, stride)
        __prim__.shm_store_u32(code, 16, count)
        self.pools.large[g] = _Pool(code, stride, count, LG_HEADER)
        return g
    }

    #: Take a free slot for `length` payload bytes, evicting the oldest queued samples of KEEP_LAST
    #: subscribers when the pool is exhausted, and waiting up to `timeout_ns` while KEEP_ALL
    #: subscribers hold every slot. Returns the slot reference with the writer's own reference
    #: held, or -1.
    pub fn alloc(self, length: int, timeout_ns: int) -> int {
        var p = self.pools.main
        var gen_bits = 0
        if length > self.small_payload() {
            let g = self.large_pool(length)
            p = self.pools.large[g]
            gen_bits = LARGE_BIT | g << 24
        }
        var ref = self.grab(p, gen_bits)
        if ref >= 0 { return ref }
        let deadline = monotonic_ns() + timeout_ns
        loop {
            var evicted = false
            for r in 0..READERS {
                let at = SG_HEADER + r * RD_BYTES
                if __prim__.shm_load_u32(self.h, at + RD_STATE) != R_ACTIVE { continue }
                if __prim__.shm_load_u32(self.h, at + RD_FLAGS) & F_KEEP_ALL != 0 { continue }
                if self.evict(r) { evicted = true }
            }
            ref = self.grab(p, gen_bits)
            if ref >= 0 { return ref }
            if not evicted and monotonic_ns() >= deadline { return -1 }
            if not evicted {
                __prim__.shm_store_u32(self.h, SG_WAITING, 1)
                let word = __prim__.shm_fetch_add_u32(self.h, SG_SPACE, 0)
                ref = self.grab(p, gen_bits)
                if ref >= 0 {
                    __prim__.shm_store_u32(self.h, SG_WAITING, 0)
                    return ref
                }
                __prim__.shm_wait_u32(
                    self.h,
                    SG_SPACE,
                    word,
                    min(1_000_000, max(0, deadline - monotonic_ns()))
                )
                __prim__.shm_store_u32(self.h, SG_WAITING, 0)
            }
        }
    }

    fn evict(self, r: int) -> bool {
        let at = SG_HEADER + r * RD_BYTES
        let head = __prim__.shm_load_u64(self.h, at + RD_HEAD)
        if head >= __prim__.shm_load_u64(self.h, at + RD_TAIL) { return false }
        let ref = __prim__.shm_load_u32(self.h, QUEUE_BASE + (r * QUEUE + head % QUEUE) * 4)
        if not __prim__.shm_cas_u64(self.h, at + RD_HEAD, head, head + 1) { return false }
        __prim__.shm_fetch_add_u64(self.h, at + RD_DROPPED, 1)
        self.pools.release(ref)
        return true
    }

    #: Write `data` (native encoding) as a new sample; returns its slot reference or -1.
    pub fn stage(
        self,
        data: bytes,
        ts: int,
        seq: int,
        expires: int,
        steady: int,
        timeout_ns: int
    ) -> int {
        let extra = if self.mode > 0 { 16 } else { 0 }
        let ref = self.alloc(data.len() + extra, timeout_ns)
        if ref < 0 { return -1 }
        let p = self.pools.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        if self.mode > 0 and self.alg == ALG_GCM {
            let aad = bytes(f"{self.name}|{seq}|{ts}")
            gcm_seal_shm(
                p.handle,
                at + CH_HEAD,
                data.len(),
                self.key,
                seq_nonce(seq),
                aad,
                self.mode == 2,
                data
            )
        } elif self.mode > 0 {
            __prim__.shm_write_bytes(
                p.handle,
                at + CH_HEAD,
                seal_payload(self.mode, self.key, self.name, seq, ts, data, self.alg)
            )
        } else {
            __prim__.shm_write_bytes(p.handle, at + CH_HEAD, data)
        }
        self.copied += data.len()
        self.stamp(ref, data.len() + extra, ts, seq, expires, steady)
        return ref
    }

    #: Protect the `length` bytes a loan wrote into slot `ref` in place (tag after them); returns the
    #: slot's new length, or -1 when the tag does not fit the slot.
    pub fn protect_slot(self, ref: int, length: int, seq: int, ts: int) -> int {
        let p = self.pools.pool_of(ref)
        if length + 16 > p.stride - CH_HEAD or self.alg != ALG_GCM { return -1 }
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        let aad = bytes(f"{self.name}|{seq}|{ts}")
        gcm_seal_shm(p.handle, at + CH_HEAD, length, self.key, seq_nonce(seq), aad, self.mode == 2)
        __prim__.shm_store_u32(p.handle, at + CH_LEN, length + 16)
        return length + 16
    }

    #: Fill in the header of slot `ref` before it is pushed.
    pub fn stamp(
        self,
        ref: int,
        length: int,
        ts: int,
        seq: int,
        expires: int,
        steady: int
    ) -> void {
        let p = self.pools.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        let h = p.handle
        __prim__.shm_store_u64(h, at + CH_SEQ, seq)
        __prim__.shm_store_u64(h, at + CH_TS, ts)
        __prim__.shm_store_u64(h, at + CH_EXPIRES, expires)
        __prim__.shm_store_u32(h, at + CH_LEN, length)
        __prim__.shm_store_u64(self.h, SG_LAST_PUB, steady)
    }

    #: Lend a slot of `length` bytes for writing in place; -1 ref if none could be had.
    pub fn loan(self, length: int, timeout_ns: int) -> Loan {
        let ref = self.alloc(length, timeout_ns)
        if ref < 0 {
            throw RuntimeError(f"{self.name}: no free slot to lend; subscribers hold them all")
        }
        let p = self.pools.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        let seg = if ref & LARGE_BIT == 0 {
            self.name
        } else {
            f"{self.name}L{(ref >> 24) & 127:x}"
        }
        return Loan(
            p.stride - CH_HEAD,
            ref,
            seg,
            at + CH_HEAD,
            p.handle,
            p.buffer(),
            128 + at + CH_HEAD,
            self.pools,
            length
        )
    }

    #: Protect every payload of this segment with `mode` under data `key`, and say so in the header.
    pub fn protect(self, mode: int, key: bytes) -> void {
        self.mode = mode
        self.key = key
        self.alg = link_cipher()
        __prim__.shm_store_u32(self.h, SG_PROTECT, mode | self.alg << 8)
    }

    #: Give reader slot `r` its wrapped data key (48 bytes).
    pub fn grant(self, r: int, wrapped: bytes) -> void {
        let at = SG_HEADER + r * RD_BYTES
        __prim__.shm_write_bytes(self.h, at + RD_KEY, wrapped)
        __prim__.shm_store_u32(self.h, at + RD_KEY_STATE, 1)
    }

    #: Find the active reader slot of subscription `sub_id` in process `pid` (any process when
    #: negative): `(slot, generation)` or `(-1, 0)`.
    pub fn reader_slot(self, pid: int, sub_id: int) -> (int, int) {
        for r in 0..READERS {
            let at = SG_HEADER + r * RD_BYTES
            if __prim__.shm_load_u32(self.h, at + RD_STATE) != R_ACTIVE { continue }
            if (pid < 0 or __prim__.shm_load_u64(self.h, at + RD_PID) == pid) and
                __prim__.shm_load_u64(self.h, at + RD_SUB) == sub_id {
                return (r, __prim__.shm_load_u32(self.h, at + RD_GEN))
            }
        }
        return (-1, 0)
    }

    #: Queue slot `ref` for reader `r` (generation `gen`), with a new reference for it.
    pub fn push(self, ref: int, r: int, gen: int, timeout_ns: int) -> int {
        let h = self.h
        let at = SG_HEADER + r * RD_BYTES
        if __prim__.shm_load_u32(h, at + RD_STATE) != R_ACTIVE or
            __prim__.shm_load_u32(h, at + RD_GEN) != gen {
            return PUSH_DROPPED
        }
        let cap = __prim__.shm_load_u32(h, at + RD_CAP)
        let keep_all = __prim__.shm_load_u32(h, at + RD_FLAGS) & F_KEEP_ALL != 0
        let tail = __prim__.shm_load_u64(h, at + RD_TAIL)
        var result = PUSH_OK
        if tail - __prim__.shm_load_u64(h, at + RD_HEAD) >= cap {
            if keep_all {
                let deadline = monotonic_ns() + timeout_ns
                loop {
                    __prim__.shm_store_u32(h, at + RD_WAITING, 1)
                    let word = __prim__.shm_fetch_add_u32(h, at + RD_SPACE, 0)
                    if tail - __prim__.shm_load_u64(h, at + RD_HEAD) < cap { break }
                    if __prim__.shm_load_u32(h, at + RD_STATE) != R_ACTIVE { break }
                    let left = deadline - monotonic_ns()
                    if left <= 0 {
                        __prim__.shm_store_u32(h, at + RD_WAITING, 0)
                        return PUSH_FULL
                    }
                    __prim__.shm_wait_u32(h, at + RD_SPACE, word, min(left, 1_000_000))
                }
                __prim__.shm_store_u32(h, at + RD_WAITING, 0)
            } else {
                while tail - __prim__.shm_load_u64(h, at + RD_HEAD) >= cap {
                    self.evict(r)
                    result = PUSH_EVICTED
                }
            }
        }
        let p = self.pools.pool_of(ref)
        __prim__.shm_fetch_add_u32(p.handle, p.base + (ref & 0xFFFFFF) * p.stride + CH_REF, 1)
        __prim__.shm_store_u32(h, QUEUE_BASE + (r * QUEUE + tail % QUEUE) * 4, ref)
        __prim__.shm_store_u64(h, at + RD_TAIL, tail + 1)
        __prim__.shm_fetch_add_u64(h, at + RD_SENT, 1)
        self.bells[__prim__.shm_load_u32(h, at + RD_RT)] = true
        return result
    }

    #: Ring the doorbell of every reader pushed to since the last call.
    pub fn ring(self) -> void {
        if self.bells.len() == 0 { return }
        for slot in self.bells.keys() { self.reg.ring(slot) }
        self.bells = {}
    }

    #: Drop the writer's own reference to `ref`.
    pub fn release(self, ref: int) -> void { self.pools.release(ref) }

    #: Whether reader slot `r` is KEEP_ALL.
    pub fn keep_all(self, r: int) -> bool {
        return __prim__.shm_load_u32(self.h, SG_HEADER + r * RD_BYTES + RD_FLAGS) & F_KEEP_ALL != 0
    }

    #: `(sent, dropped)` counters of reader slot `r`.
    pub fn counters(self, r: int) -> (int, int) {
        let at = SG_HEADER + r * RD_BYTES
        return (
            __prim__.shm_load_u64(self.h, at + RD_SENT),
            __prim__.shm_load_u64(self.h, at + RD_DROPPED)
        )
    }

    #: Free reader slots whose subscriber left (closing) or died: their queued references go back
    #: to the pool, and a dead reader's held slots too. Returns how many were freed.
    pub fn reap_readers(self) -> int {
        var freed = 0
        for r in 0..READERS {
            let at = SG_HEADER + r * RD_BYTES
            let state = __prim__.shm_load_u32(self.h, at + RD_STATE)
            if state == R_FREE { continue }
            let dead = not __prim__.shm_pid_alive(__prim__.shm_load_u64(self.h, at + RD_PID))
            if state != R_CLOSING and not dead { continue }
            if state == R_CLAIM and not dead { continue }
            if not __prim__.shm_cas_u32(self.h, at + RD_STATE, state, R_CLOSING) { continue }
            while self.evict(r) { }
            if dead { self.unhold(1 << r) }
            __prim__.shm_store_u32(self.h, at + RD_STATE, R_FREE)
            freed += 1
        }
        return freed
    }

    fn unhold(self, bit: int) -> void {
        self.unhold_pool(self.pools.main, 0, bit)
        for (g, p) in self.pools.large.items() { self.unhold_pool(p, LARGE_BIT | g << 24, bit) }
    }

    fn unhold_pool(self, p: _Pool, gen_bits: int, bit: int) -> void {
        for i in 0..p.count {
            let at = p.base + i * p.stride
            if __prim__.shm_load_u32(p.handle, at + CH_HOLD) & bit != 0 {
                _hold(p.handle, at, bit, false)
                self.pools.release(gen_bits | i)
            }
        }
    }

    #: Unlink and unmap the segment and its large pools.
    pub fn close(self) -> void {
        unlink_segments(self.name)
        self.pools.close()
    }
}

#: The subscriber end of a segment: one claimed reader slot with its queue.
pub class TopicReader {
    pub let name: str
    pub let slot: int
    pub let pools: _Pools
    let h: int
    let at: int
    let bit: int
    let keep_all: bool
    #: Bytes copied out of the segment.
    pub var copied: int
    #: Loans handed out without a copy.
    pub var loans: int
    var out: int
    var closed: bool

    pub fn init(self, name: str, h: int, slot: int, keep_all: bool) {
        self.name = name
        self.h = h
        self.slot = slot
        self.at = SG_HEADER + slot * RD_BYTES
        self.bit = 1 << slot
        self.keep_all = keep_all
        self.pools = _Pools(
            name,
            _Pool(
                h,
                __prim__.shm_load_u32(h, SG_STRIDE),
                __prim__.shm_load_u32(h, SG_N),
                CHUNK_BASE
            )
        )
        self.copied = 0
        self.loans = 0
        self.out = 0
        self.closed = false
    }

    #: Attach to the segment `name` (null when it does not exist yet or has no free reader slot).
    pub static fn attach(
        name: str,
        pid: int,
        rt_slot: int,
        sub_id: int,
        cap: int,
        keep_all: bool,
        reliable: bool
    ) -> TopicReader? {
        let h = __prim__.shm_open(name, 0, 0)
        if h < 0 { return null }
        if __prim__.shm_load_u32(h, SG_MAGIC) != SEG_MAGIC {
            __prim__.shm_close(h)
            return null
        }
        for r in 0..READERS {
            let at = SG_HEADER + r * RD_BYTES
            if __prim__.shm_load_u32(h, at + RD_STATE) != R_FREE { continue }
            if not __prim__.shm_cas_u32(h, at + RD_STATE, R_FREE, R_CLAIM) { continue }
            let tail = __prim__.shm_load_u64(h, at + RD_TAIL)
            __prim__.shm_store_u64(h, at + RD_HEAD, tail)
            __prim__.shm_store_u32(h, at + RD_RT, rt_slot)
            __prim__.shm_store_u64(h, at + RD_PID, pid)
            __prim__.shm_store_u64(h, at + RD_SUB, sub_id)
            __prim__.shm_store_u32(h, at + RD_CAP, max(1, min(cap, QUEUE - 1)))
            let flags = (if keep_all {
                F_KEEP_ALL
            } else {
                0
            }) | (if reliable {
                F_RELIABLE
            } else {
                0
            })
            __prim__.shm_store_u32(h, at + RD_FLAGS, flags)
            for f in [RD_SENT, RD_DROPPED, RD_TAKEN, RD_AGE_SUM, RD_AGE_MAX, RD_FIRST, RD_LAST, RD_REJECTED] {
                __prim__.shm_store_u64(h, at + f, 0)
            }
            __prim__.shm_store_u32(h, at + RD_KEY_STATE, 0)
            __prim__.shm_store_u32(h, at + RD_WAITING, 0)
            __prim__.shm_fetch_add_u32(h, at + RD_GEN, 1)
            __prim__.shm_store_u32(h, at + RD_STATE, R_ACTIVE)
            __prim__.shm_fetch_add_u32(h, SG_READERS_VER, 1)
            return TopicReader(name, h, r, keep_all)
        }
        __prim__.shm_close(h)
        return null
    }

    #: Whether samples are queued.
    pub fn ready(self) -> bool {
        return __prim__.shm_load_u64(self.h, self.at + RD_TAIL) !=
            __prim__.shm_load_u64(self.h, self.at + RD_HEAD)
    }

    #: Take the oldest queued slot reference (now held by this reader), or -1.
    pub fn pop(self) -> int {
        let h = self.h
        loop {
            let head = __prim__.shm_load_u64(h, self.at + RD_HEAD)
            if head >= __prim__.shm_load_u64(h, self.at + RD_TAIL) { return -1 }
            let ref = __prim__.shm_load_u32(h, QUEUE_BASE + (self.slot * QUEUE + head % QUEUE) * 4)
            if __prim__.shm_cas_u64(h, self.at + RD_HEAD, head, head + 1) {
                if self.keep_all and __prim__.shm_load_u32(h, self.at + RD_WAITING) != 0 {
                    __prim__.shm_fetch_add_u32(h, self.at + RD_SPACE, 1)
                    __prim__.shm_wake_u32(h, self.at + RD_SPACE, 0)
                }
                return ref
            }
        }
    }

    #: The header of slot `ref`: `[length, ts, seq, expires]`.
    pub fn header(self, ref: int) -> list[int] {
        let p = self.pools.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        let h = p.handle
        return [
            __prim__.shm_load_u32(h, at + CH_LEN),
            __prim__.shm_load_u64(h, at + CH_TS),
            __prim__.shm_load_u64(h, at + CH_SEQ),
            __prim__.shm_load_u64(h, at + CH_EXPIRES),
        ]
    }

    #: Copy the payload of slot `ref` out and give the slot back.
    pub fn take_bytes(self, ref: int, length: int) -> bytes {
        let p = self.pools.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        let data = __prim__.shm_read_bytes(p.handle, at + CH_HEAD, length)
        self.copied += length
        self.pools.release(ref)
        return data
    }

    #: Keep slot `ref` and return it as a read-only `Loan` (release it when done).
    pub fn take_loan(self, ref: int, length: int) -> Loan {
        let p = self.pools.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride
        _hold(p.handle, at, self.bit, true)
        self.loans += 1
        self.out += 1
        let seg = if ref & LARGE_BIT == 0 {
            self.name
        } else {
            f"{self.name}L{(ref >> 24) & 127:x}"
        }
        return Loan(
            p.stride - CH_HEAD,
            ref,
            seg,
            at + CH_HEAD,
            p.handle,
            p.buffer(),
            128 + at + CH_HEAD,
            self,
            length
        )
    }

    #: Copy slot `ref` (`length` bytes then a tag, protected with `mode` under `key`) out once and
    #: verify the copy: the data (decrypted for ENCRYPT), or null when it does not verify. The slot
    #: stays held.
    pub fn verify(self, ref: int, length: int, mode: int, key: bytes, seq: int, ts: int) -> bytes? {
        let p = self.pools.pool_of(ref)
        let at = p.base + (ref & 0xFFFFFF) * p.stride + CH_HEAD
        let aad = bytes(f"{self.name}|{seq}|{ts}")
        self.copied += length
        return gcm_open_shm(p.handle, at, length, key, seq_nonce(seq), aad, mode == 2)
    }

    #: Give a popped slot back without reading it.
    pub fn drop(self, ref: int) -> void { self.pools.release(ref) }

    #: Give slot `ref` back.
    pub fn release(self, ref: int) -> void {
        let p = self.pools.pool_of(ref)
        _hold(p.handle, p.base + (ref & 0xFFFFFF) * p.stride, self.bit, false)
        self.pools.release(ref)
        self.out -= 1
        if self.closed and self.out == 0 { self.pools.close() }
    }

    #: Count one taken sample published at system time `sent` and taken at `now`.
    pub fn note(self, sent: int, now: int) -> void {
        let h = self.h
        let at = self.at
        let age = max(0, now - sent)
        let n = __prim__.shm_load_u64(h, at + RD_TAKEN)
        if n == 0 { __prim__.shm_store_u64(h, at + RD_FIRST, now) }
        __prim__.shm_store_u64(h, at + RD_TAKEN, n + 1)
        __prim__.shm_store_u64(h, at + RD_AGE_SUM, __prim__.shm_load_u64(h, at + RD_AGE_SUM) + age)
        if age > __prim__.shm_load_u64(h, at + RD_AGE_MAX) {
            __prim__.shm_store_u64(h, at + RD_AGE_MAX, age)
        }
        __prim__.shm_store_u64(h, at + RD_LAST, now)
    }

    #: Count one sample this reader refused.
    pub fn reject(self) -> void { __prim__.shm_fetch_add_u64(self.h, self.at + RD_REJECTED, 1) }

    #: `(state, wrapped data key, generation)` of this reader slot (state 1 once granted).
    pub fn wrapped_key(self) -> (int, bytes, int) {
        return (
            __prim__.shm_load_u32(self.h, self.at + RD_KEY_STATE),
            __prim__.shm_read_bytes(self.h, self.at + RD_KEY, 48),
            __prim__.shm_load_u32(self.h, self.at + RD_GEN)
        )
    }

    #: The segment's payload protection word (`SG_PROTECT`).
    pub fn protection(self) -> int { return __prim__.shm_load_u32(self.h, SG_PROTECT) }

    #: The shared memory handle and the offset of this reader's slot.
    pub fn slot_at(self) -> (int, int) { return (self.h, self.at) }

    #: The steady time of the writer's last publish.
    pub fn last_publish(self) -> int { return __prim__.shm_load_u64(self.h, SG_LAST_PUB) }

    #: The writer's runtime slot (its doorbell).
    pub fn writer_runtime(self) -> int { return __prim__.shm_load_u64(self.h, SG_RT) }

    #: Leave the segment: the writer frees the slot and its queue at its next refresh.
    pub fn detach(self) -> void {
        __prim__.shm_cas_u32(self.h, self.at + RD_STATE, R_ACTIVE, R_CLOSING)
        __prim__.shm_fetch_add_u32(self.h, SG_READERS_VER, 1)
        self.closed = true
        if self.out == 0 { self.pools.close() }
    }
}

#: An isolate's inbox when host transport is on: every send also rings the isolate's doorbell, so
#: one futex wait covers in-process and cross-process wake-ups.
pub class Inbox extends Channel[any] {
    pub let reg: HostRegistry
    pub let slot: int

    pub fn init(self, capacity: int, reg: HostRegistry, slot: int) {
        super(capacity, Policy.BLOCK)
        self.reg = reg
        self.slot = slot
    }

    pub fn send(self, value: any) -> void {
        __prim__.chan_send(self.handle, value)
        self.reg.ring(self.slot)
    }

    pub fn try_send(self, value: any) -> bool {
        let ok = __prim__.chan_try_send(self.handle, value)
        if ok { self.reg.ring(self.slot) }
        return ok
    }
}
