#: jaiwire state machines without sockets: framing, batching, fragmentation, and RELIABLE and
#: BEST_EFFORT streams under injected loss, reordering and duplication.
from jairos.jaiwire import Batch, Frame, TxStream, RxStream, Sample, RateControl, parse_frames, parse_header
from jairos.jaiwire import sample_frames, hb_frame, acknack_frame, frag_size, K_DATA, K_FRAG, K_HB, K_ACKNACK
from jairos.jaiwire import K_MAC
from jairos.netsec import control_keys
from std.isolate import Atomic
from std.test import assert_eq, assert_true, assert_false

const MTU: int = 600

class Rng {
    var state: int

    pub fn init(self, seed: int) { self.state = seed }

    pub fn below(self, n: int) -> int {
        self.state = self.state *% 6364136223846793005 +% 1442695040888963407 & 0x7FFFFFFFFFFFFFFF
        return (self.state >> 33) % n
    }
}

fn payload(i: int, size: int) -> bytes {
    var out: list[int] = []
    for k in 0..size { out.push(i * 31 + k & 255) }
    return __prim__.bytes_new(out)
}

fn datagrams(frames: list[Frame]) -> list[bytes] {
    let b = Batch(7, 42, MTU)
    for f in frames { b.add(f) }
    return b.take()
}

class Link {
    pub let tx: TxStream
    pub let rx: RxStream
    pub let rng: Rng
    pub let loss: int
    pub var now: int
    pub var got: list[Sample]
    pub var wire: list[bytes]
    pub var back: list[bytes]

    pub fn init(self, reliable: bool, keep_all: bool, cap: int, loss: int, seed: int) {
        self.tx = TxStream(1, "127.0.0.1", 1, 5, 9, reliable, keep_all, cap, Atomic(0))
        self.rx = RxStream(reliable)
        self.rng = Rng(seed)
        self.loss = loss
        self.now = 0
        self.got = []
        self.wire = []
        self.back = []
    }

    pub fn send(self, seq: int, data: bytes) -> void {
        let s = Sample(data, seq, 1000 + seq)
        self.tx.store(seq, s, self.now)
        for d in datagrams(sample_frames(5, 9, seq, seq, 1000 + seq, data, MTU)) {
            self.wire.push(d)
        }
    }

    fn lossy(self, items: list[bytes]) -> list[bytes] {
        var out: list[bytes] = []
        for d in items {
            if self.rng.below(100) < self.loss { continue }
            out.push(d)
            if self.rng.below(100) < 5 { out.push(d) }
        }
        var i = out.len() - 1
        while i > 0 {
            if self.rng.below(100) < 20 {
                let j = self.rng.below(i + 1)
                let t = out[i]
                out[i] = out[j]
                out[j] = t
            }
            i -= 1
        }
        return out
    }

    pub fn step(self) -> void {
        self.now += 1_000_000
        let hb = self.tx.heartbeat(self.now)
        if hb != null { for d in datagrams([hb]) { self.wire.push(d) } }
        let arriving = self.lossy(self.wire)
        self.wire = []
        var reply = false
        for d in arriving {
            assert_eq(parse_header(d), (7, 42))
            for f in parse_frames(d) {
                if f.kind == K_DATA {
                    self.rx.on_data(f.a, f.b, f.ts, f.payload, f.ack_req)
                } elif f.kind == K_FRAG {
                    self.rx.on_frag(
                        f.a,
                        f.b,
                        f.ts,
                        f.total,
                        f.index,
                        f.count,
                        f.payload,
                        f.off,
                        f.n,
                        f.ack_req
                    )
                } elif f.kind == K_HB {
                    if self.rx.on_heartbeat(f.a, f.b) { reply = true }
                }
            }
        }
        loop {
            let p = self.rx.peek()
            if p == null { break }
            self.got.push(p[1])
            self.rx.delivered(p[0])
        }
        if self.rx.reliable and
            (reply or self.rx.ack_now or self.rx.has_gap() and self.rx.nack_due(self.now)) {
            let (next, missing) = self.rx.acknack(self.now)
            for d in datagrams([acknack_frame(5, 9, next, missing)]) { self.back.push(d) }
        }
        let returning = self.lossy(self.back)
        self.back = []
        for d in returning {
            for f in parse_frames(d) {
                if f.kind != K_ACKNACK { continue }
                let resend = self.tx.on_acknack(f.a, f.missing, MTU, self.now)
                for r in datagrams(resend) { self.wire.push(r) }
            }
        }
    }
}

fn test_control_frames_carry_a_mac_that_any_change_breaks() -> void {
    let keys = control_keys(bytes("k" * 32))
    let other = control_keys(bytes("j" * 32))
    let b = Batch(7, 99, 1200)
    b.add_signed(hb_frame(3, 4, 1, 9), keys)
    b.add_signed(acknack_frame(3, 4, 5, [(6, [])]), keys)
    b.add(hb_frame(3, 4, 1, 10))
    let d = b.take()[0]
    let fs = parse_frames(d)
    assert_eq(fs.len(), 3)
    assert_true(fs[0].authentic(keys, d) and fs[1].authentic(keys, d))
    assert_false(fs[2].authentic(keys, d), "unsigned frame")
    assert_false(fs[0].authentic(other, d), "another stream's key")
    var raw: list[int] = []
    for x in d { raw.push(x) }
    raw[fs[0].start + 13] = raw[fs[0].start + 13] ^ 1
    let bent = bytes(raw)
    assert_false(parse_frames(bent)[0].authentic(keys, bent), "changed heartbeat")
    var other_sender: list[int] = []
    for x in d { other_sender.push(x) }
    other_sender[4] = other_sender[4] ^ 1
    let moved = bytes(other_sender)
    assert_false(parse_frames(moved)[1].authentic(keys, moved), "another sender key in the header")
    assert_true(fs[0].counter > 0 and fs[1].counter > fs[0].counter, "control counters increase")
    assert_true(fs[0].fresh(keys, d, 0))
    assert_false(fs[0].fresh(keys, d, fs[0].counter), "a replayed heartbeat")
    assert_false(fs[0].fresh(keys, d, fs[1].counter), "an older heartbeat after a newer frame")
}

fn test_frames_round_trip_and_batch_small_messages() -> void {
    let frames = [
        sample_frames(1, 2, 3, 4, 5, bytes("hi"), MTU)[0],
        hb_frame(1, 2, 3, 9),
        acknack_frame(1, 2, 4, [(5, []), (6, [0, 2])]),
    ]
    let dg = datagrams(frames)
    assert_eq(dg.len(), 1)
    let parsed = parse_frames(dg[0])
    assert_eq(parsed.len(), 3)
    assert_eq(parsed[0].kind, K_DATA)
    assert_eq(parsed[0].payload, bytes("hi"))
    assert_eq(
        (parsed[0].sub, parsed[0].pub_id, parsed[0].a, parsed[0].b, parsed[0].ts),
        (1, 2, 3, 4, 5)
    )
    assert_eq(parsed[1].kind, K_HB)
    assert_eq((parsed[1].a, parsed[1].b), (3, 9))
    assert_eq(parsed[2].kind, K_ACKNACK)
    assert_eq(parsed[2].a, 4)
    assert_eq(parsed[2].missing, [(5, []), (6, [0, 2])])
    var many: list[Frame] = []
    for i in 0..40 { many.push(sample_frames(1, 2, i + 1, i + 1, 0, payload(i, 64), MTU)[0]) }
    let packed = datagrams(many)
    assert_eq(packed.len(), 7)
    for d in packed { assert_true(d.len() <= MTU, f"{d.len()}") }
    assert_eq(parse_header(bytes("nope")), null)
}

fn test_fragments_reassemble_in_any_order() -> void {
    let data = payload(3, 5000)
    let frames = sample_frames(1, 2, 1, 1, 0, data, MTU)
    assert_eq(frames.len(), (5000 + frag_size(MTU) - 1) // frag_size(MTU))
    let rx = RxStream(true)
    var dg = datagrams(frames)
    dg = [dg[3], dg[0], dg[dg.len() - 1], dg[1], dg[0]] + dg.slice(2, dg.len())
    for d in dg {
        for f in parse_frames(d) {
            rx.on_frag(f.a, f.b, f.ts, f.total, f.index, f.count, f.payload, f.off, f.n, false)
        }
    }
    let p: any = rx.peek()
    assert_true(p != null, "sample incomplete")
    assert_eq(p[1].payload, data)
}

fn run_link(reliable: bool, loss: int, seed: int, sizes: list[int], n: int, cap: int) -> Link {
    let link = Link(reliable, false, cap, loss, seed)
    for i in 1..n + 1 {
        link.send(i, payload(i, sizes[i % sizes.len()]))
        link.step()
    }
    for _ in 0..400 { link.step() }
    return link
}

fn test_reliable_stream_repairs_loss_reorder_and_duplicates() -> void {
    let link = run_link(true, 20, 11, [10, 900, 3000, 64], 60, 100)
    assert_eq(link.got.len(), 60)
    for i in 0..60 { assert_eq(link.got[i].pseq, i + 1) }
    for i in 0..60 {
        assert_eq(link.got[i].payload, payload(i + 1, [10, 900, 3000, 64][(i + 1) % 4]))
    }
    assert_eq(link.rx.lost, 0)
    assert_true(link.tx.resent > 0, "no retransmission happened")
    assert_eq(link.tx.acked_seq, 60)
    assert_eq(link.tx.held.len(), 0)
    assert_eq(link.tx.acked.load(), 60)
}

fn test_keep_last_sender_gives_up_old_samples_and_the_receiver_skips_them() -> void {
    let link = Link(true, false, 2, 0, 5)
    for i in 1..11 { link.send(i, payload(i, 100)) }
    link.wire = link.wire.slice(5, link.wire.len())
    for _ in 0..50 { link.step() }
    assert_eq(link.got.map(|s| s.pseq), [6, 7, 8, 9, 10])
    assert_eq(link.rx.lost, 5)
    assert_eq(link.tx.evicted, 8)
}

fn test_best_effort_delivers_newest_and_never_retransmits() -> void {
    let link = run_link(false, 30, 3, [50, 2000], 80, 10)
    assert_true(link.got.len() < 80, "nothing was lost")
    assert_true(link.got.len() > 20, f"only {link.got.len()} arrived")
    for i in 1..link.got.len() {
        assert_true(link.got[i].pseq > link.got[i - 1].pseq, "out of order")
    }
    assert_eq(link.tx.resent, 0)
    assert_eq(link.tx.held.len(), 0)
}

fn test_keep_all_asks_for_acks_when_half_the_window_is_out() -> void {
    let tx = TxStream(1, "x", 1, 1, 1, true, true, 8, Atomic(0))
    assert_false(tx.wants_ack(3))
    assert_true(tx.wants_ack(4))
    let s = Sample(bytes("x"), 1, 0)
    for i in 1..5 { tx.store(i, s, 0) }
    let resend = tx.on_acknack(3, [(3, [])], MTU, 0)
    assert_eq(tx.acked.load(), 2)
    assert_eq(resend.len(), 1)
    assert_eq(tx.held.len(), 2)
}

fn test_random_loss_is_not_congestion_but_queueing_and_heavy_loss_are() -> void {
    let ms = 1_000_000
    let random = RateControl(1000.0)
    var now = 0
    for i in 0..200 {
        now += 5 * ms
        random.update(4 * ms + i % 3 * 100_000, 4 * ms, 0.1, now)
    }
    assert_eq(random.rate, 1000.0)
    let queue = RateControl(1000.0)
    now = 0
    for i in 0..10 {
        now += 5 * ms
        queue.update(4 * ms, 4 * ms, 0.0, now)
    }
    for i in 0..10 {
        now += 20 * ms
        queue.update(4 * ms + (i + 1) * 3 * ms, 10 * ms, 0.0, now)
    }
    assert_true(queue.rate < 400.0, f"{queue.rate}")
    let shallow = RateControl(1000.0)
    now = 0
    for i in 0..30 {
        now += 5 * ms
        shallow.update(4 * ms, 4 * ms, 0.5, now)
    }
    assert_eq(shallow.rate, 62.5)
    for i in 0..30 {
        now += 5 * ms
        shallow.update(4 * ms, 4 * ms, 0.0, now)
    }
    assert_eq(shallow.rate, 1000.0)
}
