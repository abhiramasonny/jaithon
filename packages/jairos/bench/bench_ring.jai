#: Raw same-host ring ping-pong between two processes (no executor): the floor under bench_host.jai.
#:     ./jaithon run packages/jairos/bench/bench_ring.jai [-- SIZE]
from jairos.host import HostRegistry, unlink_segments
from jairos.transport import TopicWriter, TopicReader
from std.os import argv, exe_path, pid, spawn
from std.time import monotonic_ns

const ROUNDS: int = 20000

fn wait_ready(reg: HostRegistry, rt: int, reader: TopicReader) -> void {
    let bell = reg.bell(rt)
    let sleep = bell + 4
    let h = reg.handle
    loop {
        if reader.ready() { return }
        let seen = __prim__.shm_load_u32(h, bell)
        let end = monotonic_ns() + 50_000
        while __prim__.shm_load_u32(h, bell) == seen and monotonic_ns() < end { }
        if reader.ready() { return }
        __prim__.shm_store_u32(h, sleep, 1)
        let word = __prim__.shm_fetch_add_u32(h, bell, 0)
        if not reader.ready() { __prim__.shm_wait_u32(h, bell, word, 100_000_000) }
        __prim__.shm_store_u32(h, sleep, 0)
    }
}

fn attach(name: str, me: int, rt: int) -> TopicReader {
    loop {
        let r = TopicReader.attach(name, me, rt, 1, 10, false, true)
        if r != null { return r }
    }
}

fn side(domain: int, mine: str, theirs: str, size: int, leader: bool) -> list[int] {
    let reg = HostRegistry(domain, pid())
    let rt = reg.claim_runtime()
    let w = TopicWriter(reg, mine, 0, 10, rt)
    let r = attach(theirs, pid(), rt)
    var me_slot = (-1, 0)
    while me_slot[0] < 0 { me_slot = w.reader_slot(-1, 1) }
    let payload = __prim__.bytes_new([7] * size)
    var lat: list[int] = []
    for i in 0..ROUNDS {
        if leader {
            let t0 = monotonic_ns()
            let ref = w.stage(payload, t0, i, 0, t0, 1_000_000_000)
            w.push(ref, me_slot[0], me_slot[1], 1_000_000_000)
            w.release(ref)
            w.ring()
            wait_ready(reg, rt, r)
            let got = r.pop()
            let hd = r.header(got)
            let _d = r.take_bytes(got, hd[0])
            lat.push(monotonic_ns() - t0)
        } else {
            wait_ready(reg, rt, r)
            let got = r.pop()
            let hd = r.header(got)
            let _d = r.take_bytes(got, hd[0])
            let ref = w.stage(payload, hd[1], i, 0, hd[1], 1_000_000_000)
            w.push(ref, me_slot[0], me_slot[1], 1_000_000_000)
            w.release(ref)
            w.ring()
        }
    }
    r.detach()
    w.close()
    return lat
}

fn main() -> int {
    let args = argv()
    if args.len() >= 3 and args[1] == "child" {
        side(200, "/jairos.200.ringb", "/jairos.200.ringa", args[2].to_int() ?? 64, false)
        return 0
    }
    let size = if args.len() >= 2 { args[1].to_int() ?? 64 } else { 64 }
    unlink_segments("/jairos.200.ringa")
    unlink_segments("/jairos.200.ringb")
    let peer = spawn([exe_path(), "run", args[0], "child", f"{size}"])
    let lat = sorted(side(200, "/jairos.200.ringa", "/jairos.200.ringb", size, true))
    peer.wait()
    print(
        f"ring size={size} rtt p50={lat[lat.len() // 2] / 1000.0}us p99={lat[lat.len() * 99 // 100] / 1000.0}us"
    )
    return 0
}
