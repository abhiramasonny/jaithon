#: Round-trip latency of std.shm wait/wake between two processes passing a counter back and forth.
from std.os import argv, env_or, exe_path, pid, spawn
from std.shm import SharedMemory
from std.time import monotonic_ns

let LEVEL = env_or("BENCH_LEVEL", "hard")
let SCALE = if LEVEL == "easy" { 100 } elif LEVEL == "medium" { 10 } else { 1 }
let ROUNDS = 100_000 // SCALE
const WAIT_NS = 10_000_000_000

fn wait_for(seg: SharedMemory, wanted: int) -> bool {
    var seen = seg.load_acquire_u32(0)
    while seen != wanted {
        if not seg.wait_u32(0, seen, WAIT_NS) and seg.load_acquire_u32(0) != wanted { return false }
        seen = seg.load_acquire_u32(0)
    }
    return true
}

fn child(name: str, rounds: int) -> int {
    let seg = SharedMemory.open(name)
    for _i in 0..rounds {
        if not wait_for(seg, 1) { return 2 }
        seg.store_release_u64(8, seg.load_acquire_u64(8) + 1)
        seg.store_release_u32(0, 2)
        seg.wake_u32(0, 1)
    }
    seg.close()
    return 0
}

fn percentile(sorted_ns: list[int], p: float) -> float {
    let index = int(float(sorted_ns.len() - 1) * p)
    return float(sorted_ns[index]) / 1000.0
}

fn parent() -> int {
    let name = f"/jbench{pid()}"
    let seg = SharedMemory.create(name, 64, true)
    let peer = spawn([exe_path(), "run", argv()[0], "child", name, f"{ROUNDS}"])
    var samples: list[int] = []
    for _i in 0..ROUNDS {
        let start = monotonic_ns()
        seg.store_release_u64(8, seg.load_acquire_u64(8) + 1)
        seg.store_release_u32(0, 1)
        seg.wake_u32(0, 1)
        if not wait_for(seg, 2) {
            print("shm_pingpong invalid: peer stalled")
            return 1
        }
        seg.store_release_u32(0, 0)
        samples.push(monotonic_ns() - start)
    }
    let status = peer.wait()
    let total = seg.load_acquire_u64(8)
    seg.close()
    SharedMemory.unlink(name)
    if status != 0 or total != ROUNDS * 2 {
        print(f"shm_pingpong invalid: status {status}, counter {total}")
        return 1
    }
    samples.sort()
    print(
        f"shm_pingpong rounds={ROUNDS} rtt_p50={percentile(samples, 0.5)}us rtt_p99={percentile(samples, 0.99)}us max={percentile(samples, 1.0)}us"
    )
    return 0
}

fn main() -> int {
    let args = argv()
    if args.len() >= 4 and args[1] == "child" { return child(args[2], args[3].to_int() ?? 0) }
    return parent()
}
