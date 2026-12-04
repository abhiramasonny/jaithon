#: Domain ids for multi-process tests: each claim is an exclusive shared memory segment, so test files
#: running in parallel never share a domain (and never unlink each other's registry).
from std.shm import SharedMemory, ShmError, pid_alive
from std.os import pid

let _FIRST = 100
let _LAST = 230
var _held: dict[int, SharedMemory] = {}

fn _claim(d: int) -> bool {
    let name = f"/jairos.claim.{d}"
    try {
        _held[d] = SharedMemory.create(name, 64, exclusive: true)
        return true
    } catch e: ShmError {
        try {
            let seg = SharedMemory.open(name)
            let owner = seg.creator_pid()
            seg.close()
            if owner > 0 and pid_alive(owner) { return false }
            __prim__.shm_unlink(name)
            _held[d] = SharedMemory.create(name, 64, exclusive: true)
            return true
        } catch e2: ShmError {
            return false
        }
    }
    return false
}

#: A ROS domain id (100 to 230) no other live process has claimed, held until `release_test_domain`
#: or this process exits; its registry is unlinked first so the test starts from an empty graph.
pub fn claim_test_domain() -> int {
    let span = _LAST - _FIRST + 1
    let start = pid() % span
    for k in 0..span {
        let d = _FIRST + (start + k) % span
        if _claim(d) {
            __prim__.shm_unlink(f"/jairos.{d}.registry")
            return d
        }
    }
    throw RuntimeError("no free test domain between 100 and 230")
}

#: Give domain `d` back: unlink its registry and the claim.
pub fn release_test_domain(d: int) -> void {
    __prim__.shm_unlink(f"/jairos.{d}.registry")
    let seg = _held.get(d)
    if seg != null {
        (seg ?? (throw RuntimeError("claim"))).close()
        _held.remove(d)
    }
    __prim__.shm_unlink(f"/jairos.claim.{d}")
}
