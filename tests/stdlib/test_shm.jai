#: `std.shm`: segment lifecycle, typed and atomic access, owner pids, wait/wake
#: inside one process, and a ping-pong with a second `jaithon` process.
from std.shm import SharedMemory, ShmError, HEADER_BYTES, pid_alive
from std.io import write_file
from std.os import exe_path, pid, run, spawn, temp_dir
from std.time import monotonic_ns
from std.test import assert_eq, assert_false, assert_gt, assert_true

var _counter = 0

fn _name() -> str {
    _counter += 1
    return f"/jt{pid()}x{_counter}"
}

fn test_create_write_read_and_unlink() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 4096)
    assert_eq(seg.size(), 4096)
    assert_eq(seg.name, name)
    assert_true(SharedMemory.exists(name))
    seg.write_bytes(100, bytes("shared"))
    assert_eq(seg.read_bytes(100, 6), bytes("shared"))
    assert_eq(seg.read_bytes(0, 4), bytes([0, 0, 0, 0]))

    let again = SharedMemory.open(name)
    assert_eq(again.size(), 4096)
    assert_eq(again.read_bytes(100, 6), bytes("shared"))
    again.write_u64(0, 99)
    assert_eq(seg.read_u64(0), 99)
    again.close()

    seg.close()
    SharedMemory.unlink(name)
    assert_false(SharedMemory.exists(name))
}

fn test_buffer_views_share_the_segment_and_outlive_close() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 4096)
    let buf = seg.buffer()
    assert_eq(buf.len(), 4096 + HEADER_BYTES)
    let xs = buf.f64(offset: HEADER_BYTES + 64, count: 4)
    xs[2] = 2.5
    assert_eq(seg.read_f64(80), 2.5)
    seg.write_u64(8, 41)
    let ns = buf.i64(offset: HEADER_BYTES, count: 2)
    assert_eq(ns[1], 41)
    seg.close()
    SharedMemory.unlink(name)
    ns[1] = 42
    assert_eq(ns[1], 42)
}

fn test_pid_alive_sees_this_process_and_not_a_finished_one() -> void {
    assert_true(pid_alive(pid()))
    let child = spawn(["true"])
    let gone = child.pid
    child.wait()
    assert_false(pid_alive(gone))
    assert_false(pid_alive(0))
}

fn test_typed_access_round_trips() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 256)
    seg.write_u32(0, 4000000000)
    assert_eq(seg.read_u32(0), 4000000000)
    seg.write_u64(8, 1234567890123)
    assert_eq(seg.read_u64(8), 1234567890123)
    seg.write_u64(16, -1)
    assert_eq(seg.read_u64(16), -1)
    seg.write_f64(24, -2.5e-3)
    assert_eq(seg.read_f64(24), -2.5e-3)
    seg.close()
    SharedMemory.unlink(name)
}

fn test_atomics() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 64)
    seg.store_release_u64(0, 10)
    assert_eq(seg.load_acquire_u64(0), 10)
    assert_eq(seg.fetch_add_u64(0, 5), 10)
    assert_eq(seg.load_acquire_u64(0), 15)
    assert_true(seg.cas_u64(0, 15, 20))
    assert_false(seg.cas_u64(0, 15, 30))
    assert_eq(seg.read_u64(0), 20)
    seg.store_release_u32(8, 1)
    assert_eq(seg.fetch_add_u32(8, 2), 1)
    assert_true(seg.cas_u32(8, 3, 4))
    assert_eq(seg.load_acquire_u32(8), 4)
    seg.close()
    SharedMemory.unlink(name)
}

fn test_bounds_and_alignment_are_checked() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 64)
    var raised = false
    try {
        let _x = seg.read_u64(60)
    } catch e: IndexError {
        raised = true
    }
    assert_true(raised)
    raised = false
    try {
        seg.write_bytes(60, bytes("toolong"))
    } catch e: IndexError {
        raised = true
    }
    assert_true(raised)
    raised = false
    try {
        let _x = seg.read_u64(4)
    } catch e: ValueError {
        raised = true
    }
    assert_true(raised)
    seg.close()
    SharedMemory.unlink(name)
}

fn test_exclusive_create_and_missing_open_raise_shm_error() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 64, true)
    var raised = false
    try {
        let _dup = SharedMemory.create(name, 64, true)
    } catch e: ShmError {
        raised = true
        assert_gt(e.errno, 0)
    }
    assert_true(raised)
    seg.close()
    SharedMemory.unlink(name)
    raised = false
    try {
        let _gone = SharedMemory.open(name)
    } catch e: ShmError {
        raised = true
    }
    assert_true(raised)
}

fn test_owner_pid_is_recorded_and_removed() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 64)
    assert_eq(seg.creator_pid(), pid())
    assert_eq(seg.owners(), [pid()])
    assert_eq(seg.reap(), 1)
    let second = SharedMemory.open(name)
    assert_eq(second.owners(), [pid()])
    second.close()
    assert_eq(seg.owners(), [])
    seg.close()
    SharedMemory.unlink(name)
}

fn test_wait_times_out_and_returns_at_once_when_the_word_differs() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 64)
    let start = monotonic_ns()
    assert_false(seg.wait_u32(0, 0, 20000000))
    assert_true(monotonic_ns() - start >= 18000000)
    assert_false(seg.wait_u32(0, 0, 0))
    seg.store_release_u32(0, 1)
    assert_true(seg.wait_u32(0, 0, 20000000))
    seg.wake_u32(0, 1)
    seg.wake_u32(0, 0)
    seg.close()
    SharedMemory.unlink(name)
}

let _PEER_LINES = [
    "from std.shm import SharedMemory",
    "from std.os import argv",
    "fn main() -> int {",
    "    let args = argv()",
    "    let seg = SharedMemory.open(args[1])",
    "    let rounds = (args[2].to_int() ?? 0)",
    "    var i = 0",
    "    while i < rounds {",
    "        var seen = seg.load_acquire_u32(0)",
    "        while seen != 1 {",
    "            if not seg.wait_u32(0, seen, 5000000000) and seg.load_acquire_u32(0) != 1 { return 2 }",
    "            seen = seg.load_acquire_u32(0)",
    "        }",
    "        seg.write_u64(8, seg.read_u64(8) + 1)",
    "        seg.store_release_u32(0, 2)",
    "        seg.wake_u32(0, 1)",
    "        i += 1",
    "    }",
    "    seg.close()",
    "    return 0",
    "}",
]

fn test_wait_and_wake_across_two_processes() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 64)
    let script = f"{temp_dir()}/jai_shm_peer_{pid()}.jai"
    write_file(script, "\n".join(_PEER_LINES) + "\n")
    let rounds = 200
    let child = spawn([exe_path(), "run", script, name, f"{rounds}"])

    for i in 0..rounds {
        seg.write_u64(8, seg.read_u64(8) + 1)
        seg.store_release_u32(0, 1)
        seg.wake_u32(0, 1)
        var seen = seg.load_acquire_u32(0)
        while seen != 2 {
            assert_true(
                seg.wait_u32(0, seen, 5000000000) or seg.load_acquire_u32(0) == 2,
                "peer stalled"
            )
            seen = seg.load_acquire_u32(0)
        }
        seg.store_release_u32(0, 0)
    }

    assert_eq(child.wait(), 0, child.read_stderr())
    assert_eq(seg.read_u64(8), rounds * 2)
    assert_eq(seg.owners(), [pid()])
    seg.close()
    SharedMemory.unlink(name)
}

fn _raw_segment(name: str, header_size: int, file_size: int, mode: int) -> bool {
    let code = "import _posixshmem, os, mmap, struct, sys\n" +
        "fd = _posixshmem.shm_open(sys.argv[1], os.O_CREAT | os.O_RDWR, mode=0o600)\n" +
        "os.ftruncate(fd, int(sys.argv[3]))\n" +
        "os.fchmod(fd, int(sys.argv[4], 8))\n" +
        "m = mmap.mmap(fd, int(sys.argv[3]))\n" +
        "struct.pack_into('<IIQ', m, 0, 0x4D485341, 1, int(sys.argv[2]))\n"
    let result = run(["python3", "-c", code, name, f"{header_size}", f"{file_size}", f"{mode}"])
    return result.exit_code == 0
}

fn _open_raises(name: str, shared_with_group: bool = false) -> bool {
    try {
        let seg = SharedMemory.open(name, shared_with_group)
        seg.close()
    } catch e: ShmError {
        return true
    }
    return false
}

fn test_truncated_segment_is_rejected_cleanly() -> void {
    let name = _name()
    if not _raw_segment(name, 1000000000000, 4096, 600) { return }
    let raised = _open_raises(name)
    SharedMemory.unlink(name)
    assert_true(raised)
}

fn test_huge_header_size_cannot_wrap_the_bounds_check() -> void {
    let name = _name()
    if not _raw_segment(name, 9223372036854775807, 4096, 600) { return }
    let raised = _open_raises(name)
    SharedMemory.unlink(name)
    assert_true(raised)
}

fn test_segment_open_to_group_or_others_needs_opt_in() -> void {
    let name = _name()
    if not _raw_segment(name, 64, 4096, 666) { return }
    assert_true(_open_raises(name))
    let seg = SharedMemory.open(name, true)
    assert_eq(seg.size(), 64)
    seg.close()
    SharedMemory.unlink(name)
}

fn _read_raises(seg: SharedMemory, offset: int) -> bool {
    try {
        let _x = seg.read_u64(offset)
    } catch e: IndexError {
        return true
    }
    return false
}

fn _wake_raises(seg: SharedMemory, offset: int) -> bool {
    try {
        seg.wake_u32(offset, 1)
    } catch e: IndexError {
        return true
    }
    return false
}

fn test_out_of_range_offsets_raise_index_error() -> void {
    let name = _name()
    let seg = SharedMemory.create(name, 64)
    for offset in [64, 100, 9223372036854775800, -8] {
        assert_true(_read_raises(seg, offset), f"read_u64({offset})")
        assert_true(_wake_raises(seg, offset), f"wake_u32({offset})")
    }
    var raised = false
    try {
        let _x = seg.read_bytes(8, 9223372036854775800)
    } catch e: IndexError {
        raised = true
    }
    assert_true(raised)
    assert_eq(seg.read_u64(56), 0)
    seg.close()
    SharedMemory.unlink(name)
}
