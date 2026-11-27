#: The command queue and the buffer pool under work that never waits.
#:
#: Three mechanisms meet here. The pool hands a small buffer back while its
#: previous owner's work may still be queued, because GPU work into it lands
#: behind that work anyway; a first host write into one that nothing has
#: touched trades it for a fresh MTLBuffer instead of waiting. A batch that
#: holds only kernels is committed every so many dispatches, and any batch is
#: committed once it passes a size cap. And a wait is bounded: a batch that
#: never finishes is reported as a RuntimeError carrying the reason rather than
#: sat in for ever.
import std.gpu
from std.io import Path, write_file
from std.os import Completed, argv, pid, run, temp_dir
from std.test import assert_eq, assert_true

let ADD_ONE = """#include <metal_stdlib>
using namespace metal;
kernel void add_one(device float* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    values[i] += 1.0f;
}
kernel void next_of(device const float* src [[buffer(0)]],
                    device float* dst [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    dst[i] = src[i] + 1.0f;
}
kernel void set_seven(device float* values [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    values[i] = 7.0f;
}
"""

#: A chain that never waits, each step writing a buffer the pool hands back
#: while the work of two steps earlier may still be reading it.
#:
#: If queue order ever stopped covering that reuse, a step would read a value
#: a later step had already overwritten and the chain would come out short.
fn test_a_chain_of_recycled_buffers_keeps_queue_order() -> void {
    if not gpu.is_available() { return }
    let next_of = gpu.Kernel.compile(ADD_ONE, "next_of")
    defer { next_of.free() }
    var current = gpu.Buffer.of([0.0, 10.0, 20.0, 30.0])
    for _step in 0..300 {
        let following = gpu.Buffer(4)
        next_of.dispatch_async([current, following], 4)
        current.free()
        current = following
    }
    gpu.synchronize()
    assert_eq(current.download(), [300.0, 310.0, 320.0, 330.0])
    current.free()
}

#: A host write into a recycled buffer whose previous owner's kernel has not
#: run yet. Nothing has touched it since it came back, so the write may land
#: on a fresh MTLBuffer instead of waiting -- either way the old kernel must
#: not land on top of it.
fn test_a_host_write_into_a_busy_recycled_buffer_is_not_overwritten() -> void {
    if not gpu.is_available() { return }
    let add_one = gpu.Kernel.compile(ADD_ONE, "add_one")
    defer { add_one.free() }
    for _round in 0..20 {
        let old = gpu.Buffer.of([1.0, 2.0, 3.0, 4.0, 5.0])
        add_one.dispatch_async([old], 5)
        old.free()
        let reused = gpu.Buffer(5)
        reused.upload([9.0, 9.0, 9.0, 9.0, 9.0])
        gpu.synchronize()
        assert_eq(reused.download(), [9.0, 9.0, 9.0, 9.0, 9.0])
        reused.free()
    }
}

#: Once the new owner has queued work against a recycled buffer, its bytes
#: are that work's, and a partial host write must keep the rest of them. A
#: buffer traded for a fresh one at that point would read back zero outside
#: the write.
fn test_a_partial_host_write_keeps_what_queued_work_wrote() -> void {
    if not gpu.is_available() { return }
    let add_one = gpu.Kernel.compile(ADD_ONE, "add_one")
    let set_seven = gpu.Kernel.compile(ADD_ONE, "set_seven")
    defer { add_one.free() }
    defer { set_seven.free() }
    for _round in 0..20 {
        let old = gpu.Buffer.of([1.0, 2.0, 3.0])
        add_one.dispatch_async([old], 3)
        old.free()
        let reused = gpu.Buffer(3)
        set_seven.dispatch_async([reused], 3)
        reused.upload([0.0], 1)
        gpu.synchronize()
        assert_eq(reused.download(), [7.0, 0.0, 7.0])
        reused.free()
    }
}

fn run_child(source: str, settings: str, tag: str) -> Completed {
    let path = f"{temp_dir()}/jaithon_gpu_queue_{tag}_{pid()}.jai"
    write_file(path, source)
    defer { Path(path).remove() }
    return run(["sh", "-c", f"{settings} exec '{argv()[0]}' run --no-cache '{path}'"])
}

fn child_program(body: list[str]) -> str {
    var src = "import std.gpu\n"
    src += "let SOURCE = \"#include <metal_stdlib>\\nusing namespace metal;\\n"
    src += "kernel void add_one(device float* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[i] += 1.0f; }\\n"
    src += "kernel void set_seven(device float* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { v[i] = 7.0f; }\\n"
    src += "kernel void burn(device float* v [[buffer(0)]], uint i [[thread_position_in_grid]]) { float x = v[i]; for (uint k = 0; k < 10000; k++) { x = fma(x, 0.999f, 0.001f); } v[i] = x; }\\n\"\n"
    src += "fn main() -> int {\n"
    src += "    let kernel = gpu.Kernel.compile(SOURCE, \"add_one\")\n"
    for line in body { src += f"    {line}\n" }
    src += "    return 0\n}\n"
    return src
}

#: A wait that never ends is reported, not sat in. The child's first batch
#: waits on an event nobody signals (JAITHON_GPU_DEBUG_STALL), so its
#: synchronize has to give up after the timeout with a RuntimeError that says
#: why -- the shape of the run that once sat in waitUntilCompleted at 0% CPU
#: for five minutes.
fn test_a_stalled_queue_raises_after_the_timeout_instead_of_hanging() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([1.0, 2.0])",
            "kernel.dispatch_async([values], 2)",
            "try { gpu.synchronize() } catch e: RuntimeError { print(f\"caught: {e.message}\") }",
        ]
    )
    let ran = run_child(src, "JAITHON_GPU_DEBUG_STALL=1 JAITHON_GPU_WAIT_TIMEOUT=0.3", "stall")
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(
        ran.stdout.contains("caught: gpu_synchronize(): queued GPU work did not complete"),
        ran.stdout
    )
    assert_true(ran.stdout.contains("did not finish within 0.3 s"), ran.stdout)
}

#: A host write that has to wait for queued work, and whose wait times out,
#: raises and writes nothing. Written anyway, as it once was, the bytes landed
#: under the kernel still queued against them, that kernel then ran on top of
#: them, and nobody was told: the next synchronize said the queue was fine.
fn test_a_host_write_whose_wait_times_out_raises_and_writes_nothing() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([1.0, 2.0])",
            "kernel.dispatch_async([values], 2)",
            "try {",
            "    values.upload([5.0, 5.0])",
            "    print(\"upload went through\")",
            "} catch e: RuntimeError { print(f\"upload raised: {e.message}\") }",
            "gpu.synchronize()",
            "print(f\"after: {values.download()}\")",
        ]
    )
    let ran = run_child(
        src,
        "JAITHON_GPU_DEBUG_STALL=1 JAITHON_GPU_WAIT_TIMEOUT=0.3",
        "stall_write"
    )
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(
        ran.stdout.contains("upload raised: gpu_buffer_upload(): queued GPU work did not complete"),
        ran.stdout
    )
    assert_true(ran.stdout.contains("did not finish within 0.3 s"), ran.stdout)
    assert_true(ran.stdout.contains("after: [2.0, 3.0]"), ran.stdout)
}

#: A read whose wait times out raises rather than hand back the bytes from
#: before the queued kernel. The batch it gave up on is still queued, so it
#: goes back on the books: the synchronize after waits for it, finds nothing
#: new to report (the read already raised it), and the read after that sees
#: the kernel's result.
fn test_a_read_whose_wait_times_out_raises_instead_of_returning_stale_values() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([1.0, 2.0])",
            "kernel.dispatch_async([values], 2)",
            "try { print(f\"read: {values.download()}\") } catch e: RuntimeError { print(f\"read raised: {e.message}\") }",
            "gpu.synchronize()",
            "print(f\"after: {values.download()}\")",
        ]
    )
    let ran = run_child(src, "JAITHON_GPU_DEBUG_STALL=1 JAITHON_GPU_WAIT_TIMEOUT=0.3", "stall_read")
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(
        ran.stdout.contains("read raised: gpu_buffer_download(): queued GPU work did not complete"),
        ran.stdout
    )
    assert_true(ran.stdout.contains("did not finish within 0.3 s"), ran.stdout)
    assert_true(ran.stdout.contains("after: [2.0, 3.0]"), ran.stdout)
}

#: The batch a wait gives up on need not be the buffer's own. Here the stalled
#: one is an earlier batch, and the buffer's own -- a long kernel, then the
#: write of seven -- is queued behind it. The upload raises and writes
#: nothing, and the batches the wait took off the books go back on them, so
#: the read after it waits for the seven instead of reading the bytes from
#: before it. Once the books dropped them: the upload landed, the read came
#: back [1.0, 2.0] while the kernel was still running, nothing raised, and the
#: seven landed on top of it all afterwards.
fn test_a_write_behind_a_stalled_earlier_batch_raises_and_the_batches_stay_queued() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let burn = gpu.Kernel.compile(SOURCE, \"burn\")",
            "let set_seven = gpu.Kernel.compile(SOURCE, \"set_seven\")",
            "let small = gpu.Buffer.of([0.0])",
            "kernel.dispatch_async([small], 1)",
            "gpu.flush()",
            "let big = gpu.Buffer(1048576)",
            "big.fill_zero()",
            "burn.dispatch_async([big], 1048576)",
            "let values = gpu.Buffer(2)",
            "set_seven.dispatch_async([values], 2)",
            "try {",
            "    values.upload([1.0, 2.0])",
            "    print(\"upload went through\")",
            "} catch e: RuntimeError { print(f\"upload raised: {e.message}\") }",
            "print(f\"read: {values.download()}\")",
            "gpu.synchronize()",
            "print(\"synchronize ok\")",
        ]
    )
    let ran = run_child(
        src,
        "JAITHON_GPU_DEBUG_STALL=1 JAITHON_GPU_WAIT_TIMEOUT=0.3",
        "stall_earlier_write"
    )
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(
        ran.stdout.contains(
            "upload raised: gpu_buffer_upload(): queued GPU work did not complete: GPU work queued in batch 1 did not finish within 0.3 s"
        ),
        ran.stdout
    )
    assert_true(ran.stdout.contains("read: [7.0, 7.0]"), ran.stdout)
    assert_true(ran.stdout.contains("synchronize ok"), ran.stdout)
}

#: The read side of the same shape: a read whose wait gives up on an earlier
#: batch raises, and the read after it still waits for the kernel queued
#: behind -- it does not read past batches that were only ever taken off the
#: books to be waited for.
fn test_a_read_behind_a_stalled_earlier_batch_raises_and_the_next_read_waits() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let burn = gpu.Kernel.compile(SOURCE, \"burn\")",
            "let small = gpu.Buffer.of([0.0])",
            "kernel.dispatch_async([small], 1)",
            "gpu.flush()",
            "let big = gpu.Buffer(1048576)",
            "big.fill_zero()",
            "burn.dispatch_async([big], 1048576)",
            "let values = gpu.Buffer.of([1.0, 2.0])",
            "kernel.dispatch_async([values], 2)",
            "try { print(f\"first read: {values.download()}\") } catch e: RuntimeError { print(f\"first read raised: {e.message}\") }",
            "print(f\"second read: {values.download()}\")",
            "gpu.synchronize()",
            "print(\"synchronize ok\")",
        ]
    )
    let ran = run_child(
        src,
        "JAITHON_GPU_DEBUG_STALL=1 JAITHON_GPU_WAIT_TIMEOUT=0.3",
        "stall_earlier_read"
    )
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(
        ran.stdout.contains(
            "first read raised: gpu_buffer_download(): queued GPU work did not complete: GPU work queued in batch 1 did not finish within 0.3 s"
        ),
        ran.stdout
    )
    assert_true(ran.stdout.contains("second read: [2.0, 3.0]"), ran.stdout)
    assert_true(ran.stdout.contains("synchronize ok"), ran.stdout)
}

#: The backpressure wait inside a dispatch that never reads is a wait like any
#: other: when it times out, the dispatch raises with the reason, not a bare
#: "did not accept or complete the kernel".
fn test_a_dispatch_whose_backpressure_wait_times_out_says_why() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([0.0, 0.0])",
            "var said = \"\"",
            "for _i in 0..40 { try { kernel.dispatch_async([values], 2) } catch e: RuntimeError { if said == \"\" { said = e.message } } }",
            "gpu.synchronize()",
            "print(f\"said: {said}\")",
        ]
    )
    let ran = run_child(
        src,
        "JAITHON_GPU_DEBUG_STALL=1 JAITHON_GPU_WAIT_TIMEOUT=0.3 JAITHON_GPU_KERNEL_COMMIT=1",
        "stall_dispatch"
    )
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(
        ran.stdout.contains(
            "queued GPU work did not complete: GPU work queued in batch 1 did not finish within 0.3 s"
        ),
        ran.stdout
    )
}

#: JAITHON_GPU_POISON reaches the pool paths a normal run takes. A recycled
#: buffer still busy with its previous owner's kernel is poisoned on the
#: queue, behind that kernel, instead of waited for, so a first host write can
#: still trade it for a fresh buffer -- and that fresh buffer is poisoned too,
#: so a partial write leaves NaN around it. Read before any write, a busy
#: recycled buffer reads NaN through the queue.
fn test_poison_covers_a_busy_recycled_buffer_and_its_trade() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let old = gpu.Buffer.of([1.0, 2.0, 3.0])",
            "kernel.dispatch_async([old], 3)",
            "old.free()",
            "let traded = gpu.Buffer(3)",
            "traded.upload([0.0], 1)",
            "let t = traded.download()",
            "print(f\"traded {t[0] != t[0]} {t[1]} {t[2] != t[2]}\")",
            "let other = gpu.Buffer.of([1.0, 2.0, 3.0, 4.0])",
            "kernel.dispatch_async([other], 4)",
            "other.free()",
            "let unread = gpu.Buffer(4)",
            "let u = unread.download()",
            "print(f\"unread {u[0] != u[0]} {u[3] != u[3]}\")",
        ]
    )
    let ran = run_child(src, "JAITHON_GPU_POISON=1", "poison")
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(ran.stdout.contains("traded true 0.0 true"), ran.stdout)
    assert_true(ran.stdout.contains("unread true true"), ran.stdout)
}

#: POISON queues the fill of a busy recycled buffer instead of draining the
#: queue for it. Each step below takes back the buffer the step before freed,
#: still busy, so a fill that waited would commit and drain once a step -- 40
#: command buffers, and a recycled buffer that is never busy, which is the
#: pool path POISON exists to check. Queued, the loop stays one batch.
fn test_poison_fills_a_busy_recycled_buffer_on_the_queue() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let a = gpu.Buffer.of([1.0, 2.0, 3.0])",
            "for _i in 0..40 {",
            "    let t = gpu.Buffer(3)",
            "    kernel.dispatch_async([t], 3)",
            "    kernel.dispatch_async([a], 3)",
            "    t.free()",
            "}",
            "gpu.synchronize()",
            "print(a.download())",
        ]
    )
    let ran = run_child(
        src,
        "JAITHON_GPU_POISON=1 JAITHON_GPU_METER=1 JAITHON_GPU_KERNEL_COMMIT=0",
        "poison_queue"
    )
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(ran.stdout.contains("[41.0, 42.0, 43.0]"), ran.stdout)
    assert_true(ran.stderr.contains("buffers 1 "), ran.stderr)
}

#: A loop that never reads still has its work committed in bounded pieces.
#: With the kernel-only split off, only the size cap can commit, so the meter
#: counts one buffer per hundred dispatches -- and the answer is still exact
#: across every boundary.
fn test_the_batch_cap_commits_a_loop_that_never_waits() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([0.0, 5.0])",
            "for _i in 0..1000 { kernel.dispatch_async([values], 2) }",
            "gpu.synchronize()",
            "print(values.download())",
        ]
    )
    let ran = run_child(
        src,
        "JAITHON_GPU_METER=1 JAITHON_GPU_KERNEL_COMMIT=0 JAITHON_GPU_BATCH_CAP=100",
        "cap"
    )
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(ran.stdout.contains("[1000.0, 1005.0]"), ran.stdout)
    assert_true(ran.stderr.contains("buffers 10 "), ran.stderr)
}

#: The same loop with nothing capping it is one buffer, which is what the cap
#: is measured against -- and what the old default did to every unread loop.
fn test_without_the_cap_an_unread_loop_is_one_buffer() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([0.0, 5.0])",
            "for _i in 0..1000 { kernel.dispatch_async([values], 2) }",
            "gpu.synchronize()",
            "print(values.download())",
        ]
    )
    let ran = run_child(
        src,
        "JAITHON_GPU_METER=1 JAITHON_GPU_KERNEL_COMMIT=0 JAITHON_GPU_BATCH_CAP=0",
        "nocap"
    )
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(ran.stdout.contains("[1000.0, 1005.0]"), ran.stdout)
    assert_true(ran.stderr.contains("buffers 1 "), ran.stderr)
}

#: Kernel-only work is committed every 64 dispatches by default, so the host
#: and the device overlap and freed buffers settle for the pool. The idle
#: kick is off here, so only the 64-dispatch split commits.
fn test_a_kernel_only_loop_commits_every_sixty_four_dispatches() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([0.0, 5.0])",
            "for _i in 0..640 { kernel.dispatch_async([values], 2) }",
            "gpu.synchronize()",
            "print(values.download())",
        ]
    )
    let ran = run_child(src, "JAITHON_GPU_METER=1 JAITHON_GPU_IDLE_KICK=0", "kernel")
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(ran.stdout.contains("[640.0, 645.0]"), ran.stdout)
    assert_true(ran.stderr.contains("buffers 10 "), ran.stderr)
}

#: While fewer than two committed buffers are still running, kernel-only work
#: is committed every 8 dispatches, so an idle device starts on the head of a
#: step while the host is still encoding the rest. Sixteen dispatches from an
#: idle queue are two buffers whatever the device's speed.
fn test_an_idle_device_is_handed_work_after_eight_dispatches() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([0.0, 5.0])",
            "for _i in 0..16 { kernel.dispatch_async([values], 2) }",
            "gpu.synchronize()",
            "print(values.download())",
        ]
    )
    let ran = run_child(src, "JAITHON_GPU_METER=1", "kick")
    assert_eq(ran.exit_code, 0, ran.stderr)
    assert_true(ran.stdout.contains("[16.0, 21.0]"), ran.stdout)
    assert_true(ran.stderr.contains("buffers 2 "), ran.stderr)
}

#: A read that ends its wait on the commit event, before the completion
#: handler has run, still sees every kernel queued before it, read after read.
fn test_a_read_that_spins_on_the_commit_event_sees_every_kernel() -> void {
    if not gpu.is_available() { return }
    let src = child_program(
        [
            "let values = gpu.Buffer.of([0.0, 5.0])",
            "var ok = true",
            "for i in 1..=200 {",
            "    kernel.dispatch_async([values], 2)",
            "    let seen = values.download()",
            "    if seen[0] != float(i) or seen[1] != float(i + 5) { ok = false }",
            "}",
            "print(f\"ok {ok}\")",
        ]
    )
    for spin in ["0", "250", "100000"] {
        let ran = run_child(src, f"JAITHON_GPU_SPIN_US={spin}", f"spin{spin}")
        assert_eq(ran.exit_code, 0, ran.stderr)
        assert_true(ran.stdout.contains("ok true"), ran.stdout)
    }
}
