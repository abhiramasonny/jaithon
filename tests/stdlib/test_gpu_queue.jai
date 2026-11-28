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
