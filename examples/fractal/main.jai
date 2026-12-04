#: One Mandelbrot image computed four ways: the interpreter, the typed tier (@compile), every
#: performance core (isolates sharing one buffer) and the GPU (@kernel). Prints the time of each
#: and writes mandelbrot.png.
#:
#:     jaithon run examples/fractal/main.jai -- [--out mandelbrot.png]
from std.gpu import GPU, U32, array, launch, tid2
from std.isolate import SharedBuffer, performance_cores, spawn
from std.linalg import float32, u32
from std.math import TAU, cos, log
from std.os import argv
from std.render.image import encode_rgba, save_png
from std.time import Instant

let W = 1600
let H = 1000
let MAX_ITER = 600
let CENTER_X = -0.7436438870371587
let CENTER_Y = 0.1318259042053120
let SPAN = 0.0045

fn escape_dynamic(cx, cy, max_iter) {
    var x = 0.0
    var y = 0.0
    var i = 0
    while i < max_iter and x * x + y * y <= 4.0 {
        let t = x * x - y * y + cx
        y = 2.0 * x * y + cy
        x = t
        i += 1
    }
    return i
}

fn rows_dynamic(out, w, h, start, step, max_iter) {
    let scale = SPAN / w
    var row = start
    while row < h {
        let cy = CENTER_Y + (row - h / 2) * scale
        for col in 0..w {
            out[row * w + col] = escape_dynamic(CENTER_X + (col - w / 2) * scale, cy, max_iter)
        }
        row += step
    }
}

@compile
fn rows_typed(
    out: list[int],
    w: int,
    h: int,
    start: int,
    step: int,
    max_iter: int,
    cx0: float,
    cy0: float,
    span: float
) -> void {
    let scale = span / float(w)
    var row = start
    while row < h {
        let cy = cy0 + float(row - h / 2) * scale
        for col in 0..w {
            let cx = cx0 + float(col - w / 2) * scale
            var x = 0.0
            var y = 0.0
            var i = 0
            while i < max_iter and x * x + y * y <= 4.0 {
                let t = x * x - y * y + cx
                y = 2.0 * x * y + cy
                x = t
                i += 1
            }
            out[row * w + col] = i
        }
        row += step
    }
}

fn band_worker(buf: SharedBuffer, start: int, step: int) -> int {
    rows_typed(buf.i64(), W, H, start, step, MAX_ITER, CENTER_X, CENTER_Y, SPAN)
    return start
}

@kernel
fn rows_gpu(
    out: array[u32],
    w: int,
    h: int,
    max_iter: int,
    cx0: float32,
    cy0: float32,
    scale: float32
) {
    let (col, row) = tid2()
    let cx = cx0 + float(col - w / 2) * scale
    let cy = cy0 + float(row - h / 2) * scale
    var x: float32 = 0.0
    var y: float32 = 0.0
    var i = 0
    while i < max_iter and x * x + y * y <= 4.0 {
        let t = x * x - y * y + cx
        y = 2.0 * x * y + cy
        x = t
        i += 1
    }
    out[row * w + col] = i
}

fn report(label: str, started: Instant) -> float {
    let ms = started.elapsed().to_millis()
    print(f"  {label:<38} {ms:>9.1f} ms")
    return ms
}

fn palette(i: int) -> int {
    if i >= MAX_ITER { return 0 }
    let t = 0.18 * log(float(i) + 1.0)
    let r = 0.5 + 0.5 * cos(TAU * (t + 0.00))
    let g = 0.5 + 0.5 * cos(TAU * (t + 0.10))
    let b = 0.5 + 0.5 * cos(TAU * (t + 0.20))
    let fade = min(1.0, float(i) / 12.0)
    return int(255.0 * r * fade) | int(255.0 * g * fade) << 8 | int(255.0 * b * fade) << 16
}

fn write_image(counts: list[int], path: str) -> void {
    let pixels = array(U32, W * H)
    var lut = [palette(i) for i in 0..MAX_ITER + 1]
    for k in 0..W * H { pixels[k] = lut[counts[k]] }
    save_png(path, encode_rgba(pixels, W, H))
}

fn main() -> int {
    let args = argv()
    var out_path = "mandelbrot.png"
    for k in 0..args.len() - 1 { if args[k] == "--out" { out_path = args[k + 1] } }
    let cores = performance_cores()
    print(f"Mandelbrot {W}x{H}, up to {MAX_ITER} iterations per pixel")

    let slow_rows = H // 10
    var warm: list[int] = [0 for _k in 0..W]
    rows_typed(warm, W, 1, 0, 1, 8, CENTER_X, CENTER_Y, SPAN)
    let warm_gpu = array(U32, 64, device: GPU)
    launch(rows_gpu, dim: (8, 8), inputs: [warm_gpu, 8, 8, 8, 0.0, 0.0, 0.1], device: GPU).wait()
    var dynamic: list[any] = [0 for _k in 0..W * H]
    var clock = Instant.now()
    rows_dynamic(dynamic, W, H, 0, 10, MAX_ITER)
    let interp_ms = report("interpreter + JIT (1/10 of the rows)", clock)

    var typed: list[int] = [0 for _k in 0..W * H]
    clock = Instant.now()
    rows_typed(typed, W, H, 0, 1, MAX_ITER, CENTER_X, CENTER_Y, SPAN)
    let typed_ms = report("@compile, one core", clock)

    let shared = SharedBuffer(W * H * 8)
    clock = Instant.now()
    let workers = [spawn(band_worker, shared, k, cores) for k in 0..cores]
    for w in workers { let _done = w.join() }
    let parallel_ms = report(f"@compile on {cores} cores (isolates)", clock)
    let parallel = shared.i64()

    let gpu_counts = array(U32, W * H, device: GPU)
    let scale: float32 = SPAN / float(W)
    clock = Instant.now()
    launch(rows_gpu, dim: (W, H), inputs: [gpu_counts, W, H, MAX_ITER, CENTER_X, CENTER_Y, scale], device: GPU).wait()
    let gpu_ms = report("@kernel on the GPU (float32)", clock)

    var same = 0
    var gpu_close = 0
    let gpu_list = gpu_counts.to_list()
    for k in 0..W * H {
        if typed[k] == parallel[k] { same += 1 }
        let d = typed[k] - gpu_list[k]
        if d >= -2 and d <= 2 { gpu_close += 1 }
    }
    for row in 0..slow_rows {
        let r = row * 10
        for col in 0..W { if dynamic[r * W + col] != typed[r * W + col] { same -= W * H } }
    }
    let total = float(W * H)
    print()
    print(f"  typed vs interpreter (full image)  {interp_ms * 10.0 / typed_ms:>9.1f}x faster")
    print(f"  {cores} cores vs one                    {typed_ms / parallel_ms:>9.1f}x faster")
    print(f"  GPU vs one core                     {typed_ms / gpu_ms:>9.1f}x faster")
    print(f"  CPU paths agree exactly on {100.0 * float(same) / total:.2f}% of pixels")
    print(f"  GPU float32 within 2 iterations on {100.0 * float(gpu_close) / total:.2f}% of pixels")

    write_image(parallel, out_path)
    print(f"\nwrote {out_path}")
    return 0
}
