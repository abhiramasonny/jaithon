#: One scheduler for the CPU (Accelerate), the GPU (Metal) and the neural
#: engine (Core ML): what each device has queued, what work costs on each,
#: and where a product, a chain of products or a whole model invocation runs.
#:
#: Every buffer carries the work queued on it on any device: GPU command
#: buffers by batch number, Core ML predictions by a completion signal. A CPU
#: read or write of a buffer waits for both, a GPU encode that touches a
#: buffer waits for its Core ML work, so a prediction started with
#: `CoreMLRunner.submit` overlaps GPU work and the caller sees synchronous
#: results whenever it reads them.
#:
#: Decisions come from three places, all here:
#: - sizes and residency, for single products (`product_device`): a buffer is
#:   resident on the GPU while it has GPU work the host has not waited for,
#:   which follows program order and never the clock;
#: - the cost model below, for a chain of products run whole on one device
#:   (`chain_device`);
#: - measured timings by model and shape (`measured`, `record`, persisted in
#:   `routes.tsv`) plus each device's live backlog, for model invocations
#:   (`model_device`).
#:
#: ```
#: product_device(16, 16, 16, false)              # "cpu"
#: model_device(0.6, 0.4, -1.0)                   # "ane"
#: split(10, 1.0, 1.0)                            # 5
#: ```
from std.gpu.kernel import Buffer
from std.io import Path
from std.os import env, home_dir

#: The devices a decision can name.
pub let DEVICES = ["gpu", "ane", "cpu"]

#: The GPU's sustained rate on the products the CPU route weighs itself
#: against, and its memory bandwidth, as the GEMM tuner assumes them.
pub let GPU_ASSUMED_FLOPS = 2.0e12
pub let GPU_ASSUMED_BYTES_PER_SECOND = 2.0e11

#: What the CPU route (`std.gpu.host`, Accelerate on the matrix units) is
#: charged, measured on an M5 Max with the products' operands already in
#: memory: 400-670 GFLOPS from 256x64x64 up to 2048x784x256, a 1x4096x4096
#: product bound by memory at 98 GB/s, and about two microseconds for a call
#: from Jaithon around a product that does nothing (30x2x16 ran 0.7 us).
pub let HOST_ASSUMED_FLOPS = 4.0e11
pub let HOST_ASSUMED_BYTES_PER_SECOND = 1.0e11
pub let HOST_CALL_SECONDS = 0.000002

#: What a tanh, sigmoid or GELU epilogue adds on the CPU per output element,
#: where the GPU folds it into the product for nothing: two 14400x64 tanh
#: layers cost 1.3 ms more than the same layers with ReLU on one thread, and
#: within noise of them (0.6 against 0.8 ms) spread over the cores, which is
#: how the epilogue runs, so it is charged a seventh of the one-thread cost.
pub let HOST_CURVE_SECONDS = 0.0000000001

#: What the same product costs queued on the GPU: encoding one product behind
#: others ran 7-9 us at every shape up to 300x64x64, and one product
#: dispatched and waited for ran 170-210 us whatever its size below a few
#: million multiply-adds. That wait is what the CPU route saves, and it is
#: paid once per chain that ends on the host.
pub let GPU_DISPATCH_SECONDS = 0.000008
pub let GPU_ROUND_TRIP_SECONDS = 0.00018

#: The longest a chain may be estimated to keep the CPU busy and still be
#: sent there. Past it the two routes are near a tie and the CPU one is the
#: one other work on the machine slows: 14400 rows through two 64-wide tanh
#: layers (estimated 0.33 ms) ran 1.1-1.4 ms warm on the CPU against 1.0 on
#: the GPU at a load average of 32, and 10 ms against 2 at 70.
pub let HOST_MAX_CHAIN_SECONDS = 0.0002

#: Multiplies at or below which one product runs on the CPU when its operands
#: are not resident on the GPU. Measured on an M5 Max: 300x64x64 (1.2
#: million) ran 6.2 us through Accelerate against 7.6 us only to encode on the
#: GPU, and 128x384x256 (12.6 million) 37.7 against 28.5, so up to here the
#: CPU is no slower even when nothing waits for the answer, and when
#: something does it saves the round trip.
pub let HOST_PRODUCT_WORK = 4 * 1024 * 1024

#: A rival device must beat the GPU by this factor to take a model from it.
pub let MUST_BEAT = 0.9

fn native_device(device: str) -> int {
    if device == "gpu" { return 0 }
    if device == "ane" { return 1 }
    if device == "cpu" { return 2 }
    throw ValueError(f"device must be one of {DEVICES}, got {device}")
}

#: What one device has queued and not finished.
pub class Backlog {
    #: Estimated seconds until the queued work is done.
    pub let seconds: float
    #: Queued items: GPU command buffers in flight, or Core ML predictions.
    pub let pending: int
    #: The measured cost of one queued item: seconds per encoded GPU unit,
    #: or per prediction.
    pub let unit_seconds: float

    pub fn init(self, seconds: float, pending: int, unit_seconds: float) {
        self.seconds = seconds
        self.pending = pending
        self.unit_seconds = unit_seconds
    }
}

#: The work queued on `device` ("gpu", "ane" or "cpu", the last meaning Core
#: ML predictions on the CPU; Accelerate runs on the calling thread and never
#: queues). GPU completion comes from Metal's completion handlers and
#: `GPUEndTime`, Core ML completion from each prediction's signal.
pub fn backlog(device: str) -> Backlog {
    let found = __prim__.gpu_device_backlog(native_device(device))
    return Backlog(found[0], int(found[1]), found[2])
}

#: Wait for every Core ML prediction started with `submit`. GPU work is
#: waited for by `std.gpu.synchronize`.
pub fn wait_all() -> void { __prim__.coreml_wait_all() }

#: Whether `buffer` has GPU work queued that the host has not waited for
#: since. It follows program order alone: the same program asks the same
#: question at the same point and gets the same answer whatever the GPU's
#: timing.
pub fn resident(buffer: Buffer) -> bool { return __prim__.gpu_buffer_pending(buffer.handle_of()) }

fn product_bytes(rows: int, inner: int, columns: int) -> float {
    return 4.0 *
        (float(rows) * float(inner) + float(inner) * float(columns) + float(rows) * float(columns))
}

#: Estimated seconds of one `rows x inner x columns` product on the CPU route.
pub fn estimated_host_seconds(rows: int, inner: int, columns: int) -> float {
    let flops = 2.0 * float(rows) * float(inner) * float(columns)
    return HOST_CALL_SECONDS +
        max(flops / HOST_ASSUMED_FLOPS, product_bytes(rows, inner, columns) / HOST_ASSUMED_BYTES_PER_SECOND)
}

#: Estimated seconds of the same product encoded behind other GPU work, not
#: counting the wait for it.
pub fn estimated_queued_seconds(rows: int, inner: int, columns: int) -> float {
    let flops = 2.0 * float(rows) * float(inner) * float(columns)
    return GPU_DISPATCH_SECONDS +
        max(flops / GPU_ASSUMED_FLOPS, product_bytes(rows, inner, columns) / GPU_ASSUMED_BYTES_PER_SECOND)
}

#: Whether a product of this size belongs on the CPU when nothing ties it to
#: the GPU: float32, at most `HOST_PRODUCT_WORK` multiplies, and Accelerate
#: present.
pub fn product_fits_host(rows: int, inner: int, columns: int, dtype: str = "float32") -> bool {
    if dtype != "float32" or inner <= 0 { return false }
    if rows * inner * columns > HOST_PRODUCT_WORK { return false }
    return __prim__.gpu_host_available()
}

#: Where one product runs: "cpu" when it fits the host and none of its
#: operands is resident on the GPU, else "gpu", behind the work that writes
#: them. The answer depends on sizes and residency only; a CPU product whose
#: operands still have Core ML work waits for it.
pub fn product_device(rows: int, inner: int, columns: int, resident: bool, dtype: str = "float32") -> str {
    if not resident and product_fits_host(rows, inner, columns, dtype) { return "cpu" }
    return "gpu"
}

#: Estimated seconds of a chain of `products` (each `[inner, columns,
#: curved]`) over `rows` rows run `passes` times on the CPU, then queued on
#: the GPU with `round_trips` waits at the end, with `extra_kernels`
#: elementwise encodes beside the products and `host_floats` floats the CPU
#: alone has to move.
pub fn chain_seconds(
    products: list[list[int]],
    rows: int,
    passes: int,
    round_trips: float,
    extra_kernels: int = 0,
    host_floats: int = 0
) -> tuple[float, float] {
    var host = 0.0
    var queued = 0.0
    for product in products {
        host += estimated_host_seconds(rows, product[0], product[1])
        if product[2] != 0 { host += float(rows * product[1]) * HOST_CURVE_SECONDS }
        queued += estimated_queued_seconds(rows, product[0], product[1])
    }
    let kernels = float(extra_kernels)
    let host_total = host * float(passes) + kernels * estimated_host_seconds(1, 1, 1) +
        4.0 * float(host_floats) / HOST_ASSUMED_BYTES_PER_SECOND
    let queued_total = queued * float(passes) +
        kernels * estimated_queued_seconds(1, 1, 1) +
        round_trips * GPU_ROUND_TRIP_SECONDS
    return (host_total, queued_total)
}

#: Where a chain runs whole: "cpu" when `chain_seconds`, plus
#: `host_extra_seconds` the CPU alone pays (an optimiser's update), puts it
#: below the GPU and, when `capped`, under `HOST_MAX_CHAIN_SECONDS`; else
#: "gpu". `gpu_step_seconds`, when positive, is another GPU way to run the
#: same step (a replayed one) that the GPU side takes when it is cheaper.
pub fn chain_device(
    products: list[list[int]],
    rows: int,
    passes: int,
    round_trips: float,
    extra_kernels: int = 0,
    capped: bool = true,
    host_floats: int = 0,
    host_extra_seconds: float = 0.0,
    gpu_step_seconds: float = -1.0
) -> str {
    if rows <= 0 { return "gpu" }
    let (chain, queued) = chain_seconds(products, rows, passes, round_trips, extra_kernels, host_floats)
    let host = chain + host_extra_seconds
    if capped and host > HOST_MAX_CHAIN_SECONDS { return "gpu" }
    var gpu = queued
    if gpu_step_seconds > 0.0 { gpu = min(gpu, gpu_step_seconds + round_trips * GPU_ROUND_TRIP_SECONDS) }
    return if host < gpu { "cpu" } else { "gpu" }
}

#: What a replayed training step (`jaitensor.replay`) costs on the GPU: a
#: fixed part, the recorded kernels' launch and barrier overhead on a device
#: that is otherwise idle, and the step's arithmetic, three passes of two
#: flops a forward multiply-add. Measured under the GPU lock on
#: [784-128-64-10] at a batch of 64 (6.9 million forward multiply-adds):
#: 71-85 us a step for SGD, momentum and Adam alike.
pub let REPLAY_STEP_SECONDS = 0.00006
pub let REPLAY_ASSUMED_FLOPS = 2.0e12

#: Estimated seconds of one replayed training step of `forward_macs`
#: multiply-adds.
pub fn replay_step_seconds(forward_macs: int) -> float {
    return REPLAY_STEP_SECONDS + 6.0 * float(forward_macs) / REPLAY_ASSUMED_FLOPS
}

#: What an optimiser's update adds on the CPU route per parameter and step,
#: beyond plain SGD: momentum keeps one moment, Adam two and a bias
#: correction. Measured under the GPU lock on [784-128-64-10] at a batch of
#: 64 (109 thousand parameters), median us a step on the CPU route: SGD 97,
#: momentum 116, Adam 130.
pub let HOST_MOMENTUM_SECONDS_PER_PARAMETER = 0.00000000017
pub let HOST_ADAM_SECONDS_PER_PARAMETER = 0.0000000003

#: Seconds the CPU route's update of `parameters` adds to a step for the
#: optimiser that keeps `moments` moments per parameter (0 SGD, 1 momentum,
#: 2 Adam).
pub fn host_update_seconds(parameters: int, moments: int) -> float {
    if moments >= 2 { return float(parameters) * HOST_ADAM_SECONDS_PER_PARAMETER }
    if moments == 1 { return float(parameters) * HOST_MOMENTUM_SECONDS_PER_PARAMETER }
    return 0.0
}

#: Where a model invocation runs given its measured milliseconds on each
#: device (negative for unmeasured or unusable): a rival takes it from the
#: GPU only by `MUST_BEAT`, the CPU takes it from the engine the same way.
#: With `queued`, each device's live backlog is added to its time first, so a
#: busy GPU or a full engine queue sends work to the other.
pub fn model_device(gpu_ms: float, ane_ms: float, cpu_ms: float, queued: bool = false) -> str {
    var gpu_cost = gpu_ms
    var ane_cost = ane_ms
    var cpu_cost = cpu_ms
    if queued {
        if gpu_cost > 0.0 { gpu_cost += backlog("gpu").seconds * 1000.0 }
        if ane_cost > 0.0 { ane_cost += backlog("ane").seconds * 1000.0 }
        if cpu_cost > 0.0 { cpu_cost += backlog("cpu").seconds * 1000.0 }
    }
    var best = "gpu"
    var best_ms = gpu_cost
    if ane_cost > 0.0 and (best_ms < 0.0 or ane_cost < best_ms * MUST_BEAT) {
        best = "ane"
        best_ms = ane_cost
    }
    if cpu_cost > 0.0 and (best_ms < 0.0 or cpu_cost < best_ms * MUST_BEAT) { best = "cpu" }
    return best
}

#: How many of `count` independent calls go to the first of two devices that
#: take `first_ms` and `second_ms` a call, so both finish together.
pub fn split(count: int, first_ms: float, second_ms: float) -> int {
    if count <= 0 { return 0 }
    if first_ms <= 0.0 { return 0 }
    if second_ms <= 0.0 { return count }
    let share = second_ms / (first_ms + second_ms)
    return max(0, min(count, int(float(count) * share + 0.5)))
}

#: A Core ML prediction running off the calling thread. Its outputs are
#: ordinary tensors: reading them, writing them, freeing them or handing them
#: to the GPU waits for it, so `wait` is only needed to see its error at a
#: place of the caller's choosing.
pub class Pending {
    var ticket: int
    var settled: bool

    pub fn init(self, ticket: int) {
        self.ticket = ticket
        self.settled = false
    }

    #: Whether the prediction has finished, without waiting.
    pub fn ready(self) -> bool {
        if self.settled { return true }
        return __prim__.coreml_ready(self.ticket)
    }

    #: Wait for the prediction, raising `RuntimeError` if it failed.
    pub fn wait(self) -> void {
        if self.settled { return }
        self.settled = true
        __prim__.coreml_wait(self.ticket)
    }

    #: Stop tracking it here; its outputs still wait for it.
    pub fn drop(self) -> void {
        if self.settled { return }
        self.settled = true
        __prim__.coreml_drop(self.ticket)
    }
}

fn cache_dir() -> Path {
    let forced = env("JAITHON_COREML_CACHE")
    if forced is not null and forced.len() > 0 { return Path(forced) }
    return Path(home_dir()).join(".cache", "jaithon", "coreml")
}

#: Where measured timings are kept: `routes.tsv` beside the compiled Core ML
#: programs (`JAITHON_COREML_CACHE`, else `~/.cache/jaithon/coreml`).
pub fn timings_path() -> Path { return cache_dir().join("routes.tsv") }

fn load_timings() -> dict[str, list[str]] {
    var found: dict[str, list[str]] = {}
    let path = timings_path()
    if not path.exists() { return found }
    try {
        for line in path.read_text().split("\n") {
            let parts = line.split("\t")
            if parts.len() >= 5 { found[parts[0]] = parts }
        }
    } catch _failure: Error {
        return {}
    }
    return found
}

fn number(text: str) -> float {
    try {
        return float(text)
    } catch _failure: Error {
        return -1.0
    }
}

#: Measured milliseconds for `key` on the GPU, the engine and the CPU and
#: the device chosen from them, or null when nothing was recorded.
pub class Timings {
    pub let gpu_ms: float
    pub let ane_ms: float
    pub let cpu_ms: float
    pub let choice: str
    #: What compiling and loading the exported program took, or -1.
    pub let prepare_ms: float

    pub fn init(self, gpu_ms: float, ane_ms: float, cpu_ms: float, choice: str, prepare_ms: float = -1.0) {
        self.gpu_ms = gpu_ms
        self.ane_ms = ane_ms
        self.cpu_ms = cpu_ms
        self.choice = if DEVICES.contains(choice) { choice } else { "gpu" }
        self.prepare_ms = prepare_ms
    }
}

#: The timings recorded for `key`, by this process or an earlier one.
pub fn measured(key: str) -> Timings? {
    let row = load_timings().get(key, null)
    if row is null { return null }
    let prepare = if row.len() > 5 { number(row[5]) } else { -1.0 }
    return Timings(number(row[1]), number(row[2]), number(row[3]), row[4], prepare)
}

#: What an export is assumed to cost before one has been measured: a Core ML
#: compile of each precision (about 30 ms apiece for a two-block
#: transformer) and loading the half-precision one onto the engine, which is
#: most of it (240 ms).
pub let PREPARE_PRIOR_MS = 300.0

#: The share of a call's GPU time another device is assumed to save before
#: one has been timed.
pub let PRIOR_SAVING = 0.5

#: Whether exporting a model for another device pays: the time it saves a
#: call, from `known` timings or else `PRIOR_SAVING` of `gpu_ms`, times the
#: calls expected before its weights next change, against what the compile
#: and load cost (`known.prepare_ms`, else `PREPARE_PRIOR_MS`). Timings that
#: chose the GPU never pay.
pub fn export_pays(known: Timings?, gpu_ms: float, expected_calls: float) -> bool {
    var saving = gpu_ms * PRIOR_SAVING
    var cost = PREPARE_PRIOR_MS
    if known is not null {
        if known.choice == "gpu" { return false }
        let rival = if known.choice == "ane" { known.ane_ms } else { known.cpu_ms }
        saving = known.gpu_ms - rival
        if known.prepare_ms > 0.0 { cost = known.prepare_ms }
    }
    return saving > 0.0 and saving * expected_calls > cost
}

#: The calls to expect before the next weight change: the recent run length
#: between changes (`per_version`, an average the owner keeps, negative when
#: there is none), or the calls already made since the last one when that is
#: longer, on the rule that a run of calls tends to go on about as long as it
#: has lasted.
pub fn expected_calls(since_change: int, per_version: float) -> float {
    return max(float(since_change), per_version)
}

#: How many keys `routes.tsv` keeps; the oldest written go first.
pub let MAX_TIMINGS = 512

#: Record timings for `key`, merged into what is kept on disk.
pub fn record(key: str, gpu_ms: float, ane_ms: float, cpu_ms: float, choice: str, prepare_ms: float = -1.0) -> void {
    var rows: list[list[str]] = []
    var kept_prepare = prepare_ms
    for (known, row) in load_timings().items() {
        if known != key {
            rows.push(row)
        } elif kept_prepare <= 0.0 and row.len() > 5 {
            kept_prepare = number(row[5])
        }
    }
    rows.push([key, f"{gpu_ms:.4f}", f"{ane_ms:.4f}", f"{cpu_ms:.4f}", choice, f"{kept_prepare:.1f}"])
    let start = if rows.len() > MAX_TIMINGS { rows.len() - MAX_TIMINGS } else { 0 }
    var text = ""
    for index in start..rows.len() { text = text + "\t".join(rows[index]) + "\n" }
    try {
        let path = timings_path()
        path.parent().mkdir(parents: true, exist_ok: true)
        path.write_text(text)
    } catch _failure: Error {
        return
    }
}

#: Make the next `count` predictions started with `submit` fail in the
#: background, for tests of how a failure reaches the caller.
pub fn fail_next_predictions(count: int) -> void { __prim__.coreml_debug_fail(count) }

#: Hold the next prediction started with `submit` for `ms` milliseconds before
#: it runs, for tests that need it still running when they look.
pub fn hold_next_prediction(ms: int) -> void { __prim__.coreml_debug_hold(ms) }
