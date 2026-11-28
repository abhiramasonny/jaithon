#: Running inference on the neural engine when it is the faster place for it.
#:
#: Any graph built with `__prim__.graph_*` is also recorded as a Core ML
#: program, so the same model a plan runs on the GPU can be written out,
#: compiled by Core ML and placed on the neural engine without anyone writing
#: Core ML code. A compiled program is cached on disk under a digest of its
#: operations, shapes and weights (`JAITHON_COREML_CACHE`, else
#: `~/.cache/jaithon/coreml`), so the compile is paid once per model and shape.
#: The cache is held to `JAITHON_COREML_CACHE_MB` (2048), least recently used
#: entries going first.
#:
#: On this M5 Max the neural engine wins most batch-one inference outright,
#: per synchronised call: ResNet-18 0.39 ms against 1.00 on the GPU plan,
#: YOLOv8n 1.10 against 1.84, a 256-wide transformer block over 128 tokens
#: 0.15 against 0.60, a small jaitensor CNN 0.06 against 0.54. At a batch of
#: 16 the same block is 1.05 there against 0.60 on the GPU, and a ViT-Tiny or
#: an EfficientNet stays on the GPU too, so the answer depends on the model
#: and the shape, and `InferenceRouter` measures it rather than guessing. With
#: the GPU loaded by other work the block took 8.8 ms a call there and 1.1 on
#: the engine the router moved it to. The engine computes in half precision;
#: results agree with the GPU to a few parts in a thousand, and the router
#: checks that before it trusts a model there.
#:
#: ```
#: let router = InferenceRouter(program, "jaicv-plan")
#: let outputs = router.run([image], gpu_path, "auto")
#: ```
import std.device as sched
import std.gpu as gpu
from std.device import Pending, Timings
from std.os import env
from std.time import Instant
from .tensor import Tensor

#: Core ML's compute units, as `MLComputeUnits` numbers them.
pub let CPU_ONLY = 0
pub let CPU_AND_GPU = 1
pub let EVERYTHING = 2
pub let NEURAL_ENGINE = 3

#: The devices an inference call can name.
pub let DEVICES = ["auto", "gpu", "ane", "cpu"]

#: A recorded graph as a Core ML program, compiled when first asked for.
pub class CoreMLProgram {
    let handle: int
    var freed: bool

    pub fn init(self, handle: int) {
        self.handle = handle
        self.freed = false
    }

    #: The program a graph builder has recorded between `inputs` and
    #: `outputs`, its value ids. Null where there is no Core ML.
    pub static fn of(builder: int, inputs: list[int], outputs: list[int]) -> CoreMLProgram? {
        try {
            return CoreMLProgram(__prim__.coreml_program(builder, inputs, outputs))
        } catch _failure: RuntimeError {
            return null
        }
    }

    #: Why this program cannot be written for Core ML, or null when it can.
    pub fn refusal(self) -> str? { return __prim__.coreml_program_refusal(self.handle) }

    #: The digest the compiled program is cached under.
    pub fn digest(self, half: bool = true) -> str {
        return __prim__.coreml_program_digest(self.handle, if half { 1 } else { 0 })
    }

    #: Compile in half precision (what the neural engine runs) or in full,
    #: returning the cached `.mlmodelc` directory.
    pub fn compile(self, half: bool = true) -> str {
        if self.freed { throw RuntimeError("this CoreMLProgram has already been freed") }
        return __prim__.coreml_program_compile(self.handle, if half { 1 } else { 0 })
    }

    #: Compile and load the program for `units` off the calling thread,
    #: returning at once. The program may be freed meanwhile; its memory goes
    #: when the compile is done with it.
    pub fn prepare(self, half: bool, units: int) -> Preparing {
        if self.freed { throw RuntimeError("this CoreMLProgram has already been freed") }
        return Preparing(__prim__.coreml_prepare(self.handle, if half { 1 } else { 0 }, units), units)
    }

    pub fn free(self) -> void {
        if self.freed { return }
        self.freed = true
        __prim__.coreml_program_free(self.handle)
    }
}

#: A compile and load running in the background (`CoreMLProgram.prepare`).
pub class Preparing {
    var job: int
    pub let units: int
    var settled: bool

    pub fn init(self, job: int, units: int) {
        self.job = job
        self.units = units
        self.settled = false
    }

    #: Whether the runner can be taken without waiting.
    pub fn ready(self) -> bool {
        if self.settled { return true }
        return __prim__.coreml_job_ready(self.job)
    }

    #: The loaded runner, the compiled directory and the seconds the compile
    #: and load took, waiting if they are not done; raises `RuntimeError`
    #: when they failed.
    pub fn take(self) -> tuple[CoreMLRunner, str, float] {
        if self.settled { throw RuntimeError("this compile has already been taken") }
        self.settled = true
        let found = __prim__.coreml_job_take(self.job)
        return (CoreMLRunner(found[0], self.units, opened: found[1]), found[0], found[2])
    }

    #: Give up on it; whatever it loads is closed when it finishes.
    pub fn drop(self) -> void {
        if self.settled { return }
        self.settled = true
        __prim__.coreml_job_drop(self.job)
    }
}

#: How many programs this process has compiled rather than found in the cache.
pub fn compile_count() -> int { return __prim__.coreml_compile_count() }

#: Trim the compiled-program cache to `JAITHON_COREML_CACHE_MB` (2048 by
#: default), least recently used first, returning how many entries went.
#: Every compile does this on its own; a hit marks its entry as used.
pub fn prune_cache() -> int { return __prim__.coreml_cache_prune() }

#: Where Core ML would put each operation of a compiled model: operation
#: counts on the CPU, GPU and neural engine, then their estimated costs.
pub fn placement(path: str, units: int) -> list[float] { return __prim__.coreml_devices(path, units) }

#: The share of a compiled model's estimated cost that lands on the neural
#: engine, or -1 when Core ML cannot say.
pub fn engine_share(path: str) -> float {
    try {
        let found = placement(path, NEURAL_ENGINE)
        let total = found[3] + found[4] + found[5]
        if total <= 0.0 { return if found[2] > 0.0 { 1.0 } else { 0.0 } }
        return found[5] / total
    } catch _failure: RuntimeError {
        return -1.0
    }
}

#: A compiled Core ML model held open, fed and read positionally.
pub class CoreMLRunner {
    let handle: int
    pub let units: int
    pub let input_shapes: list[list[int]]
    pub let output_shapes: list[list[int]]
    var freed: bool

    #: `opened` is a model handle already loaded from `path` (by
    #: `CoreMLProgram.prepare`), so the load is not paid again.
    pub fn init(self, path: str, units: int, opened: int = -1) {
        self.handle = if opened >= 0 { opened } else { __prim__.coreml_open(path, units) }
        self.units = units
        self.freed = false
        var ins: list[list[int]] = []
        for index in 0..__prim__.coreml_names(self.handle, 0).len() {
            ins.push(__prim__.coreml_shape(self.handle, 0, index))
        }
        self.input_shapes = ins
        var outs: list[list[int]] = []
        for index in 0..__prim__.coreml_names(self.handle, 1).len() {
            outs.push(__prim__.coreml_shape(self.handle, 1, index))
        }
        self.output_shapes = outs
    }

    #: Run once, waiting for the result. The inputs are read where they lie.
    pub fn run(self, inputs: list[Tensor]) -> list[Tensor] {
        let (handles, outputs, out_handles) = self.prepare(inputs)
        __prim__.coreml_run(self.handle, handles, self.input_shapes, out_handles, self.output_shapes)
        return outputs
    }

    #: Start a run and return at once, so GPU work queued before `wait`
    #: overlaps it. The outputs hold nothing until `wait(ticket)` returns, and
    #: the inputs must not be written in between.
    pub fn start(self, inputs: list[Tensor]) -> tuple[int, list[Tensor]] {
        let (handles, outputs, out_handles) = self.prepare(inputs)
        let ticket = __prim__.coreml_start(self.handle, handles, self.input_shapes, out_handles, self.output_shapes)
        return (ticket, outputs)
    }

    #: Wait for a run `start` began.
    pub fn wait(self, ticket: int) -> void { __prim__.coreml_wait(ticket) }

    #: Start a run off the calling thread and return its outputs at once.
    #: They are ordinary tensors whose reads, writes, frees and GPU uses wait
    #: for the run (`std.device`), so GPU work queued meanwhile overlaps it;
    #: the `Pending` handle reports when it is done and how it failed.
    pub fn submit(self, inputs: list[Tensor]) -> tuple[Pending, list[Tensor]] {
        let (ticket, outputs) = self.start(inputs)
        return (Pending(ticket), outputs)
    }

    fn prepare(self, inputs: list[Tensor]) -> tuple[list[int], list[Tensor], list[int]] {
        if self.freed { throw RuntimeError("this CoreMLRunner has already been closed") }
        if inputs.len() != self.input_shapes.len() {
            throw ValueError(f"the model takes {self.input_shapes.len()} inputs, got {inputs.len()}")
        }
        var handles: list[int] = []
        for (index, tensor) in inputs.enumerate() {
            if tensor.size != product(self.input_shapes[index]) {
                throw ValueError(f"input {index} is {tensor.shape}, the model takes {self.input_shapes[index]}")
            }
            handles.push(tensor.buffer().handle_of())
        }
        var outputs: list[Tensor] = []
        var out_handles: list[int] = []
        for shape in self.output_shapes {
            let made = Tensor(shape)
            outputs.push(made)
            out_handles.push(made.buffer().handle_of())
        }
        return (handles, outputs, out_handles)
    }

    pub fn close(self) -> void {
        if self.freed { return }
        self.freed = true
        __prim__.coreml_close(self.handle)
    }
}

fn product(shape: list[int]) -> int {
    var n = 1
    for d in shape { n *= d }
    return n
}

fn free_all(tensors: list[Tensor]) -> void {
    for tensor in tensors { tensor.free() }
}

#: Warm-up is by the clock: after a spell on the engine the GPU needs ~25 ms of work to ramp back up (1.27 ms a call to 0.59).
fn median_ms(call: fn() -> void) -> float {
    let warming = Instant.now()
    var warmed = 0
    while warmed < WARM_RUNS or (warming.elapsed().to_seconds() * 1000.0 < WARM_MS and warmed < 400) {
        call()
        warmed += 1
    }
    var times: list[float] = []
    for _run in 0..TIMED_RUNS {
        let clock = Instant.now()
        call()
        times.push(clock.elapsed().to_seconds() * 1000.0)
    }
    let ordered = sorted(times)
    return ordered[ordered.len() // 2]
}

#: Relative L2 distance between two sets of outputs, the measure the router
#: holds the neural engine to before it trusts a model there.
pub fn relative_error(got: list[Tensor], want: list[Tensor]) -> float {
    var diff = 0.0
    var norm = 0.0
    for (index, tensor) in want.enumerate() {
        let a = got[index].download()
        let b = tensor.download()
        if a.len() != b.len() { return 1.0e30 }
        for i in 0..b.len() {
            let d = a[i] - b[i]
            diff += d * d
            norm += b[i] * b[i]
        }
    }
    if norm <= 0.0 { return if diff <= 1.0e-12 { 0.0 } else { 1.0e30 } }
    return (diff / norm) ** 0.5
}

fn median(values: list[float]) -> float {
    let ordered = sorted(values)
    return ordered[ordered.len() // 2]
}

#: Calls each device serves, timed, before an undecided "auto" router picks.
pub let SAMPLES = 5

let WARM_RUNS = 2
let TIMED_RUNS = 7
let WARM_MS = 40.0
#: How long a router on the engine or the CPU waits between looks at whether
#: the GPU has become the faster again.
pub let RECHECK_SECONDS = 2.0
#: How many single timed GPU calls a recheck keeps, judging the GPU by the
#: fastest: a GPU back from a spell idle runs its first calls slow.
pub let RECHECK_SAMPLES = 3
#: Calls left on the GPU before a router measures: a model run once or twice
#: should not pay for a Core ML compile.
pub let WARM_CALLS = 2
#: How far the half-precision answer may stray, as a relative L2 distance.
pub let TOLERANCE = 0.02
#: How far the full-precision program may stray. It is the same arithmetic as
#: the GPU's in another order, so anything past this is an export fault and
#: the model stays on the GPU.
pub let CPU_TOLERANCE = 1.0e-3
#: The neural engine must beat the GPU by this factor to be chosen.
pub let MUST_BEAT = sched.MUST_BEAT
#: How many decisions `routes.tsv` keeps; the oldest written go first.
pub let MAX_ROUTES = sched.MAX_TIMINGS
#: Below this many milliseconds on the GPU, the CPU is measured too.
let CPU_PROBE_MS = 1.0
#: How often a router re-times the GPU to notice it has become busy.
pub let CHECK_EVERY = 32
#: A GPU call this many times slower than measured counts as a busy GPU.
pub let BUSY_RATIO = 1.5

#: The device a call that names none gets, from `JAITHON_INFER_DEVICE`, else
#: `fallback`.
pub fn default_device(fallback: str = "gpu") -> str {
    let named = env("JAITHON_INFER_DEVICE")
    if named is not null and DEVICES.contains(named) { return named }
    return fallback
}

#: Whether `JAITHON_INFER_STRICT=1` asks every "auto" call for the GPU's own
#: full-precision answer, as a call passing `strict: true` does.
pub fn strict_default() -> bool {
    let named = env("JAITHON_INFER_STRICT")
    return named is not null and named == "1"
}

#: Decides, per model and shape, whether an inference runs on the GPU, the
#: neural engine or the CPU, and runs it there.
#:
#: "auto" leaves the first `WARM_CALLS` calls on the GPU, then compiles the
#: Core ML program, checks both of its answers against the GPU's, times all
#: three and keeps the fastest; a rival has to win by `MUST_BEAT`. The timings
#: are kept on disk by digest, so a later process decides without measuring.
#: Every `CHECK_EVERY` calls the GPU is timed again: on the GPU, a call slowed
#: past `BUSY_RATIO` -- other work queued on it, here or in another process --
#: sends the calls to the engine until it recovers; off it, at most every
#: `RECHECK_SECONDS`, a warmed-up GPU that has become the faster again takes
#: them back. A program Core ML cannot express, or that will not compile,
#: stays on the GPU. Once decided, the program's own
#: copy of the weights is released and only the compiled models are kept.
pub class InferenceRouter {
    pub let program: CoreMLProgram
    let kind: str
    var released: bool
    var paths: dict[str, str]
    var runners: dict[str, CoreMLRunner]
    var key: str
    pub var gpu_ms: float
    pub var ane_ms: float
    pub var cpu_ms: float
    pub var error: float
    pub var choice: str
    pub var failed: str?
    var calls: int
    var since_check: int
    pub var busy: bool
    var last_check: Instant
    var rechecks: int
    var slow_checks: int
    var live_ms: float
    var recent_gpu: list[float]
    var pending: Pending?
    let warm: int
    let structure: str
    var preparing: list[Preparing]
    #: One GPU call timed with a wait, in milliseconds, or -1 until taken.
    pub var probe_ms: float
    var sampled: list[float]
    #: What the compile and load took, in milliseconds, once one has landed.
    pub var prepare_ms: float
    #: How many more calls the owner expects before the weights change, or
    #: -1 to let the calls seen so far stand for it.
    pub var expected_calls: int

    #: `kind` names the GPU path being compared, so cached timings for one
    #: are never read as another's. `warm` is how many "auto" calls stay on
    #: the GPU before measuring, for a caller that has already counted some.
    #: `structure` names the model's architecture, shapes and precision
    #: without its weights: timings are kept under it, so new weights reuse
    #: them, and without it they are kept under the compiled program's digest.
    pub fn init(self, program: CoreMLProgram, kind: str, warm: int = WARM_CALLS, structure: str = "") {
        self.warm = warm
        self.structure = structure
        self.preparing = []
        self.probe_ms = -1.0
        self.sampled = []
        self.prepare_ms = -1.0
        self.expected_calls = -1
        self.program = program
        self.kind = kind
        self.released = false
        self.paths = {}
        self.runners = {}
        self.key = ""
        self.gpu_ms = -1.0
        self.ane_ms = -1.0
        self.cpu_ms = -1.0
        self.error = -1.0
        self.choice = ""
        self.failed = program.refusal()
        self.calls = 0
        self.since_check = 0
        self.busy = false
        self.last_check = Instant.now()
        self.rechecks = 0
        self.slow_checks = 0
        self.live_ms = -1.0
        self.recent_gpu = []
        self.pending = null
    }

    #: Why "auto" stays on the GPU for this model, or null.
    pub fn refusal(self) -> str? { return self.failed }

    #: Where the next "auto" call goes: "gpu" until a decision is made.
    pub fn route(self) -> str {
        if self.failed is not null or self.choice == "" { return "gpu" }
        if self.busy and self.choice == "gpu" { return self.fallback() }
        return self.choice
    }

    fn fallback(self) -> str {
        if self.cpu_ms > 0.0 and (self.ane_ms < 0.0 or self.cpu_ms < self.ane_ms) { return "cpu" }
        return "ane"
    }

    fn rival_ms(self) -> float {
        return if self.fallback() == "cpu" { self.cpu_ms } else { self.ane_ms }
    }

    fn chosen_ms(self) -> float {
        if self.choice == "ane" { return self.ane_ms }
        if self.choice == "cpu" { return self.cpu_ms }
        return self.gpu_ms
    }

    #: Settle the choice from given timings instead of measuring, as a test or
    #: a caller with its own numbers would.
    pub fn assume(self, gpu_ms: float, ane_ms: float, cpu_ms: float = -1.0) -> void {
        self.gpu_ms = gpu_ms
        self.ane_ms = ane_ms
        self.cpu_ms = cpu_ms
        self.choice = self.pick()
        self.busy = false
        self.since_check = 0
        self.rechecks = 0
        self.slow_checks = 0
        self.live_ms = -1.0
    }

    fn pick(self) -> str { return sched.model_device(self.gpu_ms, self.ane_ms, self.cpu_ms) }

    fn path_for(self, device: str) -> str {
        let held = self.paths.get(device, null)
        if held is not null { return held }
        if self.released { throw RuntimeError("the program behind this router has been released") }
        let why = self.program.refusal()
        if why is not null { throw RuntimeError(f"this model cannot be run by Core ML: {why}") }
        let made = self.program.compile(device == "ane")
        self.paths[device] = made
        return made
    }

    fn runner(self, device: str) -> CoreMLRunner {
        if self.preparing.len() > 0 { self.collect_prepared(true) }
        let held = self.runners.get(device, null)
        if held is not null { return held }
        let units = if device == "ane" { NEURAL_ENGINE } else { CPU_ONLY }
        var made: CoreMLRunner? = null
        try {
            made = CoreMLRunner(self.path_for(device), units)
        } catch failure: RuntimeError {
            if self.released or not self.paths.contains(device) { throw failure }
            self.paths.remove(device)
            made = CoreMLRunner(self.path_for(device), units)
        }
        let opened = made
        if opened is null { throw RuntimeError("the compiled program could not be opened") }
        self.runners[device] = opened
        return opened
    }

    fn release(self) -> void {
        if self.released or self.preparing.len() > 0 { return }
        if not self.paths.contains("ane") or not self.paths.contains("cpu") { return }
        self.released = true
        self.program.free()
    }

    #: Run `inputs` on `device`. `gpu_run` is the GPU path for the same model;
    #: it is what "gpu" runs and what "auto" falls back to.
    pub fn run(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor], device: str) -> list[Tensor] {
        if device == "gpu" { return gpu_run(inputs) }
        if device == "ane" or device == "cpu" { return self.runner(device).run(inputs) }
        if device != "auto" { throw ValueError(f"device must be one of {DEVICES}, got {device}") }
        if self.failed is not null { return gpu_run(inputs) }
        self.calls += 1
        if self.choice == "" {
            if self.calls <= self.warm { return gpu_run(inputs) }
            return self.advance(inputs, gpu_run)
        }
        return self.dispatch(inputs, gpu_run)
    }

    #: Decide now, waiting for any background compile and timing each device
    #: in a burst, as a test or a benchmark that wants the answer would.
    pub fn settle(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor]) -> void {
        if self.failed is not null or self.choice != "" { return }
        self.collect_prepared(true)
        if self.failed is not null { return }
        self.decide(inputs, gpu_run)
        if self.failed is null { self.release() }
    }

    fn timing_key(self) -> str {
        if self.structure.len() > 0 { return f"{self.kind}:{__prim__.jaic_build_id()}:{self.structure}" }
        return self.key
    }

    #: One undecided "auto" call, never waiting on a compile: the GPU serves
    #: calls until the background compile pays for itself and lands, then a
    #: few calls check the engine's answer and time each device in turn.
    fn advance(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor]) -> list[Tensor] {
        if self.preparing.len() == 0 and self.runners.len() == 0 {
            let known = if self.structure.len() > 0 { sched.measured(self.timing_key()) } else { null }
            if known is not null and known.choice == "gpu" {
                self.adopt(known)
                return gpu_run(inputs)
            }
            if self.probe_ms < 0.0 and known is null {
                let clock = Instant.now()
                let outputs = gpu_run(inputs)
                gpu.synchronize()
                self.probe_ms = clock.elapsed().to_seconds() * 1000.0
                return outputs
            }
            let expected = float(max(self.calls, self.expected_calls))
            if not sched.export_pays(known, self.probe_ms, expected) { return gpu_run(inputs) }
            self.start_preparing(known)
            return gpu_run(inputs)
        }
        if self.preparing.len() > 0 {
            for job in self.preparing {
                if not job.ready() { return gpu_run(inputs) }
            }
            self.collect_prepared(false)
            if self.failed is not null { return gpu_run(inputs) }
            let known = sched.measured(self.timing_key())
            if known is not null and (self.runners.contains(known.choice) or known.choice == "gpu") {
                self.adopt(known)
                self.release()
                return self.dispatch(inputs, gpu_run)
            }
        }
        return self.sample(inputs, gpu_run)
    }

    fn start_preparing(self, known: Timings?) -> void {
        let why = self.program.refusal()
        if why is not null {
            self.failed = why
            return
        }
        try {
            if known is null or known.choice == "ane" { self.preparing.push(self.program.prepare(true, NEURAL_ENGINE)) }
            if known is null or known.choice == "cpu" { self.preparing.push(self.program.prepare(false, CPU_ONLY)) }
        } catch failure: RuntimeError {
            self.failed = failure.message
        }
    }

    fn collect_prepared(self, wait: bool) -> void {
        let jobs = self.preparing
        self.preparing = []
        for job in jobs {
            if self.failed is not null {
                job.drop()
                continue
            }
            if not wait and not job.ready() {
                self.preparing.push(job)
                continue
            }
            try {
                let (runner, path, seconds) = job.take()
                let device = if job.units == CPU_ONLY { "cpu" } else { "ane" }
                self.runners[device] = runner
                self.paths[device] = path
                self.prepare_ms = max(self.prepare_ms, seconds * 1000.0)
                if device == "ane" and self.key.len() == 0 {
                    let name = path.split("/")[path.split("/").len() - 1]
                    self.key = f"{self.kind}:{__prim__.jaic_build_id()}:{name.replace('.mlmodelc', '')}"
                }
            } catch failure: RuntimeError {
                self.failed = failure.message
            }
        }
    }

    fn adopt(self, known: Timings) -> void {
        self.gpu_ms = known.gpu_ms
        self.ane_ms = known.ane_ms
        self.cpu_ms = known.cpu_ms
        self.choice = known.choice
    }

    #: Serve this call on the next device to be timed: the first checks the
    #: half- and full-precision answers against the GPU's, then each device
    #: takes `SAMPLES` calls in turn, timed as they run, and the medians
    #: decide.
    fn sample(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor]) -> list[Tensor] {
        if self.error < 0.0 {
            let reference = gpu_run(inputs)
            gpu.synchronize()
            let exact = self.runners.get("cpu", null)
            if exact is not null {
                let full = exact.run(inputs)
                let full_error = relative_error(full, reference)
                free_all(full)
                if full_error > CPU_TOLERANCE {
                    self.failed = f"the exported program disagrees with the GPU by {full_error:.1e}"
                    return reference
                }
            }
            let fast = self.runners.get("ane", null)
            if fast is null {
                self.error = 0.0
                return reference
            }
            let answer = fast.run(inputs)
            self.error = relative_error(answer, reference)
            free_all(answer)
            return reference
        }
        var devices = ["gpu"]
        if self.error <= TOLERANCE and self.runners.contains("ane") { devices.push("ane") }
        if self.runners.contains("cpu") { devices.push("cpu") }
        let index = self.sampled.len()
        let device = devices[index % devices.len()]
        let clock = Instant.now()
        var outputs: list[Tensor] = []
        if device == "gpu" {
            outputs = gpu_run(inputs)
            gpu.synchronize()
        } else {
            outputs = self.runner(device).run(inputs)
        }
        self.sampled.push(clock.elapsed().to_seconds() * 1000.0)
        if self.sampled.len() >= SAMPLES * devices.len() {
            var times: dict[str, list[float]] = {}
            for (at, took) in self.sampled.enumerate() {
                let which = devices[at % devices.len()]
                var row = times.get(which, [])
                row.push(took)
                times[which] = row
            }
            self.gpu_ms = median(times["gpu"])
            self.ane_ms = if times.contains("ane") { median(times["ane"]) } else { -1.0 }
            self.cpu_ms = if times.contains("cpu") { median(times["cpu"]) } else { -1.0 }
            self.choice = self.pick()
            self.sampled = []
            self.store()
            self.release()
        }
        return outputs
    }

    #: `run`, returning as soon as the work is queued: the GPU path is queued
    #: as it always is, and the engine and the CPU run the Core ML program off
    #: this thread (`CoreMLRunner.submit`). Reading an output waits for it, so
    #: a caller that reads results sees what `run` gives, and one that queues
    #: GPU work first gets both devices at once. "auto" decides as `run` does,
    #: counting the work already queued on each device; a background failure
    #: surfaces when the output is read and sends later "auto" calls to the
    #: GPU.
    pub fn submit(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor], device: str) -> list[Tensor] {
        if device == "gpu" { return gpu_run(inputs) }
        if device == "ane" or device == "cpu" { return self.start_on(device, inputs) }
        if device != "auto" { throw ValueError(f"device must be one of {DEVICES}, got {device}") }
        self.collect()
        if self.failed is not null or self.choice == "" or self.busy { return self.run(inputs, gpu_run, device) }
        let target = self.live_route()
        if target == "gpu" { return gpu_run(inputs) }
        try {
            return self.start_on(target, inputs)
        } catch failure: RuntimeError {
            self.failed = failure.message
            return gpu_run(inputs)
        }
    }

    #: Run each of `calls` (one input list per call) and return their outputs
    #: in order, all queued before any is waited for. "auto" splits them
    #: between the GPU and the engine by measured time per call
    #: (`std.device.split`), so both finish together; the engine's share is
    #: started first so it runs while the GPU's is encoded.
    pub fn run_many(
        self,
        calls: list[list[Tensor]],
        gpu_run: fn(list[Tensor]) -> list[Tensor],
        device: str = "auto"
    ) -> list[list[Tensor]] {
        if calls.len() == 0 { return [] }
        if device != "auto" { return [self.submit(call, gpu_run, device) for call in calls] }
        var results: list[list[Tensor]] = [self.submit(calls[0], gpu_run, "auto")]
        if calls.len() == 1 { return results }
        self.collect()
        let both = self.failed is null and self.choice != "" and not self.busy and self.gpu_ms > 0.0 and
            self.ane_ms > 0.0 and (self.error < 0.0 or self.error <= TOLERANCE)
        if not both {
            for index in 1..calls.len() { results.push(self.submit(calls[index], gpu_run, "auto")) }
            return results
        }
        let rest = calls.len() - 1
        let on_engine = sched.split(rest, self.ane_ms, self.gpu_ms)
        for index in 0..on_engine {
            try {
                results.push(self.start_on("ane", calls[1 + index]))
            } catch failure: RuntimeError {
                self.failed = failure.message
                results.push(gpu_run(calls[1 + index]))
            }
        }
        for index in on_engine..rest { results.push(gpu_run(calls[1 + index])) }
        return results
    }

    fn start_on(self, device: str, inputs: list[Tensor]) -> list[Tensor] {
        let (pending, outputs) = self.runner(device).submit(inputs)
        let previous = self.pending
        self.pending = pending
        if previous is not null {
            if previous.ready() {
                self.settle_pending(previous)
            } else {
                previous.drop()
            }
        }
        return outputs
    }

    #: Look at the last background run without waiting: a finished one that
    #: failed marks the router failed, so "auto" goes back to the GPU.
    fn collect(self) -> void {
        let held = self.pending
        if held is null { return }
        if not held.ready() { return }
        self.pending = null
        self.settle_pending(held)
    }

    fn settle_pending(self, held: Pending) -> void {
        try {
            held.wait()
        } catch failure: RuntimeError {
            self.failed = failure.message
        }
    }

    fn timed_gpu(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor]) -> tuple[list[Tensor], float] {
        let clock = Instant.now()
        let outputs = gpu_run(inputs)
        gpu.synchronize()
        return (outputs, clock.elapsed().to_seconds() * 1000.0)
    }

    fn dispatch(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor]) -> list[Tensor] {
        self.since_check += 1
        let checking = self.since_check >= CHECK_EVERY and self.gpu_ms > 0.0
        if checking { self.since_check = 0 }
        if self.choice == "gpu" and not self.busy {
            let rival = self.rival_ms()
            if rival <= 0.0 or not checking { return gpu_run(inputs) }
            let (outputs, took) = self.timed_gpu(inputs, gpu_run)
            self.slow_checks = if took > self.gpu_ms * BUSY_RATIO and took > rival { self.slow_checks + 1 } else { 0 }
            if self.slow_checks < 2 { return outputs }
            self.slow_checks = 0
            self.busy = true
            self.rechecks = 0
            self.live_ms = -1.0
            return outputs
        }
        let device = if self.busy { self.fallback() } else { self.choice }
        if checking and (self.rechecks == 0 or self.last_check.elapsed().to_seconds() >= RECHECK_SECONDS) {
            self.rechecks += 1
            self.last_check = Instant.now()
            let (outputs, sampled) = self.timed_gpu(inputs, gpu_run)
            self.recent_gpu.push(sampled)
            if self.recent_gpu.len() > RECHECK_SAMPLES { self.recent_gpu = self.recent_gpu[1:self.recent_gpu.len()] }
            let took = min(self.recent_gpu)
            let here = if self.live_ms > 0.0 { self.live_ms } elif self.busy { self.rival_ms() } else { self.chosen_ms() }
            if self.busy {
                if took <= self.gpu_ms * BUSY_RATIO * 0.8 or took < here * MUST_BEAT {
                    self.busy = false
                    self.live_ms = -1.0
                }
            } elif took < here * MUST_BEAT {
                self.gpu_ms = took
                self.choice = "gpu"
                self.live_ms = -1.0
                self.store()
            }
            return outputs
        }
        return self.runner_or_gpu(device, inputs, gpu_run)
    }

    #: The device a submitted call takes once each device's queued work is
    #: counted (`std.device.model_device`): the decided one while nothing is
    #: queued, the other when the decided device's queue would finish later.
    fn live_route(self) -> str {
        let usable_ane = if self.ane_ms > 0.0 and (self.error < 0.0 or self.error <= TOLERANCE) { self.ane_ms } else { -1.0 }
        return sched.model_device(self.gpu_ms, usable_ane, self.cpu_ms, queued: true)
    }

    fn runner_or_gpu(self, device: str, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor]) -> list[Tensor] {
        if device == "gpu" { return gpu_run(inputs) }
        try {
            let clock = Instant.now()
            let outputs = self.runner(device).run(inputs)
            let took = clock.elapsed().to_seconds() * 1000.0
            self.live_ms = if self.live_ms < 0.0 { took } else { self.live_ms * 0.8 + took * 0.2 }
            return outputs
        } catch failure: RuntimeError {
            self.failed = failure.message
            return gpu_run(inputs)
        }
    }

    fn store(self) -> void {
        let key = self.timing_key()
        if key.len() == 0 { return }
        sched.record(key, self.gpu_ms, self.ane_ms, self.cpu_ms, self.choice, self.prepare_ms)
    }

    fn decide(self, inputs: list[Tensor], gpu_run: fn(list[Tensor]) -> list[Tensor]) -> void {
        if self.key.len() == 0 and self.structure.len() == 0 {
            try {
                self.key = f"{self.kind}:{__prim__.jaic_build_id()}:{self.program.digest(true)}"
            } catch failure: RuntimeError {
                self.failed = failure.message
                return
            }
        }
        let known = sched.measured(self.timing_key())
        if known is not null {
            self.gpu_ms = known.gpu_ms
            self.ane_ms = known.ane_ms
            self.cpu_ms = known.cpu_ms
            self.choice = known.choice
            return
        }
        var engine: CoreMLRunner? = null
        var cpu: CoreMLRunner? = null
        try {
            engine = self.runner("ane")
            cpu = self.runner("cpu")
        } catch failure: RuntimeError {
            self.failed = failure.message
            return
        }
        let fast = engine
        let exact = cpu
        if fast is null or exact is null { return }
        self.gpu_ms = median_ms(fn() {
            let outs = gpu_run(inputs)
            gpu.synchronize()
            free_all(outs)
        })
        let reference = gpu_run(inputs)
        gpu.synchronize()
        let full = exact.run(inputs)
        let full_error = relative_error(full, reference)
        free_all(full)
        if full_error > CPU_TOLERANCE {
            free_all(reference)
            self.failed = f"the exported program disagrees with the GPU by {full_error:.1e}"
            return
        }
        let answer = fast.run(inputs)
        self.error = relative_error(answer, reference)
        free_all(answer)
        free_all(reference)
        if self.error <= TOLERANCE {
            self.ane_ms = median_ms(fn() { free_all(fast.run(inputs)) })
        }
        if self.gpu_ms < CPU_PROBE_MS {
            self.cpu_ms = median_ms(fn() { free_all(exact.run(inputs)) })
        }
        self.choice = self.pick()
        self.store()
    }

    pub fn free(self) -> void {
        let waiting = self.pending
        if waiting is not null { waiting.drop() }
        self.pending = null
        for job in self.preparing { job.drop() }
        self.preparing = []
        for (_device, held) in self.runners.items() { held.close() }
        self.runners = {}
        if not self.released { self.program.free() }
        self.released = true
    }
}
