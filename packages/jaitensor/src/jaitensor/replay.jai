#: A dense training step as a recorded run of kernels, replayed per batch.
#:
#: The compiled step hands its whole step to MPSGraph, and on a small model
#: most of that step is the platform encoding it: about 111 of 131 us on
#: [784-128-64-10] at a batch of 64, roughly 8 us a call plus 3 us for every
#: matrix product, whatever the device then does with them. Binding fewer
#: tensors or encoding several steps at once only trims the fixed part.
#:
#: Here the step is jaitensor's own kernels -- the tiled products the eager
#: path runs, then the loss, the bias gradients and the update -- dispatched
#: once into a recording. Each batch replays that recording in one native call
#: that rebinds the batch's buffers, so encoding a step is a few dozen
#: `setBuffer`s rather than the framework's walk over its graph. Kernels that
#: only read what the one before them read are recorded as free to overlap,
#: and the replay encodes them concurrently with a barrier only where one
#: waits for another: on the step above that took the device time from about
#: 105 us to 79.
#:
#: Measured 2026-11-27 under the GPU lock on [784-128-64-10] at a batch of
#: 64, us a step, graph against replayed: SGD 121-128 against 79-81,
#: momentum 165-170 against 79, Adam 219 against 81-85. Encoding went from
#: 105-190 us to 11-12, and the step is now bound by the device.
#:
#: Only dense stacks are recorded: `Flatten`, then `Dense` layers whose
#: activation the product's epilogue applies (linear, ReLU, sigmoid, tanh;
#: softmax as linear on the last), trained by sparse cross-entropy with SGD,
#: momentum or Adam. Anything else, or mixed precision, keeps the graph.
#: `JAITENSOR_REPLAY_STEP=0` keeps every model on the graph.
import std.gpu as gpu
from std.gpu import Buffer, Kernel
from std.os import env
from std.time import Instant
from .gemm import Plan, candidates, default_plan, dispatch_plan, plan_for
import .gemm.half as half
from .layers import Activation, Dense, Flatten, Layer
from .optimizers import moment_buffers, set_steps_taken, steps_taken
from .tensor import Tensor

let SOURCE = """#include <metal_stdlib>
using namespace metal;

kernel void replay_cross_entropy(device const float* logits [[buffer(0)]],
                                 device const float* labels [[buffer(1)]],
                                 device float* delta [[buffer(2)]],
                                 device float* loss [[buffer(3)]],
                                 constant uint& rows [[buffer(4)]],
                                 constant uint& classes [[buffer(5)]],
                                 uint lane [[thread_position_in_threadgroup]],
                                 uint width [[threads_per_threadgroup]]) {
    threadgroup float shared[256];
    float total = 0.0f;
    const float scale = 1.0f / float(rows);
    for (uint r = lane; r < rows; r += width) {
        device const float* row = logits + r * classes;
        device float* out = delta + r * classes;
        float top = row[0];
        for (uint c = 1; c < classes; c++) top = max(top, row[c]);
        float sum = 0.0f;
        for (uint c = 0; c < classes; c++) sum += exp(row[c] - top);
        const uint label = uint(labels[r]);
        const float spread = log(sum);
        for (uint c = 0; c < classes; c++) {
            const float p = exp(row[c] - top) / sum;
            out[c] = (p - (c == label ? 1.0f : 0.0f)) * scale;
        }
        total += spread - (row[label] - top);
    }
    shared[lane] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_width = width / 2; half_width > 0; half_width /= 2) {
        if (lane < half_width) shared[lane] += shared[lane + half_width];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) loss[0] = shared[0] * scale;
}

kernel void replay_column_sum(device const float* delta [[buffer(0)]],
                              device float* sums [[buffer(1)]],
                              constant uint& rows [[buffer(2)]],
                              constant uint& columns [[buffer(3)]],
                              uint id [[thread_position_in_grid]]) {
    if (id >= columns) return;
    float total = 0.0f;
    for (uint r = 0; r < rows; r++) total += delta[r * columns + id];
    sums[id] = total;
}

kernel void replay_activation_backward(device float* delta [[buffer(0)]],
                                       device const float* activated [[buffer(1)]],
                                       constant uint& count [[buffer(2)]],
                                       constant uint& code [[buffer(3)]],
                                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    const float a = activated[id];
    float slope = 1.0f;
    if (code == 1u) slope = a > 0.0f ? 1.0f : 0.0f;
    if (code == 2u) slope = a * (1.0f - a);
    if (code == 3u) slope = 1.0f - a * a;
    delta[id] *= slope;
}

kernel void replay_count(device float* count [[buffer(0)]],
                         uint id [[thread_position_in_grid]]) {
    if (id == 0) count[0] += 1.0f;
}

kernel void replay_sgd(device float* value [[buffer(0)]],
                       device const float* gradient [[buffer(1)]],
                       device const float* settings [[buffer(2)]],
                       constant uint& count [[buffer(3)]],
                       uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    value[id] -= settings[0] * gradient[id];
}

kernel void replay_momentum(device float* value [[buffer(0)]],
                            device const float* gradient [[buffer(1)]],
                            device float* velocity [[buffer(2)]],
                            device const float* settings [[buffer(3)]],
                            constant uint& count [[buffer(4)]],
                            constant uint& nesterov [[buffer(5)]],
                            uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    const float g = gradient[id];
    const float v = settings[1] * velocity[id] + g;
    velocity[id] = v;
    const float update = nesterov != 0u ? settings[1] * v + g : v;
    value[id] -= settings[0] * update;
}

kernel void replay_adam(device float* value [[buffer(0)]],
                        device const float* gradient [[buffer(1)]],
                        device float* first_moment [[buffer(2)]],
                        device float* second_moment [[buffer(3)]],
                        device const float* settings [[buffer(4)]],
                        device const float* steps [[buffer(5)]],
                        constant uint& count [[buffer(6)]],
                        uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    const float rate = settings[0];
    const float b1 = settings[2];
    const float b2 = settings[3];
    const float eps = settings[4];
    const float g = gradient[id];
    const float first = b1 * first_moment[id] + (1.0f - b1) * g;
    const float second = b2 * second_moment[id] + (1.0f - b2) * g * g;
    first_moment[id] = first;
    second_moment[id] = second;
    const float t = steps[0];
    const float corrected_first = first / (1.0f - pow(b1, t));
    const float corrected_second = second / (1.0f - pow(b2, t));
    value[id] -= rate * corrected_first / (sqrt(corrected_second) + eps);
}
"""

let REDUCE_WIDTH = 256

var _wanted = -1

fn policy() -> int {
    if _wanted < 0 {
        let text = env("JAITENSOR_REPLAY_STEP") ?? "1"
        _wanted = if text == "0" { 0 } elif text == "2" { 2 } else { 1 }
    }
    return _wanted
}

#: Whether replayed steps are on, and whether their size limits are ignored.
pub fn replay_policy() -> int { return policy() }

#: Turn the replayed step on or off from inside the process; returns whether
#: it was on. `JAITENSOR_REPLAY_STEP` is read once and kept otherwise.
pub fn set_replay_step(on: bool) -> bool {
    let was = policy() != 0
    _wanted = if on { 1 } else { 0 }
    return was
}

#: The most work a step may carry and still be replayed, in multiply-adds of
#: one forward pass (batch times the sum of each layer's inputs times
#: outputs), by optimiser.
#:
#: Past it the device time of the products decides the step, and MPSGraph's
#: are faster than these kernels. Measured 2026-11-27 under the GPU lock,
#: [784-h1-h2-10], graph against replayed, us a step, at a load of 12:
#:
#:   SGD   128x64 b128 (13M)   157 against 110    512x512 b64 (42M)    161 against 155
#:         128x64 b256 (27M)   160 against 167    512x512 b128 (85M)   175 against 240
#:         128x64 b512 (55M)   161 against 276    512x512 b256 (171M)  168 against 387
#:   Adam  128x64 b256 (27M)   268 against 168    512x512 b128 (85M)   313 against 253
#:         256x128 b256 (60M)  297 against 247    512x512 b256 (171M)  291 against 394
#:
#: and around the limits at a load of 9-11, the better of two passes:
#:
#:   SGD       128x64 b192 (20M)   116 against 137    256x128 b96 (22M)    121 against 127
#:   momentum  128x64 b192 (20M)   162 against 136    128x64 b256 (27M)    153 against 156
#:             256x128 b128 (30M)  154 against 144    256x128 b192 (45M)   162 against 193
#:   Adam      512x512 b96 (64M)   215 against 210    512x512 b128 (85M)   220 against 240
#:
#: The graph's side is host time, which a quieter machine shortens, so the
#: limits sit at or below the crossings. `JAITENSOR_REPLAY_STEP=2` replays
#: any size.
pub let REPLAY_MAX_WORK_SGD = 16 * 1000 * 1000
pub let REPLAY_MAX_WORK_MOMENTUM = 28 * 1000 * 1000
pub let REPLAY_MAX_WORK_ADAM = 56 * 1000 * 1000

var _refusal: str? = null

#: Why the last `replay_step` returned null, or null when it did not.
pub fn replay_refusal() -> str? { return _refusal }

fn kernel(entry: str) -> Kernel { return Kernel.compile(SOURCE, entry) }

fn epilogue_for(activation: Activation, last: bool) -> int {
    if activation == Activation.Linear { return 1 }
    if activation == Activation.Softmax and last { return 1 }
    if activation == Activation.Relu { return 2 }
    if activation == Activation.Sigmoid { return 3 }
    if activation == Activation.Tanh { return 4 }
    return -1
}

var _timed: dict[str, Plan] = {}

let TIMING_REPEATS = 16

#: The fastest plan on jaitensor's own kernels, timed here.
#:
#: The planner only tunes a shape once it has paid for the pass, and never one
#: under four million multiply-adds, so a recording took its static plans:
#: 64x784x128 ran on two K splits over sixteen threadgroups and was half the
#: step's device time. A recording runs each product for the rest of the fit,
#: which always pays, so every kernel candidate is timed, the better of two
#: passes, once per shape and process. The graph is never a candidate: a
#: recording cannot hold one.
fn kernel_plan(
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool
) -> Plan? {
    let key = f"{rows}x{inner}x{columns}:{trans_a}:{trans_b}"
    let known = _timed.get(key, null)
    if known is not null { return known }
    var tried: list[Plan] = []
    let chosen = plan_for(a, b, output, bias, rows, inner, columns, trans_a, trans_b)
    if chosen.config >= 0 { tried.push(chosen) }
    let fallback = default_plan(rows, inner, columns, trans_a, trans_b)
    if fallback.config >= 0 { tried.push(fallback) }
    for plan in candidates(rows, inner, columns, trans_a, trans_b) {
        if plan.config >= 0 { tried.push(plan) }
    }
    if tried.len() == 0 { return null }
    var most = 1
    for plan in tried { most = max(most, rows * columns * plan.splits) }
    let partials = Buffer(most)
    var best: Plan? = null
    var best_time = 0
    var seen: list[str] = []
    for plan in tried {
        let name = plan.to_str()
        if seen.contains(name) { continue }
        seen.push(name)
        for _warm in 0..2 {
            dispatch_plan(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, partials: partials)
        }
        gpu.synchronize()
        var took = 0
        for pass in 0..2 {
            let started = Instant.now()
            for _repeat in 0..TIMING_REPEATS {
                dispatch_plan(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, partials: partials)
            }
            gpu.synchronize()
            let spent = started.elapsed().to_nanos()
            if pass == 0 or spent < took { took = spent }
        }
        if best is null or took < best_time {
            best = plan
            best_time = took
        }
    }
    partials.free()
    if best is not null { _timed[key] = best }
    return best
}

class Product {
    let plan: Plan
    let a: Buffer
    let b: Buffer
    let output: Buffer
    let bias: Buffer
    let rows: int
    let inner: int
    let columns: int
    let trans_a: bool
    let trans_b: bool
    let epilogue: int

    fn init(
        self,
        plan: Plan,
        a: Buffer,
        b: Buffer,
        output: Buffer,
        bias: Buffer,
        rows: int,
        inner: int,
        columns: int,
        trans_a: bool,
        trans_b: bool,
        epilogue: int
    ) {
        self.plan = plan
        self.a = a
        self.b = b
        self.output = output
        self.bias = bias
        self.rows = rows
        self.inner = inner
        self.columns = columns
        self.trans_a = trans_a
        self.trans_b = trans_b
        self.epilogue = epilogue
    }

    pub fn partial_count(self) -> int {
        if self.plan.splits <= 1 { return 0 }
        return self.rows * self.columns * self.plan.splits
    }

    pub fn dispatch(self, partials: Buffer) -> void {
        dispatch_plan(
            self.plan,
            self.a,
            self.b,
            self.output,
            self.bias,
            self.rows,
            self.inner,
            self.columns,
            self.trans_a,
            self.trans_b,
            self.epilogue,
            partials: partials
        )
    }
}

#: A training step recorded once and replayed per batch, with the surface
#: `CompiledStep` gives its callers.
#:
#: Parameters and the optimizer's state are updated in place: a replay runs
#: in order on one queue, so there is no second copy to ping-pong and nothing
#: for `settle` to move but Adam's step count.
pub class ReplayedStep {
    let program: int
    pub let params: list[Tensor]
    let slots: list[int]
    let owned: list[Buffer]
    let steps: Buffer?
    let shares_count: bool
    pub let batch_size: int
    pub let classes: int
    let feature_count: int
    var freed: bool

    pub fn init(
        self,
        program: int,
        params: list[Tensor],
        slots: list[int],
        owned: list[Buffer],
        steps: Buffer?,
        shares_count: bool,
        batch_size: int,
        classes: int,
        feature_count: int
    ) {
        self.program = program
        self.params = params
        self.slots = slots
        self.owned = owned
        self.steps = steps
        self.shares_count = shares_count
        self.batch_size = batch_size
        self.classes = classes
        self.feature_count = feature_count
        self.freed = false
    }

    #: How many kernels one step replays.
    pub fn length(self) -> int { return __prim__.gpu_program_length(self.program) }

    #: One step on `features` and `labels`, writing the batch's logits to
    #: `scores` and its mean loss to `into`, all left on the device.
    pub fn step_into(self, features: Tensor, labels: Tensor, scores: Tensor, into: Tensor) -> void {
        if self.freed { throw RuntimeError("this step has been released") }
        if features.size != self.feature_count or labels.size != self.batch_size {
            throw ValueError(
                f"a step recorded for {self.batch_size} rows was given {labels.size}"
            )
        }
        if scores.size < self.batch_size * self.classes or into.size < 1 {
            throw ValueError("the step's outputs are smaller than one batch")
        }
        self.slots[0] = features.buffer().handle_of()
        self.slots[1] = labels.buffer().handle_of()
        self.slots[2] = scores.buffer().handle_of()
        self.slots[3] = into.buffer().handle_of()
        for (index, param) in self.params.enumerate() {
            self.slots[4 + index] = param.buffer().handle_of()
        }
        __prim__.gpu_program_run(self.program, self.slots)
        for param in self.params { param.mark_written() }
    }

    #: One step, waiting for its loss. For a caller that wants it now, which
    #: a training loop should not.
    pub fn run(self, features: Tensor, labels: Tensor, scores: Tensor? = null) -> float {
        let logits = scores ?? Tensor([self.batch_size, self.classes])
        let loss = Tensor([1])
        self.step_into(features, labels, logits, loss)
        let value = loss.download()[0]
        loss.free()
        if scores is null { logits.free() }
        return value
    }

    #: Take up Adam's step count from the optimizer's table.
    pub fn resume(self) -> void {
        let steps = self.steps
        if not self.shares_count or steps is null { return }
        steps.upload([float(steps_taken(self.params[0]))])
    }

    #: Hand Adam's step count back to the optimizer's table.
    pub fn settle(self) -> void {
        let steps = self.steps
        if not self.shares_count or steps is null { return }
        set_steps_taken(self.params, int(steps.download()[0]))
    }

    pub fn free(self) -> void {
        if self.freed { return }
        self.settle()
        self.freed = true
        __prim__.gpu_program_free(self.program)
        for buffer in self.owned { buffer.free() }
    }
}

fn own(owned: list[Buffer], count: int) -> Buffer {
    let made = Buffer(count)
    owned.push(made)
    return made
}

fn planned(
    products: list[Product],
    a: Buffer,
    b: Buffer,
    output: Buffer,
    bias: Buffer,
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    epilogue: int
) -> bool {
    let plan = kernel_plan(a, b, output, bias, rows, inner, columns, trans_a, trans_b)
    if plan is null { return false }
    products.push(Product(plan, a, b, output, bias, rows, inner, columns, trans_a, trans_b, epilogue))
    return true
}

fn refuse(why: str) -> ReplayedStep? {
    _refusal = why
    return null
}

fn product(shape: list[int]) -> int {
    var total = 1
    for dim in shape { total = total * dim }
    return total
}

#: Record a step for `layers`, or null when they are not a stack this can
#: replay; `replay_refusal` then says why. The arguments are `compile_step`'s.
pub fn replay_step(
    layers: list[Layer],
    input_shape: list[int],
    classes: int,
    learning_rate: float,
    momentum: float = 0.0,
    nesterov: bool = false,
    adam: bool = false,
    beta1: float = 0.9,
    beta2: float = 0.999,
    epsilon: float = 1.0e-7,
    shared_state: bool = false
) -> ReplayedStep? {
    if policy() == 0 { return refuse("replayed steps are switched off") }
    if not gpu.is_available() { return refuse("there is no device") }
    if half.default_precision() != half.FP32 or half.default_precision(backward: true) != half.FP32 {
        return refuse("mixed precision is the graph's")
    }
    let rows = input_shape[0]
    var widths = [product(input_shape) // rows]
    var epilogues: list[int] = []
    var params: list[Tensor] = []
    var dense_seen = false
    for (index, layer) in layers.enumerate() {
        if layer is Flatten {
            if dense_seen { return refuse("a flatten after a dense layer") }
            continue
        }
        if not layer is Dense { return refuse("a layer that is not dense") }
        let found = layer.parameters()
        if found.len() != 2 { return refuse("a dense layer without a weight and a bias") }
        let epilogue = epilogue_for(layer.activation, index == layers.len() - 1)
        if epilogue < 0 { return refuse(f"an activation the products do not apply ({layer.activation})") }
        if found[0].shape[0] != widths[widths.len() - 1] {
            return refuse("a dense layer built for another width")
        }
        dense_seen = true
        widths.push(found[0].shape[1])
        epilogues.push(epilogue)
        params.push(found[0])
        params.push(found[1])
    }
    if epilogues.len() == 0 { return refuse("no dense layer") }
    if widths[widths.len() - 1] != classes { return refuse("the last layer is not one score a class") }
    let depth = epilogues.len()
    var work = 0
    for layer in 0..depth { work += rows * widths[layer] * widths[layer + 1] }
    let most = if adam {
        REPLAY_MAX_WORK_ADAM
    } elif momentum != 0.0 {
        REPLAY_MAX_WORK_MOMENTUM
    } else {
        REPLAY_MAX_WORK_SGD
    }
    if policy() != 2 and work > most {
        return refuse(f"a step of {work} multiply-adds, which the graph's products run faster")
    }

    var owned: list[Buffer] = []
    let features = own(owned, rows * widths[0])
    let labels = own(owned, rows)
    let scores = own(owned, rows * classes)
    let loss = own(owned, 1)
    features.fill_zero()
    labels.fill_zero()

    var activated: list[Buffer] = [features]
    for layer in 1..depth { activated.push(own(owned, rows * widths[layer])) }
    activated.push(scores)
    var deltas: list[Buffer] = [own(owned, rows)]
    for layer in 1..=depth { deltas.push(own(owned, rows * widths[layer])) }
    var grads: list[Buffer] = []
    for param in params { grads.push(own(owned, param.size)) }

    var moments: list[Buffer] = []
    if adam or momentum != 0.0 {
        let kind = if adam { 1 } else { 0 }
        for param in params {
            if shared_state {
                moments.extend(moment_buffers(param, kind))
            } else {
                let per = if adam { 2 } else { 1 }
                for _slot in 0..per {
                    let made = own(owned, param.size)
                    made.fill_zero()
                    moments.push(made)
                }
            }
        }
    }
    let settings = own(owned, 5)
    settings.upload([learning_rate, momentum, beta1, beta2, epsilon])
    let steps: Buffer? = if adam { own(owned, 1) } else { null }
    if steps is not null { steps.fill_zero() }

    var products: list[Product] = []
    var trouble: str? = null
    for layer in 0..depth {
        let weights = params[2 * layer].buffer()
        let bias = params[2 * layer + 1].buffer()
        if not planned(products, activated[layer], weights, activated[layer + 1], bias, rows, widths[layer], widths[layer + 1], false, false, epilogues[layer]) {
            trouble = "a forward product with no kernel plan"
        }
    }
    for back in 0..depth {
        let layer = depth - 1 - back
        let weights = params[2 * layer].buffer()
        let bias = params[2 * layer + 1].buffer()
        if not planned(products, activated[layer], deltas[layer + 1], grads[2 * layer], bias, widths[layer], rows, widths[layer + 1], true, false, 0) {
            trouble = "a weight-gradient product with no kernel plan"
        }
        if layer > 0 {
            if not planned(products, deltas[layer + 1], weights, deltas[layer], bias, rows, widths[layer + 1], widths[layer], false, true, 0) {
                trouble = "an input-gradient product with no kernel plan"
            }
        }
    }
    if trouble is not null {
        for buffer in owned { buffer.free() }
        return refuse(trouble)
    }
    var partials: list[Buffer] = []
    for made in products { partials.push(own(owned, max(1, made.partial_count()))) }

    let cross_entropy = kernel("replay_cross_entropy")
    let column_sum = kernel("replay_column_sum")
    let backward = kernel("replay_activation_backward")
    let counter = kernel("replay_count")
    let sgd = kernel("replay_sgd")
    let carry = kernel("replay_momentum")
    let adam_update = kernel("replay_adam")
    gpu.synchronize()

    if not __prim__.gpu_record_begin() {
        for buffer in owned { buffer.free() }
        return refuse("another step is being recorded")
    }
    var made: any = null
    try {
        for layer in 0..depth { products[layer].dispatch(partials[layer]) }
        cross_entropy.dispatch_async(
            [scores, labels, deltas[depth], loss],
            REDUCE_WIDTH,
            [rows, classes],
            group_size: REDUCE_WIDTH
        )
        #: A layer's bias gradient, the gradient it passes down and its weight
        #: gradient only read the delta that reached it, so they run side by
        #: side; whatever follows them waits for all three.
        var next = depth
        for back in 0..depth {
            let layer = depth - 1 - back
            column_sum.dispatch_async(
                [deltas[layer + 1], grads[2 * layer + 1]],
                widths[layer + 1],
                [rows, widths[layer + 1]]
            )
            if layer > 0 {
                let _passed = __prim__.gpu_record_overlap()
                products[next + 1].dispatch(partials[next + 1])
            }
            let _weighed = __prim__.gpu_record_overlap()
            products[next].dispatch(partials[next])
            next += if layer > 0 { 2 } else { 1 }
            if layer > 0 {
                let code = epilogues[layer - 1] - 1
                if code != 0 {
                    backward.dispatch_async(
                        [deltas[layer], activated[layer]],
                        rows * widths[layer],
                        [rows * widths[layer], code]
                    )
                }
            }
        }
        if steps is not null { counter.dispatch_async([steps], 1) }
        for (index, param) in params.enumerate() {
            if index > 0 { let _side = __prim__.gpu_record_overlap() }
            let value = param.buffer()
            if adam and steps is not null {
                adam_update.dispatch_async(
                    [value, grads[index], moments[2 * index], moments[2 * index + 1], settings, steps],
                    param.size,
                    [param.size]
                )
            } elif momentum != 0.0 {
                carry.dispatch_async(
                    [value, grads[index], moments[index], settings],
                    param.size,
                    [param.size, if nesterov { 1 } else { 0 }]
                )
            } else {
                sgd.dispatch_async([value, grads[index], settings], param.size, [param.size])
            }
        }
    } finally {
        var handles: list[int] = [features.handle_of(), labels.handle_of(), scores.handle_of(), loss.handle_of()]
        for param in params { handles.push(param.buffer().handle_of()) }
        for buffer in moments { handles.push(buffer.handle_of()) }
        for buffer in owned { handles.push(buffer.handle_of()) }
        made = __prim__.gpu_record_end(handles)
    }
    if made is str {
        for buffer in owned { buffer.free() }
        return refuse(f"the recording would not replay: {made}")
    }
    var slots: list[int] = [features.handle_of(), labels.handle_of(), scores.handle_of(), loss.handle_of()]
    for param in params { slots.push(param.buffer().handle_of()) }
    for buffer in moments { slots.push(buffer.handle_of()) }
    for buffer in owned { slots.push(buffer.handle_of()) }
    _refusal = null
    return ReplayedStep(
        made,
        params,
        slots,
        owned,
        steps,
        shared_state and adam,
        rows,
        classes,
        rows * widths[0]
    )
}
