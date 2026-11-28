#: Dynamic loss scaling, for training with float16 gradients.
#:
#: A float16 gradient underflows to zero below about 6e-8 and overflows past
#: 65504. Scaling the loss by a large power of two before the backward pass
#: lifts the small gradients clear of the floor; multiplying by the inverse
#: before the update, in float32, gives the true gradient back. When the scale
#: was too large a gradient comes out infinite or NaN: that step is skipped,
#: weights and optimizer state untouched, and the scale halved. After
#: `growth_interval` clean steps in a row it doubles again.
#:
#: ```
#: jt.set_matmul_precision("fp16")
#: let scaler = jt.LossScaler()
#: let held = scaler.backward(loss)
#: scaler.step(optimizer, params, max_norm: 1.0)
#: ```
#:
#: The eager step is `fused_step`'s: unscaling, clipping, the finite check and
#: the skip all happen on the device in one launch. The host learns whether
#: the step was skipped only at the next `backward` (or `settle`), by which
#: time the device has finished it, so a training loop never waits on it.
#:
#: `Sequential.compile(mixed_precision: true)` makes one and uses it on every
#: route but the hand-fused MLP ones, including the compiled step, which
#: carries the scale through its graph.
from std.gpu import Kernel
from .gemm.half import enter_scaled_backward, leave_scaled_backward, note_scaler
from .optimizers import Optimizer, float32_bits, fused_step, undo_step
from .tensor import Tensor

let SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void amp_scale(device float* values [[buffer(0)]],
                      constant uint& count [[buffer(1)]],
                      constant uint& factor_bits [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    if (id >= count) return;
    values[id] *= as_type<float>(factor_bits);
}
"""

var _scale_kernel: Kernel? = null

fn scale_kernel() -> Kernel {
    let existing = _scale_kernel
    if existing is not null { return existing }
    let made = Kernel.compile(SOURCE, "amp_scale")
    _scale_kernel = made
    return made
}

#: Scales the loss, skips steps whose gradients were not finite and adjusts
#: the scale. While one is live, gradient products with no backward precision
#: of their own run in the forward precision (see `set_matmul_precision`).
pub class LossScaler {
    #: The factor the next backward pass multiplies the loss by.
    pub var scale: float
    pub let growth_factor: float
    pub let backoff_factor: float
    pub let growth_interval: int
    #: Clean steps since the scale last changed.
    pub var clean_steps: int
    #: Steps skipped because a gradient was not finite.
    pub var skipped_steps: int
    var inverse: Tensor?
    var found: Tensor?
    var pending: list[Tensor]?
    var live: bool

    #: A scaler starting at `init_scale`, multiplied by `backoff_factor` on an
    #: overflow and by `growth_factor` after `growth_interval` clean steps.
    pub fn init(
        self,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000
    ) {
        if init_scale <= 0.0 { throw ValueError(f"init_scale must be positive, got {init_scale}") }
        if growth_factor < 1.0 {
            throw ValueError(f"growth_factor must be at least 1, got {growth_factor}")
        }
        if backoff_factor <= 0.0 or backoff_factor >= 1.0 {
            throw ValueError(f"backoff_factor must be in (0, 1), got {backoff_factor}")
        }
        if growth_interval < 1 {
            throw ValueError(f"growth_interval must be positive, got {growth_interval}")
        }
        self.scale = init_scale
        self.growth_factor = growth_factor
        self.backoff_factor = backoff_factor
        self.growth_interval = growth_interval
        self.clean_steps = 0
        self.skipped_steps = 0
        self.inverse = null
        self.found = null
        self.pending = null
        self.live = true
        note_scaler(true)
    }

    #: Backpropagate `loss` times the scale, with gradient products in the
    #: forward precision (see `set_matmul_precision`). Returns what
    #: `Tensor.backward` does.
    pub fn backward(self, loss: Tensor, retain_graph: bool = false) -> list[Tensor] {
        self.settle()
        let seed = Tensor.full(loss.shape, self.scale)
        let previous = loss.grad
        loss.grad = seed
        enter_scaled_backward()
        defer {
            leave_scaled_backward()
            loss.grad = previous
            seed.free()
        }
        return loss.backward(retain_graph: retain_graph)
    }

    #: Scale, in place, the gradient a hand-written backward pass starts from.
    pub fn scale_seed(self, seed: Tensor) -> void {
        self.settle()
        scale_kernel().dispatch_async(
            [seed.buffer()],
            seed.size,
            [seed.size, float32_bits(self.scale)]
        )
    }

    #: Unscale the gradients of `parameters`, clip them to `max_norm` when it
    #: is given, and run `optimizer` over them unless one was not finite --
    #: all on the device, without waiting. One call a step, over every
    #: parameter the loss reached. Returns the unscaled gradient norm before
    #: clipping, which the caller frees.
    pub fn step(
        self,
        optimizer: Optimizer,
        parameters: list[Tensor],
        max_norm: float? = null
    ) -> Tensor {
        self.settle()
        let inverse = self.inverse_tensor()
        let found = self.found_tensor()
        let norm = fused_step(
            optimizer,
            parameters,
            max_norm: max_norm,
            grad_scale: inverse,
            skip_nonfinite: true,
            found_inf: found
        )
        self.pending = parameters
        return norm
    }

    #: Learn whether the last `step` was skipped, putting back the step count
    #: it took, and move the scale to match. Waits for that step if the device
    #: has not finished it. `backward` and `step` call this themselves.
    pub fn settle(self) -> void {
        let parameters = self.pending
        if parameters is null { return }
        self.pending = null
        let finite = self.found_tensor().download()[0] == 0.0
        if not finite { undo_step(parameters) }
        self.update(finite)
    }

    fn inverse_tensor(self) -> Tensor {
        let existing = self.inverse
        if existing is not null { return existing }
        let made = Tensor([1], [1.0 / self.scale])
        self.inverse = made
        return made
    }

    fn found_tensor(self) -> Tensor {
        let existing = self.found
        if existing is not null { return existing }
        let made = Tensor.zeros([1])
        self.found = made
        return made
    }

    fn rescaled(self, scale: float) -> void {
        self.scale = scale
        let inverse = self.inverse
        if inverse is not null { inverse.upload([1.0 / scale]) }
    }

    #: Move the scale after a step that was `finite` or was skipped.
    pub fn update(self, finite: bool) -> void {
        if not finite {
            self.rescaled(self.scale * self.backoff_factor)
            self.clean_steps = 0
            self.skipped_steps += 1
            return
        }
        self.clean_steps += 1
        if self.clean_steps >= self.growth_interval {
            self.rescaled(self.scale * self.growth_factor)
            self.clean_steps = 0
        }
    }

    #: The scale, clean-step count and skip count, as a compiled step carries them.
    pub fn state(self) -> list[float] {
        self.settle()
        return [self.scale, float(self.clean_steps), float(self.skipped_steps)]
    }

    #: Take back what `state` gave, after a compiled step has moved it.
    pub fn set_state(self, values: list[float]) -> void {
        self.settle()
        self.rescaled(values[0])
        self.clean_steps = int(values[1])
        self.skipped_steps = int(values[2])
    }

    pub fn free(self) -> void {
        if self.live {
            self.live = false
            note_scaler(false)
        }
        for held in [self.inverse, self.found] {
            if held is not null { held.free() }
        }
        self.inverse = null
        self.found = null
        self.pending = null
    }
}

const OP_ADD = 0
const OP_SUB = 1
const OP_MUL = 2
const OP_DIV = 3
const OP_EQ = 7
const OP_GT = 8

fn constant(builder: int, value: float) -> int {
    return __prim__.graph_constant(builder, [value], [1])
}

#: Loss scaling inside a compiled training step: the scale, clean count and
#: skip count come in as one-element inputs and go out moved, so the step
#: never waits for the host to decide.
pub class GraphScaling {
    pub let builder: int
    pub let scale: int
    pub let clean: int
    pub let skipped: int
    pub var finite: int

    pub fn init(self, builder: int) {
        self.builder = builder
        self.scale = __prim__.graph_input(builder, [1])
        self.clean = __prim__.graph_input(builder, [1])
        self.skipped = __prim__.graph_input(builder, [1])
        self.finite = -1
    }

    #: The loss the gradients are to be taken of.
    pub fn scaled(self, loss: int) -> int {
        return __prim__.graph_binary(self.builder, loss, self.scale, OP_MUL)
    }

    #: The gradients divided by the scale, or zeros when any of them is not
    #: finite. A sum is infinite or NaN when one of its terms is, and times
    #: zero it is then NaN, which equals nothing.
    pub fn unscale(self, grads: list[int], ranks: list[int]) -> list[int] {
        let b = self.builder
        var total = constant(b, 0.0)
        for (index, grad) in grads.enumerate() {
            var axes: list[int] = []
            for axis in 0..ranks[index] { axes.push(axis) }
            let summed = __prim__.graph_reshape(b, __prim__.graph_reduce(b, grad, axes, 0), [1])
            total = __prim__.graph_binary(b, total, summed, OP_ADD)
        }
        let zero = constant(b, 0.0)
        let nothing = __prim__.graph_binary(b, total, zero, OP_MUL)
        self.finite = __prim__.graph_binary(b, nothing, zero, OP_EQ)
        let inverse = __prim__.graph_binary(b, constant(b, 1.0), self.scale, OP_DIV)
        var out: list[int] = []
        for grad in grads {
            let true_grad = __prim__.graph_binary(b, grad, inverse, OP_MUL)
            out.push(__prim__.graph_select(b, self.finite, true_grad, zero))
        }
        return out
    }

    #: `fresh` when the step's gradients were finite, else `held`.
    pub fn keep(self, fresh: int, held: int) -> int {
        return __prim__.graph_select(self.builder, self.finite, fresh, held)
    }

    #: `taken` on a finite step, `skipped` on a skipped one; for the scalars an
    #: update is built from, so a skipped step moves nothing.
    pub fn choose(self, taken: int, skipped: int) -> int { return self.keep(taken, skipped) }

    #: `value` on a finite step, zero on a skipped one.
    pub fn only_if_finite(self, value: int) -> int {
        return __prim__.graph_binary(self.builder, value, self.finite, OP_MUL)
    }

    #: A step count that only counts finite steps.
    pub fn counted(self, count: int) -> int {
        return __prim__.graph_binary(self.builder, count, self.finite, OP_ADD)
    }

    #: The scale, clean count and skip count after this step, in input order.
    pub fn moved(self, scaler: LossScaler) -> list[int] {
        let b = self.builder
        let counted = __prim__.graph_binary(b, self.clean, constant(b, 1.0), OP_ADD)
        let grow = __prim__.graph_binary(
            b,
            counted,
            constant(b, float(scaler.growth_interval) - 0.5),
            OP_GT
        )
        let grown = __prim__.graph_binary(b, self.scale, constant(b, scaler.growth_factor), OP_MUL)
        let backed = __prim__.graph_binary(
            b,
            self.scale,
            constant(b, scaler.backoff_factor),
            OP_MUL
        )
        let zero = constant(b, 0.0)
        let scale_next = self.keep(__prim__.graph_select(b, grow, grown, self.scale), backed)
        let clean_next = self.keep(__prim__.graph_select(b, grow, zero, counted), zero)
        let missed = __prim__.graph_binary(b, constant(b, 1.0), self.finite, OP_SUB)
        let skipped_next = __prim__.graph_binary(b, self.skipped, missed, OP_ADD)
        return [scale_next, clean_next, skipped_next]
    }
}
