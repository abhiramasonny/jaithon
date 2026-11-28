#: GPU-first tensor and neural-network training for Jaithon.
#:
#: Tensors live on the GPU. `Sequential` stacks `Layer` (dense, conv, norm,
#: attention). Hot kernels are `@trace`. `compile(..., mixed_precision: true)`
#: trains in float16 with float32 weights and dynamic loss scaling (see
#: `set_matmul_precision` and `LossScaler`). Shape annotations (`Tensor[float, N, M]`) are checked.
#:
#: ```
#: import jaitensor as jt
#: let data = jt.Dataset.from_rows([[0.0, 1.0], [1.0, 0.0]], [0, 1])
#: defer { data.free() }
#: let model = jt.Sequential([
#:     jt.Dense(128, activation: jt.Activation.Relu),
#:     jt.Dense(10, activation: jt.Activation.Softmax),
#: ])
#: defer { model.free() }
#: model.compile(jt.Adam(), mixed_precision: true)
#: model.fit(data, epochs: 5, batch_size: 2048, shuffle: true)
#: ```
import std.gpu as gpu
from .gemm.half import default_precision, set_default_precision
from .data import Dataset, DataLoader
from .layers import Activate, Activation, AvgPool2d, BatchNorm2d, Conv2d, Dense, Dropout, Embedding, Flatten, GroupNorm2d, Layer, LayerNorm, MaxPool2d, MultiHeadAttention
from .losses import Loss, BinaryCrossentropy, MeanSquaredError, SparseCategoricalCrossentropy
from .model import History, Metrics, Sequential
from .plan import ExecutionPlan
from .ops import add, add_correct_into, add_scaled_into, abs as abs_op, amax, argmax, avg_pool2d, batch_norm, cat, clamp, conv2d, conv2d_nchw, divide, dropout, exp, gather_rows, gelu, layer_norm, leaky_relu, log, matmul, max_with_index, maximum, linear_gelu, linear_residual, mean, minimum, mse, multiply, neg, one_hot
from .ops import relu, reshape, rsqrt, scale, scaled_dot_product_attention, sigmoid, silu, slice_flat, softmax, sqrt, square, squeeze, stack, subtract, sum as reduce_sum, tanh, transpose, unsqueeze, where, max_pool2d, pad2d, permute, pow, repeat, nchw, nhwc, binary_cross_entropy, binary_cross_entropy_with_logits, eye, flip, upsample_nearest2d, split_heads, merge_heads, multi_head_attention, group_norm, tril
from .optimizers import Adam, Optimizer, SGD, zero_grad
from .plots import save_history_plot
from .tensor import Tensor, constant, fill, ones, zeros
from .tensor import no_grad, is_grad_enabled, set_grad_enabled
from .optimizers import AdamW, clip_grad_norm, fused_step, one_cycle_lr, undo_step
from .layers import ResBlock
from .data import random_crop_flip, random_crop_flip_into

export { Tensor, constant, zeros, ones, fill, Dataset, DataLoader }
export { Activate, Activation, AvgPool2d, BatchNorm2d, Conv2d, Dense, Dropout, Embedding, Flatten, GroupNorm2d, Layer, LayerNorm, MaxPool2d, MultiHeadAttention }
export { Optimizer, SGD, Adam, zero_grad, Loss, BinaryCrossentropy, MeanSquaredError, SparseCategoricalCrossentropy }
export { History, Metrics, Sequential, ExecutionPlan }
export { save_history_plot }
export { add, subtract, multiply, divide, scale, reshape, matmul, transpose, conv2d, conv2d_nchw, cat }
export { relu, sigmoid, tanh, gelu, silu, leaky_relu, exp, log, abs, neg, sqrt, rsqrt, square, softmax, amax, argmax, max_with_index, linear_gelu, linear_residual, one_hot, slice_flat }
export { clamp, maximum, minimum, sum, mean, max_pool2d, avg_pool2d, dropout, mse, where, pow, squeeze, unsqueeze, stack, pad2d, permute, repeat, nchw, nhwc, binary_cross_entropy, binary_cross_entropy_with_logits }
export { batch_norm, layer_norm, group_norm, scaled_dot_product_attention, gather_rows }
export { eye, flip, upsample_nearest2d, split_heads, merge_heads, multi_head_attention, tril }
export { add_correct_into, add_scaled_into }
export { no_grad, is_grad_enabled, set_grad_enabled }
export { AdamW, clip_grad_norm, fused_step, one_cycle_lr, undo_step }
export { ResBlock, random_crop_flip, random_crop_flip_into }
from .layers import PositionalEmbedding
from .checkpoint import Checkpoint, load_checkpoint, restore_checkpoint, save_checkpoint
from .amp import LossScaler
export { LossScaler }
export { PositionalEmbedding }
export { Checkpoint, load_checkpoint, restore_checkpoint, save_checkpoint }

#: Whether the machine has a GPU backend that jaitensor can use.
pub fn is_available() -> bool { return gpu.is_available() }

#: Name of the active GPU, or `"none"` when none exists.
pub fn device_name() -> str { return gpu.device_name() }

#: Number of Metal devices.
pub fn device_count() -> int { return gpu.device_count() }

#: Select the Metal device used by later allocations.
pub fn set_device(index: int) -> void { gpu.set_device(index) }

#: Shorthand for `set_matmul_precision("fp16")` when enabled, and
#: `set_matmul_precision("fp32")` when not.
pub fn set_mixed_precision(enabled: bool) -> void {
    set_default_precision(if enabled { "fp16" } else { "fp32" })
}

#: Whether products run in a half precision by default.
pub fn mixed_precision() -> bool { return default_precision() != "fp32" }

#: Run matrix products and convolutions that name no precision in `forward`
#: ("fp32", "fp16" or "bf16"), and the gradient products of `backward()` in
#: `backward`. Half precision rounds the operands and accumulates in float32;
#: storage, weights and optimizer state stay float32. A null `backward` is
#: float32 unless the loss is scaled (`LossScaler`), and then follows
#: `forward`. Compiled training steps run in `forward` and scale their loss
#: themselves; see `Sequential.loss_scaler` for the fused MLP steps.
pub fn set_matmul_precision(forward: str, backward: str? = null) -> void {
    set_default_precision(forward, backward: backward)
}

#: The precision matrix products run in when their caller names none.
pub fn matmul_precision(backward: bool = false) -> str {
    return default_precision(backward: backward)
}

#: Elementwise absolute value of a tensor.
pub fn abs(input: Tensor) -> Tensor { return abs_op(input) }

#: Sum of every element, or of the last axis when `axis` is `-1`.
pub fn sum(input: Tensor, axis: int? = null) -> Tensor { return reduce_sum(input, axis: axis) }
