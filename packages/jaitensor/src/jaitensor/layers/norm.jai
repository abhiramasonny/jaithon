#: Batch, group and layer normalisation layers.
from std.random import Random
from ..ops import layer_norm
from ..ops import relu
from ..ops import batch_norm, group_norm
from ..tensor import Tensor
from .base import Layer

#: Per-channel batch normalization over NHWC activations.
#:
#: This normalises by the statistics of whatever batch it is handed, and it
#: does that when predicting as well as when training. It keeps no running
#: average, which is a real difference from what other libraries do and is
#: worth knowing before relying on it:
#:
#:   - a prediction depends on which other samples share the call, so the
#:     same input can come back different in a batch of one and a batch of
#:     thirty-two;
#:   - a batch of one whose spatial extent is also one has nothing to take a
#:     spread over, and every channel comes back as `beta`.
#:
#: Adding the running average is not a small change -- it is another two
#: tensors of state, a momentum to choose, and a different answer from every
#: model already trained against this one -- so it is written down here
#: rather than done quietly.
#:
#: `relu: true` applies a ReLU to the result, and `forward_residual(x, s)`
#: adds a skip connection `s` before it: `relu(bn(x) + s)`, the tail of a
#: residual block, in one pass instead of three (see `batch_norm`).
pub class BatchNorm2d: Layer {
    pub let channels: int
    #: Whether a ReLU follows the normalisation (and the residual, if any).
    pub let relu: bool
    var last_shape: list[int]
    var gamma_value: Tensor?
    var beta_value: Tensor?

    pub fn init(self, channels: int = 0, relu: bool = false) {
        self.channels = channels
        self.relu = relu
        self.last_shape = []
        self.gamma_value = null
        self.beta_value = null
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = rng
        let width = if self.channels > 0 { self.channels } else { input_units }
        if self.gamma_value is not null { return }
        self.gamma_value = Tensor.ones([width])
        self.gamma_value.requires_grad = true
        self.beta_value = Tensor.zeros([width])
        self.beta_value.requires_grad = true
    }

    pub fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        let channels = if shape.len() == 3 { shape[2] } else { shape[shape.len() - 1] }
        if self.channels > 0 and self.channels != channels {
            throw ValueError(f"BatchNorm2d expected {self.channels} channels, got {channels}")
        }
        self.build(channels, rng)
        self.last_shape = shape
    }

    pub fn output_shape(self) -> list[int] {
        if self.last_shape.len() > 0 { return self.last_shape }
        return [self.output_width()]
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is null or beta is null { throw RuntimeError("BatchNorm2d has not been built") }
        return batch_norm(x, gamma, beta, relu: self.relu)
    }

    #: `bn(x) + residual`, then the ReLU if the layer has one, in one pass.
    #: `residual` must have the shape of `x`.
    pub fn forward_residual(self, x: Tensor, residual: Tensor) -> Tensor {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is null or beta is null { throw RuntimeError("BatchNorm2d has not been built") }
        return batch_norm(x, gamma, beta, residual: residual, relu: self.relu)
    }

    pub fn parameters(self) -> list[Tensor] {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is null or beta is null { throw RuntimeError("BatchNorm2d has not been built") }
        return [gamma, beta]
    }

    pub fn output_width(self) -> int {
        let gamma = self.gamma_value
        if gamma is null { return self.channels }
        return gamma.size
    }

    pub fn free(self) -> void {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is not null { gamma.free() }
        if beta is not null { beta.free() }
        self.gamma_value = null
        self.beta_value = null
    }

    fn __str__(self) -> str {
        if self.relu { return f"BatchNorm2d({self.output_width()}, relu)" }
        return f"BatchNorm2d({self.output_width()})"
    }
}

#: NHWC group normalization. `groups` must divide the channel count.
pub class GroupNorm2d: Layer {
    pub let groups: int
    var channels: int
    var last_shape: list[int]
    var gamma_value: Tensor?
    var beta_value: Tensor?

    pub fn init(self, groups: int, channels: int = 0) {
        if groups <= 0 { throw ValueError("GroupNorm2d groups must be positive") }
        self.groups = groups
        self.channels = channels
        self.last_shape = []
        self.gamma_value = null
        self.beta_value = null
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = rng
        let width = if self.channels > 0 { self.channels } else { input_units }
        if width % self.groups != 0 {
            throw ValueError(f"GroupNorm2d channels {width} must divide groups {self.groups}")
        }
        if self.gamma_value is not null { return }
        self.channels = width
        self.gamma_value = Tensor.ones([width])
        self.gamma_value.requires_grad = true
        self.beta_value = Tensor.zeros([width])
        self.beta_value.requires_grad = true
    }

    pub fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        let channels = if shape.len() == 3 { shape[2] } else { shape[shape.len() - 1] }
        if self.channels > 0 and self.channels != channels {
            throw ValueError(f"GroupNorm2d expected {self.channels} channels, got {channels}")
        }
        self.build(channels, rng)
        self.last_shape = shape
    }

    pub fn output_shape(self) -> list[int] {
        if self.last_shape.len() > 0 { return self.last_shape }
        return [self.output_width()]
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is null or beta is null { throw RuntimeError("GroupNorm2d has not been built") }
        return group_norm(x, gamma, beta, self.groups)
    }

    pub fn parameters(self) -> list[Tensor] {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is null or beta is null { throw RuntimeError("GroupNorm2d has not been built") }
        return [gamma, beta]
    }

    pub fn output_width(self) -> int {
        let gamma = self.gamma_value
        if gamma is null { return self.channels }
        return gamma.size
    }

    pub fn free(self) -> void {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is not null { gamma.free() }
        if beta is not null { beta.free() }
        self.gamma_value = null
        self.beta_value = null
    }

    fn __str__(self) -> str {
        return f"GroupNorm2d(groups={self.groups}, channels={self.output_width()})"
    }
}

#: Layer normalization over the last axis of a tensor of rank two or more;
#: leading axes fold into rows, so `[batch, seq, dim]` works as it is.
pub class LayerNorm: Layer {
    var width: int
    var gamma_value: Tensor?
    var beta_value: Tensor?

    pub fn init(self, width: int = 0) {
        self.width = width
        self.gamma_value = null
        self.beta_value = null
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = rng
        let size = if self.width > 0 { self.width } else { input_units }
        self.width = size
        if self.gamma_value is not null { return }
        self.gamma_value = Tensor.ones([size])
        self.gamma_value.requires_grad = true
        self.beta_value = Tensor.zeros([size])
        self.beta_value.requires_grad = true
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is null or beta is null { throw RuntimeError("LayerNorm has not been built") }
        return layer_norm(x, gamma, beta)
    }

    pub fn parameters(self) -> list[Tensor] {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is null or beta is null { throw RuntimeError("LayerNorm has not been built") }
        return [gamma, beta]
    }

    pub fn output_width(self) -> int { return self.width }

    pub fn free(self) -> void {
        let gamma = self.gamma_value
        let beta = self.beta_value
        if gamma is not null { gamma.free() }
        if beta is not null { beta.free() }
        self.gamma_value = null
        self.beta_value = null
    }

    fn __str__(self) -> str { return f"LayerNorm({self.width})" }
}
