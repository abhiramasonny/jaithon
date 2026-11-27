#: Neural-network layers.
import std.math
import std.gpu.host as accel
from std.gpu import Buffer
from std.random import Random
from .ops import conv2d, conv2d_out_dim, dense_affine, dense_static_backward, dense_static_forward
from .ops import dropout, gelu, leaky_relu, max_pool2d, avg_pool2d
from .ops import relu, reshape
from .ops import silu
from .tensor import Tensor
from .layers.base import Layer, Activation, activate
from .layers.attention import MultiHeadAttention
from .layers.norm import BatchNorm2d, GroupNorm2d, LayerNorm
from .layers.embedding import Embedding, PositionalEmbedding
export { Layer, Activation, activate }
export { MultiHeadAttention }
export { BatchNorm2d, GroupNorm2d, LayerNorm }
export { Embedding, PositionalEmbedding }

#: A fully connected layer, compatible with `Sequential`.
pub class Dense: Layer {
    #: Number of output units.
    pub let units: int
    #: Function applied after the affine transform.
    pub let activation: Activation
    #: Input width, zero until a model builds the layer.
    pub var input_units: int
    var weights_value: Tensor?
    var bias_value: Tensor?

    #: Configure a dense layer. `Sequential` allocates its parameters on build.
    pub fn init(self, units: int, activation: Activation = Activation.Linear) {
        if units <= 0 { throw ValueError(f"Dense units must be positive, got {units}") }
        self.units = units
        self.activation = activation
        self.input_units = 0
        self.weights_value = null
        self.bias_value = null
    }

    #: Allocate and initialize parameters after the input width is known.
    pub fn build(self, input_units: int, rng: Random) -> void {
        if self.weights_value is not null { return }
        if input_units <= 0 {
            throw ValueError(f"Dense input width must be positive, got {input_units}")
        }
        self.input_units = input_units
        let limit = math.sqrt(if self.activation == Activation.Relu {
            6.0 / float(input_units)
        } else {
            3.0 / float(input_units)
        })
        self.weights_value = Tensor([input_units, self.units], requires_grad: true)
        self.weights_value.buffer().fill_uniform(-limit, limit, rng.next_int())
        self.bias_value = Tensor.zeros([self.units])
        self.bias_value.requires_grad = true
    }

    #: Run one batch through this layer's affine transform and activation.
    pub fn forward(self, x: Tensor) -> Tensor {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Dense layer has not been built") }
        let affine = dense_affine(x, weights, bias, self.activation_code())
        let activated = match self.activation {
            Activation.Gelu => gelu(affine),
            Activation.Silu => silu(affine),
            Activation.LeakyRelu => leaky_relu(affine),
            _ => affine,
        }
        if activated is affine { return affine }
        #: The graph frees `affine` when it recorded one; when it did not
        #: (`no_grad`, or frozen parameters) nothing else ever would.
        if activated.creator is null { affine.free() }
        return activated
    }

    #: This layer's trainable tensors, in the order `get_weights` reports them.
    pub fn parameters(self) -> list[Tensor] {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Dense layer has not been built") }
        return [weights, bias]
    }

    #: Width of this layer's output — what the next layer's `build` needs.
    pub fn output_width(self) -> int { return self.units }

    #: Whether `Sequential.predict` should apply softmax after this layer.
    pub fn wants_softmax_output(self) -> bool { return self.activation == Activation.Softmax }

    #: Hidden ReLU dense layer that the fused two-layer SGD path can target.
    pub fn is_relu_dense(self) -> bool { return self.activation == Activation.Relu }

    #: Linear or softmax classification head for the fused two-layer SGD path.
    pub fn is_classification_head(self) -> bool {
        return self.activation == Activation.Softmax or self.activation == Activation.Linear
    }

    pub fn supports_static(self) -> bool {
        return self.activation == Activation.Linear or
            self.activation == Activation.Relu or
            self.activation == Activation.Softmax
    }

    @trace
    pub fn static_forward(self, x: Tensor) -> Tensor {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Dense layer has not been built") }
        return dense_static_forward(x, weights, bias, self.activation_code())
    }

    @trace
    pub fn static_backward(self, x: Tensor, output: Tensor, upstream: Tensor) -> Tensor {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Dense layer has not been built") }
        return dense_static_backward(x, weights, bias, output, upstream, self.activation_code())
    }

    #: Return the row-major `[input_units, units]` parameter buffer.
    pub fn weights(self) -> Buffer {
        let value = self.weights_value
        if value is null { throw RuntimeError("Dense layer has not been built") }
        return value.buffer()
    }

    #: Return the `units`-element bias buffer.
    pub fn bias(self) -> Buffer {
        let value = self.bias_value
        if value is null { throw RuntimeError("Dense layer has not been built") }
        return value.buffer()
    }

    pub fn host_dense(self) -> int {
        if self.weights_value is null { return -1 }
        return match self.activation {
            Activation.Linear => 0,
            Activation.Relu => 1,
            Activation.Sigmoid => 2,
            Activation.Tanh => 3,
            Activation.Softmax => 0,
            _ => -1,
        }
    }

    pub fn host_product(self) -> list[int] {
        let curved = self.activation == Activation.Tanh or
            self.activation == Activation.Sigmoid or
            self.activation == Activation.Gelu
        return [self.input_units, self.units, if curved { 1 } else { 0 }]
    }

    pub fn host_eval_ready(self) -> bool {
        return self.host_dense() >= 0 or
            self.weights_value is not null and self.activation == Activation.Gelu
    }

    pub fn host_eval_forward(self, x: Tensor) -> Tensor {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Dense layer has not been built") }
        let rows = x.shape[0]
        let output = Tensor([rows, self.units])
        let code = self.host_dense()
        let epilogue = if code >= 0 { code + 1 } else { 5 }
        accel.gemm(
            x.buffer(),
            weights.buffer(),
            output.buffer(),
            bias.buffer(),
            rows,
            self.input_units,
            self.units,
            epilogue: epilogue
        )
        return output
    }

    #: Encode the activation for the generic Metal kernels.
    pub fn activation_code(self) -> int {
        return match self.activation {
            Activation.Linear => 0,
            Activation.Relu => 1,
            Activation.Sigmoid => 2,
            Activation.Tanh => 3,
            Activation.Softmax => 0,
            Activation.Gelu => 0,
            Activation.Silu => 0,
            Activation.LeakyRelu => 0,
        }
    }

    #: Copy the current weight matrix and bias vector to the host.
    pub fn get_weights(self) -> tuple[list[float], list[float]] {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Dense layer has not been built") }
        return (weights.download(), bias.download())
    }

    #: Replace the weight matrix and bias vector from host values.
    pub fn set_weights(self, weights: list[float], bias: list[float]) -> void {
        let weight_tensor = self.weights_value
        let bias_tensor = self.bias_value
        if weight_tensor is null or bias_tensor is null {
            throw RuntimeError("Dense layer has not been built")
        }
        if weights.len() != self.input_units * self.units {
            throw ValueError(
                f"Dense weights have {weights.len()} values, expected " +
                    f"{self.input_units * self.units}"
            )
        }
        if bias.len() != self.units {
            throw ValueError(f"Dense bias has {bias.len()} values, expected {self.units}")
        }
        weight_tensor.upload(weights)
        bias_tensor.upload(bias)
    }

    #: Release parameter buffers. Freeing an unbuilt layer is harmless.
    pub fn free(self) -> void {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is not null { weights.free() }
        if bias is not null { bias.free() }
        self.weights_value = null
        self.bias_value = null
    }

    fn __str__(self) -> str {
        return f"Dense(input={self.input_units}, units={self.units}, activation={self.activation})"
    }
}

#: Collapse every non-batch axis so a dense layer can follow a convolution.
pub class Flatten: Layer {
    var width: int

    pub fn init(self) { self.width = 0 }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = rng
        if input_units <= 0 { throw ValueError("Flatten needs a positive input width") }
        self.width = input_units
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let batch = x.shape[0]
        return reshape(x, [batch, x.size // batch])
    }

    pub fn host_eval_ready(self) -> bool { return true }

    pub fn host_eval_forward(self, x: Tensor) -> Tensor { return self.forward(x) }

    pub fn parameters(self) -> list[Tensor] { return [] }

    pub fn output_width(self) -> int { return self.width }

    pub fn free(self) -> void { }

    fn __str__(self) -> str { return f"Flatten({self.width})" }
}

#: A standalone activation, for the places a layer has no `activation` of its
#: own — after a pool, a norm, or a residual add.
pub class Activate: Layer {
    #: Function this layer applies.
    pub let activation: Activation
    var last_shape: list[int]
    var width: int

    pub fn init(self, activation: Activation) {
        self.activation = activation
        self.last_shape = []
        self.width = 0
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = rng
        self.width = input_units
    }

    pub fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        let _ = rng
        self.last_shape = [d for d in shape]
        var n = 1
        for dimension in shape { n *= dimension }
        self.width = n
    }

    pub fn forward(self, x: Tensor) -> Tensor { return activate(x, self.activation) }

    pub fn parameters(self) -> list[Tensor] { return [] }

    pub fn output_width(self) -> int { return self.width }

    pub fn output_shape(self) -> list[int] { return [d for d in self.last_shape] }

    pub fn wants_softmax_output(self) -> bool { return self.activation == Activation.Softmax }

    pub fn free(self) -> void { }

    fn __str__(self) -> str { return f"Activate({self.activation})" }
}

#: 2D convolution over NHWC tensors.
pub class Conv2d: Layer {
    pub let out_channels: int
    pub let kernel_size: int
    pub let stride: int
    pub let padding: int
    #: Function applied after the convolution.
    pub let activation: Activation
    pub var in_channels: int
    pub var in_height: int
    pub var in_width: int
    var weights_value: Tensor?
    var bias_value: Tensor?

    pub fn init(
        self,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        in_channels: int = 0,
        activation: Activation = Activation.Linear
    ) {
        if out_channels <= 0 or kernel_size <= 0 {
            throw ValueError("Conv2d out_channels and kernel_size must be positive")
        }
        if stride <= 0 { throw ValueError("Conv2d stride must be positive") }
        if padding < 0 { throw ValueError("Conv2d padding must be non-negative") }
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.activation = activation
        self.in_channels = in_channels
        self.in_height = 0
        self.in_width = 0
        self.weights_value = null
        self.bias_value = null
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        if self.in_channels <= 0 {
            throw ValueError("Conv2d needs in_channels or a 3-D input shape")
        }
        if self.in_height <= 0 or self.in_width <= 0 {
            if input_units % self.in_channels != 0 {
                throw ValueError("Conv2d cannot infer spatial size from a flat width")
            }
        }
        self._allocate(rng)
    }

    pub fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        if shape.len() == 3 {
            self.in_height = shape[0]
            self.in_width = shape[1]
            self.in_channels = shape[2]
        } elif shape.len() == 1 {
            if self.in_channels <= 0 {
                throw ValueError("Conv2d needs in_channels when the input is flat")
            }
        } else {
            throw ValueError(f"Conv2d expected [H, W, C], got {shape}")
        }
        self._allocate(rng)
    }

    fn _allocate(self, rng: Random) -> void {
        if self.weights_value is not null { return }
        if self.in_channels <= 0 {
            throw ValueError("Conv2d in_channels must be set before build")
        }
        let fan = self.kernel_size * self.kernel_size * self.in_channels
        #: The same scheme `Dense` uses: He for a ReLU layer, unit-variance
        #: otherwise. The old form divided by `fan + out_channels`, which mixes
        #: a per-position fan-in with a channel count — the fan-out of a
        #: convolution is `kernel * kernel * out_channels`, so the limit came
        #: out too large and a stack of convolutions started well past the
        #: stable region.
        let limit = math.sqrt(if self.activation == Activation.Relu {
            6.0 / float(fan)
        } else {
            3.0 / float(fan)
        })
        self.weights_value = Tensor(
            [
                self.kernel_size,
                self.kernel_size,
                self.in_channels,
                self.out_channels,
            ],
            requires_grad: true
        )
        self.weights_value.buffer().fill_uniform(-limit, limit, rng.next_int())
        self.bias_value = Tensor.zeros([self.out_channels])
        self.bias_value.requires_grad = true
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Conv2d layer has not been built") }
        var input = x
        if x.rank() == 2 {
            if self.in_height <= 0 or self.in_width <= 0 {
                throw ValueError("Conv2d needs a known spatial size for flat inputs")
            }
            input = reshape(x, [x.shape[0], self.in_height, self.in_width, self.in_channels])
        }
        #: ReLU folds into the convolution's own dispatch (see `ops.conv2d`),
        #: so the common case never launches a second elementwise kernel over
        #: the feature map. Every other activation still runs as its own op.
        if self.activation == Activation.Relu {
            return conv2d(
                input,
                weights,
                bias: bias,
                stride: self.stride,
                padding: self.padding,
                activation: 1
            )
        }
        let output = conv2d(input, weights, bias: bias, stride: self.stride, padding: self.padding)
        let activated = activate(output, self.activation)
        #: As in `Dense.forward`: without a recorded graph the pre-activation
        #: map is nobody's to free but this method's.
        if activated is not output and activated.creator is null { output.free() }
        return activated
    }

    pub fn parameters(self) -> list[Tensor] {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is null or bias is null { throw RuntimeError("Conv2d layer has not been built") }
        return [weights, bias]
    }

    pub fn output_width(self) -> int {
        let shape = self.output_shape()
        var n = 1
        for dimension in shape { n *= dimension }
        return n
    }

    pub fn output_shape(self) -> list[int] {
        if self.in_height <= 0 or self.in_width <= 0 {
            return [self.out_channels]
        }
        let out_h = (self.in_height + 2 * self.padding - self.kernel_size) // self.stride + 1
        let out_w = (self.in_width + 2 * self.padding - self.kernel_size) // self.stride + 1
        return [out_h, out_w, self.out_channels]
    }

    pub fn free(self) -> void {
        let weights = self.weights_value
        let bias = self.bias_value
        if weights is not null { weights.free() }
        if bias is not null { bias.free() }
        self.weights_value = null
        self.bias_value = null
    }

    pub fn wants_softmax_output(self) -> bool { return self.activation == Activation.Softmax }

    fn __str__(self) -> str {
        return f"Conv2d({self.in_channels}->{self.out_channels}, k={self.kernel_size})"
    }
}

#: Inverted dropout. Inactive during `Sequential.predict` (`training` false).
pub class Dropout: Layer {
    pub let p: float
    var width: int

    pub fn init(self, p: float = 0.5) {
        if p < 0.0 or p >= 1.0 { throw ValueError(f"Dropout p must be in [0, 1), got {p}") }
        self.p = p
        self.width = 0
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = rng
        self.width = input_units
    }

    pub fn forward(self, x: Tensor) -> Tensor { return dropout(x, self.p, training: true) }

    pub fn eval_forward(self, x: Tensor) -> Tensor { return dropout(x, self.p, training: false) }

    pub fn host_eval_ready(self) -> bool { return true }

    pub fn host_eval_forward(self, x: Tensor) -> Tensor { return x }

    pub fn parameters(self) -> list[Tensor] { return [] }

    pub fn output_width(self) -> int { return self.width }

    pub fn free(self) -> void { }

    fn __str__(self) -> str { return f"Dropout({self.p})" }
}

#: NHWC max pooling window.
#: What a pooling window leaves of an NHWC `[height, width, channels]` shape.
#:
#: `Sequential` builds each layer from the one before it reports, so a pool that
#: reported its input shape sized every later layer as if it had not pooled at
#: all — a `Conv2d`/`MaxPool2d` stack failed on its first forward with a matmul
#: shape error rather than at build time.
fn pooled_shape(shape: list[int], kernel_size: int, stride: int, padding: int) -> list[int] {
    if shape.len() != 3 { return [d for d in shape] }
    return [
        conv2d_out_dim(shape[0], kernel_size, stride, padding),
        conv2d_out_dim(shape[1], kernel_size, stride, padding),
        shape[2],
    ]
}

pub class MaxPool2d: Layer {
    pub let kernel_size: int
    pub let stride: int
    pub let padding: int
    var last_shape: list[int]

    pub fn init(self, kernel_size: int, stride: int = 0, padding: int = 0) {
        if kernel_size <= 0 { throw ValueError("MaxPool2d kernel_size must be positive") }
        self.kernel_size = kernel_size
        self.stride = if stride <= 0 { kernel_size } else { stride }
        self.padding = padding
        self.last_shape = []
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = input_units
        let _ = rng
    }

    pub fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        let _ = rng
        self.last_shape = pooled_shape(shape, self.kernel_size, self.stride, self.padding)
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let y = max_pool2d(x, self.kernel_size, stride: self.stride, padding: self.padding)
        self.last_shape = [y.shape[1], y.shape[2], y.shape[3]]
        return y
    }

    pub fn parameters(self) -> list[Tensor] { return [] }

    pub fn output_width(self) -> int {
        var n = 1
        for d in self.last_shape { n *= d }
        return n
    }

    pub fn output_shape(self) -> list[int] { return [d for d in self.last_shape] }

    pub fn free(self) -> void { }

    fn __str__(self) -> str { return f"MaxPool2d(k={self.kernel_size})" }
}

#: NHWC average pooling window.
pub class AvgPool2d: Layer {
    pub let kernel_size: int
    pub let stride: int
    pub let padding: int
    var last_shape: list[int]

    pub fn init(self, kernel_size: int, stride: int = 0, padding: int = 0) {
        if kernel_size <= 0 { throw ValueError("AvgPool2d kernel_size must be positive") }
        self.kernel_size = kernel_size
        self.stride = if stride <= 0 { kernel_size } else { stride }
        self.padding = padding
        self.last_shape = []
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        let _ = input_units
        let _ = rng
    }

    pub fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        let _ = rng
        self.last_shape = pooled_shape(shape, self.kernel_size, self.stride, self.padding)
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let y = avg_pool2d(x, self.kernel_size, stride: self.stride, padding: self.padding)
        self.last_shape = [y.shape[1], y.shape[2], y.shape[3]]
        return y
    }

    pub fn parameters(self) -> list[Tensor] { return [] }

    pub fn output_width(self) -> int {
        var n = 1
        for d in self.last_shape { n *= d }
        return n
    }

    pub fn output_shape(self) -> list[int] { return [d for d in self.last_shape] }

    pub fn free(self) -> void { }

    fn __str__(self) -> str { return f"AvgPool2d(k={self.kernel_size})" }
}

#: A residual basic block (He et al. 2016) over NHWC activations:
#:
#:     relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x))
#:
#: Both convolutions are 3x3 with padding 1; the first takes the block's
#: `stride`. The shortcut is `x` itself, or a 1x1 convolution with the same
#: stride and its own batch norm -- the projection -- when the block changes
#: the shape. `projection` left out means exactly then; `true` asks for one
#: anyway. The convolutions carry no bias, since the batch norm after each
#: would subtract it straight back out.
#:
#: Usable inside `Sequential` after anything that hands on an `[H, W, C]`
#: shape. The batch norms normalise by the batch they are given, in
#: prediction too; see `BatchNorm2d`.
pub class ResBlock: Layer {
    #: Output channels.
    pub let channels: int
    #: Stride of the first convolution and the shortcut.
    pub let stride: int
    #: Whether the shortcut is a projection rather than the identity. Settled
    #: when the block is built.
    pub var projects: bool
    let projection_asked: bool
    let norm1: BatchNorm2d
    let norm2: BatchNorm2d
    let norm_shortcut: BatchNorm2d
    var conv1: Tensor?
    var conv2: Tensor?
    var shortcut: Tensor?
    var in_shape: list[int]
    var out_shape: list[int]

    pub fn init(self, channels: int, stride: int = 1, projection: bool = false) {
        if channels <= 0 { throw ValueError(f"ResBlock channels must be positive, got {channels}") }
        if stride <= 0 { throw ValueError(f"ResBlock stride must be positive, got {stride}") }
        self.channels = channels
        self.stride = stride
        self.projects = projection
        self.projection_asked = projection
        self.norm1 = BatchNorm2d(relu: true)
        self.norm2 = BatchNorm2d(relu: true)
        self.norm_shortcut = BatchNorm2d()
        self.conv1 = null
        self.conv2 = null
        self.shortcut = null
        self.in_shape = []
        self.out_shape = []
    }

    pub fn build(self, input_units: int, rng: Random) -> void {
        throw ValueError("ResBlock needs an [H, W, C] input shape, not a flat width")
    }

    #: Allocate the block's weights for an `[H, W, C]` input. Building again
    #: for the same shape keeps the weights it has.
    pub fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        if shape.len() != 3 { throw ValueError(f"ResBlock expected [H, W, C], got {shape}") }
        if self.conv1 is not null {
            if shape != self.in_shape {
                throw ValueError(f"ResBlock was built for {self.in_shape}, got {shape}")
            }
            return
        }
        let in_channels = shape[2]
        self.projects = self.projection_asked or self.stride != 1 or in_channels != self.channels
        let height = (shape[0] + 2 - 3) // self.stride + 1
        let width = (shape[1] + 2 - 3) // self.stride + 1
        if height <= 0 or width <= 0 { throw ValueError(f"ResBlock input {shape} is too small") }
        self.conv1 = residual_weights(3, in_channels, self.channels, rng)
        self.conv2 = residual_weights(3, self.channels, self.channels, rng)
        let inner = [height, width, self.channels]
        self.norm1.build_from_shape(inner, rng)
        self.norm2.build_from_shape(inner, rng)
        if self.projects {
            self.shortcut = residual_weights(1, in_channels, self.channels, rng)
            self.norm_shortcut.build_from_shape(inner, rng)
        }
        self.in_shape = [d for d in shape]
        self.out_shape = inner
    }

    pub fn forward(self, x: Tensor) -> Tensor {
        let conv1 = self.conv1
        let conv2 = self.conv2
        if conv1 is null or conv2 is null { throw RuntimeError("ResBlock has not been built") }
        if x.rank() != 4 { throw ValueError(f"ResBlock needs NHWC input, got {x.shape}") }
        #: Both norms carry their ReLU, and the second the skip as well: the
        #: add and the two ReLUs run inside the norms' own passes, forward and
        #: backward (`JAITENSOR_BN_FUSED=0` composes them from separate ops).
        let inner = self.norm1.forward(conv2d(x, conv1, stride: self.stride, padding: 1))
        let skip = self.shortcut_of(x)
        return self.norm2.forward_residual(conv2d(inner, conv2, padding: 1), skip)
    }

    fn shortcut_of(self, x: Tensor) -> Tensor {
        let shortcut = self.shortcut
        if not self.projects or shortcut is null { return x }
        return self.norm_shortcut.forward(conv2d(x, shortcut, stride: self.stride))
    }

    #: The first convolution and its norm, the second and its norm, then the
    #: projection and its norm when there is one.
    pub fn parameters(self) -> list[Tensor] {
        let conv1 = self.conv1
        let conv2 = self.conv2
        if conv1 is null or conv2 is null { throw RuntimeError("ResBlock has not been built") }
        var out: list[Tensor] = [conv1]
        out.extend(self.norm1.parameters())
        out.push(conv2)
        out.extend(self.norm2.parameters())
        let shortcut = self.shortcut
        if shortcut is not null {
            out.push(shortcut)
            out.extend(self.norm_shortcut.parameters())
        }
        return out
    }

    pub fn output_width(self) -> int {
        if self.out_shape.len() == 0 { return self.channels }
        var n = 1
        for d in self.out_shape { n *= d }
        return n
    }

    pub fn output_shape(self) -> list[int] {
        if self.out_shape.len() == 0 { return [self.channels] }
        return [d for d in self.out_shape]
    }

    pub fn free(self) -> void {
        for held in [self.conv1, self.conv2, self.shortcut] {
            if held is not null { held.free() }
        }
        self.conv1 = null
        self.conv2 = null
        self.shortcut = null
        self.norm1.free()
        self.norm2.free()
        self.norm_shortcut.free()
    }

    fn __str__(self) -> str {
        let kind = if self.projects { "projection" } else { "identity" }
        return f"ResBlock({self.channels}, stride {self.stride}, {kind})"
    }
}

#: HWIO weights for a bias-free convolution, drawn as `Conv2d` draws a linear
#: one: uniform with variance one over the fan-in.
fn residual_weights(kernel: int, in_channels: int, out_channels: int, rng: Random) -> Tensor {
    let fan = kernel * kernel * in_channels
    let limit = math.sqrt(3.0 / float(fan))
    let weights = Tensor([kernel, kernel, in_channels, out_channels], requires_grad: true)
    weights.buffer().fill_uniform(-limit, limit, rng.next_int())
    return weights
}
