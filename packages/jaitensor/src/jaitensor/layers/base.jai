#: The `Layer` trait every layer implements, and the activations dense layers apply.
from std.random import Random
from ..ops import gelu, leaky_relu
from ..ops import relu, sigmoid, softmax, tanh
from ..ops import silu
from ..tensor import Tensor

#: Something `Sequential` can stack: turns an input tensor into an output
#: tensor, and reports the tensors it owns that training should update.
#:
#: `Sequential` only ever calls trait methods on a `Layer` (never
#: downcasts to a concrete type) so a future layer kind (Conv2d, etc.)
#: plugs in by implementing this trait, nothing in `model.jai` changes.
pub trait Layer {
    #: Turn one batch's input into this layer's output.
    fn forward(self, x: Tensor) -> Tensor

    #: This layer's trainable tensors, in a stable order.
    fn parameters(self) -> list[Tensor]

    #: Allocate this layer's parameters for a known input width.
    fn build(self, input_units: int, rng: Random) -> void

    #: Width of this layer's output.
    fn output_width(self) -> int

    #: Release this layer's parameters.
    fn free(self) -> void

    #: Whether `Sequential.predict` should apply softmax after this layer.
    fn wants_softmax_output(self) -> bool { return false }

    #: Hidden ReLU dense layer that the fused two-layer SGD path can target.
    fn is_relu_dense(self) -> bool { return false }

    #: Linear or softmax classification head for the fused two-layer SGD path.
    fn is_classification_head(self) -> bool { return false }

    #: Whether this layer can run the static compile-time forward/backward path.
    fn supports_static(self) -> bool { return false }

    #: Forward one batch without building an autograd graph.
    fn static_forward(self, x: Tensor) -> Tensor {
        throw RuntimeError("layer does not support static execution")
    }

    #: Backpropagate through one layer into its parameters; returns dInput.
    fn static_backward(self, x: Tensor, output: Tensor, upstream: Tensor) -> Tensor {
        throw RuntimeError("layer does not support static execution")
    }

    #: Allocate parameters from a possibly multi-dimensional input shape.
    fn build_from_shape(self, shape: list[int], rng: Random) -> void {
        var n = 1
        for dimension in shape { n *= dimension }
        self.build(n, rng)
    }

    #: Shape this layer emits, excluding the batch axis.
    fn output_shape(self) -> list[int] {
        return [self.output_width()]
    }

    #: Forward used by `Sequential.predict`. Dropout becomes identity.
    fn eval_forward(self, x: Tensor) -> Tensor { return self.forward(x) }

    #: The activation code (0 linear, 1 ReLU, 2 sigmoid, 3 tanh) when this is
    #: a dense layer the CPU route can train, -1 otherwise.
    fn host_dense(self) -> int { return -1 }

    #: The `[inner, columns, curved]` product one row costs this layer, or
    #: `[]`; `curved` is 1 when the epilogue evaluates a transcendental.
    fn host_product(self) -> list[int] { return [] }

    #: `[vocab, dim, span]` when this is a lookup table the CPU route can
    #: train as a model's first layer, `[]` otherwise.
    fn host_lookup(self) -> list[int] { return [] }

    #: Whether `host_eval_forward` can run this layer.
    fn host_eval_ready(self) -> bool { return false }

    #: `eval_forward` on the CPU route (see `jaitensor.host`).
    fn host_eval_forward(self, x: Tensor) -> Tensor {
        throw RuntimeError("layer does not run on the CPU route")
    }
}

#: Activation applied by a dense layer.
pub enum Activation {
    #: x
    Linear,
    #: max(0,x)
    Relu,
    #: Maps x through the logistic sigmoid function.
    Sigmoid,
    #: Map values through the hyperbolic tangent function.
    Tanh,
    #: Interpret the final logits as a class distribution.
    Softmax,
    #: Gaussian error linear unit (tanh approximation).
    Gelu,
    #: Sigmoid linear unit.
    Silu,
    #: Leaky ReLU with negative slope 0.01.
    LeakyRelu,
}

#: Apply one of the `Activation` shapes to a tensor.
pub fn activate(x: Tensor, kind: Activation) -> Tensor {
    return match kind {
        Activation.Linear => x,
        Activation.Relu => relu(x),
        Activation.Sigmoid => sigmoid(x),
        Activation.Tanh => tanh(x),
        Activation.Softmax => softmax(x),
        Activation.Gelu => gelu(x),
        Activation.Silu => silu(x),
        Activation.LeakyRelu => leaky_relu(x),
    }
}
