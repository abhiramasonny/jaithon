#: Attention, embeddings, group normalisation and residual blocks exported to
#: Core ML: the full-precision program has to give back what the GPU gives,
#: and the half-precision one has to stay inside the router's tolerance.
import std.gpu as gpu
from std.os import pid, set_env, temp_dir
from std.test import assert_eq, assert_lt, assert_true
from jaitensor import Dataset, Sequential, Tensor
from jaitensor.ane import CoreMLProgram, TOLERANCE, relative_error

from jaitensor.layers import Activation, Conv2d, Dense, Embedding, Flatten, GroupNorm2d, LayerNorm
from jaitensor.layers import MultiHeadAttention, PositionalEmbedding, ResBlock
from jaitensor.losses import SparseCategoricalCrossentropy

fn here() -> bool {
    if not gpu.is_available() { return false }
    set_env("JAITHON_COREML_CACHE", f"{temp_dir()}/jaithon-ane-layers-test-{pid()}")
    let builder = __prim__.graph_new()
    let x = __prim__.graph_input(builder, [1, 1])
    let program = CoreMLProgram.of(builder, [x], [__prim__.graph_unary(builder, x, 0)])
    __prim__.graph_free(builder)
    if program is null { return false }
    program.free()
    return true
}

fn random(shape: list[int], seed: int) -> Tensor {
    let made = Tensor(shape)
    made.buffer().fill_uniform(-1.0, 1.0, seed)
    return made
}

fn tokens(rows: int, vocab: int) -> Tensor {
    return Tensor([rows, 1], [float((i * 7 + 3) % vocab) for i in 0..rows])
}

fn assert_devices_agree(model: Sequential, x: Tensor, what: str) -> void {
    let want = model.predict(x, device: "gpu")
    let full = model.predict(x, device: "cpu")
    let half = model.predict(x, device: "ane")
    gpu.synchronize()
    assert_eq(full.shape, want.shape, f"{what}: the exported program answers in the GPU's shape")
    assert_lt(relative_error([full], [want]), 1.0e-5, f"{what}: full precision matches the GPU")
    assert_lt(relative_error([half], [want]), TOLERANCE, f"{what}: half precision is within tolerance")
    want.free()
    full.free()
    half.free()
}

fn transformer(vocab: int, dim: int, heads: int, causal: bool) -> Sequential {
    return Sequential([
        Embedding(vocab, dim),
        PositionalEmbedding(256, dim),
        LayerNorm(),
        MultiHeadAttention(dim, heads: heads, causal: causal),
        LayerNorm(),
        Dense(dim * 2, activation: Activation.Gelu),
        Dense(dim),
        MultiHeadAttention(dim, heads: heads, causal: causal),
        Dense(vocab, activation: Activation.Softmax),
    ])
}

fn test_a_transformer_exports_and_matches_the_gpu() -> void {
    if not here() { return }
    for causal in [false, true] {
        let model = transformer(50, 32, 4, causal)
        model.build(1)
        for rows in [1, 16, 37] {
            assert_devices_agree(model, tokens(rows, 50), f"causal {causal}, {rows} tokens")
        }
        model.free()
    }
}

fn test_a_wide_vocabulary_is_looked_up_exactly_in_half_precision() -> void {
    if not here() { return }
    let model = Sequential([Embedding(5000, 8), Dense(3)])
    model.build(1)
    let x = Tensor([4, 1], [4999.0, 2049.0, 3001.0, 7.0])
    assert_devices_agree(model, x, "a vocabulary past what half precision counts")
    model.free()
}

fn image_model(layers: list[any], side: int, channels: int) -> Sequential {
    let model = Sequential(layers)
    model.compile(loss: SparseCategoricalCrossentropy(from_logits: true))
    model.evaluate(Dataset(random([4, side, side, channels], 3), Tensor.zeros([4])), batch_size: 4)
    return model
}

fn test_residual_blocks_and_group_norms_export() -> void {
    if not here() { return }
    let model = image_model([
        Conv2d(8, 3, padding: 1, activation: Activation.Relu),
        GroupNorm2d(4),
        ResBlock(8),
        ResBlock(16, stride: 2),
        GroupNorm2d(2),
        Flatten(),
        Dense(5),
    ], 12, 3)
    assert_devices_agree(model, random([4, 12 * 12 * 3], 11), "residual")
    model.free()
}
