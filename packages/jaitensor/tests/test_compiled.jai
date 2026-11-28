#: A whole training step compiled to one graph, against running it an
#: operation at a time.
#:
#: The compiled step is only worth having if it trains the same model; these
#: hold it to the eager path's own numbers rather than to a remembered table.
import jaitensor as jt
import std.gpu as gpu
import std.math
from std.random import Random
from std.test import assert_eq, assert_near, assert_true
from jaitensor import Dataset, Optimizer, Sequential, Tensor
from jaitensor.compiled import compile_step, compiled_step_allowed, refusal
from jaitensor.compiled import set_compiled_step, set_flat_policy
from jaitensor.host import set_host_route
from jaitensor.layers import Activation, AvgPool2d, Conv2d, Dense, Embedding, Flatten, Layer
from jaitensor.layers import LayerNorm, MaxPool2d
from jaitensor.losses import SparseCategoricalCrossentropy
from jaitensor.optimizers import SGD, prepare_state

let BATCH = 16
let SIDE = 8
let CHANNELS = 3
let CLASSES = 5
let RATE = 0.05

fn convolutional(seed: int) -> list[Layer] {
    let rng = Random.with_seed(seed)
    let layers: list[Layer] = [
        Conv2d(
            6,
            3,
            padding: 1,
            in_channels: CHANNELS,
            activation: Activation.Relu
        ),
        MaxPool2d(2),
        Flatten(),
        Dense(CLASSES, activation: Activation.Linear),
    ]
    var current = [SIDE, SIDE, CHANNELS]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    return layers
}

fn batch() -> tuple[Tensor, Tensor] {
    let x = Tensor([BATCH, SIDE, SIDE, CHANNELS])
    x.buffer().fill_uniform(-1.0, 1.0, 3)
    var labels: list[float] = []
    for index in 0..BATCH { labels.push(float(index % CLASSES)) }
    return (x, Tensor([BATCH], labels))
}

fn eager_steps(layers: list[Layer], x: Tensor, y: Tensor, steps: int) -> list[Tensor] {
    let loss = SparseCategoricalCrossentropy(from_logits: true)
    let optimizer = SGD(learning_rate: RATE)
    var params: list[Tensor] = []
    for layer in layers {
        for param in layer.parameters() { params.push(param) }
    }
    prepare_state(params, optimizer.settings())
    for _step in 0..steps {
        var carried = x
        for layer in layers { carried = layer.forward(carried) }
        loss.forward(carried, y).backward()
        optimizer.step(params)
        for param in params { param.grad = null }
    }
    return params
}

#: Twelve steps of each, from the same start, must land in the same place.
fn test_a_compiled_step_trains_what_the_eager_one_trains() -> void {
    if not gpu.is_available() { return }
    let (x, y) = batch()
    let compiled_layers = convolutional(5)
    let step = compile_step(compiled_layers, [BATCH, SIDE, SIDE, CHANNELS], CLASSES, RATE)
    assert_true(step is not null, f"would not compile: {refusal()}")
    for _iteration in 0..12 { step.run(x, y) }
    step.settle()

    let eager = eager_steps(convolutional(5), x, y, 12)
    assert_eq(step.params.len(), eager.len())
    for (index, param) in step.params.enumerate() {
        let got = param.download()
        let want = eager[index].download()
        assert_eq(got.len(), want.len(), f"parameter {index} came out the wrong size")
        for slot in 0..got.len() {
            assert_near(got[slot], want[slot], 1e-5, f"parameter {index} slot {slot}")
        }
    }
    step.free()
}

#: The loss the compiled step reports is the loss the eager path computes.
fn test_a_compiled_step_reports_the_same_loss() -> void {
    if not gpu.is_available() { return }
    let (x, y) = batch()
    let layers = convolutional(5)
    #: A rate of zero, so the step reports the loss without moving anything.
    let step = compile_step(layers, [BATCH, SIDE, SIDE, CHANNELS], CLASSES, 0.0)
    assert_true(step is not null, f"would not compile: {refusal()}")
    let reported = step.run(x, y)

    var carried = x
    for layer in convolutional(5) { carried = layer.forward(carried) }
    let want = SparseCategoricalCrossentropy(from_logits: true).forward(carried, y).download()[0]
    assert_near(reported, want, 1e-5)
    step.free()
}

#: A model with a layer the step cannot express keeps the ordinary path, and
#: says which one stopped it rather than failing silently.
fn test_a_model_it_cannot_express_is_refused_with_a_reason() -> void {
    if not gpu.is_available() { return }
    let rng = Random.with_seed(1)
    let layers: list[Layer] = [
        Flatten(),
        Embedding(4, 4),
        Dense(CLASSES, activation: Activation.Linear),
    ]
    var current = [SIDE, SIDE, CHANNELS]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    let step = compile_step(layers, [BATCH, SIDE, SIDE, CHANNELS], CLASSES, RATE)
    assert_true(step is null, "a layer it cannot express should have been refused")
    let why = refusal()
    assert_true(why is not null, "a refusal should say why")
}

#: `Sequential.fit` takes the compiled path for a model that allows it, and one
#: step of it lands where a step done by hand lands.
#:
#: One step rather than many on purpose. The two orderings of float32 drift
#: apart over an epoch once a ReLU is deciding which side of zero a value falls
#: on, which is a property of the arithmetic and not a fault in either.
#: Several epochs, not one step, and a normalisation sitting a long way from
#: zero.
#:
#: A step is a weak thing to compare: the two paths start from the same
#: weights, so a difference has one step to show itself in and rounding hides
#: it. Over five epochs it compounds instead. The features are offset by five
#: hundred on purpose -- that is the regime where the normalisation's
#: backward used to work the spread out as `E[x^2] - E[x]^2` and lose every
#: digit of it, which the eager path would have felt and the graph would not.
fn test_the_two_paths_agree_over_several_epochs() -> void {
    if not gpu.is_available() { return }
    let samples = 128
    let width = 24
    var features: list[float] = []
    var labels: list[float] = []
    var seed = 31
    for _sample in 0..samples {
        seed = (seed * 1103515245 + 12345) % 2147483648
        let kind = seed % 3
        for _slot in 0..width {
            seed = (seed * 1103515245 + 12345) % 2147483648
            features.push(500.0 + float(kind) * 2.0 + float(seed % 100) / 50.0)
        }
        labels.push(float(kind))
    }

    #: Put the setting back however it was found, or every test after this
    #: one runs on whichever path this one happened to finish with.
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    var seen: list[list[float]] = []
    for compiled in [true, false] {
        let model = jt.Sequential(
            [
                Dense(32, activation: Activation.Relu),
                LayerNorm(),
                Dense(16, activation: Activation.Relu),
                Dense(3, activation: Activation.Softmax),
            ]
        )
        model.compile(optimizer: SGD(learning_rate: 0.05), loss: SparseCategoricalCrossentropy())
        set_compiled_step(compiled)
        let history = model.fit(
            jt.Dataset(Tensor([samples, width], features), Tensor([samples], labels)),
            epochs: 5,
            batch_size: 32,
            verbose: false,
            plot_path: null
        )
        for value in history.loss { assert_true(math.is_finite(value), f"loss {value}") }
        seen.push(history.loss)
        model.free()
    }
    for (index, value) in seen[0].enumerate() { assert_near(value, seen[1][index], 1e-5) }
    #: And it has to be learning, or two flat lines would agree for nothing.
    assert_true(seen[0][4] < seen[0][0])
}

fn test_fit_takes_the_compiled_path_and_agrees_for_a_step() -> void {
    if not gpu.is_available() { return }
    let samples = 32
    var pixels: list[float] = []
    for index in 0..samples * SIDE * SIDE * CHANNELS {
        pixels.push(float(index * 37 % 211 - 105) * 0.01)
    }
    var labels: list[float] = []
    for index in 0..samples { labels.push(float(index % CLASSES)) }
    let features = Tensor([samples, SIDE, SIDE, CHANNELS], pixels)
    let targets = Tensor([samples], labels)

    let model = jt.Sequential(
        [
            Conv2d(6, 3, padding: 1, in_channels: CHANNELS, activation: Activation.Relu),
            MaxPool2d(2),
            Flatten(),
            Dense(CLASSES, activation: Activation.Linear),
        ]
    )
    model.compile(
        optimizer: SGD(learning_rate: RATE),
        loss: SparseCategoricalCrossentropy(from_logits: true)
    )
    #: One batch, so exactly one step.
    model.fit(
        jt.Dataset(features, targets),
        epochs: 1,
        batch_size: samples,
        verbose: false,
        plot_path: null
    )
    var got: list[float] = []
    for layer in model.layers {
        for param in layer.parameters() {
            for value in param.download() { got.push(value) }
        }
    }

    #: The same model built the same way, stepped by hand.
    let byhand = jt.Sequential(
        [
            Conv2d(
                6,
                3,
                padding: 1,
                in_channels: CHANNELS,
                activation: Activation.Relu
            ),
            MaxPool2d(2),
            Flatten(),
            Dense(CLASSES, activation: Activation.Linear),
        ]
    )
    #: Built the way `Sequential` builds, so the two start from the same
    #: weights, then stepped by hand rather than through `fit`.
    let rng = Random.with_seed(7)
    var current = [SIDE, SIDE, CHANNELS]
    for layer in byhand.layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    let eager = eager_steps(byhand.layers, features, targets, 1)
    var want: list[float] = []
    for param in eager {
        for value in param.download() { want.push(value) }
    }

    assert_eq(got.len(), want.len(), "the two paths trained different parameter counts")
    assert_true(got.len() > 0, "the model trained no parameters")
    for index in 0..got.len() { assert_near(got[index], want[index], 1e-5, f"weight {index}") }
}

#: Every activation the step claims to express gives what the layer gives.
#:
#: `activation_code` reports Gelu, Silu and LeakyRelu as linear, because the
#: layers apply those after the affine part rather than inside it. A step built
#: from that code alone would quietly train a different model, so this holds
#: each one against the layer's own forward.
fn test_every_expressible_activation_matches_the_layer() -> void {
    if not gpu.is_available() { return }
    for activation in [
        Activation.Linear,
        Activation.Relu,
        Activation.Sigmoid,
        Activation.Tanh,
        Activation.Silu,
        Activation.LeakyRelu,
        Activation.Gelu,
    ] {
        let rng = Random.with_seed(9)
        let layers: list[Layer] = [Flatten(), Dense(CLASSES, activation: activation)]
        var current = [SIDE, SIDE, CHANNELS]
        for layer in layers {
            layer.build_from_shape(current, rng)
            current = layer.output_shape()
        }
        let (x, y) = batch()
        #: A rate of zero, so this compares the forward and nothing else.
        let step = compile_step(layers, [BATCH, SIDE, SIDE, CHANNELS], CLASSES, 0.0)
        assert_true(step is not null, f"{activation} would not compile: {refusal()}")
        let scores = Tensor([BATCH, CLASSES])
        let held = Tensor([1])
        step.step_into(x, y, scores, held)
        let got = scores.download()

        var carried = x
        for layer in layers { carried = layer.forward(carried) }
        let want = carried.download()
        for index in 0..want.len() {
            assert_near(got[index], want[index], 1e-4, f"{activation} at {index}")
        }
        step.free()
    }
}

#: Momentum, and Nesterov momentum, carried through the graph rather than left
#: to the ordinary path.
#:
#: The velocity lives in the graph as another pair of tensors, fed in and
#: produced, so a step of it has to land where the optimizer's own kernel lands.
fn test_momentum_is_carried_through_the_graph() -> void {
    if not gpu.is_available() { return }
    for nesterov in [false, true] {
        let (x, y) = batch()
        let step = compile_step(
            convolutional(5),
            [BATCH, SIDE, SIDE, CHANNELS],
            CLASSES,
            RATE,
            0.9,
            nesterov
        )
        assert_true(step is not null, f"momentum would not compile: {refusal()}")
        #: More than one step, because a velocity that is not carried looks
        #: right on the first one and wrong on every one after it.
        for _iteration in 0..4 { step.run(x, y) }
        step.settle()

        let layers = convolutional(5)
        let loss = SparseCategoricalCrossentropy(from_logits: true)
        let optimizer = SGD(learning_rate: RATE, momentum: 0.9, nesterov: nesterov)
        var params: list[Tensor] = []
        for layer in layers {
            for param in layer.parameters() { params.push(param) }
        }
        prepare_state(params, optimizer.settings())
        for _iteration in 0..4 {
            var carried = x
            for layer in layers { carried = layer.forward(carried) }
            loss.forward(carried, y).backward()
            optimizer.step(params)
            for param in params { param.grad = null }
        }

        for (index, param) in step.params.enumerate() {
            let got = param.download()
            let want = params[index].download()
            for slot in 0..got.len() {
                assert_near(got[slot], want[slot], 1e-4, f"nesterov {nesterov} parameter {index}")
            }
        }
        step.free()
    }
}

#: Adam, with its two moments and its bias correction, carried through the
#: graph rather than left to the optimizer's own kernel.
#:
#: The correction divides by what each moment would have been had it not
#: started at rest, which depends on how many steps have been taken -- so the
#: count is carried too. Several steps, because a count that does not advance
#: looks right on the first and wrong after.
fn test_adam_is_carried_through_the_graph() -> void {
    if not gpu.is_available() { return }
    let (x, y) = batch()
    let rate = 0.01
    let step = compile_step(
        convolutional(5),
        [BATCH, SIDE, SIDE, CHANNELS],
        CLASSES,
        rate,
        adam: true
    )
    assert_true(step is not null, f"adam would not compile: {refusal()}")
    for _iteration in 0..5 { step.run(x, y) }
    step.settle()

    let layers = convolutional(5)
    let loss = SparseCategoricalCrossentropy(from_logits: true)
    let optimizer = jt.Adam(learning_rate: rate)
    var params: list[Tensor] = []
    for layer in layers {
        for param in layer.parameters() { params.push(param) }
    }
    prepare_state(params, optimizer.settings())
    for _iteration in 0..5 {
        var carried = x
        for layer in layers { carried = layer.forward(carried) }
        loss.forward(carried, y).backward()
        optimizer.step(params)
        for param in params { param.grad = null }
    }

    for (index, param) in step.params.enumerate() {
        let got = param.download()
        let want = params[index].download()
        for slot in 0..got.len() {
            assert_near(got[slot], want[slot], 1e-4, f"parameter {index} slot {slot}")
        }
    }
    step.free()
}

#: A batch cut out of a bigger tensor has to train on its own rows.
#:
#: The graph is handed a device buffer, and a slice is that buffer with an
#: origin. Binding it from the start instead trains on the first batch of the
#: epoch every time -- the reported loss still falls, because it really is
#: fitting the rows it keeps being shown, so nothing looks wrong until the
#: model is asked about the rest of the data.
fn test_a_compiled_step_reads_the_slice_it_was_given() -> void {
    if not gpu.is_available() { return }
    let width = 16
    let rng = Random.with_seed(4)
    var rows: list[float] = []
    for index in 0..2 * BATCH * width { rows.push(rng.next_float() * 2.0 - 1.0) }
    let pool = Tensor([2 * BATCH, width], rows)
    defer { pool.free() }
    var answers: list[float] = []
    for index in 0..BATCH { answers.push(float(index % CLASSES)) }
    let y = Tensor([BATCH], answers)
    defer { y.free() }

    #: The same rows twice: once as a window into `pool`, once on their own.
    let second = pool.view(BATCH * width, [BATCH, width])
    defer { second.free() }
    var copied: list[float] = []
    for slot in 0..BATCH * width { copied.push(rows[BATCH * width + slot]) }
    let alone = Tensor([BATCH, width], copied)
    defer { alone.free() }

    let through_view = losses_from(dense_only(6), second, y, [BATCH, width])
    let on_its_own = losses_from(dense_only(6), alone, y, [BATCH, width])
    assert_eq(through_view.len(), on_its_own.len())
    for index in 0..through_view.len() {
        assert_near(
            through_view[index],
            on_its_own[index],
            1e-5,
            f"step {index} read different rows through the view"
        )
    }
}

fn dense_only(seed: int) -> list[Layer] {
    let rng = Random.with_seed(seed)
    let layers: list[Layer] = [
        Dense(12, activation: Activation.Relu),
        Dense(CLASSES, activation: Activation.Linear),
    ]
    var current = [16]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    return layers
}

fn losses_from(layers: list[Layer], x: Tensor, y: Tensor, shape: list[int]) -> list[float] {
    let step = compile_step(layers, shape, CLASSES, RATE)
    assert_true(step is not null, f"would not compile: {refusal()}")
    var seen: list[float] = []
    for _iteration in 0..4 { seen.push(step.run(x, y)) }
    step.free()
    return seen
}

#: Normalisation and average pooling belong on the compiled path too, and a
#: model built from them has to train where the eager one trains.
fn test_a_compiled_step_expresses_normalisation_and_average_pooling() -> void {
    if not gpu.is_available() { return }
    let (x, y) = batch()
    defer { x.free() }
    defer { y.free() }
    let step = compile_step(wider(5), [BATCH, SIDE, SIDE, CHANNELS], CLASSES, RATE)
    assert_true(step is not null, f"would not compile: {refusal()}")
    for _iteration in 0..8 { step.run(x, y) }
    step.settle()

    let eager = wider(5)
    let want = eager_steps(eager, x, y, 8)
    assert_eq(step.params.len(), want.len())
    for (index, param) in step.params.enumerate() {
        let got = param.download()
        let expected = want[index].download()
        for slot in 0..got.len() {
            assert_near(got[slot], expected[slot], 1e-4, f"parameter {index} slot {slot}")
        }
    }
    step.free()
}

#: A pool that pads is a different pool, and the step has to say so.
fn test_a_compiled_pool_keeps_its_padding() -> void {
    if not gpu.is_available() { return }
    let (x, y) = batch()
    defer { x.free() }
    defer { y.free() }
    let step = compile_step(padded(5), [BATCH, SIDE, SIDE, CHANNELS], CLASSES, RATE)
    assert_true(step is not null, f"would not compile: {refusal()}")
    for _iteration in 0..6 { step.run(x, y) }
    step.settle()

    let want = eager_steps(padded(5), x, y, 6)
    for (index, param) in step.params.enumerate() {
        let got = param.download()
        let expected = want[index].download()
        for slot in 0..got.len() {
            assert_near(got[slot], expected[slot], 1e-4, f"parameter {index} slot {slot}")
        }
    }
    step.free()
}

fn wider(seed: int) -> list[Layer] {
    let rng = Random.with_seed(seed)
    let layers: list[Layer] = [
        Conv2d(
            6,
            3,
            padding: 1,
            in_channels: CHANNELS,
            activation: Activation.Relu
        ),
        AvgPool2d(2),
        Flatten(),
        LayerNorm(),
        Dense(CLASSES, activation: Activation.Linear),
    ]
    var current = [SIDE, SIDE, CHANNELS]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    return layers
}

fn padded(seed: int) -> list[Layer] {
    let rng = Random.with_seed(seed)
    let layers: list[Layer] = [
        Conv2d(
            6,
            3,
            padding: 1,
            in_channels: CHANNELS,
            activation: Activation.Relu
        ),
        MaxPool2d(3, stride: 2, padding: 1),
        Flatten(),
        Dense(CLASSES, activation: Activation.Linear),
    ]
    var current = [SIDE, SIDE, CHANNELS]
    for layer in layers {
        layer.build_from_shape(current, rng)
        current = layer.output_shape()
    }
    return layers
}

#: Models built at random, compiled, and held against the eager path.
#:
#: The hand-written cases above each pin one thing. What they cannot cover is
#: the combinations: a step is refused or expressed layer by layer, and a layer
#: that comes out wrong only in company is exactly the kind of thing that
#: reaches a model and not a test. An earlier bug had this shape -- dense layers
#: read their activation from `activation_code`, which reports Gelu, Silu and
#: LeakyRelu as linear, so those three were silently dropped from the graph and
#: the step trained a different model without saying so.
#:
#: Seeded, so a failure names the model that produced it.
fn test_models_put_together_at_random_train_where_the_eager_ones_do() -> void {
    if not gpu.is_available() { return }
    let (x, y) = batch()
    defer { x.free() }
    defer { y.free() }
    for seed in 1..9 {
        let step = compile_step(improvised(seed), [BATCH, SIDE, SIDE, CHANNELS], CLASSES, RATE)
        assert_true(step is not null, f"model {seed} would not compile: {refusal()}")
        for _iteration in 0..4 { step.run(x, y) }
        step.settle()

        let want = eager_steps(improvised(seed), x, y, 4)
        assert_eq(step.params.len(), want.len(), f"model {seed} has a different parameter count")
        for (index, param) in step.params.enumerate() {
            let got = param.download()
            let expected = want[index].download()
            for slot in 0..got.len() {
                assert_near(
                    got[slot],
                    expected[slot],
                    2e-4,
                    f"model {seed}, parameter {index}, slot {slot}"
                )
            }
        }
        step.free()
    }
}

#: A stack drawn from what the step claims to express: convolutions and pools
#: while the shape is still an image, then a flatten, then the rest.
fn improvised(seed: int) -> list[Layer] {
    let rng = Random.with_seed(seed)
    let choices = [
        Activation.Linear,
        Activation.Relu,
        Activation.Gelu,
        Activation.Silu,
        Activation.Tanh,
        Activation.Sigmoid,
        Activation.LeakyRelu,
    ]
    var layers: list[Layer] = []
    let convolutions = 1 + int(rng.next_float() * 2.0)
    for index in 0..convolutions {
        let filters = 4 + int(rng.next_float() * 5.0)
        let padded = rng.next_float() < 0.6
        layers.push(Conv2d(filters, 3, padding: if padded {
            1
        } else {
            0
        }, in_channels: if index == 0 {
            CHANNELS
        } else {
            0
        }, activation: choices[int(rng.next_float() * float(choices.len()))]))
        if rng.next_float() < 0.6 {
            if rng.next_float() < 0.5 {
                layers.push(MaxPool2d(2))
            } else {
                layers.push(AvgPool2d(2))
            }
        }
    }
    layers.push(Flatten())
    if rng.next_float() < 0.5 { layers.push(LayerNorm()) }
    if rng.next_float() < 0.6 {
        layers.push(
            Dense(
                6 + int(rng.next_float() * 7.0),
                activation: choices[int(rng.next_float() * float(choices.len()))]
            )
        )
    }
    layers.push(Dense(CLASSES, activation: Activation.Linear))

    var current = [SIDE, SIDE, CHANNELS]
    let builder = Random.with_seed(seed + 100)
    for layer in layers {
        layer.build_from_shape(current, builder)
        current = layer.output_shape()
    }
    return layers
}

#: The step still trains when its products are worked out in half precision.
#:
#: Every other test here runs with mixed precision off, which is what lets them
#: hold the compiled step to 1e-5 of the eager one. That leaves the narrowed
#: path -- the one a benchmark and a real training run both take -- covered by
#: nothing, so this trains the same model both ways and holds the two together
#: loosely: half precision moves the loss, and it must not move it much.
fn test_a_narrowed_step_trains_where_the_wide_one_does() -> void {
    if not gpu.is_available() { return }
    let (x, y) = batch()
    defer { x.free() }
    defer { y.free() }

    let wide = compile_step(convolutional(5), [BATCH, SIDE, SIDE, CHANNELS], CLASSES, RATE)
    assert_true(wide is not null, f"would not compile: {refusal()}")
    var wide_first = 0.0
    var wide_last = 0.0
    for step in 0..10 {
        let value = wide.run(x, y)
        if step == 0 { wide_first = value }
        wide_last = value
    }
    wide.free()

    jt.set_matmul_precision("fp16")
    let narrow = compile_step(convolutional(5), [BATCH, SIDE, SIDE, CHANNELS], CLASSES, RATE)
    assert_true(narrow is not null, f"would not compile narrowed: {refusal()}")
    var narrow_first = 0.0
    var narrow_last = 0.0
    for step in 0..10 {
        let value = narrow.run(x, y)
        if step == 0 { narrow_first = value }
        narrow_last = value
    }
    narrow.free()
    jt.set_matmul_precision("fp32")

    assert_near(narrow_first, wide_first, 1e-2, "the first loss should barely move")
    assert_true(narrow_last < narrow_first, "the narrowed step has to be learning")
    assert_near(
        narrow_last,
        wide_last,
        math.fabs(wide_last) * 0.05 + 1e-3,
        "ten narrowed steps should land within a few percent of ten wide ones"
    )
}

#: A flat set a dense model can actually fit: each row carries its class.
fn learnable_rows(samples: int, width: int, classes: int, seed: int) -> Dataset {
    let rng = Random.with_seed(seed)
    var features: list[float] = []
    var labels: list[float] = []
    for sample in 0..samples {
        let kind = sample % classes
        for slot in 0..width {
            let signal = if slot % classes == kind { 1.0 } else { 0.0 }
            features.push(signal + (rng.next_float() - 0.5) * 0.2)
        }
        labels.push(float(kind))
    }
    return Dataset(Tensor([samples, width], features), Tensor([samples], labels))
}

fn optimizer_named(name: str) -> Optimizer {
    if name == "adam" { return jt.Adam(learning_rate: 0.01) }
    if name == "momentum" { return SGD(learning_rate: 0.05, momentum: 0.9) }
    return SGD(learning_rate: 0.1)
}

#: A dense model on flat rows trains through the compiled step, and lands
#: where the static path does, epoch after epoch.
#:
#: The step used to be tried only for images, so this model -- two hidden
#: layers, nothing the hand-fused kernels take -- always fell to the static
#: path. Several epochs, and every optimiser, because the compiled step carries
#: momentum and Adam's moments itself: state that is not carried looks right
#: for one step and wrong for every one after.
fn test_a_flat_dataset_trains_through_the_compiled_step_and_agrees() -> void {
    if not gpu.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    let policy = set_flat_policy(2)
    defer { set_flat_policy(policy) }
    for name in ["sgd", "momentum", "adam"] {
        var seen: list[list[float]] = []
        for compiled in [true, false] {
            set_compiled_step(compiled)
            let data = learnable_rows(128, 20, 4, 9)
            let model = jt.Sequential(
                [
                    Dense(32, activation: Activation.Relu),
                    Dense(16, activation: Activation.Relu),
                    Dense(4, activation: Activation.Softmax),
                ]
            )
            model.compile(optimizer: optimizer_named(name), loss: SparseCategoricalCrossentropy())
            let history = model.fit(
                data,
                epochs: 6,
                batch_size: 32,
                verbose: false,
                plot_path: null
            )
            let want = if compiled { "compiled" } else { "static" }
            assert_eq(model.training_route(), want, f"{name} took the wrong path")
            for value in history.loss { assert_true(math.is_finite(value), f"{name} loss {value}") }
            seen.push(history.loss)
            model.free()
            data.free()
        }
        for (index, value) in seen[0].enumerate() {
            assert_near(value, seen[1][index], 1e-4, f"{name} epoch {index}")
        }
        assert_true(seen[0][5] < seen[0][0] * 0.5, f"{name} is not learning: {seen[0]}")
    }
}

#: Evaluating between fits must not throw the compiled step away.
#:
#: `evaluate` prepared the model as `fit` does, and that built a compiled step
#: for whatever batch size it was asked to evaluate at -- freeing the one
#: training had, and with it every moment Adam had accumulated. The next fit
#: then started Adam over from rest: a different model from fitting straight
#: through, with nothing to say so.
fn test_evaluate_between_fits_keeps_the_optimiser_state() -> void {
    if not gpu.is_available() { return }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    set_compiled_step(true)
    var traces: list[list[float]] = []
    for interrupted in [false, true] {
        #: Pictures, so the step is compiled whatever the flat rule says.
        let rows = learnable_rows(64, 20, 4, 3)
        let data = Dataset(rows.features.view(0, [64, 5, 4, 1]), rows.labels.view(0, [64]))
        let model = jt.Sequential(
            [
                Flatten(),
                Dense(24, activation: Activation.Relu),
                Dense(12, activation: Activation.Relu),
                Dense(4, activation: Activation.Softmax),
            ]
        )
        model.compile(
            optimizer: jt.Adam(learning_rate: 0.01),
            loss: SparseCategoricalCrossentropy()
        )
        var trace: list[float] = []
        for _round in 0..3 {
            let history = model.fit(
                data,
                epochs: 1,
                batch_size: 16,
                verbose: false,
                plot_path: null
            )
            trace.push(history.loss[0])
            if interrupted { model.evaluate(data, batch_size: 8) }
        }
        assert_eq(model.training_route(), "compiled")
        traces.push(trace)
        model.free()
        rows.free()
    }
    for index in 0..traces[0].len() {
        assert_near(traces[1][index], traces[0][index], 1e-5, f"fit {index} after an evaluate")
    }
}

#: A short last batch is trained, not dropped. The step is built for one
#: batch size, so that batch goes through the ordinary path -- a hundred rows
#: at a batch of thirty-two used to leave the same four untrained every epoch,
#: and flat data stayed off the compiled step whenever its tail was large to
#: avoid that. Pictures and flat rows, plain descent, momentum and Adam: the
#: two paths have to agree batch for batch, tail included.
fn test_a_short_last_batch_is_trained_on_the_compiled_path() -> void {
    if not gpu.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    let policy = set_flat_policy(2)
    defer { set_flat_policy(policy) }
    for name in ["sgd", "momentum", "adam"] {
        for image in [false, true] {
            var seen: list[list[float]] = []
            for compiled in [true, false] {
                set_compiled_step(compiled)
                let rows = learnable_rows(100, 20, 4, 5)
                let data = if image {
                    Dataset(rows.features.view(0, [100, 5, 4, 1]), rows.labels.view(0, [100]))
                } else {
                    rows
                }
                var layers: list[Layer] = []
                if image { layers.push(Flatten()) }
                layers.push(Dense(16, activation: Activation.Relu))
                layers.push(Dense(16, activation: Activation.Relu))
                layers.push(Dense(4, activation: Activation.Softmax))
                let model = Sequential(layers)
                model.compile(
                    optimizer: optimizer_named(name),
                    loss: SparseCategoricalCrossentropy()
                )
                let history = model.fit(
                    data,
                    epochs: 3,
                    batch_size: 32,
                    verbose: false,
                    plot_path: null
                )
                assert_eq(model.training_route() == "compiled", compiled, f"{name} image {image}")
                var trace = history.loss
                trace.extend(history.accuracy)
                seen.push(trace)
                model.free()
                rows.free()
            }
            for (index, value) in seen[0].enumerate() {
                assert_near(
                    value,
                    seen[1][index],
                    1e-3,
                    f"{name} image {image} {index}: {seen[0]} against {seen[1]}"
                )
            }
        }
    }
}

#: Adam on flat rows compiles where its graph measured faster: a small model
#: with two hidden layers or more, where the step is host work and one graph
#: beats the static path's dispatches. A model with many parameters at a small
#: batch spends its step on Adam's update, a dozen graph operations a
#: parameter against one kernel, and stays static; so does a single hidden
#: layer, where the static path is lean enough to tie. Plain descent and
#: momentum add two or three operations and compile at any size.
fn test_adam_on_flat_rows_compiles_only_where_it_measured_faster() -> void {
    if not gpu.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    set_compiled_step(true)
    for (name, hidden, compiled) in [
        ("adam", [16, 16], true),
        ("adam", [512, 512], false),
        ("adam", [16], false),
        ("momentum", [512, 512], true),
        ("sgd", [16], true),
    ] {
        let data = learnable_rows(128, 20, 4, 7)
        var layers: list[Layer] = []
        for width in hidden { layers.push(Dense(width, activation: Activation.Relu)) }
        layers.push(Dense(4, activation: Activation.Softmax))
        let model = Sequential(layers)
        model.compile(optimizer: optimizer_named(name), loss: SparseCategoricalCrossentropy())
        model.fit(data, epochs: 1, batch_size: 32, verbose: false, plot_path: null)
        let route = model.training_route()
        assert_eq(route == "compiled", compiled, f"{name} {hidden} took {route}")
        model.free()
        data.free()
    }
}

#: Pictures or flat rows, built and fitted with momentum so that the step
#: carries state of its own.
fn fitted_with_a_compiled_step(image: bool) -> Sequential {
    let rows = learnable_rows(128, 20, 4, 11)
    let data = if image {
        Dataset(rows.features.view(0, [128, 5, 4, 1]), rows.labels.view(0, [128]))
    } else {
        rows
    }
    var layers: list[Layer] = []
    if image { layers.push(Flatten()) }
    layers.push(Dense(32, activation: Activation.Relu))
    layers.push(Dense(16, activation: Activation.Relu))
    layers.push(Dense(4, activation: Activation.Softmax))
    let model = jt.Sequential(layers)
    model.compile(optimizer: optimizer_named("momentum"), loss: SparseCategoricalCrossentropy())
    model.fit(data, epochs: 1, batch_size: 32, verbose: false, plot_path: null)
    assert_eq(model.training_route(), "compiled", f"image {image}")
    rows.free()
    return model
}

#: Freeing a model releases its compiled step: the step's shadow copy of
#: every parameter, the optimiser state it carries, and its plan.
#:
#: `free` released the layers and the optimiser's table and never touched the
#: step, so every model that trained through one left about eighteen buffers
#: behind -- an image model always, and since flat rows compile, any dense
#: model trained with plain descent or momentum.
fn test_freeing_a_model_releases_its_compiled_step() -> void {
    if not gpu.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    set_compiled_step(true)
    for image in [false, true] {
        fitted_with_a_compiled_step(image).free()
        gpu.synchronize()
        __prim__.gc_collect()
        let before = gpu.live_buffers()
        for _round in 0..4 {
            fitted_with_a_compiled_step(image).free()
        }
        gpu.synchronize()
        __prim__.gc_collect()
        let grown = gpu.live_buffers() - before
        assert_true(grown <= 2, f"image {image}: four freed models left {grown} buffers")
    }
}

#: Recompiling drops whatever the compiled step carried, as it drops the
#: static path's state.
#:
#: `compile` reset the optimiser's table and left the step alone. A fit after
#: compiling again with an optimiser of the same settings matched the step's
#: key and ran on with the old velocity or moments -- and Adam's step count --
#: where the static path started from rest, so the two paths trained different
#: models from that fit on.
fn test_recompiling_resets_the_state_a_compiled_step_carries() -> void {
    if not gpu.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    let policy = set_flat_policy(2)
    defer { set_flat_policy(policy) }
    for name in ["momentum", "adam"] {
        var seen: list[list[float]] = []
        for compiled in [true, false] {
            set_compiled_step(compiled)
            let data = learnable_rows(128, 20, 4, 13)
            let model = jt.Sequential(
                [
                    Dense(32, activation: Activation.Relu),
                    Dense(16, activation: Activation.Relu),
                    Dense(4, activation: Activation.Softmax),
                ]
            )
            model.compile(optimizer: optimizer_named(name), loss: SparseCategoricalCrossentropy())
            var trace = model.fit(data, epochs: 2, batch_size: 32, verbose: false, plot_path: null).loss
            model.compile(optimizer: optimizer_named(name), loss: SparseCategoricalCrossentropy())
            let after = model.fit(data, epochs: 2, batch_size: 32, verbose: false, plot_path: null)
            let want = if compiled { "compiled" } else { "static" }
            assert_eq(model.training_route(), want, name)
            trace.extend(after.loss)
            seen.push(trace)
            model.free()
            data.free()
        }
        for (index, value) in seen[0].enumerate() {
            assert_near(
                value,
                seen[1][index],
                1e-4,
                f"{name} epoch {index}: {seen[0]} against {seen[1]}"
            )
        }
    }
}

#: One model fitted in three calls, the batch size changing between them, by
#: whatever paths the rules pick; and again with the compiled step off.
fn fitted_in_three_sizes(
    name: str,
    compiled: bool,
    sizes: list[int]
) -> tuple[list[float], list[str]] {
    set_compiled_step(compiled)
    let data = learnable_rows(128, 20, 4, 17)
    let model = Sequential(
        [
            Dense(32, activation: Activation.Relu),
            Dense(16, activation: Activation.Relu),
            Dense(4, activation: Activation.Softmax),
        ]
    )
    model.compile(optimizer: optimizer_named(name), loss: SparseCategoricalCrossentropy())
    var trace: list[float] = []
    var routes: list[str] = []
    for size in sizes {
        trace.extend(
            model.fit(data, epochs: 2, batch_size: size, verbose: false, plot_path: null).loss
        )
        routes.push(model.training_route())
    }
    model.free()
    data.free()
    return (trace, routes)
}

#: The optimiser's state goes on through a change of batch size, whichever
#: path trains each fit.
#:
#: A compiled step is built for one batch size and carried its velocity or
#: moments itself, starting from rest: a fit at another size built a new step
#: and started the optimiser over, and a fit the rules sent to the static path
#: (here a batch larger than the dataset) began from whatever the static path
#: had last seen. The static path alone keeps one state throughout, so that is
#: what both have to agree with.
fn test_the_optimiser_state_survives_a_change_of_batch_size_and_path() -> void {
    if not gpu.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    for (name, policy, sizes, want) in [
        ("momentum", 2, [32, 64, 32], ["compiled", "compiled", "compiled"]),
        ("adam", 2, [32, 64, 32], ["compiled", "compiled", "compiled"]),
        ("momentum", 1, [32, 256, 32], ["compiled", "static", "compiled"]),
    ] {
        let before = set_flat_policy(policy)
        let (compiled, routes) = fitted_in_three_sizes(name, true, sizes)
        let (eager, _eager_routes) = fitted_in_three_sizes(name, false, sizes)
        set_flat_policy(before)
        assert_eq(routes, want, f"{name} {sizes}")
        for (index, value) in compiled.enumerate() {
            assert_near(
                value,
                eager[index],
                1e-4,
                f"{name} {sizes} epoch {index}: {compiled} against {eager}"
            )
        }
    }
}

#: A dataset smaller than one batch never runs a compiled step -- the epoch
#: has no full batch to give it -- so the model must not hold one and say it
#: trained through it. Pictures, because flat rows already had that rule.
fn test_a_dataset_smaller_than_a_batch_does_not_report_the_compiled_step() -> void {
    if not gpu.is_available() { return }
    let was = compiled_step_allowed()
    defer { set_compiled_step(was) }
    set_compiled_step(true)
    let rows = learnable_rows(16, 20, 4, 19)
    let data = Dataset(rows.features.view(0, [16, 5, 4, 1]), rows.labels.view(0, [16]))
    let model = Sequential(
        [
            Flatten(),
            Dense(16, activation: Activation.Relu),
            Dense(16, activation: Activation.Relu),
            Dense(4, activation: Activation.Softmax),
        ]
    )
    model.compile(optimizer: optimizer_named("momentum"), loss: SparseCategoricalCrossentropy())
    model.fit(data, epochs: 1, batch_size: 32, verbose: false, plot_path: null)
    let route = model.training_route()
    assert_true(route != "compiled", f"sixteen pictures at a batch of 32 reported {route}")
    model.free()
    rows.free()
}
