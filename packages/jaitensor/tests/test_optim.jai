#: The optimizers, one parameter at a time: momentum, moments, and the settings buffer.
import jaitensor as jt
import std.gpu as gpu
import std.math
from std.test import assert_eq, assert_throws
from jaitensor import Dataset, Layer, Optimizer, Tensor
from jaitensor.compiled import compiled_step_allowed, set_compiled_step
from jaitensor.host import set_host_route
from jaitensor.optimizers import float32_bits

fn rows_that_carry_their_class(samples: int, width: int, classes: int) -> Dataset {
    var features: list[float] = []
    var labels: list[float] = []
    var seed = 17
    for sample in 0..samples {
        let kind = sample % classes
        for slot in 0..width {
            seed = (seed * 1103515245 + 12345) % 2147483648
            let signal = if slot % classes == kind { 1.0 } else { 0.0 }
            features.push(signal + float(seed % 100) * 0.002)
        }
        labels.push(float(kind))
    }
    return Dataset(jt.Tensor([samples, width], features), jt.Tensor([samples], labels))
}

#: Fitting one epoch at a time trains the same model as fitting them together.
#:
#: Every `fit` prepares the optimiser's state, and preparing it asked for the
#: state of a plain descent -- which, for a model trained with Adam, is a state
#: of the wrong kind, so it was thrown away and made again from rest. Every
#: second `fit` started Adam over: moments zeroed, step count back to one, the
#: bias correction re-applied. A training loop that fits an epoch at a time,
#: to evaluate or save between them, trained a different model from one that
#: did not, and nothing said so. The static path, the fused forward-backward
#: path and the autograd path all prepare state this way.
fn test_fitting_epoch_by_epoch_keeps_the_optimiser_state() -> void {
    if not jt.is_available() { return }
    let host_was = set_host_route(0)
    defer { set_host_route(host_was) }
    let was = compiled_step_allowed()
    set_compiled_step(false)
    defer { set_compiled_step(was) }
    #: Static (two narrow hidden layers), fused forward-backward (one wide
    #: one) and autograd (a normalisation), each with Adam and with momentum.
    for shape in ["static", "fused", "autograd"] {
        for name in ["adam", "momentum"] {
            var traces: list[list[float]] = []
            for epoch_at_a_time in [false, true] {
                let data = rows_that_carry_their_class(64, 16, 4)
                let layers: list[Layer] = if shape == "fused" {
                    [jt.Dense(256, activation: jt.Activation.Relu), jt.Dense(4, activation: jt.Activation.Softmax)]
                } elif shape == "autograd" {
                    [jt.Dense(16, activation: jt.Activation.Relu), jt.LayerNorm(), jt.Dense(4, activation: jt.Activation.Softmax)]
                } else {
                    [jt.Dense(16, activation: jt.Activation.Relu), jt.Dense(8, activation: jt.Activation.Relu), jt.Dense(4, activation: jt.Activation.Softmax)]
                }
                let model = jt.Sequential(layers)
                let optimizer: Optimizer = if name == "adam" {
                    jt.Adam(learning_rate: 0.01)
                } else {
                    jt.SGD(learning_rate: 0.05, momentum: 0.9)
                }
                model.compile(optimizer: optimizer, loss: jt.SparseCategoricalCrossentropy())
                var trace: list[float] = []
                if epoch_at_a_time {
                    for _epoch in 0..3 {
                        let history = model.fit(
                            data,
                            epochs: 1,
                            batch_size: 16,
                            verbose: false,
                            plot_path: null
                        )
                        trace.push(history.loss[0])
                    }
                } else {
                    let history = model.fit(
                        data,
                        epochs: 3,
                        batch_size: 16,
                        verbose: false,
                        plot_path: null
                    )
                    trace.extend(history.loss)
                }
                let want = if shape == "fused" { "fused-mlp" } else { shape }
                assert model.training_route() == want, f"{shape} took {model.training_route()}"
                traces.push(trace)
                model.free()
                data.free()
            }
            for index in 0..3 {
                assert math.fabs(traces[1][index] - traces[0][index]) < 1e-5, f"{shape} {name} epoch {index}: {traces[1]} against {traces[0]}"
            }
        }
    }
}

#: Three steps of an optimizer on one three-element parameter, from the same
#: gradients the PyTorch references below were computed with (float64).
fn three_steps(optimizer: Optimizer) -> list[float] {
    let parameter = jt.Tensor([3], [1.0, -2.0, 0.5], requires_grad: true)
    let gradients = [[0.5, -1.0, 2.0], [0.25, 0.75, -1.5], [-0.5, 0.1, 0.3]]
    for values in gradients {
        let gradient = jt.Tensor([3], values)
        parameter.grad = gradient
        optimizer.step([parameter])
        gradient.free()
    }
    parameter.grad = null
    let landed = parameter.download()
    parameter.free()
    return landed
}

fn assert_close(got: list[float], want: list[float], tolerance: float, what: str) -> void {
    assert got.len() == want.len(), f"{what}: {got.len()} values, expected {want.len()}"
    for (index, value) in want.enumerate() {
        assert math.fabs(got[index] - value) <= tolerance, f"{what}[{index}]: {got[index]} against torch {value}"
    }
}

#: `clip_grad_norm` against `torch.nn.utils.clip_grad_norm_`: the norm is over
#: every gradient as one vector, the returned norm is the one before
#: clipping, and gradients already inside the bound are left alone.
fn test_clip_grad_norm_matches_torch() -> void {
    if not jt.is_available() { return }
    let a = jt.Tensor([3], [0.0, 0.0, 0.0], requires_grad: true)
    let b = jt.Tensor([2], [0.0, 0.0], requires_grad: true)
    let unused = jt.Tensor([2], [0.0, 0.0], requires_grad: true)
    let grad_a = jt.Tensor([3], [3.0, -4.0, 1.0])
    let grad_b = jt.Tensor([2], [2.0, 0.5])
    a.grad = grad_a
    b.grad = grad_b
    let norm = jt.clip_grad_norm([a, unused, b], 1.5)
    assert math.fabs(norm.download()[0] - 5.5) < 1e-5
    norm.free()
    assert_close(
        grad_a.download(),
        [0.8181816694215147, -1.0909088925620196, 0.2727272231405049],
        1e-6,
        "a"
    )
    assert_close(grad_b.download(), [0.5454544462810098, 0.13636361157025245], 1e-6, "b")
    grad_a.upload([0.3, -0.4, 0.1])
    grad_b.upload([0.2, 0.05])
    let inside = jt.clip_grad_norm([a, b], 1.5)
    assert math.fabs(inside.download()[0] - 0.55) < 1e-6
    inside.free()
    assert_close(grad_a.download(), [0.3, -0.4, 0.1], 1e-7, "a inside")
    assert_close(grad_b.download(), [0.2, 0.05], 1e-7, "b inside")
    let _bound = assert_throws(ValueError, || jt.clip_grad_norm([a], 0.0))
    let _nan_bound = assert_throws(ValueError, || jt.clip_grad_norm([a], math.NAN))
    a.free()
    b.free()
    unused.free()
}

fn schedule_through_the_trait(optimizer: Optimizer, learning_rate: float) -> void {
    optimizer.set_learning_rate(learning_rate)
}

#: `one_cycle_lr` against `torch.optim.lr_scheduler.OneCycleLR` (cosine, two
#: phases, its default divisors), read before each step.
fn test_one_cycle_lr_matches_torch() -> void {
    let torch_lrs = [
        0.008000000000000007,
        0.026334368540005065,
        0.07433436854000505,
        0.13366563145999494,
        0.18166563145999495,
        0.2,
        0.19749280124701749,
        0.19009692640269477,
        0.17818323551421,
        0.1623491307899526,
        0.14338860035826018,
        0.12225240438725786,
        0.1000004,
        0.07774839561274215,
        0.056612199641739844,
        0.0376516692100474,
        0.021817564485790017,
        0.009903873597305258,
        0.002507998752982511,
        8e-07,
    ]
    for (step, want) in torch_lrs.enumerate() {
        let got = jt.one_cycle_lr(step, 20, 0.2)
        assert math.fabs(got - want) < 1e-12, f"step {step}: {got} against torch {want}"
    }
    let steps = [0, 1, 1000, 2931, 2932, 2933, 5000, 11728, 11729]
    let long = [
        0.016000000000000014,
        0.016000110253183875,
        0.11609708476489422,
        0.3999999724367021,
        0.39999999681199155,
        0.39999997130792453,
        0.34787414387959736,
        1.6127520337131734e-06,
        1.6e-06,
    ]
    for (index, step) in steps.enumerate() {
        let got = jt.one_cycle_lr(step, 11730, 0.4, pct_start: 0.25)
        assert math.fabs(got - long[index]) < 1e-12, f"step {step}: {got} against torch {long[index]}"
    }
    let _past = assert_throws(ValueError, || jt.one_cycle_lr(21, 20, 0.1))
}
