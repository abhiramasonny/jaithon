#: Keras-style sequential models trained by general autograd.
import std.gpu as gpu
import std.device as sched
from std.device import Timings
import std.gpu.host as accel
import std.json as json
from std.gpu import Buffer
from std.io import read_file, write_file
from std.random import Random
from std.time import Instant
from .data import DataLoader, Dataset
from .layers import Dense, Flatten, Layer
from .ops import add_correct_into, add_scaled_into, argmax, copy_into, softmax, warmup_kernels as warmup_ops
from .optimizers import Optimizer, SGD, host_step, reset_state, prepare_state
from .optimizers import warmup_kernels as warmup_opt
from .host import host_chain_wins
from .losses import Loss, SparseCategoricalCrossentropy, sparse_ce_with_delta, warmup_kernels as warmup_loss
from .compiled import CompiledStep, compile_step, flat_step_wanted, prefer_fused_mlp_step
from .compiled import refusal as compile_refusal, compiled_step_allowed
from .replay import REPLAY_MAX_WORK_ADAM, REPLAY_MAX_WORK_MOMENTUM, REPLAY_MAX_WORK_SGD, replay_policy
from .plan import ExecutionPlan
from .plots import save_history_plot
from .tensor import Tensor, enter_backward, leave_backward
from .amp import LossScaler
import .gemm.half as half
from .ane import DEVICES, InferenceRouter, WARM_CALLS, default_device, strict_default
from .infer import inference_program

#: How many input shapes a model keeps an exported program for; the least
#: recently used goes first.
pub let MAX_ROUTERS = 8
#: The weight bytes all of a model's held programs may share between them,
#: each holding a full- and a half-precision copy: fewer shapes are kept for
#: a model too large for `MAX_ROUTERS` of them.
pub let ROUTER_BYTES = 1024 * 1024 * 1024

#: Aggregate loss and accuracy for one pass over a dataset.
pub class Metrics {
    #: Mean sparse cross-entropy per sample.
    pub let loss: float
    #: Percentage of samples classified correctly.
    pub let accuracy: float

    #: Store aggregate loss and percentage accuracy.
    pub fn init(self, loss: float, accuracy: float) {
        self.loss = loss
        self.accuracy = accuracy
    }

    fn __str__(self) -> str { return f"loss={self.loss:.4f}, accuracy={self.accuracy:.2f}%" }
}

#: Per-epoch measurements returned by `Sequential.fit`.
pub class History {
    #: Mean loss after each training epoch.
    pub let loss: list[float]
    #: Percentage accuracy after each training epoch.
    pub let accuracy: list[float]
    #: Wall-clock training duration of each epoch. Fully asynchronous fused
    #: fits report the synchronized total amortized across their epochs.
    pub let seconds: list[float]
    #: Validation loss after each epoch, empty when no validation data was given.
    pub let val_loss: list[float]
    #: Validation accuracy after each epoch, empty without validation data.
    pub let val_accuracy: list[float]
    #: Final test loss, or null when `fit` received no test dataset.
    pub var test_loss: float?
    #: Final test accuracy, or null when `fit` received no test dataset.
    pub var test_accuracy: float?
    #: The report written by `fit`, or null when plotting was disabled.
    pub var plot_path: str?

    #: Create an empty training history.
    pub fn init(self) {
        self.loss = []
        self.accuracy = []
        self.seconds = []
        self.val_loss = []
        self.val_accuracy = []
        self.test_loss = null
        self.test_accuracy = null
        self.plot_path = null
    }

    #: Save this history through jaitensor's jaiplot dependency.
    pub fn plot(self, path: str) -> void {
        save_history_plot(
            path,
            self.loss,
            self.accuracy,
            self.val_loss,
            self.val_accuracy,
            self.test_loss,
            self.test_accuracy
        )
        self.plot_path = path
    }
}

#: A stack of layers trained by general reverse-mode autodiff.
#:
#: Forward, loss, and the optimizer step queue via `dispatch_async`. Each
#: batch is `gpu.flush()`ed so the GPU can run while the next batch is
#: encoded. Metrics stay on device until the epoch ends, so a training
#: epoch pays one fence rather than one per op.
pub class Sequential {
    #: Layers in forward order.
    pub let layers: list[Layer]
    var optimizer_value: Optimizer?
    var loss_value: Loss?
    var input_units: int
    #: The shape one sample arrives in, which is not the same thing as how
    #: many numbers are in it: a convolution has to be built from the height,
    #: width and channels, and cannot recover them from the product.
    var input_shape: list[int]
    var freed: bool
    var cached_parameters: list[Tensor]?
    var fused_sgd: bool
    var compiled_step: CompiledStep?
    var compiled_for: str
    var fused_mlp_step: bool
    var plan_value: ExecutionPlan?
    var mixed_precision: bool
    var scaler: LossScaler?
    var shuffle_batches: bool
    #: Whether the last `fit` trains on the CPU route (see `jaitensor.host`).
    var host_route: bool
    #: How many epochs have been run, which is what makes the next one shuffle
    #: differently from the last.
    var epochs_run: int
    var routers: dict[str, InferenceRouter]
    var unroutable: dict[str, str]
    var router_order: list[str]
    var route_calls: dict[str, int]
    var routed_stamp: int
    var weights_moved: bool
    var calls_since_change: int
    var calls_per_version: float
    var structures: dict[str, str]
    var probes: dict[str, float]
    var known_timings: dict[str, Timings]
    var looked_up: dict[str, bool]

    #: Create an uncompiled model from a non-empty layer list.
    pub fn init(self, layers: list[Layer]) {
        if layers.len() == 0 { throw ValueError("Sequential needs at least one layer") }
        self.layers = [layer for layer in layers]
        self.optimizer_value = null
        self.loss_value = null
        self.input_units = 0
        self.input_shape = []
        self.freed = false
        self.cached_parameters = null
        self.fused_sgd = false
        self.compiled_step = null
        self.compiled_for = ""
        self.fused_mlp_step = false
        self.plan_value = null
        self.mixed_precision = false
        self.scaler = null
        self.shuffle_batches = false
        self.host_route = false
        self.epochs_run = 0
        self.routers = {}
        self.unroutable = {}
        self.router_order = []
        self.route_calls = {}
        self.routed_stamp = 0
        self.weights_moved = false
        self.calls_since_change = 0
        self.calls_per_version = -1.0
        self.structures = {}
        self.probes = {}
        self.known_timings = {}
        self.looked_up = {}
    }

    #: Configure the optimizer and loss used by `fit`/`evaluate`.
    #:
    #: Recompiling a model that has already been built resets that
    #: optimizer's per-parameter state (momentum, second moment, step
    #: count) — otherwise a later `compile()` with a different optimizer
    #: would silently reinterpret the previous optimizer's state as its
    #: own. That includes the state a compiled step carries in its graph,
    #: so the step goes too, and with it anything it was built for, such as
    #: the precision.
    pub fn compile(
        self,
        optimizer: Optimizer = SGD(),
        loss: Loss = SparseCategoricalCrossentropy(),
        input_units: int = 0,
        batch_size: int = 0,
        mixed_precision: bool? = null,
        loss_scaler: LossScaler? = null
    ) -> void {
        self._check_live()
        if not gpu.is_available() { throw RuntimeError("jaitensor needs a GPU") }
        self._drop_compiled_step()
        self._drop_routes()
        if self.input_units != 0 { reset_state(self._parameters()) }
        self.optimizer_value = optimizer
        self.loss_value = loss
        if mixed_precision is not null {
            half.set_default_precision(if mixed_precision { half.FP16 } else { half.FP32 })
        }
        self.mixed_precision = half.default_precision() != half.FP32
        let previous = self.scaler
        if previous is not null and previous is not loss_scaler { previous.free() }
        self.scaler = loss_scaler
        if input_units > 0 {
            self._build(input_units)
            if batch_size > 0 {
                self._refresh_execution_plan(batch_size)
            } else {
                self.plan_value = null
            }
        }
    }

    #: The loss scaler training uses while products run in float16: the one
    #: `compile` was given, or else one made on the first `fit`. Null when
    #: products run in float32 or bfloat16, which need no scaling.
    #:
    #: The compiled, static and autograd routes scale. The hand-fused MLP
    #: routes ("fused-sgd", "fused-mlp") run their products in float16 without
    #: it: their gradients start from a softmax cross-entropy mean, at most
    #: 1/batch an element, so they cannot overflow, and rerouting those models
    #: to a scaled compiled step measured slower than the fused float32 path.
    pub fn loss_scaler(self) -> LossScaler? {
        if half.default_precision() != half.FP16 { return null }
        let scaler = self.scaler
        if scaler is not null { scaler.settle() }
        return scaler
    }

    fn _active_scaler(self) -> LossScaler? {
        if half.default_precision() != half.FP16 { return null }
        let existing = self.scaler
        if existing is not null { return existing }
        let made = LossScaler()
        self.scaler = made
        return made
    }

    #: Return the shape-specialized execution plan, if `compile` traced one.
    pub fn execution_plan(self) -> ExecutionPlan? { return self.plan_value }

    #: Which of the training paths the last `fit` took for a full batch:
    #: "host", "fused-sgd", "fused-mlp", "compiled", "static" or "autograd", or "" before
    #: any `fit`. The paths must train the same model; this is how a test, or a
    #: benchmark's route column, tells which one it measured.
    pub fn training_route(self) -> str {
        if self.input_units == 0 or self.optimizer_value is null { return "" }
        if self.host_route { return "host" }
        if self.fused_sgd { return "fused-sgd" }
        if self.compiled_step is not null { return "compiled" }
        if self.fused_mlp_step { return "fused-mlp" }
        if self._static_step_active(0) { return "static" }
        return "autograd"
    }

    #: Train for `epochs`, returning loss and accuracy histories.
    #:
    #: A trailing batch shorter than `batch_size` is dropped on the fused
    #: paths, which need every batch the same size: with a hundred samples and
    #: a batch of thirty-two, four of them are never trained on and never
    #: counted, each epoch, and the reported loss and accuracy are over the
    #: ninety-six that were. Shuffling is off by default, so without
    #: `shuffle: true` it is the same four every time. A batch size that
    #: divides the sample count avoids it altogether. The compiled path trains
    #: that batch through the ordinary one, so it keeps all four, and so does
    #: the CPU route (`jaitensor.host`), which takes a small model the fused
    #: paths would otherwise have had.
    pub fn fit(
        self,
        dataset: Dataset,
        epochs: int = 1,
        batch_size: int = 2048,
        verbose: bool = true,
        validation_data: Dataset? = null,
        test_data: Dataset? = null,
        plot_path: str? = "data/jaitensor-training.svg",
        shuffle: bool = false
    ) -> History {
        self.shuffle_batches = shuffle
        self._drop_routes()
        self._prepare(dataset, epochs, batch_size)
        if not self.fused_sgd { self._ensure_grads() }
        let history = History()

        if self.fused_sgd and not verbose and validation_data is null {
            self._fit_fused_async(dataset, epochs, batch_size, history)
        } else {
            for epoch in 1..=epochs {
                let started = Instant.now()
                let metrics = self._run_epoch(dataset, batch_size, true)
                let seconds = started.elapsed().to_seconds()
                history.loss.push(metrics.loss)
                history.accuracy.push(metrics.accuracy)
                history.seconds.push(seconds)
                let validation = if validation_data is null {
                    null
                } else {
                    self.evaluate(validation_data, batch_size: batch_size)
                }
                if validation is not null {
                    history.val_loss.push(validation.loss)
                    history.val_accuracy.push(validation.accuracy)
                }
                if verbose {
                    let suffix = if validation is null {
                        ""
                    } else {
                        f", val_loss={validation.loss:.4f}, " + f"val_accuracy={validation.accuracy:.2f}%"
                    }
                    print(f"epoch {epoch}/{epochs}: {metrics}{suffix} ({seconds:.3f}s)")
                }
            }
        }
        if test_data is not null {
            let testing = self.evaluate(test_data, batch_size: batch_size)
            history.test_loss = testing.loss
            history.test_accuracy = testing.accuracy
            if verbose { print(f"test: {testing}") }
        }
        if plot_path is not null {
            history.plot(plot_path)
            if verbose { print(f"training plot: {plot_path}") }
        }
        self._clear_grad()
        return history
    }

    #: Measure loss and accuracy without updating parameters.
    #:
    #: Never builds a compiled step: evaluating does not use one, and building
    #: one for a batch size training did not use threw away the step training
    #: had -- and with it the momentum or Adam state it carries.
    pub fn evaluate(self, dataset: Dataset, batch_size: int = 2048) -> Metrics {
        self._prepare(dataset, 1, batch_size, training: false)
        return self._run_epoch(dataset, batch_size, false)
    }

    #: Build layer parameters for a known feature width before training.
    pub fn build(self, input_units: int) -> void {
        self._check_live()
        self._build(input_units)
    }

    #: Run a feature matrix through the model and return device predictions.
    #:
    #: Runs `features` through in one pass rather than chunking by
    #: `batch_size` — chunking would need a device-side slice view this
    #: package doesn't have yet, so the whole input is processed at once.
    #: `batch_size` is still validated for call-site compatibility with
    #: code written against a chunked version. The returned tensor is
    #: detached (see `Tensor.detach`): it never carries a live gradient
    #: graph, since this method already freed that graph's intermediates
    #: before returning.
    #:
    #: `device` is "gpu", "ane" (the neural engine, in half precision), "cpu"
    #: or "auto", which measures them per input shape and keeps the fastest
    #: (see `ane.InferenceRouter`). The default is "auto" unless
    #: `JAITHON_INFER_DEVICE` names another. "auto" may answer from the
    #: neural engine in half precision, within `ane.TOLERANCE` of the GPU;
    #: `strict: true` (or `JAITHON_INFER_STRICT=1`) keeps the GPU's own
    #: full-precision answer. Anything but "gpu" exports the weights as they
    #: stand, and the export is redone whenever a parameter's `version` moves.
    #: "auto" exports only when it pays (`std.device.export_pays`): the time
    #: another device saves a call, from timings kept by the model's
    #: structure rather than its weights, times the calls expected before the
    #: weights next move, learned from how many came between earlier changes,
    #: has to beat what the compile and load cost. The compile and load run in
    #: the background while the GPU keeps answering, so no call waits for
    #: them.
    pub fn predict(
        self,
        features: Tensor,
        batch_size: int = 2048,
        device: str = "",
        strict: bool = false
    ) -> Tensor {
        self._check_live()
        if batch_size <= 0 { throw ValueError(f"batch_size must be positive, got {batch_size}") }
        if features.rank() != 2 {
            throw ValueError(
                f"predict features must have shape [samples, features], got {features.shape}"
            )
        }
        self._build(features.shape[1])
        let wanted = if device.len() == 0 { default_device("auto") } else { device }
        if wanted == "gpu" or wanted == "auto" {
            if self._host_infer_wins(features.shape[0]) { return self._host_predict(features) }
            if wanted == "gpu" or strict or strict_default() { return self._gpu_predict(features) }
        }
        return self._routed_predict(features, wanted)
    }

    fn _host_predict(self, features: Tensor) -> Tensor {
        let raw = self._host_infer(features)
        if not self.layers[self.layers.len() - 1].wants_softmax_output() { return raw }
        let probabilities = Tensor(raw.shape)
        accel.softmax_rows(raw.buffer(), probabilities.buffer(), raw.shape[0], raw.shape[1])
        raw.free()
        return probabilities
    }

    #: Drop every exported program, because the weights it froze have moved.
    fn _drop_routes(self) -> void {
        if self.routers.len() > 0 { self.weights_moved = true }
        if self.calls_since_change > 0 {
            let run = float(self.calls_since_change)
            self.calls_per_version = if self.calls_per_version < 0.0 { run } else { 0.5 * self.calls_per_version + 0.5 * run }
        }
        self.calls_since_change = 0
        self.looked_up = {}
        for (_key, router) in self.routers.items() { router.free() }
        self.routers = {}
        self.router_order = []
        self.unroutable = {}
        self.route_calls = {}
        self.routed_stamp = self._parameter_stamp()
    }

    #: The model's architecture, parameter shapes, input shape and precision
    #: for inputs shaped like `features`, without its weights: what routing
    #: timings are kept under, so new weights keep them.
    fn _structure(self, key: str, features: Tensor) -> str {
        let held = self.structures.get(key, null)
        if held is not null { return held }
        var parts: list[str] = [f"{features.shape}", f"{self.input_shape}", f"{self.mixed_precision}"]
        for layer in self.layers {
            var shapes: list[str] = []
            for parameter in layer.parameters() { shapes.push(f"{parameter.shape}") }
            parts.push(f"{layer}{shapes}")
        }
        let made = "|".join(parts)
        self.structures[key] = made
        return made
    }

    fn _parameter_stamp(self) -> int {
        if self.input_units == 0 { return 0 }
        var stamp = 0
        for layer in self.layers {
            for parameter in layer.parameters() { stamp += parameter.version * 1000003 + parameter.id }
        }
        return stamp
    }

    fn _routed_predict(self, features: Tensor, device: str) -> Tensor {
        if not DEVICES.contains(device) {
            throw ValueError(f"device must be one of {DEVICES}, got {device}")
        }
        if self._parameter_stamp() != self.routed_stamp { self._drop_routes() }
        if device == "auto" { self.calls_since_change += 1 }
        let key = f"{features.shape}"
        let refused = self.unroutable.get(key, null)
        if refused is not null {
            if device == "auto" { return self._gpu_predict(features) }
            throw RuntimeError(f"this model cannot run on {device}: {refused}")
        }
        var router = self.routers.get(key, null)
        if router is null {
            var expected = 0.0
            let structure = self._structure(key, features)
            if device == "auto" {
                let seen = self.route_calls.get(key, 0) + 1
                self.route_calls[key] = seen
                if seen <= WARM_CALLS { return self._gpu_predict(features) }
                if not self.looked_up.get(key, false) {
                    self.looked_up[key] = true
                    let found = sched.measured(f"jaitensor-predict:{__prim__.jaic_build_id()}:{structure}")
                    if found is not null { self.known_timings[key] = found }
                }
                let known = self.known_timings.get(key, null)
                if known is null and not self.probes.contains(key) {
                    let clock = Instant.now()
                    let probed = self._gpu_predict(features)
                    gpu.synchronize()
                    self.probes[key] = clock.elapsed().to_seconds() * 1000.0
                    return probed
                }
                expected = sched.expected_calls(seen, self.calls_per_version)
                if not sched.export_pays(known, self.probes.get(key, 0.0), expected) {
                    return self._gpu_predict(features)
                }
            }
            let last = self.layers[self.layers.len() - 1]
            let (program, why) = inference_program(self.layers, features.shape[0], self.input_shape, last.wants_softmax_output())
            if program is null or why is not null {
                if program is not null { program.free() }
                self.unroutable[key] = why ?? "no Core ML program"
                return self._routed_predict(features, device)
            }
            let made = InferenceRouter(program, "jaitensor-predict", warm: 0, structure: structure)
            made.expected_calls = int(expected)
            made.probe_ms = self.probes.get(key, -1.0)
            router = made
            self.routers[key] = made
            self.route_calls.remove(key)
            let each = max(1, self.parameter_count() * 6)
            if self.router_order.len() >= max(1, min(MAX_ROUTERS, ROUTER_BYTES // each)) {
                let oldest = self.router_order[0]
                self.router_order = self.router_order[1:self.router_order.len()]
                let evicted = self.routers.get(oldest, null)
                if evicted is not null { evicted.free() }
                self.routers.remove(oldest)
            }
            self.router_order.push(key)
        } elif self.router_order[self.router_order.len() - 1] != key {
            var kept: list[str] = []
            for held_key in self.router_order {
                if held_key != key { kept.push(held_key) }
            }
            kept.push(key)
            self.router_order = kept
        }
        let held = router
        if held is null { return self._gpu_predict(features) }
        let direct = self._gpu_predict
        let outputs = held.run([features], fn(inputs: list[Tensor]) -> list[Tensor] { return [direct(inputs[0])] }, device)
        return outputs[0]
    }

    #: How many input shapes hold an exported program at once.
    pub fn routed_shapes(self) -> int { return self.routers.len() }

    #: Which device the last "auto" router for `rows` input rows settled on,
    #: or "" when there is none yet.
    pub fn inference_route(self, rows: int) -> str {
        let router = self.routers.get(f"{[rows, self.input_units]}", null)
        if router is null { return "" }
        return router.route()
    }

    fn _gpu_predict(self, features: Tensor) -> Tensor {
        let raw = self._infer(features)
        let intermediates = raw.discard_graph()
        #: Freeing parks the buffer for reuse and carries what is queued
        #: against it along, so the next owner waits rather than this one.
        for tensor in intermediates { tensor.free() }
        raw.detach()
        let last = self.layers[self.layers.len() - 1]
        if not last.wants_softmax_output() { return raw }
        let probabilities = softmax(raw)
        raw.free()
        return probabilities
    }

    #: Predict the highest-scoring class for each feature row.
    pub fn predict_classes(
        self,
        features: Tensor,
        batch_size: int = 2048,
        device: str = "",
        strict: bool = false
    ) -> list[int] {
        let probabilities = self.predict(features, batch_size: batch_size, device: device, strict: strict)
        defer { probabilities.free() }
        if probabilities.rank() == 2 and self._host_infer_wins(features.shape[0]) {
            return accel.argmax_rows(
                probabilities.buffer(),
                probabilities.shape[0],
                probabilities.shape[1]
            )
        }
        let indices = argmax(probabilities)
        defer { indices.free() }
        return [int(value) for value in indices.download()]
    }

    #: Copy every layer's parameters to host lists, in `parameters()` order per layer.
    pub fn get_weights(self) -> list[list[float]] {
        self._check_live()
        if self.input_units == 0 { throw RuntimeError("build the model before reading weights") }
        var values: list[list[float]] = []
        for layer in self.layers {
            for parameter in layer.parameters() { values.push(parameter.download()) }
        }
        return values
    }

    #: Replace every layer's parameters from the flat list returned by `get_weights`.
    pub fn set_weights(self, values: list[list[float]]) -> void {
        self._check_live()
        if self.input_units == 0 { throw RuntimeError("build the model before setting weights") }
        var expected = 0
        for layer in self.layers { expected += layer.parameters().len() }
        if values.len() != expected {
            throw ValueError(f"got {values.len()} weight arrays, expected {expected}")
        }
        self._drop_routes()
        var index = 0
        for layer in self.layers {
            for parameter in layer.parameters() {
                parameter.upload(values[index])
                index += 1
            }
        }
    }

    #: Save model dimensions and weights as portable JSON.
    pub fn save_weights(self, path: str) -> void {
        self._check_live()
        if self.input_units == 0 { throw RuntimeError("build the model before saving weights") }
        #: The shape as well as the count. A file that recorded only the
        #: count could not be loaded back into anything with a convolution in
        #: it: the model was rebuilt down the flat path, every shape-dependent
        #: layer came out the wrong size, and the load failed on the first
        #: parameter that did not match.
        let document = {
            "format": "jaitensor.weights.v2",
            "input_units": self.input_units,
            "input_shape": self.input_shape,
            "weights": self.get_weights(),
        }
        write_file(path, json.stringify(document) + "\n")
    }

    #: Load weights written by `save_weights`, building the model if needed.
    pub fn load_weights(self, path: str) -> void {
        self._check_live()
        let document = json.parse(read_file(path))
        let format = document["format"]
        #: Version one carried no shape, so it can only be rebuilt flat --
        #: which is all it was ever able to describe.
        if format == "jaitensor.weights.v2" {
            var shape: list[int] = []
            for dimension in document["input_shape"] { shape.push(int(dimension)) }
            if shape.len() > 1 {
                self._build_shape(shape)
            } else {
                self._build(int(document["input_units"]))
            }
        } elif format == "jaitensor.weights.v1" {
            self._build(int(document["input_units"]))
        } else {
            throw ValueError(f"unsupported jaitensor weight file: {format}")
        }
        var values: list[list[float]] = []
        for packed in document["weights"] {
            values.push([float(value) for value in packed])
        }
        self.set_weights(values)
    }

    #: Number of trainable values across every layer's parameters.
    pub fn parameter_count(self) -> int {
        if self.input_units == 0 { return 0 }
        var count = 0
        for layer in self.layers {
            for parameter in layer.parameters() { count += parameter.size }
        }
        return count
    }

    #: Print the layer list and total trainable parameter count.
    pub fn summary(self) -> void {
        print("jaitensor Sequential")
        for (index, layer) in self.layers.enumerate() {
            print(f"  {index}: {layer}")
        }
        print(f"trainable parameters: {self.parameter_count()}")
        let optimizer = self.optimizer_value
        if optimizer is not null { print(f"optimizer: {optimizer.name()}") }
    }

    #: Release every layer's parameters.
    pub fn free(self) -> void {
        if self.freed { return }
        gpu.synchronize()
        #: The optimizer's moments and step counts go too. They live in a
        #: table keyed by the parameter, and nothing else was ever going to
        #: take them out of it: forty models built, fitted and freed in turn
        #: climbed from 216 MB to 311 MB, where releasing them holds flat at
        #: 132 MB.
        #: Before the layers and the optimizer's table: freeing the step puts
        #: the parameters' current values back into the layers' own buffers,
        #: and the state it carries back into the table's.
        self._drop_compiled_step()
        self._drop_routes()
        if self.input_units != 0 { reset_state(self._parameters()) }
        for layer in self.layers { layer.free() }
        let scaler = self.scaler
        if scaler is not null { scaler.free() }
        self.cached_parameters = null
        self.freed = true
    }

    #: Free the compiled step, its shadow parameters, the optimiser state it
    #: carries and its plan, leaving the parameters' values where the layers
    #: read them. Nothing else frees a step: a model that dropped one without
    #: this left about eighteen buffers behind.
    fn _drop_compiled_step(self) -> void {
        let existing = self.compiled_step
        if existing is not null { existing.free() }
        self.compiled_step = null
        self.compiled_for = ""
    }

    fn _prepare(
        self,
        dataset: Dataset,
        epochs: int,
        batch_size: int,
        training: bool = true
    ) -> void {
        self._check_live()
        if epochs <= 0 { throw ValueError(f"epochs must be positive, got {epochs}") }
        if batch_size <= 0 { throw ValueError(f"batch_size must be positive, got {batch_size}") }
        let loss = self.loss_value
        if self.optimizer_value is null or loss is null {
            throw RuntimeError("call model.compile() before fit or evaluate")
        }
        self._build_from_dataset(dataset)
        let last = self.layers[self.layers.len() - 1]
        if loss.is_from_logits() and last.wants_softmax_output() {
            throw ValueError("from_logits needs a final layer that does not apply softmax itself")
        }
        if not loss.is_from_logits() and not last.wants_softmax_output() {
            throw ValueError("the final layer must apply softmax, or the loss must set from_logits")
        }
        for index in 0..self.layers.len() - 1 {
            if self.layers[index].wants_softmax_output() {
                throw ValueError("softmax is only supported on the final layer")
            }
        }
        let classes = last.output_width()
        if not gpu.labels_valid(dataset.labels.buffer(), dataset.samples, classes) {
            throw ValueError(f"a label is outside the model's {classes} classes")
        }
        self.fused_sgd = self._can_fuse_sgd()
        self.fused_mlp_step = self._can_fuse_mlp_step()
        if training {
            self.host_route = self._host_epoch_wins(dataset, batch_size, true)
            if self.host_route {
                self.fused_sgd = false
                self.fused_mlp_step = false
            }
        }
        self._refresh_execution_plan(batch_size)
        let host_only = if training {
            self.host_route
        } else {
            self._host_epoch_wins(dataset, batch_size, false)
        }
        if not self.fused_sgd and not self.fused_mlp_step and not host_only {
            warmup_ops()
            warmup_loss()
            warmup_opt()
        }
        let optimizer = self.optimizer_value
        if optimizer is not null and not self.fused_sgd {
            prepare_state(self._parameters(), optimizer.settings(), optimizer.kind())
        }
        if training and self.host_route {
            self._drop_compiled_step()
        } elif training {
            self._try_compiling(dataset, batch_size, classes)
        }
    }

    #: Build the whole step as one graph when the model allows it.
    #:
    #: Tried for every model the hand-fused paths do not cover, on images and,
    #: since `flat_step_wanted`, on flat rows. A model the fused
    #: forward-backward kernels take -- their shapes, but momentum or Adam --
    #: keeps them, because they measured faster than its graph; see
    #: `prefer_fused_mlp_step`.
    #:
    #: A model that is not to be compiled drops any step it still holds: the
    #: decision can turn on the batch size now, and a step kept from a fit at
    #: another size would be run against batches it was not built for.
    fn _try_compiling(self, dataset: Dataset, batch_size: int, classes: int) -> void {
        let shape = self._compiled_shape(dataset, batch_size)
        if shape is null {
            self._drop_compiled_step()
            return
        }
        let optimizer = self.optimizer_value
        if optimizer is null { return }
        let kind = optimizer.kind()
        let settings = optimizer.settings()

        #: Kept between calls when nothing about it has changed. Building the
        #: graph is the expensive part -- the platform compiles the whole step,
        #: forward, backward and update together -- and an epoch of a small
        #: dataset is only a few dozen batches to spread that over. Fitting
        #: twice used to pay for it twice.
        let scaler = self._active_scaler()
        let wanted = f"{shape} {classes} {kind} {settings} {half.graph_precision()} {scaler is not null}"
        if self.compiled_step is not null and self.compiled_for == wanted { return }
        let existing = self.compiled_step
        if existing is not null { existing.free() }
        self.compiled_step = if kind == 1 {
            compile_step(self.layers, shape, classes, settings[0], adam: true, beta1: settings[1], beta2: settings[2], epsilon: settings[3], shared_state: true, scaler: scaler)
        } else {
            compile_step(self.layers, shape, classes, settings[0], settings[1], settings[2] > 0.5, shared_state: true, scaler: scaler)
        }
        self.compiled_for = if self.compiled_step is null { "" } else { wanted }
    }

    #: One batch's input shape for a compiled step, or null when this model
    #: and dataset should not have one.
    fn _compiled_shape(self, dataset: Dataset, batch_size: int) -> list[int]? {
        if self.fused_sgd { return null }
        if self.fused_mlp_step and prefer_fused_mlp_step() { return null }
        let loss = self.loss_value
        let optimizer = self.optimizer_value
        if loss is null or not loss.is_sparse_categorical() { return null }
        if optimizer is null { return null }
        let kind = optimizer.kind()
        if kind != 0 and kind != 1 { return null }
        let settings = optimizer.settings()
        if kind == 0 and settings.len() < 3 { return null }
        if kind == 1 and settings.len() < 4 { return null }
        #: Not one full batch: the epoch could never run the step, and a model
        #: holding one would say it trained through it.
        if dataset.samples < batch_size { return null }
        let image = dataset.image_shape
        var shape = [batch_size]
        if image is not null {
            if image.len() != 3 { return null }
            for dimension in image { shape.push(dimension) }
            return shape
        }
        if dataset.features.rank() != 2 { return null }
        var parameters = 0
        for parameter in self._parameters() { parameters += parameter.size }
        let adam = kind == 1
        if not flat_step_wanted(dataset.samples, batch_size, adam: adam, parameters: parameters, layers: self.layers.len()) {
            return null
        }
        shape.push(dataset.feature_count)
        return shape
    }

    fn _build_from_dataset(self, dataset: Dataset) -> void {
        let image = dataset.image_shape
        if image is not null {
            self._build_shape(image)
            return
        }
        self._build(dataset.feature_count)
    }

    fn _build_shape(self, shape: list[int]) -> void {
        if shape.len() == 0 { throw ValueError("input shape must not be empty") }
        var n = 1
        for dimension in shape { n *= dimension }
        if self.input_units != 0 {
            if self.input_units != n {
                throw ValueError(f"model expects {self.input_units} features, got {n}")
            }
            #: Same number of values is not the same shape. A model built
            #: through `build(64)` and then fitted on 8 by 8 by 1 pictures
            #: matched on the count and returned here with every convolution
            #: still sized as though its input were a flat row of 64 -- and
            #: the graph that was then handed to the platform failed its own
            #: verification and took the process down with it, past any
            #: `try`. Saying so is the whole fix; rebuilding underneath a
            #: caller who has already been handed parameters would be worse.
            if self.input_shape != shape {
                throw ValueError(f"model was built for input shape {self.input_shape}, got {shape}")
            }
            return
        }
        let rng = Random.with_seed(7)
        var current = shape
        for layer in self.layers {
            layer.build_from_shape(current, rng)
            current = layer.output_shape()
        }
        self.input_units = n
        self.input_shape = shape
    }

    fn _build(self, inputs: int) -> void {
        if inputs <= 0 { throw ValueError(f"input width must be positive, got {inputs}") }
        if self.input_units != 0 {
            if self.input_units != inputs {
                throw ValueError(f"model expects {self.input_units} features, got {inputs}")
            }
            return
        }
        let rng = Random.with_seed(7)
        var width = inputs
        for layer in self.layers {
            layer.build(width, rng)
            width = layer.output_width()
        }
        self.input_units = inputs
        self.input_shape = [inputs]
    }

    fn _forward(self, x: Tensor, training: bool = true) -> Tensor {
        var current = x
        for layer in self.layers {
            current = if training { layer.forward(current) } else { layer.eval_forward(current) }
        }
        return current
    }

    #: `_forward` for a pass nothing will differentiate. A hidden activation
    #: no graph recorded -- every one inside `no_grad`, or behind frozen
    #: parameters -- is freed as soon as the next layer has consumed it, since
    #: `discard_graph()` can only return what a graph holds. Recorded ones
    #: are left to it. Never for training: a backward reads those inputs.
    fn _infer(self, x: Tensor) -> Tensor {
        var current = x
        for layer in self.layers {
            let next = layer.eval_forward(current)
            if current is not x and next is not current and current.creator is null {
                release_consumed(current, next)
            }
            current = next
        }
        return current
    }

    #: A loader for one epoch, ordered differently from the epoch before it.
    #:
    #: Each of the three epoch bodies used to build its own with the default
    #: seed, so every epoch of a run drew the same permutation: the batches
    #: were reordered once and then frozen, which is most of the point of
    #: shuffling gone. The loader was not freed either, leaving one order
    #: tensor behind per epoch.
    fn _epoch_loader(self, dataset: Dataset, batch_size: int) -> DataLoader? {
        if not self.shuffle_batches { return null }
        self.epochs_run += 1
        return DataLoader(dataset, batch_size, shuffle: true, seed: self.epochs_run)
    }

    fn _run_epoch(self, dataset: Dataset, batch_size: int, training: bool) -> Metrics {
        let loss_fn = self.loss_value
        let optimizer = self.optimizer_value
        if loss_fn is null or optimizer is null { throw RuntimeError("model is not compiled") }
        let on_host = if training {
            self.host_route
        } else {
            self._host_epoch_wins(dataset, batch_size, false)
        }
        if on_host { return self._run_host_epoch(dataset, batch_size, training) }
        if training and self.fused_sgd {
            return self._run_fused_epoch(dataset, batch_size, optimizer.settings()[0])
        }
        let compiled = self.compiled_step
        if training and compiled is not null and dataset.samples >= batch_size {
            return self._run_compiled_epoch(compiled, dataset, batch_size)
        }
        if training and self.fused_mlp_step {
            return self._run_fused_bwd_epoch(dataset, batch_size)
        }
        if self._static_step_active(batch_size) {
            return self._run_static_epoch(dataset, batch_size, training)
        }

        let total_loss = Tensor.zeros([1])
        let total_correct = Tensor.zeros([1])
        defer { total_loss.free() }
        defer { total_correct.free() }
        #: Every batch, not every eighth.
        #:
        #: Holding work back was meant to keep the queue full and it does the
        #: opposite: an unflushed command buffer grows, every intermediate it
        #: names stays alive because nothing has finished with it, and the
        #: encoding cost climbs faster than the saved submissions. Measured on
        #: tests/bench/jaitensor's conv workloads at every level: 2.37s against
        #: 2.42s on conv-small and 3.23s against 3.35s on conv-wide, and 2.7x
        #: against not flushing at all. Never slower at any cadence tried.
        let flush_every = 1
        var start = 0
        var batches = 0
        let loader = self._epoch_loader(dataset, batch_size)
        defer {
            if loader is not null { loader.free() }
        }
        while start < dataset.samples {
            var count = min(batch_size, dataset.samples - start)
            var batch_features: Tensor
            var batch_labels: Tensor
            if loader is not null {
                if not loader.has_next() { break }
                let (features, labels) = loader.next_batch()
                batch_features = features
                batch_labels = labels
                count = batch_features.shape[0]
            } else {
                batch_features = self._packed_images(self._slice_features(dataset, start, count))
                batch_labels = self._slice_labels(dataset, start, count)
            }

            let prediction = if training {
                self._forward(batch_features, training: true)
            } else {
                self._infer(batch_features)
            }
            #: What no graph holds, `discard_graph()` cannot return.
            let unrecorded = not training and
                prediction.creator is null and
                prediction is not batch_features
            let loss = loss_fn.forward(prediction, batch_labels, total_loss, count)
            let intermediates = if training {
                self._zero_grad()
                let graph = loss.backward()
                optimizer.step(self._parameters())
                graph
            } else {
                loss.discard_graph()
            }
            add_correct_into(prediction, batch_labels, total_correct)

            loss.free()
            if unrecorded { prediction.free() }
            batch_features.free()
            batch_labels.free()
            for tensor in intermediates { tensor.free() }
            start += count
            batches += 1
            if batches % flush_every == 0 or start >= dataset.samples { gpu.flush() }
        }
        let loss_values = total_loss.download()
        let correct_values = total_correct.download()
        return Metrics(
            loss_values[0] / float(dataset.samples),
            100.0 * correct_values[0] / float(dataset.samples)
        )
    }

    #: Whether `predict` on `rows` rows runs on the CPU route: every layer
    #: can, and the products cost less there than queued and waited for.
    fn _host_infer_wins(self, rows: int) -> bool {
        var products: list[list[int]] = []
        var others = 0
        for layer in self.layers {
            if not layer.host_eval_ready() { return false }
            let product = layer.host_product()
            if product.len() == 3 { products.push(product) } else { others += 1 }
        }
        if products.len() == 0 { return false }
        return host_chain_wins(
            products,
            rows,
            1,
            1.0,
            extra_kernels: others + 1,
            capped: not self.host_route
        )
    }

    #: `_infer` on the CPU route. Nothing is recorded, so each layer's input
    #: is released as soon as the next layer has consumed it.
    fn _host_infer(self, x: Tensor) -> Tensor {
        var current = x
        for layer in self.layers {
            let next = layer.host_eval_forward(current)
            if current is not x and next is not current { release_consumed(current, next) }
            current = next
        }
        return current
    }

    #: Whether an epoch of `dataset` in batches of `batch_size` runs on the
    #: CPU route (`_run_host_epoch`).
    #:
    #: Only dense layers with an activation the CPU route differentiates,
    #: optionally behind an embedding as the first layer, flat rows, sparse
    #: cross-entropy and one of the built-in update rules, and
    #: never with shuffling, whose batches are gathered on the GPU. Then it is
    #: the cost: a GPU epoch encodes the products three times a step beside an
    #: activation backward, a bias reduction and two updates a layer and the
    #: loss, and waits once at the end for the metrics.
    fn _host_epoch_wins(self, dataset: Dataset, batch_size: int, training: bool) -> bool {
        if training and self.shuffle_batches { return false }
        let loss = self.loss_value
        let optimizer = self.optimizer_value
        if loss is null or optimizer is null or not loss.is_sparse_categorical() { return false }
        let kind = optimizer.kind()
        if training and (kind < 0 or kind > 4) { return false }
        if dataset.image_shape is not null or dataset.features.rank() != 2 { return false }
        if dataset.samples <= 0 { return false }
        let rows = min(batch_size, dataset.samples)
        var products: list[list[int]] = []
        var table_floats = 0
        for (index, layer) in self.layers.enumerate() {
            let lookup = layer.host_lookup()
            if lookup.len() == 3 {
                if index != 0 or lookup[2] != dataset.feature_count { return false }
                let gathered = rows * lookup[1] * lookup[2]
                table_floats += if training { 7 * lookup[0] * lookup[1] + 2 * gathered } else { gathered }
            } elif layer.host_dense() < 0 {
                return false
            } else {
                products.push(layer.host_product())
            }
            if training {
                for parameter in layer.parameters() {
                    if not parameter.requires_grad { return false }
                }
            }
        }
        if products.len() == 0 { return false }
        let steps = (dataset.samples + rows - 1) // rows
        let passes = if training { 3 } else { 1 }
        let extra = if training { 4 * self.layers.len() + 3 } else { 2 }
        var update = 0.0
        var replayed = -1.0
        if training {
            var parameters = 0
            for parameter in self._parameters() { parameters += parameter.size }
            let moments = if optimizer.kind() == 1 or optimizer.kind() >= 3 {
                2
            } elif optimizer.settings().len() > 1 and optimizer.settings()[1] != 0.0 {
                1
            } else {
                0
            }
            update = sched.host_update_seconds(parameters, moments)
            replayed = self._replay_step_seconds(dataset, batch_size, products, moments)
        }
        return host_chain_wins(
            products,
            rows,
            passes,
            1.0 / float(steps),
            extra_kernels: extra,
            host_floats: table_floats,
            host_extra_seconds: update,
            gpu_step_seconds: replayed
        )
    }

    #: What a replayed step (`replay`) would cost this fit a batch, or -1 when
    #: the GPU route would not replay it: replaying switched off, compiled
    #: steps off, a precision other than full, a fused route that comes
    #: first, or a step past the replay's size limit for its optimiser.
    fn _replay_step_seconds(self, dataset: Dataset, batch_size: int, products: list[list[int]], moments: int) -> float {
        let wanted = replay_policy()
        if wanted == 0 or not compiled_step_allowed() { return -1.0 }
        if half.default_precision() != half.FP32 or half.default_precision(backward: true) != half.FP32 { return -1.0 }
        if self.fused_sgd or (self.fused_mlp_step and prefer_fused_mlp_step()) { return -1.0 }
        if self._compiled_shape(dataset, batch_size) is null { return -1.0 }
        for layer in self.layers {
            if not layer is Dense and not layer is Flatten { return -1.0 }
        }
        let rows = min(batch_size, dataset.samples)
        var work = 0
        for product in products { work += rows * product[0] * product[1] }
        let most = if moments >= 2 {
            REPLAY_MAX_WORK_ADAM
        } elif moments == 1 {
            REPLAY_MAX_WORK_MOMENTUM
        } else {
            REPLAY_MAX_WORK_SGD
        }
        if wanted != 2 and work > most { return -1.0 }
        return sched.replay_step_seconds(work)
    }

    #: One epoch of a dense model on the CPU route: forward, loss, backward
    #: and update for each batch, every one an Accelerate call on the shared
    #: buffers the GPU route uses too, into activations held for the epoch.
    fn _run_host_epoch(self, dataset: Dataset, batch_size: int, training: bool) -> Metrics {
        let optimizer = self.optimizer_value
        if optimizer is null { throw RuntimeError("model is not compiled") }
        #: The GPU evaluation draws a shuffled loader too; keep the epoch count in step.
        if self.shuffle_batches { self.epochs_run += 1 }
        let samples = dataset.samples
        let width = dataset.feature_count
        let rows = min(batch_size, samples)
        let last = self.layers.len() - 1
        let classes = self.layers[last].output_width()
        var outputs: list[Buffer] = []
        var input_grads: list[Buffer] = []
        let lookup = self.layers[0].host_lookup()
        for (index, layer) in self.layers.enumerate() {
            outputs.push(Buffer(rows * layer.output_width()))
            if training and index > 0 { input_grads.push(Buffer(rows * layer.host_product()[0])) }
        }
        let logits_grad = if training { Buffer(rows * classes) } else { null }
        defer {
            for buffer in outputs { buffer.free() }
            for buffer in input_grads { buffer.free() }
            if logits_grad is not null { logits_grad.free() }
        }
        let parameters = self._parameters()
        let settings = optimizer.settings()
        let kind = optimizer.kind()
        let features = dataset.features.buffer()
        let labels = dataset.labels.buffer()
        var loss_total = 0.0
        var correct = 0
        var start = 0
        while start < samples {
            let count = min(rows, samples - start)
            let x = features.view(start * width, count * width)
            let y = labels.view(start, count)
            var current = x
            for (index, layer) in self.layers.enumerate() {
                let owned = layer.parameters()
                if index == 0 and lookup.len() == 3 {
                    accel.gather_rows(
                        owned[0].buffer(),
                        x,
                        outputs[0],
                        count * lookup[2],
                        lookup[1],
                        lookup[0]
                    )
                    current = outputs[0]
                    continue
                }
                let product = layer.host_product()
                accel.gemm(
                    current,
                    owned[0].buffer(),
                    outputs[index],
                    owned[1].buffer(),
                    count,
                    product[0],
                    product[1],
                    epilogue: layer.host_dense() + 1
                )
                current = outputs[index]
            }
            let (batch_loss, hits) = accel.sparse_ce(current, y, logits_grad, count, classes)
            loss_total += batch_loss
            correct += hits
            if training and logits_grad is not null {
                var upstream = logits_grad
                var index = last
                while index >= 0 {
                    let layer = self.layers[index]
                    let owned = layer.parameters()
                    if index == 0 and lookup.len() == 3 {
                        let table_grad = owned[0].grad
                        if table_grad is null {
                            throw RuntimeError("the CPU route needs every parameter to have a gradient")
                        }
                        accel.scatter_add_rows(
                            upstream,
                            x,
                            table_grad.buffer(),
                            count * lookup[2],
                            lookup[1],
                            lookup[0]
                        )
                        break
                    }
                    let weight_grad = owned[0].grad
                    let bias_grad = owned[1].grad
                    if weight_grad is null or bias_grad is null {
                        throw RuntimeError("the CPU route needs every parameter to have a gradient")
                    }
                    let product = layer.host_product()
                    let input = if index == 0 { x } else { outputs[index - 1] }
                    let input_grad = if index == 0 { null } else { input_grads[index - 1] }
                    accel.dense_backward(
                        input,
                        owned[0].buffer(),
                        outputs[index],
                        upstream,
                        weight_grad.buffer(),
                        bias_grad.buffer(),
                        input_grad,
                        count,
                        product[0],
                        product[1],
                        layer.host_dense()
                    )
                    if input_grad is not null { upstream = input_grad }
                    index -= 1
                }
                host_step(parameters, settings, kind)
            }
            x.free()
            y.free()
            start += count
        }
        return Metrics(loss_total / float(samples), 100.0 * float(correct) / float(samples))
    }

    fn _flush_every(self) -> int {
        let widths = self._fused_hidden_widths()
        var widest = 0
        for width in widths {
            if width > widest { widest = width }
        }
        if widest >= 4096 { return 1 }
        if widest >= 1024 { return 2 }
        return 4
    }

    fn _fused_relu_layers(self) -> int {
        if self.layers.len() < 2 { return 0 }
        if not self.layers[self.layers.len() - 1].is_classification_head() { return 0 }
        let hidden = self.layers.len() - 1
        if hidden != 1 and hidden != 3 { return 0 }
        for index in 0..hidden {
            if not self.layers[index].is_relu_dense() { return 0 }
        }
        return hidden
    }

    fn _fused_hidden_widths(self) -> list[int] {
        let hidden = self._fused_relu_layers()
        if hidden == 0 { return [] }
        var widths: list[int] = []
        for index in 0..hidden {
            let width = self.layers[index].output_width()
            if width < 256 { return [] }
            widths.push(width)
        }
        return widths
    }

    fn _fused_uniform_hidden(self) -> int {
        let widths = self._fused_hidden_widths()
        if widths.len() == 0 { return 0 }
        let width = widths[0]
        for index in 1..widths.len() {
            if widths[index] != width { return 0 }
        }
        return width
    }

    #: Whether a batch can be handed to the fused kernels as a window into
    #: the dataset rather than copied out of it.
    #:
    #: The framework's array view pads its innermost dimension out to sixteen
    #: bytes, so a window that starts part way into a buffer and whose rows
    #: are not a multiple of four floats reads the wrong pixels -- and the
    #: platform refuses to build one rather than doing that. The fused path
    #: takes windows, so it cannot have such a dataset: five, six, seven or
    #: nine features and `fit` threw outright, which is most of the widths a
    #: table of measurements has. The first batch starts at offset zero and
    #: is exempt, so a run shorter than two batches appeared to work and
    #: trained on the first batch only.
    fn _fused_rows_are_windowable(self) -> bool { return self.input_units % 4 == 0 }

    fn _can_fuse_sgd(self) -> bool {
        if not self._fused_rows_are_windowable() { return false }
        let hidden_layers = self._fused_relu_layers()
        if hidden_layers != 1 and hidden_layers != 3 { return false }
        if self._fused_hidden_widths().len() != hidden_layers { return false }
        let loss = self.loss_value
        if loss is null or not loss.is_sparse_categorical() { return false }
        let optimizer = self.optimizer_value
        if optimizer is null or optimizer.kind() != 0 { return false }
        let settings = optimizer.settings()
        return settings.len() >= 2 and settings[1] == 0.0
    }

    fn _can_fuse_mlp_step(self) -> bool {
        if self._can_fuse_sgd() { return false }
        if not self._fused_rows_are_windowable() { return false }
        let hidden_layers = self._fused_relu_layers()
        if hidden_layers != 1 and hidden_layers != 3 { return false }
        if self._fused_hidden_widths().len() != hidden_layers { return false }
        let loss = self.loss_value
        if loss is null or not loss.is_sparse_categorical() { return false }
        let optimizer = self.optimizer_value
        if optimizer is null { return false }
        let kind = optimizer.kind()
        if kind != 0 and kind != 1 { return false }
        return true
    }

    fn _fit_fused_async(
        self,
        dataset: Dataset,
        epochs: int,
        batch_size: int,
        history: History
    ) -> void {
        let optimizer = self.optimizer_value
        if optimizer is null { throw RuntimeError("model is not compiled") }
        let learning_rate = optimizer.settings()[0]
        let total_loss = Tensor.zeros([1])
        let epoch_loss = Tensor.zeros([epochs])
        #: Counted as well as summed. `_fused_train` has always been willing
        #: to tally the right answers -- the epoch-at-a-time path passes it
        #: one -- and this path simply did not, so it pushed a flat zero into
        #: the history and `plot()` drew a flat zero line for the accuracy of
        #: a model that was learning perfectly well.
        let total_correct = Tensor.zeros([1])
        let epoch_correct = Tensor.zeros([epochs])
        defer { total_loss.free() }
        defer { epoch_loss.free() }
        defer { total_correct.free() }
        defer { epoch_correct.free() }
        var processed = 0
        let started = Instant.now()
        for epoch in 1..=epochs {
            processed = self._fused_train(
                dataset,
                batch_size,
                learning_rate,
                total_loss,
                total_correct: total_correct,
                flush_each_epoch: false
            )
            let loss_slot = epoch_loss.view(epoch - 1, [1])
            copy_into(total_loss, loss_slot)
            loss_slot.free()
            total_loss.zero_()
            let correct_slot = epoch_correct.view(epoch - 1, [1])
            copy_into(total_correct, correct_slot)
            correct_slot.free()
            total_correct.zero_()
        }
        let losses = epoch_loss.download()
        let corrects = epoch_correct.download()
        let seconds_per_epoch = started.elapsed().to_seconds() / float(epochs)
        for index in 0..epochs {
            history.loss.push(losses[index] / float(processed))
            history.accuracy.push(100.0 * corrects[index] / float(processed))
            history.seconds.push(seconds_per_epoch)
        }
    }

    fn _run_fused_epoch(self, dataset: Dataset, batch_size: int, learning_rate: float) -> Metrics {
        let total_loss = Tensor.zeros([1])
        let total_correct = Tensor.zeros([1])
        defer { total_loss.free() }
        defer { total_correct.free() }
        let processed = self._fused_train(
            dataset,
            batch_size,
            learning_rate,
            total_loss,
            total_correct
        )
        let loss_values = total_loss.download()
        let correct_values = total_correct.download()
        return Metrics(
            loss_values[0] / float(processed),
            100.0 * correct_values[0] / float(processed)
        )
    }

    fn _fused_train(
        self,
        dataset: Dataset,
        batch_size: int,
        learning_rate: float,
        total_loss: Tensor,
        total_correct: Tensor? = null,
        flush_each_epoch: bool = false
    ) -> int {
        let hidden_layers = self._fused_relu_layers()
        let head = self.layers[self.layers.len() - 1]
        let inputs = self.input_units
        let widths = self._fused_hidden_widths()
        let classes = head.output_width()
        let parameters = self._parameters()
        let expected = (hidden_layers + 1) * 2
        if parameters.len() != expected {
            throw RuntimeError(
                f"fused SGD needs {hidden_layers + 1} dense layers with weights and bias"
            )
        }
        if widths.len() != hidden_layers {
            throw RuntimeError("fused SGD missing hidden widths")
        }
        let flush_every = if flush_each_epoch { 0x7fffffff } else { self._flush_every() }
        let correct = if total_correct is null { null } else { total_correct.buffer() }
        let loader = self._epoch_loader(dataset, batch_size)
        defer {
            if loader is not null { loader.free() }
        }
        if dataset.features.rank() == 2 and loader is null {
            if hidden_layers == 1 {
                return gpu.mlp_sgd_epoch(
                    dataset.features.buffer(),
                    parameters[0].buffer(),
                    parameters[1].buffer(),
                    parameters[2].buffer(),
                    parameters[3].buffer(),
                    dataset.labels.buffer(),
                    total_loss.buffer(),
                    dataset.samples,
                    batch_size,
                    inputs,
                    widths[0],
                    classes,
                    learning_rate,
                    flush_every: flush_every,
                    correct_acc: correct
                )
            }
            return gpu.mlp3_sgd_epoch(
                dataset.features.buffer(),
                parameters[0].buffer(),
                parameters[1].buffer(),
                parameters[2].buffer(),
                parameters[3].buffer(),
                parameters[4].buffer(),
                parameters[5].buffer(),
                parameters[6].buffer(),
                parameters[7].buffer(),
                dataset.labels.buffer(),
                total_loss.buffer(),
                dataset.samples,
                batch_size,
                inputs,
                widths[0],
                classes,
                learning_rate,
                flush_every: flush_every,
                correct_acc: correct,
                hidden2: widths[1],
                hidden3: widths[2]
            )
        }
        var start = 0
        var batches = 0
        var processed = 0
        while start < dataset.samples {
            let (batch_features, batch_labels) = self._fused_batch(loader, dataset, start, batch_size)
            let count = batch_features.shape[0]
            if count != batch_size and processed > 0 {
                batch_features.free()
                batch_labels.free()
                break
            }
            let correct = if total_correct is null { null } else { total_correct.buffer() }
            if hidden_layers == 1 {
                gpu.mlp_sgd_step(
                    batch_features.buffer(),
                    parameters[0].buffer(),
                    parameters[1].buffer(),
                    parameters[2].buffer(),
                    parameters[3].buffer(),
                    batch_labels.buffer(),
                    total_loss.buffer(),
                    count,
                    inputs,
                    widths[0],
                    classes,
                    learning_rate,
                    correct_acc: correct
                )
            } else {
                gpu.mlp3_sgd_step(
                    batch_features.buffer(),
                    parameters[0].buffer(),
                    parameters[1].buffer(),
                    parameters[2].buffer(),
                    parameters[3].buffer(),
                    parameters[4].buffer(),
                    parameters[5].buffer(),
                    parameters[6].buffer(),
                    parameters[7].buffer(),
                    batch_labels.buffer(),
                    total_loss.buffer(),
                    count,
                    inputs,
                    widths[0],
                    classes,
                    learning_rate,
                    correct_acc: correct,
                    hidden2: widths[1],
                    hidden3: widths[2]
                )
            }
            batch_features.free()
            batch_labels.free()
            start += count
            processed += count
            batches += 1
            if flush_each_epoch {
                if start >= dataset.samples { gpu.flush() }
            } elif batches % flush_every == 0 or start >= dataset.samples {
                gpu.flush()
            }
        }
        return processed
    }

    fn _run_fused_bwd_epoch(self, dataset: Dataset, batch_size: int) -> Metrics {
        let optimizer = self.optimizer_value
        if optimizer is null { throw RuntimeError("model is not compiled") }
        let total_loss = Tensor.zeros([1])
        let total_correct = Tensor.zeros([1])
        defer { total_loss.free() }
        defer { total_correct.free() }
        let processed = self._fused_bwd_train(
            dataset,
            batch_size,
            optimizer,
            total_loss,
            total_correct
        )
        let loss_values = total_loss.download()
        let correct_values = total_correct.download()
        return Metrics(
            loss_values[0] / float(processed),
            100.0 * correct_values[0] / float(processed)
        )
    }

    fn _fused_bwd_train(
        self,
        dataset: Dataset,
        batch_size: int,
        optimizer: Optimizer,
        total_loss: Tensor,
        total_correct: Tensor? = null
    ) -> int {
        let hidden_layers = self._fused_relu_layers()
        let head = self.layers[self.layers.len() - 1]
        let inputs = self.input_units
        let widths = self._fused_hidden_widths()
        let classes = head.output_width()
        let parameters = self._parameters()
        let expected = (hidden_layers + 1) * 2
        if parameters.len() != expected {
            throw RuntimeError(
                f"fused MLP step needs {hidden_layers + 1} dense layers with weights and bias"
            )
        }
        if widths.len() != hidden_layers {
            throw RuntimeError("fused MLP step missing hidden widths")
        }
        let flush_every = self._flush_every()
        let loader = self._epoch_loader(dataset, batch_size)
        defer {
            if loader is not null { loader.free() }
        }
        var start = 0
        var batches = 0
        var processed = 0
        while start < dataset.samples {
            let (batch_features, batch_labels) = self._fused_batch(loader, dataset, start, batch_size)
            let count = batch_features.shape[0]
            if count != batch_size and processed > 0 {
                batch_features.free()
                batch_labels.free()
                break
            }
            let correct = if total_correct is null { null } else { total_correct.buffer() }
            if hidden_layers == 1 {
                gpu.mlp_bwd_step(
                    batch_features.buffer(),
                    parameters[0].buffer(),
                    parameters[1].buffer(),
                    parameters[2].buffer(),
                    parameters[3].buffer(),
                    batch_labels.buffer(),
                    parameters[0].grad.buffer(),
                    parameters[1].grad.buffer(),
                    parameters[2].grad.buffer(),
                    parameters[3].grad.buffer(),
                    total_loss.buffer(),
                    count,
                    inputs,
                    widths[0],
                    classes,
                    correct_acc: correct
                )
            } else {
                gpu.mlp3_bwd_step(
                    batch_features.buffer(),
                    parameters[0].buffer(),
                    parameters[1].buffer(),
                    parameters[2].buffer(),
                    parameters[3].buffer(),
                    parameters[4].buffer(),
                    parameters[5].buffer(),
                    parameters[6].buffer(),
                    parameters[7].buffer(),
                    batch_labels.buffer(),
                    parameters[0].grad.buffer(),
                    parameters[1].grad.buffer(),
                    parameters[2].grad.buffer(),
                    parameters[3].grad.buffer(),
                    parameters[4].grad.buffer(),
                    parameters[5].grad.buffer(),
                    parameters[6].grad.buffer(),
                    parameters[7].grad.buffer(),
                    total_loss.buffer(),
                    count,
                    inputs,
                    widths[0],
                    classes,
                    correct_acc: correct,
                    hidden2: widths[1],
                    hidden3: widths[2]
                )
            }
            optimizer.step(parameters)
            batch_features.free()
            batch_labels.free()
            start += count
            processed += count
            batches += 1
            if batches % flush_every == 0 or start >= dataset.samples { gpu.flush() }
        }
        return processed
    }

    #: The next batch for a fused step: drawn from the shuffled `loader` when there is one, else the window at `start`.
    fn _fused_batch(self, loader: DataLoader?, dataset: Dataset, start: int, batch_size: int) -> tuple[Tensor, Tensor] {
        if loader is not null { return loader.next_batch() }
        let count = min(batch_size, dataset.samples - start)
        return (self._slice_features(dataset, start, count), self._slice_labels(dataset, start, count))
    }

    #: The shape one batch of `dataset` arrives in.
    fn _batch_shape(self, dataset: Dataset, count: int) -> list[int] {
        if dataset.features.rank() == 4 {
            let shape = dataset.image_shape
            if shape is null { throw RuntimeError("NHWC dataset missing image_shape") }
            return [count, shape[0], shape[1], shape[2]]
        }
        return [count, dataset.feature_count]
    }

    fn _slice_features(self, dataset: Dataset, start: int, count: int) -> Tensor {
        let width = dataset.feature_count
        if dataset.features.rank() == 4 {
            let shape = dataset.image_shape
            if shape is null { throw RuntimeError("NHWC dataset missing image_shape") }
            return dataset.features.view(start * width, [count, shape[0], shape[1], shape[2]])
        }
        return dataset.features.view(start * width, [count, width])
    }

    #: MPS convolutions run a third slower on a window into the dataset than on a buffer of its own.
    fn _packed_images(self, window: Tensor) -> Tensor {
        if window.rank() != 4 { return window }
        let packed = Tensor(window.shape)
        copy_into(window, packed)
        window.free()
        return packed
    }

    fn _slice_labels(self, dataset: Dataset, start: int, count: int) -> Tensor {
        return dataset.labels.view(start, [count])
    }

    fn _parameters(self) -> list[Tensor] {
        let cached = self.cached_parameters
        if cached is not null { return cached }
        var parameters: list[Tensor] = []
        for layer in self.layers { parameters.extend(layer.parameters()) }
        self.cached_parameters = parameters
        return parameters
    }

    fn _ensure_grads(self) -> void {
        for parameter in self._parameters() {
            if parameter.grad is null {
                let gradient = Tensor(parameter.shape)
                gradient.zero_()
                parameter.grad = gradient
            }
        }
    }

    fn _zero_grad(self) -> void {
        for parameter in self._parameters() {
            let gradient = parameter.grad
            if gradient is not null { gradient.zero_() }
        }
    }

    fn _refresh_execution_plan(self, batch_size: int) -> void {
        if self.input_units == 0 { return }
        let loss = self.loss_value
        var static_step = loss is not null and
            loss.is_sparse_categorical() and
            not loss.is_from_logits()
        if static_step {
            for layer in self.layers {
                if not layer.supports_static() {
                    static_step = false
                    break
                }
            }
        }
        var layer_widths: list[int] = []
        for layer in self.layers { layer_widths.push(layer.output_width()) }
        self.plan_value = ExecutionPlan(self.input_units, batch_size, layer_widths, static_step)
    }

    fn _static_step_active(self, batch_size: int) -> bool {
        let _ = batch_size
        if self.fused_sgd or self.fused_mlp_step { return false }
        let loss = self.loss_value
        if loss is null or not loss.is_sparse_categorical() or loss.is_from_logits() {
            return false
        }
        for layer in self.layers {
            if not layer.supports_static() { return false }
        }
        return true
    }

    @trace
    fn _static_forward(self, x: Tensor) -> list[Tensor] {
        var activations: list[Tensor] = []
        var current = x
        for layer in self.layers {
            current = layer.static_forward(current)
            activations.push(current)
        }
        return activations
    }

    @trace
    fn _static_backward(
        self,
        batch_features: Tensor,
        activations: list[Tensor],
        delta: Tensor
    ) -> void {
        var upstream = delta
        var index = self.layers.len() - 1
        while index >= 0 {
            let layer = self.layers[index]
            let input = if index == 0 { batch_features } else { activations[index - 1] }
            let output = activations[index]
            let d_input = layer.static_backward(input, output, upstream)
            if upstream is not delta { upstream.free() }
            upstream = d_input
            index -= 1
        }
        delta.free()
        upstream.free()
    }

    @trace
    fn _static_train_batch(
        self,
        batch_features: Tensor,
        batch_labels: Tensor,
        total_loss: Tensor,
        count: int
    ) -> list[Tensor] {
        let optimizer = self.optimizer_value
        if optimizer is null { throw RuntimeError("model is not compiled") }
        let activations = self._static_forward(batch_features)
        let prediction = activations[activations.len() - 1]
        self._zero_grad()
        let (loss, delta) = sparse_ce_with_delta(prediction, batch_labels, total_loss, count)
        let scaler = self._active_scaler()
        if scaler is not null { scaler.scale_seed(delta) }
        enter_backward()
        if scaler is not null { half.enter_scaled_backward() }
        defer {
            leave_backward()
            if scaler is not null { half.leave_scaled_backward() }
        }
        self._static_backward(batch_features, activations, delta)
        if scaler is not null {
            scaler.step(optimizer, self._parameters()).free()
        } else {
            optimizer.step(self._parameters())
        }
        loss.free()
        return activations
    }

    #: One batch through the static path where the model has one, otherwise
    #: through autograd, adding its loss and correct count to the totals.
    fn _train_batch_eagerly(
        self,
        features: Tensor,
        labels: Tensor,
        count: int,
        total_loss: Tensor,
        total_correct: Tensor
    ) -> void {
        if self._static_step_active(count) {
            let activations = self._static_train_batch(features, labels, total_loss, count)
            add_correct_into(activations[activations.len() - 1], labels, total_correct)
            for activation in activations { activation.free() }
            return
        }
        let loss_fn = self.loss_value
        let optimizer = self.optimizer_value
        if loss_fn is null or optimizer is null { throw RuntimeError("model is not compiled") }
        let prediction = self._forward(features, training: true)
        let loss = loss_fn.forward(prediction, labels, total_loss, count)
        self._zero_grad()
        let scaler = self._active_scaler()
        let graph = if scaler is not null { scaler.backward(loss) } else { loss.backward() }
        if scaler is not null {
            scaler.step(optimizer, self._parameters()).free()
        } else {
            optimizer.step(self._parameters())
        }
        add_correct_into(prediction, labels, total_correct)
        loss.free()
        for tensor in graph { tensor.free() }
    }

    #: One epoch through the compiled step.
    #:
    #: The plan is built for one batch size, so a short last batch is trained
    #: by the ordinary path rather than run against a graph that does not fit
    #: it. Skipping it, as this did, left the same rows untrained every epoch.
    fn _run_compiled_epoch(self, step: CompiledStep, dataset: Dataset, batch_size: int) -> Metrics {
        let total_correct = Tensor.zeros([1])
        defer { total_correct.free() }
        let scores = Tensor([batch_size, step.classes])
        defer { scores.free() }
        let batch_loss = Tensor.zeros([1])
        defer { batch_loss.free() }
        let total_loss = Tensor.zeros([1])
        defer { total_loss.free() }
        #: The graph reads a whole buffer, so a batch has to be one. Handing it
        #: a slice of the dataset would feed whatever the slice was cut from.
        let staged_features = Tensor(self._batch_shape(dataset, batch_size))
        defer { staged_features.free() }
        let staged_labels = Tensor([batch_size])
        defer { staged_labels.free() }
        var seen = 0
        var start = 0
        var committed = 0
        let loader = self._epoch_loader(dataset, batch_size)
        defer {
            if loader is not null { loader.free() }
        }
        step.resume()
        while start < dataset.samples {
            var count = min(batch_size, dataset.samples - start)
            var batch_features: Tensor
            var batch_labels: Tensor
            if loader is not null {
                if not loader.has_next() { break }
                let (features, labels) = loader.next_batch()
                batch_features = features
                batch_labels = labels
                count = batch_features.shape[0]
            } else {
                batch_features = self._slice_features(dataset, start, count)
                batch_labels = self._slice_labels(dataset, start, count)
            }
            if count != batch_size {
                #: Settled, the parameters and the optimiser's state are where
                #: the ordinary path keeps them, so it can take this batch and
                #: the step go on from what it did.
                step.settle()
                self._train_batch_eagerly(
                    batch_features,
                    batch_labels,
                    count,
                    total_loss,
                    total_correct
                )
                step.resume()
                seen += count
                batch_features.free()
                batch_labels.free()
                start += count
                continue
            }
            copy_into(batch_features, staged_features)
            copy_into(batch_labels, staged_labels)
            step.step_into(staged_features, staged_labels, scores, batch_loss)
            #: Kept on the device and summed there. Reading the loss here would
            #: wait for the step that produced it, every batch.
            add_scaled_into(batch_loss, total_loss, count)
            seen += count
            add_correct_into(scores, staged_labels, total_correct)
            batch_features.free()
            batch_labels.free()
            start += count
            committed += 1
            if committed % step.flush_every() == 0 or start >= dataset.samples { gpu.flush() }
        }
        step.settle()
        let loss_values = total_loss.download()
        let correct_values = total_correct.download()
        let counted = if seen > 0 { float(seen) } else { 1.0 }
        return Metrics(loss_values[0] / counted, 100.0 * correct_values[0] / counted)
    }

    fn _run_static_epoch(self, dataset: Dataset, batch_size: int, training: bool) -> Metrics {
        let loss_fn = self.loss_value
        let optimizer = self.optimizer_value
        if loss_fn is null or optimizer is null { throw RuntimeError("model is not compiled") }

        let total_loss = Tensor.zeros([1])
        let total_correct = Tensor.zeros([1])
        defer { total_loss.free() }
        defer { total_correct.free() }
        let flush_every = 8
        var start = 0
        var batches = 0
        let loader = self._epoch_loader(dataset, batch_size)
        defer {
            if loader is not null { loader.free() }
        }
        while start < dataset.samples {
            var count = min(batch_size, dataset.samples - start)
            var batch_features: Tensor
            var batch_labels: Tensor
            if loader is not null {
                if not loader.has_next() { break }
                let (features, labels) = loader.next_batch()
                batch_features = features
                batch_labels = labels
                count = batch_features.shape[0]
            } else {
                batch_features = self._slice_features(dataset, start, count)
                batch_labels = self._slice_labels(dataset, start, count)
            }
            let activations = if training {
                self._static_train_batch(batch_features, batch_labels, total_loss, count)
            } else {
                self._static_forward(batch_features)
            }
            let prediction = activations[activations.len() - 1]

            if not training {
                let loss = loss_fn.forward(prediction, batch_labels, total_loss, count)
                let graph = loss.discard_graph()
                loss.free()
                for tensor in graph { tensor.free() }
            }
            add_correct_into(prediction, batch_labels, total_correct)

            batch_features.free()
            batch_labels.free()
            for activation in activations { activation.free() }
            start += count
            batches += 1
            if batches % flush_every == 0 or start >= dataset.samples { gpu.flush() }
        }
        let loss_values = total_loss.download()
        let correct_values = total_correct.download()
        return Metrics(
            loss_values[0] / float(dataset.samples),
            100.0 * correct_values[0] / float(dataset.samples)
        )
    }

    fn _clear_grad(self) -> void {
        for parameter in self._parameters() {
            let gradient = parameter.grad
            if gradient is not null {
                gradient.free()
                parameter.grad = null
            }
        }
    }

    fn _check_live(self) -> void {
        if self.freed { throw RuntimeError("this Sequential model has already been freed") }
    }
}

#: Free `consumed`, a layer's input no graph recorded, now that the layer has
#: produced `produced` from it. A view (`Flatten` reshapes) may share its
#: memory, so then it is tied to the view's lifetime instead.
fn release_consumed(consumed: Tensor, produced: Tensor) -> void {
    if not produced.borrowed {
        consumed.free()
        return
    }
    if produced.backing is null { produced.backing = consumed }
}
