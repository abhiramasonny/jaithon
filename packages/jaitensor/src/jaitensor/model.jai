#: Keras-style sequential models; the routes they train and predict on live in `model/`.
import std.gpu as gpu
import std.gpu.host as accel
import std.json as json
from std.io import read_file, write_file
from std.random import Random
from std.time import Instant
from .data import DataLoader, Dataset
from .layers import Dense, Flatten, Layer
from .ops import add_correct_into, add_scaled_into, argmax, copy_into, softmax, warmup_kernels as warmup_ops
from .optimizers import Optimizer, SGD, reset_state, prepare_state
from .optimizers import warmup_kernels as warmup_opt
from .losses import Loss, SparseCategoricalCrossentropy, sparse_ce_with_delta, warmup_kernels as warmup_loss
from .compiled import CompiledStep, compile_step, flat_step_wanted, prefer_fused_mlp_step
from .compiled import compiled_step_allowed
from .replay import REPLAY_MAX_WORK_ADAM, REPLAY_MAX_WORK_MOMENTUM, REPLAY_MAX_WORK_SGD, replay_policy
from .plan import ExecutionPlan
from .tensor import Tensor, enter_backward, leave_backward
from .amp import LossScaler
import .gemm.half as half
from .ane import default_device, strict_default
import std.device as sched
from .model.history import History, Metrics
from .model.routing import MAX_ROUTERS, ROUTER_BYTES, PredictRoutes
from .model.host_route import host_epoch_wins, host_infer_wins, host_predict, release_consumed, run_host_epoch
from .model.fused import can_fuse_mlp_step, can_fuse_sgd, fused_bwd_train, fused_sgd_train, slice_features, slice_labels
export { History, Metrics }
export { MAX_ROUTERS, ROUTER_BYTES }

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
    var routes: PredictRoutes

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
        self.routes = PredictRoutes()
    }

    #: Configure the optimizer and loss used by `fit`/`evaluate`.
    #:
    #: Recompiling a built model resets the optimizer state of its parameters
    #: and drops any compiled step, which carries that state in its graph.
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
    #: `compile` was given, or else one made on the first `fit`. Null in
    #: float32 or bfloat16. The hand-fused MLP routes run float16 unscaled.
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
    #: the CPU route (`jaitensor.host`).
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
    #: `batch_size`: chunking would need a device-side slice view this
    #: package doesn't have yet, so the whole input is processed at once.
    #: `batch_size` is still validated for call-site compatibility with
    #: code written against a chunked version. The returned tensor is
    #: detached (see `Tensor.detach`): it never carries a live gradient
    #: graph, since this method already freed that graph's intermediates
    #: before returning.
    #:
    #: `device` is "gpu", "ane" (the neural engine, in half precision), "cpu"
    #: or "auto", which measures them per input shape and keeps the fastest
    #: (see `ane.InferenceRouter`); the default is "auto" unless
    #: `JAITHON_INFER_DEVICE` names another. `strict: true` (or
    #: `JAITHON_INFER_STRICT=1`) keeps the GPU's full-precision answer. "auto"
    #: exports the weights only when `std.device.export_pays`, compiling in the
    #: background, and any export is redone when a parameter's `version` moves.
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
            if host_infer_wins(self.layers, features.shape[0], self.host_route) {
                return host_predict(self.layers, features)
            }
            if wanted == "gpu" or strict or strict_default() { return self._gpu_predict(features) }
        }
        return self._routed_predict(features, wanted)
    }

    #: Drop every exported program, because the weights it froze have moved.
    fn _drop_routes(self) -> void { self.routes.drop(self._parameter_stamp()) }

    fn _parameter_stamp(self) -> int {
        if self.input_units == 0 { return 0 }
        var stamp = 0
        for layer in self.layers {
            for parameter in layer.parameters() {
                stamp += parameter.version * 1000003 + parameter.id
            }
        }
        return stamp
    }

    fn _routed_predict(self, features: Tensor, device: str) -> Tensor {
        return self.routes.predict(
            features,
            device,
            self.layers,
            self.input_shape,
            self.mixed_precision,
            self._parameter_stamp(),
            self.parameter_count,
            self._gpu_predict
        )
    }

    #: How many input shapes hold an exported program at once.
    pub fn routed_shapes(self) -> int { return self.routes.count() }

    #: Which device the last "auto" router for `rows` input rows settled on,
    #: or "" when there is none yet.
    pub fn inference_route(self, rows: int) -> str {
        return self.routes.route([rows, self.input_units])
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
        let probabilities = self.predict(
            features,
            batch_size: batch_size,
            device: device,
            strict: strict
        )
        defer { probabilities.free() }
        if probabilities.rank() == 2 and
            host_infer_wins(self.layers, features.shape[0], self.host_route) {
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
        self.fused_sgd = can_fuse_sgd(
            self.layers,
            self.input_units,
            self.loss_value,
            self.optimizer_value
        )
        self.fused_mlp_step = can_fuse_mlp_step(
            self.layers,
            self.input_units,
            self.loss_value,
            self.optimizer_value
        )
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
                batch_features = self._packed_images(slice_features(dataset, start, count))
                batch_labels = slice_labels(dataset, start, count)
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

    fn _host_epoch_wins(self, dataset: Dataset, batch_size: int, training: bool) -> bool {
        let replay = self._replay_step_seconds
        return host_epoch_wins(self.layers, self._parameters(), self.loss_value, self.optimizer_value, dataset, batch_size, training, self.shuffle_batches, fn(products: list[list[int]], moments: int) -> float {
            return replay(dataset, batch_size, products, moments)
        })
    }

    #: What a replayed step (`replay`) would cost this fit a batch, or -1 when
    #: the GPU route would not replay it.
    fn _replay_step_seconds(
        self,
        dataset: Dataset,
        batch_size: int,
        products: list[list[int]],
        moments: int
    ) -> float {
        let wanted = replay_policy()
        if wanted == 0 or not compiled_step_allowed() { return -1.0 }
        if half.default_precision() != half.FP32 or
            half.default_precision(backward: true) != half.FP32 {
            return -1.0
        }
        if self.fused_sgd or self.fused_mlp_step and prefer_fused_mlp_step() { return -1.0 }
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

    fn _run_host_epoch(self, dataset: Dataset, batch_size: int, training: bool) -> Metrics {
        let optimizer = self.optimizer_value
        if optimizer is null { throw RuntimeError("model is not compiled") }
        if self.shuffle_batches { self.epochs_run += 1 }
        return run_host_epoch(
            self.layers,
            self._parameters(),
            optimizer,
            dataset,
            batch_size,
            training
        )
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
        let loader = self._epoch_loader(dataset, batch_size)
        defer {
            if loader is not null { loader.free() }
        }
        return fused_sgd_train(
            self.layers,
            self._parameters(),
            self.input_units,
            loader,
            dataset,
            batch_size,
            learning_rate,
            total_loss,
            total_correct,
            flush_each_epoch
        )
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
        let loader = self._epoch_loader(dataset, batch_size)
        defer {
            if loader is not null { loader.free() }
        }
        return fused_bwd_train(
            self.layers,
            self._parameters(),
            self.input_units,
            loader,
            dataset,
            batch_size,
            optimizer,
            total_loss,
            total_correct
        )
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

    #: MPS convolutions run a third slower on a window into the dataset than on a buffer of its own.
    fn _packed_images(self, window: Tensor) -> Tensor {
        if window.rank() != 4 { return window }
        let packed = Tensor(window.shape)
        copy_into(window, packed)
        window.free()
        return packed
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
                batch_features = slice_features(dataset, start, count)
                batch_labels = slice_labels(dataset, start, count)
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
                batch_features = slice_features(dataset, start, count)
                batch_labels = slice_labels(dataset, start, count)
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
