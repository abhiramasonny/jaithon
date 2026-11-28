# Mixed-precision training against float32: step time and final quality, one workload and arm per run.
#
#     jaithon run tests/bench/jaitensor/amp.jai -- <workload> <arm> <seed>
#
# With no arguments it trains one mixed epoch of mlp-compiled, as a smoke run.
#
# Workloads: mlp-compiled, mlp-fused, cnn. Arms: fp32, mixed.
# DATA_ROOT points at the directory holding fashion-mnist/ and cifar-10/.
import jaitensor as jt
from jaitensor import Activation, Conv2d, Dataset, Dense, Flatten, Layer, MaxPool2d, Sequential
from jaitensor import SGD, SparseCategoricalCrossentropy, Tensor, nhwc
from std.io import Path, read_bytes
from std.os import argv, env_or
from std.random import Random
from std.time import Instant
import std.gpu as gpu

fn read_u32(data: bytes, offset: int) -> int {
    return data[offset] << 24 | data[offset + 1] << 16 | data[offset + 2] << 8 | data[offset + 3]
}

fn load_fashion(root: Path, split: str) -> Dataset {
    let images = read_bytes(root.join(f"{split}-images-idx3-ubyte").to_str())
    let labels = read_bytes(root.join(f"{split}-labels-idx1-ubyte").to_str())
    let samples = read_u32(images, 4)
    return Dataset.from_u8(
        images,
        labels,
        samples,
        784,
        feature_offset: 16,
        label_offset: 8,
        feature_scale: 1.0 / 255.0
    )
}

fn load_cifar(root: Path, split: str, samples: int) -> Dataset {
    let images = read_bytes(root.join(f"{split}-images.bin").to_str())
    let labels = read_bytes(root.join(f"{split}-labels.bin").to_str())
    let planar = Tensor([samples, 3, 32, 32])
    planar.buffer().upload_u8(images, 0, samples * 3072, 0, 1.0 / 255.0)
    let features = nhwc(planar)
    planar.free()
    var values: list[float] = []
    for index in 0..samples { values.push(float(labels[index])) }
    return Dataset(features, Tensor([samples], values))
}

fn layers_for(workload: str) -> list[Layer] {
    if workload == "mlp-compiled" {
        return [
            Dense(1024, activation: Activation.Relu),
            Dense(1024, activation: Activation.Relu),
            Dense(10, activation: Activation.Softmax),
        ]
    }
    if workload == "mlp-fused" {
        return [Dense(2048, activation: Activation.Relu), Dense(10, activation: Activation.Softmax)]
    }
    return [
        Conv2d(64, 3, padding: 1, in_channels: 3, activation: Activation.Relu),
        MaxPool2d(2),
        Conv2d(128, 3, padding: 1, activation: Activation.Relu),
        MaxPool2d(2),
        Flatten(),
        Dense(256, activation: Activation.Relu),
        Dense(10, activation: Activation.Softmax),
    ]
}

fn reseed(model: Sequential, seed: int) -> void {
    if seed == 0 { return }
    let rng = Random.with_seed(seed)
    var fresh: list[list[float]] = []
    for values in model.get_weights() {
        var squares = 0.0
        for value in values { squares += value * value }
        let limit = (3.0 * squares / float(values.len())) ** 0.5
        var made: list[float] = []
        for _value in values { made.push((rng.next_float() * 2.0 - 1.0) * limit) }
        fresh.push(made)
    }
    model.set_weights(fresh)
}

fn median(values: list[float]) -> float {
    let sorted = values.sort()
    return sorted[sorted.len() // 2]
}

fn main() -> int {
    let args = argv()
    let smoke = args.len() < 4
    let workload = if smoke { "mlp-compiled" } else { args[1] }
    let arm = if smoke { "mixed" } else { args[2] }
    let seed = if smoke { 0 } else { int(args[3]) }
    let root = Path(env_or("DATA_ROOT", "data"))
    if smoke and not root.join("fashion-mnist").join("t10k-images-idx3-ubyte").exists() {
        print("amp\tskipped: no fashion-mnist under DATA_ROOT")
        return 0
    }
    let cnn = workload == "cnn"
    let train = if cnn {
        load_cifar(root.join("cifar-10"), "train", 50000)
    } else {
        load_fashion(root.join("fashion-mnist"), "train")
    }
    let test = if cnn {
        load_cifar(root.join("cifar-10"), "test", 10000)
    } else {
        load_fashion(root.join("fashion-mnist"), "t10k")
    }
    defer { train.free() }
    defer { test.free() }
    let model = Sequential(layers_for(workload))
    defer { model.free() }
    let optimizer = if cnn {
        SGD(learning_rate: 0.02, momentum: 0.9)
    } elif workload == "mlp-fused" {
        SGD(learning_rate: 0.05, momentum: 0.9)
    } else {
        SGD(learning_rate: 0.02, momentum: 0.9)
    }
    let batch = if cnn { 128 } else { 256 }
    let epochs = if smoke { 1 } else { int(env_or("EPOCHS", if cnn { "6" } else { "8" })) }
    model.compile(
        optimizer: optimizer,
        loss: SparseCategoricalCrossentropy(),
        mixed_precision: arm == "mixed"
    )
    model.fit(train, epochs: 1, batch_size: batch, verbose: false, plot_path: null, shuffle: true)
    reseed(model, seed)
    model.compile(
        optimizer: optimizer,
        loss: SparseCategoricalCrossentropy(),
        mixed_precision: arm == "mixed"
    )
    var times: list[float] = []
    var last_loss = 0.0
    for _epoch in 0..epochs {
        gpu.synchronize()
        let started = Instant.now()
        let history = model.fit(
            train,
            epochs: 1,
            batch_size: batch,
            verbose: false,
            plot_path: null,
            shuffle: true
        )
        gpu.synchronize()
        times.push(started.elapsed().to_seconds())
        last_loss = history.loss[0]
    }
    let steps = train.samples // batch
    let route = model.training_route()
    let step_ms = median(times) / float(steps) * 1000.0
    let scaler = model.loss_scaler()
    let narrow_scored = model.evaluate(test, batch_size: 1000)
    jt.set_matmul_precision("fp32")
    let scored = model.evaluate(test, batch_size: 1000)
    let scaling = if scaler is null {
        "-"
    } else {
        f"scale={scaler.scale} skipped={scaler.skipped_steps}"
    }
    print(
        f"amp\t{workload}\t{arm}\t{seed}\t{route}\t{step_ms:.4f}\t{last_loss:.5f}\t{scored.loss:.5f}\t{scored.accuracy:.2f}\t{narrow_scored.accuracy:.2f}\t{scaling}"
    )
    return 0
}
