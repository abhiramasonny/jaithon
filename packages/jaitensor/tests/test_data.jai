#: `Dataset` and the loader: how a batch is built and what shuffling has to keep.
import jaitensor as jt
import std.gpu as gpu
from jaitensor import Sequential
from jaitensor.host import set_host_route
from std.gpu import Buffer
from std.random import Random
from std.test import assert_eq, assert_near, assert_throws

#: The shift (dx, dy) and flip that turn `source` image `n` into `output`
#: image `n`, as `[dx, dy, flip]`, or an empty list when none does. Pixels
#: brought in from outside the image are zero; the source holds no zeros.
fn crop_that_made(
    source: list[float],
    output: list[float],
    n: int,
    height: int,
    width: int,
    channels: int,
    padding: int
) -> list[int] {
    let per = height * width * channels
    for flip in [0, 1] {
        for dy in -padding..=padding {
            for dx in -padding..=padding {
                var same = true
                for y in 0..height {
                    for x in 0..width {
                        let sx = (if flip == 1 { width - 1 - x } else { x }) + dx
                        let sy = y + dy
                        for c in 0..channels {
                            let want = if sx >= 0 and sx < width and sy >= 0 and sy < height {
                                source[n * per + (sy * width + sx) * channels + c]
                            } else {
                                0.0
                            }
                            if output[n * per + (y * width + x) * channels + c] != want {
                                same = false
                            }
                        }
                    }
                }
                if same { return [dx, dy, flip] }
            }
        }
    }
    return []
}

#: Every image comes out as itself shifted by at most `padding` each way,
#: zero-filled, and mirrored or not: a crop of the padded image. A seed gives
#: the same batch every time and another seed another batch, and across a
#: batch every kind of crop turns up.
fn test_random_crop_flip_is_a_seeded_padded_crop() -> void {
    if not jt.is_available() { return }
    let images = 64
    let height = 5
    let width = 6
    let channels = 2
    let padding = 2
    let size = images * height * width * channels
    let source = jt.Tensor(
        [images, height, width, channels],
        [float(index + 1) for index in 0..size]
    )
    let values = source.download()
    let first = jt.random_crop_flip(source, padding: padding, seed: 11)
    let again = jt.random_crop_flip(source, padding: padding, seed: 11)
    let other = jt.random_crop_flip(source, padding: padding, seed: 12)
    let a = first.download()
    assert_eq(a, again.download())
    assert a != other.download()
    var shifts: dict[str, bool] = {}
    var flips = 0
    for n in 0..images {
        let crop = crop_that_made(values, a, n, height, width, channels, padding)
        assert crop.len() == 3, f"image {n} is not a crop of its source"
        shifts[f"{crop[0]},{crop[1]}"] = true
        flips += crop[2]
    }
    assert shifts.len() >= 15, f"only {shifts.len()} of 25 shifts in 64 images"
    assert flips > 16 and flips < 48, f"{flips} of 64 flipped"

    #: Without flipping, every crop is an unflipped one; written in place.
    let held = jt.Tensor(source.shape)
    jt.random_crop_flip_into(source, held, padding: padding, seed: 11, flip: false)
    let unflipped = held.download()
    for n in 0..images {
        let crop = crop_that_made(values, unflipped, n, height, width, channels, padding)
        assert crop.len() == 3 and crop[2] == 0, f"image {n} flipped or not a crop"
    }
    #: No padding and no flip is a copy.
    jt.random_crop_flip_into(source, held, padding: 0, seed: 5, flip: false)
    assert_eq(held.download(), values)
    let _self = assert_throws(ValueError, || jt.random_crop_flip_into(source, source))
    let _flat = assert_throws(ValueError, || jt.random_crop_flip(jt.Tensor([4, 3])))
    for tensor in [source, first, again, other, held] { tensor.free() }
}

#: The highest handle among the next 256 buffers. Handles are handed out
#: lowest free slot first, so this stays put while everything made in between
#: is freed, and climbs by one for every handle something kept below it. (One
#: probe is not enough: a kept handle can sit above a slot a later free opens.)
fn handle_frontier() -> int {
    var probes: list[Buffer] = []
    var top = 0
    for _index in 0..256 {
        let probe = Buffer(1)
        top = max(top, probe.handle_of())
        probes.push(probe)
    }
    for probe in probes { probe.free() }
    return top
}

#: A convolution and batch norm, which `fit` trains by the generic path.
fn picture_model(learning_rate: float) -> Sequential {
    let model = jt.Sequential(
        [
            jt.Conv2d(16, 3, padding: 1, in_channels: 3),
            jt.BatchNorm2d(relu: true),
            jt.MaxPool2d(2),
            jt.Flatten(),
            jt.Dense(3, activation: jt.Activation.Softmax),
        ]
    )
    model.compile(
        optimizer: jt.SGD(learning_rate: learning_rate),
        loss: jt.SparseCategoricalCrossentropy()
    )
    return model
}

fn picture_values(count: int) -> list[float] {
    var values: list[float] = []
    var seed = 9
    for _index in 0..count * 32 * 32 * 3 {
        seed = (seed * 1103515245 + 12345) % 2147483648
        values.push(float(seed % 1000) / 1000.0)
    }
    return values
}

#: A batch read from the middle of an image dataset trains exactly as the
#: same pictures do at its start. With a step too small to move a weight, the
#: second copy of a batch has to score what the first did.
fn test_an_image_batch_away_from_the_start_trains_as_at_the_start() -> void {
    if not jt.is_available() { return }
    let pictures = picture_values(128)
    let answers = [float(i % 3) for i in 0..128]
    let alone = jt.Dataset(jt.Tensor([128, 32, 32, 3], pictures), jt.Tensor([128], answers))
    defer { alone.free() }
    var twice_pictures = pictures.copy()
    twice_pictures.extend(pictures)
    var twice_answers = answers.copy()
    twice_answers.extend(answers)
    let twice = jt.Dataset(
        jt.Tensor([256, 32, 32, 3], twice_pictures),
        jt.Tensor([256], twice_answers)
    )
    defer { twice.free() }
    let first = picture_model(1.0e-30)
    defer { first.free() }
    let second = picture_model(1.0e-30)
    defer { second.free() }
    let once = first.fit(alone, epochs: 1, batch_size: 128, verbose: false, plot_path: null)
    let doubled = second.fit(twice, epochs: 1, batch_size: 128, verbose: false, plot_path: null)
    assert_eq(second.training_route(), "autograd")
    assert_eq(doubled.loss[0], once.loss[0])
    assert_eq(doubled.accuracy[0], once.accuracy[0])
}

#: Fitting and evaluating images in order keeps no device buffer behind.
fn test_an_image_fit_in_order_leaves_no_buffers() -> void {
    if not jt.is_available() { return }
    let data = jt.Dataset(
        jt.Tensor([32, 32, 32, 3], picture_values(32)),
        jt.Tensor([32], [float(i % 3) for i in 0..32])
    )
    defer { data.free() }
    let model = picture_model(0.01)
    defer { model.free() }
    model.fit(data, epochs: 1, batch_size: 8, verbose: false, plot_path: null)
    let _warm = model.evaluate(data, batch_size: 8)
    gpu.synchronize()
    let before = gpu.live_buffers()
    model.fit(data, epochs: 2, batch_size: 8, verbose: false, plot_path: null)
    let _score = model.evaluate(data, batch_size: 8)
    gpu.synchronize()
    assert_eq(model.training_route(), "autograd")
    assert_eq(gpu.live_buffers(), before)
}

fn fused_fit_losses(adam: bool, shuffle: bool) -> tuple[list[float], str] {
    var features: list[float] = []
    var labels: list[float] = []
    var seed = 5
    for index in 0..2048 {
        for _slot in 0..64 {
            seed = (seed * 1103515245 + 12345) % 2147483648
            features.push(float(seed % 1000) / 1000.0)
        }
        labels.push(float(index % 3))
    }
    let data = jt.Dataset(jt.Tensor([2048, 64], features), jt.Tensor([2048], labels))
    defer { data.free() }
    let model = jt.Sequential(
        [
            jt.Dense(512, activation: jt.Activation.Relu),
            jt.Dense(3, activation: jt.Activation.Softmax),
        ]
    )
    defer { model.free() }
    let optimizer = if adam { jt.Adam(learning_rate: 0.01) } else { jt.SGD(learning_rate: 0.1) }
    model.compile(optimizer: optimizer, loss: jt.SparseCategoricalCrossentropy())
    let history = model.fit(
        data,
        epochs: 2,
        batch_size: 128,
        verbose: false,
        plot_path: null,
        shuffle: shuffle
    )
    return (history.loss, model.training_route())
}

#: The fused MLP routes shuffle when asked, and the same seed shuffles the same way.
fn test_the_fused_routes_shuffle() -> void {
    if not jt.is_available() { return }
    let was = set_host_route(0)
    defer { set_host_route(was) }
    for (adam, route) in [(false, "fused-sgd"), (true, "fused-mlp")] {
        let (plain, plain_route) = fused_fit_losses(adam, false)
        let (shuffled, shuffled_route) = fused_fit_losses(adam, true)
        let (again, _again_route) = fused_fit_losses(adam, true)
        assert_eq(plain_route, route)
        assert_eq(shuffled_route, route)
        assert_eq(again, shuffled)
        assert shuffled[0] != plain[0]
        assert shuffled[1] != plain[1]
    }
}

#: The shuffle `DataLoader.reset` drew before it was native, kept as the reference.
fn interpreted_order(rng: Random, samples: int) -> list[float] {
    var perm: list[float] = []
    for index in 0..samples { perm.push(float(index)) }
    var i = perm.len() - 1
    while i > 0 {
        let j = int(rng.next_float() * float(i + 1))
        let bound = if j < 0 { 0 } elif j > i { i } else { j }
        let tmp = perm[i]
        perm[i] = perm[bound]
        perm[bound] = tmp
        i -= 1
    }
    return perm
}

#: The native shuffle is the interpreted one bit for bit, epoch after epoch.
fn test_the_native_shuffle_matches_the_interpreted_one() -> void {
    if not jt.is_available() { return }
    for samples in [0, 1, 2, 3, 1000, 60000] {
        for seed in [0, 1, 7, 123456789] {
            var ids: list[float] = []
            for index in 0..samples { ids.push(float(index)) }
            let data = jt.Dataset(jt.Tensor([samples, 1], ids), jt.Tensor([samples], ids))
            let loader = jt.DataLoader(data, max(samples, 1), shuffle: true, seed: seed)
            let reference = Random.with_seed(seed)
            for _epoch in 0..2 {
                let want = interpreted_order(reference, samples)
                if samples > 0 {
                    let (features, labels) = loader.next_batch()
                    assert_eq(labels.download(), want)
                    assert_eq(features.download(), want)
                    features.free()
                    labels.free()
                }
                loader.reset()
            }
            loader.free()
            data.free()
        }
    }
}
