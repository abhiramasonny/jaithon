#: The one-launch optimizer update against the kernel-per-parameter one, bit for bit.
import jaitensor as jt
import std.gpu as gpu
import std.math
from std.test import assert_eq, assert_throws
from jaitensor import Optimizer, Tensor
from jaitensor.optimizers import moment_buffers, reset_state, set_fused_updates, steps_taken

let SIZES = [5, 8, 1, 300, 4099, 64, 0, 7]

fn noise(seed: int, count: int, spread: float) -> list[float] {
    var state = (seed * 7919 + 12345) % 2147483648
    var values: list[float] = []
    for _index in 0..count {
        state = state * 48271 % 2147483647
        values.push((float(state) / 2147483648.0 - 0.5) * spread)
    }
    return values
}

fn make_params(sizes: list[int], seed: int) -> list[Tensor] {
    var params: list[Tensor] = []
    for (index, size) in sizes.enumerate() {
        params.push(Tensor([size], noise(seed + index, size, 2.0), requires_grad: true))
    }
    return params
}

fn give_grads(params: list[Tensor], seed: int, spread: float) -> void {
    for (index, param) in params.enumerate() {
        let old = param.grad
        if old is not null { old.free() }
        param.grad = Tensor([param.size], noise(seed * 31 + index, param.size, spread))
    }
}

fn same_bits(a: list[float], b: list[float], what: str) -> void {
    assert_eq(a.len(), b.len(), what)
    for index in 0..a.len() {
        if a[index] != b[index] {
            throw AssertionError(f"{what}: element {index} is {a[index]} against {b[index]}")
        }
    }
}

fn same_params(a: list[Tensor], b: list[Tensor], kind: int, plain: bool, what: str) -> void {
    for index in 0..a.len() {
        same_bits(a[index].download(), b[index].download(), f"{what} value {index}")
        let ga = a[index].grad
        let gb = b[index].grad
        if ga is not null and gb is not null {
            same_bits(ga.download(), gb.download(), f"{what} grad {index}")
        }
        assert_eq(steps_taken(a[index]), steps_taken(b[index]), f"{what} steps {index}")
        if plain or a[index].size == 0 { continue }
        let ma = moment_buffers(a[index], kind)
        let mb = moment_buffers(b[index], kind)
        for which in 0..ma.len() {
            same_bits(ma[which].download(), mb[which].download(), f"{what} moment {which} {index}")
        }
    }
}

fn free_params(params: list[Tensor]) -> void {
    reset_state(params)
    for param in params {
        let gradient = param.grad
        if gradient is not null { gradient.free() }
        param.free()
    }
}

fn optimizers() -> list[Optimizer] {
    return [
        jt.SGD(learning_rate: 0.05),
        jt.SGD(learning_rate: 0.05, momentum: 0.9),
        jt.SGD(learning_rate: 0.05, momentum: 0.9, nesterov: true),
        jt.SGD(learning_rate: 0.05, weight_decay: 0.01),
        jt.SGD(learning_rate: 0.05, momentum: 0.8, weight_decay: 0.02),
        jt.Adam(learning_rate: 0.01),
        jt.Adam(learning_rate: 0.01, weight_decay: 0.05),
        jt.AdamW(learning_rate: 0.01, weight_decay: 0.1),
    ]
}

fn run_steps(optimizer: Optimizer, params: list[Tensor], fused: bool, steps: int) -> void {
    let was = set_fused_updates(fused)
    for step in 0..steps {
        give_grads(params, step + 1, 1.0)
        optimizer.step(params)
    }
    let _ = set_fused_updates(was)
}

fn test_every_kind_matches_the_per_parameter_update_bit_for_bit() -> void {
    if not jt.is_available() { return }
    for optimizer in optimizers() {
        let reference = make_params(SIZES, 3)
        let fused = make_params(SIZES, 3)
        run_steps(optimizer, reference, false, 3)
        run_steps(optimizer, fused, true, 3)
        let plain = optimizer.kind() == 0 and optimizer.settings()[1] == 0.0
        same_params(reference, fused, optimizer.kind(), plain, optimizer.name())
        free_params(reference)
        free_params(fused)
    }
}

fn test_more_parameters_than_one_table_holds() -> void {
    if not jt.is_available() { return }
    var sizes: list[int] = []
    for index in 0..300 { sizes.push(1 + index % 9) }
    let optimizer = jt.Adam(learning_rate: 0.02)
    let reference = make_params(sizes, 11)
    let fused = make_params(sizes, 11)
    run_steps(optimizer, reference, false, 2)
    run_steps(optimizer, fused, true, 2)
    same_params(reference, fused, 1, false, "many")
    free_params(reference)
    free_params(fused)
}

fn view_params(parent: Tensor, sizes: list[int]) -> list[Tensor] {
    var params: list[Tensor] = []
    var offset = 3
    for size in sizes {
        params.push(parent.view(offset, [size]))
        offset += size + 1
    }
    return params
}

fn test_parameters_that_are_views_into_one_buffer() -> void {
    if not jt.is_available() { return }
    let sizes = [4, 9, 130]
    let left = Tensor([200], noise(5, 200, 2.0))
    let right = Tensor([200], noise(5, 200, 2.0))
    let reference = view_params(left, sizes)
    let fused = view_params(right, sizes)
    let optimizer = jt.SGD(learning_rate: 0.1, momentum: 0.5)
    run_steps(optimizer, reference, false, 2)
    run_steps(optimizer, fused, true, 2)
    same_bits(left.download(), right.download(), "parents")
    same_params(reference, fused, 0, false, "views")
    reset_state(reference)
    reset_state(fused)
    left.free()
    right.free()
}

fn clipped_against_reference(sizes: list[int]) -> void {
    for optimizer in [jt.Adam(learning_rate: 0.01), jt.SGD(learning_rate: 0.1, momentum: 0.9)] {
        let reference = make_params(sizes, 21)
        let fused = make_params(sizes, 21)
        let was = set_fused_updates(false)
        for step in 0..3 {
            give_grads(reference, step + 7, 4.0)
            give_grads(fused, step + 7, 4.0)
            let expected = jt.clip_grad_norm(reference, 1.5)
            optimizer.step(reference)
            let norm = jt.fused_step(optimizer, fused, max_norm: 1.5)
            same_bits(expected.download(), norm.download(), "norm")
            expected.free()
            norm.free()
        }
        let _ = set_fused_updates(was)
        same_params(reference, fused, optimizer.kind(), false, "clipped")
        free_params(reference)
        free_params(fused)
    }
}

fn test_fused_clipping_matches_clip_grad_norm_then_step() -> void {
    if not jt.is_available() { return }
    clipped_against_reference(SIZES)
}

fn test_fused_clipping_over_several_tables() -> void {
    if not jt.is_available() { return }
    var sizes: list[int] = []
    for index in 0..300 { sizes.push(if index % 50 == 0 { 9000 } else { 1 + index % 13 }) }
    clipped_against_reference(sizes)
}

fn test_fused_unscaling_matches_scaled_gradients() -> void {
    if not jt.is_available() { return }
    let optimizer = jt.AdamW(learning_rate: 0.01, weight_decay: 0.1)
    let reference = make_params(SIZES, 41)
    let fused = make_params(SIZES, 41)
    let scale = Tensor([1], [0.6875])
    let found = Tensor([1], [5.0])
    let was = set_fused_updates(false)
    for step in 0..2 {
        give_grads(fused, step + 3, 1024.0)
        give_grads(reference, step + 3, 1024.0)
        for param in reference {
            let gradient = param.grad
            if gradient is not null { gradient.upload(gradient.download().map(|g| g * 0.6875)) }
        }
        let expected = jt.clip_grad_norm(reference, 2.0)
        optimizer.step(reference)
        let norm = jt.fused_step(
            optimizer,
            fused,
            max_norm: 2.0,
            grad_scale: scale,
            found_inf: found
        )
        same_bits(expected.download(), norm.download(), "unscaled norm")
        assert_eq(found.download()[0], 0.0)
        expected.free()
        norm.free()
    }
    let _ = set_fused_updates(was)
    same_params(reference, fused, 4, false, "unscaled")
    scale.free()
    found.free()
    free_params(reference)
    free_params(fused)
}

#: A non-finite gradient skips the whole step on the device; `undo_step` puts
#: the count back, and the next step is the one a run without the bad step
#: would have taken.
fn test_a_nonfinite_gradient_skips_the_step() -> void {
    if not jt.is_available() { return }
    let optimizer = jt.Adam(learning_rate: 0.01)
    let reference = make_params(SIZES, 51)
    let fused = make_params(SIZES, 51)
    let found = Tensor([1], [0.0])
    give_grads(reference, 1, 1.0)
    give_grads(fused, 1, 1.0)
    let was = set_fused_updates(false)
    optimizer.step(reference)
    let _ = set_fused_updates(was)
    jt.fused_step(optimizer, fused, skip_nonfinite: true, found_inf: found).free()
    let before = fused[3].download()
    give_grads(fused, 2, 1.0)
    let poisoned = fused[3].grad
    if poisoned is not null {
        var values = poisoned.download()
        values[7] = math.INF
        poisoned.upload(values)
    }
    jt.fused_step(optimizer, fused, skip_nonfinite: true, found_inf: found).free()
    assert_eq(found.download()[0], 1.0)
    same_bits(before, fused[3].download(), "skipped")
    assert_eq(steps_taken(fused[3]), 2)
    jt.undo_step(fused)
    assert_eq(steps_taken(fused[3]), 1)
    give_grads(reference, 3, 1.0)
    give_grads(fused, 3, 1.0)
    let _off = set_fused_updates(false)
    optimizer.step(reference)
    let _on = set_fused_updates(was)
    jt.fused_step(optimizer, fused, skip_nonfinite: true, found_inf: found).free()
    assert_eq(found.download()[0], 0.0)
    same_params(reference, fused, 1, false, "after skip")
    found.free()
    free_params(reference)
    free_params(fused)
}

fn test_fused_step_refuses_bad_arguments() -> void {
    if not jt.is_available() { return }
    let params = make_params([3, 4], 61)
    give_grads(params, 1, 1.0)
    let optimizer = jt.SGD(learning_rate: 0.1)
    let _bound = assert_throws(ValueError, || jt.fused_step(optimizer, params, max_norm: 0.0))
    let _twice = assert_throws(ValueError, || jt.fused_step(optimizer, [params[0], params[0]]))
    let bare = Tensor([2], [1.0, 2.0], requires_grad: true)
    let _bare = assert_throws(RuntimeError, || jt.fused_step(optimizer, [params[0], bare]))
    bare.free()
    free_params(params)
}

#: A parameter listed twice is stepped twice, as the per-parameter path does.
fn test_a_repeated_parameter_falls_back_to_one_kernel_each() -> void {
    if not jt.is_available() { return }
    let optimizer = jt.SGD(learning_rate: 0.5)
    let reference = make_params([4], 71)
    let fused = make_params([4], 71)
    give_grads(reference, 1, 1.0)
    give_grads(fused, 1, 1.0)
    let was = set_fused_updates(false)
    optimizer.step([reference[0], reference[0]])
    let _ = set_fused_updates(true)
    optimizer.step([fused[0], fused[0]])
    let _back = set_fused_updates(was)
    same_bits(reference[0].download(), fused[0].download(), "twice")
    free_params(reference)
    free_params(fused)
}

fn test_a_nan_gradient_skips_the_step_too() -> void {
    if not jt.is_available() { return }
    let optimizer = jt.AdamW(learning_rate: 0.01)
    let params = make_params(SIZES, 81)
    let found = Tensor([1], [0.0])
    give_grads(params, 1, 1.0)
    let poisoned = params[4].grad
    if poisoned is not null {
        var values = poisoned.download()
        values[4000] = math.NAN
        poisoned.upload(values)
    }
    let before = params[0].download()
    jt.fused_step(optimizer, params, max_norm: 1.0, skip_nonfinite: true, found_inf: found).free()
    assert_eq(found.download()[0], 1.0)
    same_bits(before, params[0].download(), "nan skipped")
    found.free()
    free_params(params)
}
