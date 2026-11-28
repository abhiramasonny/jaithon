#: Half-precision products: float16 and bfloat16 operands, float32 accumulation.
import jaitensor as jt
import jaitensor.gemm.half as half
import std.gpu as gpu
import std.math as math
from jaitensor.gemm import dispatch, dispatch_batched, planned_backend
from jaitensor.ops import matmul_backend
from jaitensor.ops.matmul import raw_matmul, raw_matmul_batched
from jaitensor.tensor import Tensor
from std.test import assert_eq, assert_throws, assert_true

let FP16_UNIT = 0.00048828125
let BF16_UNIT = 0.00390625

fn ready() -> bool { return jt.is_available() and half.supported() }

fn device_tensor(shape: list[int], seed: int, low: float = -1.0, high: float = 1.0) -> Tensor {
    let tensor = jt.Tensor(shape)
    tensor.buffer().fill_uniform(low, high, seed)
    return tensor
}

fn unit_of(precision: str) -> float {
    return if precision == "bf16" { BF16_UNIT } else { FP16_UNIT }
}

#: Every probed element within `2.2 u sum |a||b|` of the double-precision
#: product: each operand rounds once by at most `u`, and the float32
#: accumulation adds far less than the remaining tenth.
fn assert_within_rounding(
    product: list[float],
    a_vals: list[float],
    b_vals: list[float],
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    precision: str,
    a_offset: int = 0,
    b_offset: int = 0,
    out_offset: int = 0
) -> float {
    let unit = unit_of(precision)
    var worst = 0.0
    for row in [0, rows // 3, rows // 2, rows - 1] {
        for column in [0, columns // 2, columns - 1] {
            var want = 0.0
            var magnitude = 0.0
            for k in 0..inner {
                let av = if trans_a {
                    a_vals[a_offset + k * rows + row]
                } else {
                    a_vals[a_offset + row * inner + k]
                }
                let bv = if trans_b {
                    b_vals[b_offset + column * inner + k]
                } else {
                    b_vals[b_offset + k * columns + column]
                }
                want += av * bv
                magnitude += math.fabs(av * bv)
            }
            let got = product[out_offset + row * columns + column]
            let error = math.fabs(got - want) / magnitude
            if error > worst { worst = error }
            assert_true(
                error <= 2.2 * unit,
                f"{precision} {rows}x{inner}x{columns} [{row},{column}] error {error}"
            )
        }
    }
    return worst
}

fn check_product(
    rows: int,
    inner: int,
    columns: int,
    trans_a: bool,
    trans_b: bool,
    precision: str
) -> void {
    let a = if trans_a {
        device_tensor([inner, rows], 11)
    } else {
        device_tensor([rows, inner], 11)
    }
    let b = if trans_b {
        device_tensor([columns, inner], 12)
    } else {
        device_tensor([inner, columns], 12)
    }
    defer { a.free() }
    defer { b.free() }
    let product = raw_matmul(a, b, trans_a: trans_a, trans_b: trans_b, precision: precision)
    defer { product.free() }
    assert_eq(
        matmul_backend(
            rows,
            inner,
            columns,
            trans_a: trans_a,
            trans_b: trans_b,
            precision: precision
        ),
        half.backend_name(precision)
    )
    assert_within_rounding(
        product.download(),
        a.download(),
        b.download(),
        rows,
        inner,
        columns,
        trans_a,
        trans_b,
        precision
    )
}

fn test_fp16_products_stay_within_operand_rounding_for_every_transpose() -> void {
    if not ready() { return }
    for trans_a in [false, true] {
        for trans_b in [false, true] {
            check_product(256, 192, 320, trans_a, trans_b, "fp16")
            check_product(333, 129, 517, trans_a, trans_b, "fp16")
        }
    }
}

fn test_bf16_products_stay_within_operand_rounding_for_every_transpose() -> void {
    if not ready() or not half.supported("bf16") { return }
    for trans_a in [false, true] {
        for trans_b in [false, true] {
            check_product(256, 192, 320, trans_a, trans_b, "bf16")
            check_product(333, 129, 517, trans_a, trans_b, "bf16")
        }
    }
}

fn test_half_precision_is_far_closer_to_float32_than_its_bound_on_a_deep_product() -> void {
    if not ready() { return }
    let a = device_tensor([512, 4096], 21)
    let b = device_tensor([4096, 512], 22)
    defer { a.free() }
    defer { b.free() }
    let wide = raw_matmul(a, b)
    let narrow = raw_matmul(a, b, precision: "fp16")
    defer { wide.free() }
    defer { narrow.free() }
    let w = wide.download()
    let n = narrow.download()
    var scale = 0.0
    var worst = 0.0
    for i in 0..w.len() {
        scale = max(scale, math.fabs(w[i]))
        worst = max(worst, math.fabs(w[i] - n[i]))
    }
    assert_true(worst / scale < 2.0e-3, f"max error {worst} against max |C| {scale}")
    assert_true(worst > 0.0, "a half-precision product came out bitwise float32")
}

fn test_unnamed_precision_stays_float32() -> void {
    if not jt.is_available() { return }
    let a = device_tensor([256, 256], 31)
    let b = device_tensor([256, 256], 32)
    defer { a.free() }
    defer { b.free() }
    let implicit = raw_matmul(a, b)
    let explicit = raw_matmul(a, b, precision: "fp32")
    defer { implicit.free() }
    defer { explicit.free() }
    assert_eq(implicit.download(), explicit.download())
    assert_eq(jt.matmul_precision(), "fp32")
    assert_true(
        not matmul_backend(256, 256, 256).starts_with("tensor"),
        "fp32 routed to a half kernel"
    )
}

fn test_default_precision_is_set_per_pass() -> void {
    half.set_default_precision("bf16", backward: "fp16")
    defer { half.set_default_precision("fp32") }
    assert_eq(half.default_precision(), "bf16")
    assert_eq(half.default_precision(backward: true), "fp16")
    assert_eq(jt.matmul_precision(backward: true), "fp16")
}

fn test_small_and_thin_products_keep_float32_even_when_half_is_allowed() -> void {
    if not ready() { return }
    assert_true(
        not planned_backend(64, 64, 64, precision: "fp16").starts_with("tensor"),
        "64 cubed"
    )
    assert_true(
        not planned_backend(64, 65536, 64, precision: "fp16").starts_with("tensor"),
        "deep gram"
    )
    assert_true(
        not planned_backend(4096, 4096, 10, precision: "fp16").starts_with("tensor"),
        "classifier head"
    )
    assert_true(
        not planned_backend(32, 4096, 4096, precision: "fp16").starts_with("tensor"),
        "short batch"
    )
    assert_eq(planned_backend(1024, 1024, 1024, precision: "fp16"), "tensor16:1")
    assert_eq(planned_backend(1024, 1024, 1024, precision: "bf16"), "tensorbf16:1")
}

fn test_unknown_precision_is_a_value_error() -> void {
    if not jt.is_available() { return }
    let a = device_tensor([8, 8], 1)
    defer { a.free() }
    assert_throws(ValueError, || raw_matmul(a, a, precision: "fp8").free())
    assert_throws(ValueError, || jt.set_matmul_precision("half"))
}

fn test_half_product_applies_the_bias_and_activation_epilogue() -> void {
    if not ready() { return }
    let x = device_tensor([300, 200], 41)
    let w = device_tensor([200, 260], 42)
    let bias = device_tensor([260], 43)
    defer { x.free() }
    defer { w.free() }
    defer { bias.free() }
    let wide = raw_matmul(x, w, bias: bias, epilogue: 2)
    let narrow = raw_matmul(x, w, bias: bias, epilogue: 2, precision: "fp16")
    defer { wide.free() }
    defer { narrow.free() }
    let wv = wide.download()
    let nv = narrow.download()
    var negatives = 0
    for i in 0..wv.len() {
        if nv[i] < 0.0 { negatives += 1 }
        assert_true(math.fabs(wv[i] - nv[i]) < 0.02, f"element {i}: {nv[i]} against {wv[i]}")
    }
    assert_eq(negatives, 0)
}

fn test_half_product_of_a_buffer_with_itself_reads_it_once() -> void {
    if not ready() { return }
    let x = device_tensor([2048, 96], 51)
    defer { x.free() }
    let gram = raw_matmul(x, x, trans_a: true, precision: "fp16")
    defer { gram.free() }
    let values = x.download()
    assert_within_rounding(gram.download(), values, values, 96, 2048, 96, true, false, "fp16")
}

fn test_batched_half_products_honour_strides_and_a_shared_operand() -> void {
    if not ready() { return }
    let batch = 6
    let rows = 130
    let inner = 72
    let columns = 140
    let a = device_tensor([batch * rows, inner], 61)
    let shared = device_tensor([inner, columns], 62)
    let out = jt.Tensor([batch * rows, columns])
    defer { a.free() }
    defer { shared.free() }
    defer { out.free() }
    raw_matmul_batched(
        a,
        shared,
        out,
        batch,
        rows,
        inner,
        columns,
        rows * inner,
        0,
        precision: "fp16"
    )
    let got = out.download()
    let a_vals = a.download()
    let b_vals = shared.download()
    for item in [0, 3, batch - 1] {
        assert_within_rounding(
            got,
            a_vals,
            b_vals,
            rows,
            inner,
            columns,
            false,
            false,
            "fp16",
            a_offset: item * rows * inner,
            out_offset: item * rows * columns
        )
    }
}

fn test_bf16_keeps_the_range_that_fp16_loses() -> void {
    if not ready() or not half.supported("bf16") { return }
    let a = device_tensor([256, 256], 71, low: 1.0e5, high: 2.0e5)
    let b = device_tensor([256, 256], 72, low: -1.0e-3, high: 1.0e-3)
    defer { a.free() }
    defer { b.free() }
    let narrow = raw_matmul(a, b, precision: "fp16")
    let brain = raw_matmul(a, b, precision: "bf16")
    defer { narrow.free() }
    defer { brain.free() }
    assert_true(
        not math.is_finite(narrow.buffer().download(0, 1)[0]),
        "fp16 should overflow past 65504"
    )
    assert_within_rounding(
        brain.download(),
        a.download(),
        b.download(),
        256,
        256,
        256,
        false,
        false,
        "bf16"
    )
}

fn test_matmul_precision_default_reaches_forward_but_not_gradient_products() -> void {
    if not ready() { return }
    fn grads(forward: str, backward: str) -> tuple[list[float], list[float]] {
        jt.set_matmul_precision(forward, backward: backward)
        defer { jt.set_matmul_precision("fp32") }
        let a = device_tensor([256, 320], 81)
        let b = device_tensor([320, 288], 82)
        a.requires_grad = true
        b.requires_grad = true
        let product = jt.matmul(a, b)
        let total = jt.sum(product)
        let intermediates = total.backward()
        let forward_values = product.download()
        let grad = a.grad
        let grad_values = if grad is not null { grad.download() } else { [] }
        for tensor in intermediates { tensor.free() }
        total.free()
        product.free()
        a.free()
        b.free()
        return (forward_values, grad_values)
    }
    let (wide_out, wide_grad) = grads("fp32", "fp32")
    let (narrow_out, kept_grad) = grads("fp16", "fp32")
    let (_also_narrow, narrow_grad) = grads("fp16", "fp16")
    assert_true(wide_out != narrow_out, "the forward product ignored the default")
    assert_eq(kept_grad, wide_grad)
    assert_true(narrow_grad != wide_grad, "the backward product ignored its default")
    for i in 0..wide_grad.len() {
        assert_true(math.fabs(narrow_grad[i] - wide_grad[i]) < 0.05, f"grad {i}")
    }
    assert_eq(jt.matmul_precision(), "fp32")
}

fn test_dispatch_takes_precision_at_the_buffer_level() -> void {
    if not ready() { return }
    let a = device_tensor([512, 256], 91)
    let b = device_tensor([256, 384], 92)
    let out = jt.Tensor([512, 384])
    defer { a.free() }
    defer { b.free() }
    defer { out.free() }
    dispatch(a.buffer(), b.buffer(), out.buffer(), out.buffer(), 512, 256, 384, precision: "bf16")
    gpu.synchronize()
    assert_within_rounding(
        out.download(),
        a.download(),
        b.download(),
        512,
        256,
        384,
        false,
        false,
        "bf16"
    )
    let pairs = device_tensor([4 * 256, 256], 93)
    let pair_out = jt.Tensor([4 * 256, 256])
    defer { pairs.free() }
    defer { pair_out.free() }
    dispatch_batched(
        pairs.buffer(),
        pairs.buffer(),
        pair_out.buffer(),
        pair_out.buffer(),
        256,
        256,
        256,
        4,
        256 * 256,
        256 * 256,
        trans_b: true,
        precision: "fp16"
    )
    gpu.synchronize()
    let values = pairs.download()
    assert_within_rounding(
        pair_out.download(),
        values,
        values,
        256,
        256,
        256,
        false,
        true,
        "fp16",
        a_offset: 2 * 256 * 256,
        b_offset: 2 * 256 * 256,
        out_offset: 2 * 256 * 256
    )
}

fn attention_run(
    seq: int,
    heads: int,
    causal: bool,
    forward: str,
    backward: str,
    hd: int = 64,
    kv_seq: int = 0,
    weight: float = 1.0
) -> list[list[float]] {
    jt.set_matmul_precision("fp32", backward: backward)
    defer { jt.set_matmul_precision("fp32") }
    let dim = heads * hd
    let keys = if kv_seq > 0 { kv_seq } else { seq }
    let q = device_tensor([seq, dim], 101)
    let k = device_tensor([keys, dim], 102)
    let v = device_tensor([keys, dim], 103)
    let weights = device_tensor([seq, dim], 104, low: -weight, high: weight)
    q.requires_grad = true
    k.requires_grad = true
    v.requires_grad = true
    let out = jt.multi_head_attention(q, k, v, heads, causal: causal, precision: forward)
    let weighted = jt.multiply(out, weights)
    let total = jt.sum(weighted)
    let intermediates = total.backward()
    var results = [out.download()]
    for tensor in [q, k, v] {
        let grad = tensor.grad
        results.push(if grad is not null { grad.download() } else { [] })
    }
    for tensor in intermediates { tensor.free() }
    for tensor in [total, weighted, out, q, k, v, weights] { tensor.free() }
    return results
}

fn worst_gap(got: list[float], want: list[float]) -> float {
    assert_eq(got.len(), want.len())
    var scale = 0.0
    var worst = 0.0
    for i in 0..want.len() {
        scale = max(scale, math.fabs(want[i]))
        worst = max(worst, math.fabs(got[i] - want[i]))
    }
    return worst / scale
}

fn assert_attention_close(
    seq: int,
    heads: int,
    causal: bool,
    precision: str,
    hd: int = 64,
    kv_seq: int = 0,
    backward: str? = null,
    weight: float = 1.0
) -> void {
    let label = f"seq {seq} kv {kv_seq} heads {heads} hd {hd} causal {causal} {precision}"
    let wide = attention_run(seq, heads, causal, "fp32", "fp32", hd: hd, kv_seq: kv_seq, weight: weight)
    let narrow = attention_run(seq, heads, causal, precision, backward ?? precision, hd: hd, kv_seq: kv_seq, weight: weight)
    let brain = precision == "bf16" or backward == "bf16"
    let forward_bound = if precision == "bf16" { 2.0e-2 } else { 3.0e-3 }
    let grad_bound = if brain { 5.0e-2 } else { 1.0e-2 }
    assert_true(narrow[0] != wide[0], f"the forward stayed float32: {label}")
    assert_true(worst_gap(narrow[0], wide[0]) < forward_bound, f"forward: {label}")
    for index in 1..4 {
        assert_true(narrow[index] != wide[index], f"gradient {index} stayed float32: {label}")
        assert_true(worst_gap(narrow[index], wide[index]) < grad_bound, f"gradient {index}: {label}")
    }
}

fn test_half_attention_matches_float32_forward_and_backward() -> void {
    if not ready() { return }
    assert_attention_close(256, 4, false, "fp16")
    assert_attention_close(256, 4, true, "fp16")
    assert_attention_close(256, 24, false, "fp16")
}

fn test_half_attention_covers_head_widths_32_64_and_128() -> void {
    if not ready() { return }
    for hd in [32, 64, 128] {
        assert_attention_close(192, 2, false, "fp16", hd: hd)
        assert_attention_close(192, 2, true, "fp16", hd: hd)
    }
}

fn test_half_attention_handles_ragged_and_offset_lengths() -> void {
    if not ready() { return }
    assert_attention_close(100, 3, false, "fp16")
    assert_attention_close(100, 3, true, "fp16")
    assert_attention_close(77, 2, false, "fp16", kv_seq: 130)
    assert_attention_close(77, 2, true, "fp16", kv_seq: 130)
    assert_attention_close(130, 2, false, "fp16", kv_seq: 77)
}

fn test_half_attention_stays_close_on_a_long_causal_sequence() -> void {
    if not ready() { return }
    assert_attention_close(2048, 2, true, "fp16")
}

fn test_half_attention_gradients_survive_a_tiny_upstream() -> void {
    if not ready() { return }
    assert_attention_close(2048, 2, false, "fp16", hd: 32, weight: 1.0e-6)
    assert_attention_close(1024, 2, true, "fp16", weight: 1.0e-6)
    assert_attention_close(1024, 4, false, "fp16", weight: 1.0e-6)
}

fn test_half_attention_keeps_float32_where_it_does_not_pay() -> void {
    if not ready() { return }
    let wide = attention_run(256, 4, false, "fp32", "fp32")
    assert_eq(attention_run(256, 4, false, "fp16", "fp32"), wide)
    assert_eq(
        attention_run(128, 4, true, "fp16", "fp16", hd: 48),
        attention_run(128, 4, true, "fp32", "fp16", hd: 48)
    )
}

fn test_bf16_attention_stays_within_its_rounding() -> void {
    if not ready() or not half.supported("bf16") { return }
    assert_attention_close(128, 2, false, "bf16")
    assert_attention_close(128, 2, true, "bf16", hd: 128)
}

fn test_half_attention_backward_in_another_precision_than_its_forward() -> void {
    if not ready() or not half.supported("bf16") { return }
    assert_attention_close(160, 2, true, "fp16", backward: "bf16")
    assert_attention_close(160, 2, false, "bf16", backward: "fp16")
}

fn test_batched_half_attention_matches_float32() -> void {
    if not ready() { return }
    var runs: list[list[list[float]]] = []
    for precision in ["fp32", "fp16"] {
        jt.set_matmul_precision(precision, backward: precision)
        let q = device_tensor([3, 96, 128], 201)
        let k = device_tensor([3, 96, 128], 202)
        let v = device_tensor([3, 96, 128], 203)
        let weights = device_tensor([3, 96, 128], 204)
        for tensor in [q, k, v] { tensor.requires_grad = true }
        let out = jt.multi_head_attention(q, k, v, 2, causal: true)
        let weighted = jt.multiply(out, weights)
        let total = jt.sum(weighted)
        let intermediates = total.backward()
        var results = [out.download()]
        for tensor in [q, k, v] {
            let grad = tensor.grad
            results.push(if grad is not null { grad.download() } else { [] })
        }
        for tensor in intermediates { tensor.free() }
        for tensor in [total, weighted, out, q, k, v, weights] { tensor.free() }
        runs.push(results)
    }
    jt.set_matmul_precision("fp32")
    assert_true(runs[1][0] != runs[0][0], "the batched forward stayed float32")
    assert_true(worst_gap(runs[1][0], runs[0][0]) < 3.0e-3, "batched forward")
    for index in 1..4 {
        assert_true(worst_gap(runs[1][index], runs[0][index]) < 1.0e-2, f"batched gradient {index}")
    }
}

fn test_half_attention_steps_hold_no_device_memory() -> void {
    if not ready() { return }
    jt.set_matmul_precision("fp16", backward: "fp16")
    defer { jt.set_matmul_precision("fp32") }
    let q = device_tensor([128, 128], 301)
    let k = device_tensor([128, 128], 302)
    let v = device_tensor([128, 128], 303)
    for tensor in [q, k, v] { tensor.requires_grad = true }
    var live = -1
    for step in 0..4 {
        let out = jt.multi_head_attention(q, k, v, 2, causal: step % 2 == 0)
        let total = jt.sum(out)
        let intermediates = total.backward()
        for tensor in [q, k, v] {
            let grad = tensor.grad
            if grad is not null { grad.free() }
            tensor.grad = null
        }
        for tensor in intermediates { tensor.free() }
        total.free()
        out.free()
        gpu.synchronize()
        if step == 1 { live = gpu.live_buffers() }
        if step > 1 { assert_eq(gpu.live_buffers(), live) }
    }
    let unused = jt.multi_head_attention(q, k, v, 2, causal: true)
    for tensor in unused.discard_graph() { tensor.free() }
    unused.free()
    gpu.synchronize()
    assert_eq(gpu.live_buffers(), live)
    for tensor in [q, k, v] { tensor.free() }
}
