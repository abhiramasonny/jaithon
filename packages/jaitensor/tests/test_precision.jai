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

fn test_default_precision_is_set_per_pass() -> void {
    half.set_default_precision("bf16", backward: "fp16")
    defer { half.set_default_precision("fp32") }
    assert_eq(half.default_precision(), "bf16")
    assert_eq(half.default_precision(backward: true), "fp16")
    assert_eq(jt.matmul_precision(backward: true), "fp16")
}

fn attention_run(
    seq: int,
    heads: int,
    causal: bool,
    forward: str,
    backward: str
) -> list[list[float]] {
    jt.set_matmul_precision("fp32", backward: backward)
    defer { jt.set_matmul_precision("fp32") }
    let dim = heads * 64
    let q = device_tensor([seq, dim], 101)
    let k = device_tensor([seq, dim], 102)
    let v = device_tensor([seq, dim], 103)
    let weights = device_tensor([seq, dim], 104)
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
