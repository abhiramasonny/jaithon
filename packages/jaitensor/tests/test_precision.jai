#: Half-precision products: float16 and bfloat16 operands, float32 accumulation.
import jaitensor as jt
import jaitensor.gemm.half as half
import std.gpu as gpu
import std.math as math
from jaitensor.gemm import dispatch, dispatch_batched, planned_backend
from jaitensor.ops import matmul_backend
from jaitensor.ops.matmul import raw_matmul, raw_matmul_batched
from jaitensor.ops.attention import planned_attention_route
from jaitensor.ops.attention_route import reload_attention_routes
from jaitensor.tensor import Tensor
from std.io import Path
from std.os import env, pid, set_env, temp_dir, unset_env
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
    let wide = attention_run(
        seq,
        heads,
        causal,
        "fp32",
        "fp32",
        hd: hd,
        kv_seq: kv_seq,
        weight: weight
    )
    let gemm_shape = not causal and kv_seq == 0 and hd == 64 and seq % 64 == 0
    for route in if gemm_shape { ["gemm", "flash"] } else { ["flash"] } {
        let label = f"seq {seq} kv {kv_seq} heads {heads} hd {hd} causal {causal} {precision} {route}"
        with_route(route, fn() -> void {
            let narrow = attention_run(seq, heads, causal, precision, backward ?? precision, hd: hd, kv_seq: kv_seq, weight: weight)
            assert_narrow_close(narrow, wide, precision, backward, label)
        })
    }
}

#: Run `body` with every recorded attention forced onto `route`.
fn with_route(route: str, body: fn() -> void) -> void {
    set_env("JAITENSOR_ATTN_ROUTE", route)
    reload_attention_routes()
    defer {
        unset_env("JAITENSOR_ATTN_ROUTE")
        reload_attention_routes()
    }
    body()
}

fn assert_narrow_close(
    narrow: list[list[float]],
    wide: list[list[float]],
    precision: str,
    backward: str?,
    label: str
) -> void {
    let brain = precision == "bf16" or backward == "bf16"
    let forward_bound = if precision == "bf16" { 2.0e-2 } else { 3.0e-3 }
    let grad_bound = if brain { 5.0e-2 } else { 1.0e-2 }
    assert_true(narrow[0] != wide[0], f"the forward stayed float32: {label}")
    assert_true(worst_gap(narrow[0], wide[0]) < forward_bound, f"forward: {label}")
    for index in 1..4 {
        assert_true(narrow[index] != wide[index], f"gradient {index} stayed float32: {label}")
        assert_true(
            worst_gap(narrow[index], wide[index]) < grad_bound,
            f"gradient {index}: {label}"
        )
    }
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

fn test_half_attention_backward_in_another_precision_than_its_forward() -> void {
    if not ready() or not half.supported("bf16") { return }
    assert_attention_close(160, 2, true, "fp16", backward: "bf16")
    assert_attention_close(160, 2, false, "bf16", backward: "fp16")
}

fn test_batched_half_attention_matches_float32() -> void {
    if not ready() { return }
    set_env("JAITENSOR_ATTN_ROUTE", "flash")
    reload_attention_routes()
    defer {
        unset_env("JAITENSOR_ATTN_ROUTE")
        reload_attention_routes()
    }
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

fn attention_grads(seq: int, heads: int, causal: bool) -> list[list[float]] {
    let dim = heads * 64
    let q = device_tensor([seq, dim], 401)
    let k = device_tensor([seq, dim], 402)
    let v = device_tensor([seq, dim], 403)
    for tensor in [q, k, v] { tensor.requires_grad = true }
    let out = jt.multi_head_attention(q, k, v, heads, causal: causal)
    let total = jt.sum(out)
    let held = total.backward()
    var results = [out.download()]
    for tensor in [q, k, v] {
        let grad = tensor.grad
        results.push(if grad is not null { grad.download() } else { [] })
    }
    for tensor in held { tensor.free() }
    for tensor in [total, out, q, k, v] { tensor.free() }
    return results
}

#: Point the route cache at a fresh file for `body`, and put everything back after.
fn with_route_cache(name: str, body: fn(Path) -> void) -> void {
    let path = Path(temp_dir()).join(f"jaitensor-{name}-{pid()}.tsv")
    if path.exists() { path.remove() }
    let previous = env("JAITENSOR_ATTN_CACHE")
    set_env("JAITENSOR_ATTN_CACHE", path.to_str())
    reload_attention_routes()
    defer {
        if previous is not null {
            set_env("JAITENSOR_ATTN_CACHE", previous)
        } else {
            unset_env("JAITENSOR_ATTN_CACHE")
        }
        unset_env("JAITENSOR_ATTN_LAZY_TUNE")
        reload_attention_routes()
        if path.exists() { path.remove() }
    }
    body(path)
}

#: A first call of a shape runs the static route and times nothing; once tuning
#: is due the pass writes one row naming a legal route, the shape runs that
#: route bit for bit as forced, and a fresh read of the cache is believed.
fn test_attention_routes_are_timed_cached_and_read_back() -> void {
    if not ready() { return }
    jt.set_matmul_precision("fp16", backward: "fp16")
    defer { jt.set_matmul_precision("fp32") }
    with_route_cache("attn-routes", fn(path: Path) -> void {
        attention_grads(256, 4, false)
        assert_true(not path.exists(), "a single call wrote the route cache")
        assert_eq(planned_attention_route(256, 256, 4, 64), "gemm")
        set_env("JAITENSOR_ATTN_LAZY_TUNE", "0")
        reload_attention_routes()
        let tuned = attention_grads(256, 4, false)
        let chosen = planned_attention_route(256, 256, 4, 64)
        assert_true(["fp32", "gemm", "flash"].contains(chosen), f"chose {chosen}")
        var rows: list[str] = []
        for line in path.read_text().split("\n") {
            if line.len() > 0 {
                rows.push(line)
            }
        }
        assert_eq(rows.len(), 1)
        assert_true(rows[0].ends_with(f"\t256\t256\t4\t64\t0\t{chosen}"), rows[0])
        var forced: list[list[list[float]]] = []
        with_route(chosen, fn() -> void {
            forced.push(attention_grads(256, 4, false))
        })
        assert_eq(tuned, forced[0])
        let flipped = if chosen == "fp32" {
            "flash"
        } else {
            "fp32"
        }
        path.write_text(rows[0].rsplit("\t", 1)[0] + "\t" + flipped + "\n")
        reload_attention_routes()
        attention_grads(256, 4, false)
        assert_eq(planned_attention_route(256, 256, 4, 64), flipped)
    })
}

#: A route the shape cannot take gives the static route, and a name that is no
#: route at all is refused on every call.
fn test_a_forced_attention_route_is_checked() -> void {
    if not ready() { return }
    jt.set_matmul_precision("fp16", backward: "fp16")
    defer { jt.set_matmul_precision("fp32") }
    with_route("gemm", fn() -> void {
        attention_grads(128, 2, true)
        assert_eq(planned_attention_route(128, 128, 2, 64, causal: true), "flash")
    })
    set_env("JAITENSOR_ATTN_ROUTE", "fastest")
    reload_attention_routes()
    defer {
        unset_env("JAITENSOR_ATTN_ROUTE")
        reload_attention_routes()
    }
    for _call in 0..2 { assert_throws(ValueError, || attention_grads(128, 2, false)) }
}
