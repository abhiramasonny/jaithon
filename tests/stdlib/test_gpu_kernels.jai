#: Kernels written in Jaithon: each runs on the GPU and through the typed tier on the CPU,
#: and the two must agree bit for bit; plus launch errors and interpreted std.linalg.
import std.gpu as gpu
from std.gpu import kernel, launch, array, tid, tid2, atomic_add, atomic_max, F32, I32, CPU, GPU
from std.linalg import vec3, quat, mat33, mat44, vec4, transform, float32, i32, dot, cross, length
from std.linalg import normalize, sin32, cos32, exp32, log32, atan232, round32
from std.math import sqrt
from std.random import Random
from std.test import assert_eq, assert_true, assert_throws

@kernel
fn saxpy(x: array[float32], y: array[float32], a: float32) {
    let i = tid()
    y[i] = a * x[i] + y[i]
}

@kernel
fn reduce_step(src: array[float32], dst: array[float32], n: int) {
    let i = tid()
    var s = src[2 * i]
    if 2 * i + 1 < n { s = s + src[2 * i + 1] }
    dst[i] = s
}

@kernel
fn scan_step(src: array[i32], dst: array[i32], d: int) {
    let i = tid()
    var v = src[i]
    if i >= d { v = v + src[i - d] }
    dst[i] = v
}

@kernel
fn nbody_accel(pos: array[vec3], mass: array[float32], acc: array[vec3], n: int, eps2: float32) {
    let i = tid()
    let p = pos[i]
    var a = vec3(0.0, 0.0, 0.0)
    for j in 0..n {
        let d = pos[j] - p
        let r2 = dot(d, d) + eps2
        let inv = 1.0 / sqrt(r2)
        a = a + d * (mass[j] * inv * inv * inv)
    }
    acc[i] = a
}

@kernel
fn nbody_integrate(pos: array[vec3], vel: array[vec3], acc: array[vec3], dt: float32) {
    let i = tid()
    let v = vel[i] + acc[i] * dt
    vel[i] = v
    pos[i] = pos[i] + v * dt
}

fn spring(p: vec3, q: vec3, rest: float32, k: float32) -> vec3 {
    let d = q - p
    let len = length(d)
    return d * (k * (len - rest) / len)
}

@kernel
fn cloth_forces(pos: array[vec3], force: array[vec3], w: int, h: int, rest: float32, k: float32) {
    let (x, y) = tid2()
    let i = y * w + x
    let p = pos[i]
    var f = vec3(0.0, -9.8, 0.0)
    if x + 1 < w { f = f + spring(p, pos[i + 1], rest, k) }
    if x > 0 { f = f + spring(p, pos[i - 1], rest, k) }
    if y + 1 < h { f = f + spring(p, pos[i + w], rest, k) }
    if y > 0 { f = f + spring(p, pos[i - w], rest, k) }
    force[i] = f
}

@kernel
fn ray_sphere(
    origin: array[vec3],
    dir: array[vec3],
    center: vec3,
    radius: float32,
    hit: array[float32]
) {
    let i = tid()
    let o = origin[i] - center
    let d = dir[i]
    let b = dot(o, d)
    let c = dot(o, o) - radius * radius
    let disc = b * b - c
    if disc < 0.0 {
        hit[i] = -1.0
        return
    }
    hit[i] = -b - sqrt(disc)
}

@kernel
fn quat_step(q: array[quat], omega: array[vec3], dt: float32) {
    let i = tid()
    let w = omega[i]
    let qi = q[i]
    let dq = (quat(w.x, w.y, w.z, 0.0) * qi).scale(0.5 * dt)
    q[i] = (qi + dq).normalized()
}

@kernel
fn histogram(values: array[i32], bins: array[i32], top: array[i32], nbins: int) {
    let i = tid()
    let v = values[i]
    atomic_add(bins, v % nbins, 1)
    atomic_max(top, 0, v)
}

@kernel
fn transcend(x: array[float32], out: array[float32]) {
    let i = tid()
    let v = x[i]
    out[4 * i] = sin32(v)
    out[4 * i + 1] = cos32(v)
    out[4 * i + 2] = exp32(v)
    out[4 * i + 3] = log32(v + 4.0)
}

@kernel
fn out_of_bounds(x: array[float32], k: int) {
    let i = tid()
    x[i + k] = 1.0
}

@kernel
fn int_divide(x: array[i32], d: int) {
    let i = tid()
    x[i] = x[i] // d
}

fn _rng_array(elem: any, n: int, device: int, seed: int, scale: float) -> array[any] {
    let r = Random.with_seed(seed)
    let a: array[any] = array(elem, n, device: device)
    for k in 0..n {
        if elem == vec3 {
            a[k] = vec3(
                (r.next_float() - 0.5) * scale,
                (r.next_float() - 0.5) * scale,
                (r.next_float() - 0.5) * scale
            )
        } elif elem == quat {
            a[k] = quat(r.next_float() - 0.5, r.next_float() - 0.5, r.next_float() - 0.5, r.next_float() + 0.5).normalized()
        } elif elem == I32 {
            a[k] = int(r.next_float() * scale)
        } else {
            a[k] = (r.next_float() - 0.5) * scale
        }
    }
    return a
}

fn _pair(elem: any, n: int, seed: int, scale: float) -> tuple[array[any], array[any]] {
    return (_rng_array(elem, n, GPU, seed, scale), _rng_array(elem, n, CPU, seed, scale))
}

fn _same(g: array[any], c: array[any]) -> void {
    let x = g.raw()
    let y = c.raw()
    assert_eq(x.len(), y.len())
    var bad = 0
    for k in 0..x.len() {
        let both_nan = x[k] != x[k] and y[k] != y[k]
        if x[k] != y[k] and not both_nan { bad += 1 }
    }
    assert_eq(bad, 0, f"{bad} of {x.len()} slots differ")
}

fn _gpu() -> bool { return gpu.is_available() }

fn test_saxpy_matches() -> void {
    if not _gpu() { return }
    let n = 100000
    let (xg, xc) = _pair(F32, n, 1, 10.0)
    let (yg, yc) = _pair(F32, n, 2, 10.0)
    launch(saxpy, dim: n, inputs: [xg, yg, 1.7], device: GPU).wait()
    launch(saxpy, dim: n, inputs: [xc, yc, 1.7], device: CPU)
    _same(yg, yc)
    assert_eq(yc[5], round32(round32(round32(1.7) * xc[5]) + _rng_array(F32, 6, CPU, 2, 10.0)[5]))
}

fn _reduce(x: array[any], device: int) -> float {
    var n = x.len()
    var src = x
    while n > 1 {
        let m = (n + 1) // 2
        let dst: array[any] = array(F32, m, device: device)
        launch(reduce_step, dim: m, inputs: [src, dst, n], device: device).wait()
        src = dst
        n = m
    }
    return src[0]
}

fn test_tree_reduction_matches() -> void {
    if not _gpu() { return }
    let (xg, xc) = _pair(F32, 100003, 3, 2.0)
    assert_eq(_reduce(xg, GPU), _reduce(xc, CPU))
}

fn _scan(x: array[any], device: int) -> array[any] {
    var src = x
    var d = 1
    while d < x.len() {
        let dst: array[any] = array(I32, x.len(), device: device)
        launch(scan_step, dim: x.len(), inputs: [src, dst, d], device: device)
        src = dst
        d *= 2
    }
    src.sync()
    return src
}

fn test_prefix_sum_matches() -> void {
    if not _gpu() { return }
    let (xg, xc) = _pair(I32, 5000, 4, 1000.0)
    let g = _scan(xg, GPU)
    let c = _scan(xc, CPU)
    _same(g, c)
    var total = 0
    for k in 0..xc.len() { total += xc[k] }
    assert_eq(c[c.len() - 1], total)
}

fn test_nbody_matches() -> void {
    if not _gpu() { return }
    let n = 512
    let (pg, pc) = _pair(vec3, n, 5, 10.0)
    let (vg, vc) = _pair(vec3, n, 6, 1.0)
    let (mg, mc) = _pair(F32, n, 7, 1.0)
    let ag = array(vec3, n, device: GPU)
    let ac = array(vec3, n)
    for _s in 0..3 {
        launch(nbody_accel, dim: n, inputs: [pg, mg, ag, n, 0.01], device: GPU)
        launch(nbody_integrate, dim: n, inputs: [pg, vg, ag, 0.001], device: GPU)
        launch(nbody_accel, dim: n, inputs: [pc, mc, ac, n, 0.01], device: CPU)
        launch(nbody_integrate, dim: n, inputs: [pc, vc, ac, 0.001], device: CPU)
    }
    _same(pg, pc)
    _same(vg, vc)
}

fn test_cloth_matches() -> void {
    if not _gpu() { return }
    let w = 64
    let h = 48
    let (pg, pc) = _pair(vec3, w * h, 8, 0.1)
    for y in 0..h {
        for x in 0..w {
            let k = y * w + x
            let jitter = pc[k]
            pg[k] = vec3(float(x) * 0.1, 0.0, float(y) * 0.1) + jitter
            pc[k] = vec3(float(x) * 0.1, 0.0, float(y) * 0.1) + jitter
        }
    }
    let fg = array(vec3, w * h, device: GPU)
    let fc = array(vec3, w * h)
    launch(cloth_forces, dim: (w, h), inputs: [pg, fg, w, h, 0.1, 50.0], device: GPU)
    launch(cloth_forces, dim: (w, h), inputs: [pc, fc, w, h, 0.1, 50.0], device: CPU)
    _same(fg, fc)
}

fn test_ray_sphere_matches() -> void {
    if not _gpu() { return }
    let n = 20000
    let (og, oc) = _pair(vec3, n, 9, 4.0)
    let (dg, dc) = _pair(vec3, n, 10, 2.0)
    for k in 0..n {
        dg[k] = normalize(dg[k])
        dc[k] = normalize(dc[k])
    }
    let hg = array(F32, n, device: GPU)
    let hc = array(F32, n)
    launch(ray_sphere, dim: n, inputs: [og, dg, vec3(0.5, -0.25, 0.0), 1.5, hg], device: GPU)
    launch(ray_sphere, dim: n, inputs: [oc, dc, vec3(0.5, -0.25, 0.0), 1.5, hc], device: CPU)
    _same(hg, hc)
    var hits = 0
    for k in 0..n {
        if hc[k] >= 0.0 { hits += 1 }
    }
    assert_true(hits > 0 and hits < n)
}

fn test_quaternion_integration_matches() -> void {
    if not _gpu() { return }
    let n = 4096
    let (qg, qc) = _pair(quat, n, 11, 1.0)
    let (wg, wc) = _pair(vec3, n, 12, 6.0)
    for _s in 0..10 {
        launch(quat_step, dim: n, inputs: [qg, wg, 0.01], device: GPU)
        launch(quat_step, dim: n, inputs: [qc, wc, 0.01], device: CPU)
    }
    _same(qg, qc)
    assert_true(qc[3].length() - 1.0 < 1e-5)
}

fn test_atomics_match() -> void {
    if not _gpu() { return }
    let n = 30000
    let (vg, vc) = _pair(I32, n, 13, 100000.0)
    let bg = array(I32, 16, device: GPU)
    let bc = array(I32, 16)
    let tg = array(I32, 1, device: GPU)
    let tc = array(I32, 1)
    launch(histogram, dim: n, inputs: [vg, bg, tg, 16], device: GPU).wait()
    launch(histogram, dim: n, inputs: [vc, bc, tc, 16], device: CPU)
    _same(bg, bc)
    _same(tg, tc)
    var count = 0
    for k in 0..16 { count += bc[k] }
    assert_eq(count, n)
}

fn test_transcendentals_match_everywhere() -> void {
    if not _gpu() { return }
    let n = 5000
    let (xg, xc) = _pair(F32, n, 14, 20.0)
    let og = array(F32, 4 * n, device: GPU)
    let oc = array(F32, 4 * n)
    launch(transcend, dim: n, inputs: [xg, og], device: GPU).wait()
    launch(transcend, dim: n, inputs: [xc, oc], device: CPU)
    _same(og, oc)
    for k in 0..50 {
        let v = xc[k]
        assert_eq(oc[4 * k], sin32(v))
        assert_eq(oc[4 * k + 2], exp32(v))
        assert_true(abs(oc[4 * k] - __prim__.f64_sin(v)) < 1e-6)
    }
}

fn test_out_of_bounds_raises_index_error() -> void {
    let c = array(F32, 8)
    assert_throws(IndexError, || launch(out_of_bounds, dim: 8, inputs: [c, 3], device: CPU))
    if not _gpu() { return }
    let g = array(F32, 8, device: GPU)
    let l = launch(out_of_bounds, dim: 8, inputs: [g, 3], device: GPU)
    assert_throws(IndexError, || l.wait())
    assert_eq(g[4], 1.0)
}

fn test_integer_division_by_zero_raises() -> void {
    let c = array(I32, 4)
    assert_throws(DivisionByZeroError, || launch(int_divide, dim: 4, inputs: [c, 0], device: CPU))
    if not _gpu() { return }
    let g = array(I32, 4, device: GPU)
    let l = launch(int_divide, dim: 4, inputs: [g, 0], device: GPU)
    assert_throws(DivisionByZeroError, || l.wait())
}

fn test_cpu_access_waits_for_pending_launch() -> void {
    if not _gpu() { return }
    let n = 1 << 20
    let x = array(F32, n, device: GPU)
    let y = array(F32, n, device: GPU)
    for k in 0..8 { x[k] = 1.0 }
    let l = launch(saxpy, dim: n, inputs: [x, y, 3.0], device: GPU)
    assert_eq(y[7], 3.0)
    assert_true(l.done())
}

fn test_launch_rejects_wrong_inputs() -> void {
    let x = array(I32, 4)
    let y = array(F32, 4)
    assert_throws(TypeError, || launch(saxpy, dim: 4, inputs: [x, y, 1.0], device: CPU))
    assert_throws(TypeError, || launch(saxpy, dim: 4, inputs: [y, 1.0], device: CPU))
    if not _gpu() { return }
    assert_throws(TypeError, || launch(saxpy, dim: 4, inputs: [y, y, 1.0], device: GPU))
}

fn test_linalg_interpreted() -> void {
    let a = vec3(1.0, 2.0, 3.0)
    let b = vec3(-2.0, 0.5, 4.0)
    assert_eq(a + b, vec3(-1.0, 2.5, 7.0))
    assert_eq(dot(a, b), 11.0)
    assert_eq(cross(a, b), vec3(6.5, -10.0, 4.5))
    assert_eq(a * 2.0, vec3(2.0, 4.0, 6.0))
    assert_eq(-a, vec3(-1.0, -2.0, -3.0))
    assert_eq(vec3(0.1, 0.0, 0.0).x, round32(0.1))
    assert_eq(length(vec3(3.0, 4.0, 0.0)), 5.0)
    let q = quat.from_axis_angle(vec3(0.0, 0.0, 1.0), 1.5707964)
    let r = q.rotate(vec3(1.0, 0.0, 0.0))
    assert_true(abs(r.x) < 1e-6 and abs(r.y - 1.0) < 1e-6)
    let m = q.to_mat33()
    let mr = m * vec3(1.0, 0.0, 0.0)
    assert_true(abs(mr.y - 1.0) < 1e-6)
    let s = mat33(vec3(2.0, 1.0, 0.0), vec3(0.0, 3.0, 1.0), vec3(1.0, 0.0, 4.0))
    let i3 = s.mul(s.inverse())
    assert_true(abs(i3.r0.x - 1.0) < 1e-6 and abs(i3.r1.y - 1.0) < 1e-6 and abs(i3.r0.y) < 1e-6)
    let s4 = mat44(
        vec4(2.0, 0.0, 0.0, 1.0),
        vec4(0.0, 3.0, 0.0, 0.0),
        vec4(1.0, 0.0, 4.0, 0.0),
        vec4(0.0, 0.0, 0.0, 1.0)
    )
    let i4 = s4.mul(s4.inverse())
    assert_true(abs(i4.r0.x - 1.0) < 1e-6 and abs(i4.r2.z - 1.0) < 1e-6 and abs(i4.r0.w) < 1e-6)
    let t = transform(q, vec3(1.0, 1.0, 1.0))
    let back = t.inverse().apply(t.apply(a))
    assert_true(length(back - a) < 1e-5)
    assert_true(abs(sin32(0.5) - __prim__.f64_sin(0.5)) < 1e-7)
    assert_true(abs(cos32(2.0) - __prim__.f64_cos(2.0)) < 1e-7)
    assert_true(abs(exp32(3.0) - __prim__.f64_exp(3.0)) < 1e-4)
    assert_true(abs(log32(10.0) - __prim__.f64_log(10.0)) < 1e-6)
    assert_true(abs(atan232(1.0, -1.0) - 2.356194490192345) < 1e-6)
}

fn tier_linalg(x: float32, y: float32, z: float32) -> float32 {
    let v = vec3(x, y, z)
    let q = quat.from_axis_angle(normalize(vec3(1.0, 2.0, 2.0)), x)
    let m = q.to_mat33()
    return (m * v).cross(v).length() + dot(q.rotate(v), v) + sin32(y)
}

fn interp_linalg(x: float32, y: float32, z: float32) -> float32 {
    let v = vec3(x, y, z)
    let q = quat.from_axis_angle(normalize(vec3(1.0, 2.0, 2.0)), x)
    let m = q.to_mat33()
    return round32(round32((m * v).cross(v).length() + dot(q.rotate(v), v)) + sin32(y))
}

fn test_tier_linalg_matches_interpreter() -> void {
    let (path, _name) = __prim__.function_source(tier_linalg)
    let tier = __prim__.import_module("jaithon.tier.mod")
    let fast = tier.compile_fn(path, "tier_linalg", tier_linalg)
    let r = Random.with_seed(15)
    for _k in 0..200 {
        let x = round32(r.next_float() * 4.0 - 2.0)
        let y = round32(r.next_float() * 4.0 - 2.0)
        let z = round32(r.next_float() * 4.0 - 2.0)
        assert_eq(fast(x, y, z), interp_linalg(x, y, z))
    }
}

fn test_comparison_catches_a_flipped_slot() -> void {
    let a = array(F32, 64)
    let b = array(F32, 64)
    b[17] = 1.0
    assert_throws(AssertionError, || _same(a, b))
}

class Spring {
    pub var anchor: vec3
    pub var k: float32

    pub fn init(self, anchor: vec3, k: float32) {
        self.anchor = anchor
        self.k = k
    }

    pub fn pull(self, p: vec3) -> vec3 { return (self.anchor - p) * self.k }
}

@kernel
fn struct_local(pos: array[vec3], out: array[vec3], anchor: vec3) {
    let i = tid()
    let s = Spring(anchor, 0.5)
    out[i] = s.pull(pos[i])
}

@kernel
fn copy_neg(x: array[float32], out: array[float32]) {
    let i = tid()
    out[2 * i] = x[i]
    out[2 * i + 1] = -x[i]
}

@kernel
fn bump(y: array[float32], k: int) {
    let i = tid()
    y[i + k] = y[i + k] + 1.0
}

fn test_user_struct_as_kernel_local() -> void {
    let n = 100
    let pc = _rng_array(vec3, n, CPU, 16, 4.0)
    let oc = array(vec3, n)
    launch(struct_local, dim: n, inputs: [pc, oc, vec3(1.0, 2.0, 3.0)], device: CPU)
    assert_eq(oc[7], Spring(vec3(1.0, 2.0, 3.0), 0.5).pull(pc[7]))
    if not _gpu() { return }
    let pg = _rng_array(vec3, n, GPU, 16, 4.0)
    let og = array(vec3, n, device: GPU)
    launch(struct_local, dim: n, inputs: [pg, og, vec3(1.0, 2.0, 3.0)], device: GPU).wait()
    _same(og, oc)
}

fn test_denormal_inputs_flush_on_both_devices() -> void {
    let values: list[any] = [1e-40, -1e-40, 1.5, 1.1754942e-38]
    let xc = array.of(F32, values)
    let oc = array(F32, 8)
    launch(copy_neg, dim: 4, inputs: [xc, oc], device: CPU)
    assert_eq(oc[0], 0.0)
    if not _gpu() { return }
    let xg = array.of(F32, values, device: GPU)
    let og = array(F32, 8, device: GPU)
    launch(copy_neg, dim: 4, inputs: [xg, og], device: GPU).wait()
    _same(og, oc)
}

fn test_unwaited_launches_are_reaped_and_keep_their_errors() -> void {
    if not _gpu() { return }
    let y = array(F32, 64, device: GPU)
    for _r in 0..1000 { launch(bump, dim: 64, inputs: [y, 0]) }
    assert_eq(y[3], 1000.0)
    launch(bump, dim: 64, inputs: [y, 1])
    launch(bump, dim: 64, inputs: [y, 0])
    assert_throws(IndexError, || y[3])
    assert_eq(y[3], 1002.0)
}
