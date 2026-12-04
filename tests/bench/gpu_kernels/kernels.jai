#: Jaithon `@kernel` launches against hand-written MSL dispatched through `gpu.Kernel`, both in safe
#: math. One row per kernel: median wall time per launch (dispatch, run, wait), runs interleaved.
from std.gpu import kernel, launch, array, tid, tid2, F32, I32, GPU, Buffer, Kernel, is_available
from std.linalg import vec3, quat, float32, i32, dot, length
from std.math import sqrt
from std.time.precise import monotonic_ns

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

let _HAND = """#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;
kernel void saxpy(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant uint& n [[buffer(2)]],
                  constant float& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    y[i] = a * x[i] + y[i];
}
kernel void reduce_step(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                        constant uint& m [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= m) return;
    float s = src[2 * i];
    if (2 * i + 1 < n) s += src[2 * i + 1];
    dst[i] = s;
}
kernel void scan_step(device const int* src [[buffer(0)]], device int* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                      constant uint& d [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    int v = src[i];
    if (i >= d) v += src[i - d];
    dst[i] = v;
}
kernel void nbody_accel(device const float4* pos [[buffer(0)]], device const float* mass [[buffer(1)]], device float4* acc [[buffer(2)]],
                        constant uint& n [[buffer(3)]], constant float& eps2 [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float3 p = pos[i].xyz;
    float3 a = float3(0.0f);
    for (uint j = 0; j < n; j++) {
        float3 d = pos[j].xyz - p;
        float r2 = d.x * d.x + d.y * d.y + d.z * d.z + eps2;
        float inv = 1.0f / sqrt(r2);
        a += d * (mass[j] * inv * inv * inv);
    }
    acc[i] = float4(a, 0.0f);
}
static float3 spring(float3 p, float3 q, float rest, float k) {
    float3 d = q - p;
    float len = sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    return d * (k * (len - rest) / len);
}
kernel void cloth_forces(device const float4* pos [[buffer(0)]], device float4* force [[buffer(1)]], constant uint& w [[buffer(2)]],
                         constant uint& h [[buffer(3)]], constant float& rest [[buffer(4)]], constant float& k [[buffer(5)]],
                         uint i [[thread_position_in_grid]]) {
    if (i >= w * h) return;
    uint2 g = uint2(i % w, i / w);
    float3 p = pos[i].xyz;
    float3 f = float3(0.0f, -9.8f, 0.0f);
    if (g.x + 1 < w) f += spring(p, pos[i + 1].xyz, rest, k);
    if (g.x > 0) f += spring(p, pos[i - 1].xyz, rest, k);
    if (g.y + 1 < h) f += spring(p, pos[i + w].xyz, rest, k);
    if (g.y > 0) f += spring(p, pos[i - w].xyz, rest, k);
    force[i] = float4(f, 0.0f);
}
kernel void ray_sphere(device const float4* origin [[buffer(0)]], device const float4* dir [[buffer(1)]], device float* hit [[buffer(2)]],
                       constant uint& n [[buffer(3)]], constant float& cx [[buffer(4)]], constant float& cy [[buffer(5)]],
                       constant float& cz [[buffer(6)]], constant float& radius [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float3 o = origin[i].xyz - float3(cx, cy, cz);
    float3 d = dir[i].xyz;
    float b = o.x * d.x + o.y * d.y + o.z * d.z;
    float c = o.x * o.x + o.y * o.y + o.z * o.z - radius * radius;
    float disc = b * b - c;
    if (disc < 0.0f) { hit[i] = -1.0f; return; }
    hit[i] = -b - sqrt(disc);
}
kernel void quat_step(device float4* q [[buffer(0)]], device const float4* omega [[buffer(1)]], constant uint& n [[buffer(2)]],
                      constant float& dt [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float4 w = omega[i];
    float4 a = q[i];
    float4 o = float4(w.xyz, 0.0f);
    float4 p = float4(o.w * a.x + o.x * a.w + o.y * a.z - o.z * a.y,
                      o.w * a.y - o.x * a.z + o.y * a.w + o.z * a.x,
                      o.w * a.z + o.x * a.y - o.y * a.x + o.z * a.w,
                      o.w * a.w - o.x * a.x - o.y * a.y - o.z * a.z);
    float h = 0.5f * dt;
    float4 r = a + p * h;
    float len = sqrt(r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w);
    q[i] = r / len;
}
"""

fn _bits(x: float) -> int {
    let b: bytes = __prim__.pack_params("f", [x])
    return b[0] | b[1] << 8 | b[2] << 16 | b[3] << 24
}

fn _row(name: str, reps: int, jai: fn() -> void, hand: fn() -> void) -> void {
    jai()
    hand()
    var tj: list[int] = []
    var th: list[int] = []
    for _r in 0..reps {
        let t0 = monotonic_ns()
        jai()
        let t1 = monotonic_ns()
        hand()
        let t2 = monotonic_ns()
        tj.push(t1 - t0)
        th.push(t2 - t1)
    }
    tj.sort()
    th.sort()
    let j = float(tj[reps // 2]) / 1000.0
    let h = float(th[reps // 2]) / 1000.0
    print(f"| {name} | {j:.1f} | {h:.1f} | {j / h:.2f} |")
}

fn main() {
    if not is_available() {
        print("no GPU")
        return
    }
    let reps = 30
    print("| kernel | jaithon us | hand MSL us | ratio |")
    print("|---|---|---|---|")
    let n = 1 << 24
    let x = array(F32, n, device: GPU)
    let y = array(F32, n, device: GPU)
    let bx = Buffer(n)
    let by = Buffer(n)
    let ks = Kernel.compile(_HAND, "saxpy")
    _row(
        "saxpy 16M",
        reps,
        || launch(saxpy, dim: n, inputs: [x, y, 1.5]).wait(),
        || ks.dispatch([bx, by], n, [n, _bits(1.5)])
    )
    let half = n // 2
    let z = array(F32, half, device: GPU)
    let bz = Buffer(half)
    let kr = Kernel.compile(_HAND, "reduce_step")
    _row(
        "reduce step 16M",
        reps,
        || launch(reduce_step, dim: half, inputs: [x, z, n]).wait(),
        || kr.dispatch([bx, bz], half, [n, half])
    )
    let m = 1 << 22
    let si = array(I32, m, device: GPU)
    let so = array(I32, m, device: GPU)
    let bsi = Buffer(m)
    let bso = Buffer(m)
    let kc = Kernel.compile(_HAND, "scan_step")
    _row(
        "scan step 4M",
        reps,
        || launch(scan_step, dim: m, inputs: [si, so, 4096]).wait(),
        || kc.dispatch([bsi, bso], m, [m, 4096])
    )
    let nb = 8192
    let pos = array(vec3, nb, device: GPU)
    let mass = array(F32, nb, device: GPU)
    let acc = array(vec3, nb, device: GPU)
    for k in 0..nb {
        pos[k] = vec3(float(k % 97), float(k % 89), float(k % 83))
        mass[k] = 1.0
    }
    let bpos = Buffer.of(pos.raw())
    let bmass = Buffer.of(mass.raw())
    let bacc = Buffer(4 * nb)
    let kn = Kernel.compile(_HAND, "nbody_accel")
    _row(
        "nbody 8192",
        10,
        || launch(nbody_accel, dim: nb, inputs: [pos, mass, acc, nb, 0.01]).wait(),
        || kn.dispatch([bpos, bmass, bacc], nb, [nb, _bits(0.01)])
    )
    let w = 1024
    let h = 1024
    let cp = array(vec3, w * h, device: GPU)
    let cf = array(vec3, w * h, device: GPU)
    for k in 0..w * h { cp[k] = vec3(float(k % w) * 0.1, 0.0, float(k // w) * 0.1) }
    let bcp = Buffer.of(cp.raw())
    let bcf = Buffer(4 * w * h)
    let kcl = Kernel.compile(_HAND, "cloth_forces")
    _row(
        "cloth 1024x1024",
        reps,
        || launch(cloth_forces, dim: (w, h), inputs: [cp, cf, w, h, 0.1, 50.0]).wait(),
        || kcl.dispatch([bcp, bcf], w * h, [w, h, _bits(0.1), _bits(50.0)])
    )
    let nr = 1 << 22
    let ro = array(vec3, nr, device: GPU)
    let rd = array(vec3, nr, device: GPU)
    let rh = array(F32, nr, device: GPU)
    let bro = Buffer(4 * nr)
    let brd = Buffer(4 * nr)
    let brh = Buffer(nr)
    let krs = Kernel.compile(_HAND, "ray_sphere")
    _row(
        "ray-sphere 4M",
        reps,
        || launch(ray_sphere, dim: nr, inputs: [ro, rd, vec3(0.5, -0.25, 0.0), 1.5, rh]).wait(),
        || krs.dispatch([bro, brd, brh], nr, [nr, _bits(0.5), _bits(-0.25), _bits(0.0), _bits(1.5)])
    )
    let nq = 1 << 22
    let q = array(quat, nq, device: GPU)
    let om = array(vec3, nq, device: GPU)
    let bq = Buffer(4 * nq)
    let bom = Buffer(4 * nq)
    let kq = Kernel.compile(_HAND, "quat_step")
    _row(
        "quat step 4M",
        reps,
        || launch(quat_step, dim: nq, inputs: [q, om, 0.01]).wait(),
        || kq.dispatch([bq, bom], nq, [nq, _bits(0.01)])
    )
}
