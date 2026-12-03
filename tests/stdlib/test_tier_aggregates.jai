#: Typed tier: conditional expressions of aggregates, comprehensions as local lists, and
#: comprehension-built lists reaching compiled code with unboxed storage.
from jaithon.tier import compile_fn
from std.test import assert_eq, assert_true
from std.linalg import vec3, quat, f32

class Pair {
    pub let a: float
    pub let b: int

    pub fn init(self, a: float, b: int) {
        self.a = a
        self.b = b
    }
}

fn _pick3(c: bool, x: vec3, y: vec3) -> vec3 { return if c { x } else { y } }

fn _make_pair(k: int) -> Pair { return Pair(float(k) * 0.5, k) }

@compile
fn sel_vec(c: bool, d: bool, s: f32) -> float {
    let x = vec3(1.0, 2.0, 3.0)
    let y = vec3(-1.0, s, 0.5)
    let v = if c { x * s } else { if d { y } else { x + y } }
    let w = _pick3(not c, v, x)
    return v.x + v.y * 10.0 + v.z * 100.0 + w.x * 1000.0
}

@compile
fn sel_quat(c: bool) -> float {
    let p = quat(0.0, 0.0, 0.0, 1.0)
    let q = quat(0.5, 0.5, 0.5, 0.5)
    let r = c ? p : q
    return r.x + r.y * 2.0 + r.z * 4.0 + r.w * 8.0
}

@compile
fn sel_struct(c: bool, k: int) -> float {
    let p = if c { _make_pair(k) } else { Pair(2.0, -k) }
    return p.a + float(p.b)
}

@compile
fn comp_local(n: int) -> float {
    let xs = [float(i) * 1.5 for i in 0..6]
    let ys: list[int] = [i * i for i in range(2, 7)]
    var s = 0.0
    for k in 0..n { s += xs[k % 6] + float(ys[k % 5]) }
    return s
}

@compile
fn total(xs: list[float]) -> float {
    var s = 0.0
    for i in 0..xs.len() { s += xs[i] }
    return s
}

fn _here() -> str {
    let exe: str = __prim__.os_argv()[0]
    let cut = exe.rfind("/") ?? -1
    let root = if cut < 0 { "." } else { exe[:cut] }
    return f"{root}/tests/stdlib/test_tier_aggregates.jai"
}

fn _compiled(name: str, fallback: any) -> any { return compile_fn(_here(), name, fallback) }

fn _ran_compiled(call: fn() -> any) -> any {
    let before = __prim__.tier_stats()
    let r = call()
    let after = __prim__.tier_stats()
    assert_eq(after[0], before[0] + 1)
    assert_eq(after[1], before[1])
    return r
}

fn _ref_vec(c: bool, d: bool, s: float) -> float {
    let x = vec3(1.0, 2.0, 3.0)
    let y = vec3(-1.0, s, 0.5)
    let v = if c { x * s } else { if d { y } else { x + y } }
    let w = if not c { v } else { x }
    return v.x + v.y * 10.0 + v.z * 100.0 + w.x * 1000.0
}

fn test_conditional_vec3() -> void {
    let f = _compiled("sel_vec", sel_vec)
    for c in [true, false] {
        for d in [true, false] {
            let got: float = _ran_compiled(|| f(c, d, 2.5))
            assert_eq(got, _ref_vec(c, d, 2.5))
        }
    }
}

fn test_conditional_quat() -> void {
    let f = _compiled("sel_quat", sel_quat)
    let a: float = _ran_compiled(|| f(true))
    let b: float = _ran_compiled(|| f(false))
    assert_eq(a, 8.0)
    assert_eq(b, 7.5)
}

fn test_conditional_struct() -> void {
    let f = _compiled("sel_struct", sel_struct)
    let a: float = _ran_compiled(|| f(true, 4))
    let b: float = _ran_compiled(|| f(false, 4))
    assert_eq(a, 6.0)
    assert_eq(b, -2.0)
}

fn test_comprehension_local() -> void {
    let f = _compiled("comp_local", comp_local)
    var want = 0.0
    for k in 0..13 { want += float(k % 6) * 1.5 + float((k % 5 + 2) * (k % 5 + 2)) }
    let got: float = _ran_compiled(|| f(13))
    assert_eq(got, want)
}

fn test_comprehension_list_runs_compiled() -> void {
    let f = _compiled("total", total)
    let xs: list[float] = [float(i) for i in 0..5]
    let small: list[int] = [i for i in 0..3]
    assert_eq(__prim__.list_storage(xs), 2)
    assert_eq(__prim__.list_storage(xs.copy()), 2)
    assert_eq(__prim__.list_storage(small), 1)
    let a: float = _ran_compiled(|| f(xs))
    let b: float = _ran_compiled(|| f(xs.copy()))
    assert_eq(a, 10.0)
    assert_eq(b, 10.0)
}

fn test_mixed_pushes_still_box() -> void {
    var xs: list[any] = []
    xs.push(1)
    xs.push("two")
    xs.push(3.0)
    assert_eq(xs.len(), 3)
    assert_eq(__prim__.list_storage(xs), 0)
    let ys = [if i == 1 { 1.5 } else { 2.5 } for i in 0..3]
    assert_eq(ys[1], 1.5)
}
