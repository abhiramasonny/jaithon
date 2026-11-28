#: A direct call to a small body that branches and loops is inlined where the
#: call is (JAITHON_JIT_INLINE_LOOPS): the callee's locals get homes in the
#: caller's frame, every `return` branches to one exit, and a guard anywhere
#: inside re-runs the whole call in the interpreter. Each case below is a
#: shape that inlining could get wrong -- an early return from inside the
#: loop, a guard that fails half-way through, a raise, a parameter the callee
#: reassigns, two inlines in one caller -- or one that must NOT inline at all
#: (a store into the caller's list, recursion), checked against the answer
#: the interpreter gives. Every call site sits in a small driver function the
#: test calls hundreds of times, because that is the tier that inlines them;
#: the drivers call out too, so their own locals share the registers with the
#: homes.
from std.io import Path, write_file
from std.os import argv, env, pid, run, temp_dir
from std.test import assert_eq, assert_true

fn safe(cols: list[int], row: int, col: int) -> bool {
    var r = 0
    while r < row {
        let c = cols[r]
        if c == col { return false }
        if c - r == col - row { return false }
        if c + r == col + row { return false }
        r += 1
    }
    return true
}

fn place(cols: list[int], row: int, n: int) -> int {
    if row == n { return 1 }
    var found = 0
    var col = 0
    while col < n {
        if safe(cols, row, col) {
            cols[row] = col
            found += place(cols, row + 1, n)
        }
        col += 1
    }
    return found
}

fn count_small(xs: list[any], n: int, k: int) -> int {
    var i = 0
    var hits = 0
    while i < n {
        if xs[i] < k { hits += 1 }
        i += 1
    }
    return hits
}

fn count_below(xs: list[int], n: int, k: int) -> int {
    var i = 0
    var hits = 0
    while i < n {
        if xs[i] < k { hits += 1 }
        i += 1
    }
    return hits
}

fn first_at_least(xs: list[int], k: int) -> int {
    var i = 0
    while i < 1000000 {
        if xs[i] >= k { return i }
        i += 1
    }
    return -1
}

fn sum_to(xs: list[float], n: int) -> float {
    var i = 0
    var s = 0.0
    while i < n {
        s += xs[i]
        i += 1
    }
    return s
}

fn countdown(n: int) -> int {
    while n > 3 { n -= 3 }
    return n
}

fn nested(n: int) -> int {
    var i = 0
    var t = 0
    while i < n {
        var j = 0
        while j < i {
            t += j
            j += 1
        }
        i += 1
    }
    return t
}

fn fill(xs: list[int], n: int) -> int {
    var i = 0
    while i < n {
        xs[i] = i * 2
        i += 1
    }
    return i
}

fn depth(n: int) -> int {
    var t = 0
    var i = 0
    while i < n {
        t += 1
        i += 1
    }
    if n > 0 { return t + depth(n - 1) }
    return t
}

fn noop(x: int) -> int { return x }

fn between(x: int, lo: int, hi: int) -> bool { return x >= lo and x <= hi }

fn outside(x: int, lo: int, hi: int) -> bool { return x < lo or x > hi }

fn drive_between(x: int) -> int {
    var t = 0
    if between(x, 10, 20) { t += 1 }
    if outside(x, 5, 15) { t += 2 }
    return t + noop(0)
}

class Poly {
    pub var cs: list[int]
    pub var n: int

    fn init(self, cs: list[int]) {
        self.cs = cs
        self.n = cs.len()
    }

    pub fn eval_at(self, x: int) -> int {
        var t = 0
        var i = self.n - 1
        while i >= 0 {
            t = t * x + self.cs[i]
            if t > 1000000 { return -1 }
            i -= 1
        }
        return t
    }
}

fn drive_poly(p: Poly, x: int) -> int { return p.eval_at(x) + p.eval_at(x + 1) + noop(0) }

fn wrap_sum(a: int, b: int) -> int {
    var t = a
    for q in 0..b {
        t = t +% q *% 3
        if t % 7 == 0 { return t }
    }
    return t +% a
}

fn halving(a: int, b: int) -> float {
    var t = float(a)
    for q in 0..b {
        t = t * 0.5 + float(q)
        if t > 100.0 { return t }
    }
    return t
}

fn drive_ranges(i: int) -> float {
    return float(wrap_sum(i, 5) + wrap_sum(i + 1, 9) + noop(0)) + halving(i, i % 13)
}

fn drive_first(xs: list[int], k: int) -> int {
    return first_at_least(xs, k) + noop(1)
}

fn drive_counts(xs: list[int], fs: list[float], round: int) -> float {
    let hits = count_below(xs, 64, round % 64) + count_below(xs, 32, 16)
    let s = sum_to(fs, round % 64)
    return float(hits + noop(0)) + s
}

fn drive_small(xs: list[any], n: int) -> int {
    return count_small(xs, n, 20) + noop(0)
}

fn drive_raise(xs: list[int], n: int) -> int {
    var got = 0
    try {
        got = count_below(xs, n, 100)
    } catch e: IndexError {
        got = -1
    }
    return got + noop(0)
}

fn drive_missing(xs: list[int], k: int) -> int {
    var got = 0
    try {
        got = first_at_least(xs, k)
    } catch e: IndexError {
        got = -1
    }
    return got
}

fn drive_countdown(n: int) -> int {
    let r = countdown(n)
    return r * 1000 + n + noop(0)
}

fn drive_nested(n: int) -> int { return nested(n) + noop(0) }

fn drive_fill(xs: list[int], n: int) -> int { return fill(xs, n) + noop(0) }

fn dot(a: list[int], b: list[int], n: int) -> int {
    var s = 0
    for i in 0..n { s += a[i] * b[i] }
    return s
}

fn weighted(xs: list[float], ws: list[float], n: int) -> float {
    var i = 0
    var s = 0.0
    while i < n {
        s += xs[i] * ws[i]
        i += 1
    }
    return s
}

fn count_lists(a: list[int], b: list[int], c: list[int], n: int) -> int {
    var s = 0
    var i = 0
    while i < n {
        if a[i] < b[i] and b[i] < c[i] { s += 1 }
        i += 1
    }
    return s
}

fn count_only(a: list[int], b: list[int], n: int) -> int {
    var s = 0
    for _i in 0..n { s += 1 }
    return s
}

fn drive_dot(a: list[int], b: list[int], n: int) -> int {
    return dot(a, b, n) + noop(0)
}

fn drive_weighted(xs: list[float], ws: list[float], n: int) -> float {
    return weighted(xs, ws, n) + float(noop(0))
}

fn drive_lists(a: list[int], b: list[int], c: list[int], n: int) -> int {
    return count_lists(a, b, c, n) + count_only(a, c, n) + noop(0)
}

fn twice(x: int) -> int { return x * 2 }

fn dsum(d: dict[int, int], n: int) -> int {
    var s = 0
    var i = 0
    while i < n {
        s += d[i]
        i += 1
    }
    return s
}

fn drive_dict(d: dict[int, int], r: int) -> int {
    var t = 0
    for j in 0..8 { t += twice(j + r) + noop(j) }
    return t + dsum(d, r % 10)
}

fn test_a_failed_loop_inline_keeps_the_other_inlines() -> void {
    if env("JAITHON_NO_JIT") != null or env("JAITHON_JIT_INLINE_LOOPS") != null { return }
    let lines = [
        "fn twice(x: int) -> int { return x * 2 }",
        "fn noop(x: int) -> int { return x }",
        "fn dsum(d: dict[int, int], n: int) -> int {",
        "    var s = 0",
        "    var i = 0",
        "    while i < n {",
        "        s += d[i]",
        "        i += 1",
        "    }",
        "    return s",
        "}",
        "fn drive(d: dict[int, int], r: int) -> int {",
        "    var t = 0",
        "    for j in 0..40 { t += twice(j + r) + noop(j) }",
        "    return t + dsum(d, r % 10)",
        "}",
        "fn main() -> int {",
        "    var d: dict[int, int] = {}",
        "    for k in 0..10 { d[k] = k * 3 }",
        "    var u = 0",
        "    for r in 0..20000 { u += drive(d, r) }",
        "    print(u)",
        "    return 0",
        "}",
    ]
    let path = f"{temp_dir()}/jaithon_inline_dict_{pid()}.jai"
    write_file(path, "\n".join(lines) + "\n")
    defer { Path(path).remove() }
    let ran = run(["sh", "-c", f"JAI_JIT_WHY=1 exec '{argv()[0]}' run --no-cache '{path}'"])
    assert_eq(ran.exit_code, 0)
    assert_eq(ran.stdout, "16046720000\n")
    var failed = false
    var inlined = false
    var checked = 0
    for line in ran.stderr.split("\n") {
        if line.contains("a call inside an inlined loop") {
            failed = true
            inlined = false
        } elif line.contains("inlining twice") {
            inlined = true
        } elif failed and line.contains("compiled ") and line.contains(".drive ") {
            assert_true(inlined, "drive lost its straight-line inlines")
            checked += 1
            failed = false
        }
    }
    assert_true(checked > 0 or not failed, "drive never compiled after the failed inline")
}

fn count_pos(xs: list[any], n: int) -> int {
    var s = 0
    var i = 0
    while i < n {
        if xs[i] > 0 { s += 1 }
        i += 1
    }
    return s
}

fn drive_pos(xs: list[any], r: int) -> int { return count_pos(xs, 16) + noop(r) }
