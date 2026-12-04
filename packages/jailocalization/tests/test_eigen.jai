#: The Eigen-order kernels against Eigen 3.4 built like the exact oracle (goldens/eigen_ops.bin): every bit.
from std.test import assert_eq
from jailocalization.eigen import mm, mm_add, mm_sub, inverse, llt_lower, mv
from jailocalization.golden import golden, load, f64s, i64s, bits

fn _diff(got: list[float], want: list[float]) -> int {
    var bad = 0
    for i in 0..want.len() {
        if bits(got[i]) != bits(want[i]) { bad += 1 }
    }
    return bad
}

fn test_matches_eigen_bit_for_bit() -> void {
    let path = golden("eigen_ops.bin")
    if path == null {
        print("skip: goldens/eigen_ops.bin not recorded (tools/oracle/record.sh)")
        return
    }
    let data = load(path)
    var off = 0
    var cases = 0
    var bad = 0
    var first = ""
    let names = ["mm", "mm_add", "mm_sub", "inverse", "llt", "mv"]
    while off < data.len() {
        let h = i64s(data, off, 4)
        off += 32
        let kind = h[0]
        let ar = h[1]
        let ac = h[2]
        let bc = h[3]
        let a = f64s(data, off, ar * ac)
        off += 8 * ar * ac
        var got: list[float] = []
        var want: list[float] = []
        if kind <= 2 {
            let b = f64s(data, off, ac * bc)
            off += 8 * ac * bc
            if kind == 0 {
                got = mm(a, ar, ac, b, bc)
            } else {
                let c = f64s(data, off, ar * bc)
                off += 8 * ar * bc
                if kind == 1 { mm_add(c, a, ar, ac, b, bc) } else { mm_sub(c, a, ar, ac, b, bc) }
                got = c
            }
            want = f64s(data, off, ar * bc)
            off += 8 * ar * bc
        } elif kind == 3 {
            got = inverse(a, ar)
            want = f64s(data, off, ar * ar)
            off += 8 * ar * ar
        } elif kind == 4 {
            let (l, _) = llt_lower(a, ar)
            got = l
            want = f64s(data, off, ar * ar)
            off += 8 * ar * ar
        } else {
            let x = f64s(data, off, ar)
            off += 8 * ar
            got = mv(a, ar, ac, x)
            want = f64s(data, off, ar)
            off += 8 * ar
        }
        cases += 1
        let d = _diff(got, want)
        if d > 0 {
            bad += 1
            if first == "" { first = f"{names[kind]} {ar}x{ac}x{bc}: {d} entries differ" }
        }
    }
    assert_eq(bad, 0, f"{bad} of {cases} cases differ; first {first}")
}
