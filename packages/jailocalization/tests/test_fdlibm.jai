#: The musl trig ports against the musl build the exact oracle links (goldens/musl_trig.bin): every bit.
from std.test import assert_eq, assert_true
from jailocalization.fdlibm import sin, cos, atan, atan2, asin, acos, abs_bits, from_bits
from jailocalization.golden import golden, load, f64s, bits

fn test_bits_round_trip() -> void {
    for x in [0.0, 1.0, 0.5, 3.141592653589793, 1e-310, 1.7976931348623157e308, 123456.789] {
        assert_eq(from_bits(abs_bits(x)), x)
        assert_eq(abs_bits(x), bits(x))
    }
    assert_eq(abs_bits(-2.0), bits(2.0))
}

fn test_known_values() -> void {
    assert_eq(sin(0.0), 0.0)
    assert_eq(cos(0.0), 1.0)
    assert_eq(atan2(0.0, -1.0), 3.141592653589793)
    assert_eq(asin(1.0), 1.5707963267948966)
    assert_eq(acos(-1.0), 3.141592653589793)
    assert_true(bits(sin(-0.0)) == bits(-0.0))
}

fn test_matches_musl_bit_for_bit() -> void {
    let path = golden("musl_trig.bin")
    if path == null {
        print("skip: goldens/musl_trig.bin not recorded (tools/oracle/record.sh)")
        return
    }
    let data = load(path)
    let n = data.len() // 64
    let v = f64s(data, 0, n * 8)
    var bad = 0
    var first = ""
    for i in 0..n {
        let o = i * 8
        let x = v[o]
        let y = v[o + 1]
        let s = x / [1e-6, 0.01, 1.0, 4.0, 50.0, 1e6][i % 6]
        let got = [sin(x), cos(x), atan2(x, y), asin(s), acos(s), atan(x)]
        for k in 0..6 {
            if bits(got[k]) != bits(v[o + 2 + k]) {
                bad += 1
                if first == "" {
                    first = f"record {i} fn {k}: x={x} y={y} got {got[k]} want {v[o + 2 + k]}"
                }
            }
        }
    }
    assert_eq(bad, 0, first)
}
