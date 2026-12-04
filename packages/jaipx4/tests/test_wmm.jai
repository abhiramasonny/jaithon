#: PX4's world magnetic model lookup against its C++ on a grid with poles, wrap-around and cell edges.
#: Fixture: `harness/ekf/wmmref 300 10` built as in that file's header.
from std.io import read_lines
from std.linalg import round32
from std.test import assert_eq
from jaipx4.wmm import wmm_tables
from jaipx4.ekf import get_mag_declination_degrees, get_mag_inclination_degrees, get_mag_strength_gauss

fn test_wmm_matches_px4() -> void {
    var t = [0.0] * 7
    for v in wmm_tables() { t.push(v) }
    var count = 0
    for line in read_lines("packages/jaipx4/tests/fixtures/wmm.txt") {
        if line == "" { continue }
        let w = line.split(" ")
        let la = float(w[0])
        let lo = float(w[1])
        assert_eq(get_mag_declination_degrees(t, 7, la, lo), round32(float(w[2])), line)
        assert_eq(get_mag_inclination_degrees(t, 7, la, lo), round32(float(w[3])), line)
        assert_eq(get_mag_strength_gauss(t, 7, la, lo), round32(float(w[4])), line)
        count += 1
    }
    assert_eq(count, 1120)
}
