#: ekf_node and ukf_node replayed over robot_localization's three upstream bags against the C++
#: oracle: bit for bit with the exact build, and within tolerance of the stock apt binary.
from std.math import fabs
from std.test import assert_eq, assert_true
from jailocalization.golden import golden, load, f64s, i64s, bits, data_dir
from jailocalization.replay import Replay, Tick, read_events, RECORD_FLOATS

let FIXTURES = "packages/jailocalization/tests/fixtures"
let RECORD_BYTES = 24 + 8 * RECORD_FLOATS

class Compare {
    pub var data: bytes
    pub var apt: bytes?
    pub var rows: int
    pub var mismatched_rows: int
    pub var first: str
    pub var apt_max: float
    pub var flags_bad: int

    pub fn init(self, data: bytes, apt: bytes?) {
        self.data = data
        self.apt = apt
        self.rows = 0
        self.mismatched_rows = 0
        self.first = ""
        self.apt_max = 0.0
        self.flags_bad = 0
    }

    pub fn tick(self, t: Tick) -> void {
        let off = self.rows * RECORD_BYTES
        self.rows += 1
        if off + RECORD_BYTES > self.data.len() { return }
        let head = i64s(self.data, off, 3)
        if head[0] != t.time or head[1] != t.flags or head[2] != t.stamp {
            self.flags_bad += 1
            if self.first == "" {
                self.first = f"tick {self.rows - 1}: header {head} vs {[t.time, t.flags, t.stamp]}"
            }
        }
        let want = f64s(self.data, off + 24, RECORD_FLOATS)
        var bad = -1
        for k in 0..RECORD_FLOATS {
            if bits(want[k]) != bits(t.values[k]) {
                bad = k
                break
            }
        }
        if bad >= 0 {
            self.mismatched_rows += 1
            if self.first == "" {
                self.first = f"tick {self.rows - 1} value {bad}: want {want[bad]} got {t.values[bad]}"
            }
        }
        if self.apt != null {
            let a = f64s(self.apt ?? self.data, off + 24, RECORD_FLOATS)
            for k in 0..RECORD_FLOATS {
                let d = fabs(a[k] - t.values[k])
                if d > self.apt_max { self.apt_max = d }
            }
        }
    }
}

fn _check(kind: str, bag: int, apt_tolerance: float) -> void {
    let exact = golden(f"{kind}_bag{bag}.exact.bin")
    if exact == null {
        print(f"skip: goldens/{kind}_bag{bag}.exact.bin not recorded (tools/oracle/record.sh)")
        return
    }
    let apt_path = golden(f"{kind}_bag{bag}.apt.bin")
    let apt = if apt_path == null { null } else { load(apt_path) }
    let c = Compare(load(exact), apt)
    let events = read_events(if bag == 1 { f"{FIXTURES}/bag1_events.txt" } else { null })
    let r = Replay(kind, f"{FIXTURES}/{kind}_bag{bag}.yaml", f"{data_dir()}/processed/test{bag}")
    let n = r.run(events, |t| c.tick(t))
    print(
        f"{kind} bag{bag}: {n} ticks, {c.mismatched_rows} differ from the exact oracle, max |apt - port| {c.apt_max}"
    )
    assert_eq(n, c.data.len() // RECORD_BYTES)
    assert_eq(c.flags_bad, 0, c.first)
    assert_eq(c.mismatched_rows, 0, c.first)
    assert_true(c.apt_max <= apt_tolerance, f"apt difference {c.apt_max}")
}

fn test_ekf_bag1() -> void { _check("ekf", 1, 1e-9) }

fn test_ekf_bag2() -> void { _check("ekf", 2, 1e-9) }

fn test_ekf_bag3() -> void { _check("ekf", 3, 1e-9) }

fn test_ukf_bag1() -> void { _check("ukf", 1, 1e-4) }

fn test_ukf_bag2() -> void { _check("ukf", 2, 1e-4) }

fn test_ukf_bag3() -> void { _check("ukf", 3, 1e-4) }
