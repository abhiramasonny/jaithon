#: Replay a `gsfref` recording through `jaipx4.gsf` and count bit-exact values: `jaithon run gsf_compare.jai <file>`.
from std.os import argv
from std.io import read_lines
from std.linalg import round32
from std.math import copysign
from jaipx4.ekf import GSF_F_SIZE, gsf_init, gsf_reset, gsf_predict, gsf_fuse_velocity, gsf_set_gyro_bias, gsf_set_true_airspeed, gsf_is_active, gsf_yaw, gsf_yaw_var

fn _same(got: float, recorded: float) -> bool {
    let want = round32(recorded)
    if got != got { return want != want }
    return got == want and copysign(1.0, got) == copysign(1.0, want)
}

fn main() -> int {
    let args = argv()
    let f = [0.0] * GSF_F_SIZE
    gsf_init(f, 0)
    var count = 0
    var exact = 0
    var line_no = 0
    var first = ""
    for line in read_lines(args[args.len() - 1]) {
        line_no += 1
        let w = line.split(" ")
        let op = w[0]
        if op == "P" {
            gsf_predict(
                f,
                0,
                float(w[1]),
                float(w[2]),
                float(w[3]),
                float(w[4]),
                float(w[5]),
                float(w[6]),
                float(w[7]),
                float(w[8]),
                w[9] == "1"
            )
        } elif op == "V" {
            gsf_fuse_velocity(f, 0, float(w[1]), float(w[2]), float(w[3]), w[4] == "1")
        } elif op == "B" {
            gsf_set_gyro_bias(f, 0, float(w[1]), float(w[2]), float(w[3]), w[4] == "1")
        } elif op == "A" {
            gsf_set_true_airspeed(f, 0, float(w[1]))
        } elif op == "R" {
            gsf_reset(f, 0)
        } else {
            var got: list[float] = []
            if op == "Y" {
                got = [gsf_yaw(f, 0), gsf_yaw_var(f, 0), if gsf_is_active(f, 0) {
                    1.0
                } else {
                    0.0
                }]
            } else {
                for i in 0..w.len() - 1 { got.push(f[i]) }
            }
            for i in 0..got.len() {
                count += 1
                if _same(got[i], float(w[i + 1])) {
                    exact += 1
                } elif first == "" {
                    first = f"line {line_no} {op}[{i}]: got {got[i]}, PX4 {w[i + 1]}"
                }
            }
        }
    }
    print(f"{count} values, {exact} bit-exact, tier {__prim__.tier_stats()}")
    if first != "" { print(f"first mismatch {first}") }
    return if exact == count { 0 } else { 1 }
}
