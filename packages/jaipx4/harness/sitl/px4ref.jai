#: Fly a scenario with PX4 SITL on jaiZebo: `px4ref.jai -- <mission|steps|wind|manual> <out-dir> [seed]`.
import std.os as os
from jaipx4.px4sitl import fly_px4

fn main() {
    let args = os.argv().filter(|a| a != "--")
    var k = 0
    for (i, a) in args.enumerate() {
        if a.ends_with("px4ref.jai") { k = i + 1 }
    }
    let rest = args.slice(k, args.len())
    if rest.len() < 2 {
        print("usage: px4ref.jai -- <mission|steps|wind|manual> <out-dir> [seed]")
        os.exit(2)
    }
    let seed = if rest.len() > 2 { rest[2].to_int() ?? 1 } else { 1 }
    if not fly_px4(rest[0], rest[1], seed) { os.exit(1) }
}
