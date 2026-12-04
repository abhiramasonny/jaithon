#: Recompute PX4's `_HASH_CHECK` from a parameter download (`qgc_role.py --dump`) with JaiPX4's `param_hash_check`:
#: `hash_check.jai -- params.json`. Prints the hash, to compare with the `_HASH_CHECK` the autopilot sent.
import std.json as json
import std.os as os
from std.io import read_file
from jaipx4.paramstore import ParamStore, crc32part

fn main() {
    let args = os.argv()
    let rows: list[any] = json.parse(read_file(args[args.len() - 1]))
    let p = ParamStore()
    var h = 0
    var skipped = 0
    for row in rows {
        let r: list[any] = row
        let name: str = r[0]
        let kind: int = r[1]
        let i = p.find(name)
        if i >= 0 and p.volatile[i] {
            skipped += 1
            continue
        }
        let raw = if kind == 9 {
            let v: float = float(r[2])
            __prim__.bytes_pack(0, "f", [v])
        } else {
            let v: int = int(r[2])
            __prim__.bytes_pack(0, "i", [v])
        }
        h = crc32part(name.to_bytes().to_list(), h)
        h = crc32part(raw.to_list(), h)
    }
    print(f"{rows.len()} parameters, {skipped} volatile skipped, hash {h}")
}
