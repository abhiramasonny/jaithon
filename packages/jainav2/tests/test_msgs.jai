#: nav2_msgs, dwb_msgs, nav_2d_msgs, geographic_msgs and bond: every type hash against Jazzy's type descriptions.
import jainav2.msg.mod as _all
from jairos.registry import lookup
from std.io import read_file
from std.json import parse
from std.test import assert_eq, assert_true

fn test_every_type_hash_matches_jazzy() -> void {
    let golden: dict[str, str] = parse(read_file("packages/jainav2/tests/golden/hashes.json"))
    assert_eq(golden.len(), 88)
    for name in sorted(golden.keys()) {
        let t = lookup(name)
        assert_true(t is not null, f"not registered: {name}")
        let h: str = t.TYPE_HASH
        assert_eq(h, golden[name], name)
    }
}
