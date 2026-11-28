#: `jaitoml.encoder` against `tomli_w` 1.2, which wrote every expected
#: document here. The comparisons are whole strings, newlines included,
#: because the layout — where the blank lines fall, which tables go inline,
#: how arrays indent — is the thing being ported.
import std.math as math

from std.io import open, read_file
from std.test import assert_eq, assert_throws, assert_true
from jaitoml.datetime import Date, DateTime, Time
from jaitoml.decoder import loads
from jaitoml.encoder import MAX_LINE_LENGTH, dump, dumps

fn test_round_trip_survives_loads() -> void {
    let original = {
        "title": "TOML \"Example\"",
        "owner": {"name": "Tom", "dob": DateTime(1979, 5, 27, 7, 32, 0, 0, -480)},
        "database": {
            "ports": [8000, 8001],
            "data": [["delta", "phi"], [3.14]],
            "temp": {"cpu": 79.5},
        },
        "products": [{"name": "Hammer", "sku": 738594937}, {"name": "Nail"}],
        "times": [Date(2020, 2, 29), Time(0, 0, 0, 1), DateTime(2020, 2, 29, 12)],
        "odd keys": {"": 1, "a.b": 2},
        "text": "line\nline\ttab \\ \"",
    }
    let doc = dumps(original)
    assert_eq(loads(doc), original)
    assert_eq(dumps(loads(doc)), doc)
    let block = dumps(original, multiline_strings: true, indent: 2)
    assert_eq(loads(block), original)
    assert_true(block.contains("\"\"\"\nline\nline"))
}
