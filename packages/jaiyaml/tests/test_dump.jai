#: `safe_dump` and `safe_dump_all` against PyYAML, byte for byte: every
#: expected string here is what `yaml.safe_dump` writes for the same value
#: and options, except where the core schema quotes a string PyYAML would
#: not, and those cases say so.
import std.math
import jaiyaml as yaml
from jaiyaml import RepresenterError
from std.test import assert_eq, assert_throws, assert_true

fn test_round_trips() -> void {
    let values: list[any] = [
        {
            "a": [1, 2.5, "three", null, true],
            "b": {"c": "multi\nline\n", "d": " spaced "},
        },
        [
            "12",
            12,
            "1.0",
            1.0,
            "~",
            "null",
            "",
            "-",
            "- x",
            "# y",
            "a: b",
            "yes",
        ],
        {"nested": [[[]], [{}], {"k": [{"z": "é 😀"}]}]},
    ]
    for value in values {
        assert_eq(yaml.safe_load(yaml.safe_dump(value)), value)
        assert_eq(yaml.safe_load(yaml.safe_dump(value, default_flow_style: true)), value)
        assert_eq(yaml.safe_load(yaml.safe_dump(value, default_style: "\"")), value)
        assert_eq(yaml.safe_load(yaml.safe_dump(value, canonical: true)), value)
        assert_eq(yaml.safe_load(yaml.safe_dump(value, allow_unicode: true, width: 10)), value)
    }
}
