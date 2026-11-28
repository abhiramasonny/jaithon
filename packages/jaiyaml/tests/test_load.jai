#: `safe_load` and `safe_load_all` against PyYAML, which is where every
#: expected value came from -- except where the core schema parts from
#: YAML 1.1, and those cases say so.
import std.math
import jaiyaml as yaml
from jaiyaml import ComposerError, ConstructorError, ParserError, ReaderError, ScannerError
from jaiyaml import YAMLError
from std.test import assert_eq, assert_false, assert_near, assert_throws, assert_true

fn test_directives() -> void {
    assert_eq(yaml.safe_load("%YAML 1.2\n---\na: 1"), {"a": 1})
    let tagged = yaml.compose("%TAG !e! tag:example.com,2000:\n---\n!e!foo 1")
    assert_eq((tagged ?? yaml.Node.scalar("", "")).tag, "tag:example.com,2000:foo")
    let error = assert_throws(
        ConstructorError,
        || yaml.safe_load("%TAG !e! tag:example.com,2000:\n---\n!e!foo 1")
    )
    assert_true(error.message.contains("'tag:example.com,2000:foo'"))
}
