#: `import jaiyaml` itself, and the names the facade promises.
#:
#: A package's own tests import its files, so none of them ever exercised
#: the module a user reaches through `import jaiyaml`. This one does, and
#: touches every exported name once, so a facade that names a module that
#: does not exist, or forgets a name, fails here rather than in a program.
import jaiyaml
import jaiyaml as yaml
from jaiyaml import ComposerError, ConstructorError, EmitterError, MarkedYAMLError, ParserError
from jaiyaml import ReaderError, RepresenterError, ScannerError, SerializerError, YAMLError
from std.test import assert_eq, assert_throws, assert_true

fn test_every_exported_name_is_reachable() -> void {
    assert_eq(yaml.scan("a").len(), 3)
    assert_eq(yaml.parse("a").len(), 5)
    assert_true(yaml.compose("a") is not null)
    assert_eq(yaml.compose_all("a").len(), 1)
    assert_eq(yaml.serialize(yaml.Node.scalar(yaml.STR_TAG, "a")), "a\n...\n")
    assert_eq(yaml.serialize_all([]), "")
    assert_eq(yaml.emit(yaml.parse("a\n")), "a\n...\n")
    assert_eq(yaml.resolve(yaml.NodeKind.Scalar, "1", true), yaml.INT_TAG)
    assert_eq(yaml.resolve_plain("x"), yaml.DEFAULT_SCALAR_TAG)
    assert_eq(yaml.base64_decode(yaml.base64_encode(bytes([1, 2, 3]))), bytes([1, 2, 3]))
    assert_eq(yaml.STRING_NAME, "<unicode string>")
    assert_eq(yaml.DEFAULT_SEQUENCE_TAG, yaml.SEQ_TAG)
    assert_eq(yaml.DEFAULT_MAPPING_TAG, yaml.MAP_TAG)
    assert_eq(
        [yaml.NULL_TAG, yaml.BOOL_TAG, yaml.FLOAT_TAG, yaml.SET_TAG, yaml.MERGE_TAG, yaml.BINARY_TAG].len(),
        6
    )
    assert_eq([yaml.OMAP_TAG, yaml.PAIRS_TAG].len(), 2)
    assert_eq(
        yaml.Token(yaml.TokenKind.Key, yaml.Mark("n", 0, 0, 0, null, 0), yaml.Mark("n", 0, 0, 0, null, 0)).id(),
        "?"
    )
    assert_eq(yaml.Event(yaml.EventKind.Scalar).kind, yaml.EventKind.Scalar)
    assert_eq(yaml.Reader("ab").peek(1), "b")
    assert_true(yaml.Scanner("a").check_token())
    assert_true(yaml.Parser("a").check_event())
    assert_true(yaml.Composer("a").check_node())
    assert_true(yaml.Constructor("a").check_data())
    assert_eq(yaml.Representer().represent(1).value, "1")
    let emitter = yaml.Emitter()
    let serializer = yaml.Serializer(emitter)
    serializer.open()
    serializer.close()
    assert_eq(emitter.result(), "")
}
