from jaithon.ast import NodeKind
from jaithon.compile.diag import DiagnosticBag
from jaithon.compile.lexer import Lexer
from jaithon.compile.token import Token, TokenKind
from jaithon.tool.fmt import parse_module
from std.io import Path
from std.os import env

#: The prefix a function's name must have to be run as a test.
pub const TEST_PREFIX: str = "test_"

#: Report whether `name` names a test.
#:
#: ```
#: is_test_name("test_adds")    # true
#: is_test_name("testing")      # false
#: ```
pub fn is_test_name(name: str) -> bool {
    return name.starts_with(TEST_PREFIX) and name.len() > TEST_PREFIX.len()
}

#: Report whether `path` is a file the runner should look inside when walking
#: a directory.
#:
#: The obvious alternative — anything under `tests` — is wrong: that
#: directory also holds benchmarks and diagnostic fixtures that don't compile
#: *on purpose*, and walking into them would report the suite red for files
#: doing their job.
#:
#: ```
#: is_test_file(Path("tests/lang/test_closures.jai"))    # true
#: is_test_file(Path("src/test_helpers.jai"))            # true
#: is_test_file(Path("tests/errors/unclosed_brace.jai")) # false
#: is_test_file(Path("lib/std/str.jai"))                 # false
#: ```
pub fn is_test_file(path: Path) -> bool {
    return is_test_name(path.stem())
}

#: Return the names of the test functions declared at the top level of `source`.
#:
#: A `test_` function that takes arguments is not one the runner can call, so it
#: is left out rather than called wrongly.
#:
#: ```
#: test_functions("fn test_a() -> void { }\nfn helper() -> void { }\n", "t.jai")
#: #     ["test_a"]
#: ```
pub fn test_functions(source: str, path: str) -> list[str] {
    let program = parse_module(source, path)
    let names: list[str] = []
    for statement in program.child_list("stmts") {
        if statement.kind != NodeKind.FnDecl { continue }
        let name = statement.opt_text("name")
        if name is null or not is_test_name(name) { continue }
        if statement.records("params").len() > 0 { continue }
        names.push(name)
    }
    return names
}

#: JAITHON_TEST_SCAN=0 finds test names by parsing the file, as it used to;
#: read once.
pub let _SCAN_NAMES: bool = (env("JAITHON_TEST_SCAN") ?? "1") != "0"

#: The names `test_functions` finds, read off the tokens alone: a `fn` outside
#: every brace, named like a test, whose parameter list is empty. Null when the
#: source does not even lex, so the caller can fall back to the parse.
#:
#: ```
#: _scan_test_names("fn test_a() -> void { fn test_b() { } }\nfn test_c(x: int) { }\n")
#: #     ["test_a"]
#: ```
pub fn _scan_test_names(source: str) -> list[str]? {
    let lexer = Lexer(source, 0, DiagnosticBag())
    let tokens = lexer.tokenize()
    if lexer.had_error { return null }
    let names: list[str] = []
    let count = tokens.len()
    var depth = 0
    var index = 0
    while index < count {
        let kind = tokens[index].kind
        if kind == TokenKind.LBrace {
            depth += 1
        } elif kind == TokenKind.RBrace {
            depth -= 1
        } elif kind == TokenKind.KwFn and depth == 0 and index + 1 < count {
            let name_token = tokens[index + 1]
            if name_token.kind == TokenKind.Ident and is_test_name(name_token.word) {
                if _no_parameters(tokens, index + 2) { names.push(name_token.word) }
            }
        }
        index += 1
    }
    return names
}

#: Whether the parameter list starting at `tokens[at]` (after any generic
#: brackets) is empty.
fn _no_parameters(tokens: list[Token], start: int) -> bool {
    let count = tokens.len()
    var at = start
    if at < count and tokens[at].kind == TokenKind.LBracket {
        var nesting = 0
        while at < count {
            let kind = tokens[at].kind
            if kind == TokenKind.LBracket { nesting += 1 }
            if kind == TokenKind.RBracket {
                nesting -= 1
                if nesting == 0 { break }
            }
            at += 1
        }
        at += 1
    }
    if at >= count or tokens[at].kind != TokenKind.LParen { return false }
    at += 1
    while at < count and tokens[at].kind == TokenKind.Newline { at += 1 }
    return at < count and tokens[at].kind == TokenKind.RParen
}
