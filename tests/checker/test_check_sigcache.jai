#: The signature cache: what `SigLoader` keeps in `__jaicache__` so the next
#: process need not parse an imported module again.
#:
#: What has to hold is that a kept signature changes nothing but the cost: the
#: tree parsed from it is the tree a full parse leaves once its bodies are
#: stripped, spans included; a module that does not parse is never kept and
#: still offers nothing; and a kept signature that no longer matches its
#: source, or is damaged, is ignored rather than believed. Each test writes its
#: own module under `TMPDIR`, and `clear_shared_signatures` stands in for the
#: next process, since it is the in-process share that would otherwise answer.
from std.test import assert_eq, assert_true
from jaithon.ast import Node, NodeKind
from jaithon.ast_encode import to_json
from jaithon.compile.parser import parse
from jaithon.compile.check.modsig import ModuleSig, SigLoader, clear_shared_signatures
from jaithon.compile.check.modsig import signature_cache_enabled, signature_text

#: A module with every shape whose body the cache blanks, and the brace-heavy
#: text a character-level skip would get wrong.
const TRICKY: str = """#: A module for the signature cache tests.
import std.math
from std.str import StringBuilder as Builder

pub const LIMIT: int = 3
pub let (WIDTH, HEIGHT) = (640, 480)

pub fn plain(a: int, b: str = "}{", c: dict[str, int] = {"k": 1}) -> str {
    let nested = {"k": {"n": [1, 2, {"m": 3}]}}
    let s = f"{a} {{literal}} {nested["k"]} }}"
    if a > 0 { return s }
    return "}" + '{' + "\\u{7d}"
}

pub fn spread(xs: list[int]) -> int {
    # a comment with a brace }
    var total = 0
    for x in xs {
        total += x
    }
    return total
}

pub fn counter(n: int) -> int {
    var i = 0
    while i < n {
        yield i
        i += 1
    }
}

pub class Box {
    pub let value: int
    let note: str = "a } in a field default"

    pub fn init(self, value: int) { self.value = value }

    pub get doubled() -> int {
        return self.value * 2
    }

    pub fn café(self) -> str { return "héllo — ✓ {" }
}

pub trait Shape {
    fn area(self) -> float
    fn name(self) -> str {
        return "shape"
    }
}

pub enum Color {
    Red
    Green

    pub fn code(self) -> int {
        if self == Color.Red { return 1 }
        return 2
    }
}

let callback = |x| { x + 1 }

if LIMIT > 2 {
    let inner = 1
}
"""

fn _strip(stmts: list[Node]) -> void {
    for node in stmts {
        if node.kind == NodeKind.FnDecl {
            _strip_one(node)
        } elif node.kind == NodeKind.ClassDecl {
            for method in node.child_list("methods") { _strip_one(method) }
            for method in node.child_list("getters") { _strip_one(method) }
            for method in node.child_list("setters") { _strip_one(method) }
        } elif node.kind == NodeKind.TraitDecl or node.kind == NodeKind.EnumDecl {
            for method in node.child_list("methods") { _strip_one(method) }
        }
    }
}

fn _strip_one(fn_node: Node) -> void {
    let body = fn_node.child("body")
    if body is null or body.kind != NodeKind.Block { return }
    let empty: list[Node] = []
    body.set("stmts", empty)
}

fn _stripped_json(source: str) -> str {
    let program = parse(source, 7)
    if program is null { throw AssertionError("the source did not parse") }
    _strip(program.child_list("stmts"))
    return to_json(program)
}

fn test_a_damaged_kept_signature_is_ignored() -> void {
    if not signature_cache_enabled() { return }
    let dir = _module_dir("damaged", TRICKY)
    let cold = _load_fresh(dir)
    let kept = f"{dir}/__jaicache__/tricky.jsig"
    let text = _read(kept)
    assert_true(text.starts_with("jsig "), "nothing was kept")

    _write(kept, _edit_first_line(text, 0, false))
    assert_eq(_decl_text(_load_fresh(dir)), _decl_text(cold))
    _write(kept, _edit_first_line(text, 1, true))
    let moved = _load_fresh(dir)
    assert_eq(_decl_text(moved), _decl_text(cold))
    assert_eq(_tree_text(moved), _tree_text(cold))
    _write(kept, text[:text.len() // 2])
    assert_eq(_decl_text(_load_fresh(dir)), _decl_text(cold))
    _write(kept, "jsig not a header\n")
    assert_eq(_decl_text(_load_fresh(dir)), _decl_text(cold))
}

#: `text`, a kept signature, with the first digit of the first edge line
#: (`section` 0) or body-range line (`section` 1) changed, and the header's
#: checksum recomputed when `fix_crc` is set.
fn _edit_first_line(text: str, section: int, fix_crc: bool) -> str {
    let lines = text.split("\n")
    let fields = lines[0].split(" ")
    let edges_length = int(fields[5])
    let ranges_length = int(fields[6])
    var index = 1
    if section == 1 {
        var used = 0
        while used < edges_length {
            used += lines[index].len() + 1
            index += 1
        }
    }
    let line = lines[index]
    let first = if line[0] == "1" { "2" } else { "1" }
    lines[index] = first + line[1:]
    var meta_lines: list[str] = []
    var used = 0
    var at = 1
    while used < edges_length + ranges_length {
        meta_lines.push(lines[at])
        used += lines[at].len() + 1
        at += 1
    }
    if fix_crc {
        let meta = "\n".join(meta_lines) + "\n"
        fields[7] = f"{__prim__.crc32(__prim__.str_encode(meta))}"
        lines[0] = " ".join(fields)
    }
    return "\n".join(lines)
}

fn _load_fresh(dir: str) -> ModuleSig {
    clear_shared_signatures()
    let sig = SigLoader().load("tricky", dir)
    if sig is null { throw AssertionError(f"tricky did not load from {dir}") }
    return sig
}

fn _decl_text(sig: ModuleSig) -> str {
    return ",".join([entry.name for entry in sig.decls])
}

#: The kept tree as JSON, with this load's file id spelled the same for both.
fn _tree_text(sig: ModuleSig) -> str {
    let program = sig.program
    if program is null { return "null" }
    let own = f"\"file\": {sig.file_id}"
    let packed = f"\"file\":{sig.file_id}"
    return to_json(program).replace(own, "\"file\": F").replace(packed, "\"file\":F")
}

fn _edge_text(sig: ModuleSig) -> str {
    var parts: list[str] = []
    for edge in sig.imports {
        let own = if edge.span.file == sig.file_id { "own" } else { f"{edge.span.file}" }
        parts.push(f"{edge.dotted}@{own}:{edge.span.start}-{edge.span.end}")
    }
    return ",".join(parts)
}

fn _module_dir(name: str, source: str) -> str {
    var base = __prim__.os_env("TMPDIR") ?? "/tmp"
    while base.len() > 1 and base.ends_with("/") { base = base[:base.len() - 1] }
    let dir = f"{base}/jaithon-sigcache-tests-{__prim__.time_mono()}/{name}"
    __prim__.io_mkdir(dir, true)
    _write(f"{dir}/tricky.jai", source)
    return dir
}

fn _write(path: str, text: str) -> void {
    let handle = __prim__.io_open(path, "wb")
    __prim__.io_write(handle, text)
    __prim__.io_close(handle)
}

fn _read(path: str) -> str {
    let handle = __prim__.io_open(path, "rb")
    let raw = __prim__.io_read(handle, -1)
    __prim__.io_close(handle)
    return __prim__.str_decode(raw)
}

fn _exists(path: str) -> bool {
    return __prim__.io_stat(path, true) is not null
}
