#: An imported module's signatures, for the checker: `src/sema/modsig.c`.
#:
#: Modules resolve at run time (spec §8), so cross-module calls reach the front
#: end unchecked. `SigLoader` parses a module's source for signatures alone; no
#: body is checked. A `.jaic` cannot serve: a warm cache means no AST exists.
from jaithon.ast import Node, NodeKind, Span
from jaithon.compile.parser import parse
from jaithon.compile.check.modsig.cache import _KEEP_SIG_BODIES, _blank, _keep_signature
from jaithon.compile.check.modsig.cache import _read_kept, _read_ranges, _sig_cache_on
from jaithon.compile.check.modsig.cache import signature_cache_enabled, signature_text
from jaithon.compile.check.modsig.path import MODULE_EXT, PACKAGE_FILE, PROJECT_MANIFEST
from jaithon.compile.check.modsig.path import _decode, _dirname, _read_bytes, absolute
from jaithon.compile.check.modsig.path import default_search_path, dirname, read_source
from jaithon.compile.check.modsig.path import resolve_module_path, split_module_name

export { signature_cache_enabled, signature_text }
export { MODULE_EXT, PACKAGE_FILE, PROJECT_MANIFEST, absolute, default_search_path }
export { dirname, read_source, resolve_module_path, split_module_name }

#: How many re-exports `SigLoader.find` follows. `SIG_MAX_REEXPORT_DEPTH` in C.
pub const MAX_REEXPORT_DEPTH: int = 8

#: One top-level name a module declares, and the node that declares it.
pub class SigDecl {
    #: The name as written.
    pub let name: str
    #: The `FnDecl`, `ClassDecl`, `TraitDecl`, `EnumDecl` or `TypeDecl` node.
    pub let decl: Node

    pub fn init(self, name: str, decl: Node) {
        self.name = name
        self.decl = decl
    }
}

#: A name a module re-exports rather than declares, via a top-level `from`.
pub class SigReexport {
    #: The name this module offers.
    pub let local: str
    #: The name the other module declares, which differs under an alias.
    pub let remote: str
    #: The dotted module name, as written. Spelled `source` because `from` is a
    #: reserved word; the C field is `from`.
    pub let source: str

    pub fn init(self, local: str, remote: str, source: str) {
        self.local = local
        self.remote = remote
        self.source = source
    }
}

#: One module a module imports. `ImportEdge` in `src/runtime/modules/module.c`: a plain
#: `import m` binds no name, so only this records the edge that can close a cycle.
pub class SigImport {
    #: The dotted module name, as written.
    pub let dotted: str
    #: The import statement, for the diagnostic that names the cycle.
    pub let span: Span

    pub fn init(self, dotted: str, span: Span) {
        self.dotted = dotted
        self.span = span
    }
}

#: One module's signatures: what it declares, and what it passes along.
pub class ModuleSig {
    #: The resolved file, absolute and normalised. The loader's cache key.
    pub let path: str
    #: The dotted name it was first loaded under, e.g. `"std.gui"`.
    pub let dotted: str
    #: The id its spans carry, unique within one loader.
    pub let file_id: int
    #: The parsed tree, or null when the file did not parse.
    pub var program: Node?
    #: Every top-level declaration, in source order.
    pub let decls: list[SigDecl]
    #: The class, trait and enum subset of `decls`, in source order. A `TypeDecl`
    #: is deliberately absent: an alias introduces no type of its own.
    pub let types: list[SigDecl]
    #: Names re-exported by a `from ... import ...` at the top level.
    pub let reexports: list[SigReexport]
    #: Every module this one imports, in source order.
    pub let imports: list[SigImport]
    #: Modules re-exported wholesale by a `from ... import *`.
    pub let wildcards: list[str]
    #: Whether everything above is filled in. False only between
    #: `SigLoader.load_edges` answering from a kept signature -- `path` and
    #: `imports` are then exact -- and the first `SigLoader.load` of it.
    pub var parsed: bool

    #: Until `parsed`: the source's bytes, and the kept signature's lines
    #: naming the bodies to blank -- read only if something asks for more.
    var _raw: any
    var _ranges: any

    pub fn init(self, path: str, dotted: str, file_id: int) {
        self.path = path
        self.dotted = dotted
        self.file_id = file_id
        self.program = null
        self.decls = []
        self.types = []
        self.reexports = []
        self.imports = []
        self.wildcards = []
        self.parsed = true
        self._raw = null
        self._ranges = null
    }

    #: Fill in everything from `raw`, the module's bytes, and `text`, them
    #: decoded: parse, keep the signature on disk, collect, strip.
    pub fn parse_source(self, raw: any, text: str) -> void {
        let program = parse(text, self.file_id)
        if program != null and program.kind == NodeKind.Program and _sig_cache_on() {
            _keep_signature(self.path, raw, program)
        }
        self._fill(program)
    }

    #: Take `path` and `imports` from a kept signature and defer the rest
    #: until `ensure_parsed`. `edges` holds `(start, end, dotted)` per import;
    #: `ranges` is the kept signature's `start end` lines for the bodies to
    #: blank, as bytes.
    pub fn defer_parse(self, raw: any, edges: list[tuple[int, int, str]], ranges: any) {
        for (start, end, dotted) in edges {
            self.imports.push(SigImport(dotted, Span(self.file_id, start, end)))
        }
        self._raw = raw
        self._ranges = ranges
        self.parsed = false
    }

    #: Parse what `defer_parse` held back: the source with its bodies blanked,
    #: or the whole source when that does not parse here.
    pub fn ensure_parsed(self) -> void {
        if self.parsed { return }
        let raw = self._raw
        let lines = self._ranges
        self._raw = null
        self._ranges = null
        self.parsed = true
        while self.imports.len() > 0 { let _dropped = self.imports.pop() }

        var program: Node? = null
        let ranges = _read_ranges(lines)
        let blanked = if ranges is null { null } else { _blank(raw, ranges) }
        if blanked is not null { program = parse(blanked, self.file_id) }
        if program is not null and program.kind == NodeKind.Program {
            self._fill(program)
            return
        }
        let source = _decode(raw)
        if source is null {
            self._fill(null)
            return
        }
        self.parse_source(raw, source)
    }

    fn _fill(self, program: Node?) -> void {
        self.program = program
        if program != null and program.kind == NodeKind.Program {
            _collect(self, program.child_list("stmts"))
            if not _KEEP_SIG_BODIES { _strip_bodies(program.child_list("stmts")) }
        }
    }

    #: `"std.gui.Window"`: the name an imported type is interned under, so two
    #: modules' `Node`s differ. Leading dots say nothing about identity: dropped.
    pub fn qualify(self, name: str) -> str {
        var index = 0
        while index < self.dotted.len() and self.dotted[index] == "." { index += 1 }
        let stripped = self.dotted[index:]
        if stripped == "" { return f"{self.dotted}.{name}" }
        return f"{stripped}.{name}"
    }
}

#: Whether loaders share the signatures they parse. `JAITHON_SIG_SHARE=0`
#: gives every loader its own parse of every module, as before.
#:
#: A loader is built per search path, and the search path is the checked
#: file's directory and every directory above it, so each directory of a tree
#: got its own loader -- and each loader parsed the whole import closure of
#: that directory again. Checking lib/jaithon (13 directories) lexed and parsed
#: about 3.4 times as much source as the tree holds. A signature depends only
#: on the file it was parsed from and the name it was loaded under, so any
#: loader that resolves the same pair can take the same `ModuleSig`.
let _SHARE_SIGS: bool = (__prim__.os_env("JAITHON_SIG_SHARE") ?? "1") != "0"

#: Signatures parsed by any loader, keyed by `_shared_key(path, dotted)`.
var _shared_sigs: dict[str, ModuleSig] = {}

#: The next file id any loader hands out while signatures are shared. One
#: counter for all of them: a loader that adopts another's signature adopts
#: its file id too, and spans carry those ids, so no two loaders may ever hand
#: out the same one.
var _next_shared_file_id: int = 1

fn _shared_key(path: str, dotted: str) -> str {
    return path + "\n" + dotted
}

#: Forget every shared signature, so the next load re-reads from disk.
pub fn clear_shared_signatures() -> void {
    _shared_sigs = {}
}

#: Every module signature one checker loaded, not the C's file-static vector.
pub class SigLoader {
    #: `jaiResolveModulePath`'s `sUserDirs` and `sLibDirs`, concatenated.
    pub let search: list[str]

    var _cache: dict[str, ModuleSig]
    var _by_file: dict[int, ModuleSig]
    var _resolved: dict[str, dict[str, str]]
    var _next_file_id: int
    var _visiting: list[str]
    var _partial: bool

    #: Build a loader. `first_file_id` leaves 0 to the file being checked.
    pub fn init(self, search: list[str] = [], first_file_id: int = 1) {
        self.search = search
        self._cache = {}
        self._by_file = {}
        self._resolved = {}
        self._next_file_id = first_file_id
        self._visiting = []
        self._partial = false
    }

    #: Load, or return the cached, signature of the module `dotted` names, from
    #: the directory of the file that wrote the import. Null, silently, when it
    #: cannot be found. A file that fails to parse is still cached, empty.
    pub fn load(self, dotted: str, from_dir: str = "") -> ModuleSig? {
        let sig = self.load_edges(dotted, from_dir)
        if sig is not null { sig.ensure_parsed() }
        return sig
    }

    #: `load` for a caller that reads only `path` and `imports` -- the import
    #: walk, which visits a module's whole closure to find a cycle and reads
    #: nothing else. From a kept signature that is two small reads and no
    #: parse; `load` parses it when something asks for more. File ids are
    #: handed out here, so they come out in the same order either way.
    pub fn load_edges(self, dotted: str, from_dir: str = "") -> ModuleSig? {
        if dotted == "" { return null }
        let resolved = self._resolve(dotted, from_dir)
        if resolved is null { return null }
        if resolved in self._cache { return self._cache[resolved] }

        let key = _shared_key(resolved, dotted)
        if _SHARE_SIGS and key in _shared_sigs {
            let shared = _shared_sigs[key]
            self._cache[resolved] = shared
            self._by_file[shared.file_id] = shared
            return shared
        }

        let raw = _read_bytes(resolved)
        if raw is null { return null }
        let kept = if _sig_cache_on() { _read_kept(resolved, raw) } else { null }
        var text: str? = null
        if kept is null {
            text = _decode(raw)
            if text is null { return null }
        }

        let sig = ModuleSig(resolved, dotted, self._take_file_id())
        if kept is not null {
            sig.defer_parse(raw, kept.edges, kept.ranges)
        } else {
            sig.parse_source(raw, text ?? "")
        }

        self._cache[resolved] = sig
        self._by_file[sig.file_id] = sig
        if _SHARE_SIGS { _shared_sigs[key] = sig }
        return sig
    }

    fn _take_file_id(self) -> int {
        var taken = self._next_file_id
        if _SHARE_SIGS {
            if _next_shared_file_id > taken { taken = _next_shared_file_id }
            _next_shared_file_id = taken + 1
        }
        self._next_file_id = taken + 1
        return taken
    }

    #: `resolve_module_path` for this loader's search path, remembered. Every
    #: `load` resolves before it can consult the cache, and resolving walks the
    #: search path with two `stat` calls per directory: those calls were 5% of
    #: a `check`. Only a hit is remembered, so a module that appears later is
    #: still found.
    #:
    #: Keyed by directory and then by name, not by the two joined: `load` runs
    #: for every edge of every import walk, and a joined key was a string built
    #: and thrown away each time.
    fn _resolve(self, dotted: str, from_dir: str) -> str? {
        var known = self._resolved.get(from_dir, null)
        if known is null {
            known = {}
            self._resolved[from_dir] = known
        }
        if dotted in known { return known[dotted] }
        let found = resolve_module_path(dotted, from_dir, self.search)
        if found is not null { known[dotted] = found }
        return found
    }

    #: The declaration `name` denotes in `sig`, and the module that declares it —
    #: its annotations are read in that namespace, not the re-exporter's.
    pub fn find(self, sig: ModuleSig, name: str) -> tuple[Node?, ModuleSig] {
        self._partial = false
        let found = self._find_in(sig, name, MAX_REEXPORT_DEPTH)
        let owner = found[1]
        if owner is null { return (null, sig) }
        return (found[0], owner)
    }

    #: Whether the last `find` searched a surface it could not see all of: a
    #: module that did not parse, a re-export whose source is missing, a cycle,
    #: or the re-export budget running out. A null decl means "absent" only
    #: when this is false; otherwise the loader simply did not get to look.
    pub fn partial(self) -> bool {
        return self._partial
    }

    #: The signature parsed from `file_id`, or null when that file is not one.
    #: Spans carry their file, so an indirectly reached declaration traces back.
    pub fn for_file(self, file_id: int) -> ModuleSig? {
        if file_id not in self._by_file { return null }
        let sig = self._by_file[file_id]
        sig.ensure_parsed()
        return sig
    }

    #: Every signature loaded so far, in load order.
    pub fn loaded(self) -> list[ModuleSig] {
        var out: list[ModuleSig] = []
        for given in self._by_file.keys().sorted() {
            let sig = self._by_file[given]
            sig.ensure_parsed()
            out.push(sig)
        }
        return out
    }

    fn _find_in(self, sig: ModuleSig, name: str, depth: int) -> tuple[Node?, ModuleSig?] {
        if depth <= 0 or sig.path in self._visiting {
            self._partial = true
            return (null, null)
        }
        sig.ensure_parsed()
        if sig.program is null { self._partial = true }
        for entry in sig.decls {
            if entry.name == name { return (entry.decl, sig) }
        }
        self._visiting.push(sig.path)
        let found = self._follow(sig, name, depth)
        let _left = self._visiting.pop()
        return found
    }

    fn _follow(self, sig: ModuleSig, name: str, depth: int) -> tuple[Node?, ModuleSig?] {
        let here = _dirname(sig.path)
        for entry in sig.reexports {
            if entry.local != name { continue }
            let next = self.load(entry.source, here)
            if next is null {
                self._partial = true
                continue
            }
            let found = self._find_in(next, entry.remote, depth - 1)
            if found[0] is not null { return found }
        }
        for wildcard in sig.wildcards {
            let next = self.load(wildcard, here)
            if next is null {
                self._partial = true
                continue
            }
            let found = self._find_in(next, name, depth - 1)
            if found[0] is not null { return found }
        }
        return (null, null)
    }
}

#: A signature is read for what its functions take and return, never for what
#: they do -- the one question asked of a body is whether there is one, which
#: is what makes a method abstract. So each top-level function's and method's
#: block is emptied once the declarations are collected. The whole file was
#: still parsed, so a file that does not parse answers exactly as before; what
#: changes is that a loaded module no longer keeps every statement it holds
#: alive for the rest of the run, for each collection to trace again. Peak
#: memory of `check lib/jaithon` went from 237 MB to 138 MB.
fn _strip_bodies(stmts: list[Node]) -> void {
    for node in stmts {
        if node.kind == NodeKind.FnDecl {
            _strip_body(node)
        } elif node.kind == NodeKind.ClassDecl {
            for method in node.child_list("methods") { _strip_body(method) }
            for method in node.child_list("getters") { _strip_body(method) }
            for method in node.child_list("setters") { _strip_body(method) }
        } elif node.kind == NodeKind.TraitDecl or node.kind == NodeKind.EnumDecl {
            for method in node.child_list("methods") { _strip_body(method) }
        }
    }
}

fn _strip_body(fn_node: Node) -> void {
    let body = fn_node.child("body")
    if body is null or body.kind != NodeKind.Block { return }
    let empty: list[Node] = []
    body.set("stmts", empty)
}

fn _collect(sig: ModuleSig, stmts: list[Node]) -> void {
    for node in stmts {
        match node.kind {
            NodeKind.FnDecl => { _add_decl(sig, node.opt_text("name"), node, false) }
            NodeKind.ClassDecl => { _add_decl(sig, node.opt_text("name"), node, true) }
            NodeKind.TraitDecl => { _add_decl(sig, node.opt_text("name"), node, true) }
            NodeKind.EnumDecl => { _add_decl(sig, node.opt_text("name"), node, true) }
            NodeKind.TypeDecl => { _add_decl(sig, node.opt_text("name"), node, false) }
            NodeKind.VarDecl => { _add_var_decl(sig, node) }
            NodeKind.Import => {
                _add_edge(sig, node)
                _add_import_decl(sig, node)
            }
            NodeKind.FromImport => { _add_import(sig, node) }
            _ => { }
        }
    }
}

#: A top-level `import x.y as z` (or unaliased `import x.y`) binds `z` (or
#: `y`) in the module's own scope same as any other top-level statement, and
#: the runtime module object exposes every one of those -- `import .fft as
#: fft` inside `jainum/mod.jai` is the only reason `nn.fft.rfft(...)` resolves
#: after `import jainum as nn`. Without this, `find()` cannot see `fft` as a
#: member of `jainum` at all, and `_module_member`/`_bind_imported` would
#: report it unknown even though it genuinely is one.
fn _add_import_decl(sig: ModuleSig, node: Node) -> void {
    let path = node.opt_text("path")
    if path is null { return }
    _add_decl(sig, node.opt_text("alias") ?? _tail_of(path), node, false)
}

fn _tail_of(dotted: str) -> str {
    let cut = dotted.rfind(".")
    if cut < 0 { return dotted }
    return dotted[cut + 1:]
}

#: A top-level `let`/`const`/`var`, e.g. `pub const PI: float = 3.14159...`.
#: A destructuring pattern (`pub let (WIDTH, HEIGHT) = (640, 480)`) binds every
#: one of its names at module scope and the runtime exports every one of them,
#: so all of them are recorded: leaving them out makes `find()` miss a name the
#: module genuinely has, which is now an error rather than silence.
fn _add_var_decl(sig: ModuleSig, node: Node) -> void {
    _add_pattern_names(sig, node.child("pattern"), node)
}

fn _add_pattern_names(sig: ModuleSig, pattern: Node?, node: Node) -> void {
    if pattern is null { return }
    if pattern.kind == NodeKind.PatBind {
        _add_decl(sig, pattern.opt_text("name"), node, false)
        return
    }
    if pattern.kind != NodeKind.PatTuple and pattern.kind != NodeKind.PatList { return }
    for element in pattern.child_list("elems") {
        _add_pattern_names(sig, element, node)
    }
}

fn _add_edge(sig: ModuleSig, node: Node) -> void {
    let source = node.opt_text("path")
    if source is null { return }
    sig.imports.push(SigImport(source, node.span))
}

fn _add_decl(sig: ModuleSig, name: str?, decl: Node, is_type: bool) -> void {
    if name is null { return }
    let entry = SigDecl(name, decl)
    sig.decls.push(entry)
    if is_type { sig.types.push(entry) }
}

fn _add_import(sig: ModuleSig, node: Node) -> void {
    let source = node.opt_text("path")
    if source is null { return }
    sig.imports.push(SigImport(source, node.span))
    if node.flag("isWildcard") {
        sig.wildcards.push(source)
        return
    }
    for item in node.records("items") {
        let name: str? = item["name"]
        if name is null { continue }
        let alias: str? = item["alias"]
        sig.reexports.push(SigReexport(alias ?? name, name, source))
    }
}
