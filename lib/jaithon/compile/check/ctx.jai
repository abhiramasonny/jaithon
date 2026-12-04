#: The checker's shared state, and the default callbacks it starts with.
from jaithon.ast import Node, NodeKind, OpKind, Span, TypeExpr
from jaithon.ast import TypeKind as SynKind
from jaithon.compile.check.assign import assignable, widen_target
from jaithon.compile.check.kinds import TyKind
from jaithon.compile.check.predicate import is_optional
from jaithon.compile.check.relate import narrow
from jaithon.compile.check.render import render
from jaithon.compile.check.ty import Type, TypeDecl
from jaithon.compile.check.universe import Universe, fn_of
from jaithon.compile.diag import Diagnostic, DiagnosticBag
from jaithon.compile.symbol import Resolution, Symbol, SymbolKind

#: A `float` reaching an `int`, the direction that loses information.
pub const E0411_INT_FLOAT_MIX: str = "E0411"

#: How many narrowing facts one condition contributes, matching `MAX_FACTS`.
pub const MAX_FACTS: int = 8

#: One thing a condition proved about a binding, on the branch it names.
pub class NarrowFact {
    #: The binding the fact is about.
    pub let symbol: Symbol
    #: The type the test compared it against.
    pub let by: Type
    #: True on the edge where the test succeeded.
    pub let positive: bool

    #: Record that `symbol` was tested against `by`.
    pub fn init(self, symbol: Symbol, by: Type, positive: bool) {
        self.symbol = symbol
        self.by = by
        self.positive = positive
    }
}

#: Everything one checker run holds, and every operation this file borrows.
pub class Ctx {
    #: The intern table every answer is built from.
    pub let universe: Universe
    #: Where diagnostics go. A `var` because a foreign scope swaps in a scratch
    #: bag: a signature read out of another module must not raise a diagnostic
    #: against this file.
    pub var bag: DiagnosticBag
    #: What the resolver decided: symbols, and which brackets held type args.
    pub let resolution: Resolution

    #: The class whose body is being checked, for `self`, `super` and visibility.
    pub var current_class: TypeDecl?
    #: What the function whose body is being checked was declared to return, or
    #: null outside every body.
    pub var current_return_type: Type?
    #: `--strict`: an unannotated parameter is an error. The C's `Checker.strict`.
    pub var strict: bool
    #: Whether a folded operator node is replaced by its literal.
    pub var fold_constants: bool
    #: `const` name to the initialiser it folded to, as `fold.jai` takes it.
    pub var consts: dict[str, Node]
    #: How far each declaration has got through layout, keyed by `id(decl)`:
    #: absent or 0 for unstarted, 1 for in progress, 2 for laid out. Layout has
    #: to be idempotent, and a declaration reached again while in progress is
    #: `E0706`.
    pub var layout_status: dict[int, int]

    var node_types: dict[int, Type]
    var symbol_types: dict[int, Type]
    var decls_by_name: dict[str, TypeDecl]
    var decls_by_node: dict[int, TypeDecl]
    var decl_order: list[TypeDecl]
    var decl_seen: set[int]
    var decl_aliases: dict[int, str]
    var imported_decls: dict[int, Node]
    var resolved_types: dict[int, Type]
    #: The signature loader, so a qualified member can be resolved against the
    #: module it came from. Null when nothing set one, and then `m.f` is `any`.
    pub var sig_loader: any?
    #: The module whose namespace names currently resolve in, or null for this
    #: file's own.
    pub var foreign_origin: any?
    #: Every name an import bound in this file. A name in here that denotes no
    #: declaration this checker could load is `any` rather than E0402.
    pub var imported_names: set[str]
    #: The module signature each `import` binding names, by that binding.
    pub var module_aliases: dict[str, any]
    #: The enum each qualified pattern `m.Enum.Variant` named, by the owner as
    #: written (`m.Enum`), for the emitter to read a variant's tag from.
    pub var qualified_enums: dict[str, Node]
    #: The directory of the file being checked, where an import resolves from.
    pub var source_dir: str
    var narrow_symbols: list[Symbol]
    var narrow_saved: list[Type]
    var type_names: list[tuple[str, Type]]

    #: Check that `source` fits `target`, converting or guarding where it must.
    pub var require_assignable: fn(Ctx, Node?, Type?, Type?, str, str) -> bool
    #: Push an expected type down into a literal before it is checked.
    pub var apply_context: fn(Ctx, Node?, Type?) -> void
    #: Rewrite an `int` expression so that it produces `to`, a `float`.
    pub var widen_to_float: fn(Ctx, Node?, Type) -> void
    #: The type a written annotation denotes.
    #: **The default answers null**, so every annotation reads as `any`.
    pub var resolve_ast_type: fn(Ctx, TypeExpr?) -> Type?
    #: The type a bare name denotes, when it denotes one.
    #: The default answers from the declaration registry; `checker.jai` extends it.
    pub var lookup_type_name: fn(Ctx, str?) -> Type?
    #: Lay a declaration out, so that its members can be looked up.
    #: **The default does nothing.**
    pub var layout_decl: fn(Ctx, TypeDecl?) -> void
    #: Bind a pattern against the type it destructures.
    #: **The default does nothing**, so a comprehension's loop variable is `any`.
    pub var check_pattern: fn(Ctx, Node?, Type) -> void
    #: Check a block in expression position.
    #: **The default does nothing.**
    pub var check_block: fn(Ctx, Node?) -> void
    #: Check a statement that reached expression position.
    #: **The default does nothing.**
    pub var check_stmt: fn(Ctx, Node?) -> void
    #: Check a declaration that appeared in a block.
    #: **The default does nothing.**
    pub var check_decl: fn(Ctx, Node?) -> void
    #: Check the body of a lambda or an anonymous function.
    #: **The default does nothing**; `function_type` still builds the signature.
    pub var check_function: fn(Ctx, Node?) -> void
    #: The `Fn` type of a function, lambda or anonymous function node.
    #: The default gives `any` per parameter until `resolve_ast_type` is
    #: supplied; the arity and flags are right anyway.
    pub var function_type: fn(Ctx, Node?) -> Type
    #: The type of a `match` in expression position.
    #: **The default answers `any`** and checks nothing.
    pub var match_expr: fn(Ctx, Node?, bool) -> Type
    #: Whether this expression is a module object bound by `import m`.
    #: **The default answers false.**
    pub var is_module: fn(Ctx, Node?) -> bool
    #: The type of `name` in a module, and the declaration behind it.
    #: **The default answers `(any, null)`.**
    pub var module_member: fn(Ctx, Node?, str) -> (Type, Node?)

    #: Build a run over `universe`, with a fresh bag and resolution by default.
    pub fn init(
        self,
        universe: Universe,
        bag: DiagnosticBag? = null,
        resolution: Resolution? = null
    ) {
        self.universe = universe
        self.bag = bag ?? DiagnosticBag()
        self.resolution = resolution ?? Resolution()
        self.current_class = null
        self.current_return_type = null
        self.strict = false
        self.fold_constants = true
        self.consts = {}
        self.layout_status = {}
        self.node_types = {}
        self.symbol_types = {}
        self.decls_by_name = {}
        self.decls_by_node = {}
        self.decl_order = []
        self.decl_seen = set()
        self.decl_aliases = {}
        self.imported_decls = {}
        self.resolved_types = {}
        self.sig_loader = null
        self.foreign_origin = null
        self.imported_names = set()
        self.module_aliases = {}
        self.qualified_enums = {}
        self.source_dir = ""
        self.narrow_symbols = []
        self.narrow_saved = []
        self.type_names = []
        self.require_assignable = _default_require_assignable
        self.apply_context = _default_apply_context
        self.widen_to_float = _default_widen_to_float
        self.resolve_ast_type = _default_resolve_ast_type
        self.lookup_type_name = _default_lookup_type_name
        self.layout_decl = _default_layout_decl
        self.check_pattern = _default_check_pattern
        self.check_block = _default_check_block
        self.check_stmt = _default_check_stmt
        self.check_decl = _default_check_decl
        self.check_function = _default_check_function
        self.function_type = _default_function_type
        self.match_expr = _default_match_expr
        self.is_module = _default_is_module
        self.module_member = _default_module_member
    }

    #: Record the type of `node`. The C writes `AstNode.type`.
    pub fn set_type(self, node: Node?, ty: Type?) -> void {
        if node is null or ty is null { return }
        self.node_types[id(node)] = ty
    }

    #: The type recorded for `node`, or null when there is none.
    pub fn type_of(self, node: Node?) -> Type? {
        if node is null { return null }
        return self.node_types.get(id(node), null)
    }

    #: Forget the type of `node`. The C writes `node->type = NULL`.
    pub fn clear_type(self, node: Node?) -> void {
        if node is null { return }
        if id(node) in self.node_types { self.node_types.remove(id(node)) }
    }

    #: The type of a binding, which is `Symbol.type` in the C.
    pub fn symbol_type(self, symbol: Symbol?) -> Type? {
        if symbol is null { return null }
        return self.symbol_types.get(id(symbol), null)
    }

    #: Give `symbol` a type.
    pub fn set_symbol_type(self, symbol: Symbol?, ty: Type?) -> void {
        if symbol is null or ty is null { return }
        self.symbol_types[id(symbol)] = ty
    }

    #: Register a declaration, by name and by declaring node. `visible` is
    #: `DeclEntry.visible`: everything an imported module declares is registered
    #: so annotations can mention siblings, but only what this file imported may
    #: be reached by a bare name.
    pub fn register_decl(self, decl: TypeDecl, visible: bool = true, binding: str? = null) -> void {
        let name = binding ?? decl.name
        if visible and name not in self.decls_by_name {
            self.decls_by_name[name] = decl
            if name != decl.name { self.decl_aliases[id(decl)] = name }
        }
        let node = decl.node
        if node is not null and id(node) not in self.decls_by_node {
            self.decls_by_node[id(node)] = decl
        }
        if id(decl) not in self.decl_seen {
            self.decl_seen.add(id(decl))
            self.decl_order.push(decl)
        }
    }

    #: The registered declaration `name` reaches in this file.
    pub fn decl_named(self, name: str?) -> TypeDecl? {
        if name is null { return null }
        return self.decls_by_name.get(name, null)
    }

    #: Every registered declaration, in registration order. The list itself, not
    #: a copy: laying a declaration out can register a type from a third module,
    #: and the caller's loop has to see the entries that appear behind it.
    pub fn all_decls(self) -> list[TypeDecl] {
        return self.decl_order
    }

    #: The name a runtime guard checks `t` against here, or null when `t` has no
    #: declaration. A guard names a class the way the module's globals reach
    #: it: the bare name or alias that binds it, else `m.Name` through an
    #: `import`, else `any`, since another module's bare name may mean another
    #: class here.
    pub fn binding_name(self, t: Type?) -> str? {
        if t is null or not t.is_named() { return null }
        for declared in self.decl_order {
            if declared.ty != t { continue }
            let bound = self.decl_aliases.get(id(declared), declared.name)
            let holder = self.decls_by_name.get(bound, null)
            if holder is not null and id(holder) == id(declared) { return bound }
            return self._qualified_binding(declared) ?? "any"
        }
        return null
    }

    fn _qualified_binding(self, declared: TypeDecl) -> str? {
        let loader = self.sig_loader
        if loader is null { return null }
        for alias in self.module_aliases.keys() {
            let found = loader.find(self.module_aliases[alias], declared.name)
            let node = found[0]
            if node is not null and id(node) == id(declared.node) {
                return f"{alias}.{declared.name}"
            }
        }
        return null
    }

    #: Every enum declaration a bare name reaches here, by that name.
    #: The emitter needs it: an enum pattern's tag is the variant's position in
    #: the declaration, which for an imported enum is in another file.
    #: Every type name this compilation knows and what each was declared as --
    #: the file's own declarations and the imported ones alike.
    pub fn declared_kinds(self) -> dict[str, TyKind] {
        var out: dict[str, TyKind] = {}
        for name in self.decls_by_name.keys() {
            let declared = self.decls_by_name[name]
            var kind = TyKind.Class
            if declared.is_enum {
                kind = TyKind.Enum
            } elif declared.is_trait {
                kind = TyKind.Trait
            }
            out[name] = kind
        }
        return out
    }

    pub fn enum_decls(self) -> dict[str, Node] {
        var out: dict[str, Node] = {}
        for name in self.decls_by_name.keys() {
            let declared = self.decls_by_name[name]
            let node = declared.node
            if declared.is_enum and node is not null { out[name] = node }
        }
        for name in self.qualified_enums.keys() { out[name] = self.qualified_enums[name] }
        return out
    }

    #: Record that `symbol` is bound to a declaration in another module.
    pub fn set_imported_decl(self, symbol: Symbol?, decl: Node?) -> void {
        if symbol is null or decl is null { return }
        self.imported_decls[id(symbol)] = decl
    }

    #: The declaration another module holds for `symbol`, or null.
    pub fn imported_decl(self, symbol: Symbol?) -> Node? {
        if symbol is null { return null }
        return self.imported_decls.get(id(symbol), null)
    }

    #: Resolve names in `origin`'s namespace until `leave_foreign` puts it back.
    #: The scope and the bag change together: a name the foreign module can see
    #: and this file cannot is not this file's mistake to report, so the bag is
    #: swapped for a scratch one and dropped. A null origin is a no-op with a
    #: real saved state, so a caller may wrap unconditionally.
    pub fn enter_foreign(self, origin: any?) -> tuple[any?, DiagnosticBag] {
        let saved = (self.foreign_origin, self.bag)
        self.foreign_origin = origin
        if origin is not null { self.bag = DiagnosticBag() }
        return saved
    }

    #: Undo `enter_foreign`, discarding whatever the foreign scope reported.
    pub fn leave_foreign(self, saved: tuple[any?, DiagnosticBag]) -> void {
        self.foreign_origin = saved[0]
        self.bag = saved[1]
    }

    #: The module `node` was parsed from, or null for one written in this file.
    #: Every span carries the file it came from.
    pub fn origin_of_node(self, node: Node?) -> any? {
        if node is null { return null }
        let loader = self.sig_loader
        if loader is null { return null }
        return loader.for_file(node.span.file)
    }

    #: The type a written annotation resolved to, if it has been resolved. The C
    #: caches this on `AstType.resolved`; a `TypeExpr` has no such field.
    pub fn resolved_type(self, t: TypeExpr?) -> Type? {
        if t is null { return null }
        return self.resolved_types.get(id(t), null)
    }

    #: Remember what `t` resolved to.
    pub fn set_resolved_type(self, t: TypeExpr?, ty: Type?) -> void {
        if t is null or ty is null { return }
        self.resolved_types[id(t)] = ty
    }

    #: The registered declaration `node` declares.
    pub fn decl_for_node(self, node: Node?) -> TypeDecl? {
        if node is null { return null }
        return self.decls_by_node.get(id(node), null)
    }

    #: The class, trait or enum a bound name denotes, or null. Anything the
    #: resolver did not call a class answers node, which is how an imported
    #: binding is recognised.
    pub fn ident_type_decl(self, symbol: Symbol?) -> TypeDecl? {
        if symbol is null { return null }
        if is_type_symbol(symbol.kind) { return self.decl_named(symbol.name) }
        let imported = self.imported_decl(symbol)
        if imported is not null {
            if imported.kind == NodeKind.ClassDecl or
                imported.kind == NodeKind.TraitDecl or
                imported.kind == NodeKind.EnumDecl {
                return self.decl_for_node(imported)
            }
            return null
        }
        return self.decl_for_node(symbol.decl)
    }

    #: Where the type-name scope stack stands, so a declaration can unwind here.
    #: The stack holds names that denote a type only inside the declaration that
    #: introduced them, and is consulted before the registry.
    pub fn type_name_mark(self) -> int {
        return self.type_names.len()
    }

    #: Bind `name` to `ty` until the enclosing declaration ends.
    #: A null name or type is dropped.
    pub fn push_type_name(self, name: str?, ty: Type?) -> void {
        if name is null or ty is null { return }
        self.type_names.push((name, ty))
    }

    #: Drop every binding pushed since `mark`. `jaiChkTypeNameRestore`, down to
    #: its tolerance of a mark outside the stack, which it ignores.
    pub fn type_name_restore(self, mark: int) -> void {
        if mark < 0 or mark > self.type_names.len() { return }
        while self.type_names.len() > mark { let _dropped = self.type_names.pop() }
    }

    #: The type `name` denotes in the innermost scope that binds it, or null.
    #: The first half of `jaiChkLookupTypeName`, consulted before the registry.
    pub fn scoped_type_name(self, name: str?) -> Type? {
        if name is null { return null }
        var at = self.type_names.len() - 1
        while at >= 0 {
            let (bound, ty) = self.type_names[at]
            if bound == name { return ty }
            at -= 1
        }
        return null
    }

    #: Report an error, and hand it back so the caller can decorate it.
    pub fn error(self, code: str, span: Span, message: str) -> Diagnostic {
        return self.bag.error(code, span, message)
    }

    #: Report a warning, and hand it back.
    pub fn warn(self, code: str, span: Span, message: str) -> Diagnostic {
        return self.bag.warn(code, span, message)
    }

    #: Where the narrowing stack stands, so a branch can be unwound to here.
    pub fn narrow_mark(self) -> int {
        return self.narrow_symbols.len()
    }

    #: Apply `facts`, saving what each binding held so it can be restored.
    #: `invert` takes the other edge, which is how an `else` arm reuses them.
    pub fn narrow_apply(self, facts: list[NarrowFact], invert: bool) -> void {
        for fact in facts {
            let current = self.symbol_type(fact.symbol)
            if current is null { continue }
            let positive = if invert { not fact.positive } else { fact.positive }
            let next = narrow(self.universe, current, fact.by, positive)
            if next is null or next == current { continue }
            self.narrow_symbols.push(fact.symbol)
            self.narrow_saved.push(current)
            self.set_symbol_type(fact.symbol, next)
        }
    }

    #: Undo every fact applied since `mark`.
    pub fn narrow_restore(self, mark: int) -> void {
        while self.narrow_symbols.len() > mark {
            let symbol = self.narrow_symbols.pop()
            let saved = self.narrow_saved.pop()
            self.set_symbol_type(symbol, saved)
        }
    }

    #: The type a binding was declared with, before any live fact rewrote it. A
    #: fact only replaces an already-saved type, so the oldest save is the one.
    pub fn declared_type(self, symbol: Symbol?) -> Type? {
        if symbol is null { return null }
        for (position, saved) in self.narrow_symbols.enumerate() {
            if saved == symbol { return self.narrow_saved[position] }
        }
        return self.symbol_type(symbol)
    }

    #: End the fact a store to `symbol` invalidated. The save stack is left
    #: alone: `narrow_restore` still has to unwind in order.
    pub fn narrow_invalidate(self, symbol: Symbol?) -> void {
        let declared = self.declared_type(symbol)
        if declared is not null { self.set_symbol_type(symbol, declared) }
    }

    #: What `cond` proves, on the edge `negate` names. `a and b` gives both
    #: facts on the true edge and `not (a or b)` both on the false edge;
    #: anything else is a disjunction guaranteeing no single fact.
    pub fn collect_facts(self, cond: Node?, negate: bool) -> list[NarrowFact] {
        var out: list[NarrowFact] = []
        self._collect_facts(cond, negate, out)
        return out
    }

    fn _collect_facts(self, cond: Node?, negate: bool, out: list[NarrowFact]) -> void {
        if cond is null or out.len() >= MAX_FACTS { return }

        match cond.kind {
            NodeKind.Unary => {
                if cond.op() == OpKind.Not {
                    self._collect_facts(cond.child("operand"), not negate, out)
                }
            }

            NodeKind.Logical => {
                let conjunction = (cond.op() == OpKind.And) != negate
                if not conjunction { return }
                self._collect_facts(cond.child("left"), negate, out)
                self._collect_facts(cond.child("right"), negate, out)
            }

            NodeKind.Call => {
                let callee = cond.child("callee")
                if callee is null or callee.kind != NodeKind.Ident { return }
                if callee.opt_text("name") != "isinstance" { return }
                let args = cond.records("args")
                if args.len() != 2 { return }
                let symbol = self._narrow_target(arg_value(args[0]))
                let target = self._type_operand(arg_value(args[1]))
                if symbol is null or target is null { return }
                out.push(NarrowFact(symbol, target, not negate))
            }

            NodeKind.Binary => {
                self._comparison_fact(cond.op(), cond.child("left"), cond.child("right"), negate, out)
            }

            NodeKind.CompareChain => {
                let ops: list[OpKind] = cond.get("ops")
                let operands = cond.child_list("operands")
                if ops.len() != 1 or operands.len() != 2 { return }
                self._comparison_fact(ops[0], operands[0], operands[1], negate, out)
            }

            _ => { }
        }
    }

    fn _comparison_fact(
        self,
        op: OpKind,
        lhs: Node?,
        rhs: Node?,
        negate: bool,
        out: list[NarrowFact]
    ) -> void {
        if op == OpKind.Is or op == OpKind.IsNot {
            var target: Type? = null
            if _is_null_literal(rhs) {
                target = self.universe.t_null
            } else {
                target = self._type_operand(rhs)
            }
            let symbol = self._narrow_target(lhs)
            if target is null or symbol is null { return }
            out.push(NarrowFact(symbol, target, (op == OpKind.Is) != negate))
            return
        }

        if op == OpKind.Eq or op == OpKind.Ne {
            var symbol: Symbol? = null
            if _is_null_literal(rhs) {
                symbol = self._narrow_target(lhs)
            } elif _is_null_literal(lhs) {
                symbol = self._narrow_target(rhs)
            }
            if symbol is null { return }
            out.push(NarrowFact(symbol, self.universe.t_null, (op == OpKind.Eq) != negate))
        }
    }

    fn _narrow_target(self, node: Node?) -> Symbol? {
        if node is null or node.kind != NodeKind.Ident { return null }
        let symbol = self.resolution.symbol_of(node)
        if symbol is null or self.symbol_type(symbol) is null { return null }
        return symbol
    }

    fn _type_operand(self, node: Node?) -> Type? {
        if node is null or node.kind != NodeKind.Ident { return null }
        let symbol = self.resolution.symbol_of(node)
        if symbol is not null and is_type_symbol(symbol.kind) {
            let known = self.symbol_type(symbol)
            if known is not null { return known }
            return self.lookup_type_name(self, symbol.name) ?? self.universe.t_any
        }
        if symbol is not null and symbol.kind != SymbolKind.Builtin { return null }
        return self.lookup_type_name(self, node.opt_text("name"))
    }
}

pub fn is_type_symbol(kind: SymbolKind) -> bool {
    if kind == SymbolKind.Class or kind == SymbolKind.Trait { return true }
    return kind == SymbolKind.Enum
}

fn _is_null_literal(node: Node?) -> bool {
    return node is not null and node.kind == NodeKind.NullLit
}

fn _default_require_assignable(
    c: Ctx,
    node: Node?,
    source: Type?,
    target: Type?,
    code: str,
    what: str
) -> bool {
    if target is null or source is null { return true }
    if is_never(source) { return true }

    let widen = widen_target(c.universe, source, target)
    if widen is not null {
        if node is not null { c.widen_to_float(c, node, widen) }
        return true
    }

    let (accepted, needs_guard) = assignable(c.universe, source, target)
    if accepted {
        if needs_guard and node is not null { _wrap_in_cast(c, node, target, false) }
        return true
    }

    let want = render(target)
    let got = render(source)
    let narrowing = target.kind == TyKind.Int and source.kind == TyKind.Float
    let span = span_of(node)
    let reported = if narrowing { E0411_INT_FLOAT_MIX } else { code }
    let d = c.error(reported, span, f"{what}: expected `{want}`, found `{got}`")
    if narrowing {
        let subject = subject_of(node, "x")
        let fix = f"write `int({subject})` to truncate"
        d.with_help(f"float does not narrow to int, because it would lose the fraction; {fix}")
    } elif is_optional(target) and source.kind == TyKind.Null {
        d.with_help("`null` is only assignable to an optional type")
    }
    return false
}

fn _default_apply_context(c: Ctx, node: Node?, expected: Type?) -> void {
    if node is null or expected is null { return }

    if _union_wants_float(expected) {
        if _retype_int_literal(c, node) { return }
        if node.kind == NodeKind.Binary and is_arithmetic_context(node.op()) {
            c.apply_context(c, node.child("left"), expected)
            c.apply_context(c, node.child("right"), expected)
        } elif node.kind == NodeKind.Ternary {
            c.apply_context(c, node.child("thenExpr"), expected)
            c.apply_context(c, node.child("elseExpr"), expected)
        } elif node.kind == NodeKind.IfExpr {
            c.apply_context(c, node.child("thenBranch"), expected)
            c.apply_context(c, node.child("elseBranch"), expected)
        }
        return
    }

    match expected.kind {
        TyKind.List | TyKind.Set => {
            if node.kind == NodeKind.Comprehension {
                c.set_type(node, expected)
                return
            }
            let matches = node.kind == NodeKind.ListLit or node.kind == NodeKind.SetLit
            if matches and expected.arg_count() == 1 {
                for item in node.child_list("items") { c.apply_context(c, item, expected.args[0]) }
                c.set_type(node, expected)
            }
        }

        TyKind.Dict => {
            if node.kind == NodeKind.Comprehension {
                c.set_type(node, expected)
                return
            }
            if node.kind == NodeKind.DictLit and expected.arg_count() == 2 {
                for key in node.child_list("keys") { c.apply_context(c, key, expected.args[0]) }
                for held in node.child_list("values") { c.apply_context(c, held, expected.args[1]) }
                c.set_type(node, expected)
            }
        }

        TyKind.Tuple => {
            if node.kind != NodeKind.TupleLit { return }
            let items = node.child_list("items")
            if items.len() != expected.arg_count() { return }
            for (position, item) in items.enumerate() {
                c.apply_context(c, item, expected.args[position])
            }
            c.set_type(node, expected)
        }

        _ => { }
    }
}

fn _default_widen_to_float(c: Ctx, node: Node?, to: Type) -> void {
    if node is null { return }
    if _retype_int_literal(c, node) { return }
    _wrap_in_cast(c, node, to, true)
}

fn _default_resolve_ast_type(c: Ctx, written: TypeExpr?) -> Type? {
    return null
}

fn _default_lookup_type_name(c: Ctx, name: str?) -> Type? {
    let scoped = c.scoped_type_name(name)
    if scoped is not null { return scoped }
    let decl = c.decl_named(name)
    if decl is null { return null }
    return decl.ty
}

fn _default_layout_decl(c: Ctx, decl: TypeDecl?) -> void {
}

fn _default_check_pattern(c: Ctx, pattern: Node?, subject: Type) -> void {
}

fn _default_check_block(c: Ctx, node: Node?) -> void {
}

fn _default_check_stmt(c: Ctx, node: Node?) -> void {
}

fn _default_check_decl(c: Ctx, node: Node?) -> void {
}

fn _default_check_function(c: Ctx, node: Node?) -> void {
}

fn _default_function_type(c: Ctx, node: Node?) -> Type {
    let u = c.universe
    if node is null { return u.t_any }
    var params: list[Type] = []
    var flags = 0
    for parameter in node.records("params") {
        params.push(c.resolve_ast_type(c, param_type(parameter)) ?? u.t_any)
        if param_variadic(parameter) { flags = flags | 1 }
        if param_kwrest(parameter) { flags = flags | 2 }
    }
    let returns = c.resolve_ast_type(c, node.type_field("returnType"))
    return fn_of(u, params, returns ?? u.t_any, flags)
}

fn _default_match_expr(c: Ctx, node: Node?, is_statement_position: bool) -> Type {
    return c.universe.t_any
}

fn _default_is_module(c: Ctx, node: Node?) -> bool {
    return false
}

fn _default_module_member(c: Ctx, node: Node?, name: str) -> (Type, Node?) {
    return (c.universe.t_any, null)
}

pub fn is_any(t: Type?) -> bool {
    if t is null { return true }
    return t.kind == TyKind.Any or t.kind == TyKind.GenericParam
}

pub fn is_never(t: Type?) -> bool {
    return t is not null and t.kind == TyKind.Never
}

pub fn is_void(c: Ctx, t: Type?) -> bool {
    if t is null { return false }
    return t == c.universe.t_void and c.universe.t_void != c.universe.t_null
}

pub fn or_any(c: Ctx, t: Type?) -> Type {
    return t ?? c.universe.t_any
}

pub fn span_of(node: Node?) -> Span {
    if node is null { return Span.none() }
    return node.span
}

pub fn decl_type(c: Ctx, decl: TypeDecl?) -> Type {
    if decl is null { return c.universe.t_any }
    return decl.ty ?? c.universe.t_any
}

pub fn type_decl_of(t: Type?) -> TypeDecl? {
    if t is null { return null }
    if not t.is_named() { return null }
    return t.decl
}

fn _retype_int_literal(c: Ctx, node: Node?) -> bool {
    if node is null { return false }

    if node.kind == NodeKind.IntLit {
        let literal = Node.float_lit(float(node.number("intLit")))
        node.kind = literal.kind
        node.fields = literal.fields
        c.set_type(node, c.universe.t_float)
        return true
    }

    if node.kind == NodeKind.Unary {
        let op = node.op()
        if op != OpKind.Neg and op != OpKind.Pos { return false }
        if not _retype_int_literal(c, node.child("operand")) { return false }
        c.set_type(node, c.universe.t_float)
        return true
    }

    return false
}

fn _union_wants_float(t: Type?) -> bool {
    if t is null { return false }
    if t.kind == TyKind.Float { return true }
    if t.kind != TyKind.Union { return false }
    var has_float = false
    for member in t.args {
        if member.kind == TyKind.Int { return false }
        if member.kind == TyKind.Float { has_float = true }
    }
    return has_float
}

pub fn is_arithmetic_context(op: OpKind) -> bool {
    match op {
        OpKind.Add | OpKind.Sub | OpKind.Mul | OpKind.Div => { return true }
        OpKind.FloorDiv | OpKind.Mod | OpKind.Pow => { return true }
        _ => { return false }
    }
}

fn _mentions_generic_param(t: Type?) -> bool {
    if t is null { return false }
    if t.kind == TyKind.GenericParam { return true }
    for argument in t.args {
        if _mentions_generic_param(argument) { return true }
    }
    return t.kind == TyKind.Fn and _mentions_generic_param(t.ret)
}

#: The name a runtime type guard checks against.
pub fn runtime_type_name(c: Ctx?, t: Type?) -> str? {
    if t is null { return "any" }
    match t.kind {
        TyKind.Any => { return "any" }
        TyKind.Never => { return "any" }
        TyKind.GenericParam => { return "any" }
        TyKind.Alias => { return "any" }
        TyKind.Null => { return "null" }
        TyKind.Bool => { return "bool" }
        TyKind.Int => { return "int" }
        TyKind.Float => { return "float" }
        TyKind.Str => { return "str" }
        TyKind.Bytes => { return "bytes" }
        TyKind.List => { return "list" }
        TyKind.Dict => { return "dict" }
        TyKind.Set => { return "set" }
        TyKind.Tuple => { return "tuple" }
        TyKind.Range => { return "range" }
        TyKind.Fn => { return "fn" }
        TyKind.Module => { return "module" }
        TyKind.Union => { return null }
        _ => { return _binding_name(c, t) }
    }
}

fn _binding_name(c: Ctx?, t: Type) -> str {
    if c is not null {
        let bound = c.binding_name(t)
        if bound is not null { return bound }
    }
    let name = t.name
    if name is null { return "any" }
    let cut = name.rfind(".")
    if cut < 0 { return name }
    return name[cut + 1:]
}

#: A union wider than this guards as `any`: dropping members would turn the
#: check into a wrong rejection.
pub const MAX_UNION_GUARD: int = 32

fn _guard_target(c: Ctx, to: Type) -> TypeExpr {
    let name = runtime_type_name(c, to)
    if name is not null { return TypeExpr.named(name) }
    if to.arg_count() > MAX_UNION_GUARD { return TypeExpr.named("any") }

    var members: list[TypeExpr] = []
    for member in to.args {
        members.push(TypeExpr.named(runtime_type_name(c, member) ?? "any"))
    }
    return TypeExpr(SynKind.Union, null, members)
}

fn _wrap_in_cast(c: Ctx, node: Node?, to: Type?, widen: bool) -> void {
    if node is null or to is null or node.kind == NodeKind.Cast { return }
    if not widen and _mentions_generic_param(to) { return }

    let inner = Node(node.kind, span: node.span)
    inner.fields = node.fields.copy()
    c.set_type(inner, c.type_of(node))
    c.resolution.bind(inner, c.resolution.symbol_of(node))
    let scope = c.resolution.scope_of(node)
    if scope is not null { c.resolution.set_scope(inner, scope) }
    let base = c.resolution.capture_base_of(node)
    if base != -1 { c.resolution.set_capture_base(inner, base) }
    if c.resolution.is_type_args(node) { c.resolution.set_type_args(inner) }

    let cast = Node(
        NodeKind.Cast,
        {"operand": inner, "target": _guard_target(c, to), "widen": widen},
        node.span
    )
    node.kind = cast.kind
    node.fields = cast.fields
    c.set_type(node, to)
}

pub fn arg_value(record: dict[str, any]) -> Node? {
    let value: Node? = record.get("value", null)
    return value
}

pub fn param_type(record: dict[str, any]) -> TypeExpr? {
    let value: TypeExpr? = record.get("type", null)
    return value
}

pub fn param_variadic(record: dict[str, any]) -> bool {
    let value: bool = record.get("isVariadic", false)
    return value
}

pub fn param_kwrest(record: dict[str, any]) -> bool {
    let value: bool = record.get("isKwRest", false)
    return value
}

pub fn arg_name(record: dict[str, any]) -> str? {
    let value: str? = record.get("name", null)
    return value
}

pub fn arg_spread(record: dict[str, any]) -> bool {
    let value: bool = record.get("isSpread", false)
    return value
}

pub fn arg_span(record: dict[str, any]) -> Span {
    let value: Span = record.get("span", Span.none())
    return value
}

pub fn param_name(record: dict[str, any]) -> str? {
    let value: str? = record.get("name", null)
    return value
}

pub fn param_default(record: dict[str, any]) -> Node? {
    let value: Node? = record.get("defaultValue", null)
    return value
}

pub fn clause_pattern(record: dict[str, any]) -> Node? {
    let value: Node? = record.get("pattern", null)
    return value
}

pub fn clause_iterable(record: dict[str, any]) -> Node? {
    let value: Node? = record.get("iterable", null)
    return value
}

pub fn clause_conditions(record: dict[str, any]) -> list[Node] {
    let value: list[Node] = record.get("conditions", [])
    return value
}

#: The subject of a help that shows the fix: a bare name quoted back verbatim,
#: and `fallback` for anything larger.
pub fn subject_of(node: Node?, fallback: str) -> str {
    if node is null or node.kind != NodeKind.Ident { return fallback }
    return node.opt_text("name") ?? fallback
}
