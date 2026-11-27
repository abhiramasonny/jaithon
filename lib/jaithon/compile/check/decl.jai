#: Declarations: class, trait and enum layout, conformance, and bodies.
from jaithon.ast import DeclKind, Node, NodeKind, TypeKind
from jaithon.ast import always_diverges, preorder
from jaithon.compile.check.ctx import Ctx, or_any, decl_type, is_any, is_never, is_void
from jaithon.compile.check.expr import E0400_TYPE_MISMATCH, find_init_decl, self_skip_of, value
from jaithon.compile.check.fold import const_eval, const_replace
from jaithon.compile.check.kinds import TyKind
from jaithon.compile.check.predicate import is_optional
from jaithon.compile.check.render import render
from jaithon.compile.check.ty import Type, TypeDecl
from jaithon.compile.check.universe import Universe, dict_of, list_of, named
from jaithon.compile.symbol import Symbol
from jaithon.compile.check.decl.layout import E0700_UNKNOWN_CLASS, E0703_MISSING_SELF
from jaithon.compile.check.decl.layout import E0704_INCOMPATIBLE_OVERRIDE
from jaithon.compile.check.decl.layout import E0705_TRAIT_NOT_IMPLEMENTED
from jaithon.compile.check.decl.layout import E0706_CYCLIC_INHERITANCE, E0707_STATIC_WITH_SELF
from jaithon.compile.check.decl.layout import E0709_DUPLICATE_MEMBER, SELF_NAME
from jaithon.compile.check.decl.layout import _record_default, _record_flag, _record_name
from jaithon.compile.check.decl.layout import _record_params, _record_span, _record_type
from jaithon.compile.check.decl.layout import declared_return_type, function_type
from jaithon.compile.check.decl.layout import is_init_method, layout_decl, push_generics
from jaithon.compile.check.decl.layout import push_self, register_decl, signature_of

export { E0700_UNKNOWN_CLASS, E0703_MISSING_SELF, E0704_INCOMPATIBLE_OVERRIDE }
export { E0705_TRAIT_NOT_IMPLEMENTED, E0706_CYCLIC_INHERITANCE, E0707_STATIC_WITH_SELF }
export { E0709_DUPLICATE_MEMBER, SELF_NAME, declared_return_type, function_type }
export { is_init_method, layout_decl, push_generics, push_self, register_decl, signature_of }

#: The initialiser of a `const` is not a constant expression.
pub const E0303_NON_CONSTANT_CONST: str = "E0303"

#: A `const` was declared with no initialiser.
pub const E0304_MISSING_INITIALIZER: str = "E0304"

#: An expression-bodied function produces something its annotation refuses.
pub const E0408_RETURN_TYPE_MISMATCH: str = "E0408"

#: An annotated function can fall off its end without returning.
pub const E0601_MISSING_RETURN: str = "E0601"

#: A `super(...)` that is not the first statement of `init`.
pub const E0708_SUPER_INIT_NOT_FIRST: str = "E0708"

# The type a parameter's binding has inside the body, which is not the type in
# the signature for `...xs` and `**opts`.
fn _parameter_binding_type(c: Ctx, record: dict[str, any]) -> Type {
    let declared = or_any(c, c.resolve_ast_type(c, _record_type(record)))
    if _record_flag(record, "isVariadic") { return list_of(c.universe, declared) }
    if _record_flag(record, "isKwRest") { return dict_of(c.universe, c.universe.t_str, declared) }
    return declared
}

#: Check the body of `fn_node`, and its parameters' defaults.
pub fn check_body(c: Ctx, fn_node: Node?, owner: TypeDecl?, is_method: bool) -> void {
    if fn_node is null { return }
    let u = c.universe

    let name_mark = c.type_name_mark()
    push_generics(c, fn_node.records("generics"))

    let narrow_mark = c.narrow_mark()
    let saved_return = c.current_return_type
    let saved_class = c.current_class
    if owner is not null { c.current_class = owner }

    let skip = if is_method { self_skip_of(fn_node) } else { 0 }
    for (index, record) in fn_node.records("params").enumerate() {
        var bound = u.t_any
        if index < skip {
            bound = decl_type(c, owner)
        } else {
            bound = _parameter_binding_type(c, record)
            if c.strict and _record_type(record) is null and not _record_flag(record, "isKwRest") {
                let shown = _record_name(record) ?? "?"
                let diag = c.error(
                    E0400_TYPE_MISMATCH,
                    _record_span(record),
                    f"parameter `{shown}` has no type annotation"
                )
                diag.with_help("--strict requires every parameter to be annotated")
            }
        }
        c.set_symbol_type(c.resolution.symbol_of(record), bound)

        let default_value = _record_default(record)
        if default_value is null { continue }
        c.apply_context(c, default_value, bound)
        let got = value(c, default_value)
        let _ok = c.require_assignable(
            c,
            default_value,
            got,
            bound,
            E0400_TYPE_MISMATCH,
            "mismatched type for a default value"
        )
    }

    var ret = declared_return_type(c, fn_node, is_method)
    c.current_return_type = ret

    let written = fn_node.type_field("returnType")
    let annotated = written is not null and written.kind != TypeKind.Infer
    let body = fn_node.child("body")
    if body is not null {
        if body.kind == NodeKind.Block {
            c.check_block(c, body)
        } else {
            if not is_any(ret) { c.apply_context(c, body, ret) }
            let got = value(c, body)
            if annotated {
                let _ok = c.require_assignable(
                    c,
                    body,
                    got,
                    ret,
                    E0408_RETURN_TYPE_MISMATCH,
                    "mismatched return type"
                )
            } else {
                ret = got
            }
        }
    }

    _check_falls_off_end(c, fn_node, body, ret, annotated)

    c.current_return_type = saved_return
    c.current_class = saved_class
    c.narrow_restore(narrow_mark)
    c.type_name_restore(name_mark)
}

fn _check_falls_off_end(c: Ctx, fn_node: Node, body: Node?, ret: Type?, annotated: bool) -> void {
    if body is null or body.kind != NodeKind.Block { return }
    if fn_node.flag("isGenerator") or not annotated { return }
    if is_void(c, ret) or is_any(ret) or is_never(ret) { return }
    if ret is null or ret.kind == TyKind.Null or is_optional(ret) { return }
    if always_diverges(body) { return }

    let written = fn_node.type_field("returnType")
    if written is null { return }

    let want = render(ret)
    let shown = fn_node.opt_text("name") ?? "this function"
    let diag = c.error(
        E0601_MISSING_RETURN,
        fn_node.span,
        f"`{shown}` must return `{want}` on every path"
    )
    diag.label(written.span, f"declared to return `{want}`")
    diag.with_help("add a `return` at the end, or make the last branch an `else`")
}

#: `check_body` with no owner and no receiver — the shape `Ctx.check_function`
#: takes, and how a lambda reaches it.
pub fn check_function(c: Ctx, fn_node: Node?) -> void {
    check_body(c, fn_node, null, false)
}

fn _check_super_init_position(c: Ctx, d: TypeDecl, init: Node) -> void {
    let parent = d.superclass
    if parent is null { return }
    let (parent_init, _owner) = find_init_decl(parent)
    if parent_init is null { return }

    let body = init.child("body")
    if body is null or body.kind != NodeKind.Block { return }

    var first_super: Node? = null
    for candidate in preorder(body) {
        if candidate.kind != NodeKind.Call { continue }
        let callee = candidate.child("callee")
        if callee is null or callee.kind != NodeKind.Super { continue }
        first_super = candidate
        break
    }
    if first_super is null { return }

    let stmts = body.child_list("stmts")
    if stmts.len() > 0 and stmts[0].kind == NodeKind.ExprStmt {
        let held = stmts[0].child("expr")
        if held is not null and id(held) == id(first_super) { return }
    }

    let diag = c.error(
        E0708_SUPER_INIT_NOT_FIRST,
        first_super.span,
        "`super(...)` must be the first statement of `init`"
    )
    diag.label(parent.span, f"`{parent.name}` declares an `init`")
    diag.with_help("move the call to the top of `init`")
}

fn _check_class_body(c: Ctx, node: Node) -> void {
    let d = c.decl_for_node(node)
    if d is null { return }
    c.layout_decl(c, d)

    let mark = c.type_name_mark()
    push_generics(c, node.records("generics"))
    push_self(c, decl_type(c, d))
    let saved_class = c.current_class
    c.current_class = d

    for record in node.records("fields") {
        let default_value = _record_default(record)
        if default_value is null { continue }
        let want = c.resolve_ast_type(c, _record_type(record))
        c.apply_context(c, default_value, want)
        let got = value(c, default_value)
        let _ok = c.require_assignable(
            c,
            default_value,
            got,
            want,
            E0400_TYPE_MISMATCH,
            "mismatched type for a field default"
        )
    }

    for method in node.child_list("methods") {
        check_body(c, method, d, true)
        if is_init_method(method) { _check_super_init_position(c, d, method) }
    }
    for getter in node.child_list("getters") { check_body(c, getter, d, true) }
    for setter in node.child_list("setters") { check_body(c, setter, d, true) }

    c.current_class = saved_class
    c.type_name_restore(mark)
}

fn _check_trait_body(c: Ctx, node: Node) -> void {
    let d = c.decl_for_node(node)
    if d is null { return }
    c.layout_decl(c, d)

    let mark = c.type_name_mark()
    push_generics(c, node.records("generics"))
    push_self(c, null)
    let saved_class = c.current_class
    c.current_class = d

    for method in node.child_list("methods") {
        if method.child("body") is null { continue }
        check_body(c, method, d, true)
    }

    c.current_class = saved_class
    c.type_name_restore(mark)
}

fn _check_enum_body(c: Ctx, node: Node) -> void {
    let d = c.decl_for_node(node)
    if d is null { return }
    c.layout_decl(c, d)

    let mark = c.type_name_mark()
    push_generics(c, node.records("generics"))
    push_self(c, decl_type(c, d))
    let saved_class = c.current_class
    c.current_class = d

    for record in node.records("variants") {
        for parameter in _record_params(record) {
            let default_value = _record_default(parameter)
            if default_value is null { continue }
            let _got = value(c, default_value)
        }
    }
    for method in node.child_list("methods") { check_body(c, method, d, true) }

    c.current_class = saved_class
    c.type_name_restore(mark)
}

#: Check one declaration: a function, a class, a trait, an enum, a type alias or
#: an import.
pub fn check_decl(c: Ctx, node: Node?) -> void {
    if node is null { return }
    match node.kind {
        NodeKind.FnDecl => {
            let symbol = c.resolution.symbol_of(node)
            if symbol is not null and c.symbol_type(symbol) is null {
                c.set_symbol_type(symbol, signature_of(c, node, false))
            }
            if c.type_of(node) is null {
                var known: Type? = null
                if symbol is not null { known = c.symbol_type(symbol) }
                c.set_type(node, known ?? signature_of(c, node, false))
            }
            check_body(c, node, null, false)
        }

        NodeKind.ClassDecl => { _check_class_body(c, node) }
        NodeKind.TraitDecl => { _check_trait_body(c, node) }
        NodeKind.EnumDecl => { _check_enum_body(c, node) }

        NodeKind.TypeDecl => {
            let symbol = c.resolution.symbol_of(node)
            if symbol is not null and c.symbol_type(symbol) is null {
                c.set_symbol_type(symbol, c.resolve_ast_type(c, node.type_field("aliased")))
            }
        }

        NodeKind.Import => {
            let symbol = c.resolution.symbol_of(node)
            if symbol is not null and c.symbol_type(symbol) is null {
                c.set_symbol_type(symbol, named(c.universe, TyKind.Module, node.opt_text("path")))
            }
        }

        _ => { }
    }
}

fn _widen_inferred(u: Universe, kind: DeclKind, t: Type?) -> Type {
    if t is null { return u.t_any }
    if kind == DeclKind.Var and (t.kind == TyKind.Null or t.kind == TyKind.Never) { return u.t_any }
    if t.kind == TyKind.Never { return u.t_any }
    return t
}

fn _decl_symbol(c: Ctx, node: Node) -> Symbol? {
    let own = c.resolution.symbol_of(node)
    if own is not null { return own }
    let pattern = node.child("pattern")
    if pattern is null or pattern.kind != NodeKind.PatBind { return null }
    return c.resolution.symbol_of(pattern)
}

fn _fold_const_decl(c: Ctx, node: Node, symbol: Symbol?) -> void {
    let init = node.child("init")
    if init is null {
        c.error(E0304_MISSING_INITIALIZER, node.span, "a `const` declaration needs an initialiser")
        return
    }

    let before = c.bag.error_count
    let folded = const_eval(init, c.bag, c.consts)
    if folded.is_none() {
        if c.bag.error_count == before {
            let diag = c.error(
                E0303_NON_CONSTANT_CONST,
                init.span,
                "the initialiser of a `const` must be a constant expression"
            )
            diag.with_help("use `let` if the value is only known at run time")
        }
        return
    }

    let literal = Node(NodeKind.NullLit, null, init.span)
    let _kept = const_replace(c.universe, literal, folded)
    let _inlined = const_replace(c.universe, init, folded)
    if symbol is not null { c.consts[symbol.name] = literal }
}

#: Check a `let`, `var` or `const` and give its binding a type.
pub fn check_var_decl(c: Ctx, node: Node?) -> void {
    if node is null { return }
    let u = c.universe

    let annotation = node.type_field("declaredType")
    var declared: Type? = null
    if annotation is not null and annotation.kind != TypeKind.Infer {
        declared = c.resolve_ast_type(c, annotation)
    }

    let kind: DeclKind = node.get("varDeclKind")
    let init = node.child("init")
    var bound = declared

    if init is not null {
        if declared is not null { c.apply_context(c, init, declared) }
        let got = value(c, init)
        if declared is not null {
            let _ok = c.require_assignable(
                c,
                init,
                got,
                declared,
                E0400_TYPE_MISMATCH,
                "mismatched types in this binding"
            )
        } else {
            bound = _widen_inferred(u, kind, got)
        }
    }

    let resolved = bound ?? u.t_any
    c.set_type(node, resolved)

    let symbol = _decl_symbol(c, node)
    c.set_symbol_type(symbol, resolved)
    let pattern = node.child("pattern")
    if pattern is not null { c.check_pattern(c, pattern, resolved) }

    if kind == DeclKind.Const { _fold_const_decl(c, node, symbol) }
}

#: Install this file's four callbacks over `Ctx`'s defaults.
pub fn install(c: Ctx) -> void {
    c.layout_decl = layout_decl
    c.check_decl = check_decl
    c.check_function = check_function
    c.function_type = function_type
}
