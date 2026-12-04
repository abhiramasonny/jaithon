from jaithon.ast import Node, NodeKind, Span, TypeExpr, TypeKind, Visibility
from jaithon.compile.check.assign import is_subtype
from jaithon.compile.check.ctx import Ctx, or_any, decl_type, is_any, type_decl_of
from jaithon.compile.check.expr import VIS_PRIVATE, VIS_PROTECTED, VIS_PUBLIC, self_skip_of
from jaithon.compile.check.kinds import FN_KWREST, FN_VARIADIC, MAX_DECL_DEPTH, TyKind
from jaithon.compile.check.nominal import find_accessor, find_field, find_member
from jaithon.compile.check.render import render
from jaithon.compile.check.substitute import substitute
from jaithon.compile.check.ty import FieldInfo, MemberInfo, Type, TypeDecl
from jaithon.compile.check.universe import fn_of, generic_param, named

#: A name in a `class` or `trait` header does not denote one.
pub const E0700_UNKNOWN_CLASS: str = "E0700"

#: An instance method that does not take `self`.
pub const E0703_MISSING_SELF: str = "E0703"

#: An override whose signature the overridden one does not admit.
pub const E0704_INCOMPATIBLE_OVERRIDE: str = "E0704"

#: A class that names a trait it does not satisfy.
pub const E0705_TRAIT_NOT_IMPLEMENTED: str = "E0705"

#: A declaration that would, directly or through a chain, inherit from itself.
pub const E0706_CYCLIC_INHERITANCE: str = "E0706"

#: A `static fn` that takes `self`.
pub const E0707_STATIC_WITH_SELF: str = "E0707"

#: One name declared twice in one class, trait or enum.
pub const E0709_DUPLICATE_MEMBER: str = "E0709"

#: The name `Self` is bound to inside a declaration, matching `jaiChkSelfName`.
pub const SELF_NAME: str = "Self"

const _NOT_FOUND: int = -1

let _VISIBILITY_ORDINAL: dict[Visibility, int] = {
    Visibility.Private: VIS_PRIVATE,
    Visibility.Protected: VIS_PROTECTED,
    Visibility.Public: VIS_PUBLIC,
}

pub fn _record_span(record: dict[str, any]) -> Span {
    let span: Span = record.get("span", Span.none())
    return span
}

pub fn _record_name(record: dict[str, any]) -> str? {
    let name: str? = record.get("name", null)
    return name
}

pub fn _record_type(record: dict[str, any]) -> TypeExpr? {
    let written: TypeExpr? = record.get("type", null)
    return written
}

pub fn _record_default(record: dict[str, any]) -> Node? {
    let default_value: Node? = record.get("defaultValue", null)
    return default_value
}

pub fn _record_flag(record: dict[str, any], name: str) -> bool {
    let flag: bool = record.get(name, false)
    return flag
}

fn _record_visibility(record: dict[str, any]) -> int {
    let written: Visibility = record.get("visibility", Visibility.Private)
    return _VISIBILITY_ORDINAL[written]
}

pub fn _record_params(record: dict[str, any]) -> list[dict[str, any]] {
    let params: list[dict[str, any]] = record.get("params", [])
    return params
}

fn _node_visibility(node: Node) -> int {
    return _VISIBILITY_ORDINAL[node.visibility()]
}

#: Bind each of `generics` as a generic parameter until the enclosing
#: declaration ends.
pub fn push_generics(c: Ctx, generics: list[dict[str, any]]) -> void {
    for record in generics {
        let name = _record_name(record)
        c.push_type_name(name, generic_param(c.universe, name))
    }
    for record in generics {
        let bound: TypeExpr? = record.get("bound", null)
        if bound is null { continue }
        let _resolved = c.resolve_ast_type(c, bound)
    }
}

#: Bind `Self` to `ty`, or leave it abstract when `ty` is null.
pub fn push_self(c: Ctx, ty: Type?) -> void {
    c.push_type_name(SELF_NAME, ty ?? generic_param(c.universe, SELF_NAME))
}

#: Give `node` a `TypeDecl` and an interned type, and register both.
pub fn register_decl(c: Ctx, node: Node?) -> TypeDecl? {
    if node is null { return null }

    var kind = TyKind.Class
    match node.kind {
        NodeKind.ClassDecl => { kind = TyKind.Class }
        NodeKind.TraitDecl => { kind = TyKind.Trait }
        NodeKind.EnumDecl => { kind = TyKind.Enum }
        _ => { return null }
    }

    let name = node.opt_text("name")
    if name is null { return null }

    let existing = c.decl_named(name)
    if existing is not null { return existing }

    let d = TypeDecl(name, node.span, node)
    d.is_trait = node.kind == NodeKind.TraitDecl
    d.is_enum = node.kind == NodeKind.EnumDecl
    d.is_abstract = node.kind == NodeKind.ClassDecl and node.flag("isAbstract")
    d.ty = named(c.universe, kind, name, d)
    c.register_decl(d)

    c.set_symbol_type(c.resolution.symbol_of(node), d.ty)
    c.set_type(node, d.ty)
    return d
}

fn _type_fits(c: Ctx, sub: Type?, super_ty: Type?) -> bool {
    if sub is null or super_ty is null { return true }
    if is_any(sub) or is_any(super_ty) { return true }
    if sub == super_ty { return true }
    return is_subtype(c.universe, sub, super_ty)
}

fn _signature_compatible(c: Ctx, sub: Type?, super_ty: Type?) -> (bool, str?) {
    if sub is null or super_ty is null { return (true, null) }
    if is_any(sub) or is_any(super_ty) { return (true, null) }

    if sub.kind != TyKind.Fn or super_ty.kind != TyKind.Fn {
        if _type_fits(c, sub, super_ty) { return (true, null) }
        return (false, "the types differ")
    }
    if sub.arg_count() != super_ty.arg_count() {
        return (false, "the parameter counts differ")
    }
    for (position, accepted) in sub.args.enumerate() {
        if not _type_fits(c, super_ty.args[position], accepted) {
            return (false, "a parameter type is not general enough")
        }
    }
    if not _type_fits(c, sub.ret, super_ty.ret) {
        return (false, "the return type is not compatible")
    }
    return (true, null)
}

fn _trait_binding_of(c: Ctx, trait_decl: TypeDecl, ref: TypeExpr) -> list[Type] {
    var values: list[Type] = []
    let node = trait_decl.node
    if node is null or node.kind != NodeKind.TraitDecl { return values }
    if ref.kind != TypeKind.Generic { return values }

    let generics = node.records("generics")
    if generics.len() <= 0 or generics.len() != ref.args.len() { return values }

    for (position, written) in ref.args.enumerate() {
        let resolved = c.resolve_ast_type(c, written)
        values.push(resolved ?? generic_param(c.universe, _record_name(generics[position])))
    }
    return values
}

fn _binding_map(trait_decl: TypeDecl, binding: list[Type]) -> dict[str, Type] {
    var out: dict[str, Type] = {}
    let node = trait_decl.node
    if node is null or binding.len() == 0 { return out }
    for (position, record) in node.records("generics").enumerate() {
        let name = _record_name(record)
        if name is null or position >= binding.len() { continue }
        out[name] = binding[position]
    }
    return out
}

fn _apply_trait_binding(
    c: Ctx,
    owner: TypeDecl,
    trait_decl: TypeDecl,
    binding: list[Type],
    t: Type?
) -> Type? {
    var out = t
    if not owner.is_trait {
        let self_ty = owner.ty
        if self_ty is not null {
            out = substitute(c.universe, out, {SELF_NAME: self_ty})
        }
    }
    let bindings = _binding_map(trait_decl, binding)
    if bindings.len() == 0 { return out }
    return substitute(c.universe, out, bindings)
}

fn _render_trait_ref(trait_decl: TypeDecl, binding: list[Type]) -> str {
    if binding.len() == 0 { return trait_decl.name }
    let args = ", ".join([render(argument) for argument in binding])
    return f"{trait_decl.name}[{args}]"
}

fn _render_required_method(name: str, trait_fn: Node?, required: Type?) -> str {
    var params: list[dict[str, any]] = []
    var skip = 0
    var is_static = false
    if trait_fn is not null and trait_fn.kind == NodeKind.FnDecl {
        params = trait_fn.records("params")
        skip = self_skip_of(trait_fn)
        is_static = trait_fn.flag("isStatic")
    }

    var out: list[str] = []
    if is_static { out.push("static ") }
    out.push(f"fn {name}(")

    var wrote = false
    if skip > 0 {
        out.push("self")
        wrote = true
    }

    var arg_count = 0
    if required is not null and required.kind == TyKind.Fn { arg_count = required.arg_count() }
    for position in 0..arg_count {
        var shown: str? = null
        if skip + position < params.len() { shown = _record_name(params[skip + position]) }
        let ty = render(required.args[position])
        if wrote { out.push(", ") }
        out.push(f"{shown ?? "arg"}: {ty}")
        wrote = true
    }

    var returns: Type? = null
    if required is not null { returns = required.ret }
    out.push(f") -> {render(returns)}")
    return "".join(out)
}

fn _own_index(d: TypeDecl, name: str, want_setter: bool, fallback: bool) -> int {
    for (index, member) in d.members.enumerate() {
        if member.name == name and member.is_setter == want_setter { return index }
    }
    if not fallback { return _NOT_FOUND }
    for (index, member) in d.members.enumerate() {
        if member.name == name { return index }
    }
    return _NOT_FOUND
}

fn _inherited_pick(decl: TypeDecl?, name: str, want_setter: bool, fallback: bool) -> MemberInfo? {
    if decl is null { return null }
    let accessor = find_accessor(decl, name, want_setter)
    if accessor is not null { return accessor }
    if not fallback { return null }
    return find_member(decl, name)
}

fn _provided_member(c: Ctx, d: TypeDecl, name: str, want_setter: bool) -> MemberInfo? {
    let own = _own_index(d, name, want_setter, true)
    if own != _NOT_FOUND { return d.members[own] }

    let inherited = _inherited_pick(d.superclass, name, want_setter, true)
    if inherited is not null { return inherited }

    for (index, trait_decl) in d.traits.enumerate() {
        let found = _inherited_pick(trait_decl, name, want_setter, true)
        if found is null { continue }
        var binding: list[Type] = []
        if index < d.trait_bindings.len() { binding = d.trait_bindings[index] }
        let bound = _apply_trait_binding(c, d, trait_decl, binding, found.ty)
        if bound == found.ty { return found }
        return MemberInfo(
            found.name,
            ty: bound,
            visibility: found.visibility,
            is_static: found.is_static,
            is_getter: found.is_getter,
            is_setter: found.is_setter,
            is_abstract: found.is_abstract,
            node: found.node
        )
    }
    return null
}

fn _next_slot(parent: TypeDecl?) -> int {
    var next = 0
    var at = parent
    var depth = 0
    while at is not null and depth < MAX_DECL_DEPTH {
        for field in at.fields {
            if not field.is_static and field.slot >= next { next = field.slot + 1 }
        }
        at = at.superclass
        depth += 1
    }
    return next
}

fn _add_field(c: Ctx, d: TypeDecl, record: dict[str, any], next_slot: int) -> int {
    let name = _record_name(record)
    if name is null { return next_slot }

    if find_field(d, name) is not null {
        let diag = c.error(
            E0709_DUPLICATE_MEMBER,
            _record_span(record),
            f"`{name}` is already declared in `{d.name}`"
        )
        diag.label(d.span, "in this declaration")
        return next_slot
    }

    let hidden = find_member(d.superclass, name)
    if hidden is not null {
        let parent = d.superclass
        let parent_name = if parent is null { "its base class" } else { parent.name }
        let diag = c.error(
            E0709_DUPLICATE_MEMBER,
            _record_span(record),
            f"field `{name}` of `{d.name}` would hide the method `{name}` of `{parent_name}`"
        )
        diag.label(d.span, "in this declaration")
        return next_slot
    }

    let is_static = _record_flag(record, "isStatic")
    var slot = -1
    var out = next_slot
    if not is_static {
        slot = out
        out += 1
    }

    d.fields.push(
        FieldInfo(
            name,
            ty: or_any(c, c.resolve_ast_type(c, _record_type(record))),
            slot: slot,
            visibility: _record_visibility(record),
            is_static: is_static,
            is_let: _record_flag(record, "isLet"),
            has_default: _record_default(record) is not null
        )
    )
    return out
}

fn _member_type_of(c: Ctx, fn_node: Node, is_getter: bool, is_setter: bool) -> Type? {
    if is_getter { return declared_return_type(c, fn_node, true) }
    if is_setter {
        let params = fn_node.records("params")
        if params.len() > 0 {
            let written = _record_type(params[0])
            if written is not null { return c.resolve_ast_type(c, written) }
        }
        return c.universe.t_any
    }
    return signature_of(c, fn_node, true)
}

fn _install_member(
    c: Ctx,
    d: TypeDecl,
    fn_node: Node,
    is_getter: bool,
    is_setter: bool,
    own_from: int
) -> void {
    let name = fn_node.opt_text("name")
    if name is null { return }

    let ty = _member_type_of(c, fn_node, is_getter, is_setter)
    let is_static = fn_node.flag("isStatic")

    let symbol = c.resolution.symbol_of(fn_node)
    if symbol is not null and c.symbol_type(symbol) is null {
        var bound = ty
        if not is_getter and not is_setter { bound = signature_of(c, fn_node, true) }
        c.set_symbol_type(symbol, bound)
    }
    c.set_type(fn_node, ty)

    if not is_getter and not is_setter {
        if not is_static and self_skip_of(fn_node) == 0 {
            c.error(
                E0703_MISSING_SELF,
                fn_node.span,
                f"instance method `{name}` must take `self` as its first parameter"
            )
        }
        let params = fn_node.records("params")
        if is_static and params.len() > 0 and _record_name(params[0]) == "self" {
            c.error(
                E0707_STATIC_WITH_SELF,
                fn_node.span,
                f"`static fn {name}` must not take `self`"
            )
        }
    }

    let existing = _own_index(d, name, is_setter, not is_setter)
    if existing >= own_from {
        let diag = c.error(
            E0709_DUPLICATE_MEMBER,
            fn_node.span,
            f"`{name}` is already declared in `{d.name}`"
        )
        diag.label(d.span, "in this declaration")
        return
    }
    if existing == _NOT_FOUND and find_field(d, name) is not null {
        c.error(
            E0709_DUPLICATE_MEMBER,
            fn_node.span,
            f"`{name}` is already declared as a field of `{d.name}`"
        )
        return
    }

    if existing == _NOT_FOUND and not is_init_method(fn_node) {
        let overridden = _inherited_pick(d.superclass, name, is_setter, not is_setter)
        if overridden is not null {
            let (ok, why) = _signature_compatible(c, ty, overridden.ty)
            if not ok {
                let sub = render(ty)
                let base = render(overridden.ty)
                let diag = c.error(
                    E0704_INCOMPATIBLE_OVERRIDE,
                    fn_node.span,
                    f"`{name}` overrides an incompatible signature: {why ?? ""}"
                )
                diag.with_note(f"overriding `{base}` with `{sub}`")
                let at = overridden.node
                if at is not null { diag.label(at.span, "the overridden declaration") }
                diag.with_help("parameters may only widen and the return type may only narrow")
            }
        }
    }

    var vis = VIS_PUBLIC
    if not d.is_trait { vis = _node_visibility(fn_node) }

    let info = MemberInfo(
        name,
        ty: or_any(c, ty),
        visibility: vis,
        is_static: is_static,
        is_getter: is_getter,
        is_setter: is_setter,
        is_abstract: fn_node.child("body") is null,
        node: fn_node
    )
    if existing == _NOT_FOUND { d.members.push(info) } else { d.members[existing] = info }
}

fn _verify_traits(c: Ctx, d: TypeDecl) -> void {
    if d.is_abstract or d.is_trait { return }

    for (index, trait_decl) in d.traits.enumerate() {
        var binding: list[Type] = []
        if index < d.trait_bindings.len() { binding = d.trait_bindings[index] }

        for requirement in trait_decl.members {
            if not requirement.is_abstract { continue }
            let name = requirement.name
            let required = _apply_trait_binding(c, d, trait_decl, binding, requirement.ty)
            let provided = _provided_member(c, d, name, requirement.is_setter)

            if provided is null or provided.is_abstract {
                let diag = c.error(
                    E0705_TRAIT_NOT_IMPLEMENTED,
                    d.span,
                    f"`{d.name}` does not implement `{name}` required by trait `{trait_decl.name}`"
                )
                let at = requirement.node
                if at is not null { diag.label(at.span, "required here") }
                let signature = _render_required_method(name, requirement.node, required)
                diag.with_help(f"add `{signature}` to `{d.name}`")
                continue
            }

            let (ok, why) = _signature_compatible(c, provided.ty, required)
            if ok { continue }

            let got = render(provided.ty)
            let want = render(required)
            var span = d.span
            let at = provided.node
            if at is not null { span = at.span }
            let diag = c.error(
                E0705_TRAIT_NOT_IMPLEMENTED,
                span,
                f"`{d.name}` implements `{name}` as `{got}`, but trait " +
                    f"`{trait_decl.name}` requires `{want}`: {why ?? ""}"
            )
            let declared_at = requirement.node
            if declared_at is not null { diag.label(declared_at.span, "required here") }

            if required == requirement.ty { continue }
            let declared = render(requirement.ty)
            if binding.len() == 0 {
                diag.with_note(
                    f"`{name}` is declared `{declared}` in `{trait_decl.name}`, " +
                        f"where `Self` is `{d.name}`"
                )
            } else {
                let written = _render_trait_ref(trait_decl, binding)
                diag.with_note(
                    f"`{name}` is declared `{declared}` in `{trait_decl.name}`, which " +
                        f"`{d.name}` implements as `{written}`"
                )
            }
        }
    }
}

fn _resolve_decl_reference(
    c: Ctx,
    ref: TypeExpr,
    want_trait: bool,
    self_decl: TypeDecl
) -> (TypeDecl?, str?) {
    let word = if want_trait { "trait" } else { "class" }
    let t = c.resolve_ast_type(c, ref)
    let target = type_decl_of(t)

    if target is null {
        var opaque = false
        if t is not null {
            opaque = if want_trait { t.kind == TyKind.Trait } else { t.kind == TyKind.Class }
        }
        if opaque and t is not null { return (null, t.name) }
        if not is_any(t) {
            c.error(E0700_UNKNOWN_CLASS, ref.span, f"`{ref.name ?? "this type"}` is not a {word}")
        }
        return (null, null)
    }

    if want_trait != target.is_trait or not want_trait and target.is_enum {
        c.error(E0700_UNKNOWN_CLASS, ref.span, f"`{target.name}` is not a {word}")
        return (null, null)
    }

    if target == self_decl or c.layout_status.get(id(target), 0) == 1 {
        let diag = c.error(
            E0706_CYCLIC_INHERITANCE,
            ref.span,
            f"`{target.name}` would inherit from itself"
        )
        diag.label(target.span, "the cycle passes through here")
        return (null, null)
    }

    c.layout_decl(c, target)
    return (target, null)
}

fn _layout_class(c: Ctx, d: TypeDecl, node: Node) -> void {
    let mark = c.type_name_mark()
    push_generics(c, node.records("generics"))
    push_self(c, d.ty)

    var parent: TypeDecl? = null
    var opaque_parent: str? = null
    let written_super = node.type_field("superclass")
    if written_super is not null {
        let (found, opaque) = _resolve_decl_reference(c, written_super, false, d)
        parent = found
        opaque_parent = opaque
        if parent is null and opaque_parent is null { opaque_parent = written_super.name }
    }
    d.superclass = parent
    d.opaque_super = opaque_parent

    for ref in node.type_list("traits") {
        let (trait_decl, named_opaque) = _resolve_decl_reference(c, ref, true, d)
        var opaque = named_opaque
        if trait_decl is null and opaque is null { opaque = ref.name }
        if opaque is not null { d.opaque_traits.push(opaque) }
        if trait_decl is null { continue }
        d.trait_bindings.push(_trait_binding_of(c, trait_decl, ref))
        d.traits.push(trait_decl)
    }

    var next_slot = _next_slot(parent)
    for record in node.records("fields") { next_slot = _add_field(c, d, record, next_slot) }

    for method in node.child_list("methods") { _install_member(c, d, method, false, false, 0) }
    for getter in node.child_list("getters") { _install_member(c, d, getter, true, false, 0) }
    for setter in node.child_list("setters") { _install_member(c, d, setter, false, true, 0) }

    _verify_traits(c, d)
    c.type_name_restore(mark)
}

fn _layout_trait(c: Ctx, d: TypeDecl, node: Node) -> void {
    let mark = c.type_name_mark()
    push_generics(c, node.records("generics"))
    push_self(c, null)

    for ref in node.type_list("supers") {
        let (super_decl, named_opaque) = _resolve_decl_reference(c, ref, true, d)
        var opaque = named_opaque
        if super_decl is null and opaque is null { opaque = ref.name }
        if opaque is not null { d.opaque_traits.push(opaque) }
        if super_decl is null { continue }
        d.trait_bindings.push(_trait_binding_of(c, super_decl, ref))
        d.traits.push(super_decl)
    }

    for (index, super_decl) in d.traits.enumerate() {
        var binding: list[Type] = []
        if index < d.trait_bindings.len() { binding = d.trait_bindings[index] }
        for inherited in super_decl.members {
            if _own_index(d, inherited.name, inherited.is_setter, false) != _NOT_FOUND { continue }
            d.members.push(
                MemberInfo(
                    inherited.name,
                    ty: or_any(c, _apply_trait_binding(c, d, super_decl, binding, inherited.ty)),
                    visibility: inherited.visibility,
                    is_static: inherited.is_static,
                    is_getter: inherited.is_getter,
                    is_setter: inherited.is_setter,
                    is_abstract: inherited.is_abstract,
                    node: inherited.node
                )
            )
        }
    }

    let own_from = d.members.len()
    for method in node.child_list("methods") {
        _install_member(c, d, method, false, false, own_from)
    }
    c.type_name_restore(mark)
}

fn _layout_enum(c: Ctx, d: TypeDecl, node: Node) -> void {
    let u = c.universe
    let mark = c.type_name_mark()
    push_generics(c, node.records("generics"))
    push_self(c, d.ty)

    let own = decl_type(c, d)
    for record in node.records("variants") {
        let name = _record_name(record)
        if name is null { continue }

        var ty = own
        let params = _record_params(record)
        if params.len() > 0 {
            var payload: list[Type] = []
            for parameter in params {
                payload.push(or_any(c, c.resolve_ast_type(c, _record_type(parameter))))
            }
            ty = fn_of(u, payload, own, 0)
        }

        if d.find_field(name) is not null {
            c.error(
                E0709_DUPLICATE_MEMBER,
                _record_span(record),
                f"`{name}` is already a variant of `{d.name}`"
            )
            continue
        }
        let index = d.fields.len()
        d.fields.push(FieldInfo(name, ty: ty, slot: index, visibility: VIS_PUBLIC, is_static: true))
    }
    d.variant_count = d.fields.len()

    for method in node.child_list("methods") { _install_member(c, d, method, false, false, 0) }
    c.type_name_restore(mark)
}

#: Lay `decl` out, so that its fields and members can be looked up.
pub fn layout_decl(c: Ctx, decl: TypeDecl?) -> void {
    if decl is null { return }
    let key = id(decl)
    if c.layout_status.get(key, 0) != 0 { return }
    c.layout_status[key] = 1

    let node = decl.node
    if node is not null {
        match node.kind {
            NodeKind.ClassDecl => { _layout_class(c, decl, node) }
            NodeKind.TraitDecl => { _layout_trait(c, decl, node) }
            NodeKind.EnumDecl => { _layout_enum(c, decl, node) }
            _ => { }
        }
    }
    c.layout_status[key] = 2
}

#: Whether `fn_node` is a constructor.
pub fn is_init_method(fn_node: Node?) -> bool {
    if fn_node is null or fn_node.kind != NodeKind.FnDecl { return false }
    return fn_node.opt_text("name") == "init"
}

#: The return type `fn_node` was declared with.
pub fn declared_return_type(c: Ctx, fn_node: Node?, is_method: bool) -> Type? {
    if fn_node is null { return c.universe.t_any }
    let written = fn_node.type_field("returnType")
    if written is not null and written.kind != TypeKind.Infer {
        return c.resolve_ast_type(c, written)
    }
    if is_method and is_init_method(fn_node) { return c.universe.t_void }
    return c.universe.t_any
}

#: The `Fn` type of `fn_node`, dropping the receiver when `is_method`.
pub fn signature_of(c: Ctx, fn_node: Node?, is_method: bool) -> Type {
    let u = c.universe
    if fn_node is null { return u.t_any }

    let mark = c.type_name_mark()
    push_generics(c, fn_node.records("generics"))

    let skip = if is_method { self_skip_of(fn_node) } else { 0 }
    let params = fn_node.records("params")
    var types: list[Type] = []
    var flags = 0
    var index = skip
    while index < params.len() {
        let record = params[index]
        if _record_flag(record, "isVariadic") { flags = flags | FN_VARIADIC }
        if _record_flag(record, "isKwRest") { flags = flags | FN_KWREST }
        types.push(or_any(c, c.resolve_ast_type(c, _record_type(record))))
        index += 1
    }

    let returns = declared_return_type(c, fn_node, is_method)
    c.type_name_restore(mark)
    return fn_of(u, types, returns, flags)
}

#: `signature_of` with `is_method` false: the shape `Ctx.function_type` takes.
pub fn function_type(c: Ctx, fn_node: Node?) -> Type {
    return signature_of(c, fn_node, false)
}
