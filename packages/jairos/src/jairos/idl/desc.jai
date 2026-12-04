#: Type descriptions of parsed definitions, in the shape rosidl_generator_type_description builds them.
from jairos.typedesc import DescField, DescType, FullDescription, FIELD_NESTED, ARRAY_OFFSET, BOUNDED_OFFSET, UNBOUNDED_OFFSET
from .model import IdlError, FieldType, MessageDef, ServiceDef, ActionDef, InterfaceSet
from .model import ARRAY_NONE, ARRAY_FIXED, ARRAY_BOUNDED, ARRAY_UNBOUNDED

let _BASE_IDS = {
    "int8": 2,
    "uint8": 3,
    "int16": 4,
    "uint16": 5,
    "int32": 6,
    "uint32": 7,
    "int64": 8,
    "uint64": 9,
    "float32": 10,
    "float64": 11,
    "char": 3,
    "bool": 15,
    "byte": 16,
}

#: The REP-2011 `FieldType.type_id` of `type`.
pub fn type_id(ft: FieldType) -> int {
    var id = FIELD_NESTED
    if ft.base == "string" {
        id = if ft.string_bound > 0 { 21 } else { 17 }
    } elif ft.base == "wstring" {
        id = if ft.string_bound > 0 { 22 } else { 18 }
    } elif ft.base != "" {
        id = _BASE_IDS[ft.base]
    }
    if ft.array == ARRAY_FIXED {
        id += ARRAY_OFFSET
    } elif ft.array == ARRAY_BOUNDED {
        id += BOUNDED_OFFSET
    } elif ft.array == ARRAY_UNBOUNDED {
        id += UNBOUNDED_OFFSET
    }
    return id
}

#: The description field for one message field.
pub fn desc_field(name: str, ft: FieldType) -> DescField {
    var capacity = 0
    if ft.array == ARRAY_FIXED or ft.array == ARRAY_BOUNDED { capacity = ft.size }
    return DescField(name, type_id(ft), capacity, ft.string_bound, ft.nested_name())
}

#: The description of one message structure. A structure with no members gets the
#: `structure_needs_at_least_one_member` byte rosidl adds.
pub fn describe_message(message: MessageDef) -> DescType {
    var fields: list[DescField] = []
    for f in message.fields { fields.push(desc_field(f.name, f.ftype)) }
    if fields.is_empty() { fields.push(DescField("structure_needs_at_least_one_member", 3)) }
    return DescType(message.full_name(), fields)
}

fn _nested_field(name: str, type_name: str) -> DescField {
    return DescField(name, FIELD_NESTED, 0, 0, type_name)
}

#: The description of a service type: its request, response and event structures as members.
pub fn describe_service(service: ServiceDef) -> DescType {
    let base = f"{service.package}/{service.kind}/"
    return DescType(
        service.full_name(),
        [
            _nested_field("request_message", base + service.request.name),
            _nested_field("response_message", base + service.response.name),
            _nested_field("event_message", base + service.name + "_Event"),
        ]
    )
}

#: The description of an action type.
pub fn describe_action(action: ActionDef) -> DescType {
    let base = f"{action.package}/action/"
    return DescType(
        action.full_name(),
        [
            _nested_field("goal", base + action.goal.name),
            _nested_field("result", base + action.result.name),
            _nested_field("feedback", base + action.feedback.name),
            _nested_field("send_goal_service", base + action.name + "_SendGoal"),
            _nested_field("get_result_service", base + action.name + "_GetResult"),
            _nested_field("feedback_message", base + action.name + "_FeedbackMessage"),
        ]
    )
}

#: Every individual description in `set`, by full name: messages, services and actions.
pub fn individual_descriptions(set: InterfaceSet) -> dict[str, DescType] {
    var out: dict[str, DescType] = {}
    for name in set.messages.keys() { out[name] = describe_message(set.messages[name]) }
    for name in set.services.keys() { out[name] = describe_service(set.services[name]) }
    for name in set.actions.keys() { out[name] = describe_action(set.actions[name]) }
    return out
}

#: The full description of `name`: its own fields and every type reachable from them, sorted.
pub fn full_description(individual: dict[str, DescType], name: str) -> FullDescription {
    if not individual.has(name) { throw IdlError(f"unknown type {name}", "", 0) }
    let top = individual[name]
    var seen: dict[str, bool] = {}
    var queue: list[str] = []
    for f in top.fields {
        if not f.nested.is_empty() { queue.push(f.nested) }
    }
    while queue.len() > 0 {
        let next = queue.pop()
        if seen.has(next) { continue }
        if not individual.has(next) {
            throw IdlError(f"{name} refers to unknown type {next}", "", 0)
        }
        seen[next] = true
        for f in individual[next].fields {
            if not f.nested.is_empty() { queue.push(f.nested) }
        }
    }
    var referenced: list[DescType] = []
    for key in sorted(seen.keys()) { referenced.push(individual[key]) }
    return FullDescription(top, referenced)
}

#: The RIHS01 hash of every type in `set`, by full name.
pub fn hashes(set: InterfaceSet) -> dict[str, str] {
    let individual = individual_descriptions(set)
    var out: dict[str, str] = {}
    for name in sorted(individual.keys()) { out[name] = full_description(individual, name).hash() }
    return out
}
