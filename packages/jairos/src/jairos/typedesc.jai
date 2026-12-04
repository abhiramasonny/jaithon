#: Type descriptions and ROS 2 Jazzy RIHS01 type hashes (REP-2011).
#:
#: A description is the list of fields of one type plus the descriptions of every type it refers to,
#: sorted by name. The hash is SHA-256 over the description in the canonical JSON that
#: rosidl_generator_type_description writes (default values left out, separators `, ` and `: `),
#: spelled `RIHS01_` followed by 64 hex digits.
#:
#: ```
#: from jairos.msg.geometry_msgs import Twist
#: from jairos.typedesc import type_hash
#: type_hash("geometry_msgs/msg/Twist")   # "RIHS01_9c45bf16..."
#: ```
from .registry import lookup

#: `FieldType.type_id` for a nested message.
pub let FIELD_NESTED = 1
#: Added to a base type id for a fixed array.
pub let ARRAY_OFFSET = 48
#: Added to a base type id for a bounded sequence.
pub let BOUNDED_OFFSET = 96
#: Added to a base type id for an unbounded sequence.
pub let UNBOUNDED_OFFSET = 144

#: One field of a described type.
pub class DescField {
    pub let name: str
    pub let type_id: int
    pub let capacity: int
    pub let string_capacity: int
    pub let nested: str
    pub let default_value: str

    fn init(
        self,
        name: str,
        type_id: int,
        capacity: int = 0,
        string_capacity: int = 0,
        nested: str = "",
        default_value: str = ""
    ) {
        self.name = name
        self.type_id = type_id
        self.capacity = capacity
        self.string_capacity = string_capacity
        self.nested = nested
        self.default_value = default_value
    }

    #: `name:type_id:capacity:string_capacity:nested`, the form generated classes carry in `FIELDS`.
    pub fn encode(self) -> str {
        return f"{self.name}:{self.type_id}:{self.capacity}:{self.string_capacity}:{self.nested}"
    }

    #: Read the form `encode` writes.
    pub static fn decode(text: str) -> DescField {
        let p = text.split(":")
        return DescField(p[0], p[1].to_int() ?? 0, p[2].to_int() ?? 0, p[3].to_int() ?? 0, p[4])
    }
}

#: The fields of one type, without what it refers to.
pub class DescType {
    pub let name: str
    pub let fields: list[DescField]

    fn init(self, name: str, fields: list[DescField]) {
        self.name = name
        self.fields = fields
    }

    #: The field list in the one-line form generated classes carry.
    pub fn encode_fields(self) -> str {
        return ";".join(self.fields.map(|f| f.encode()))
    }
}

#: A type together with every type it refers to, sorted by name.
pub class FullDescription {
    pub let top: DescType
    pub let referenced: list[DescType]

    fn init(self, top: DescType, referenced: list[DescType]) {
        self.top = top
        self.referenced = referenced
    }

    #: The canonical JSON the hash is taken over.
    pub fn hash_json(self) -> str {
        return "{\"type_description\": " +
            _type_json(self.top) +
            ", \"referenced_type_descriptions\": [" +
            ", ".join(self.referenced.map(|t| _type_json(t))) +
            "]}"
    }

    #: The `RIHS01_...` hash.
    pub fn hash(self) -> str {
        return "RIHS01_" + __prim__.bytes_sha256(self.hash_json()).hex()
    }
}

fn _field_json(f: DescField) -> str {
    return "{\"name\": \"" +
        f.name +
        "\", \"type\": {\"type_id\": " +
        str(f.type_id) +
        ", \"capacity\": " +
        str(f.capacity) +
        ", \"string_capacity\": " +
        str(f.string_capacity) +
        ", \"nested_type_name\": \"" +
        f.nested +
        "\"}}"
}

fn _type_json(t: DescType) -> str {
    return "{\"type_name\": \"" +
        t.name +
        "\", \"fields\": [" +
        ", ".join(t.fields.map(|f| _field_json(f))) +
        "]}"
}

#: Read a `DescType` back from `name` and the `FIELDS` text of a generated class.
pub fn parse_fields(name: str, text: str) -> DescType {
    var fields: list[DescField] = []
    if not text.is_empty() {
        for part in text.split(";") { fields.push(DescField.decode(part)) }
    }
    return DescType(name, fields)
}

fn _individual(name: str) -> DescType {
    let entry = lookup(name)
    return parse_fields(name, entry.FIELDS)
}

#: The full description of the registered type `name` (`package/kind/Name`).
pub fn describe(name: str) -> FullDescription {
    let top = _individual(name)
    var seen: dict[str, DescType] = {}
    var queue: list[str] = []
    for f in top.fields {
        if not f.nested.is_empty() { queue.push(f.nested) }
    }
    while queue.len() > 0 {
        let next = queue.pop()
        if seen.has(next) { continue }
        let t = _individual(next)
        seen[next] = t
        for f in t.fields {
            if not f.nested.is_empty() { queue.push(f.nested) }
        }
    }
    var referenced: list[DescType] = []
    for key in sorted(seen.keys()) { referenced.push(seen[key]) }
    return FullDescription(top, referenced)
}

#: The RIHS01 hash of the registered type `name`.
pub fn type_hash(name: str) -> str { return describe(name).hash() }
