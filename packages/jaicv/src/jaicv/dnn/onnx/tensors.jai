import std.io as io
import std.math
from ..protobuf import Field, WIRE_I32, WIRE_I64, WIRE_LEN, WIRE_VARINT, as_bytes, as_double, as_float, as_string, field_by_number, fields_by_number, packed_doubles, packed_fixed32, packed_fixed64, packed_floats, packed_varints, parse_nested
from .schema import TENSOR_DIMS
from .schema import TENSOR_DATA_TYPE, TENSOR_SEGMENT, TENSOR_FLOAT_DATA, TENSOR_INT32_DATA
from .schema import TENSOR_INT64_DATA, TENSOR_NAME, TENSOR_RAW_DATA, TENSOR_DOUBLE_DATA
from .schema import TENSOR_UINT64_DATA, TENSOR_EXTERNAL, TENSOR_LOCATION, ENTRY_KEY
from .schema import ENTRY_VALUE, VALUE_TYPE, TYPE_TENSOR, ELEM_SHAPE, SHAPE_DIM
from .schema import DIM_VALUE, DT_FLOAT, DT_UINT8, DT_INT8, DT_UINT16, DT_INT16, DT_INT32
from .schema import DT_INT64, DT_STRING, DT_BOOL, DT_FLOAT16, DT_DOUBLE, DT_UINT32, DT_UINT64
from .schema import DT_BFLOAT16, LOCATION_EXTERNAL, TWO_TO_64

#: What each data type is called when an error has to name one.
let DATA_TYPE_NAMES: dict[int, str] = {
    0: "UNDEFINED",
    DT_FLOAT: "FLOAT",
    DT_UINT8: "UINT8",
    DT_INT8: "INT8",
    DT_UINT16: "UINT16",
    DT_INT16: "INT16",
    DT_INT32: "INT32",
    DT_INT64: "INT64",
    DT_STRING: "STRING",
    DT_BOOL: "BOOL",
    DT_FLOAT16: "FLOAT16",
    DT_DOUBLE: "DOUBLE",
    DT_UINT32: "UINT32",
    DT_UINT64: "UINT64",
    14: "COMPLEX64",
    15: "COMPLEX128",
    DT_BFLOAT16: "BFLOAT16",
}

#: Bytes one element takes in `raw_data`.
#:
#: This doubles as the list of types this reader decodes: a type absent from
#: it is refused by both routes, whichever one it arrived by.
let RAW_WIDTHS: dict[int, int] = {
    DT_FLOAT: 4,
    DT_UINT8: 1,
    DT_INT8: 1,
    DT_UINT16: 2,
    DT_INT16: 2,
    DT_INT32: 4,
    DT_INT64: 8,
    DT_BOOL: 1,
    DT_FLOAT16: 2,
    DT_DOUBLE: 8,
    DT_UINT32: 4,
    DT_UINT64: 8,
    DT_BFLOAT16: 2,
}

fn data_type_name(kind: int) -> str {
    return DATA_TYPE_NAMES.get(kind, f"the data type numbered {kind}")
}

fn le_u16(data: bytes, at: int) -> int { return data[at] | data[at + 1] << 8 }

#: An IEEE-754 binary16 out of its sixteen bits.
#:
#: Assembled with `ldexp` rather than by scaling the fraction, because a biased
#: exponent of zero means the leading one is *absent*: a subnormal is the
#: fraction times `2**-24` outright, and adding the hidden bit first puts every
#: one of them out by `2**-14`.
fn f16_from_bits(bits: int) -> float {
    let exponent = bits >> 10 & 0x1F
    let fraction = bits & 0x3FF
    var value = 0.0
    if exponent == 0 {
        value = math.ldexp(float(fraction), -24)
    } elif exponent == 0x1F {
        value = if fraction == 0 { math.INF } else { math.NAN }
    } else {
        value = math.ldexp(float(fraction + 1024), exponent - 25)
    }
    return if bits >> 15 & 1 == 1 { -value } else { value }
}

#: An IEEE-754 bfloat16 out of its sixteen bits.
#:
#: A bfloat16 is a binary32 with its low sixteen bits cut off and nothing else,
#: so putting them back is the whole conversion. This is the one float in a
#: model file that `protobuf.jai`'s readers cannot decode on the way past --
#: every other arrives as a whole `fixed32` or `fixed64`.
fn bf16_from_bits(bits: int) -> float {
    let whole = bits << 16
    let exponent = whole >> 23 & 0xFF
    let fraction = whole & 0x7FFFFF
    var value = 0.0
    if exponent == 0 {
        value = math.ldexp(float(fraction), -149)
    } elif exponent == 0xFF {
        value = if fraction == 0 { math.INF } else { math.NAN }
    } else {
        value = math.ldexp(float(fraction + 0x800000), exponent - 150)
    }
    return if whole >> 31 & 1 == 1 { -value } else { value }
}

#: A `uint64` as its magnitude rather than as the negative it shares a bit
#: pattern with.
fn unsigned_64(value: int) -> float {
    return if value < 0 { float(value) + TWO_TO_64 } else { float(value) }
}

#: A `fixed32` read as the `int32` it encodes.
fn signed_32(value: int) -> int {
    return if value >= 0x80000000 { value - 0x100000000 } else { value }
}

#: Every value of a repeated varint field, whether the writer packed it or not.
#:
#: Which it did is not a matter of taste: ONNX marks `TensorProto`'s data
#: fields packed and leaves `AttributeProto`'s `ints` unpacked, so both forms
#: turn up in one file, and a merge can split either across several runs.
pub fn repeated_varints(fields: list[Field], number: int, where: str) -> list[int] {
    var out: list[int] = []
    for field in fields_by_number(fields, number) {
        if field.wire == WIRE_VARINT {
            out.push(field.varint)
        } elif field.wire == WIRE_LEN {
            for value in packed_varints(field) { out.push(value) }
        } else {
            throw ValueError(f"{where} writes field {number} as neither a varint nor a packed run")
        }
    }
    return out
}

pub fn repeated_floats(fields: list[Field], number: int, where: str) -> list[float] {
    var out: list[float] = []
    for field in fields_by_number(fields, number) {
        if field.wire == WIRE_I32 {
            out.push(as_float(field))
        } elif field.wire == WIRE_LEN {
            for value in packed_floats(field) { out.push(value) }
        } else {
            throw ValueError(f"{where} writes field {number} as neither a float nor a packed run")
        }
    }
    return out
}

fn repeated_doubles(fields: list[Field], number: int, where: str) -> list[float] {
    var out: list[float] = []
    for field in fields_by_number(fields, number) {
        if field.wire == WIRE_I64 {
            out.push(as_double(field))
        } elif field.wire == WIRE_LEN {
            for value in packed_doubles(field) { out.push(value) }
        } else {
            throw ValueError(f"{where} writes field {number} as neither a double nor a packed run")
        }
    }
    return out
}

pub fn repeated_strings(fields: list[Field], number: int) -> list[str] {
    return [as_string(field) for field in fields_by_number(fields, number)]
}

#: A singular string field, or `""` when the file left it out.
pub fn optional_string(fields: list[Field], number: int) -> str {
    let found = field_by_number(fields, number)
    if found is null { return "" }
    return as_string(found)
}

#: A singular varint field, or `fallback` when the file left it out.
pub fn optional_int(fields: list[Field], number: int, fallback: int) -> int {
    let found = field_by_number(fields, number)
    if found is null { return fallback }
    if found.wire != WIRE_VARINT {
        throw ValueError(f"field {number} should be a varint and is not")
    }
    return found.varint
}

#: An external tensor's `external_data` entries -- `location`, `offset`,
#: `length` and `checksum` -- by key.
fn external_entries(fields: list[Field]) -> dict[str, str] {
    var entries: dict[str, str] = {}
    for entry in fields_by_number(fields, TENSOR_EXTERNAL) {
        let pair = parse_nested(entry)
        entries[optional_string(pair, ENTRY_KEY)] = optional_string(pair, ENTRY_VALUE)
    }
    return entries
}

#: Where an external tensor says its bytes live, for the error that refuses it.
fn external_location(fields: list[Field]) -> str {
    let location = external_entries(fields).get("location", "")
    return if location.len() > 0 { location } else { "a file it does not name" }
}

#: Whether a file's `location` stays inside the model's own directory.
#:
#: The location is written by whoever wrote the model, so it is checked as
#: text before anything is opened: no absolute path, no drive letter, and no
#: `..` component in either separator. That is the same rule onnxruntime
#: applies, and it is what stops a downloaded model from reading any file
#: the user can.
fn location_is_contained(location: str) -> bool {
    if location.len() == 0 { return false }
    if location[0] == "/" or location[0] == "\\" { return false }
    if location.len() > 1 and location[1] == ":" { return false }
    for part in location.replace("\\", "/").split("/") {
        if part == ".." { return false }
    }
    return true
}

#: A non-negative integer out of an `external_data` entry, which protobuf
#: carries as text.
fn entry_count(text: str, key: str, where: str) -> int {
    var value = 0
    if text.len() == 0 {
        throw ValueError(f"{where} gives an empty {key} for its external data")
    }
    for index in 0..text.len() {
        let digit = text[index]
        if digit < "0" or digit > "9" {
            throw ValueError(
                f"{where} gives the {key} {text} for its external data, which is not a count"
            )
        }
        if value > MAX_EXTERNAL_BYTES {
            throw ValueError(f"{where} gives the {key} {text}, which no file this reader opens is")
        }
        value = value * 10 + int(digit)
    }
    return value
}

#: The largest sidecar offset or length that is taken at its word. An
#: offset is file-controlled, and the check keeps the arithmetic below from
#: overflowing long before it could matter.
const MAX_EXTERNAL_BYTES = 1 << 40

#: The bytes of a tensor kept outside the model, as the `raw_data` field they
#: would have been inside it -- external data is defined as exactly those
#: bytes, so everything after this is the inline route.
fn external_raw(fields: list[Field], where: str, files: ExternalFiles?) -> Field {
    let entries = external_entries(fields)
    let location = entries.get("location", "")
    if files is null {
        throw ValueError(
            f"{where} keeps its weights in {external_location(fields)}, " +
                "a file beside the model, and a model read from bytes has no beside; " +
                "read it from its path instead"
        )
    }
    if not location_is_contained(location) {
        throw ValueError(
            f"{where} keeps its weights at {location}, which is not inside the " +
                "model's own directory, so it is not read"
        )
    }
    let data = files.read(location, where)
    let offset = if "offset" in entries {
        entry_count(entries["offset"], "offset", where)
    } else {
        0
    }
    if offset > data.len() {
        throw ValueError(f"{where} starts at byte {offset} of {location}, which has {data.len()}")
    }
    let length = if "length" in entries {
        entry_count(entries["length"], "length", where)
    } else {
        data.len() - offset
    }
    if length > data.len() - offset {
        throw ValueError(
            f"{where} reads {length} bytes from byte {offset} of {location}, " +
                f"which has {data.len()}"
        )
    }
    return Field(TENSOR_RAW_DATA, WIRE_LEN, data: data.slice(offset, offset + length))
}

#: The files a model's external tensors live in, each read once however many
#: tensors share it -- a torch export puts every weight in one.
pub class ExternalFiles {
    let base: str
    var held: dict[str, bytes]

    pub fn init(self, base: str) {
        self.base = base
        self.held = {}
    }

    pub fn read(self, location: str, where: str) -> bytes {
        let kept = self.held.get(location, null)
        if kept is not null { return kept }
        let path = if self.base.len() == 0 { location } else { f"{self.base}/{location}" }
        var data = bytes([])
        try {
            data = io.read_bytes(path)
        } catch _failure: Error {
            throw ValueError(f"{where} keeps its weights in {location}, and {path} cannot be read")
        }
        self.held[location] = data
        return data
    }
}

#: One `TensorProto`, decoded but not yet uploaded.
#:
#: `scalar` says the file wrote it with no dimensions at all. It is held as
#: `[1]` like every other scalar, but the difference matters to a `Gather`
#: indexed by it, which drops its axis for a scalar and keeps it for `[1]`.
class Blob {
    pub let name: str
    pub let shape: list[int]
    pub let values: list[float]
    pub let scalar: bool

    pub fn init(self, name: str, shape: list[int], values: list[float], scalar: bool = false) {
        self.name = name
        self.shape = shape
        self.values = values
        self.scalar = scalar
    }
}

#: The dimensions of a tensor, as the executor can hold them.
#:
#: Two shapes ONNX writes and jaitensor has no room for. A rank-zero scalar
#: becomes `[1]`, which is what the executor's own documentation says a scalar
#: is. A zero-width dimension has nowhere to go at all, and is refused here
#: rather than deeper down where the message would name a tensor the file never
#: mentioned.
fn blob_shape(dims: list[int], where: str) -> list[int] {
    if dims.len() == 0 { return [1] }
    for dimension in dims {
        if dimension < 0 {
            throw ValueError(f"{where} has the negative dimension {dimension} in {dims}")
        }
        if dimension == 0 {
            throw ValueError(f"{where} is empty, at {dims}, and an empty tensor has no place here")
        }
    }
    return dims
}

#: The elements of a tensor stored in `raw_data`.
#:
#: The width check happens before any byte is read, so a truncated or padded
#: run is refused rather than silently producing however many elements the
#: bytes happen to make.
#: The number of elements a shape describes, refusing one that cannot exist.
#:
#: The dimensions come straight out of the file, so their product is attacker
#: controlled. Jaithon's `*` traps on overflow, which would surface as an
#: OverflowError rather than the ValueError this module promises for a
#: malformed model, and a shape that merely fits in an int can still ask for an
#: allocation no machine has. `MAX_ELEMENTS` is far above any real tensor and
#: far below either danger.
pub let MAX_ELEMENTS = 1 << 34

fn element_count(shape: list[int], where: str) -> int {
    var count = 1
    for dimension in shape {
        if dimension < 0 {
            throw ValueError(f"{where} has dimension {dimension}, and a shape cannot be negative")
        }
        if dimension != 0 and count > MAX_ELEMENTS // dimension {
            throw ValueError(
                f"{where} declares a shape of {shape}, which is more elements than a tensor can hold"
            )
        }
        count *= dimension
    }
    return count
}

fn raw_values(raw: Field, kind: int, count: int, where: str) -> list[float] {
    let width = RAW_WIDTHS.get(kind, 0)
    if width == 0 {
        throw ValueError(f"{where} holds {data_type_name(kind)}, which this reader does not decode")
    }
    let data = as_bytes(raw)
    if data.len() != count * width {
        throw ValueError(
            f"{where} needs {count * width} bytes of {data_type_name(kind)} " +
                f"and its raw_data has {data.len()}"
        )
    }
    if kind == DT_FLOAT { return packed_floats(raw) }
    if kind == DT_DOUBLE { return packed_doubles(raw) }
    if kind == DT_INT32 { return [float(signed_32(value)) for value in packed_fixed32(raw)] }
    if kind == DT_UINT32 { return [float(value) for value in packed_fixed32(raw)] }
    if kind == DT_INT64 { return [float(value) for value in packed_fixed64(raw)] }
    if kind == DT_UINT64 { return [unsigned_64(value) for value in packed_fixed64(raw)] }
    var out: list[float] = []
    for index in 0..count {
        if kind == DT_UINT8 {
            out.push(float(data[index]))
        } elif kind == DT_INT8 {
            let byte = data[index]
            out.push(float(if byte >= 128 { byte - 256 } else { byte }))
        } elif kind == DT_BOOL {
            out.push(if data[index] != 0 { 1.0 } else { 0.0 })
        } elif kind == DT_UINT16 {
            out.push(float(le_u16(data, index * 2)))
        } elif kind == DT_INT16 {
            let half = le_u16(data, index * 2)
            out.push(float(if half >= 0x8000 { half - 0x10000 } else { half }))
        } elif kind == DT_FLOAT16 {
            out.push(f16_from_bits(le_u16(data, index * 2)))
        } elif kind == DT_BFLOAT16 {
            out.push(bf16_from_bits(le_u16(data, index * 2)))
        } else {
            throw ValueError(f"{where} holds {data_type_name(kind)}, which has no raw reading")
        }
    }
    return out
}

#: The elements of a tensor stored in the repeated field its type belongs to.
#:
#: Which field that is is not one per type: everything narrower than a word,
#: and both half-precision formats, ride in `int32_data`, and the two unsigned
#: types share `uint64_data`. A half arrives there as its sixteen bits rather
#: than as a number.
fn typed_values(fields: list[Field], kind: int, where: str) -> list[float] {
    if kind == DT_FLOAT { return repeated_floats(fields, TENSOR_FLOAT_DATA, where) }
    if kind == DT_DOUBLE { return repeated_doubles(fields, TENSOR_DOUBLE_DATA, where) }
    if kind == DT_INT64 {
        return [float(value) for value in repeated_varints(fields, TENSOR_INT64_DATA, where)]
    }
    if kind == DT_UINT32 or kind == DT_UINT64 {
        return [unsigned_64(value) for value in repeated_varints(fields, TENSOR_UINT64_DATA, where)]
    }
    if kind == DT_STRING {
        throw ValueError(f"{where} holds strings, and a network runs on numbers")
    }
    if RAW_WIDTHS.get(kind, 0) == 0 {
        throw ValueError(f"{where} holds {data_type_name(kind)}, which this reader does not decode")
    }
    let stored = repeated_varints(fields, TENSOR_INT32_DATA, where)
    if kind == DT_BOOL { return [if value != 0 { 1.0 } else { 0.0 } for value in stored] }
    if kind == DT_FLOAT16 { return [f16_from_bits(value & 0xFFFF) for value in stored] }
    if kind == DT_BFLOAT16 { return [bf16_from_bits(value & 0xFFFF) for value in stored] }
    return [float(value) for value in stored]
}

#: One `TensorProto`, whichever way it was written.
pub fn read_blob(field: Field, whose: str, files: ExternalFiles? = null) -> Blob {
    let fields = parse_nested(field)
    let name = optional_string(fields, TENSOR_NAME)
    let where = if name.len() > 0 { f"{whose} {name}" } else { whose }
    if field_by_number(fields, TENSOR_SEGMENT) is not null {
        throw ValueError(f"{where} arrives in segments, which only a model past 2 GB is written in")
    }
    let external = optional_int(fields, TENSOR_LOCATION, 0) == LOCATION_EXTERNAL
    let kind = optional_int(fields, TENSOR_DATA_TYPE, 0)
    let dims = repeated_varints(fields, TENSOR_DIMS, where)
    let shape = blob_shape(dims, where)
    let count = element_count(shape, where)
    let raw = if external {
        external_raw(fields, where, files)
    } else {
        field_by_number(fields, TENSOR_RAW_DATA)
    }
    let values = if raw is not null {
        raw_values(raw, kind, count, where)
    } else {
        typed_values(fields, kind, where)
    }
    if values.len() != count {
        throw ValueError(f"{where} is shaped {shape} and holds {values.len()} values")
    }
    return Blob(name, shape, values, scalar: dims.len() == 0)
}

#: The shape a `ValueInfoProto` declares, with `-1` where the file left a
#: symbolic name instead of a number and an empty list where it declared no
#: shape at all.
pub fn declared_shape(fields: list[Field]) -> list[int] {
    let type_field = field_by_number(fields, VALUE_TYPE)
    if type_field is null { return [] }
    let tensor_field = field_by_number(parse_nested(type_field), TYPE_TENSOR)
    if tensor_field is null { return [] }
    let shape_field = field_by_number(parse_nested(tensor_field), ELEM_SHAPE)
    if shape_field is null { return [] }
    var dims: list[int] = []
    for entry in fields_by_number(parse_nested(shape_field), SHAPE_DIM) {
        let dimension = parse_nested(entry)
        let value = field_by_number(dimension, DIM_VALUE)
        dims.push(if value is null { -1 } else { value.varint })
    }
    return dims
}
