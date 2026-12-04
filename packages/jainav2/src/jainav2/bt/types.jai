#: BT core types: statuses, node and port kinds, string conversion with a pluggable converter registry, and the errors.
#: Port types are names ("int", "float", "bool", "str", "list[int]", "any", or a registered class name).
from std.json import parse as json_parse

#: Execution state of a node.
pub enum NodeStatus { IDLE, RUNNING, SUCCESS, FAILURE, SKIPPED }

#: Kind of a node, as written in the XML and in the node model.
pub enum NodeType { UNDEFINED, ACTION, CONDITION, CONTROL, DECORATOR, SUBTREE }

#: Direction of a port.
pub enum PortDirection { INPUT, OUTPUT, INOUT }

#: Base of every BT error.
pub class BehaviorTreeException extends Error {
    pub fn init(self, message: str) { super(message) }
}

#: A mistake in how the library is used (bad wiring, bad types).
pub class LogicError extends BehaviorTreeException {
    pub fn init(self, message: str) { super(message) }
}

#: A failure while loading or running a tree.
pub class RuntimeError extends BehaviorTreeException {
    pub fn init(self, message: str) { super(message) }
}

#: Wraps an error raised in a node's tick with the node's identity.
pub class NodeExecutionError extends RuntimeError {
    pub var failedName: str
    pub var failedPath: str
    pub var failedRegistration: str
    pub var originalMessage: str

    pub fn init(self, name: str, path: str, registration: str, original: str) {
        super(f"Exception in node '{path}' [{registration}]: {original}")
        self.failedName = name
        self.failedPath = path
        self.failedRegistration = registration
        self.originalMessage = original
    }
}

#: `Expected` of upstream: a value or an error message, plus the blackboard stamp when read from an entry.
pub class Result {
    pub var ok: bool
    pub var value: any
    pub var error: str
    pub var sequenceId: int
    pub var stamp: int

    pub fn init(self, ok: bool, value: any = null, error: str = "") {
        self.ok = ok
        self.value = value
        self.error = error
        self.sequenceId = 0
        self.stamp = 0
    }
}

pub fn statusName(status: NodeStatus) -> str {
    return match status {
        NodeStatus.IDLE => "IDLE",
        NodeStatus.RUNNING => "RUNNING",
        NodeStatus.SUCCESS => "SUCCESS",
        NodeStatus.FAILURE => "FAILURE",
        NodeStatus.SKIPPED => "SKIPPED",
    }
}

pub fn statusFromString(text: str) -> NodeStatus {
    return match text {
        "IDLE" => NodeStatus.IDLE,
        "RUNNING" => NodeStatus.RUNNING,
        "SUCCESS" => NodeStatus.SUCCESS,
        "FAILURE" => NodeStatus.FAILURE,
        "SKIPPED" => NodeStatus.SKIPPED,
        _ => throw RuntimeError(f"Cannot convert this to NodeStatus: {text}"),
    }
}

#: The numeric value upstream gives a status (IDLE=0 ... SKIPPED=4).
pub fn statusValue(status: NodeStatus) -> int { return status.ordinal() }

pub fn isStatusActive(status: NodeStatus) -> bool {
    return status != NodeStatus.IDLE and status != NodeStatus.SKIPPED
}

pub fn isStatusCompleted(status: NodeStatus) -> bool {
    return status == NodeStatus.SUCCESS or status == NodeStatus.FAILURE
}

pub fn nodeTypeName(kind: NodeType) -> str {
    return match kind {
        NodeType.ACTION => "Action",
        NodeType.CONDITION => "Condition",
        NodeType.DECORATOR => "Decorator",
        NodeType.CONTROL => "Control",
        NodeType.SUBTREE => "SubTree",
        _ => "Undefined",
    }
}

pub fn nodeTypeFromString(text: str) -> NodeType {
    return match text {
        "Action" => NodeType.ACTION,
        "Condition" => NodeType.CONDITION,
        "Control" => NodeType.CONTROL,
        "Decorator" => NodeType.DECORATOR,
        "SubTree" => NodeType.SUBTREE,
        _ => NodeType.UNDEFINED,
    }
}

#: Name of the runtime type of a value, in the vocabulary of port types.
pub fn typeNameOf(value: any) -> str {
    return type_of(value)
}

fn isDigit(ch: str) -> bool { return ch >= "0" and ch <= "9" }

fn leadingInt(text: str) -> str {
    var i = 0
    if text.len() > 0 and text[0] == "-" { i = 1 }
    let start = i
    while i < text.len() and isDigit(text[i]) { i += 1 }
    if i == start { return "" }
    return text.slice(0, i)
}

fn leadingFloat(text: str) -> str {
    let n = text.len()
    var i = 0
    if i < n and text[i] == "-" { i += 1 }
    let rest = text.slice(i).lower()
    if rest.starts_with("infinity") { return text.slice(0, i + 8) }
    if rest.starts_with("inf") or rest.starts_with("nan") { return text.slice(0, i + 3) }
    let digitsStart = i
    while i < n and isDigit(text[i]) { i += 1 }
    var seen = i - digitsStart
    if i < n and text[i] == "." {
        var j = i + 1
        while j < n and isDigit(text[j]) { j += 1 }
        seen += j - i - 1
        i = j
    }
    if seen == 0 { return "" }
    if i < n and (text[i] == "e" or text[i] == "E") {
        var j = i + 1
        if j < n and (text[j] == "+" or text[j] == "-") { j += 1 }
        let expStart = j
        while j < n and isDigit(text[j]) { j += 1 }
        if j > expStart { i = j }
    }
    return text.slice(0, i)
}

#: Integer parse that accepts a numeric prefix like upstream's from_chars.
pub fn parseInt(text: str) -> int {
    let lead = leadingInt(text)
    if lead == "" { throw RuntimeError(f"Can't convert string [{text}] to integer") }
    return int(lead)
}

#: Float parse that accepts a numeric prefix like upstream's from_chars.
pub fn parseFloat(text: str) -> float {
    let lead = leadingFloat(text)
    if lead == "" { throw RuntimeError(f"Can't convert string [{text}] to double") }
    return float(lead)
}

#: True when the whole text is a number (no prefix parse).
pub fn isWholeNumber(text: str) -> bool {
    let lead = leadingFloat(text)
    return lead != "" and lead.len() == text.len()
}

#: True when the whole text is an integer.
pub fn isWholeInt(text: str) -> bool {
    let lead = leadingInt(text)
    return lead != "" and lead.len() == text.len()
}

pub fn parseBool(text: str) -> bool {
    if text == "0" or text == "false" or text == "FALSE" or text == "False" { return false }
    if text == "1" or text == "true" or text == "TRUE" or text == "True" { return true }
    throw RuntimeError("convertFromString(): invalid bool conversion")
}

var converters: dict[str, fn(str) -> any] = {}

#: Register how a port type is parsed from a string, for example `registerConverter("PoseStamped", parsePose)`.
pub fn registerConverter(typeName: str, converter: fn(str) -> any) -> void {
    converters[typeName] = converter
}

pub fn hasConverter(typeName: str) -> bool {
    return converters.has(typeName) or isBuiltinConvertible(typeName)
}

fn isBuiltinConvertible(typeName: str) -> bool {
    if typeName == "int" or
        typeName == "uint" or
        typeName == "float" or
        typeName == "bool" or
        typeName == "str" or
        typeName == "NodeStatus" {
        return true
    }
    if typeName.starts_with("list[") or typeName.starts_with("queue[") {
        return true
    }
    return false
}

fn splitList(text: str) -> list[str] {
    var out: list[str] = []
    var pos = 0
    while pos < text.len() {
        var next = text.find(";", pos)
        if next < 0 { next = text.len() }
        out.push(text.slice(pos, next))
        pos = next + 1
    }
    return out
}

#: Parse `text` as the port type `typeName`. Unknown and "any" types keep the string.
pub fn convertFromString(typeName: str, text: str) -> any {
    if converters.has(typeName) { return converters[typeName](text) }
    if typeName == "int" or typeName == "uint" { return parseInt(text) }
    if typeName == "float" { return parseFloat(text) }
    if typeName == "bool" { return parseBool(text) }
    if typeName == "NodeStatus" { return statusFromString(text) }
    if typeName.starts_with("list[") or typeName.starts_with("queue[") {
        let inner = typeName.slice(typeName.find("[") + 1, typeName.len() - 1)
        if text.starts_with("json:") { return json_parse(text.slice(5)) }
        var out: list[any] = []
        for part in splitList(text) { out.push(convertFromString(inner, part)) }
        return out
    }
    return text
}

#: Value given to a port: converts strings, widens ints, rejects the rest, like `Any::cast<T>`.
pub fn castValue(typeName: str, value: any) -> any {
    if typeName == "" or typeName == "any" { return value }
    let actual = typeNameOf(value)
    if actual == typeName { return value }
    if typeName == "int" or typeName == "uint" {
        if actual == "float" {
            if value == floor_of(value) { return int(value) }
            throw RuntimeError("Invalid floating point to integer conversion")
        }
        if actual == "bool" { return if value { 1 } else { 0 } }
    } elif typeName == "float" {
        if actual == "int" or actual == "bool" { return float(value) }
    } elif typeName == "bool" {
        if actual == "float" { return value != 0.0 }
        if actual == "int" {
            if value == 0 { return false }
            if value == 1 { return true }
            throw RuntimeError("Implicit casting to bool is not allowed")
        }
    } elif typeName.starts_with("list[") or typeName.starts_with("queue[") {
        if actual == "list" { return value }
    } elif typeName == "str" {
        if actual == "int" { return str(value) }
        if actual == "float" { return f"{value:.6f}" }
        if actual == "bool" { return if value { "1" } else { "0" } }
        throw RuntimeError(f"[Any::cast]: no conversion from [{actual}] to [{typeName}]")
    } elif typeName == "NodeStatus" {
        throw RuntimeError(f"[Any::cast]: no conversion from [{actual}] to [{typeName}]")
    } else {
        return value
    }
    throw RuntimeError(f"[Any::cast]: no conversion from [{actual}] to [{typeName}]")
}

fn isListName(typeName: str) -> bool {
    return typeName == "list" or typeName.starts_with("list[") or typeName.starts_with("queue[")
}

#: Whether two port type names denote the same type. Every list type matches the untyped `list` of a stored value.
pub fn sameTypeName(a: str, b: str) -> bool {
    if a == b { return true }
    return isListName(a) and isListName(b) and (a == "list" or b == "list")
}

fn floor_of(value: float) -> float {
    return float(int(value))
}

#: Name written in the node model for a port type, in upstream's spelling.
pub fn demangleType(typeName: str) -> str {
    return match typeName {
        "float" => "double",
        "str" => "std::string",
        "uint" => "unsigned int",
        "any" => "BT::AnyTypeAllowed",
        "NodeStatus" => "BT::NodeStatus",
        _ => typeName,
    }
}

#: Description of one port: direction, type, default value and the converter used for strings.
pub class PortInfo {
    pub var dir: PortDirection
    pub var typeName: str
    pub var descriptionText: str
    pub var defaultValue: any
    pub var defaultText: str
    pub var customConverter: (fn(str) -> any)?

    pub fn init(self, dir: PortDirection, typeName: str = "", converter: (fn(str) -> any)? = null) {
        self.dir = dir
        self.typeName = typeName
        self.descriptionText = ""
        self.defaultValue = null
        self.defaultText = ""
        self.customConverter = converter
    }

    pub fn direction(self) -> PortDirection { return self.dir }

    pub fn isStronglyTyped(self) -> bool { return self.typeName != "" and self.typeName != "any" }

    pub fn hasDefault(self) -> bool { return self.defaultValue is not null }

    pub fn setDefault(self, value: any) -> void {
        self.defaultValue = value
        self.defaultText = if value is str { value } else { toText(value) }
    }

    pub fn setDescription(self, text: str) -> void { self.descriptionText = text }

    pub fn converter(self) -> (fn(str) -> any)? {
        if self.customConverter is not null { return self.customConverter }
        if self.isStronglyTyped() and hasConverter(self.typeName) {
            let name = self.typeName
            return fn(text: str) -> any { return convertFromString(name, text) }
        }
        return null
    }

    pub fn parseString(self, text: str) -> any {
        let conv = self.converter()
        if conv is null { return null }
        return conv(text)
    }
}

#: String form of a value as written to the XML and the blackboard dump.
pub fn toText(value: any) -> str {
    if value is bool { return if value { "true" } else { "false" } }
    if value is NodeStatus { return statusName(value) }
    if value is list {
        var parts: list[str] = []
        for item in value { parts.push(toText(item)) }
        return ";".join(parts)
    }
    return str(value)
}

fn makePort(
    dir: PortDirection,
    typeName: str,
    name: str,
    default: any,
    description: str
) -> tuple[str, PortInfo] {
    let info = PortInfo(dir, typeName)
    if default is not null { info.setDefault(default) }
    info.setDescription(description)
    return (name, info)
}

#: An input port. `typeName` is "int", "float", "bool", "str", "any" or a registered type.
pub fn InputPort(
    typeName: str,
    name: str,
    default: any = null,
    description: str = ""
) -> tuple[str, PortInfo] {
    return makePort(PortDirection.INPUT, typeName, name, default, description)
}

#: An output port.
pub fn OutputPort(typeName: str, name: str, description: str = "") -> tuple[str, PortInfo] {
    return makePort(PortDirection.OUTPUT, typeName, name, null, description)
}

#: A port read and written by the node.
pub fn BidirectionalPort(
    typeName: str,
    name: str,
    default: any = null,
    description: str = ""
) -> tuple[str, PortInfo] {
    return makePort(PortDirection.INOUT, typeName, name, default, description)
}

#: Build a ports table from `InputPort`, `OutputPort` and `BidirectionalPort` values.
pub fn ports(...items: tuple[str, PortInfo]) -> dict[str, PortInfo] {
    var out: dict[str, PortInfo] = {}
    for item in items { out[item[0]] = item[1] }
    return out
}

let FORBIDDEN: str = " \t\n\r<>&\"'/\\:*?|."

#: First character that may not appear in a port or node name, or "".
pub fn findForbiddenChar(name: str) -> str {
    for ch in name.chars() {
        if FORBIDDEN.contains(ch) { return ch }
    }
    return ""
}

pub fn isReservedAttribute(text: str) -> bool {
    return PRE_COND_NAMES.contains(text) or
        POST_COND_NAMES.contains(text) or
        text == "name" or
        text == "ID" or
        text == "_autoremap"
}

pub fn isAllowedPortName(text: str) -> bool {
    if text.len() == 0 { return false }
    let first = text[0]
    let alpha = first >= "a" and first <= "z" or first >= "A" and first <= "Z"
    if not alpha { return false }
    if findForbiddenChar(text) != "" { return false }
    return not isReservedAttribute(text)
}

#: Pre-condition attribute names, in evaluation order.
pub let PRE_COND_NAMES: list[str] = [
    "_failureIf",
    "_successIf",
    "_skipIf",
    "_while",
    "_onlyIf",
    "_onStart",
]

#: Post-condition attribute names: halted, failure, success, always.
pub let POST_COND_NAMES: list[str] = ["_onHalted", "_onFailure", "_onSuccess", "_post"]
