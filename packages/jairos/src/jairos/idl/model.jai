#: The IDL data model: field types, fields, constants and the message, service and action
#: definitions read from `.msg`, `.srv`, `.action` and `.idl` files.

#: A malformed interface file. The message starts with `file:line:`.
pub class IdlError extends ValueError {
    pub let file: str
    pub let line: int

    #: Record `message` against `file` and `line`.
    fn init(self, message: str, file: str = "", line: int = 0) {
        super(f"{file}:{line}: {message}")
        self.file = file
        self.line = line
    }
}

#: `FieldType.array` for a plain value.
pub let ARRAY_NONE = 0
#: `FieldType.array` for `T[N]`.
pub let ARRAY_FIXED = 1
#: `FieldType.array` for `T[<=N]`.
pub let ARRAY_BOUNDED = 2
#: `FieldType.array` for `T[]`.
pub let ARRAY_UNBOUNDED = 3

#: The primitive type names a `.msg` file may use.
pub let PRIMITIVES = [
    "bool",
    "byte",
    "char",
    "float32",
    "float64",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "string",
    "wstring",
]

#: The type of one field: a primitive or nested message, an optional string bound and an
#: optional array shape.
pub class FieldType {
    #: The primitive name, or "" for a nested message.
    pub let base: str
    #: The package of a nested message.
    pub let package: str
    #: The namespace of a nested message: "msg", "srv" or "action".
    pub let kind: str
    #: The name of a nested message.
    pub let name: str
    #: The bound of `string<=N`, or 0.
    pub let string_bound: int
    #: One of the `ARRAY_*` constants.
    pub let array: int
    #: The length of a fixed array or the bound of a bounded one.
    pub let size: int

    fn init(
        self,
        base: str = "",
        package: str = "",
        kind: str = "msg",
        name: str = "",
        string_bound: int = 0,
        array: int = 0,
        size: int = 0
    ) {
        self.base = base
        self.package = package
        self.kind = kind
        self.name = name
        self.string_bound = string_bound
        self.array = array
        self.size = size
    }

    #: Whether the element is another message.
    pub fn is_nested(self) -> bool { return self.base == "" }

    #: Whether the element is `string` or `wstring`.
    pub fn is_string(self) -> bool { return self.base == "string" or self.base == "wstring" }

    #: The nested message name as `package/kind/Name`, or "".
    pub fn nested_name(self) -> str {
        if self.base != "" { return "" }
        return f"{self.package}/{self.kind}/{self.name}"
    }

    #: The same element type without the array part.
    pub fn element(self) -> FieldType {
        return FieldType(
            base: self.base,
            package: self.package,
            kind: self.kind,
            name: self.name,
            string_bound: self.string_bound
        )
    }

    #: This element type with the array shape `array` and `size`.
    pub fn with_array(self, array: int, size: int) -> FieldType {
        return FieldType(
            base: self.base,
            package: self.package,
            kind: self.kind,
            name: self.name,
            string_bound: self.string_bound,
            array: array,
            size: size
        )
    }

    fn __eq__(self, other: any) -> bool {
        if not other is FieldType { return false }
        return self.base == other.base and
            self.package == other.package and
            self.kind == other.kind and
            self.name == other.name and
            self.string_bound == other.string_bound and
            self.array == other.array and
            self.size == other.size
    }

    fn __str__(self) -> str {
        var text = self.base
        if self.base == "" { text = f"{self.package}/{self.name}" }
        if self.string_bound > 0 { text = f"{text}<={self.string_bound}" }
        if self.array == ARRAY_FIXED {
            text = f"{text}[{self.size}]"
        } elif self.array == ARRAY_BOUNDED {
            text = f"{text}[<={self.size}]"
        } elif self.array == ARRAY_UNBOUNDED {
            text = f"{text}[]"
        }
        return text
    }
}

#: One field of a message. `default` is the parsed default value, or null when there is none.
pub class Field {
    pub let name: str
    pub let ftype: FieldType
    pub let default: any
    pub let line: int

    fn init(self, name: str, ftype: FieldType, default: any = null, line: int = 0) {
        self.name = name
        self.ftype = ftype
        self.default = default
        self.line = line
    }
}

#: One constant of a message. `type` is the primitive type name and `value` the parsed value.
pub class Constant {
    pub let ctype: str
    pub let name: str
    pub let value: any
    pub let line: int

    fn init(self, ctype: str, name: str, value: any, line: int = 0) {
        self.ctype = ctype
        self.name = name
        self.value = value
        self.line = line
    }
}

#: A message structure: a `.msg` file, or one half of a service or action.
pub class MessageDef {
    pub let package: str
    #: The namespace: "msg", "srv" or "action".
    pub let kind: str
    pub let name: str
    pub let fields: list[Field]
    pub let constants: list[Constant]
    pub let file: str

    fn init(
        self,
        package: str,
        kind: str,
        name: str,
        fields: list[Field],
        constants: list[Constant] = [],
        file: str = ""
    ) {
        self.package = package
        self.kind = kind
        self.name = name
        self.fields = fields
        self.constants = constants
        self.file = file
    }

    #: `package/kind/Name`.
    pub fn full_name(self) -> str { return f"{self.package}/{self.kind}/{self.name}" }

    #: The nested messages this one refers to, as full names, in field order.
    pub fn dependencies(self) -> list[str] {
        var out: list[str] = []
        for field in self.fields {
            if field.ftype.is_nested() and not out.contains(field.ftype.nested_name()) {
                out.push(field.ftype.nested_name())
            }
        }
        return out
    }
}

fn _nested(package: str, kind: str, name: str, array: int = 0, size: int = 0) -> FieldType {
    return FieldType(package: package, kind: kind, name: name, array: array, size: size)
}

fn _prim(base: str) -> FieldType { return FieldType(base: base) }

#: A service: a request and a response structure, plus the generated `_Event` structure.
pub class ServiceDef {
    pub let package: str
    pub let kind: str
    pub let name: str
    pub let request: MessageDef
    pub let response: MessageDef

    fn init(
        self,
        package: str,
        name: str,
        request: MessageDef,
        response: MessageDef,
        kind: str = "srv"
    ) {
        self.package = package
        self.kind = kind
        self.name = name
        self.request = request
        self.response = response
    }

    #: `package/kind/Name`.
    pub fn full_name(self) -> str { return f"{self.package}/{self.kind}/{self.name}" }

    #: The `_Event` structure rosidl derives: the event info and bounded sequences of one request and one response.
    pub fn event(self) -> MessageDef {
        return MessageDef(
            self.package,
            self.kind,
            f"{self.name}_Event",
            [
                Field("info", _nested("service_msgs", "msg", "ServiceEventInfo")),
                Field(
                    "request",
                    _nested(self.package, self.kind, self.request.name, ARRAY_BOUNDED, 1)
                ),
                Field(
                    "response",
                    _nested(self.package, self.kind, self.response.name, ARRAY_BOUNDED, 1)
                ),
            ],
            [],
            self.request.file
        )
    }

    #: The request, response and event structures.
    pub fn messages(self) -> list[MessageDef] { return [self.request, self.response, self.event()] }
}

#: An action: goal, result and feedback structures, plus the services and message rosidl derives.
pub class ActionDef {
    pub let package: str
    pub let name: str
    pub let goal: MessageDef
    pub let result: MessageDef
    pub let feedback: MessageDef

    fn init(
        self,
        package: str,
        name: str,
        goal: MessageDef,
        result: MessageDef,
        feedback: MessageDef
    ) {
        self.package = package
        self.name = name
        self.goal = goal
        self.result = result
        self.feedback = feedback
    }

    #: `package/action/Name`.
    pub fn full_name(self) -> str { return f"{self.package}/action/{self.name}" }

    #: The `SendGoal` service.
    pub fn send_goal(self) -> ServiceDef {
        let request = MessageDef(
            self.package,
            "action",
            f"{self.name}_SendGoal_Request",
            [
                Field("goal_id", _nested("unique_identifier_msgs", "msg", "UUID")),
                Field("goal", _nested(self.package, "action", self.goal.name)),
            ],
            [],
            self.goal.file
        )
        let response = MessageDef(
            self.package,
            "action",
            f"{self.name}_SendGoal_Response",
            [
                Field("accepted", _prim("bool")),
                Field("stamp", _nested("builtin_interfaces", "msg", "Time")),
            ],
            [],
            self.goal.file
        )
        return ServiceDef(self.package, f"{self.name}_SendGoal", request, response, "action")
    }

    #: The `GetResult` service.
    pub fn get_result(self) -> ServiceDef {
        let request = MessageDef(
            self.package,
            "action",
            f"{self.name}_GetResult_Request",
            [Field("goal_id", _nested("unique_identifier_msgs", "msg", "UUID"))],
            [],
            self.goal.file
        )
        let response = MessageDef(
            self.package,
            "action",
            f"{self.name}_GetResult_Response",
            [
                Field("status", _prim("int8")),
                Field("result", _nested(self.package, "action", self.result.name)),
            ],
            [],
            self.goal.file
        )
        return ServiceDef(self.package, f"{self.name}_GetResult", request, response, "action")
    }

    #: The `FeedbackMessage` structure.
    pub fn feedback_message(self) -> MessageDef {
        return MessageDef(
            self.package,
            "action",
            f"{self.name}_FeedbackMessage",
            [
                Field("goal_id", _nested("unique_identifier_msgs", "msg", "UUID")),
                Field("feedback", _nested(self.package, "action", self.feedback.name)),
            ],
            [],
            self.goal.file
        )
    }

    #: Every structure the action defines, wire types included.
    pub fn messages(self) -> list[MessageDef] {
        var out = [self.goal, self.result, self.feedback]
        for m in self.send_goal().messages() { out.push(m) }
        for m in self.get_result().messages() { out.push(m) }
        out.push(self.feedback_message())
        return out
    }
}

#: Everything parsed so far, looked up by full name (`package/kind/Name`).
pub class InterfaceSet {
    pub let messages: dict[str, MessageDef]
    pub let services: dict[str, ServiceDef]
    pub let actions: dict[str, ActionDef]

    fn init(self) {
        self.messages = {}
        self.services = {}
        self.actions = {}
    }

    #: Add a message.
    pub fn add_message(self, message: MessageDef) -> void {
        self.messages[message.full_name()] = message
    }

    #: Add a service and the structures derived from it.
    pub fn add_service(self, service: ServiceDef) -> void {
        self.services[service.full_name()] = service
        for m in service.messages() { self.add_message(m) }
    }

    #: Add an action and everything derived from it.
    pub fn add_action(self, action: ActionDef) -> void {
        self.actions[action.full_name()] = action
        for m in action.messages() { self.add_message(m) }
        self.services[action.send_goal().full_name()] = action.send_goal()
        self.services[action.get_result().full_name()] = action.get_result()
    }

    #: The message named `name`, or an `IdlError` naming it.
    pub fn lookup(self, name: str, file: str = "", line: int = 0) -> MessageDef {
        if not self.messages.has(name) {
            throw IdlError(f"unknown message type {name}", file, line)
        }
        return self.messages[name]
    }
}
