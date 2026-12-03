#: The descriptors generated modules export for services and actions, next to the message classes
#: that make up their wire types.

#: A service type: `AddTwoInts.Request(a: 1, b: 2)` builds a request, and `AddTwoInts.Response` and
#: `AddTwoInts.Event` are the other two wire types.
pub class ServiceType {
    #: `package/srv/Name`.
    pub let TYPE_NAME: str
    #: The RIHS01 hash of the service type.
    pub let TYPE_HASH: str
    #: The member list in the form `typedesc.parse_fields` reads.
    pub let FIELDS: str
    pub let Request: any
    pub let Response: any
    pub let Event: any

    fn init(self, name: str, hash: str, fields: str, request: any, response: any, event: any) {
        self.TYPE_NAME = name
        self.TYPE_HASH = hash
        self.FIELDS = fields
        self.Request = request
        self.Response = response
        self.Event = event
    }

    fn __repr__(self) -> str { return f"ServiceType({self.TYPE_NAME})" }
}

#: An action type: `Fibonacci.Goal`, `Result` and `Feedback` are the user-facing messages;
#: `SendGoal` and `GetResult` are the services and `FeedbackMessage` the topic type of the wire protocol.
pub class ActionType {
    #: `package/action/Name`.
    pub let TYPE_NAME: str
    #: The RIHS01 hash of the action type.
    pub let TYPE_HASH: str
    #: The member list in the form `typedesc.parse_fields` reads.
    pub let FIELDS: str
    pub let Goal: any
    pub let Result: any
    pub let Feedback: any
    pub let SendGoal: ServiceType
    pub let GetResult: ServiceType
    pub let FeedbackMessage: any

    fn init(
        self,
        name: str,
        hash: str,
        fields: str,
        goal: any,
        result: any,
        feedback: any,
        send_goal: ServiceType,
        get_result: ServiceType,
        feedback_message: any
    ) {
        self.TYPE_NAME = name
        self.TYPE_HASH = hash
        self.FIELDS = fields
        self.Goal = goal
        self.Result = result
        self.Feedback = feedback
        self.SendGoal = send_goal
        self.GetResult = get_result
        self.FeedbackMessage = feedback_message
    }

    fn __repr__(self) -> str { return f"ActionType({self.TYPE_NAME})" }
}
