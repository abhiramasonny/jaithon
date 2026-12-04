#: Decorator nodes: Inverter, ForceSuccess, ForceFailure, Repeat, RetryUntilSuccessful, KeepRunningUntilFailure,
#: RunOnce, Precondition, SubTree, Loop{Int,Double,String,Bool}, SkipUnlessUpdated and WaitValueUpdate.
#: The timing decorators (Delay, Timeout) are in timing.jai.
from jainav2.bt.types import NodeStatus, NodeType, LogicError, RuntimeError, PortInfo, InputPort, OutputPort
from jainav2.bt.types import BidirectionalPort, ports, isStatusCompleted, convertFromString, typeNameOf
from jainav2.bt.node import DecoratorNode, NodeConfig, isBlackboardPointer, stripBlackboardPointer
from jainav2.bt.script import parseScript, ScriptFunction

fn idleError(node: DecoratorNode) -> LogicError {
    return LogicError(f"[{node.name()}]: A children should not return IDLE")
}

#: Inverts SUCCESS and FAILURE of the child.
pub class InverterNode extends DecoratorNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "Inverter"
    }

    pub fn tick(self) -> NodeStatus {
        self.setStatus(NodeStatus.RUNNING)
        let result = self.childNode.executeTick()
        if result == NodeStatus.SUCCESS {
            self.resetChild()
            return NodeStatus.FAILURE
        }
        if result == NodeStatus.FAILURE {
            self.resetChild()
            return NodeStatus.SUCCESS
        }
        if result == NodeStatus.IDLE { throw idleError(self) }
        return result
    }
}

#: Returns SUCCESS whenever the child completes.
pub class ForceSuccessNode extends DecoratorNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "ForceSuccess"
    }

    pub fn tick(self) -> NodeStatus {
        self.setStatus(NodeStatus.RUNNING)
        let result = self.childNode.executeTick()
        if isStatusCompleted(result) {
            self.resetChild()
            return NodeStatus.SUCCESS
        }
        return result
    }
}

#: Returns FAILURE whenever the child completes.
pub class ForceFailureNode extends DecoratorNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "ForceFailure"
    }

    pub fn tick(self) -> NodeStatus {
        self.setStatus(NodeStatus.RUNNING)
        let result = self.childNode.executeTick()
        if isStatusCompleted(result) {
            self.resetChild()
            return NodeStatus.FAILURE
        }
        return result
    }
}

#: Repeats a successful child `num_cycles` times (-1 forever).
pub class RepeatNode extends DecoratorNode {
    pub var numCycles: int
    pub var repeatCount: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.numCycles = 0
        self.repeatCount = 0
        self.registrationId = "Repeat"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "int",
                "num_cycles",
                null,
                "Repeat a successful child up to N times. Use -1 to create an infinite loop."
            )
        )
    }

    pub fn halt(self) -> void {
        self.repeatCount = 0
        self.haltDecorator()
    }

    pub fn tick(self) -> NodeStatus {
        let cycles = self.getInput("num_cycles")
        if not cycles.ok { throw RuntimeError("Missing parameter [num_cycles] in RepeatNode") }
        self.numCycles = cycles.value
        var doLoop = self.repeatCount < self.numCycles or self.numCycles == -1
        self.setStatus(NodeStatus.RUNNING)
        while doLoop {
            let prev = self.childNode.status()
            let result = self.childNode.executeTick()
            if result == NodeStatus.SUCCESS {
                self.repeatCount += 1
                doLoop = self.repeatCount < self.numCycles or self.numCycles == -1
                self.resetChild()
                if self.requiresWakeUp() and prev == NodeStatus.IDLE and doLoop {
                    self.emitWakeUpSignal()
                    return NodeStatus.RUNNING
                }
            } elif result == NodeStatus.FAILURE {
                self.repeatCount = 0
                self.resetChild()
                return NodeStatus.FAILURE
            } elif result == NodeStatus.RUNNING {
                return NodeStatus.RUNNING
            } elif result == NodeStatus.SKIPPED {
                self.resetChild()
                return NodeStatus.SKIPPED
            } else {
                throw idleError(self)
            }
        }
        self.repeatCount = 0
        return NodeStatus.SUCCESS
    }
}

#: Retries a failing child `num_attempts` times (-1 forever).
pub class RetryNode extends DecoratorNode {
    pub var maxAttempts: int
    pub var tryCount: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.maxAttempts = 0
        self.tryCount = 0
        self.registrationId = "RetryUntilSuccessful"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "int",
                "num_attempts",
                null,
                "Execute again a failing child up to N times. Use -1 to create an infinite loop."
            )
        )
    }

    pub fn halt(self) -> void {
        self.tryCount = 0
        self.haltDecorator()
    }

    pub fn tick(self) -> NodeStatus {
        let attempts = self.getInput("num_attempts")
        if not attempts.ok { throw RuntimeError("Missing parameter [num_attempts] in RetryNode") }
        self.maxAttempts = attempts.value
        var doLoop = self.tryCount < self.maxAttempts or self.maxAttempts == -1
        self.setStatus(NodeStatus.RUNNING)
        while doLoop {
            let prev = self.childNode.status()
            let result = self.childNode.executeTick()
            if result == NodeStatus.SUCCESS {
                self.tryCount = 0
                self.resetChild()
                return NodeStatus.SUCCESS
            } elif result == NodeStatus.FAILURE {
                self.tryCount += 1
                let again = self.getInput("num_attempts")
                if again.ok { self.maxAttempts = again.value }
                doLoop = self.tryCount < self.maxAttempts or self.maxAttempts == -1
                self.resetChild()
                if self.requiresWakeUp() and prev == NodeStatus.IDLE and doLoop {
                    self.emitWakeUpSignal()
                    return NodeStatus.RUNNING
                }
            } elif result == NodeStatus.RUNNING {
                return NodeStatus.RUNNING
            } elif result == NodeStatus.SKIPPED {
                self.resetChild()
                return NodeStatus.SKIPPED
            } else {
                throw idleError(self)
            }
        }
        self.tryCount = 0
        return NodeStatus.FAILURE
    }
}

#: Keeps returning RUNNING while the child succeeds; returns FAILURE when it fails.
pub class KeepRunningUntilFailureNode extends DecoratorNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "KeepRunningUntilFailure"
    }

    pub fn tick(self) -> NodeStatus {
        self.setStatus(NodeStatus.RUNNING)
        let result = self.childNode.executeTick()
        if result == NodeStatus.FAILURE {
            self.resetChild()
            return NodeStatus.FAILURE
        }
        if result == NodeStatus.SUCCESS {
            self.resetChild()
            return NodeStatus.RUNNING
        }
        if result == NodeStatus.RUNNING { return NodeStatus.RUNNING }
        return self.status()
    }
}

#: Executes the child once, then returns SKIPPED (or the same status when `then_skip` is false).
pub class RunOnceNode extends DecoratorNode {
    pub var alreadyTicked: bool
    pub var returnedStatus: NodeStatus

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.alreadyTicked = false
        self.returnedStatus = NodeStatus.IDLE
        self.registrationId = "RunOnce"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "bool",
                "then_skip",
                true,
                "If true, skip after the first execution, otherwise return the same NodeStatus returned once by the child."
            )
        )
    }

    pub fn tick(self) -> NodeStatus {
        var skip = true
        let res = self.getInput("then_skip")
        if res.ok { skip = res.value }
        if self.alreadyTicked { return if skip { NodeStatus.SKIPPED } else { self.returnedStatus } }
        self.setStatus(NodeStatus.RUNNING)
        let result = self.childNode.executeTick()
        if isStatusCompleted(result) {
            self.alreadyTicked = true
            self.returnedStatus = result
            self.resetChild()
        }
        return result
    }
}

#: Ticks the child only when the `if` script is true; otherwise returns `else`.
pub class PreconditionNode extends DecoratorNode {
    pub var scriptText: str
    pub var executor: ScriptFunction?
    pub var childrenRunning: bool

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.scriptText = ""
        self.executor = null
        self.childrenRunning = false
        self.registrationId = "Precondition"
        self.loadExecutor()
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort("str", "if"),
            InputPort(
                "NodeStatus",
                "else",
                NodeStatus.FAILURE,
                "Return status if condition is false"
            )
        )
    }

    pub fn loadExecutor(self) -> void {
        let res = self.getInput("if")
        if not res.ok { throw RuntimeError("Missing parameter [if] in Precondition") }
        if res.value == self.scriptText and self.executor is not null { return }
        let parsed = parseScript(res.value)
        if not parsed.ok { throw RuntimeError(parsed.error) }
        self.executor = parsed.value
        self.scriptText = res.value
    }

    pub fn halt(self) -> void {
        self.childrenRunning = false
        self.haltDecorator()
    }

    pub fn tick(self) -> NodeStatus {
        self.loadExecutor()
        let otherwise = self.getInput("else")
        if not otherwise.ok { throw RuntimeError("Missing parameter [else] in Precondition") }
        let tickChildren = self.childrenRunning or self.executor.runBool(self.env())
        if not tickChildren { return otherwise.value }
        let result = self.childNode.executeTick()
        self.childrenRunning = result == NodeStatus.RUNNING
        if isStatusCompleted(result) { self.resetChild() }
        return result
    }
}

#: Placeholder for a whole tree: ticks the root of the subtree it stands for.
pub class SubTreeNode extends DecoratorNode {
    pub var subtreeId: str

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.subtreeId = ""
        self.registrationId = "SubTree"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "bool",
                "_autoremap",
                false,
                "If true, all the ports with the same name will be remapped"
            )
        )
    }

    pub fn nodeType(self) -> NodeType { return NodeType.SUBTREE }

    pub fn setSubtreeID(self, id: str) -> void { self.subtreeId = id }

    pub fn subtreeID(self) -> str { return self.subtreeId }

    pub fn tick(self) -> NodeStatus {
        if self.status() == NodeStatus.IDLE { self.setStatus(NodeStatus.RUNNING) }
        let result = self.childNode.executeTick()
        if isStatusCompleted(result) { self.resetChild() }
        return result
    }
}

#: Iterates a queue, setting `value` and running the child once per element.
pub class LoopNode extends DecoratorNode {
    pub var elementType: str
    pub var childRunning: bool
    pub var staticQueue: list[any]?
    pub var currentQueue: list[any]?

    pub fn init(self, name: str, config: NodeConfig, elementType: str = "int") {
        self.setup(name, config)
        self.elementType = elementType
        self.childRunning = false
        self.staticQueue = null
        self.currentQueue = null
        self.registrationId = "Loop"
        let raw = self.getRawPortValue("queue")
        if not isBlackboardPointer(raw) {
            self.staticQueue = convertFromString(f"list[{elementType}]", raw)
        }
    }

    pub static fn portsFor(elementType: str) -> dict[str, PortInfo] {
        return ports(
            BidirectionalPort("any", "queue"),
            InputPort(
                "NodeStatus",
                "if_empty",
                NodeStatus.SUCCESS,
                "Status to return if queue is empty: SUCCESS, FAILURE, SKIPPED"
            ),
            OutputPort(elementType, "value")
        )
    }

    pub fn tick(self) -> NodeStatus {
        var popped = false
        if self.status() == NodeStatus.IDLE {
            self.childRunning = false
            self.currentQueue = null
            if self.staticQueue is not null { self.currentQueue = list(self.staticQueue) }
        }
        if not self.childRunning and self.staticQueue is null {
            let key = getKey(self)
            let bb = self.conf.blackboard
            let entry = bb.getEntry(key)
            if entry is not null and entry.value is not null {
                let content = entry.value
                if content is list {
                    if entry.info.typeName.starts_with("queue[") {
                        self.currentQueue = content
                    } elif self.currentQueue is null {
                        self.currentQueue = list(content)
                    }
                } elif content is str {
                    if self.currentQueue is null {
                        self.currentQueue = convertFromString(f"list[{self.elementType}]", content)
                    }
                } elif self.currentQueue is null {
                    throw RuntimeError(
                        "LoopNode: port 'queue' must contain either SharedQueue<T>, std::vector<T>, or a string"
                    )
                }
            }
        }
        if not self.childRunning {
            let q = self.currentQueue
            if q is not null and q.len() > 0 {
                let value = q.pop(0)
                popped = true
                self.setOutput("value", value)
            }
        }
        if not popped and not self.childRunning { return self.input("if_empty") }
        if self.status() == NodeStatus.IDLE { self.setStatus(NodeStatus.RUNNING) }
        let state = self.childNode.executeTick()
        self.childRunning = state == NodeStatus.RUNNING
        if isStatusCompleted(state) { self.resetChild() }
        if state == NodeStatus.FAILURE { return NodeStatus.FAILURE }
        return NodeStatus.RUNNING
    }
}

fn getKey(node: DecoratorNode) -> str {
    let raw = node.getRawPortValue("queue")
    if raw == "{=}" or raw == "=" { return "queue" }
    return stripBlackboardPointer(raw)
}

fn entryKeyOf(config: NodeConfig, name: str) -> str {
    if not config.inputPorts.has("entry") or config.inputPorts["entry"] == "" {
        throw LogicError(f"Missing port 'entry' in {name}")
    }
    let text = config.inputPorts["entry"]
    let stripped = stripBlackboardPointer(text)
    return if stripped != "" { stripped } else { text }
}

#: Runs the child only if the entry changed since the last tick; otherwise returns `ifNotUpdated`
#: (SKIPPED for SkipUnlessUpdated, RUNNING for WaitValueUpdate).
pub class EntryUpdatedDecorator extends DecoratorNode {
    pub var ifNotUpdated: NodeStatus
    pub var entryKey: str
    pub var sequenceId: int
    pub var stillExecuting: bool

    pub fn init(
        self,
        name: str,
        config: NodeConfig,
        ifNotUpdated: NodeStatus = NodeStatus.SKIPPED
    ) {
        self.setup(name, config)
        self.ifNotUpdated = ifNotUpdated
        self.sequenceId = 0
        self.stillExecuting = false
        self.entryKey = entryKeyOf(config, name)
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(InputPort("any", "entry", null, "Entry to check"))
    }

    pub fn halt(self) -> void {
        self.stillExecuting = false
        self.haltDecorator()
    }

    pub fn tick(self) -> NodeStatus {
        if self.stillExecuting {
            let result = self.childNode.executeTick()
            self.stillExecuting = result == NodeStatus.RUNNING
            return result
        }
        let entry = self.conf.blackboard.getEntry(self.entryKey)
        if entry is null { return self.ifNotUpdated }
        let current = entry.sequenceId
        let previous = self.sequenceId
        self.sequenceId = current
        if previous == current { return self.ifNotUpdated }
        let result = self.childNode.executeTick()
        self.stillExecuting = result == NodeStatus.RUNNING
        return result
    }
}
