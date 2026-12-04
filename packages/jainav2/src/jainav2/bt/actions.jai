#: Builtin leaf nodes: AlwaysSuccess, AlwaysFailure, SetBlackboard, UnsetBlackboard, Script, ScriptCondition,
#: WasEntryUpdated, and the configurable TestNode. Sleep is in timing.jai.
from jainav2.bt.types import NodeStatus, LogicError, RuntimeError, PortInfo, InputPort, BidirectionalPort, ports
from jainav2.bt.types import statusFromString, statusName, statusValue, typeNameOf, isStatusCompleted, demangleType
from jainav2.bt.node import SyncActionNode, ConditionNode, StatefulActionNode, NodeConfig
from jainav2.bt.node import isBlackboardPointer, stripBlackboardPointer
from jainav2.bt.script import parseScript, ScriptFunction, ScriptEnv
from jainav2.bt.clock import nowNs

#: Always returns SUCCESS.
pub class AlwaysSuccessNode extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "AlwaysSuccess"
    }

    pub fn tick(self) -> NodeStatus { return NodeStatus.SUCCESS }
}

#: Always returns FAILURE.
pub class AlwaysFailureNode extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "AlwaysFailure"
    }

    pub fn tick(self) -> NodeStatus { return NodeStatus.FAILURE }
}

#: Copies `value` (a literal or a "{key}") into the entry named by `output_key`.
pub class SetBlackboardNode extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "SetBlackboard"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort("any", "value", null, "Value to be written into the output_key"),
            BidirectionalPort(
                "any",
                "output_key",
                null,
                "Name of the blackboard entry where the value should be written"
            )
        )
    }

    pub fn tick(self) -> NodeStatus {
        let keyRes = self.getInput("output_key", "str")
        if not keyRes.ok { throw RuntimeError("missing port [output_key]") }
        let outputKey = keyRes.value
        if not self.conf.inputPorts.has("value") { throw RuntimeError("value") }
        let valueStr = self.conf.inputPorts["value"]
        let bb = self.conf.blackboard
        var outValue: any = null
        var dst = bb.getEntry(outputKey)
        if isBlackboardPointer(valueStr) {
            let src = bb.getEntry(stripBlackboardPointer(valueStr))
            if src is null { throw RuntimeError("Can't find the port referred by [value]") }
            outValue = src.value
            if dst is null {
                bb.createEntry(outputKey, src.info)
                dst = bb.getEntry(outputKey)
            }
        } else {
            outValue = valueStr
        }
        if outValue is null { return NodeStatus.FAILURE }
        if dst is not null and outValue is str and dst.info.typeName != "str" {
            try {
                outValue = dst.info.parseString(outValue)
            } catch err: Error {
                throw LogicError(
                    f"Can't convert string [{outValue}] to type [{demangleType(dst.info.typeName)}]: {err.message}"
                )
            }
        }
        bb.set(outputKey, outValue, true)
        return NodeStatus.SUCCESS
    }
}

#: Removes the entry named by `key`.
pub class UnsetBlackboardNode extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "UnsetBlackboard"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(InputPort("str", "key", null, "Key of the entry to remove"))
    }

    pub fn tick(self) -> NodeStatus {
        let res = self.getInput("key")
        if not res.ok { throw RuntimeError("missing input port [key]") }
        self.conf.blackboard.unset(res.value)
        return NodeStatus.SUCCESS
    }
}

fn loadScriptPort(
    node: SyncActionNode,
    previous: str,
    current: ScriptFunction?,
    label: str
) -> list[any] {
    let res = node.getInput("code", "str")
    if not res.ok { throw RuntimeError(f"Missing port [code] in {label}") }
    if res.value == previous and current is not null { return [previous, current] }
    let parsed = parseScript(res.value)
    if not parsed.ok { throw RuntimeError(parsed.error) }
    return [res.value, parsed.value]
}

#: Runs the script in `code`; always SUCCESS.
pub class ScriptNode extends SyncActionNode {
    pub var scriptText: str
    pub var executor: ScriptFunction?

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.scriptText = ""
        self.executor = null
        self.registrationId = "Script"
        self.loadExecutor()
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(InputPort("str", "code", null, "Piece of code that can be parsed"))
    }

    pub fn loadExecutor(self) -> void {
        let loaded = loadScriptPort(self, self.scriptText, self.executor, "Script")
        self.scriptText = loaded[0]
        self.executor = loaded[1]
    }

    pub fn tick(self) -> NodeStatus {
        self.loadExecutor()
        self.executor.run(self.env())
        return NodeStatus.SUCCESS
    }
}

#: Runs the script in `code` as a condition: SUCCESS when it is true.
pub class ScriptConditionNode extends ConditionNode {
    pub var scriptText: str
    pub var executor: ScriptFunction?

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.scriptText = ""
        self.executor = null
        self.registrationId = "ScriptCondition"
        self.loadExecutor()
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "any",
                "code",
                null,
                "Piece of code that can be parsed. Must return false or true"
            )
        )
    }

    pub fn loadExecutor(self) -> void {
        let res = self.getInput("code", "str")
        if not res.ok { throw RuntimeError("Missing port [code] in ScriptCondition") }
        if res.value == self.scriptText and self.executor is not null { return }
        let parsed = parseScript(res.value)
        if not parsed.ok { throw RuntimeError(parsed.error) }
        self.scriptText = res.value
        self.executor = parsed.value
    }

    pub fn tick(self) -> NodeStatus {
        self.loadExecutor()
        return if self.executor.runBool(self.env()) {
            NodeStatus.SUCCESS
        } else {
            NodeStatus.FAILURE
        }
    }
}

#: SUCCESS when the entry was written since the previous tick, otherwise FAILURE.
pub class EntryUpdatedAction extends SyncActionNode {
    pub var entryKey: str
    pub var sequenceId: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.sequenceId = 0
        self.registrationId = "WasEntryUpdated"
        if not config.inputPorts.has("entry") or config.inputPorts["entry"] == "" {
            throw LogicError(f"Missing port 'entry' in {name}")
        }
        let text = config.inputPorts["entry"]
        let stripped = stripBlackboardPointer(text)
        self.entryKey = if stripped != "" { stripped } else { text }
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(InputPort("any", "entry", null, "Entry to check"))
    }

    pub fn tick(self) -> NodeStatus {
        let entry = self.conf.blackboard.getEntry(self.entryKey)
        if entry is null { return NodeStatus.FAILURE }
        let current = entry.sequenceId
        let previous = self.sequenceId
        self.sequenceId = current
        return if previous != current { NodeStatus.SUCCESS } else { NodeStatus.FAILURE }
    }
}

#: Settings of a `TestNode`: the status it returns, optional scripts, and an optional delay in milliseconds.
pub class TestNodeConfig {
    pub var returnStatus: NodeStatus
    pub var successScript: str
    pub var failureScript: str
    pub var postScript: str
    pub var asyncDelayMs: int
    pub var completeFunc: any
    pub var returnStatusScript: str

    pub fn init(self, returnStatus: NodeStatus = NodeStatus.SUCCESS) {
        self.returnStatus = returnStatus
        self.successScript = ""
        self.failureScript = ""
        self.postScript = ""
        self.asyncDelayMs = 0
        self.completeFunc = null
        self.returnStatusScript = ""
    }
}

fn parseOptional(text: str) -> ScriptFunction? {
    if text == "" { return null }
    let parsed = parseScript(text)
    if not parsed.ok { throw RuntimeError(parsed.error) }
    return parsed.value
}

fn validateTestStatus(status: NodeStatus, source: str) -> void {
    if status == NodeStatus.IDLE {
        throw RuntimeError(
            f"TestNode {source} resolved to invalid status (integer value: {statusValue(status)})"
        )
    }
}

#: A leaf for tests and mocks that completes with a configured status, immediately or after a delay.
pub class TestNode extends StatefulActionNode {
    pub var testConfig: TestNodeConfig
    pub var statusScript: ScriptFunction?
    pub var successScript: ScriptFunction?
    pub var failureScript: ScriptFunction?
    pub var postScript: ScriptFunction?
    pub var deadline: int
    pub var timerId: int

    pub fn init(self, name: str, config: NodeConfig, testConfig: TestNodeConfig) {
        self.setup(name, config)
        self.testConfig = testConfig
        self.deadline = 0
        self.timerId = 0
        self.registrationId = "TestNode"
        if testConfig.returnStatusScript == "" {
            validateTestStatus(testConfig.returnStatus, "return_status")
        }
        self.statusScript = parseOptional(testConfig.returnStatusScript)
        self.successScript = parseOptional(testConfig.successScript)
        self.failureScript = parseOptional(testConfig.failureScript)
        self.postScript = parseOptional(testConfig.postScript)
    }

    pub fn onStart(self) -> NodeStatus {
        if self.testConfig.asyncDelayMs <= 0 { return self.onCompleted() }
        self.deadline = nowNs() + self.testConfig.asyncDelayMs * 1000000
        let w = self.wakeUp
        if w is not null { self.timerId = w.schedule(self.deadline) }
        return NodeStatus.RUNNING
    }

    pub fn onRunning(self) -> NodeStatus {
        if nowNs() >= self.deadline { return self.onCompleted() }
        return NodeStatus.RUNNING
    }

    pub fn onHalted(self) -> void {
        let w = self.wakeUp
        if w is not null { w.cancel(self.timerId) }
    }

    pub fn onCompleted(self) -> NodeStatus {
        var status = NodeStatus.IDLE
        if self.testConfig.completeFunc is not null {
            status = self.testConfig.completeFunc()
        } elif self.statusScript is not null {
            var enums: dict[str, int] = {}
            let base = self.conf.enums
            if base is not null {
                for key in base.keys() { enums[key] = base[key] }
            }
            for s in [
                NodeStatus.IDLE,
                NodeStatus.RUNNING,
                NodeStatus.SUCCESS,
                NodeStatus.FAILURE,
                NodeStatus.SKIPPED,
            ] {
                enums[statusName(s)] = statusValue(s)
            }
            let result = self.statusScript.run(ScriptEnv(self.env().vars, enums))
            if result is null { throw RuntimeError("return_status_script returned an empty value") }
            if result is str {
                status = statusFromString(result)
            } elif typeNameOf(result) == "int" or typeNameOf(result) == "float" {
                status = statusOfValue(int(result))
            } else {
                throw RuntimeError(
                    "return_status_script must evaluate to a NodeStatus-compatible value"
                )
            }
        } else {
            status = self.testConfig.returnStatus
        }
        validateTestStatus(status, "completion")
        let env = self.env()
        if status == NodeStatus.SUCCESS and self.successScript is not null {
            self.successScript.run(env)
        } elif status == NodeStatus.FAILURE and self.failureScript is not null {
            self.failureScript.run(env)
        }
        if self.postScript is not null { self.postScript.run(env) }
        return status
    }
}

fn statusOfValue(value: int) -> NodeStatus {
    for s in [
        NodeStatus.IDLE,
        NodeStatus.RUNNING,
        NodeStatus.SUCCESS,
        NodeStatus.FAILURE,
        NodeStatus.SKIPPED,
    ] {
        if statusValue(s) == value { return s }
    }
    throw RuntimeError(
        f"TestNode return_status_script resolved to invalid status (integer value: {value})"
    )
}
