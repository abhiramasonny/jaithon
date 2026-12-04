#: Control nodes: Sequence, ReactiveSequence, SequenceWithMemory, Fallback, ReactiveFallback, Parallel, ParallelAll,
#: IfThenElse, WhileDoElse, Switch2..Switch6, TryCatch and Finally, ported from BehaviorTree.CPP 4.11.
from jainav2.bt.types import NodeStatus, LogicError, RuntimeError, PortInfo, isStatusActive, InputPort, ports
from jainav2.bt.node import ControlNode, NodeConfig, TreeNode

fn idleError(node: TreeNode) -> LogicError {
    return LogicError(f"[{node.name()}]: A children should not return IDLE")
}

#: Runs children in order until one fails; `AsyncSequence` yields after each newly started success.
pub class SequenceNode extends ControlNode {
    pub var currentIdx: int
    pub var skippedCount: int
    pub var asynch: bool

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.currentIdx = 0
        self.skippedCount = 0
        self.asynch = false
        self.registrationId = "Sequence"
    }

    pub fn halt(self) -> void {
        self.currentIdx = 0
        self.skippedCount = 0
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        let count = self.childNodes.len()
        if not isStatusActive(self.status()) { self.skippedCount = 0 }
        self.setStatus(NodeStatus.RUNNING)
        while self.currentIdx < count {
            let child = self.childNodes[self.currentIdx]
            let prev = child.status()
            let result = child.executeTick()
            if result == NodeStatus.RUNNING { return NodeStatus.RUNNING }
            if result == NodeStatus.FAILURE {
                self.resetChildren()
                self.currentIdx = 0
                return result
            }
            if result == NodeStatus.SUCCESS {
                self.currentIdx += 1
                if self.asynch and
                    self.requiresWakeUp() and
                    prev == NodeStatus.IDLE and
                    self.currentIdx < count {
                    self.emitWakeUpSignal()
                    return NodeStatus.RUNNING
                }
            } elif result == NodeStatus.SKIPPED {
                self.currentIdx += 1
                self.skippedCount += 1
            } else {
                throw idleError(self)
            }
        }
        let allSkipped = self.skippedCount == count
        if self.currentIdx == count {
            self.resetChildren()
            self.currentIdx = 0
            self.skippedCount = 0
        }
        return if allSkipped { NodeStatus.SKIPPED } else { NodeStatus.SUCCESS }
    }
}

#: Ticks every child from the first on every tick; halts the others when one is running.
pub class ReactiveSequence extends ControlNode {
    pub var runningChild: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.runningChild = -1
        self.registrationId = "ReactiveSequence"
    }

    pub fn halt(self) -> void {
        self.runningChild = -1
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        var allSkipped = true
        if self.status() == NodeStatus.IDLE { self.runningChild = -1 }
        self.setStatus(NodeStatus.RUNNING)
        for index in 0..self.childNodes.len() {
            let result = self.childNodes[index].executeTick()
            allSkipped = allSkipped and result == NodeStatus.SKIPPED
            if result == NodeStatus.RUNNING {
                for i in 0..self.childNodes.len() {
                    if i != index { self.haltChild(i) }
                }
                if self.runningChild == -1 { self.runningChild = index }
                return NodeStatus.RUNNING
            }
            if result == NodeStatus.FAILURE {
                self.resetChildren()
                return NodeStatus.FAILURE
            }
            if result == NodeStatus.SKIPPED {
                self.haltChild(index)
            } elif result == NodeStatus.IDLE {
                throw idleError(self)
            }
        }
        self.resetChildren()
        return if allSkipped { NodeStatus.SKIPPED } else { NodeStatus.SUCCESS }
    }
}

#: Like Sequence but never restarts finished children after a failure; the next tick resumes at the failed one.
pub class SequenceWithMemory extends ControlNode {
    pub var currentIdx: int
    pub var skippedCount: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.currentIdx = 0
        self.skippedCount = 0
        self.registrationId = "SequenceWithMemory"
    }

    pub fn tick(self) -> NodeStatus {
        let count = self.childNodes.len()
        if not isStatusActive(self.status()) { self.skippedCount = 0 }
        self.setStatus(NodeStatus.RUNNING)
        while self.currentIdx < count {
            let child = self.childNodes[self.currentIdx]
            let prev = child.status()
            let result = child.executeTick()
            if result == NodeStatus.RUNNING { return result }
            if result == NodeStatus.FAILURE {
                self.haltChildren(self.currentIdx)
                return result
            }
            if result == NodeStatus.SUCCESS {
                self.currentIdx += 1
                if self.requiresWakeUp() and prev == NodeStatus.IDLE and self.currentIdx < count {
                    self.emitWakeUpSignal()
                    return NodeStatus.RUNNING
                }
            } elif result == NodeStatus.SKIPPED {
                self.currentIdx += 1
                self.skippedCount += 1
            } else {
                throw idleError(self)
            }
        }
        let allSkipped = self.skippedCount == count
        if self.currentIdx == count {
            self.resetChildren()
            self.currentIdx = 0
            self.skippedCount = 0
        }
        return if allSkipped { NodeStatus.SKIPPED } else { NodeStatus.SUCCESS }
    }
}

#: Runs children in order until one succeeds; `AsyncFallback` yields after each newly started failure.
pub class FallbackNode extends ControlNode {
    pub var currentIdx: int
    pub var skippedCount: int
    pub var asynch: bool

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.currentIdx = 0
        self.skippedCount = 0
        self.asynch = false
        self.registrationId = "Fallback"
    }

    pub fn halt(self) -> void {
        self.currentIdx = 0
        self.skippedCount = 0
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        let count = self.childNodes.len()
        if not isStatusActive(self.status()) { self.skippedCount = 0 }
        self.setStatus(NodeStatus.RUNNING)
        while self.currentIdx < count {
            let child = self.childNodes[self.currentIdx]
            let prev = child.status()
            let result = child.executeTick()
            if result == NodeStatus.RUNNING { return result }
            if result == NodeStatus.SUCCESS {
                self.resetChildren()
                self.currentIdx = 0
                return result
            }
            if result == NodeStatus.FAILURE {
                self.currentIdx += 1
                if self.asynch and
                    self.requiresWakeUp() and
                    prev == NodeStatus.IDLE and
                    self.currentIdx < count {
                    self.emitWakeUpSignal()
                    return NodeStatus.RUNNING
                }
            } elif result == NodeStatus.SKIPPED {
                self.currentIdx += 1
                self.skippedCount += 1
            } else {
                throw idleError(self)
            }
        }
        let allSkipped = self.skippedCount == count
        if self.currentIdx == count {
            self.resetChildren()
            self.currentIdx = 0
            self.skippedCount = 0
        }
        return if allSkipped { NodeStatus.SKIPPED } else { NodeStatus.FAILURE }
    }
}

#: Ticks every child from the first on every tick until one succeeds or runs.
pub class ReactiveFallback extends ControlNode {
    pub var runningChild: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.runningChild = -1
        self.registrationId = "ReactiveFallback"
    }

    pub fn halt(self) -> void {
        self.runningChild = -1
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        var allSkipped = true
        if self.status() == NodeStatus.IDLE { self.runningChild = -1 }
        self.setStatus(NodeStatus.RUNNING)
        for index in 0..self.childNodes.len() {
            let result = self.childNodes[index].executeTick()
            allSkipped = allSkipped and result == NodeStatus.SKIPPED
            if result == NodeStatus.RUNNING {
                for i in 0..self.childNodes.len() {
                    if i != index { self.haltChild(i) }
                }
                if self.runningChild == -1 { self.runningChild = index }
                return NodeStatus.RUNNING
            }
            if result == NodeStatus.SUCCESS {
                self.resetChildren()
                return NodeStatus.SUCCESS
            }
            if result == NodeStatus.SKIPPED {
                self.haltChild(index)
            } elif result == NodeStatus.IDLE {
                throw idleError(self)
            }
        }
        self.resetChildren()
        return if allSkipped { NodeStatus.SKIPPED } else { NodeStatus.FAILURE }
    }
}

fn threshold(value: int, childCount: int) -> int {
    if value < 0 {
        let resolved = childCount + value + 1
        return if resolved > 0 { resolved } else { 0 }
    }
    return value
}

#: Ticks all children each time; succeeds at `success_count` successes and fails at `failure_count` failures.
pub class ParallelNode extends ControlNode {
    pub var successThresholdValue: int
    pub var failureThresholdValue: int
    pub var completed: set[int]
    pub var successCount: int
    pub var failureCount: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.successThresholdValue = -1
        self.failureThresholdValue = 1
        self.completed = set()
        self.successCount = 0
        self.failureCount = 0
        self.registrationId = "Parallel"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "int",
                "success_count",
                -1,
                "number of children which need to succeed to trigger a SUCCESS"
            ),
            InputPort(
                "int",
                "failure_count",
                1,
                "number of children which need to fail to trigger a FAILURE"
            )
        )
    }

    pub fn successThreshold(self) -> int {
        return threshold(self.successThresholdValue, self.childNodes.len())
    }

    pub fn failureThreshold(self) -> int {
        return threshold(self.failureThresholdValue, self.childNodes.len())
    }

    pub fn clear(self) -> void {
        self.completed = set()
        self.successCount = 0
        self.failureCount = 0
    }

    pub fn halt(self) -> void {
        self.clear()
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        let s = self.getInput("success_count")
        if not s.ok { throw RuntimeError("Missing parameter [success_count] in ParallelNode") }
        self.successThresholdValue = s.value
        let f = self.getInput("failure_count")
        if not f.ok { throw RuntimeError("Missing parameter [failure_count] in ParallelNode") }
        self.failureThresholdValue = f.value

        let count = self.childNodes.len()
        if count < self.successThreshold() {
            throw LogicError("Number of children is less than threshold. Can never succeed.")
        }
        if count < self.failureThreshold() {
            throw LogicError("Number of children is less than threshold. Can never fail.")
        }
        self.setStatus(NodeStatus.RUNNING)
        var skipped = 0
        for i in 0..count {
            if not self.completed.has(i) {
                let result = self.childNodes[i].executeTick()
                if result == NodeStatus.SKIPPED {
                    skipped += 1
                } elif result == NodeStatus.SUCCESS {
                    self.completed.add(i)
                    self.successCount += 1
                } elif result == NodeStatus.FAILURE {
                    self.completed.add(i)
                    self.failureCount += 1
                } elif result == NodeStatus.IDLE {
                    throw idleError(self)
                }
            }
            let required = self.successThreshold()
            if self.successCount >= required or
                self.successThresholdValue < 0 and self.successCount + skipped >= required {
                self.clear()
                self.resetChildren()
                return NodeStatus.SUCCESS
            }
            if count - self.failureCount < required or self.failureCount == self.failureThreshold() {
                self.clear()
                self.resetChildren()
                return NodeStatus.FAILURE
            }
        }
        return if skipped == count { NodeStatus.SKIPPED } else { NodeStatus.RUNNING }
    }
}

#: Runs all children to completion; fails when `max_failures` of them failed.
pub class ParallelAllNode extends ControlNode {
    pub var failureThresholdValue: int
    pub var completed: set[int]
    pub var failureCount: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.failureThresholdValue = 1
        self.completed = set()
        self.failureCount = 0
        self.registrationId = "ParallelAll"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "int",
                "max_failures",
                1,
                "If the number of children returning FAILURE exceeds this value, ParallelAll returns FAILURE"
            )
        )
    }

    pub fn halt(self) -> void {
        self.completed = set()
        self.failureCount = 0
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        let m = self.getInput("max_failures")
        if not m.ok { throw RuntimeError("Missing parameter [max_failures] in ParallelNode") }
        let count = self.childNodes.len()
        self.failureThresholdValue = threshold(m.value, count)
        var skipped = 0
        if count < self.failureThresholdValue {
            throw LogicError("Number of children is less than threshold. Can never fail.")
        }
        self.setStatus(NodeStatus.RUNNING)
        for index in 0..count {
            if self.completed.has(index) { continue }
            let result = self.childNodes[index].executeTick()
            if result == NodeStatus.SUCCESS {
                self.completed.add(index)
            } elif result == NodeStatus.FAILURE {
                self.completed.add(index)
                self.failureCount += 1
            } elif result == NodeStatus.SKIPPED {
                skipped += 1
            } elif result == NodeStatus.IDLE {
                throw idleError(self)
            }
        }
        if skipped == count { return NodeStatus.SKIPPED }
        if skipped + self.completed.len() >= count {
            self.haltChildren()
            self.completed = set()
            let status = if self.failureCount >= self.failureThresholdValue {
                NodeStatus.FAILURE
            } else {
                NodeStatus.SUCCESS
            }
            self.failureCount = 0
            return status
        }
        return NodeStatus.RUNNING
    }
}

#: Child 0 is the condition; child 1 runs when it succeeds, optional child 2 when it fails.
pub class IfThenElseNode extends ControlNode {
    pub var childIdx: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.childIdx = 0
        self.registrationId = "IfThenElse"
    }

    pub fn halt(self) -> void {
        self.childIdx = 0
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        let count = self.childNodes.len()
        if count != 2 and count != 3 {
            throw LogicError("IfThenElseNode must have either 2 or 3 children")
        }
        self.setStatus(NodeStatus.RUNNING)
        if self.childIdx == 0 {
            let cond = self.childNodes[0].executeTick()
            if cond == NodeStatus.RUNNING { return cond }
            if cond == NodeStatus.SKIPPED {
                self.resetChildren()
                return cond
            }
            if cond == NodeStatus.SUCCESS {
                self.childIdx = 1
            } elif cond == NodeStatus.FAILURE {
                if count == 3 {
                    self.childIdx = 2
                } else {
                    return cond
                }
            }
        }
        if self.childIdx > 0 {
            let result = self.childNodes[self.childIdx].executeTick()
            if result == NodeStatus.RUNNING { return NodeStatus.RUNNING }
            self.resetChildren()
            self.childIdx = 0
            return result
        }
        throw LogicError("Something unexpected happened in IfThenElseNode")
    }
}

#: Like IfThenElse, but the condition is ticked on every tick and the other branch is halted.
pub class WhileDoElseNode extends ControlNode {
    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.registrationId = "WhileDoElse"
    }

    pub fn tick(self) -> NodeStatus {
        let count = self.childNodes.len()
        if count != 2 and count != 3 {
            throw LogicError("WhileDoElseNode must have either 2 or 3 children")
        }
        self.setStatus(NodeStatus.RUNNING)
        let cond = self.childNodes[0].executeTick()
        if cond == NodeStatus.RUNNING { return cond }
        if cond == NodeStatus.SKIPPED {
            self.resetChildren()
            return cond
        }
        var status = NodeStatus.IDLE
        if cond == NodeStatus.SUCCESS {
            if count == 3 { self.haltChild(2) }
            status = self.childNodes[1].executeTick()
        } elif cond == NodeStatus.FAILURE {
            if count == 3 {
                self.haltChild(1)
                status = self.childNodes[2].executeTick()
            } elif count == 2 {
                status = NodeStatus.FAILURE
            }
        }
        if status == NodeStatus.RUNNING { return NodeStatus.RUNNING }
        self.resetChildren()
        return status
    }
}

fn toInt(text: str) -> int? {
    if isWhole(text) { return int(text) }
    return null
}

fn isWhole(text: str) -> bool {
    var start = 0
    if text.len() > 0 and text[0] == "-" { start = 1 }
    if text.len() == start { return false }
    for i in start..text.len() {
        if text[i] < "0" or text[i] > "9" { return false }
    }
    return true
}

fn toReal(text: str) -> float? {
    var dots = 0
    var start = 0
    if text.len() > 0 and text[0] == "-" { start = 1 }
    if text.len() == start { return null }
    for i in start..text.len() {
        let c = text[i]
        if c == "." {
            dots += 1
        } elif c < "0" or c > "9" {
            return null
        }
    }
    if dots > 1 or text[text.len() - 1] == "." { return null }
    return float(text)
}

#: Equality used by Switch: equal strings, or equal enum/integer values, or reals within float epsilon.
pub fn checkStringEquality(v1: str, v2: str, enums: dict[str, int]?) -> bool {
    if v1 == v2 { return true }
    fn asInt(text: str) -> int? {
        if enums is not null and enums.has(text) { return enums[text] }
        return toInt(text)
    }
    let a = asInt(v1)
    let b = asInt(v2)
    if a is not null and b is not null and a == b { return true }
    fn asReal(text: str) -> float? {
        if enums is not null and enums.has(text) { return float(enums[text]) }
        return toReal(text)
    }
    let x = asReal(v1)
    let y = asReal(v2)
    if x is null or y is null { return false }
    let diff = if x > y { x - y } else { y - x }
    return diff <= 1.1920928955078125e-07
}

#: Runs the child whose `case_N` equals `variable`, or the last child when none match.
pub class SwitchNode extends ControlNode {
    pub var numCases: int
    pub var runningChild: int
    pub var caseKeys: list[str]

    pub fn init(self, name: str, config: NodeConfig, numCases: int = 2) {
        self.setup(name, config)
        self.numCases = numCases
        self.runningChild = -1
        self.caseKeys = []
        for i in 1..=numCases { self.caseKeys.push(f"case_{i}") }
        self.registrationId = "Switch"
    }

    pub static fn portsFor(numCases: int) -> dict[str, PortInfo] {
        var out = ports(InputPort("str", "variable"))
        for i in 1..=numCases { out[f"case_{i}"] = InputPort("str", f"case_{i}")[1] }
        return out
    }

    pub fn halt(self) -> void {
        self.runningChild = -1
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        if self.childNodes.len() != self.numCases + 1 {
            throw LogicError(
                "Wrong number of children in SwitchNode; must be (num_cases + default)"
            )
        }
        var matchIndex = self.numCases
        let variable = self.getInput("variable")
        if variable.ok {
            for index in 0..self.numCases {
                let value = self.getInput(self.caseKeys[index])
                if value.ok and checkStringEquality(variable.value, value.value, self.conf.enums) {
                    matchIndex = index
                    break
                }
            }
        }
        if self.runningChild != -1 and self.runningChild != matchIndex {
            self.haltChild(self.runningChild)
        }
        let result = self.childNodes[matchIndex].executeTick()
        if result == NodeStatus.SKIPPED {
            self.runningChild = -1
            return NodeStatus.SKIPPED
        }
        if result == NodeStatus.RUNNING {
            self.runningChild = matchIndex
        } else {
            self.resetChildren()
            self.runningChild = -1
        }
        return result
    }
}

#: Children 0..N-2 run as a sequence; if one fails the last child (the catch block) runs and the node fails.
pub class TryCatchNode extends ControlNode {
    pub var currentIdx: int
    pub var skippedCount: int
    pub var inCatch: bool

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.currentIdx = 0
        self.skippedCount = 0
        self.inCatch = false
        self.registrationId = "TryCatch"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "bool",
                "catch_on_halt",
                false,
                "If true, execute the catch block when the node is halted"
            )
        )
    }

    pub fn halt(self) -> void {
        let flag = self.getInput("catch_on_halt")
        let catchOnHalt = flag.ok and flag.value
        if catchOnHalt and
            not self.inCatch and
            isStatusActive(self.status()) and
            self.childNodes.len() >= 2 {
            for i in 0..self.childNodes.len() - 1 { self.haltChild(i) }
            let catchChild = self.childNodes[self.childNodes.len() - 1]
            if catchChild.executeTick() == NodeStatus.RUNNING {
                self.haltChild(self.childNodes.len() - 1)
            }
        }
        self.currentIdx = 0
        self.skippedCount = 0
        self.inCatch = false
        self.haltControl()
    }

    pub fn tick(self) -> NodeStatus {
        let count = self.childNodes.len()
        if count < 2 { throw LogicError(f"[{self.name()}]: TryCatch requires at least 2 children") }
        if not isStatusActive(self.status()) {
            self.skippedCount = 0
            self.inCatch = false
        }
        self.setStatus(NodeStatus.RUNNING)
        let tryCount = count - 1
        if self.inCatch {
            let catchStatus = self.childNodes[count - 1].executeTick()
            if catchStatus == NodeStatus.RUNNING { return NodeStatus.RUNNING }
            self.resetChildren()
            self.currentIdx = 0
            self.inCatch = false
            return NodeStatus.FAILURE
        }
        while self.currentIdx < tryCount {
            let result = self.childNodes[self.currentIdx].executeTick()
            if result == NodeStatus.RUNNING { return NodeStatus.RUNNING }
            if result == NodeStatus.FAILURE {
                self.resetChildren()
                self.currentIdx = 0
                self.inCatch = true
                return self.tick()
            }
            if result == NodeStatus.SUCCESS {
                self.currentIdx += 1
            } elif result == NodeStatus.SKIPPED {
                self.currentIdx += 1
                self.skippedCount += 1
            } else {
                throw LogicError(f"[{self.name()}]: A child should not return IDLE")
            }
        }
        let allSkipped = self.skippedCount == tryCount
        self.resetChildren()
        self.currentIdx = 0
        self.skippedCount = 0
        return if allSkipped { NodeStatus.SKIPPED } else { NodeStatus.SUCCESS }
    }
}

#: Ticks child 0 (main), then child 1 (cleanup) however main ended. On halt, cleanup gets a single tick (no halt thread).
pub class FinallyNode extends ControlNode {
    pub var inCleanup: bool
    pub var mainStarted: bool
    pub var mainStatus: NodeStatus
    pub var mainError: Error?

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.inCleanup = false
        self.mainStarted = false
        self.mainStatus = NodeStatus.IDLE
        self.mainError = null
        self.registrationId = "Finally"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "uint",
                "halt_timeout_msec",
                10,
                "When halted, how long to keep ticking cleanup before halting it unfinished, in milliseconds"
            )
        )
    }

    pub fn halt(self) -> void {
        if self.status() == NodeStatus.RUNNING and self.childNodes.len() == 2 {
            if not self.inCleanup { self.haltChild(0) }
            try {
                self.childNodes[1].executeTick()
            } catch err: Error {
                print(f"[{self.name()}]: cleanup threw during halt: {err.message}")
            }
        }
        for i in 0..self.childNodes.len() { self.haltChild(i) }
        self.inCleanup = false
        self.mainStarted = false
        self.mainStatus = NodeStatus.IDLE
        self.mainError = null
        self.resetStatus()
    }

    pub fn tick(self) -> NodeStatus {
        if self.childNodes.len() != 2 {
            throw LogicError(f"[{self.name()}]: Finally requires exactly 2 children")
        }
        if not isStatusActive(self.status()) {
            self.inCleanup = false
            self.mainStarted = false
            self.mainError = null
        }
        self.setStatus(NodeStatus.RUNNING)
        if not self.inCleanup {
            try {
                self.mainStatus = self.childNodes[0].executeTick()
            } catch err: Error {
                self.mainError = err
                self.haltChild(0)
                self.mainStatus = NodeStatus.FAILURE
            }
            if self.mainStatus == NodeStatus.RUNNING {
                self.mainStarted = true
                return NodeStatus.RUNNING
            }
            if self.mainStatus == NodeStatus.IDLE {
                throw LogicError(f"[{self.name()}]: A child should not return IDLE")
            }
            if self.mainStatus == NodeStatus.SKIPPED and not self.mainStarted {
                self.resetChildren()
                self.resetStatus()
                return NodeStatus.SKIPPED
            }
            self.inCleanup = true
            self.mainStarted = false
        }
        var cleanup = NodeStatus.IDLE
        try {
            cleanup = self.childNodes[1].executeTick()
        } catch err: Error {
            for i in 0..self.childNodes.len() { self.haltChild(i) }
            self.inCleanup = false
            self.mainError = null
            self.resetStatus()
            throw err
        }
        if cleanup == NodeStatus.RUNNING { return NodeStatus.RUNNING }
        self.resetChildren()
        self.inCleanup = false
        let pending = self.mainError
        if pending is not null {
            self.mainError = null
            self.resetStatus()
            throw pending
        }
        if cleanup == NodeStatus.FAILURE { return NodeStatus.FAILURE }
        if self.mainStatus == NodeStatus.SKIPPED { self.resetStatus() }
        return self.mainStatus
    }
}
