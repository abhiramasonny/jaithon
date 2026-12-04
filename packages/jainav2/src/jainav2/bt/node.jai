#: TreeNode and the base node kinds (sync/stateful actions, conditions, controls, decorators), with ports,
#: pre/post conditions, halt semantics and status-change observers.
#: Pattern for subclasses: define `pub fn init(self, name, config)` that calls `self.setup(name, config)` and then
#: sets the class's own fields; base classes never rely on field initialisers.
from jainav2.bt.types import NodeStatus, NodeType, PortInfo, PortDirection, Result, LogicError, RuntimeError
from jainav2.bt.types import NodeExecutionError, isStatusActive, isStatusCompleted
from jainav2.bt.types import PRE_COND_NAMES, POST_COND_NAMES, convertFromString, castValue, typeNameOf, statusName
from jainav2.bt.blackboard import Blackboard, Subscription
from jainav2.bt.script import ScriptEnv
from jainav2.bt.clock import WakeUpSignal, nowNs

#: Static description of a registered node type.
pub class TreeNodeManifest {
    pub var nodeType: NodeType
    pub var registrationId: str
    pub var ports: dict[str, PortInfo]
    pub var metadata: list[tuple[str, str]]

    pub fn init(self, nodeType: NodeType, registrationId: str, ports: dict[str, PortInfo]) {
        self.nodeType = nodeType
        self.registrationId = registrationId
        self.ports = ports
        self.metadata = []
    }
}

#: Per-instance configuration: blackboard, port remapping, scripts and identity.
pub class NodeConfig {
    pub var blackboard: Blackboard?
    pub var enums: dict[str, int]?
    pub var inputPorts: dict[str, str]
    pub var outputPorts: dict[str, str]
    pub var otherAttributes: dict[str, str]
    pub var manifest: TreeNodeManifest?
    pub var uid: int
    pub var path: str
    pub var preConditions: dict[str, str]
    pub var postConditions: dict[str, str]

    pub fn init(self) {
        self.blackboard = null
        self.enums = null
        self.inputPorts = {}
        self.outputPorts = {}
        self.otherAttributes = {}
        self.manifest = null
        self.uid = 0
        self.path = ""
        self.preConditions = {}
        self.postConditions = {}
    }
}

#: True for "{key}" style references (spaces around are ignored).
pub fn isBlackboardPointer(text: str) -> bool { return stripBlackboardPointer(text) != "" }

#: The key inside "{key}", or "" when `text` is not a blackboard reference.
pub fn stripBlackboardPointer(text: str) -> str {
    if text.len() < 3 { return "" }
    var first = 0
    var last = text.len() - 1
    while first <= last and text[first] == " " { first += 1 }
    while first <= last and text[last] == " " { last -= 1 }
    let size = last - first + 1
    if size >= 3 and text[first] == "{" and text[last] == "}" { return text.slice(first + 1, last) }
    return ""
}

#: Blackboard key a port value refers to ("{=}" and "=" mean the port's own name), or null for a literal.
pub fn getRemappedKey(portName: str, remapped: str) -> str? {
    if remapped == "{=}" or remapped == "=" { return portName }
    let stripped = stripBlackboardPointer(remapped)
    if stripped != "" { return stripped }
    return null
}

#: Base of every node. Subclasses implement `tick` and `halt`; the kind bases give `nodeType`.
pub class TreeNode {
    pub var nodeName: str
    pub var conf: NodeConfig
    pub var stat: NodeStatus
    pub var registrationId: str
    pub var preTickCb: any
    pub var postTickCb: any
    pub var subscribers: list[any]
    pub var wakeUp: WakeUpSignal?
    pub var preScripts: list[any]
    pub var postScripts: list[any]

    #: Initialise every base field. Call it first from a concrete class's `init`.
    pub fn setup(self, name: str, config: NodeConfig) -> void {
        self.nodeName = name
        self.conf = config
        self.stat = NodeStatus.IDLE
        self.registrationId = ""
        self.preTickCb = null
        self.postTickCb = null
        self.subscribers = []
        self.wakeUp = null
        self.preScripts = [null, null, null, null, null, null]
        self.postScripts = [null, null, null, null]
        self.initKind()
    }

    #: Hook for the kind bases (control, decorator, stateful) to initialise their own fields.
    pub fn initKind(self) -> void { }

    pub fn nodeType(self) -> NodeType { return NodeType.UNDEFINED }

    pub fn tick(self) -> NodeStatus { throw LogicError("tick() is not implemented") }

    pub fn halt(self) -> void { self.resetStatus() }

    pub fn name(self) -> str { return self.nodeName }

    pub fn UID(self) -> int { return self.conf.uid }

    pub fn fullPath(self) -> str { return self.conf.path }

    pub fn registrationName(self) -> str { return self.registrationId }

    pub fn config(self) -> NodeConfig { return self.conf }

    pub fn status(self) -> NodeStatus { return self.stat }

    pub fn isHalted(self) -> bool { return self.stat == NodeStatus.IDLE }

    pub fn setRegistrationID(self, id: str) -> void { self.registrationId = id }

    pub fn setWakeUpInstance(self, signal: WakeUpSignal) -> void { self.wakeUp = signal }

    pub fn emitWakeUpSignal(self) -> void {
        let w = self.wakeUp
        if w is not null { w.emitSignal() }
    }

    pub fn requiresWakeUp(self) -> bool { return self.wakeUp is not null }

    pub fn setPreTickFunction(self, cb: fn(TreeNode) -> NodeStatus) -> void { self.preTickCb = cb }

    pub fn setPostTickFunction(self, cb: fn(TreeNode, NodeStatus) -> NodeStatus) -> void {
        self.postTickCb = cb
    }

    #: `cb(timestampNs, node, previous, new)` runs on every status change.
    pub fn subscribeToStatusChange(
        self,
        cb: fn(int, TreeNode, NodeStatus, NodeStatus) -> any
    ) -> Subscription {
        self.subscribers.push(cb)
        return Subscription(self.subscribers, cb)
    }

    pub fn env(self) -> ScriptEnv {
        let bb = self.conf.blackboard
        if bb is null { throw LogicError(f"Node [{self.nodeName}] has no blackboard") }
        return ScriptEnv(bb, self.conf.enums)
    }

    pub fn executeTick(self) -> NodeStatus { return self.coreExecuteTick() }

    #: The tick pipeline shared by every kind: pre-conditions, the tick, post-conditions, then the status change.
    pub fn coreExecuteTick(self) -> NodeStatus {
        var newStatus = self.stat
        let pre = self.checkPreConditions()
        if pre is not null {
            newStatus = pre
        } else {
            var substituted = false
            if self.preTickCb is not null and not isStatusCompleted(self.stat) {
                let override = self.preTickCb(self)
                if isStatusCompleted(override) {
                    substituted = true
                    newStatus = override
                }
            }
            if not substituted {
                try {
                    newStatus = self.tick()
                } catch nested: NodeExecutionError {
                    throw nested
                } catch err: Error {
                    throw NodeExecutionError(
                        self.nodeName,
                        self.conf.path,
                        self.registrationId,
                        err.message
                    )
                }
            }
        }
        if isStatusCompleted(newStatus) { self.checkPostConditions(newStatus) }
        if self.postTickCb is not null {
            let override = self.postTickCb(self, newStatus)
            if isStatusCompleted(override) { newStatus = override }
        }
        if newStatus != NodeStatus.SKIPPED { self.setStatus(newStatus) }
        return newStatus
    }

    pub fn haltNode(self) -> void {
        try {
            self.halt()
        } catch err: Error {
            self.resetStatus()
            throw err
        }
        let script = self.postScripts[0]
        if script is not null { script.run(self.env()) }
    }

    pub fn setStatus(self, newStatus: NodeStatus) -> void {
        if newStatus == NodeStatus.IDLE {
            throw RuntimeError(
                f"Node [{self.nodeName}]: you are not allowed to set manually the status to IDLE. If you know what you are doing (?) use resetStatus() instead."
            )
        }
        let prev = self.stat
        self.stat = newStatus
        if prev != newStatus { self.notifyChange(prev, newStatus) }
    }

    pub fn resetStatus(self) -> void {
        let prev = self.stat
        self.stat = NodeStatus.IDLE
        if prev != NodeStatus.IDLE { self.notifyChange(prev, NodeStatus.IDLE) }
    }

    pub fn notifyChange(self, prev: NodeStatus, now: NodeStatus) -> void {
        let stamp = nowNs()
        for cb in list(self.subscribers) { cb(stamp, self, prev, now) }
    }

    pub fn checkPreConditions(self) -> NodeStatus? {
        let env = self.env()
        for index in 0..6 {
            let script = self.preScripts[index]
            if script is null { continue }
            if self.stat == NodeStatus.IDLE or self.stat == NodeStatus.SKIPPED {
                if index == 0 {
                    if script.runBool(env) { return NodeStatus.FAILURE }
                } elif index == 1 {
                    if script.runBool(env) { return NodeStatus.SUCCESS }
                } elif index == 2 {
                    if script.runBool(env) { return NodeStatus.SKIPPED }
                } elif index == 3 or index == 4 {
                    if not script.runBool(env) { return NodeStatus.SKIPPED }
                } else {
                    script.run(env)
                }
            } elif self.stat == NodeStatus.RUNNING and index == 3 {
                if not script.runBool(env) {
                    self.haltNode()
                    return NodeStatus.SKIPPED
                }
            }
        }
        return null
    }

    pub fn checkPostConditions(self, status: NodeStatus) -> void {
        let env = self.env()
        if status == NodeStatus.SUCCESS {
            let script = self.postScripts[2]
            if script is not null { script.run(env) }
        } elif status == NodeStatus.FAILURE {
            let script = self.postScripts[1]
            if script is not null { script.run(env) }
        }
        let always = self.postScripts[3]
        if always is not null { always.run(env) }
    }

    pub fn getRawPortValue(self, key: str) -> str {
        if self.conf.inputPorts.has(key) { return self.conf.inputPorts[key] }
        if self.conf.outputPorts.has(key) { return self.conf.outputPorts[key] }
        throw LogicError(f"[{key}] not found")
    }

    pub fn modifyPortsRemapping(self, remapping: dict[str, str]) -> void {
        for key in remapping.keys() {
            if self.conf.inputPorts.has(key) { self.conf.inputPorts[key] = remapping[key] }
            if self.conf.outputPorts.has(key) { self.conf.outputPorts[key] = remapping[key] }
        }
    }

    pub fn portType(self, key: str) -> str {
        let manifest = self.conf.manifest
        if manifest is null or not manifest.ports.has(key) { return "" }
        return manifest.ports[key].typeName
    }

    fn parseWithConverter(self, key: str, typeName: str, text: str) -> any {
        let manifest = self.conf.manifest
        if manifest is not null and manifest.ports.has(key) {
            let conv = manifest.ports[key].converter()
            if conv is not null { return conv(text) }
        }
        if typeName == "" or typeName == "any" { return text }
        return convertFromString(typeName, text)
    }

    #: Read an input port with its stamp. `typeName` overrides the port's declared type.
    pub fn getInputStamped(self, key: str, typeName: str = "") -> Result {
        var effective = typeName
        if effective == "" { effective = self.portType(key) }
        var portValue = ""
        if self.conf.inputPorts.has(key) {
            portValue = self.conf.inputPorts[key]
        } else {
            let manifest = self.conf.manifest
            if manifest is null {
                return Result(
                    false,
                    null,
                    f"getInput() of node '{self.fullPath()}' failed because the manifest is nullptr (WTF?) and the key: [{key}] is missing"
                )
            }
            if not manifest.ports.has(key) {
                return Result(
                    false,
                    null,
                    f"getInput() of node '{self.fullPath()}' failed because the manifest doesn't contain the key: [{key}]"
                )
            }
            let info = manifest.ports[key]
            if not info.hasDefault() {
                return Result(
                    false,
                    null,
                    f"getInput() of node '{self.fullPath()}' failed because nor the manifest or the XML contain the key: [{key}]"
                )
            }
            if info.defaultValue is str {
                portValue = info.defaultValue
            } else {
                return Result(true, info.defaultValue)
            }
        }
        let bbKey = getRemappedKey(key, portValue)
        try {
            if bbKey is null {
                return Result(true, self.parseWithConverter(key, effective, portValue))
            }
            let bb = self.conf.blackboard
            if bb is null {
                return Result(false, null, "getInput(): trying to access an invalid Blackboard")
            }
            let entry = bb.getEntry(bbKey)
            if entry is not null and entry.value is not null {
                var value = entry.value
                if value is str and effective != "str" and effective != "" and effective != "any" {
                    value = self.parseWithConverter(key, effective, value)
                } else {
                    value = castValue(effective, value)
                }
                let out = Result(true, value)
                out.sequenceId = entry.sequenceId
                out.stamp = entry.stamp
                return out
            }
            return Result(
                false,
                null,
                f"getInput() failed because it was unable to find the key [{key}] remapped to [{bbKey}]"
            )
        } catch err: Error {
            if bbKey is null { return Result(false, null, f"getInput(): {err.message}") }
            return Result(false, null, err.message)
        }
    }

    pub fn getInput(self, key: str, typeName: str = "") -> Result {
        return self.getInputStamped(key, typeName)
    }

    #: The value of an input port; throws RuntimeError when it can not be read.
    pub fn input(self, key: str, typeName: str = "") -> any {
        let res = self.getInputStamped(key, typeName)
        if not res.ok { throw RuntimeError(res.error) }
        return res.value
    }

    #: The value of an input port, or `fallback` when it can not be read.
    pub fn inputOr(self, key: str, fallback: any, typeName: str = "") -> any {
        let res = self.getInputStamped(key, typeName)
        return if res.ok { res.value } else { fallback }
    }

    pub fn setOutput(self, key: str, value: any) -> Result {
        let bb = self.conf.blackboard
        if bb is null {
            return Result(
                false,
                null,
                "setOutput() failed: trying to access a Blackboard(BB) entry, but BB is invalid"
            )
        }
        if not self.conf.outputPorts.has(key) {
            return Result(
                false,
                null,
                f"setOutput() failed: NodeConfig::output_ports does not contain the key: [{key}]"
            )
        }
        let remapped = self.conf.outputPorts[key]
        if remapped == "{=}" or remapped == "=" {
            bb.set(key, value)
            return Result(true)
        }
        let stripped = stripBlackboardPointer(remapped)
        if stripped == "" {
            return Result(false, null, "setOutput requires a blackboard pointer. Use {}")
        }
        bb.set(stripped, value)
        return Result(true)
    }

    #: Subscribe to writes of the blackboard entry behind an input port.
    pub fn subscribeToInputPort(self, key: str, cb: fn() -> any) -> Subscription? {
        let manifest = self.conf.manifest
        var info: PortInfo? = null
        if manifest is not null {
            if not manifest.ports.has(key) or
                manifest.ports[key].direction() == PortDirection.OUTPUT {
                throw LogicError(f"subscribeToInputPort(): not an input port [{key}]")
            }
            info = manifest.ports[key]
        }
        var mapping = ""
        if self.conf.inputPorts.has(key) {
            mapping = self.conf.inputPorts[key]
        } elif info is not null and info.hasDefault() {
            if not info.defaultValue is str { return null }
            mapping = info.defaultValue
        } else {
            throw LogicError(f"subscribeToInputPort(): missing input [{key}]")
        }
        let bbKey = getRemappedKey(key, mapping)
        if bbKey is null { return null }
        let bb = self.conf.blackboard
        if bb is null { throw LogicError("subscribeToInputPort(): invalid blackboard") }
        if info is not null and bb.getEntry(bbKey) is null { bb.createEntry(bbKey, info) }
        return bb.subscribeToEntry(bbKey, cb)
    }
}

#: Base of leaf nodes.
pub class LeafNode extends TreeNode { }

#: Base of action leaves.
pub class ActionNodeBase extends LeafNode {
    pub fn nodeType(self) -> NodeType { return NodeType.ACTION }
}

#: An action that finishes within the tick; returning RUNNING is an error.
pub class SyncActionNode extends ActionNodeBase {
    pub fn executeTick(self) -> NodeStatus {
        let result = self.coreExecuteTick()
        if result == NodeStatus.RUNNING {
            throw LogicError("SyncActionNode MUST never return RUNNING")
        }
        return result
    }

    pub fn halt(self) -> void { self.resetStatus() }
}

#: A sync action built from a function `fn(node) -> NodeStatus`.
pub class SimpleActionNode extends SyncActionNode {
    pub var functor: fn(TreeNode) -> NodeStatus

    pub fn init(self, name: str, functor: fn(TreeNode) -> NodeStatus, config: NodeConfig) {
        self.setup(name, config)
        self.functor = functor
    }

    pub fn tick(self) -> NodeStatus { return self.functor(self) }
}

#: An action spread over ticks: `onStart` on the first tick, `onRunning` on the next ones, `onHalted` on halt.
pub class StatefulActionNode extends ActionNodeBase {
    pub var haltRequested: bool

    pub fn initKind(self) -> void { self.haltRequested = false }

    pub fn onStart(self) -> NodeStatus { throw LogicError("onStart() is not implemented") }

    pub fn onRunning(self) -> NodeStatus { throw LogicError("onRunning() is not implemented") }

    pub fn onHalted(self) -> void { }

    pub fn isHaltRequested(self) -> bool { return self.haltRequested }

    pub fn tick(self) -> NodeStatus {
        let prev = self.status()
        if prev == NodeStatus.IDLE {
            let started = self.onStart()
            if started == NodeStatus.IDLE {
                throw LogicError("StatefulActionNode::onStart() must not return IDLE")
            }
            return started
        }
        if prev == NodeStatus.RUNNING {
            let running = self.onRunning()
            if running == NodeStatus.IDLE {
                throw LogicError("StatefulActionNode::onRunning() must not return IDLE")
            }
            return running
        }
        return prev
    }

    pub fn halt(self) -> void {
        self.haltRequested = true
        if self.status() == NodeStatus.RUNNING { self.onHalted() }
        self.resetStatus()
    }
}

#: Base of condition leaves.
pub class ConditionNode extends LeafNode {
    pub fn nodeType(self) -> NodeType { return NodeType.CONDITION }

    pub fn halt(self) -> void { self.resetStatus() }
}

#: A condition built from a function `fn(node) -> NodeStatus`.
pub class SimpleConditionNode extends ConditionNode {
    pub var functor: fn(TreeNode) -> NodeStatus

    pub fn init(self, name: str, functor: fn(TreeNode) -> NodeStatus, config: NodeConfig) {
        self.setup(name, config)
        self.functor = functor
    }

    pub fn tick(self) -> NodeStatus { return self.functor(self) }
}

#: Base of nodes with several children.
pub class ControlNode extends TreeNode {
    pub var childNodes: list[TreeNode]

    pub fn initKind(self) -> void { self.childNodes = [] }

    pub fn nodeType(self) -> NodeType { return NodeType.CONTROL }

    pub fn addChild(self, child: TreeNode) -> void { self.childNodes.push(child) }

    pub fn childrenCount(self) -> int { return self.childNodes.len() }

    pub fn children(self) -> list[TreeNode] { return self.childNodes }

    pub fn halt(self) -> void { self.haltControl() }

    #: What a control's halt does: halt running children, reset them, reset itself.
    pub fn haltControl(self) -> void {
        self.resetChildren()
        self.resetStatus()
    }

    pub fn resetChildren(self) -> void {
        for child in self.childNodes {
            if child.status() == NodeStatus.RUNNING { child.haltNode() }
            child.resetStatus()
        }
    }

    pub fn haltChild(self, i: int) -> void {
        let child = self.childNodes[i]
        if child.status() == NodeStatus.RUNNING { child.haltNode() }
        child.resetStatus()
    }

    pub fn haltChildren(self, first: int = 0) -> void {
        for i in first..self.childNodes.len() { self.haltChild(i) }
    }
}

#: Base of nodes with exactly one child.
pub class DecoratorNode extends TreeNode {
    pub var childNode: TreeNode?

    pub fn initKind(self) -> void { self.childNode = null }

    pub fn nodeType(self) -> NodeType { return NodeType.DECORATOR }

    pub fn setChild(self, child: TreeNode) -> void {
        if self.childNode is not null {
            throw LogicError(f"Decorator [{self.nodeName}] has already a child assigned")
        }
        self.childNode = child
    }

    pub fn child(self) -> TreeNode? { return self.childNode }

    pub fn halt(self) -> void { self.haltDecorator() }

    pub fn haltDecorator(self) -> void {
        self.resetChild()
        self.resetStatus()
    }

    pub fn haltChild(self) -> void { self.resetChild() }

    pub fn resetChild(self) -> void {
        let c = self.childNode
        if c is null { return }
        if c.status() == NodeStatus.RUNNING { c.haltNode() }
        c.resetStatus()
    }

    pub fn executeTick(self) -> NodeStatus {
        let result = self.coreExecuteTick()
        if result != NodeStatus.RUNNING {
            let c = self.childNode
            if c is not null {
                let cs = c.status()
                if cs == NodeStatus.SUCCESS or cs == NodeStatus.FAILURE { c.resetStatus() }
            }
        }
        return result
    }
}

#: A decorator built from a function `fn(childStatus, node) -> NodeStatus`.
pub class SimpleDecoratorNode extends DecoratorNode {
    pub var functor: fn(NodeStatus, TreeNode) -> NodeStatus

    pub fn init(
        self,
        name: str,
        functor: fn(NodeStatus, TreeNode) -> NodeStatus,
        config: NodeConfig
    ) {
        self.setup(name, config)
        self.functor = functor
    }

    pub fn tick(self) -> NodeStatus { return self.functor(self.childNode.executeTick(), self) }
}

#: Visit a node and everything below it, depth first.
pub fn applyRecursiveVisitor(node: TreeNode, visitor: fn(TreeNode) -> any) -> void {
    visitor(node)
    if node is ControlNode {
        for child in node.children() { applyRecursiveVisitor(child, visitor) }
    } elif node is DecoratorNode {
        let c = node.child()
        if c is not null { applyRecursiveVisitor(c, visitor) }
    }
}

#: Indented node names, as upstream's printTreeRecursively writes them.
pub fn treeToText(top: TreeNode?) -> str {
    if top is null { return "----------------\n!nullptr!\n----------------" }
    let root: TreeNode = top
    var lines: list[str] = ["----------------"]
    fn walk(indent: int, node: TreeNode) -> void {
        lines.push("   ".repeat(indent) + node.name())
        if node is ControlNode {
            for child in node.children() { walk(indent + 1, child) }
        } elif node is DecoratorNode {
            let c = node.child()
            if c is not null { walk(indent + 1, c) }
        }
    }
    walk(0, root)
    lines.push("----------------")
    return "\n".join(lines)
}

pub fn statusText(status: NodeStatus) -> str { return statusName(status) }
