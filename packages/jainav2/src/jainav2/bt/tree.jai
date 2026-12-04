#: A instantiated behavior tree: its subtrees, blackboards, wake-up signal, and the tick loops.
from jainav2.bt.types import NodeStatus, RuntimeError
from jainav2.bt.blackboard import Blackboard
from jainav2.bt.node import TreeNode, TreeNodeManifest, applyRecursiveVisitor
from jainav2.bt.clock import WakeUpSignal

#: One tree definition instantiated inside a `Tree`: the main tree or one `<SubTree>` instance.
pub class Subtree {
    pub var nodes: list[TreeNode]
    pub var blackboard: Blackboard
    pub var instanceName: str
    pub var treeId: str

    pub fn init(self, blackboard: Blackboard, instanceName: str, treeId: str) {
        self.nodes = []
        self.blackboard = blackboard
        self.instanceName = instanceName
        self.treeId = treeId
    }
}

#: The result of `createTree`: the main tree first, then every subtree instance.
pub class Tree {
    pub var subtrees: list[Subtree]
    pub var manifests: dict[str, TreeNodeManifest]
    pub var wakeUp: WakeUpSignal?
    pub var uidCounter: int

    pub fn init(self) {
        self.subtrees = []
        self.manifests = {}
        self.wakeUp = null
        self.uidCounter = 0
    }

    pub fn getUID(self) -> int {
        if self.uidCounter == 65535 {
            throw RuntimeError(
                "Tree::getUID(): too many nodes, a tree can't have more than 65535 nodes"
            )
        }
        self.uidCounter += 1
        return self.uidCounter
    }

    pub fn initialize(self) -> void {
        let signal = WakeUpSignal()
        self.wakeUp = signal
        for sub in self.subtrees {
            for node in sub.nodes { node.setWakeUpInstance(signal) }
        }
    }

    pub fn rootNode(self) -> TreeNode? {
        if self.subtrees.len() == 0 { return null }
        let nodes = self.subtrees[0].nodes
        if nodes.len() == 0 { return null }
        return nodes[0]
    }

    #: The root node; throws when the tree is empty.
    pub fn root(self) -> TreeNode {
        let node = self.rootNode()
        if node is null { throw RuntimeError("Empty Tree") }
        return node
    }

    pub fn rootBlackboard(self) -> Blackboard {
        if self.subtrees.len() == 0 { throw RuntimeError("Empty Tree") }
        return self.subtrees[0].blackboard
    }

    pub fn applyVisitor(self, visitor: fn(TreeNode) -> any) -> void {
        let root = self.rootNode()
        if root is not null { applyRecursiveVisitor(root, visitor) }
    }

    #: Halt every node, reset the root and wake `tickWhileRunning`.
    pub fn haltTree(self) -> void {
        let root = self.rootNode()
        if root is null { return }
        root.haltNode()
        applyRecursiveVisitor(root, fn(node: TreeNode) -> any { node.haltNode() })
        root.resetStatus()
        let w = self.wakeUp
        if w is not null { w.emitSignal() }
    }

    #: Wait up to `ms` milliseconds for the wake-up signal; true if it fired.
    pub fn sleep(self, ms: int) -> bool { return self.wakeUp.waitFor(ms) }

    pub fn emitWakeUpSignal(self) -> void { self.wakeUp.emitSignal() }

    pub fn tickExactlyOnce(self) -> NodeStatus { return self.tickRoot("exactly", 0) }

    #: One tick, repeated while the tree asked to be woken up.
    pub fn tickOnce(self) -> NodeStatus { return self.tickRoot("once", 0) }

    #: Tick until the tree is no longer RUNNING, sleeping `sleepMs` between ticks (or until woken up).
    pub fn tickWhileRunning(self, sleepMs: int = 10) -> NodeStatus {
        return self.tickRoot("while", sleepMs)
    }

    pub fn tickRoot(self, opt: str, sleepMs: int) -> NodeStatus {
        var status = NodeStatus.IDLE
        if self.wakeUp is null { self.initialize() }
        let root = self.rootNode()
        if root is null { throw RuntimeError("Empty Tree") }
        while status == NodeStatus.IDLE or opt == "while" and status == NodeStatus.RUNNING {
            status = root.executeTick()
            while opt != "exactly" and
                not self.isHalted(status, root) and
                status == NodeStatus.RUNNING and
                self.wakeUp.waitFor(0) {
                status = root.executeTick()
            }
            if status == NodeStatus.SUCCESS or status == NodeStatus.FAILURE { root.resetStatus() }
            if status == NodeStatus.RUNNING and sleepMs > 0 { self.sleep(sleepMs) }
            if self.isHalted(status, root) { return NodeStatus.IDLE }
        }
        return status
    }

    fn isHalted(self, status: NodeStatus, root: TreeNode) -> bool {
        return status == NodeStatus.RUNNING and root.status() == NodeStatus.IDLE
    }
}
