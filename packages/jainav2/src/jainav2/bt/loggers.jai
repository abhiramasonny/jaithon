#: Status-change loggers: a base class, the stdout logger (upstream's StdCoutLogger format) and a trace recorder for tests.
from jainav2.bt.types import NodeStatus, statusName
from jainav2.bt.blackboard import Subscription
from jainav2.bt.node import TreeNode, applyRecursiveVisitor
from jainav2.bt.tree import Tree

#: Subscribes to every node of a tree. Subclasses override `callback(timestampNs, node, prev, status)`.
pub class StatusChangeLogger {
    pub var enabledFlag: bool
    pub var showTransitionToIdle: bool
    pub var subscriptions: list[Subscription]
    pub var firstTimestamp: int

    pub fn init(self, tree: Tree? = null) {
        self.setupLogger()
        if tree is not null { self.subscribeToTree(tree) }
    }

    pub fn setupLogger(self) -> void {
        self.enabledFlag = true
        self.showTransitionToIdle = true
        self.subscriptions = []
        self.firstTimestamp = 0
    }

    pub fn setEnabled(self, enabled: bool) -> void { self.enabledFlag = enabled }

    pub fn enableTransitionToIdle(self, enable: bool) -> void { self.showTransitionToIdle = enable }

    pub fn subscribeToTree(self, tree: Tree) -> void {
        let me = self
        tree.applyVisitor(fn(node: TreeNode) -> any {
            me.subscriptions.push(node.subscribeToStatusChange(fn(ts: int, n: TreeNode, prev: NodeStatus, now: NodeStatus) -> any {
                me.handleStatusChange(ts, n, prev, now)
            }))
        })
    }

    pub fn unsubscribeFromTree(self) -> void {
        for sub in self.subscriptions { sub.cancel() }
        self.subscriptions = []
    }

    pub fn handleStatusChange(
        self,
        ts: int,
        node: TreeNode,
        prev: NodeStatus,
        now: NodeStatus
    ) -> void {
        if self.enabledFlag and (now != NodeStatus.IDLE or self.showTransitionToIdle) {
            self.callback(ts - self.firstTimestamp, node, prev, now)
        }
    }

    pub fn callback(self, ts: int, node: TreeNode, prev: NodeStatus, now: NodeStatus) -> void { }

    pub fn flush(self) -> void { }
}

#: Prints `[seconds]: name  PREV -> NEW` for every status change.
pub class StdCoutLogger extends StatusChangeLogger {
    pub fn init(self, tree: Tree) {
        self.setupLogger()
        self.subscribeToTree(tree)
    }

    pub fn line(self, ts: int, node: TreeNode, prev: NodeStatus, now: NodeStatus) -> str {
        let pad = 25 - node.name().len()
        let spaces = " ".repeat(if pad > 0 { pad } else { 0 })
        let seconds = float(ts) / 1000000000.0
        return f"[{seconds:.3f}]: {node.name()}{spaces} {statusName(prev)} -> {statusName(now)}"
    }

    pub fn callback(self, ts: int, node: TreeNode, prev: NodeStatus, now: NodeStatus) -> void {
        print(self.line(ts, node, prev, now))
    }
}

#: One recorded status change.
pub class TraceEvent {
    pub var timestamp: int
    pub var uid: int
    pub var nodeName: str
    pub var prev: NodeStatus
    pub var status: NodeStatus

    pub fn init(
        self,
        timestamp: int,
        uid: int,
        nodeName: str,
        prev: NodeStatus,
        status: NodeStatus
    ) {
        self.timestamp = timestamp
        self.uid = uid
        self.nodeName = nodeName
        self.prev = prev
        self.status = status
    }
}

#: Records `(timestamp, uid, name, prev, status)` for every status change, for tests.
pub class TraceLogger extends StatusChangeLogger {
    pub var events: list[TraceEvent]

    pub fn init(self, tree: Tree) {
        self.setupLogger()
        self.events = []
        self.subscribeToTree(tree)
    }

    pub fn callback(self, ts: int, node: TreeNode, prev: NodeStatus, now: NodeStatus) -> void {
        self.events.push(TraceEvent(ts, node.UID(), node.name(), prev, now))
    }

    pub fn clear(self) -> void { self.events = [] }
}
