#: Timing nodes: Delay, Timeout and Sleep.
#: Difference from upstream: BehaviorTree.CPP runs a timer thread that flips a flag and emits the wake-up signal when the
#: time is up. Here there are no threads: each node stores a deadline on the injectable clock (clock.jai), checks it on
#: its next tick, and registers the deadline with the tree's wake-up signal so `tickWhileRunning` sleeps exactly until
#: it instead of busy-spinning. The first tick of a node never sees an expired timer, as with upstream's thread.
from jainav2.bt.types import NodeStatus, RuntimeError, PortInfo, InputPort, ports, isStatusCompleted
from jainav2.bt.node import DecoratorNode, StatefulActionNode, NodeConfig
from jainav2.bt.clock import nowNs

fn armTimer(node: DecoratorNode, deadline: int) -> int {
    let w = node.wakeUp
    if w is null { return 0 }
    return w.schedule(deadline)
}

fn disarmTimer(node: DecoratorNode, id: int) -> void {
    let w = node.wakeUp
    if w is not null and id != 0 { w.cancel(id) }
}

#: Ticks the child after `delay_msec` milliseconds.
pub class DelayNode extends DecoratorNode {
    pub var started: bool
    pub var deadline: int
    pub var timerId: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.started = false
        self.deadline = 0
        self.timerId = 0
        self.registrationId = "Delay"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort("uint", "delay_msec", null, "Tick the child after a few milliseconds")
        )
    }

    pub fn halt(self) -> void {
        self.started = false
        disarmTimer(self, self.timerId)
        self.timerId = 0
        self.haltDecorator()
    }

    pub fn tick(self) -> NodeStatus {
        let msec = self.getInput("delay_msec")
        if not msec.ok { throw RuntimeError("Missing parameter [delay_msec] in DelayNode") }
        if not self.started {
            self.started = true
            self.setStatus(NodeStatus.RUNNING)
            self.deadline = nowNs() + msec.value * 1000000
            self.timerId = armTimer(self, self.deadline)
            return NodeStatus.RUNNING
        }
        if nowNs() >= self.deadline {
            let result = self.childNode.executeTick()
            if isStatusCompleted(result) {
                self.started = false
                self.resetChild()
            }
            return result
        }
        return NodeStatus.RUNNING
    }
}

#: Halts the child and fails when it is still running after `msec` milliseconds (0 disables the timeout).
pub class TimeoutNode extends DecoratorNode {
    pub var started: bool
    pub var childHalted: bool
    pub var deadline: int
    pub var limited: bool
    pub var timerId: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.started = false
        self.childHalted = false
        self.deadline = 0
        self.limited = false
        self.timerId = 0
        self.registrationId = "Timeout"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(
            InputPort(
                "uint",
                "msec",
                null,
                "After a certain amount of time, halt() the child if it is still running."
            )
        )
    }

    pub fn halt(self) -> void {
        self.started = false
        disarmTimer(self, self.timerId)
        self.timerId = 0
        self.haltDecorator()
    }

    pub fn tick(self) -> NodeStatus {
        let msec = self.getInput("msec")
        if not msec.ok { throw RuntimeError("Missing parameter [msec] in TimeoutNode") }
        var first = false
        if not self.started {
            first = true
            self.started = true
            self.setStatus(NodeStatus.RUNNING)
            self.childHalted = false
            self.limited = msec.value > 0
            if self.limited {
                self.deadline = nowNs() + msec.value * 1000000
                self.timerId = armTimer(self, self.deadline)
            }
        }
        if not first and
            self.limited and
            nowNs() >= self.deadline and
            self.childNode.status() == NodeStatus.RUNNING {
            self.childHalted = true
            self.haltChild()
        }
        if self.childHalted {
            self.started = false
            return NodeStatus.FAILURE
        }
        let result = self.childNode.executeTick()
        if isStatusCompleted(result) {
            self.started = false
            disarmTimer(self, self.timerId)
            self.timerId = 0
            self.resetChild()
        }
        return result
    }
}

#: Returns RUNNING for `msec` milliseconds, then SUCCESS.
pub class SleepNode extends StatefulActionNode {
    pub var deadline: int
    pub var timerId: int
    pub var waiting: bool

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.deadline = 0
        self.timerId = 0
        self.waiting = false
        self.registrationId = "Sleep"
    }

    pub static fn providedPorts() -> dict[str, PortInfo] {
        return ports(InputPort("uint", "msec"))
    }

    pub fn onStart(self) -> NodeStatus {
        let msec = self.getInput("msec")
        if not msec.ok { throw RuntimeError("Missing parameter [msec] in SleepNode") }
        if msec.value <= 0 { return NodeStatus.SUCCESS }
        self.setStatus(NodeStatus.RUNNING)
        self.waiting = true
        self.deadline = nowNs() + msec.value * 1000000
        let w = self.wakeUp
        if w is not null { self.timerId = w.schedule(self.deadline) }
        return NodeStatus.RUNNING
    }

    pub fn onRunning(self) -> NodeStatus {
        if self.waiting and nowNs() >= self.deadline { self.waiting = false }
        return if self.waiting { NodeStatus.RUNNING } else { NodeStatus.SUCCESS }
    }

    pub fn onHalted(self) -> void {
        self.waiting = false
        let w = self.wakeUp
        if w is not null and self.timerId != 0 { w.cancel(self.timerId) }
        self.timerId = 0
    }
}
