#: Deterministic leaf nodes shared by the BT tests; the same set is implemented in tools/oracle/bt/trace.cpp.
from jainav2.bt.mod import StatefulActionNode, SyncActionNode, ConditionNode, NodeConfig, NodeStatus, PortInfo
from jainav2.bt.mod import InputPort, OutputPort, ports, BehaviorTreeFactory, NodeType, TreeNode

fn splitPlan(plan: str) -> list[str] {
    let parts = plan.split(",")
    if parts.len() == 1 and parts[0] == "" { return ["S"] }
    return parts
}

fn tokenStatus(token: str) -> NodeStatus {
    if token == "R" { return NodeStatus.RUNNING }
    if token == "F" { return NodeStatus.FAILURE }
    if token == "K" { return NodeStatus.SKIPPED }
    return NodeStatus.SUCCESS
}

fn pick(plan: list[str], index: int) -> NodeStatus {
    return tokenStatus(plan[if index < plan.len() { index } else { plan.len() - 1 }])
}

#: Stateful action that follows `plan` (R running, S success, F failure, K skipped), restarting on each activation.
pub class Plan extends StatefulActionNode {
    pub var idx: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.idx = 0
    }

    pub fn onStart(self) -> NodeStatus {
        self.idx = 0
        return self.current()
    }

    pub fn onRunning(self) -> NodeStatus {
        self.idx += 1
        return self.current()
    }

    pub fn onHalted(self) -> void { }

    pub fn current(self) -> NodeStatus { return pick(splitPlan(self.input("plan")), self.idx) }
}

#: Sync action that returns the next token of `plan` on every tick (the last one repeats).
pub class Step extends SyncActionNode {
    pub var count: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.count = 0
    }

    pub fn tick(self) -> NodeStatus {
        let status = pick(splitPlan(self.input("plan")), self.count)
        self.count += 1
        return status
    }
}

#: Condition that returns the next token of `plan` on every tick (the last one repeats).
pub class Cond extends ConditionNode {
    pub var count: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.count = 0
    }

    pub fn tick(self) -> NodeStatus {
        let status = pick(splitPlan(self.input("plan")), self.count)
        self.count += 1
        return status
    }
}

#: Stateful action that stays RUNNING until halted.
pub class Hold extends StatefulActionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn onStart(self) -> NodeStatus { return NodeStatus.RUNNING }

    pub fn onRunning(self) -> NodeStatus { return NodeStatus.RUNNING }
}

#: Echoes `message` to `echo`; fails when the message can not be read (like upstream's PrintToConsole sample).
pub class Say extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus {
        let message = self.getInput("message")
        if not message.ok { return NodeStatus.FAILURE }
        self.setOutput("echo", message.value)
        return NodeStatus.SUCCESS
    }
}

pub class Counter extends SyncActionNode {
    pub var count: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.count = 0
    }

    pub fn tick(self) -> NodeStatus {
        self.count += 1
        self.setOutput("value", self.count)
        return NodeStatus.SUCCESS
    }
}

pub class AddInts extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus {
        let a = self.getInput("a")
        let b = self.getInput("b")
        if not a.ok or not b.ok { return NodeStatus.FAILURE }
        self.setOutput("sum", a.value + b.value)
        return NodeStatus.SUCCESS
    }
}

pub class CheckInt extends ConditionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus {
        let v = self.getInput("value")
        let e = self.getInput("expected")
        if not v.ok or not e.ok { return NodeStatus.FAILURE }
        return if v.value == e.value { NodeStatus.SUCCESS } else { NodeStatus.FAILURE }
    }
}

pub class Concat extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus {
        let a = self.getInput("a")
        let b = self.getInput("b")
        if not a.ok or not b.ok { return NodeStatus.FAILURE }
        self.setOutput("out", a.value + b.value)
        return NodeStatus.SUCCESS
    }
}

pub class SumList extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus {
        let values = self.getInput("values")
        if not values.ok { return NodeStatus.FAILURE }
        var total = 0
        for v in values.value { total += v }
        self.setOutput("total", total)
        return NodeStatus.SUCCESS
    }
}

pub class Scale extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus {
        let x = self.getInput("x")
        let k = self.getInput("k")
        if not x.ok or not k.ok { return NodeStatus.FAILURE }
        self.setOutput("y", x.value * k.value)
        return NodeStatus.SUCCESS
    }
}

pub class Toggle extends SyncActionNode {
    pub var state: bool

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.state = false
    }

    pub fn tick(self) -> NodeStatus {
        self.state = not self.state
        self.setOutput("flag", self.state)
        return NodeStatus.SUCCESS
    }
}

#: A factory with the builtin nodes, the leaves above and the enums RED, GREEN, BLUE, like the oracle's.
pub fn leafFactory() -> BehaviorTreeFactory {
    let f = BehaviorTreeFactory()
    let A = NodeType.ACTION
    let planPorts = ports(InputPort("str", "plan", "S"))
    f.registerNodeType("Plan", A, planPorts, fn(n: str, c: NodeConfig) -> TreeNode {
        return Plan(n, c)
    })
    f.registerNodeType("Step", A, planPorts, fn(n: str, c: NodeConfig) -> TreeNode {
        return Step(n, c)
    })
    f.registerNodeType("Cond", NodeType.CONDITION, planPorts, fn(n: str, c: NodeConfig) -> TreeNode {
        return Cond(n, c)
    })
    f.registerNodeType("Hold", A, {}, fn(n: str, c: NodeConfig) -> TreeNode { return Hold(n, c) })
    f.registerNodeType("Say", A, ports(InputPort("str", "message"), OutputPort("str", "echo")), fn(n: str, c: NodeConfig) -> TreeNode {
        return Say(n, c)
    })
    f.registerNodeType("Counter", A, ports(OutputPort("int", "value")), fn(n: str, c: NodeConfig) -> TreeNode {
        return Counter(n, c)
    })
    f.registerNodeType("AddInts", A, ports(InputPort("int", "a"), InputPort("int", "b", 10, "second operand"), OutputPort("int", "sum")), fn(n: str, c: NodeConfig) -> TreeNode {
        return AddInts(n, c)
    })
    f.registerNodeType("CheckInt", NodeType.CONDITION, ports(InputPort("int", "value"), InputPort("int", "expected", 0)), fn(n: str, c: NodeConfig) -> TreeNode {
        return CheckInt(n, c)
    })
    f.registerNodeType("Concat", A, ports(InputPort("str", "a"), InputPort("str", "b", "-"), OutputPort("str", "out")), fn(n: str, c: NodeConfig) -> TreeNode {
        return Concat(n, c)
    })
    f.registerNodeType("SumList", A, ports(InputPort("list[int]", "values"), OutputPort("int", "total")), fn(n: str, c: NodeConfig) -> TreeNode {
        return SumList(n, c)
    })
    f.registerNodeType("Scale", A, ports(InputPort("float", "x"), InputPort("float", "k", 2.0, "factor"), OutputPort("float", "y")), fn(n: str, c: NodeConfig) -> TreeNode {
        return Scale(n, c)
    })
    f.registerNodeType("Toggle", A, ports(OutputPort("bool", "flag")), fn(n: str, c: NodeConfig) -> TreeNode {
        return Toggle(n, c)
    })
    f.registerScriptingEnum("RED", 0)
    f.registerScriptingEnum("GREEN", 1)
    f.registerScriptingEnum("BLUE", 2)
    return f
}
