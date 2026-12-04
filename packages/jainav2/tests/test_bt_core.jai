#: Control, decorator and leaf semantics, ported from BehaviorTree.CPP's gtest_sequence, gtest_fallback, gtest_reactive,
#: gtest_parallel, gtest_decorator, gtest_switch, gtest_if_then_else, gtest_while_do_else, gtest_skipping,
#: gtest_preconditions, gtest_postconditions, gtest_wakeup, gtest_loop, gtest_updates and gtest_loggers.
from jainav2.bt.mod import BehaviorTreeFactory, NodeStatus, NodeType, NodeConfig, TreeNode, StatefulActionNode, Tree
from jainav2.bt.mod import LogicError, RuntimeError, NodeExecutionError, TraceLogger, ManualClock, setClock, Clock
from jainav2.bt.mod import InputPort, OutputPort, ports, TestNode, TestNodeConfig, statusName, treeToText, Blackboard
from std.test import assert_eq, assert_true, assert_false, assert_throws
from std.time import monotonic_ns
from .test_bt_leaves import leafFactory

fn xml(body: str) -> str {
    return f"<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\">{body}</BehaviorTree></root>"
}

fn build(body: str) -> Tree { return leafFactory().createTreeFromText(xml(body)) }

fn rootStatuses(tree: Tree, count: int) -> list[str] {
    var out: list[str] = []
    for _i in 0..count { out.push(statusName(tree.tickOnce())) }
    return out
}

class Probe extends StatefulActionNode {
    pub var plan: list[str]
    pub var idx: int
    pub var starts: int
    pub var runs: int
    pub var halts: int

    pub fn init(self, name: str, config: NodeConfig) {
        self.setup(name, config)
        self.plan = ["S"]
        self.idx = 0
        self.starts = 0
        self.runs = 0
        self.halts = 0
    }

    pub fn answer(self) -> NodeStatus {
        let token = self.plan[if self.idx < self.plan.len() {
            self.idx
        } else {
            self.plan.len() - 1
        }]
        if token == "R" { return NodeStatus.RUNNING }
        if token == "F" { return NodeStatus.FAILURE }
        return NodeStatus.SUCCESS
    }

    pub fn onStart(self) -> NodeStatus {
        self.starts += 1
        self.idx = 0
        return self.answer()
    }

    pub fn onRunning(self) -> NodeStatus {
        self.runs += 1
        self.idx += 1
        return self.answer()
    }

    pub fn onHalted(self) -> void { self.halts += 1 }
}

class Rig {
    pub var factory: BehaviorTreeFactory
    pub var probes: dict[str, Probe]
    pub var ticks: dict[str, int]

    pub fn init(self) {
        self.factory = leafFactory()
        self.probes = {}
        self.ticks = {}
    }

    pub fn probe(self, id: str, plan: list[str]) -> void {
        let rig = self
        self.factory.registerNodeType(id, NodeType.ACTION, {}, fn(n: str, c: NodeConfig) -> TreeNode {
            let p = Probe(n, c)
            p.plan = plan
            rig.probes[id] = p
            return p
        })
    }

    pub fn counted(self, id: str, plan: list[str]) -> void {
        let rig = self
        var index = 0
        rig.ticks[id] = 0
        self.factory.registerSimpleAction(id, fn(node: TreeNode) -> NodeStatus {
            rig.ticks[id] += 1
            let token = plan[if index < plan.len() {
                index
            } else {
                plan.len() - 1
            }]
            index += 1
            if token == "F" {
                return NodeStatus.FAILURE
            }
            if token == "K" {
                return NodeStatus.SKIPPED
            }
            return NodeStatus.SUCCESS
        })
    }

    pub fn tree(self, body: str) -> Tree { return self.factory.createTreeFromText(xml(body)) }
}

fn test_sequence_runs_children_in_order_gtest_sequence() -> void {
    let tree = build("<Sequence><Step plan=\"S\"/><Step plan=\"S\"/><Step plan=\"S\"/></Sequence>")
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.rootNode().status(), NodeStatus.IDLE)
}

fn test_sequence_resumes_at_running_child_gtest_sequence() -> void {
    let rig = Rig()
    rig.counted("A", ["S"])
    rig.counted("B", ["S"])
    rig.probe("P", ["R", "R", "S"])
    let tree = rig.tree("<Sequence><A/><P/><B/></Sequence>")
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "SUCCESS"])
    assert_eq(rig.ticks["A"], 1)
    assert_eq(rig.ticks["B"], 1)
    assert_eq(rig.probes["P"].starts, 1)
    assert_eq(rig.probes["P"].runs, 2)
}

fn test_sequence_failure_restarts_from_first_child_gtest_sequence() -> void {
    let rig = Rig()
    rig.counted("A", ["S"])
    rig.counted("B", ["F", "S"])
    let tree = rig.tree("<Sequence><A/><B/></Sequence>")
    assert_eq(rootStatuses(tree, 2), ["FAILURE", "SUCCESS"])
    assert_eq(rig.ticks["A"], 2)
}

fn test_sequence_all_children_skipped_is_skipped_gtest_skipping() -> void {
    let tree = build("<Sequence><Step _skipIf=\"true\"/><Step _skipIf=\"true\"/></Sequence>")
    assert_eq(tree.tickOnce(), NodeStatus.SKIPPED)
    let mixed = build("<Sequence><Step _skipIf=\"true\"/><Step plan=\"S\"/></Sequence>")
    assert_eq(mixed.tickOnce(), NodeStatus.SUCCESS)
}

fn test_fallback_stops_at_first_success_gtest_fallback() -> void {
    let rig = Rig()
    rig.counted("A", ["F"])
    rig.counted("B", ["S"])
    rig.counted("C", ["S"])
    let tree = rig.tree("<Fallback><A/><B/><C/></Fallback>")
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(rig.ticks["C"], 0)
}

fn test_fallback_all_fail_and_running_gtest_fallback() -> void {
    let failing = build("<Fallback><Step plan=\"F\"/><Step plan=\"F\"/></Fallback>")
    assert_eq(failing.tickOnce(), NodeStatus.FAILURE)
    let running = build("<Fallback><Step plan=\"F\"/><Plan plan=\"R,S\"/></Fallback>")
    assert_eq(rootStatuses(running, 2), ["RUNNING", "SUCCESS"])
}

fn test_reactive_sequence_reticks_condition_and_halts_child_gtest_reactive() -> void {
    let rig = Rig()
    rig.probe("P", ["R", "R", "R", "R"])
    let tree = rig.tree("<ReactiveSequence><Cond plan=\"S,S,F\"/><P/></ReactiveSequence>")
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "FAILURE"])
    assert_eq(rig.probes["P"].halts, 1)
    assert_eq(rig.probes["P"].starts, 1)
}

fn test_reactive_fallback_halts_child_when_condition_succeeds_gtest_reactive() -> void {
    let rig = Rig()
    rig.probe("P", ["R", "R", "R"])
    let tree = rig.tree("<ReactiveFallback><Cond plan=\"F,F,S\"/><P/></ReactiveFallback>")
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "SUCCESS"])
    assert_eq(rig.probes["P"].halts, 1)
}

fn test_sequence_with_memory_does_not_restart_finished_children_gtest_sequence() -> void {
    let rig = Rig()
    rig.counted("A", ["S"])
    rig.counted("B", ["F", "S"])
    let tree = rig.tree("<SequenceWithMemory><A/><B/></SequenceWithMemory>")
    assert_eq(rootStatuses(tree, 2), ["FAILURE", "SUCCESS"])
    assert_eq(rig.ticks["A"], 1)
}

fn test_parallel_thresholds_gtest_parallel() -> void {
    let rig = Rig()
    rig.probe("P1", ["R", "S"])
    rig.probe("P2", ["R", "R", "R"])
    let tree = rig.tree("<Parallel success_count=\"1\" failure_count=\"2\"><P1/><P2/></Parallel>")
    assert_eq(rootStatuses(tree, 2), ["RUNNING", "SUCCESS"])
    assert_eq(rig.probes["P2"].halts, 1)
}

fn test_parallel_negative_thresholds_count_from_the_end_gtest_parallel() -> void {
    let tree = build(
        "<Parallel success_count=\"-1\" failure_count=\"-1\"><Plan plan=\"R,S\"/><Plan plan=\"R,R,S\"/></Parallel>"
    )
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "SUCCESS"])
}

fn test_parallel_too_few_children_is_a_logic_error_gtest_parallel() -> void {
    let tree = build("<Parallel success_count=\"3\" failure_count=\"1\"><Step/><Step/></Parallel>")
    let err = assert_throws(NodeExecutionError, fn() -> any { tree.tickOnce() })
    assert_true(
        err.message.contains("Number of children is less than threshold. Can never succeed.")
    )
}

fn test_parallel_all_waits_for_every_child_gtest_parallel() -> void {
    let tree = build(
        "<ParallelAll max_failures=\"1\"><Plan plan=\"R,F\"/><Plan plan=\"R,R,S\"/></ParallelAll>"
    )
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "FAILURE"])
}

fn test_if_then_else_gtest_if_then_else() -> void {
    let rig = Rig()
    rig.counted("T", ["S"])
    rig.counted("E", ["F"])
    let tree = rig.tree("<IfThenElse><Cond plan=\"S,F\"/><T/><E/></IfThenElse>")
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(rig.ticks["T"], 1)
    assert_eq(rig.ticks["E"], 1)
    let two = build("<IfThenElse><Cond plan=\"F\"/><Step/></IfThenElse>")
    assert_eq(two.tickOnce(), NodeStatus.FAILURE)
}

fn test_if_then_else_wrong_child_count_throws_gtest_if_then_else() -> void {
    let tree = build("<IfThenElse><Step/></IfThenElse>")
    let err = assert_throws(NodeExecutionError, fn() -> any { tree.tickOnce() })
    assert_true(err.message.contains("IfThenElseNode must have either 2 or 3 children"))
}

fn test_while_do_else_halts_other_branch_gtest_while_do_else() -> void {
    let rig = Rig()
    rig.probe("D", ["R", "R", "R"])
    rig.probe("E", ["R", "R", "R"])
    let tree = rig.tree("<WhileDoElse><Cond plan=\"S,F\"/><D/><E/></WhileDoElse>")
    assert_eq(rootStatuses(tree, 2), ["RUNNING", "RUNNING"])
    assert_eq(rig.probes["D"].halts, 1)
    assert_eq(rig.probes["E"].starts, 1)
}

fn test_switch_selects_case_or_default_gtest_switch() -> void {
    let rig = Rig()
    rig.counted("One", ["S"])
    rig.counted("Two", ["F"])
    rig.counted("Other", ["S"])
    let body = "<Sequence><Script code=\"v := 2\"/><Switch2 variable=\"{v}\" case_1=\"1\" case_2=\"2\"><One/><Two/><Other/></Switch2></Sequence>"
    let tree = rig.tree(body)
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(rig.ticks["Two"], 1)
    assert_eq(rig.ticks["Other"], 0)
    let fallthrough = rig.tree(
        "<Switch2 variable=\"9\" case_1=\"1\" case_2=\"2\"><One/><Two/><Other/></Switch2>"
    )
    assert_eq(fallthrough.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(rig.ticks["Other"], 1)
}

fn test_switch_matches_enums_and_reals_gtest_switch() -> void {
    let f = leafFactory()
    f.registerScriptingEnum("ONE", 1)
    let tree = f.createTreeFromText(
        xml(
            "<Switch2 variable=\"1.0\" case_1=\"ONE\" case_2=\"2\"><Step plan=\"S\"/><Step plan=\"F\"/><Step plan=\"F\"/></Switch2>"
        )
    )
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
}

fn test_switch_wrong_children_throws_gtest_switch() -> void {
    let tree = build("<Switch2 variable=\"1\" case_1=\"1\" case_2=\"2\"><Step/><Step/></Switch2>")
    let err = assert_throws(NodeExecutionError, fn() -> any { tree.tickOnce() })
    assert_true(
        err.message.contains(
            "Wrong number of children in SwitchNode; must be (num_cases + default)"
        )
    )
}

fn test_inverter_and_force_decorators_gtest_decorator() -> void {
    assert_eq(build("<Inverter><Step plan=\"F\"/></Inverter>").tickOnce(), NodeStatus.SUCCESS)
    assert_eq(build("<Inverter><Step plan=\"S\"/></Inverter>").tickOnce(), NodeStatus.FAILURE)
    assert_eq(
        build("<ForceSuccess><Step plan=\"F\"/></ForceSuccess>").tickOnce(),
        NodeStatus.SUCCESS
    )
    assert_eq(
        build("<ForceFailure><Step plan=\"S\"/></ForceFailure>").tickOnce(),
        NodeStatus.FAILURE
    )
    assert_eq(
        rootStatuses(build("<Inverter><Plan plan=\"R,S\"/></Inverter>"), 2),
        ["RUNNING", "FAILURE"]
    )
}

fn test_repeat_runs_child_n_times_gtest_decorator() -> void {
    let rig = Rig()
    rig.counted("A", ["S"])
    let tree = rig.tree("<Repeat num_cycles=\"3\"><A/></Repeat>")
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(rig.ticks["A"], 3)
}

fn test_repeat_stops_on_child_failure_gtest_decorator() -> void {
    let rig = Rig()
    rig.counted("A", ["S", "F"])
    let tree = rig.tree("<Repeat num_cycles=\"5\"><A/></Repeat>")
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(rig.ticks["A"], 2)
}

fn test_retry_until_successful_gtest_decorator() -> void {
    let rig = Rig()
    rig.counted("A", ["F", "F", "S"])
    let tree = rig.tree("<RetryUntilSuccessful num_attempts=\"3\"><A/></RetryUntilSuccessful>")
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(rig.ticks["A"], 3)
    let exhausted = build(
        "<RetryUntilSuccessful num_attempts=\"2\"><Step plan=\"F\"/></RetryUntilSuccessful>"
    )
    assert_eq(exhausted.tickOnce(), NodeStatus.FAILURE)
}

fn test_keep_running_until_failure_gtest_decorator() -> void {
    let tree = build("<KeepRunningUntilFailure><Step plan=\"S,S,F\"/></KeepRunningUntilFailure>")
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "FAILURE"])
}

fn test_run_once_gtest_decorator() -> void {
    let rig = Rig()
    rig.counted("A", ["S"])
    let tree = rig.tree("<Sequence><RunOnce><A/></RunOnce><Step/></Sequence>")
    assert_eq(rootStatuses(tree, 3), ["SUCCESS", "SUCCESS", "SUCCESS"])
    assert_eq(rig.ticks["A"], 1)
    let same = build("<RunOnce then_skip=\"false\"><Step plan=\"F\"/></RunOnce>")
    assert_eq(rootStatuses(same, 2), ["FAILURE", "FAILURE"])
    let skip = build("<RunOnce><Step plan=\"F\"/></RunOnce>")
    assert_eq(rootStatuses(skip, 2), ["FAILURE", "SKIPPED"])
}

fn test_precondition_decorator_returns_else_status_gtest_preconditions() -> void {
    let tree = build("<Precondition if=\"n &gt; 2\" else=\"SKIPPED\"><Step/></Precondition>")
    tree.rootBlackboard().set("n", 1)
    assert_eq(tree.tickOnce(), NodeStatus.SKIPPED)
    let open = build(
        "<Sequence><Script code=\"n := 3\"/><Precondition if=\"n &gt; 2\"><Step/></Precondition></Sequence>"
    )
    assert_eq(open.tickOnce(), NodeStatus.SUCCESS)
}

fn test_skip_if_and_friends_gtest_preconditions() -> void {
    let rig = Rig()
    rig.counted("A", ["F"])
    let tree = rig.tree(
        "<Sequence><Script code=\"x := 1\"/><A _successIf=\"x == 1\"/><A _skipIf=\"x == 1\"/><A _onlyIf=\"x == 2\"/><A _failureIf=\"x == 1\"/></Sequence>"
    )
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(rig.ticks["A"], 0)
}

fn test_on_start_runs_once_before_first_tick_gtest_preconditions() -> void {
    let tree = build("<Plan plan=\"R,R,S\" _onStart=\"started += 1\"/>")
    tree.rootBlackboard().set("started", 0)
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "SUCCESS"])
    assert_eq(tree.rootBlackboard().get("started"), 1)
}

fn test_while_halts_running_node_when_false_gtest_preconditions() -> void {
    let rig = Rig()
    rig.probe("P", ["R", "R", "R", "R"])
    let tree = rig.tree(
        "<Sequence><Script code=\"w := 0\"/><ReactiveSequence><Script code=\"w += 1\"/><P _while=\"w &lt; 3\"/></ReactiveSequence></Sequence>"
    )
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "SUCCESS"])
    assert_eq(rig.probes["P"].halts, 1)
}

fn test_post_conditions_gtest_postconditions() -> void {
    let tree = build(
        "<Sequence><Script code=\"n := 0\"/><Step plan=\"S\" _onSuccess=\"n += 1\" _onFailure=\"n += 100\" _post=\"n += 10\"/><Step plan=\"F\" _onSuccess=\"n += 1000\" _onFailure=\"n += 5\" _post=\"n += 20\"/></Sequence>"
    )
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(tree.rootBlackboard().get("n"), 36)
}

fn test_on_halted_runs_when_tree_is_halted_gtest_postconditions() -> void {
    let tree = build("<Plan plan=\"R,R\" _onHalted=\"halted := 1\"/>")
    assert_eq(tree.tickOnce(), NodeStatus.RUNNING)
    assert_false(tree.rootBlackboard().has("halted"))
    tree.haltTree()
    assert_eq(tree.rootBlackboard().get("halted"), 1)
    assert_eq(tree.rootNode().status(), NodeStatus.IDLE)
}

fn test_status_change_observers_see_every_transition_gtest_loggers() -> void {
    let tree = build("<Sequence name=\"seq\"><Step name=\"a\" plan=\"S\"/></Sequence>")
    let logger = TraceLogger(tree)
    tree.tickOnce()
    var seen: list[str] = []
    for e in logger.events {
        seen.push(f"{e.nodeName}:{statusName(e.prev)}>{statusName(e.status)}")
    }
    assert_eq(
        seen,
        [
            "seq:IDLE>RUNNING",
            "a:IDLE>SUCCESS",
            "a:SUCCESS>IDLE",
            "seq:RUNNING>SUCCESS",
            "seq:SUCCESS>IDLE",
        ]
    )
    assert_eq(logger.events[0].uid, 1)
    assert_eq(logger.events[1].uid, 2)
    logger.unsubscribeFromTree()
    logger.clear()
    tree.tickOnce()
    assert_eq(logger.events.len(), 0)
}

fn test_subscribe_to_status_change_passes_timestamp_node_and_states_gtest_tree() -> void {
    let tree = build("<Step name=\"only\" plan=\"S\"/>")
    var got: list[any] = []
    let sub = tree.rootNode().subscribeToStatusChange(fn(ts: int, node: TreeNode, prev: NodeStatus, now: NodeStatus) -> any {
        got.push([ts > 0, node.name(), statusName(prev), statusName(now)])
    })
    tree.tickOnce()
    assert_eq(got, [[true, "only", "IDLE", "SUCCESS"], [true, "only", "SUCCESS", "IDLE"]])
    sub.cancel()
    tree.tickOnce()
    assert_eq(got.len(), 2)
}

fn test_set_status_to_idle_is_refused_gtest_tree() -> void {
    let tree = build("<Step/>")
    let err = assert_throws(RuntimeError, fn() -> any {
        tree.rootNode().setStatus(NodeStatus.IDLE)
    })
    assert_true(err.message.contains("you are not allowed to set manually the status to IDLE"))
}

fn test_errors_in_tick_name_the_failing_node_gtest_exception_tracking() -> void {
    let f = leafFactory()
    f.registerSimpleAction("Boom", fn(node: TreeNode) -> NodeStatus {
        throw RuntimeError("kaboom")
    })
    let tree = f.createTreeFromText(xml("<Sequence name=\"outer\"><Boom name=\"bad\"/></Sequence>"))
    let err = assert_throws(NodeExecutionError, fn() -> any { tree.tickOnce() })
    assert_eq(err.message, "Exception in node 'bad' [Boom]: kaboom")
    assert_eq(err.originalMessage, "kaboom")
    assert_eq(err.failedRegistration, "Boom")
}

fn test_sync_action_returning_running_is_an_error_gtest_tree() -> void {
    let f = leafFactory()
    f.registerSimpleAction("Wrong", fn(node: TreeNode) -> NodeStatus { return NodeStatus.RUNNING })
    let tree = f.createTreeFromText(xml("<Wrong/>"))
    assert_throws(LogicError, fn() -> any { tree.tickOnce() })
}

fn test_simple_condition_and_decorator_registration_gtest_factory() -> void {
    let f = leafFactory()
    f.registerSimpleCondition("AlwaysTrue", fn(node: TreeNode) -> NodeStatus {
        return NodeStatus.SUCCESS
    })
    f.registerSimpleDecorator("Flip", fn(child: NodeStatus, node: TreeNode) -> NodeStatus {
        return if child == NodeStatus.SUCCESS {
            NodeStatus.FAILURE
        } else {
            NodeStatus.SUCCESS
        }
    })
    let tree = f.createTreeFromText(xml("<Flip><AlwaysTrue/></Flip>"))
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(f.manifests["Flip"].nodeType, NodeType.DECORATOR)
    assert_eq(f.manifests["AlwaysTrue"].nodeType, NodeType.CONDITION)
}

fn test_stateful_action_calls_start_running_halted_gtest_async_action_node() -> void {
    let rig = Rig()
    rig.probe("P", ["R", "R", "S"])
    let tree = rig.tree("<P/>")
    assert_eq(rootStatuses(tree, 3), ["RUNNING", "RUNNING", "SUCCESS"])
    let p = rig.probes["P"]
    assert_eq(p.starts, 1)
    assert_eq(p.runs, 2)
    assert_eq(p.halts, 0)
    tree.tickOnce()
    tree.haltTree()
    assert_eq(p.halts, 1)
    assert_true(p.isHaltRequested())
}

fn test_async_sequence_yields_between_children_gtest_wakeup() -> void {
    let rig = Rig()
    rig.counted("A", ["S"])
    rig.counted("B", ["S"])
    rig.counted("C", ["S"])
    let tree = rig.tree("<AsyncSequence><A/><B/><C/></AsyncSequence>")
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(rig.ticks["C"], 1)
    let exact = rig.tree("<AsyncSequence><A/><B/><C/></AsyncSequence>")
    assert_eq(exact.tickExactlyOnce(), NodeStatus.RUNNING)
    assert_eq(exact.tickExactlyOnce(), NodeStatus.RUNNING)
    assert_eq(exact.tickExactlyOnce(), NodeStatus.SUCCESS)
}

fn test_loop_visits_every_element_gtest_loop() -> void {
    let tree = build(
        "<LoopInt queue=\"1;2;3\" value=\"{n}\"><AddInts a=\"{n}\" b=\"10\" sum=\"{total}\"/></LoopInt>"
    )
    var totals: list[int] = []
    for _i in 0..3 {
        assert_eq(tree.tickOnce(), NodeStatus.RUNNING)
        totals.push(tree.rootBlackboard().get("total"))
    }
    assert_eq(totals, [11, 12, 13])
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
}

fn test_loop_empty_queue_uses_if_empty_gtest_loop() -> void {
    assert_eq(
        build("<LoopInt queue=\"\" if_empty=\"FAILURE\" value=\"{n}\"><Step/></LoopInt>").tickOnce(),
        NodeStatus.FAILURE
    )
    assert_eq(
        build("<LoopInt queue=\"\" if_empty=\"SKIPPED\" value=\"{n}\"><Step/></LoopInt>").tickOnce(),
        NodeStatus.SKIPPED
    )
}

fn test_loop_reads_a_list_from_the_blackboard_gtest_loop() -> void {
    let tree = build("<LoopString queue=\"{names}\" value=\"{name}\"><Step/></LoopString>")
    tree.rootBlackboard().set("names", ["x", "y"])
    assert_eq(tree.tickOnce(), NodeStatus.RUNNING)
    assert_eq(tree.rootBlackboard().get("name"), "x")
    assert_eq(tree.tickOnce(), NodeStatus.RUNNING)
    assert_eq(tree.rootBlackboard().get("name"), "y")
    assert_eq(tree.rootBlackboard().get("names"), ["x", "y"])
}

fn test_entry_updated_nodes_gtest_updates() -> void {
    let tree = build(
        "<Sequence><Counter value=\"{c}\"/><SkipUnlessUpdated entry=\"{c}\"><Step/></SkipUnlessUpdated><SkipUnlessUpdated entry=\"{c}\"><Step/></SkipUnlessUpdated><WasEntryUpdated entry=\"{c}\"/></Sequence>"
    )
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    let skipping = build(
        "<Sequence><SkipUnlessUpdated entry=\"{never}\"><Step/></SkipUnlessUpdated></Sequence>"
    )
    assert_eq(skipping.tickOnce(), NodeStatus.SKIPPED)
    let waiting = build("<WaitValueUpdate entry=\"{never}\"><Step/></WaitValueUpdate>")
    assert_eq(waiting.tickOnce(), NodeStatus.RUNNING)
}

fn test_tree_node_uids_and_paths_follow_xml_order_gtest_tree() -> void {
    let tree = build(
        "<Sequence name=\"seq\"><Step name=\"a\"/><Inverter><Step name=\"b\"/></Inverter></Sequence>"
    )
    var uids: list[int] = []
    var paths: list[str] = []
    tree.applyVisitor(fn(node: TreeNode) -> any {
        uids.push(node.UID())
        paths.push(node.fullPath())
    })
    assert_eq(uids, [1, 2, 3, 4])
    assert_eq(paths, ["seq", "a", "Inverter::3", "b"])
}

fn test_tree_to_text_indents_children_gtest_tree() -> void {
    let tree = build(
        "<Sequence name=\"seq\"><Step name=\"a\"/><Inverter name=\"inv\"><Step name=\"b\"/></Inverter></Sequence>"
    )
    assert_eq(
        treeToText(tree.rootNode()),
        "----------------\nseq\n   a\n   inv\n      b\n----------------"
    )
}

fn test_test_node_returns_configured_status_gtest_substitution() -> void {
    let f = leafFactory()
    f.registerNodeType("Fake", NodeType.ACTION, {}, fn(n: str, c: NodeConfig) -> TreeNode {
        let cfg = TestNodeConfig(NodeStatus.FAILURE)
        cfg.failureScript = "failed := 1"
        cfg.postScript = "done := 1"
        return TestNode(n, c, cfg)
    })
    let tree = f.createTreeFromText(xml("<Fake/>"))
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(tree.rootBlackboard().get("failed"), 1)
    assert_eq(tree.rootBlackboard().get("done"), 1)
}

fn test_test_node_status_script_and_async_delay_gtest_substitution() -> void {
    let clock = ManualClock()
    setClock(clock)
    let f = leafFactory()
    f.registerNodeType("Delayed", NodeType.ACTION, {}, fn(n: str, c: NodeConfig) -> TreeNode {
        let cfg = TestNodeConfig(NodeStatus.SUCCESS)
        cfg.returnStatusScript = "FAILURE"
        cfg.asyncDelayMs = 50
        return TestNode(n, c, cfg)
    })
    let tree = f.createTreeFromText(xml("<Delayed/>"))
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(49)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(1)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.FAILURE)
    setClock(Clock())
}

fn test_sleep_node_with_manual_clock_gtest_wakeup() -> void {
    let clock = ManualClock()
    setClock(clock)
    let tree = build("<Sleep msec=\"100\"/>")
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(99)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(1)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.SUCCESS)
    assert_eq(build("<Sleep msec=\"0\"/>").tickOnce(), NodeStatus.SUCCESS)
    setClock(Clock())
}

fn test_tick_while_running_sleeps_on_the_clock_instead_of_spinning_gtest_wakeup() -> void {
    let clock = ManualClock()
    setClock(clock)
    let tree = build("<Sequence><Sleep msec=\"250\"/><Step/></Sequence>")
    assert_eq(tree.tickWhileRunning(10), NodeStatus.SUCCESS)
    assert_true(clock.nowNs() >= 250000000)
    assert_true(clock.nowNs() < 300000000)
    setClock(Clock())
}

fn test_default_clock_really_sleeps_until_the_deadline_gtest_wakeup() -> void {
    setClock(Clock())
    let tree = build("<Sequence><Sleep msec=\"30\"/><Step/></Sequence>")
    let start = monotonic_ns()
    assert_eq(tree.tickWhileRunning(5), NodeStatus.SUCCESS)
    let elapsedMs = (monotonic_ns() - start) / 1000000
    assert_true(elapsedMs >= 30, f"returned after {elapsedMs} ms")
    assert_true(elapsedMs < 1000, f"took {elapsedMs} ms")
}

fn test_delay_ticks_child_after_the_delay_gtest_decorator() -> void {
    let clock = ManualClock()
    setClock(clock)
    let tree = build("<Delay delay_msec=\"200\"><Step plan=\"F\"/></Delay>")
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(199)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(1)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.FAILURE)
    setClock(Clock())
}

fn test_timeout_halts_a_slow_child_and_fails_gtest_decorator() -> void {
    let clock = ManualClock()
    setClock(clock)
    let rig = Rig()
    rig.probe("Slow", ["R", "R", "R", "R", "R"])
    let tree = rig.tree("<Timeout msec=\"100\"><Slow/></Timeout>")
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(60)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.RUNNING)
    clock.advanceMs(60)
    assert_eq(tree.tickExactlyOnce(), NodeStatus.FAILURE)
    assert_eq(rig.probes["Slow"].halts, 1)
    let fast = build("<Timeout msec=\"100\"><Step plan=\"S\"/></Timeout>")
    assert_eq(fast.tickExactlyOnce(), NodeStatus.SUCCESS)
    setClock(Clock())
}

fn test_try_catch_runs_catch_child_on_failure_gtest_try_catch() -> void {
    let rig = Rig()
    rig.counted("Catch", ["S"])
    let tree = rig.tree("<TryCatch><Step plan=\"F\"/><Catch/></TryCatch>")
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(rig.ticks["Catch"], 1)
    let ok = rig.tree("<TryCatch><Step plan=\"S\"/><Catch/></TryCatch>")
    assert_eq(ok.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(rig.ticks["Catch"], 1)
}

fn test_finally_runs_cleanup_after_main_gtest_finally() -> void {
    let rig = Rig()
    rig.counted("Cleanup", ["S"])
    let tree = rig.tree("<Finally><Step plan=\"F\"/><Cleanup/></Finally>")
    assert_eq(tree.tickOnce(), NodeStatus.FAILURE)
    assert_eq(rig.ticks["Cleanup"], 1)
}

fn test_custom_node_with_config_defaults_and_inputs() -> void {
    let f = leafFactory()
    f.registerSimpleAction("Greet", fn(node: TreeNode) -> NodeStatus {
        node.setOutput("text", node.input("greeting") + ", " + node.input("who"))
        return NodeStatus.SUCCESS
    }, ports(InputPort("str", "greeting", "Hello"), InputPort("str", "who"), OutputPort("str", "text")))
    let tree = f.createTreeFromText(xml("<Greet who=\"world\" text=\"{out}\"/>"))
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.rootBlackboard().get("out"), "Hello, world")
}
