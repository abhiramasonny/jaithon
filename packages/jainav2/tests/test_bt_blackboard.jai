#: Blackboard, ports and subtree remapping, ported from gtest_blackboard, gtest_ports, gtest_subtree and gtest_basic_types.
from jainav2.bt.mod import Blackboard, PortInfo, PortDirection, BehaviorTreeFactory, NodeStatus, NodeType, NodeConfig
from jainav2.bt.mod import TreeNode, LogicError, RuntimeError, InputPort, OutputPort, BidirectionalPort, ports
from jainav2.bt.mod import registerConverter, convertFromString, castValue, isBlackboardPointer, stripBlackboardPointer
from jainav2.bt.mod import getRemappedKey, statusFromString, NodeExecutionError
from std.test import assert_eq, assert_true, assert_false, assert_throws, assert_near
from .test_bt_leaves import leafFactory

fn xml(body: str) -> str {
    return f"<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\">{body}</BehaviorTree></root>"
}

fn test_set_and_get_values_gtest_blackboard() -> void {
    let bb = Blackboard.create()
    bb.set("a", 7)
    bb.set("b", "text")
    bb.set("c", 2.5)
    assert_eq(bb.get("a"), 7)
    assert_eq(bb.get("b"), "text")
    assert_eq(bb.get("c"), 2.5)
    assert_true(bb.has("a"))
    assert_false(bb.has("zzz"))
    assert_eq(sorted(bb.getKeyNames()), ["a", "b", "c"])
}

fn test_missing_and_uninitialised_entries_gtest_blackboard() -> void {
    let bb = Blackboard.create()
    let missing = assert_throws(RuntimeError, fn() -> any { bb.get("nope") })
    assert_eq(missing.message, "Blackboard::get() error. Missing key [nope]")
    bb.createEntry("typed", PortInfo(PortDirection.INOUT, "int"))
    let empty = assert_throws(RuntimeError, fn() -> any { bb.get("typed") })
    assert_eq(empty.message, "Blackboard::get() error. Entry [typed] hasn't been initialized, yet")
    assert_eq(bb.getStamped("nope").error, "Blackboard::getStamped() error. Missing key [nope]")
    assert_false(bb.getStamped("typed").ok)
}

fn test_type_of_an_entry_cannot_change_gtest_blackboard() -> void {
    let bb = Blackboard.create()
    bb.set("n", 1)
    let err = assert_throws(LogicError, fn() -> any { bb.set("n", [1, 2]) })
    assert_true(err.message.contains("once declared, the type of a port shall not change"))
    bb.set("n", 5)
    assert_eq(bb.get("n"), 5)
    bb.set("f", 1.5)
    bb.set("f", 2)
    assert_eq(bb.get("f"), 2.0)
    assert_eq(type_of(bb.get("f")), "float")
    assert_throws(LogicError, fn() -> any { bb.set("n", 5.5) })
    bb.set("n", 6.0)
    assert_eq(type_of(bb.get("n")), "int")
}

fn test_strings_are_parsed_into_typed_entries_gtest_blackboard() -> void {
    let bb = Blackboard.create()
    bb.createEntry("count", PortInfo(PortDirection.INOUT, "int"))
    bb.set("count", "12")
    assert_eq(bb.get("count"), 12)
    assert_throws(RuntimeError, fn() -> any { bb.set("count", "oops") })
}

fn test_sequence_ids_increase_on_write_gtest_updates() -> void {
    let bb = Blackboard.create()
    bb.set("k", 1)
    let first = bb.getStamped("k")
    bb.set("k", 1)
    let second = bb.getStamped("k")
    assert_eq(second.sequenceId, first.sequenceId + 1)
    assert_true(second.stamp >= first.stamp)
}

fn test_subscribe_to_entry_runs_on_each_write_gtest_updates() -> void {
    let bb = Blackboard.create()
    var hits = 0
    let sub = bb.subscribeToEntry("k", fn() -> any { hits += 1 })
    bb.set("k", 1)
    bb.set("k", 2)
    assert_eq(hits, 2)
    sub.cancel()
    bb.set("k", 3)
    assert_eq(hits, 2)
}

fn test_unset_removes_entry_gtest_blackboard() -> void {
    let bb = Blackboard.create()
    bb.set("k", 1)
    bb.unset("k")
    assert_false(bb.has("k"))
    bb.unset("k")
}

fn test_parent_remapping_and_autoremap_gtest_blackboard() -> void {
    let root = Blackboard.create()
    let child = Blackboard.create(root)
    child.addSubtreeRemapping("inner", "outer")
    child.set("inner", 4)
    assert_eq(root.get("outer"), 4)
    assert_eq(child.get("inner"), 4)
    child.set("local", 1)
    assert_false(root.has("local"))
    root.set("shared", 9)
    assert_false(child.has("shared"))
    child.enableAutoRemapping(true)
    assert_eq(child.get("shared"), 9)
    child.set("_private", 3)
    assert_false(root.has("_private"))
    assert_eq(child.parent(), root)
}

fn test_root_keys_with_at_sign_gtest_blackboard() -> void {
    let root = Blackboard.create()
    let child = Blackboard.create(root)
    let grandchild = Blackboard.create(child)
    grandchild.set("@top", 11)
    assert_eq(root.get("top"), 11)
    assert_eq(grandchild.get("@top"), 11)
    assert_false(child.has("top"))
    assert_eq(grandchild.rootBlackboard(), root)
}

fn test_clone_into_copies_entries_gtest_blackboard() -> void {
    let src = Blackboard.create()
    src.set("a", 1)
    src.set("b", "x")
    let dst = Blackboard.create()
    dst.set("stale", 5)
    dst.set("a", 99)
    src.cloneInto(dst)
    assert_eq(dst.get("a"), 1)
    assert_eq(dst.get("b"), "x")
    assert_false(dst.has("stale"))
}

fn test_blackboard_pointer_helpers_gtest_basic_types() -> void {
    assert_true(isBlackboardPointer("{key}"))
    assert_true(isBlackboardPointer("  {key}  "))
    assert_false(isBlackboardPointer("{}"))
    assert_false(isBlackboardPointer("key"))
    assert_eq(stripBlackboardPointer(" {a b} "), "a b")
    assert_eq(getRemappedKey("port", "{=}"), "port")
    assert_eq(getRemappedKey("port", "="), "port")
    assert_eq(getRemappedKey("port", "{other}"), "other")
    assert_true(getRemappedKey("port", "literal") is null)
}

fn test_convert_from_string_builtins_gtest_basic_types() -> void {
    assert_eq(convertFromString("int", "42"), 42)
    assert_eq(convertFromString("int", "-7"), -7)
    assert_eq(convertFromString("int", "12abc"), 12)
    assert_throws(RuntimeError, fn() -> any { convertFromString("int", "abc") })
    assert_near(convertFromString("float", "3.5"), 3.5, 1e-12)
    assert_near(convertFromString("float", "1e3"), 1000.0, 1e-9)
    assert_throws(RuntimeError, fn() -> any { convertFromString("float", "x") })
    assert_eq(convertFromString("bool", "true"), true)
    assert_eq(convertFromString("bool", "FALSE"), false)
    assert_eq(convertFromString("bool", "1"), true)
    assert_eq(convertFromString("bool", "0"), false)
    let bad = assert_throws(RuntimeError, fn() -> any { convertFromString("bool", "yes") })
    assert_eq(bad.message, "convertFromString(): invalid bool conversion")
    assert_eq(convertFromString("str", "as is"), "as is")
    assert_eq(convertFromString("list[int]", "1;2;3"), [1, 2, 3])
    assert_eq(convertFromString("list[float]", "1.5;2"), [1.5, 2.0])
    assert_eq(convertFromString("list[str]", "a;b"), ["a", "b"])
    assert_eq(convertFromString("list[bool]", "true;0"), [true, false])
    assert_eq(convertFromString("list[int]", "json:[4,5]"), [4, 5])
    assert_eq(convertFromString("NodeStatus", "RUNNING"), NodeStatus.RUNNING)
    assert_eq(statusFromString("SKIPPED"), NodeStatus.SKIPPED)
    assert_throws(RuntimeError, fn() -> any { statusFromString("MAYBE") })
}

fn test_cast_value_follows_any_cast_rules_gtest_any() -> void {
    assert_eq(castValue("float", 3), 3.0)
    assert_eq(castValue("int", 4.0), 4)
    assert_throws(RuntimeError, fn() -> any { castValue("int", 4.5) })
    assert_eq(castValue("str", 5), "5")
    assert_eq(castValue("bool", 1), true)
    assert_eq(castValue("any", [1]), [1])
}

class Pose {
    pub var x: float
    pub var y: float

    pub fn init(self, x: float, y: float) {
        self.x = x
        self.y = y
    }
}

fn parsePose(text: str) -> any {
    let parts = text.split(";")
    if parts.len() != 2 { throw RuntimeError(f"invalid pose [{text}]") }
    return Pose(float(parts[0]), float(parts[1]))
}

fn test_registered_converters_parse_custom_types_gtest_polymorphic_ports() -> void {
    registerConverter("Pose", parsePose)
    let f = leafFactory()
    f.registerSimpleAction("ReadPose", fn(node: TreeNode) -> NodeStatus {
        let pose = node.input("pose")
        node.setOutput("sum", pose.x + pose.y)
        return NodeStatus.SUCCESS
    }, ports(InputPort("Pose", "pose"), OutputPort("float", "sum")))
    let tree = f.createTreeFromText(xml("<ReadPose pose=\"1.5;2\" sum=\"{total}\"/>"))
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.rootBlackboard().get("total"), 3.5)
    let bad = assert_throws(LogicError, fn() -> any {
        f.createTreeFromText(xml("<ReadPose pose=\"nope\"/>"))
    })
    assert_true(bad.message.contains("can not be converted to Pose"))
}

fn test_pose_stored_on_blackboard_is_read_without_conversion_gtest_ports() -> void {
    registerConverter("Pose", parsePose)
    let f = leafFactory()
    f.registerSimpleAction("ReadPose", fn(node: TreeNode) -> NodeStatus {
        node.setOutput("sum", node.input("pose").x)
        return NodeStatus.SUCCESS
    }, ports(InputPort("Pose", "pose"), OutputPort("float", "sum")))
    let tree = f.createTreeFromText(xml("<ReadPose pose=\"{p}\" sum=\"{total}\"/>"))
    tree.rootBlackboard().set("p", Pose(4.0, 1.0))
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.rootBlackboard().get("total"), 4.0)
}

fn test_list_stored_before_the_tree_exists_matches_list_ports_gtest_blackboard() -> void {
    let bb = Blackboard.create()
    bb.set("vals", [1, 2, 3])
    let tree = leafFactory().createTreeFromText(
        xml("<SumList values=\"{vals}\" total=\"{total}\"/>"),
        bb
    )
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(bb.get("total"), 6)
    bb.set("more", [4])
    bb.createEntry("typed_list", PortInfo(PortDirection.INOUT, "list[int]"))
    bb.set("typed_list", [7, 8])
    assert_eq(bb.get("typed_list"), [7, 8])
}

fn test_default_values_and_literals_in_ports_gtest_ports() -> void {
    let f = leafFactory()
    f.registerSimpleAction("Probe", fn(node: TreeNode) -> NodeStatus {
        node.setOutput("seen", [node.input("a"), node.input("b"), node.input("c"), node.input("d")])
        return NodeStatus.SUCCESS
    }, ports(InputPort("int", "a", 5), InputPort("str", "b", "x"), InputPort("float", "c"), InputPort("bool", "d", true), OutputPort("any", "seen")))
    let tree = f.createTreeFromText(xml("<Probe c=\"2.5\" seen=\"{seen}\"/>"))
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.rootBlackboard().get("seen"), [5, "x", 2.5, true])
}

fn test_missing_input_reports_the_key_gtest_ports() -> void {
    let f = leafFactory()
    f.registerSimpleAction("NeedsA", fn(node: TreeNode) -> NodeStatus {
        node.input("a")
        return NodeStatus.SUCCESS
    }, ports(InputPort("int", "a")))
    let tree = f.createTreeFromText(xml("<NeedsA/>"))
    let err = assert_throws(NodeExecutionError, fn() -> any { tree.tickOnce() })
    assert_true(err.message.contains("nor the manifest or the XML contain the key: [a]"))
}

fn test_unset_blackboard_input_reports_remapped_key_gtest_ports() -> void {
    let f = leafFactory()
    f.registerSimpleAction("NeedsA", fn(node: TreeNode) -> NodeStatus {
        let res = node.getInput("a")
        node.setOutput("ok", res.ok)
        node.setOutput("why", res.error)
        return NodeStatus.SUCCESS
    }, ports(InputPort("int", "a"), OutputPort("bool", "ok"), OutputPort("str", "why")))
    let tree = f.createTreeFromText(xml("<NeedsA a=\"{x}\" ok=\"{ok}\" why=\"{why}\"/>"))
    tree.tickOnce()
    assert_eq(tree.rootBlackboard().get("ok"), false)
    assert_eq(
        tree.rootBlackboard().get("why"),
        "getInput() failed because it was unable to find the key [a] remapped to [x]"
    )
}

fn test_set_output_requires_a_declared_blackboard_port_gtest_ports() -> void {
    let f = leafFactory()
    f.registerSimpleAction("Writer", fn(node: TreeNode) -> NodeStatus {
        let ok = node.setOutput("o", 1)
        let missing = node.setOutput("nothere", 1)
        node.setOutput("report", [ok.ok, missing.ok, missing.error])
        return NodeStatus.SUCCESS
    }, ports(OutputPort("int", "o"), OutputPort("any", "report")))
    let tree = f.createTreeFromText(xml("<Writer o=\"{o}\" report=\"{report}\"/>"))
    tree.tickOnce()
    assert_eq(
        tree.rootBlackboard().get("report"),
        [
            true,
            false,
            "setOutput() failed: NodeConfig::output_ports does not contain the key: [nothere]",
        ]
    )
}

fn test_same_name_remapping_with_braces_equals_gtest_ports() -> void {
    let tree = leafFactory().createTreeFromText(
        xml(
            "<Sequence><Counter value=\"{=}\"/><CheckInt value=\"{value}\" expected=\"1\"/></Sequence>"
        )
    )
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
}

fn test_port_type_conflict_between_nodes_is_reported_gtest_ports() -> void {
    let f = leafFactory()
    let body = "<Sequence><Counter value=\"{x}\"/><Scale x=\"{x}\" y=\"{y}\"/></Sequence>"
    let err = assert_throws(RuntimeError, fn() -> any { f.createTreeFromText(xml(body)) })
    assert_true(
        err.message.contains(
            "The creation of the tree failed because the port [x] was initially created with type [int] and, later type [double] was used somewhere else."
        )
    )
}

fn test_subtree_remaps_ports_gtest_subtree() -> void {
    let body = "<Sequence><Script code=\"val := 5\"/><SubTree ID=\"Add\" x=\"{val}\" out=\"{result}\" const=\"7\"/><CheckInt value=\"{result}\" expected=\"12\"/></Sequence>"
    let text = f"<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\">{body}</BehaviorTree><BehaviorTree ID=\"Add\"><AddInts a=\"{{x}}\" b=\"{{const}}\" sum=\"{{out}}\"/></BehaviorTree></root>"
    let tree = leafFactory().createTreeFromText(text)
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.subtrees.len(), 2)
    assert_eq(tree.subtrees[1].instanceName, "Add::3")
    assert_eq(tree.subtrees[1].blackboard.get("const"), "7")
}

fn test_subtree_without_remapping_is_isolated_gtest_subtree() -> void {
    let text = "<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\"><Sequence><SubTree ID=\"Sub\"/></Sequence></BehaviorTree><BehaviorTree ID=\"Sub\"><Script code=\"inner := 1\"/></BehaviorTree></root>"
    let tree = leafFactory().createTreeFromText(text)
    tree.tickOnce()
    assert_false(tree.rootBlackboard().has("inner"))
    assert_eq(tree.subtrees[1].blackboard.get("inner"), 1)
}

fn test_subtree_autoremap_shares_same_named_entries_gtest_subtree() -> void {
    let text = "<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\"><Sequence><Script code=\"shared := 3\"/><SubTree ID=\"Sub\" _autoremap=\"true\"/></Sequence></BehaviorTree><BehaviorTree ID=\"Sub\"><Script code=\"shared += 1; _hidden := 2; local := 3\"/></BehaviorTree></root>"
    let tree = leafFactory().createTreeFromText(text)
    tree.tickOnce()
    let root = tree.rootBlackboard()
    assert_eq(root.get("shared"), 4)
    assert_false(root.has("_hidden"))
    assert_true(root.has("local"))
}

fn test_subtree_model_defaults_and_mandatory_ports_gtest_subtree() -> void {
    let model = "<TreeNodesModel><SubTree ID=\"Scaled\"><input_port name=\"x\"/><input_port name=\"factor\" default=\"2.0\"/><output_port name=\"y\"/></SubTree></TreeNodesModel>"
    let tree_xml = "<BehaviorTree ID=\"Scaled\"><Scale x=\"{x}\" k=\"{factor}\" y=\"{y}\"/></BehaviorTree>"
    let ok = f"<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\"><SubTree ID=\"Scaled\" x=\"2.5\" y=\"{{r}}\"/></BehaviorTree>{tree_xml}{model}</root>"
    let tree = leafFactory().createTreeFromText(ok)
    tree.tickOnce()
    assert_eq(tree.rootBlackboard().get("r"), 5.0)
    let missing = f"<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\"><SubTree ID=\"Scaled\" y=\"{{r}}\"/></BehaviorTree>{tree_xml}{model}</root>"
    let err = assert_throws(RuntimeError, fn() -> any { leafFactory().createTreeFromText(missing) })
    assert_eq(
        err.message,
        "In the <TreeNodesModel> the <Subtree ID=\"Scaled\"> is defining a mandatory port called [x], but you are not remapping it"
    )
}

fn test_recursive_subtree_is_detected_gtest_subtree() -> void {
    let text = "<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\"><SubTree ID=\"Main\"/></BehaviorTree></root>"
    let err = assert_throws(RuntimeError, fn() -> any { leafFactory().createTreeFromText(text) })
    assert_eq(
        err.message,
        "Recursive behavior tree cycle detected: tree 'Main' references itself (directly or indirectly)"
    )
}

fn test_duplicate_subtree_names_are_rejected_gtest_subtree() -> void {
    let text = "<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\"><Sequence><SubTree ID=\"S\" name=\"dup\"/><SubTree ID=\"S\" name=\"dup\"/></Sequence></BehaviorTree><BehaviorTree ID=\"S\"><AlwaysSuccess/></BehaviorTree></root>"
    let err = assert_throws(RuntimeError, fn() -> any { leafFactory().createTreeFromText(text) })
    assert_true(err.message.starts_with("Duplicate SubTree path detected: 'dup'."))
}

fn test_ports_info_describes_direction_and_defaults() -> void {
    let table = ports(
        InputPort("int", "i", 3, "an input"),
        OutputPort("str", "o"),
        BidirectionalPort("any", "b")
    )
    assert_eq(table["i"].direction(), PortDirection.INPUT)
    assert_eq(table["i"].defaultText, "3")
    assert_eq(table["i"].descriptionText, "an input")
    assert_eq(table["o"].direction(), PortDirection.OUTPUT)
    assert_eq(table["b"].direction(), PortDirection.INOUT)
    assert_true(table["i"].isStronglyTyped())
    assert_false(table["b"].isStronglyTyped())
    assert_true(table["o"].hasDefault() == false)
}
