#: XML loading, the factory and the writers, ported from gtest_factory, gtest_tree, gtest_name_validation and
#: gtest_duplicate_tree: registration rules, main tree selection, includes, validation errors and model output.
from jainav2.bt.mod import BehaviorTreeFactory, NodeStatus, NodeType, NodeConfig, TreeNode, Tree, Blackboard, ports
from jainav2.bt.mod import InputPort, OutputPort, LogicError, RuntimeError, BehaviorTreeException, StdCoutLogger
from jainav2.bt.mod import writeTreeNodesModelXML, writeTreeToXML, SequenceNode, PortDirection, statusName
from std.io import Path, write_file
from std.os import temp_dir
from std.time import monotonic_ns
from std.test import assert_eq, assert_true, assert_false, assert_throws, assert_contains
from std.xml import parse as parse_xml
from .test_bt_leaves import leafFactory

fn wrap(trees: str) -> str {
    return f"<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\">{trees}</root>"
}

fn single(body: str) -> str { return wrap(f"<BehaviorTree ID=\"Main\">{body}</BehaviorTree>") }

fn loadError(text: str) -> str {
    let f = leafFactory()
    try {
        f.createTreeFromText(text)
    } catch err: Error {
        return err.message
    }
    return ""
}

fn scratchDir() -> Path {
    let dir = Path(temp_dir()).join(f"jainav2_bt_{monotonic_ns()}")
    dir.mkdir(true, true)
    return dir
}

fn test_registering_the_same_id_twice_fails_gtest_factory() -> void {
    let f = BehaviorTreeFactory()
    f.registerSimpleAction("Mine", fn(node: TreeNode) -> NodeStatus { return NodeStatus.SUCCESS })
    let err = assert_throws(BehaviorTreeException, fn() -> any {
        f.registerSimpleAction("Mine", fn(node: TreeNode) -> NodeStatus {
            return NodeStatus.SUCCESS
        })
    })
    assert_eq(err.message, "ID [Mine] already registered")
    assert_throws(BehaviorTreeException, fn() -> any {
        f.registerSimpleAction("Sequence", fn(node: TreeNode) -> NodeStatus {
            return NodeStatus.SUCCESS
        })
    })
}

fn test_unregister_builder_gtest_factory() -> void {
    let f = BehaviorTreeFactory()
    f.registerSimpleAction("Mine", fn(node: TreeNode) -> NodeStatus { return NodeStatus.SUCCESS })
    assert_true(f.unregisterBuilder("Mine"))
    assert_false(f.unregisterBuilder("Mine"))
    let err = assert_throws(LogicError, fn() -> any { f.unregisterBuilder("Sequence") })
    assert_eq(err.message, "You can not remove the builtin registration ID [Sequence]")
}

fn test_every_upstream_builtin_is_registered_gtest_factory() -> void {
    let f = BehaviorTreeFactory()
    let expected = [
        "Fallback",
        "AsyncFallback",
        "Sequence",
        "AsyncSequence",
        "SequenceWithMemory",
        "Parallel",
        "ParallelAll",
        "ReactiveSequence",
        "ReactiveFallback",
        "IfThenElse",
        "WhileDoElse",
        "TryCatch",
        "Finally",
        "Inverter",
        "RetryUntilSuccessful",
        "KeepRunningUntilFailure",
        "Repeat",
        "Timeout",
        "Delay",
        "RunOnce",
        "ForceSuccess",
        "ForceFailure",
        "AlwaysSuccess",
        "AlwaysFailure",
        "Script",
        "ScriptCondition",
        "SetBlackboard",
        "Sleep",
        "UnsetBlackboard",
        "SubTree",
        "Precondition",
        "Switch2",
        "Switch3",
        "Switch4",
        "Switch5",
        "Switch6",
        "LoopInt",
        "LoopBool",
        "LoopDouble",
        "LoopString",
        "WasEntryUpdated",
        "SkipUnlessUpdated",
        "WaitValueUpdate",
    ]
    for id in expected { assert_true(f.manifests.has(id), id) }
    assert_eq(f.manifests.len(), expected.len())
    assert_eq(f.builtinNodes().len(), expected.len())
    assert_eq(f.manifests["Sequence"].nodeType, NodeType.CONTROL)
    assert_eq(f.manifests["Repeat"].nodeType, NodeType.DECORATOR)
    assert_eq(f.manifests["Script"].nodeType, NodeType.ACTION)
    assert_eq(f.manifests["ScriptCondition"].nodeType, NodeType.CONDITION)
    assert_eq(f.manifests["SubTree"].nodeType, NodeType.SUBTREE)
}

fn test_builtin_port_names_and_defaults_match_upstream_gtest_factory() -> void {
    let f = BehaviorTreeFactory()
    assert_eq(
        sorted(list(f.manifests["Parallel"].ports.keys())),
        ["failure_count", "success_count"]
    )
    assert_eq(f.manifests["Parallel"].ports["success_count"].defaultText, "-1")
    assert_eq(f.manifests["Parallel"].ports["failure_count"].defaultText, "1")
    assert_eq(f.manifests["ParallelAll"].ports["max_failures"].defaultText, "1")
    assert_eq(list(f.manifests["Repeat"].ports.keys()), ["num_cycles"])
    assert_eq(list(f.manifests["RetryUntilSuccessful"].ports.keys()), ["num_attempts"])
    assert_eq(f.manifests["RunOnce"].ports["then_skip"].defaultText, "true")
    assert_eq(f.manifests["SubTree"].ports["_autoremap"].defaultText, "false")
    assert_eq(f.manifests["Precondition"].ports["else"].defaultText, "FAILURE")
    assert_eq(sorted(list(f.manifests["LoopInt"].ports.keys())), ["if_empty", "queue", "value"])
    assert_eq(f.manifests["LoopInt"].ports["if_empty"].defaultText, "SUCCESS")
    assert_eq(
        sorted(list(f.manifests["Switch3"].ports.keys())),
        ["case_1", "case_2", "case_3", "variable"]
    )
    assert_eq(sorted(list(f.manifests["SetBlackboard"].ports.keys())), ["output_key", "value"])
    assert_eq(f.manifests["SetBlackboard"].ports["output_key"].direction(), PortDirection.INOUT)
    assert_eq(list(f.manifests["Timeout"].ports.keys()), ["msec"])
    assert_eq(list(f.manifests["Delay"].ports.keys()), ["delay_msec"])
    assert_eq(list(f.manifests["Sleep"].ports.keys()), ["msec"])
}

fn test_main_tree_selection_gtest_factory() -> void {
    let f = leafFactory()
    let text = "<root BTCPP_format=\"4\" main_tree_to_execute=\"Second\"><BehaviorTree ID=\"First\"><Step plan=\"F\"/></BehaviorTree><BehaviorTree ID=\"Second\"><Step plan=\"S\"/></BehaviorTree></root>"
    assert_eq(f.createTreeFromText(text).tickOnce(), NodeStatus.SUCCESS)
    assert_eq(f.registeredBehaviorTrees(), ["First", "Second"])
    assert_eq(f.createTree("First").tickOnce(), NodeStatus.FAILURE)
    let missing = assert_throws(RuntimeError, fn() -> any { f.createTree("Third") })
    assert_eq(missing.message, "Can't find a tree with name: Third")
}

fn test_single_tree_needs_no_main_tree_to_execute_gtest_factory() -> void {
    let f = leafFactory()
    let tree = f.createTreeFromText(
        "<root BTCPP_format=\"4\"><BehaviorTree ID=\"Only\"><Step plan=\"S\"/></BehaviorTree></root>"
    )
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    let anon = leafFactory().createTreeFromText(
        "<root BTCPP_format=\"4\"><BehaviorTree><Step plan=\"F\"/></BehaviorTree></root>"
    )
    assert_eq(anon.tickOnce(), NodeStatus.FAILURE)
}

fn test_ambiguous_main_tree_is_an_error_gtest_factory() -> void {
    let f = leafFactory()
    f.registerBehaviorTreeFromText(
        "<root BTCPP_format=\"4\"><BehaviorTree ID=\"A\"><Step/></BehaviorTree><BehaviorTree ID=\"B\"><Step/></BehaviorTree></root>"
    )
    let err = assert_throws(RuntimeError, fn() -> any {
        f.parser.instantiateTree(Blackboard.create())
    })
    assert_eq(err.message, "[main_tree_to_execute] was not specified correctly")
}

fn test_clear_registered_trees_gtest_factory() -> void {
    let f = leafFactory()
    f.registerBehaviorTreeFromText(single("<Step/>"))
    assert_eq(f.registeredBehaviorTrees(), ["Main"])
    f.clearRegisteredBehaviorTrees()
    assert_eq(f.registeredBehaviorTrees().len(), 0)
}

fn test_node_ids_and_ports_are_validated_like_upstream_gtest_factory() -> void {
    assert_eq(
        loadError(single("<NoSuchNode/>")),
        "Error at line 1: -> Node not recognized: NoSuchNode"
    )
    assert_eq(
        loadError(single("<Step colour=\"red\"/>")),
        "a port with name [colour] is found in the XML (<Step>, line 1) but not in the providedPorts() of its registered node type."
    )
    assert_eq(
        loadError(single("<Inverter><Step/><Step/></Inverter>")),
        "Error at line 1: -> The node 'Inverter' must have exactly 1 child"
    )
    assert_eq(
        loadError(single("<Sequence/>")),
        "Error at line 1: -> The node 'Sequence' must have 1 or more children"
    )
    assert_eq(
        loadError(single("<Step><Step/></Step>")),
        "Error at line 1: -> The node 'Step' must not have any child"
    )
    assert_eq(
        loadError(single("<AddInts a=\"zzz\"/>")),
        "The port with name \"a\" and value \"zzz\" can not be converted to int"
    )
}

fn test_reserved_and_forbidden_names_are_rejected_gtest_name_validation() -> void {
    assert_contains(
        loadError(wrap("<BehaviorTree ID=\"Main\"><SubTree ID=\"Root\"/></BehaviorTree>")),
        "'Root' is a reserved name"
    )
    assert_contains(
        loadError(wrap("<BehaviorTree ID=\"Main\"><SubTree ID=\"bad name\"/></BehaviorTree>")),
        "contains forbidden character ' '"
    )
    assert_contains(
        loadError(wrap("<BehaviorTree ID=\"Sequence\"><Step/></BehaviorTree>")),
        "must not use the name of a registered Node"
    )
    assert_contains(
        loadError(
            wrap(
                "<BehaviorTree ID=\"A\"><Step/></BehaviorTree><BehaviorTree><Step/></BehaviorTree>"
            )
        ),
        "The tag <BehaviorTree> must have the attribute [ID]"
    )
    assert_contains(
        loadError(wrap("<BehaviorTree ID=\"Main\"><Step/><Step/></BehaviorTree>")),
        "must have exactly 1 child"
    )
    assert_contains(loadError("<notroot/>"), "The XML must have a root node called <root>")
    assert_contains(loadError("<root><BehaviorTree ID=\"A\"></root>"), "Error parsing the XML")
}

fn test_instance_names_default_to_the_id_and_paths_are_unique_gtest_tree() -> void {
    let tree = leafFactory().createTreeFromText(
        single("<Sequence><Step/><Step name=\"named\"/></Sequence>")
    )
    var names: list[str] = []
    var paths: list[str] = []
    tree.applyVisitor(fn(node: TreeNode) -> any {
        names.push(node.name())
        paths.push(node.fullPath())
    })
    assert_eq(names, ["Sequence", "Step", "named"])
    assert_eq(paths, ["Sequence::1", "Step::2", "named"])
}

fn test_explicit_node_form_with_id_gtest_factory() -> void {
    let tree = leafFactory().createTreeFromText(
        single(
            "<Control ID=\"Sequence\"><Action ID=\"Step\" plan=\"S\"/><Condition ID=\"Cond\" plan=\"S\"/></Control>"
        )
    )
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_contains(
        loadError(single("<Step ID=\"Step\"/>")),
        "Attribute [ID] is not allowed in <Step>"
    )
}

fn test_tree_nodes_model_section_is_ignored_on_load_gtest_factory() -> void {
    let text = "<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><BehaviorTree ID=\"Main\"><Step/></BehaviorTree><TreeNodesModel><Action ID=\"Step\"><input_port name=\"plan\" default=\"X\">desc</input_port></Action></TreeNodesModel></root>"
    let tree = leafFactory().createTreeFromText(text)
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    let twice = "<root BTCPP_format=\"4\"><BehaviorTree ID=\"Main\"><Step/></BehaviorTree><TreeNodesModel/><TreeNodesModel/></root>"
    assert_contains(loadError(twice), "Only a single node <TreeNodesModel> is supported")
}

fn test_include_loads_trees_from_other_files_gtest_factory() -> void {
    let dir = scratchDir()
    write_file(
        dir.join("sub.xml").to_str(),
        "<root BTCPP_format=\"4\"><BehaviorTree ID=\"Sub\"><Step plan=\"S\"/></BehaviorTree></root>"
    )
    write_file(
        dir.join("main.xml").to_str(),
        "<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><include path=\"sub.xml\"/><BehaviorTree ID=\"Main\"><SubTree ID=\"Sub\"/></BehaviorTree></root>"
    )
    let tree = leafFactory().createTreeFromFile(dir.join("main.xml").to_str())
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    assert_eq(tree.subtrees.len(), 2)
    dir.remove(true)
}

fn test_nested_relative_includes_resolve_from_the_including_file_gtest_factory() -> void {
    let dir = scratchDir()
    dir.join("deep").mkdir(true, true)
    write_file(
        dir.join("deep", "leaf.xml").to_str(),
        "<root BTCPP_format=\"4\"><BehaviorTree ID=\"Leaf\"><Step plan=\"S\"/></BehaviorTree></root>"
    )
    write_file(
        dir.join("deep", "mid.xml").to_str(),
        "<root BTCPP_format=\"4\"><include path=\"leaf.xml\"/><BehaviorTree ID=\"Mid\"><SubTree ID=\"Leaf\"/></BehaviorTree></root>"
    )
    write_file(
        dir.join("main.xml").to_str(),
        "<root BTCPP_format=\"4\" main_tree_to_execute=\"Main\"><include path=\"deep/mid.xml\"/><BehaviorTree ID=\"Main\"><SubTree ID=\"Mid\"/></BehaviorTree></root>"
    )
    let tree = leafFactory().createTreeFromFile(dir.join("main.xml").to_str())
    assert_eq(tree.tickOnce(), NodeStatus.SUCCESS)
    dir.remove(true)
}

fn test_cyclic_includes_are_detected_gtest_factory() -> void {
    let dir = scratchDir()
    write_file(
        dir.join("a.xml").to_str(),
        "<root BTCPP_format=\"4\"><include path=\"b.xml\"/><BehaviorTree ID=\"A\"><Step/></BehaviorTree></root>"
    )
    write_file(
        dir.join("b.xml").to_str(),
        "<root BTCPP_format=\"4\"><include path=\"a.xml\"/><BehaviorTree ID=\"B\"><Step/></BehaviorTree></root>"
    )
    let f = leafFactory()
    let err = assert_throws(RuntimeError, fn() -> any {
        f.createTreeFromFile(dir.join("a.xml").to_str())
    })
    assert_contains(err.message, "Cyclic <include> detected")
    dir.remove(true)
}

fn test_include_without_path_is_an_error_gtest_factory() -> void {
    assert_contains(
        loadError(
            "<root BTCPP_format=\"4\"><include/><BehaviorTree ID=\"A\"><Step/></BehaviorTree></root>"
        ),
        "Invalid <include> tag: missing 'path' attribute"
    )
}

fn test_registering_a_failed_document_leaves_no_trees_behind_gtest_factory() -> void {
    let f = leafFactory()
    assert_throws(RuntimeError, fn() -> any {
        f.registerBehaviorTreeFromText(single("<NoSuchNode/>"))
    })
    assert_eq(f.registeredBehaviorTrees().len(), 0)
}

fn test_write_tree_nodes_model_lists_ports_sorted_gtest_factory() -> void {
    let f = leafFactory()
    let model = parse_xml(writeTreeNodesModelXML(f, false))
    assert_eq(model.attrs["BTCPP_format"], "4")
    assert_eq(model.attrs["BTCPP_version"], "4.11")
    let models = model.children[0]
    assert_eq(models.name, "TreeNodesModel")
    var ids: list[str] = []
    for el in models.children { ids.push(el.attrs["ID"]) }
    assert_eq(
        ids,
        ["AddInts", "Cond", "CheckInt", "Concat", "Counter", "Hold", "Plan", "Say", "Scale", "Step", "SumList", "Toggle"].sorted()
    )
    var addInts: any = null
    for el in models.children {
        if el.attrs["ID"] == "AddInts" { addInts = el }
    }
    assert_eq(addInts.name, "Action")
    var portNames: list[str] = []
    for p in addInts.children { portNames.push(f"{p.name}:{p.attrs['name']}") }
    assert_eq(portNames, ["input_port:a", "input_port:b", "output_port:sum"])
    assert_eq(addInts.children[1].attrs["default"], "10")
    assert_eq(addInts.children[1].attrs["type"], "int")
    assert_eq(addInts.children[1].text, "second operand")
    let withBuiltin = parse_xml(writeTreeNodesModelXML(f, true))
    assert_true(withBuiltin.children[0].children.len() > 40)
}

fn test_write_tree_to_xml_round_trips_gtest_factory() -> void {
    let body = "<Sequence name=\"seq\"><Script code=\"a := 1\"/><Step plan=\"S\" _skipIf=\"a == 2\" _post=\"b := 1\"/><SubTree ID=\"Sub\" name=\"sub\" v=\"{a}\"/></Sequence>"
    let text = wrap(
        f"<BehaviorTree ID=\"Main\">{body}</BehaviorTree><BehaviorTree ID=\"Sub\"><CheckInt value=\"{{v}}\" expected=\"1\"/></BehaviorTree>"
    )
    let f = leafFactory()
    let tree = f.createTreeFromText(text)
    let written = writeTreeToXML(tree, false, false)
    let doc = parse_xml(written)
    assert_eq(doc.name, "root")
    var treeIds: list[str] = []
    for el in doc.children {
        if el.name == "BehaviorTree" { treeIds.push(el.attrs["ID"]) }
    }
    assert_eq(treeIds, ["Main", "Sub"])
    let seq = doc.children[0].children[0]
    assert_eq(seq.name, "Sequence")
    assert_eq(seq.attrs["name"], "seq")
    assert_eq(seq.children[1].attrs["_skipIf"], "a == 2")
    assert_eq(seq.children[1].attrs["_post"], "b := 1")
    assert_eq(seq.children[2].name, "SubTree")
    assert_eq(seq.children[2].attrs["ID"], "Sub")
    assert_eq(seq.children[2].attrs["name"], "sub")
    let again = leafFactory().createTreeFromText(
        written.replace("<root ", "<root main_tree_to_execute=\"Main\" ")
    )
    assert_eq(again.tickOnce(), NodeStatus.SUCCESS)
    let withMeta = parse_xml(writeTreeToXML(tree, true, false))
    assert_eq(withMeta.children[0].children[0].attrs["_uid"], "1")
}

fn test_std_cout_logger_formats_lines_like_upstream_gtest_loggers() -> void {
    let tree = leafFactory().createTreeFromText(single("<Step name=\"a\" plan=\"S\"/>"))
    let logger = StdCoutLogger(tree)
    let line = logger.line(1500000000, tree.root(), NodeStatus.IDLE, NodeStatus.SUCCESS)
    assert_eq(line, "[1.500]: a                         IDLE -> SUCCESS")
    logger.unsubscribeFromTree()
}

fn test_text_with_script_syntax_error_reports_the_script_gtest_factory() -> void {
    let err = loadError(single("<Step _skipIf=\"1 +\"/>"))
    assert_eq(err, "Error in the script \"1 +\"\nExpected operand at position 3 (got '')")
}
