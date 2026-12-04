#: Parse-only checks of Nav2's own behavior tree files: the Nav2 node model (nav2_tree_nodes.xml) is turned into stub
#: nodes with the right IDs, kinds and ports, and every tree in nav2_bt_navigator/behavior_trees must load into the
#: expected shape. The real Nav2 nodes arrive with the rest of the port.
from jainav2.bt.mod import BehaviorTreeFactory, NodeStatus, NodeType, NodeConfig, TreeNode, Tree, ControlNode
from jainav2.bt.mod import DecoratorNode, SyncActionNode, ConditionNode, PortInfo, PortDirection, treeToText
from jainav2.bt.mod import writeTreeNodesModelXML
from std.io import Path, read_file
from std.test import assert_eq, assert_true, assert_false
from std.xml import parse as parse_xml, Element

const NAV2_DIR = "packages/jainav2/tests/golden/bt/nav2"

class StubAction extends SyncActionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus { return NodeStatus.SUCCESS }
}

class StubCondition extends ConditionNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus { return NodeStatus.SUCCESS }
}

class StubControl extends ControlNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus { return NodeStatus.SUCCESS }
}

class StubDecorator extends DecoratorNode {
    pub fn init(self, name: str, config: NodeConfig) { self.setup(name, config) }

    pub fn tick(self) -> NodeStatus { return NodeStatus.SUCCESS }
}

fn portTypeOf(modelType: str) -> str {
    return match modelType {
        "double" => "float",
        "float" => "float",
        "bool" => "bool",
        "string" => "str",
        "int" => "int",
        _ => "any",
    }
}

fn modelPorts(el: Element) -> dict[str, PortInfo] {
    var out: dict[str, PortInfo] = {}
    for port in el.children {
        let dir = match port.name {
            "input_port" => PortDirection.INPUT,
            "output_port" => PortDirection.OUTPUT,
            _ => PortDirection.INOUT,
        }
        let info = PortInfo(dir, portTypeOf(if port.has("type") { port.attrs["type"] } else { "" }))
        if port.has("default") { info.setDefault(port.attrs["default"]) }
        out[port.attrs["name"]] = info
    }
    return out
}

fn nav2Factory() -> BehaviorTreeFactory {
    let f = BehaviorTreeFactory()
    let model = parse_xml(read_file(f"{NAV2_DIR}/nav2_tree_nodes.xml"))
    for el in model.children[0].children {
        let id = el.attrs["ID"]
        if f.manifests.has(id) { continue }
        let nodePorts = modelPorts(el)
        if el.name == "Action" {
            f.registerNodeType(id, NodeType.ACTION, nodePorts, fn(n: str, c: NodeConfig) -> TreeNode {
                return StubAction(n, c)
            })
        } elif el.name == "Condition" {
            f.registerNodeType(id, NodeType.CONDITION, nodePorts, fn(n: str, c: NodeConfig) -> TreeNode {
                return StubCondition(n, c)
            })
        } elif el.name == "Control" {
            f.registerNodeType(id, NodeType.CONTROL, nodePorts, fn(n: str, c: NodeConfig) -> TreeNode {
                return StubControl(n, c)
            })
        } elif el.name == "Decorator" {
            f.registerNodeType(id, NodeType.DECORATOR, nodePorts, fn(n: str, c: NodeConfig) -> TreeNode {
                return StubDecorator(n, c)
            })
        }
    }
    return f
}

fn treeFiles() -> list[str] {
    var names: list[str] = []
    for p in Path(NAV2_DIR).glob("*.xml") {
        if p.name() != "nav2_tree_nodes.xml" { names.push(p.name()) }
    }
    return sorted(names)
}

fn load(name: str) -> Tree { return nav2Factory().createTreeFromFile(f"{NAV2_DIR}/{name}") }

fn countNodes(tree: Tree) -> int {
    var count = 0
    tree.applyVisitor(fn(node: TreeNode) -> any { count += 1 })
    return count
}

fn test_nav2_node_model_registers_every_node_with_its_ports() -> void {
    let f = nav2Factory()
    assert_true(f.manifests.has("ComputePathToPose"))
    assert_eq(f.manifests["ComputePathToPose"].nodeType, NodeType.ACTION)
    assert_eq(f.manifests["RecoveryNode"].nodeType, NodeType.CONTROL)
    assert_eq(f.manifests["PipelineSequence"].nodeType, NodeType.CONTROL)
    assert_eq(f.manifests["RateController"].nodeType, NodeType.DECORATOR)
    assert_eq(f.manifests["GoalUpdated"].nodeType, NodeType.CONDITION)
    assert_true(f.manifests["ComputePathToPose"].ports.has("planner_id"))
    assert_eq(f.manifests["BackUp"].ports["backup_dist"].defaultText, "0.15")
    assert_eq(f.manifests["BackUp"].ports["error_code_id"].direction(), PortDirection.OUTPUT)
}

fn test_every_nav2_tree_file_loads() -> void {
    let names = treeFiles()
    assert_eq(names.len(), 12)
    for name in names {
        let tree = load(name)
        assert_true(countNodes(tree) > 3, name)
        assert_true(tree.rootNode() is not null, name)
    }
}

fn test_every_nav2_tree_ticks_with_stub_nodes() -> void {
    for name in treeFiles() {
        let tree = load(name)
        let status = tree.tickOnce()
        assert_true(
            status == NodeStatus.SUCCESS or
                status == NodeStatus.RUNNING or
                status == NodeStatus.FAILURE or
                status == NodeStatus.SKIPPED,
            name
        )
    }
}

fn test_navigate_to_pose_with_replanning_and_recovery_shape() -> void {
    let tree = load("navigate_to_pose_w_replanning_and_recovery.xml")
    assert_eq(tree.subtrees.len(), 1)
    assert_eq(tree.subtrees[0].treeId, "MainTree")
    let root = tree.root()
    assert_eq(root.registrationName(), "RecoveryNode")
    assert_eq(root.name(), "NavigateRecovery")
    assert_eq(root.config().inputPorts["number_of_retries"], "6")
    let top: any = root
    let kids = top.children()
    assert_eq(kids.len(), 2)
    assert_eq(kids[0].registrationName(), "PipelineSequence")
    assert_eq(kids[0].name(), "NavigateWithReplanning")
    assert_eq(kids[1].registrationName(), "Sequence")
    let pipeline: any = kids[0]
    var ids: list[str] = []
    for child in pipeline.children() { ids.push(child.registrationName()) }
    assert_eq(ids, ["ControllerSelector", "PlannerSelector", "RateController", "RecoveryNode"])
    assert_eq(countNodes(tree), 28)
}

fn test_nav2_port_remapping_and_defaults_are_applied() -> void {
    let tree = load("navigate_to_pose_w_replanning_and_recovery.xml")
    var compute: any = null
    tree.applyVisitor(fn(node: TreeNode) -> any {
        if node.registrationName() == "ComputePathToPose" {
            compute = node
        }
    })
    let conf = compute.config()
    assert_eq(conf.inputPorts["goal"], "{goal}")
    assert_eq(conf.outputPorts["path"], "{path}")
    assert_eq(conf.outputPorts["error_code_id"], "{compute_path_error_code}")
    assert_true(tree.rootBlackboard().getEntry("path") is not null)
    var spin: any = null
    tree.applyVisitor(fn(node: TreeNode) -> any {
        if node.registrationName() == "Spin" {
            spin = node
        }
    })
    assert_eq(spin.config().inputPorts["spin_dist"], "1.57")
    assert_eq(spin.config().inputPorts["time_allowance"], "10.0")
}

fn test_nav2_tree_text_outline() -> void {
    let tree = load("navigate_w_replanning_only_if_path_becomes_invalid.xml")
    let text = treeToText(tree.rootNode())
    assert_true(text.starts_with("----------------\n"))
    assert_true(text.contains("   ControllerSelector\n"))
    assert_true(text.contains("ComputePathToPose"))
    assert_true(text.contains("FollowPath"))
}

fn test_node_model_writer_includes_nav2_nodes() -> void {
    let f = nav2Factory()
    let model = parse_xml(writeTreeNodesModelXML(f, false))
    var ids: list[str] = []
    for el in model.children[0].children { ids.push(el.attrs["ID"]) }
    assert_true(ids.contains("BackUp"))
    assert_true(ids.contains("RoundRobin"))
    assert_false(ids.contains("Sequence"))
}
