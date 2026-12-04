#: BehaviorTreeFactory and the XML parser (BTCPP_format 4): node registration, tree creation, includes, subtree
#: remapping, and the node-model and tree writers.
from std.io import Path, read_file
from std.os import cwd
from std.xml import Element, XmlError, parse as xml_parse, to_string as xml_to_string
from jainav2.bt.types import NodeStatus, NodeType, PortInfo, PortDirection, BehaviorTreeException, LogicError, RuntimeError
from jainav2.bt.types import nodeTypeName, nodeTypeFromString, findForbiddenChar, isReservedAttribute, isAllowedPortName
from jainav2.bt.types import PRE_COND_NAMES, POST_COND_NAMES, demangleType, parseBool, ports, sameTypeName
from jainav2.bt.blackboard import Blackboard
from jainav2.bt.script import parseScript
from jainav2.bt.node import TreeNode, TreeNodeManifest, NodeConfig, ControlNode, DecoratorNode, SimpleActionNode
from jainav2.bt.node import SimpleConditionNode, SimpleDecoratorNode, isBlackboardPointer, stripBlackboardPointer
from jainav2.bt.node import getRemappedKey
from jainav2.bt.tree import Tree, Subtree
from jainav2.bt.controls import SequenceNode, ReactiveSequence, SequenceWithMemory, FallbackNode, ReactiveFallback
from jainav2.bt.controls import ParallelNode, ParallelAllNode, IfThenElseNode, WhileDoElseNode, SwitchNode
from jainav2.bt.controls import TryCatchNode, FinallyNode
from jainav2.bt.decorators import InverterNode, ForceSuccessNode, ForceFailureNode, RepeatNode, RetryNode
from jainav2.bt.decorators import KeepRunningUntilFailureNode, RunOnceNode, PreconditionNode, SubTreeNode, LoopNode
from jainav2.bt.decorators import EntryUpdatedDecorator
from jainav2.bt.actions import AlwaysSuccessNode, AlwaysFailureNode, SetBlackboardNode, UnsetBlackboardNode
from jainav2.bt.actions import ScriptNode, ScriptConditionNode, EntryUpdatedAction
from jainav2.bt.timing import DelayNode, TimeoutNode, SleepNode

const MAX_NESTING = 256

fn attr(element: Element, key: str) -> str {
    return if element.has(key) { element.attrs[key] } else { "" }
}

fn validateModelName(name: str, line: int) -> void {
    if name == "" {
        throw RuntimeError(f"Error at line {line}: Model/Node type name cannot be empty")
    }
    if name == "Root" or name == "root" {
        throw RuntimeError(
            f"Error at line {line}: 'Root' is a reserved name and cannot be used as a node type"
        )
    }
    let bad = findForbiddenChar(name)
    if bad != "" {
        throw RuntimeError(
            f"Error at line {line}: Model name '{name}' contains forbidden character '{bad}'"
        )
    }
}

fn validatePortName(name: str, line: int) -> void {
    if name == "" { throw RuntimeError(f"Error at line {line}: Port name cannot be empty") }
    if name[0] >= "0" and name[0] <= "9" {
        throw RuntimeError(f"Error at line {line}: Port name '{name}' cannot start with a digit")
    }
    let bad = findForbiddenChar(name)
    if bad != "" {
        throw RuntimeError(
            f"Error at line {line}: Port name '{name}' contains forbidden character '{bad}'"
        )
    }
    if isReservedAttribute(name) {
        throw RuntimeError(f"Error at line {line}: Port name '{name}' is a reserved attribute name")
    }
}

fn verifyError(line: int, text: str) -> RuntimeError {
    return RuntimeError(f"Error at line {line}: -> {text}")
}

#: Checks the structure of a document against the registered node types, as upstream's `VerifyXML`.
pub fn verifyXML(root: Element, registered: dict[str, NodeType]) -> void {
    if root.name != "root" { throw RuntimeError("The XML must have a root node called <root>") }
    var modelsRoot: Element? = null
    var extraModels: Element? = null
    for child in root.children {
        if child.name == "TreeNodesModel" {
            if modelsRoot is null {
                modelsRoot = child
            } elif extraModels is null {
                extraModels = child
            }
        }
    }
    if extraModels is not null {
        throw verifyError(extraModels.line, " Only a single node <TreeNodesModel> is supported")
    }
    if modelsRoot is not null {
        for node in root.children {
            let n = node.name
            if (n == "Action" or n == "Decorator" or n == "SubTree" or n == "Condition" or n == "Control") and
                not node.has("ID") {
                throw verifyError(node.line, "Error at line %d: -> The attribute [ID] is mandatory")
            }
        }
    }
    let treeCount = root.children.len()
    for btRoot in root.children {
        if btRoot.name == "BehaviorTree" { verifyNode(btRoot, 0, registered, treeCount) }
    }
}

fn verifyNode(node: Element, depth: int, registered: dict[str, NodeType], treeCount: int) -> void {
    if depth > MAX_NESTING {
        throw verifyError(
            node.line,
            f"Maximum XML nesting depth exceeded (limit: {MAX_NESTING}). The XML is too deeply nested."
        )
    }
    let childrenCount = node.children.len()
    let name = node.name
    let id = attr(node, "ID")
    let line = node.line
    let isBuiltin = name == "Decorator" or
        name == "Action" or
        name == "Condition" or
        name == "Control" or
        name == "SubTree"
    if isBuiltin and id == "" {
        throw verifyError(line, f"The tag <{name}> must have the attribute [ID]")
    }
    if name == "BehaviorTree" {
        if id == "" and treeCount > 1 {
            throw verifyError(line, "The tag <BehaviorTree> must have the attribute [ID]")
        }
        if id != "" { validateModelName(id, line) }
        if registered.has(id) {
            throw verifyError(
                line,
                "The attribute [ID] of tag <BehaviorTree> must not use the name of a registered Node"
            )
        }
        if childrenCount != 1 {
            throw verifyError(
                line,
                f"The tag <BehaviorTree> with ID '{id}' must have exactly 1 child"
            )
        }
    } elif name == "SubTree" {
        if childrenCount != 0 {
            throw verifyError(line, f"<SubTree> with ID '{id}' should not have any child")
        }
        validateModelName(id, line)
        if registered.has(id) {
            throw verifyError(
                line,
                "The attribute [ID] of tag <SubTree> must not use the name of a registered Node"
            )
        }
    } else {
        let lookup = if isBuiltin { id } else { name }
        validateModelName(lookup, line)
        if not registered.has(lookup) { throw verifyError(line, f"Node not recognized: {lookup}") }
        let kind = registered[lookup]
        if kind == NodeType.DECORATOR {
            if childrenCount != 1 {
                throw verifyError(line, f"The node '{lookup}' must have exactly 1 child")
            }
        } elif kind == NodeType.CONTROL {
            if childrenCount == 0 {
                throw verifyError(line, f"The node '{lookup}' must have 1 or more children")
            }
            if lookup == "TryCatch" and childrenCount < 2 {
                throw verifyError(line, "The node 'TryCatch' must have at least 2 children")
            }
            if lookup == "Finally" and childrenCount != 2 {
                throw verifyError(line, "The node 'Finally' must have exactly 2 children")
            }
            if lookup == "ReactiveSequence" {
                var asyncCount = 0
                for child in node.children {
                    if not registered.has(child.name) {
                        throw verifyError(child.line, f"Unknown node type: {child.name}")
                    }
                    if registered[child.name] == NodeType.CONTROL and
                        (child.name == "AsyncSequence" or child.name == "AsyncFallback") {
                        asyncCount += 1
                        if asyncCount > 1 {
                            throw verifyError(
                                line,
                                "A ReactiveSequence cannot have more than one async child."
                            )
                        }
                    }
                }
            }
        } elif kind == NodeType.ACTION or kind == NodeType.CONDITION {
            if childrenCount != 0 {
                throw verifyError(line, f"The node '{lookup}' must not have any child")
            }
        }
    }
    for child in node.children { verifyNode(child, depth + 1, registered, treeCount) }
}

fn parseModelPorts(modelNode: Element) -> dict[str, PortInfo] {
    var out: dict[str, PortInfo] = {}
    for pair in [
        ("input_port", PortDirection.INPUT),
        ("output_port", PortDirection.OUTPUT),
        ("inout_port", PortDirection.INOUT),
    ] {
        for portNode in modelNode.find_all(pair[0]) {
            let info = PortInfo(pair[1])
            let portName = attr(portNode, "name")
            if not portNode.has("name") {
                throw RuntimeError("Missing attribute [name] in port (SubTree model)")
            }
            validatePortName(portName, portNode.line)
            if portNode.has("default") { info.setDefault(portNode.attrs["default"]) }
            if portNode.has("description") { info.setDescription(portNode.attrs["description"]) }
            out[portName] = info
        }
    }
    return out
}

#: Loads XML documents and instantiates trees from them.
pub class XMLParser {
    pub var factory: BehaviorTreeFactory
    pub var openedDocs: list[Element]
    pub var treeRoots: dict[str, Element]
    pub var treeSources: dict[str, str]
    pub var currentPath: str
    pub var includeStack: list[str]
    pub var subtreeModels: dict[str, dict[str, PortInfo]]
    pub var suffixCount: int

    pub fn init(self, factory: BehaviorTreeFactory) {
        self.factory = factory
        self.openedDocs = []
        self.treeRoots = {}
        self.treeSources = {}
        self.currentPath = cwd()
        self.includeStack = []
        self.subtreeModels = {}
        self.suffixCount = 0
    }

    pub fn clearInternalState(self) -> void {
        self.suffixCount = 0
        self.currentPath = cwd()
        self.openedDocs = []
        self.treeRoots = {}
        self.treeSources = {}
    }

    pub fn registeredBehaviorTrees(self) -> list[str] { return sorted(list(self.treeRoots.keys())) }

    fn parseDocument(self, text: str) -> Element {
        try {
            return xml_parse(text)
        } catch err: XmlError {
            throw RuntimeError(f"Error parsing the XML: {err.message}")
        }
    }

    pub fn loadFromText(self, text: str, addIncludes: bool = true) -> void {
        let doc = self.parseDocument(text)
        self.openedDocs.push(doc)
        self.includeStack = []
        self.loadLast(doc, addIncludes)
    }

    pub fn loadFromFile(self, filepath: str, addIncludes: bool = true) -> void {
        let absolute = self.absolutePath(filepath)
        var text = ""
        try {
            text = read_file(absolute)
        } catch err: Error {
            throw RuntimeError(f"Error parsing the XML: could not open {filepath}")
        }
        let doc = self.parseDocument(text)
        self.openedDocs.push(doc)
        self.currentPath = Path(absolute).parent().to_str()
        self.includeStack = [Path(absolute).normalize().to_str()]
        self.loadLast(doc, addIncludes)
    }

    fn absolutePath(self, filepath: str) -> str {
        let p = Path(filepath)
        if p.is_absolute() { return p.to_str() }
        return Path(cwd()).join(filepath).to_str()
    }

    fn loadLast(self, doc: Element, addIncludes: bool) -> void {
        try {
            self.loadDoc(doc, addIncludes)
        } catch err: Error {
            self.openedDocs.pop()
            throw err
        }
    }

    fn loadDoc(self, root: Element, addIncludes: bool) -> void {
        if not root.has("BTCPP_format") {
            print(
                "Warnings: The first tag of the XML (<root>) should contain the attribute [BTCPP_format=\"4\"]"
            )
            print("Please check if your XML is compatible with version 4.x of BT.CPP")
        }
        for incl in root.find_all("include") {
            if not addIncludes { break }
            if not incl.has("path") {
                throw RuntimeError("Invalid <include> tag: missing 'path' attribute")
            }
            var filePath = Path(incl.attrs["path"])
            if incl.has("ros_pkg") {
                if filePath.is_absolute() {
                    print(
                        "WARNING: <include path=\"...\"> contains an absolute path.\nAttribute [ros_pkg] will be ignored."
                    )
                } else {
                    throw RuntimeError(
                        "Using attribute [ros_pkg] in <include>, but this library was compiled without ROS support. Recompile the BehaviorTree.CPP using catkin"
                    )
                }
            }
            if not filePath.is_absolute() {
                filePath = Path(self.currentPath).join(filePath.to_str())
            }
            let key = filePath.normalize().to_str()
            if self.includeStack.contains(key) {
                throw RuntimeError(
                    f"Cyclic <include> detected: the file [{key}] includes itself, directly or through other files"
                )
            }
            var text = ""
            try {
                text = read_file(key)
            } catch err: Error {
                throw RuntimeError(f"Error parsing the XML: could not open {key}")
            }
            let nextDoc = self.parseDocument(text)
            self.openedDocs.push(nextDoc)
            let previous = self.currentPath
            self.currentPath = filePath.parent().to_str()
            self.includeStack.push(key)
            self.loadLast(nextDoc, addIncludes)
            self.includeStack.pop()
            self.currentPath = previous
        }
        var registered: dict[str, NodeType] = {}
        for id in self.factory.manifests.keys() {
            registered[id] = self.factory.manifests[id].nodeType
        }
        verifyXML(root, registered)
        for models in root.find_all("TreeNodesModel") {
            for sub in models.find_all("SubTree") {
                let id = sub.get("ID")
                if id is null {
                    throw RuntimeError(
                        "Missing attribute 'ID' in SubTree element within TreeNodesModel"
                    )
                }
                let modelPorts = parseModelPorts(sub)
                if not self.subtreeModels.has(id) { self.subtreeModels[id] = {} }
                for p in modelPorts.keys() { self.subtreeModels[id][p] = modelPorts[p] }
            }
        }
        let source = if self.includeStack.len() == 0 {
            "<inline XML>"
        } else {
            self.includeStack[self.includeStack.len() - 1]
        }
        var idsInDocument: set[str] = set()
        for bt in root.find_all("BehaviorTree") {
            var treeName = ""
            if bt.has("ID") {
                treeName = bt.attrs["ID"]
            } else {
                treeName = f"BehaviorTree_{self.suffixCount}"
                self.suffixCount += 1
            }
            let repeated = idsInDocument.has(treeName)
            idsInDocument.add(treeName)
            if repeated or self.treeSources.has(treeName) and self.treeSources[treeName] != source {
                let origin = if repeated { source } else { self.treeSources[treeName] }
                print(
                    f"Warning: BehaviorTree ID [{treeName}] in [{source}] replaces the one previously registered from [{origin}]"
                )
            }
            self.treeRoots[treeName] = bt
            self.treeSources[treeName] = source
        }
    }

    pub fn instantiateTree(self, rootBlackboard: Blackboard, mainTreeId: str = "") -> Tree {
        let tree = Tree()
        var mainId = mainTreeId
        if mainId == "" {
            if self.openedDocs.len() == 0 {
                throw RuntimeError("XMLParser::instantiateTree: no XML document was loaded")
            }
            let first = self.openedDocs[0]
            if first.has("main_tree_to_execute") {
                mainId = first.attrs["main_tree_to_execute"]
            } elif self.treeRoots.len() == 1 {
                mainId = list(self.treeRoots.keys())[0]
            } else {
                throw RuntimeError("[main_tree_to_execute] was not specified correctly")
            }
        }
        var ancestors: list[str] = []
        self.recursivelyCreateSubtree(mainId, "", "", tree, rootBlackboard, null, ancestors)
        tree.initialize()
        return tree
    }

    fn createNodeFromXML(
        self,
        element: Element,
        blackboard: Blackboard,
        parentNode: TreeNode?,
        prefixPath: str,
        tree: Tree
    ) -> TreeNode {
        let elementName = element.name
        let elementId = element.get("ID")
        let kind = nodeTypeFromString(elementName)
        var typeId = ""
        if kind == NodeType.UNDEFINED {
            if not self.factory.builders.has(elementName) {
                throw RuntimeError(f"{elementName} is not a registered node")
            }
            typeId = elementName
            if elementId is not null {
                throw RuntimeError(f"Attribute [ID] is not allowed in <{typeId}>")
            }
        } else {
            if elementId is null {
                throw RuntimeError(f"Attribute [ID] is mandatory in <{typeId}>")
            }
            typeId = elementId
        }
        let attrName = element.get("name")
        let instanceName = if attrName is not null { attrName } else { typeId }
        if attrName is not null { validateInstanceName(instanceName, element.line) }

        var manifest: TreeNodeManifest? = null
        if self.factory.manifests.has(typeId) { manifest = self.factory.manifests[typeId] }

        var portRemap: dict[str, str] = {}
        var otherAttributes: dict[str, str] = {}
        for portName in element.attrs.keys() {
            let portValue = element.attrs[portName]
            if isAllowedPortName(portName) {
                if manifest is not null {
                    if not manifest.ports.has(portName) {
                        throw RuntimeError(
                            f"a port with name [{portName}] is found in the XML (<{elementName}>, line {element.line}) but not in the providedPorts() of its registered node type."
                        )
                    }
                    let model = manifest.ports[portName]
                    let isBb = portValue.len() >= 3 and
                        portValue[0] == "{" and
                        portValue[portValue.len() - 1] == "}"
                    let conv = model.converter()
                    if not isBb and conv is not null and model.isStronglyTyped() {
                        try {
                            conv(portValue)
                        } catch err: Error {
                            throw LogicError(
                                f"The port with name \"{portName}\" and value \"{portValue}\" can not be converted to {demangleType(model.typeName)}"
                            )
                        }
                    }
                }
                portRemap[portName] = portValue
            } elif not isReservedAttribute(portName) {
                var declared = manifest is not null and manifest.ports.has(portName)
                if not declared and kind == NodeType.SUBTREE and self.subtreeModels.has(typeId) {
                    declared = self.subtreeModels[typeId].has(portName)
                }
                if declared {
                    throw RuntimeError(
                        f"A port with name [{portName}] is found in the XML ({typeId}, line {element.line}) and is declared, but the name cannot be used as a port. A port name must begin with an alphabetic character. Rename the port, for example [_my_port] to [my_port]."
                    )
                }
                otherAttributes[portName] = portValue
            }
        }

        let config = NodeConfig()
        config.blackboard = blackboard
        config.path = prefixPath + instanceName
        config.uid = tree.getUID()
        config.manifest = manifest
        if typeId == instanceName { config.path = config.path + "::" + str(config.uid) }
        for condName in PRE_COND_NAMES {
            if element.has(condName) {
                config.preConditions[condName] = element.attrs[condName]
                if otherAttributes.has(condName) { otherAttributes.remove(condName) }
            }
        }
        for condName in POST_COND_NAMES {
            if element.has(condName) {
                config.postConditions[condName] = element.attrs[condName]
                if otherAttributes.has(condName) { otherAttributes.remove(condName) }
            }
        }
        config.otherAttributes = otherAttributes

        var made: TreeNode? = null
        if kind == NodeType.SUBTREE {
            config.inputPorts = portRemap
            let sub: any = self.factory.instantiateTreeNode(instanceName, "SubTree", config)
            sub.setSubtreeID(typeId)
            made = sub
        } else {
            if manifest is null {
                throw RuntimeError(
                    f"Missing manifest for element_ID: {elementId}. It shouldn't happen. Please report this issue."
                )
            }
            for nameInSubtree in portRemap.keys() {
                if not manifest.ports.has(nameInSubtree) {
                    throw RuntimeError(
                        f"Possible typo? In the XML, you tried to remap port \"{nameInSubtree}\" in node [{config.path}(type {typeId})], but the manifest/model of this node does not contain a port with this name."
                    )
                }
            }
            for portName in manifest.ports.keys() {
                let info = manifest.ports[portName]
                if not portRemap.has(portName) { continue }
                let key = getRemappedKey(portName, portRemap[portName])
                if key is null { continue }
                let prev = blackboard.entryInfo(key)
                if prev is not null {
                    let mismatch = prev.isStronglyTyped() and
                        info.isStronglyTyped() and
                        not sameTypeName(prev.typeName, info.typeName)
                    if mismatch and prev.typeName != "str" {
                        blackboard.debugMessage()
                        throw RuntimeError(
                            f"The creation of the tree failed because the port [{key}] was initially created with type [{demangleType(prev.typeName)}] and, later type [{demangleType(info.typeName)}] was used somewhere else."
                        )
                    }
                } else {
                    blackboard.createEntry(key, info)
                }
            }
            for portName in portRemap.keys() {
                if manifest.ports.has(portName) {
                    let direction = manifest.ports[portName].direction()
                    if direction != PortDirection.OUTPUT and not config.inputPorts.has(portName) {
                        config.inputPorts[portName] = portRemap[portName]
                    }
                    if direction != PortDirection.INPUT and not config.outputPorts.has(portName) {
                        config.outputPorts[portName] = portRemap[portName]
                    }
                }
            }
            for portName in manifest.ports.keys() {
                let info = manifest.ports[portName]
                let defaultText = info.defaultText
                if defaultText != "" {
                    let direction = info.direction()
                    if direction != PortDirection.OUTPUT and not config.inputPorts.has(portName) {
                        config.inputPorts[portName] = defaultText
                    }
                    if direction != PortDirection.INPUT and
                        not config.outputPorts.has(portName) and
                        isBlackboardPointer(defaultText) {
                        config.outputPorts[portName] = defaultText
                    }
                }
            }
            made = self.factory.instantiateTreeNode(instanceName, typeId, config)
        }
        let node = made
        if node is null { throw RuntimeError("node was not created") }
        if parentNode is not null {
            let parent: any = parentNode
            if parentNode is ControlNode {
                parent.addChild(node)
            } elif parentNode is DecoratorNode {
                parent.setChild(node)
            }
        }
        return node
    }

    fn recursivelyCreateSubtree(
        self,
        treeId: str,
        treePath: str,
        prefixPath: str,
        tree: Tree,
        blackboard: Blackboard,
        rootNode: TreeNode?,
        ancestors: list[str]
    ) -> void {
        if ancestors.contains(treeId) {
            throw RuntimeError(
                f"Recursive behavior tree cycle detected: tree '{treeId}' references itself (directly or indirectly)"
            )
        }
        ancestors.push(treeId)
        if not self.treeRoots.has(treeId) {
            throw RuntimeError(f"Can't find a tree with name: {treeId}")
        }
        let rootElement = self.treeRoots[treeId].children[0]
        let sub = Subtree(blackboard, treePath, treeId)
        tree.subtrees.push(sub)
        self.createRecursive(rootNode, sub, prefixPath, rootElement, 0, tree, blackboard, ancestors)
        ancestors.pop()
    }

    fn createRecursive(
        self,
        parentNode: TreeNode?,
        sub: Subtree,
        prefix: str,
        element: Element,
        depth: int,
        tree: Tree,
        blackboard: Blackboard,
        ancestors: list[str]
    ) -> void {
        if depth > MAX_NESTING {
            throw RuntimeError(
                f"Maximum XML nesting depth exceeded during tree instantiation (limit: {MAX_NESTING}). The XML is too deeply nested."
            )
        }
        let node = self.createNodeFromXML(element, blackboard, parentNode, prefix, tree)
        sub.nodes.push(node)
        if node.nodeType() != NodeType.SUBTREE {
            for child in element.children {
                self.createRecursive(
                    node,
                    sub,
                    prefix,
                    child,
                    depth + 1,
                    tree,
                    blackboard,
                    ancestors
                )
            }
            return
        }
        let newBb = Blackboard.create(blackboard)
        let subtreeId = attr(element, "ID")
        var remapping: dict[str, str] = {}
        var doAutoremap = false
        for attrName in element.attrs.keys() {
            var attrValue = element.attrs[attrName]
            if attrValue == "{=}" { attrValue = "{" + attrName + "}" }
            if attrName == "_autoremap" {
                doAutoremap = parseBool(attrValue)
                newBb.enableAutoRemapping(doAutoremap)
                continue
            }
            if not isAllowedPortName(attrName) { continue }
            if not remapping.has(attrName) { remapping[attrName] = attrValue }
        }
        if self.subtreeModels.has(subtreeId) {
            let modelPorts = self.subtreeModels[subtreeId]
            for portName in modelPorts.keys() {
                let info = modelPorts[portName]
                let defaultText = info.defaultText
                if not remapping.has(portName) and
                    doAutoremap and
                    info.direction() == PortDirection.INPUT and
                    defaultText != "" and
                    not isBlackboardPointer(defaultText) and
                    newBb.getEntry(portName) is null {
                    remapping[portName] = defaultText
                }
                if not remapping.has(portName) and not doAutoremap {
                    if defaultText == "" {
                        throw RuntimeError(
                            f"In the <TreeNodesModel> the <Subtree ID=\"{subtreeId}\"> is defining a mandatory port called [{portName}], but you are not remapping it"
                        )
                    }
                    remapping[portName] = defaultText
                }
            }
        }
        for attrName in remapping.keys() {
            let attrValue = remapping[attrName]
            if isBlackboardPointer(attrValue) {
                newBb.addSubtreeRemapping(attrName, stripBlackboardPointer(attrValue))
            } else {
                newBb.enableAutoRemapping(false)
                newBb.set(attrName, attrValue)
                newBb.enableAutoRemapping(doAutoremap)
            }
        }
        var subtreePath = sub.instanceName
        if subtreePath != "" { subtreePath = subtreePath + "/" }
        let given = element.get("name")
        if given is not null {
            subtreePath = subtreePath + given
        } else {
            subtreePath = subtreePath + subtreeId + "::" + str(node.UID())
        }
        for other in tree.subtrees {
            if other.instanceName == subtreePath {
                throw RuntimeError(
                    f"Duplicate SubTree path detected: '{subtreePath}'. SubTree nodes in the same tree cannot share a 'name' attribute, even under different parent nodes. Please use unique names or omit the 'name' attribute to auto-generate unique paths."
                )
            }
        }
        self.recursivelyCreateSubtree(
            subtreeId,
            subtreePath,
            subtreePath + "/",
            tree,
            newBb,
            node,
            ancestors
        )
    }
}

fn validateInstanceName(name: str, line: int) -> void {
    if name == "" { return }
    for ch in name.chars() {
        let code = ord(ch)
        if code < 32 and code != 9 and code != 10 and code != 13 or code == 127 {
            throw RuntimeError(
                f"Error at line {line}: Instance name '{name}' contains invalid control character (ASCII {code})"
            )
        }
    }
}

#: Creates nodes by registration ID and trees from XML.
pub class BehaviorTreeFactory {
    pub var builders: dict[str, fn(str, NodeConfig) -> TreeNode]
    pub var manifests: dict[str, TreeNodeManifest]
    pub var builtinIds: list[str]
    pub var enums: dict[str, int]
    pub var parser: XMLParser

    pub fn init(self) {
        self.builders = {}
        self.manifests = {}
        self.builtinIds = []
        self.enums = {}
        self.parser = XMLParser(self)
        self.registerBuiltins()
    }

    fn registerBuiltins(self) -> void {
        let none: dict[str, PortInfo] = {}
        let C = NodeType.CONTROL
        let D = NodeType.DECORATOR
        let A = NodeType.ACTION
        self.registerNodeType("Fallback", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return FallbackNode(n, c)
        })
        self.registerNodeType("AsyncFallback", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            let node = FallbackNode(n, c)
            node.asynch = true
            node.registrationId = "AsyncFallback"
            return node
        })
        self.registerNodeType("Sequence", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return SequenceNode(n, c)
        })
        self.registerNodeType("AsyncSequence", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            let node = SequenceNode(n, c)
            node.asynch = true
            node.registrationId = "AsyncSequence"
            return node
        })
        self.registerNodeType("SequenceWithMemory", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return SequenceWithMemory(n, c)
        })
        self.registerNodeType("Parallel", C, ParallelNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return ParallelNode(n, c)
        })
        self.registerNodeType("ParallelAll", C, ParallelAllNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return ParallelAllNode(n, c)
        })
        self.registerNodeType("ReactiveSequence", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return ReactiveSequence(n, c)
        })
        self.registerNodeType("ReactiveFallback", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return ReactiveFallback(n, c)
        })
        self.registerNodeType("IfThenElse", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return IfThenElseNode(n, c)
        })
        self.registerNodeType("WhileDoElse", C, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return WhileDoElseNode(n, c)
        })
        self.registerNodeType("TryCatch", C, TryCatchNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return TryCatchNode(n, c)
        })
        self.registerNodeType("Finally", C, FinallyNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return FinallyNode(n, c)
        })
        self.registerNodeType("Inverter", D, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return InverterNode(n, c)
        })
        self.registerNodeType("RetryUntilSuccessful", D, RetryNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return RetryNode(n, c)
        })
        self.registerNodeType("KeepRunningUntilFailure", D, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return KeepRunningUntilFailureNode(n, c)
        })
        self.registerNodeType("Repeat", D, RepeatNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return RepeatNode(n, c)
        })
        self.registerNodeType("Timeout", D, TimeoutNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return TimeoutNode(n, c)
        })
        self.registerNodeType("Delay", D, DelayNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return DelayNode(n, c)
        })
        self.registerNodeType("RunOnce", D, RunOnceNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return RunOnceNode(n, c)
        })
        self.registerNodeType("ForceSuccess", D, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return ForceSuccessNode(n, c)
        })
        self.registerNodeType("ForceFailure", D, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return ForceFailureNode(n, c)
        })
        self.registerNodeType("AlwaysSuccess", A, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return AlwaysSuccessNode(n, c)
        })
        self.registerNodeType("AlwaysFailure", A, none, fn(n: str, c: NodeConfig) -> TreeNode {
            return AlwaysFailureNode(n, c)
        })
        self.registerNodeType("Script", A, ScriptNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return ScriptNode(n, c)
        })
        self.registerNodeType("ScriptCondition", NodeType.CONDITION, ScriptConditionNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return ScriptConditionNode(n, c)
        })
        self.registerNodeType("SetBlackboard", A, SetBlackboardNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return SetBlackboardNode(n, c)
        })
        self.registerNodeType("Sleep", A, SleepNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return SleepNode(n, c)
        })
        self.registerNodeType("UnsetBlackboard", A, UnsetBlackboardNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return UnsetBlackboardNode(n, c)
        })
        self.registerNodeType("SubTree", NodeType.SUBTREE, SubTreeNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return SubTreeNode(n, c)
        })
        self.registerNodeType("Precondition", D, PreconditionNode.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return PreconditionNode(n, c)
        })
        self.registerNodeType("Switch2", C, SwitchNode.portsFor(2), fn(n: str, c: NodeConfig) -> TreeNode {
            return SwitchNode(n, c, 2)
        })
        self.registerNodeType("Switch3", C, SwitchNode.portsFor(3), fn(n: str, c: NodeConfig) -> TreeNode {
            return SwitchNode(n, c, 3)
        })
        self.registerNodeType("Switch4", C, SwitchNode.portsFor(4), fn(n: str, c: NodeConfig) -> TreeNode {
            return SwitchNode(n, c, 4)
        })
        self.registerNodeType("Switch5", C, SwitchNode.portsFor(5), fn(n: str, c: NodeConfig) -> TreeNode {
            return SwitchNode(n, c, 5)
        })
        self.registerNodeType("Switch6", C, SwitchNode.portsFor(6), fn(n: str, c: NodeConfig) -> TreeNode {
            return SwitchNode(n, c, 6)
        })
        self.registerNodeType("LoopInt", D, LoopNode.portsFor("int"), fn(n: str, c: NodeConfig) -> TreeNode {
            return LoopNode(n, c, "int")
        })
        self.registerNodeType("LoopBool", D, LoopNode.portsFor("bool"), fn(n: str, c: NodeConfig) -> TreeNode {
            return LoopNode(n, c, "bool")
        })
        self.registerNodeType("LoopDouble", D, LoopNode.portsFor("float"), fn(n: str, c: NodeConfig) -> TreeNode {
            return LoopNode(n, c, "float")
        })
        self.registerNodeType("LoopString", D, LoopNode.portsFor("str"), fn(n: str, c: NodeConfig) -> TreeNode {
            return LoopNode(n, c, "str")
        })
        self.registerNodeType("WasEntryUpdated", A, EntryUpdatedAction.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return EntryUpdatedAction(n, c)
        })
        self.registerNodeType("SkipUnlessUpdated", D, EntryUpdatedDecorator.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return EntryUpdatedDecorator(n, c, NodeStatus.SKIPPED)
        })
        self.registerNodeType("WaitValueUpdate", D, EntryUpdatedDecorator.providedPorts(), fn(n: str, c: NodeConfig) -> TreeNode {
            return EntryUpdatedDecorator(n, c, NodeStatus.RUNNING)
        })
        self.builtinIds = list(self.builders.keys())
    }

    pub fn builtinNodes(self) -> list[str] { return self.builtinIds }

    #: Register a node type: its ID, kind, ports (`ports(InputPort(...), ...)`) and a `fn(name, config) -> TreeNode`.
    pub fn registerNodeType(
        self,
        id: str,
        kind: NodeType,
        nodePorts: dict[str, PortInfo],
        builder: fn(str, NodeConfig) -> TreeNode
    ) -> void {
        self.registerBuilder(TreeNodeManifest(kind, id, nodePorts), builder)
    }

    pub fn registerBuilder(
        self,
        manifest: TreeNodeManifest,
        builder: fn(str, NodeConfig) -> TreeNode
    ) -> void {
        if self.builders.has(manifest.registrationId) {
            throw BehaviorTreeException(f"ID [{manifest.registrationId}] already registered")
        }
        self.builders[manifest.registrationId] = builder
        self.manifests[manifest.registrationId] = manifest
    }

    pub fn unregisterBuilder(self, id: str) -> bool {
        if self.builtinIds.contains(id) {
            throw LogicError(f"You can not remove the builtin registration ID [{id}]")
        }
        if not self.builders.has(id) { return false }
        self.builders.remove(id)
        self.manifests.remove(id)
        return true
    }

    pub fn registerSimpleAction(
        self,
        id: str,
        functor: fn(TreeNode) -> NodeStatus,
        nodePorts: dict[str, PortInfo] = {}
    ) -> void {
        self.registerNodeType(id, NodeType.ACTION, nodePorts, fn(n: str, c: NodeConfig) -> TreeNode {
            return SimpleActionNode(n, functor, c)
        })
    }

    pub fn registerSimpleCondition(
        self,
        id: str,
        functor: fn(TreeNode) -> NodeStatus,
        nodePorts: dict[str, PortInfo] = {}
    ) -> void {
        self.registerNodeType(id, NodeType.CONDITION, nodePorts, fn(n: str, c: NodeConfig) -> TreeNode {
            return SimpleConditionNode(n, functor, c)
        })
    }

    pub fn registerSimpleDecorator(
        self,
        id: str,
        functor: fn(NodeStatus, TreeNode) -> NodeStatus,
        nodePorts: dict[str, PortInfo] = {}
    ) -> void {
        self.registerNodeType(id, NodeType.DECORATOR, nodePorts, fn(n: str, c: NodeConfig) -> TreeNode {
            return SimpleDecoratorNode(n, functor, c)
        })
    }

    pub fn addMetadataToManifest(self, id: str, metadata: list[tuple[str, str]]) -> void {
        if not self.manifests.has(id) { throw RuntimeError("addMetadataToManifest: wrong ID") }
        self.manifests[id].metadata = metadata
    }

    pub fn registerScriptingEnum(self, name: str, value: int) -> void {
        if self.enums.has(name) {
            if self.enums[name] != value {
                throw LogicError(
                    f"Registering the enum [{name}] twice with different values, first {self.enums[name]} and later {value}"
                )
            }
        } else {
            self.enums[name] = value
        }
    }

    pub fn registerBehaviorTreeFromText(self, text: str) -> void { self.parser.loadFromText(text) }

    pub fn registerBehaviorTreeFromFile(self, path: str) -> void { self.parser.loadFromFile(path) }

    pub fn registeredBehaviorTrees(self) -> list[str] {
        return self.parser.registeredBehaviorTrees()
    }

    pub fn clearRegisteredBehaviorTrees(self) -> void { self.parser.clearInternalState() }

    pub fn instantiateTreeNode(self, name: str, id: str, config: NodeConfig) -> TreeNode {
        if not self.manifests.has(id) {
            throw RuntimeError(f"BehaviorTreeFactory: ID [{id}] not registered")
        }
        let node = self.builders[id](name, config)
        node.setRegistrationID(id)
        node.conf.enums = self.enums
        for index in 0..PRE_COND_NAMES.len() {
            let key = PRE_COND_NAMES[index]
            if config.preConditions.has(key) {
                node.preScripts[index] = self.parseCondition(config.preConditions[key])
            }
        }
        for index in 0..POST_COND_NAMES.len() {
            let key = POST_COND_NAMES[index]
            if config.postConditions.has(key) {
                node.postScripts[index] = self.parseCondition(config.postConditions[key])
            }
        }
        return node
    }

    fn parseCondition(self, script: str) -> any {
        let parsed = parseScript(script)
        if not parsed.ok { throw LogicError(f"Error in the script \"{script}\"\n{parsed.error}") }
        return parsed.value
    }

    fn finishTree(self, tree: Tree) -> Tree {
        tree.manifests = self.manifests
        return tree
    }

    fn mainTreeIdOf(self, root: Element?) -> str {
        if root is null { return "" }
        if root.has("main_tree_to_execute") { return root.attrs["main_tree_to_execute"] }
        var count = 0
        var single = ""
        for bt in root.find_all("BehaviorTree") {
            count += 1
            if bt.has("ID") { single = bt.attrs["ID"] }
        }
        return if count == 1 and single != "" { single } else { "" }
    }

    fn loadAndResolve(self, mainId: str, text: str, path: str) -> str {
        let before = self.parser.registeredBehaviorTrees()
        if text != "" {
            self.parser.loadFromText(text)
        } else {
            self.parser.loadFromFile(path)
        }
        if mainId == "" {
            var added: list[str] = []
            for name in self.parser.registeredBehaviorTrees() {
                if not before.contains(name) { added.push(name) }
            }
            if added.len() == 1 { return added[0] }
        }
        return mainId
    }

    static fn rootOf(text: str) -> Element? {
        try {
            return xml_parse(text)
        } catch err: XmlError {
            return null
        }
    }

    #: Load `text` and instantiate its main tree.
    pub fn createTreeFromText(self, text: str, blackboard: Blackboard? = null) -> Tree {
        let bb = if blackboard is null { Blackboard.create() } else { blackboard }
        let mainId = self.mainTreeIdOf(BehaviorTreeFactory.rootOf(text))
        let resolved = self.loadAndResolve(mainId, text, "")
        return self.finishTree(self.parser.instantiateTree(bb, resolved))
    }

    #: Load an XML file (with its includes) and instantiate its main tree.
    pub fn createTreeFromFile(self, path: str, blackboard: Blackboard? = null) -> Tree {
        let bb = if blackboard is null { Blackboard.create() } else { blackboard }
        var text = ""
        try {
            text = read_file(path)
        } catch err: Error {
            text = ""
        }
        let mainId = self.mainTreeIdOf(BehaviorTreeFactory.rootOf(text))
        let resolved = self.loadAndResolve(mainId, "", path)
        return self.finishTree(self.parser.instantiateTree(bb, resolved))
    }

    #: Instantiate an already registered tree by ID.
    pub fn createTree(self, treeName: str, blackboard: Blackboard? = null) -> Tree {
        let bb = if blackboard is null { Blackboard.create() } else { blackboard }
        return self.finishTree(self.parser.instantiateTree(bb, treeName))
    }
}

fn portElement(name: str, info: PortInfo) -> Element {
    let tag = match info.direction() {
        PortDirection.INPUT => "input_port",
        PortDirection.OUTPUT => "output_port",
        PortDirection.INOUT => "inout_port",
    }
    let el = Element(tag, {"name": name})
    if info.typeName != "" { el.set("type", demangleType(info.typeName)) }
    if info.hasDefault() { el.set("default", info.defaultText) }
    if info.descriptionText != "" { el.text = info.descriptionText }
    return el
}

fn modelElement(manifest: TreeNodeManifest) -> Element {
    let el = Element(nodeTypeName(manifest.nodeType), {"ID": manifest.registrationId})
    var entries: list[tuple[int, str, PortInfo]] = []
    for name in manifest.ports.keys() {
        let info = manifest.ports[name]
        entries.push((info.direction().ordinal(), name, info))
    }
    for entry in sorted(entries, fn(e: tuple[int, str, PortInfo]) -> str { return str(e[0]) + e[1] }) {
        el.append(portElement(entry[1], entry[2]))
    }
    if manifest.metadata.len() > 0 {
        let fields = Element("MetadataFields")
        for item in manifest.metadata { fields.append(Element("Metadata", {item[0]: item[1]})) }
        el.append(fields)
    }
    return el
}

fn modelsElement(manifests: dict[str, TreeNodeManifest], skip: list[str]) -> Element {
    let models = Element("TreeNodesModel")
    for id in sorted(list(manifests.keys())) {
        if not skip.contains(id) { models.append(modelElement(manifests[id])) }
    }
    return models
}

#: The Groot2 node model of every registered node type (builtin ones only when `includeBuiltin`).
pub fn writeTreeNodesModelXML(factory: BehaviorTreeFactory, includeBuiltin: bool = false) -> str {
    let root = Element("root", {"BTCPP_format": "4", "BTCPP_version": "4.11"})
    root.append(modelsElement(factory.manifests, if includeBuiltin {
        []
    } else {
        factory.builtinIds
    }))
    return xml_to_string(root, 4)
}

fn nodeElement(treeNode: TreeNode, addMetadata: bool) -> Element {
    let node: any = treeNode
    let el = Element(node.registrationName())
    if treeNode is SubTreeNode {
        el.set("ID", node.subtreeID())
        if node.name() != node.subtreeID() { el.set("name", node.name()) }
        if addMetadata { el.set("_fullpath", node.config().path) }
    } else {
        el.set("name", node.name())
    }
    if addMetadata { el.set("_uid", str(node.UID())) }
    let conf = node.config()
    for key in conf.inputPorts.keys() { el.set(key, conf.inputPorts[key]) }
    for key in conf.outputPorts.keys() {
        if not conf.inputPorts.has(key) { el.set(key, conf.outputPorts[key]) }
    }
    for key in PRE_COND_NAMES {
        if conf.preConditions.has(key) { el.set(key, conf.preConditions[key]) }
    }
    for key in POST_COND_NAMES {
        if conf.postConditions.has(key) { el.set(key, conf.postConditions[key]) }
    }
    if treeNode is ControlNode {
        for child in node.children() { el.append(nodeElement(child, addMetadata)) }
    } elif treeNode is DecoratorNode {
        let child = node.child()
        if node.nodeType() != NodeType.SUBTREE and child is not null {
            el.append(nodeElement(child, addMetadata))
        }
    }
    return el
}

#: The tree as XML: one `<BehaviorTree>` per subtree instance plus the node models.
pub fn writeTreeToXML(
    tree: Tree,
    addMetadata: bool = false,
    addBuiltinModels: bool = false
) -> str {
    let root = Element("root", {"BTCPP_format": "4", "BTCPP_version": "4.11"})
    for sub in tree.subtrees {
        let el = Element("BehaviorTree", {"ID": sub.treeId, "_fullpath": sub.instanceName})
        el.append(nodeElement(sub.nodes[0], addMetadata))
        root.append(el)
    }
    let builtin = BehaviorTreeFactory().builtinIds
    root.append(modelsElement(tree.manifests, if addBuiltinModels { [] } else { builtin }))
    return xml_to_string(root, 4)
}
