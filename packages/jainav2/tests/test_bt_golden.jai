#: Every tree in tests/golden/bt/*.xml is ticked here and compared with the trace BehaviorTree.CPP 4.11.0 produced for it
#: (tools/oracle/bt/trace.cpp): status changes per tick, root status, final blackboards and whether an error was raised.
from jainav2.bt.mod import NodeStatus, TreeNode, Tree, statusName, Blackboard, TraceLogger, ScriptEnv
from jainav2.bt.mod import parseScriptAndExecute, RuntimeError
from std.io import Path, read_file
from std.json import parse
from std.test import assert_eq, assert_true
from std.xml import parse as parse_xml, Element
from .test_bt_leaves import leafFactory

const GOLDEN_DIR = "packages/jainav2/tests/golden/bt"

fn dumpBlackboard(bb: Blackboard) -> dict[str, any] {
    var out: dict[str, any] = {}
    for key in sorted(bb.getKeyNames()) {
        let entry = bb.getEntry(key)
        let v = entry.value
        let kind = type_of(v)
        if v is null {
            out[key] = {"t": "empty"}
        } elif kind == "str" {
            out[key] = {"t": "str", "v": v}
        } elif kind == "bool" {
            out[key] = {"t": "bool", "v": v}
        } elif kind == "int" {
            out[key] = {"t": "int", "v": v}
        } elif kind == "float" {
            out[key] = {"t": "real", "v": v}
        } else {
            out[key] = {"t": "other"}
        }
    }
    return out
}

fn eventsOf(logger: TraceLogger) -> list[any] {
    var out: list[any] = []
    for e in logger.events {
        out.push([e.uid, e.nodeName, statusName(e.prev), statusName(e.status)])
    }
    logger.clear()
    return out
}

fn runScript(tree: Tree, root: Element, attr: str) -> void {
    if not root.has(attr) { return }
    let result = parseScriptAndExecute(
        ScriptEnv(tree.rootBlackboard(), tree.root().config().enums),
        root.attrs[attr]
    )
    if not result.ok { throw RuntimeError(result.error) }
}

fn runTrace(path: str) -> dict[str, any] {
    let root = parse_xml(read_file(path))
    let ticks = if root.has("ticks") { int(root.attrs["ticks"]) } else { 5 }
    let haltAfter = if root.has("halt_after") { int(root.attrs["halt_after"]) } else { -1 }
    let exactly = root.has("exactly") and root.attrs["exactly"] == "true"
    var tickList: list[any] = []
    var blackboards: dict[str, any] = {}
    var error: any = null
    try {
        let tree = leafFactory().createTreeFromFile(path)
        let logger = TraceLogger(tree)
        runScript(tree, root, "init")
        for i in 1..=ticks {
            logger.clear()
            var status = ""
            try {
                runScript(tree, root, f"pre_{i}")
                status = statusName(if exactly { tree.tickExactlyOnce() } else { tree.tickOnce() })
            } catch err: Error {
                error = err.message
                break
            }
            tickList.push({"root": status, "events": eventsOf(logger)})
            if i == haltAfter {
                logger.clear()
                tree.haltTree()
                tickList.push({"root": "HALT", "events": eventsOf(logger)})
            }
        }
        for sub in tree.subtrees {
            let name = if sub.instanceName == "" { "<root>" } else { sub.instanceName }
            blackboards[name] = dumpBlackboard(sub.blackboard)
        }
    } catch err: Error {
        error = err.message
    }
    return {"ticks": tickList, "blackboards": blackboards, "error": error}
}

fn sameValue(a: any, b: any) -> bool {
    if a is null or b is null { return a is null and b is null }
    let ka = type_of(a)
    if ka == "dict" {
        if type_of(b) != "dict" or a.len() != b.len() { return false }
        for key in a.keys() {
            if not b.has(key) or not sameValue(a[key], b[key]) { return false }
        }
        return true
    }
    if ka == "list" {
        if type_of(b) != "list" or a.len() != b.len() { return false }
        for i in 0..a.len() {
            if not sameValue(a[i], b[i]) { return false }
        }
        return true
    }
    if ka == "float" or type_of(b) == "float" {
        let x = float(a)
        let y = float(b)
        let diff = if x > y { x - y } else { y - x }
        let scale = if y > 1.0 { y } else { 1.0 }
        return diff <= 0.000001 * scale
    }
    return a == b
}

fn compareToGolden(name: str) -> void {
    let xml = f"{GOLDEN_DIR}/{name}.xml"
    let golden = parse(read_file(f"{GOLDEN_DIR}/{name}.json"))
    let actual = runTrace(xml)
    assert_eq(actual["error"], golden["error"], f"{name}: error")
    assert_eq(actual["ticks"].len(), golden["ticks"].len(), f"{name}: tick count")
    for i in 0..actual["ticks"].len() {
        let a = actual["ticks"][i]
        let g = golden["ticks"][i]
        assert_eq(a["root"], g["root"], f"{name}: root status at tick {i + 1}")
        assert_true(
            sameValue(a["events"], g["events"]),
            f"{name}: tick {i + 1} events {a['events']} vs {g['events']}"
        )
    }
    assert_true(
        sameValue(actual["blackboards"], golden["blackboards"]),
        f"{name}: blackboards {actual['blackboards']} vs {golden['blackboards']}"
    )
}

fn goldenNames() -> list[str] {
    var names: list[str] = []
    for p in Path(GOLDEN_DIR).glob("*.xml") { names.push(p.stem()) }
    return sorted(names)
}

fn test_golden_trees_were_found() -> void {
    assert_true(goldenNames().len() >= 25, "expected at least 25 golden trees")
}

fn test_every_golden_trace_matches_behaviortree_cpp() -> void {
    for name in goldenNames() { compareToGolden(name) }
}
