#: rqt_reconfigure: every parameter of a node with its descriptor, drawn as rqt_reconfigure's editors
#: (check boxes for booleans, sliders for ranged numbers, text fields otherwise), and set back through
#: the node's parameter services.
from std.gui.canvas import Canvas
from std.gui.color import rgb
from std.gui.image import Image
from ..node import Node
from ..params import Parameter
from ..param_services import AsyncParametersClient
from .draw import blank, fit, INK, MUTED, RULE, ACCENT, SELECTED

#: One parameter as the editor shows it.
pub class ParamEntry {
    pub let name: str
    pub var value: any
    pub let description: str
    pub let read_only: bool
    pub let low: float?
    pub let high: float?

    pub fn init(
        self,
        name: str,
        value: any,
        description: str = "",
        read_only: bool = false,
        low: float? = null,
        high: float? = null
    ) {
        self.name = name
        self.value = value
        self.description = description
        self.read_only = read_only
        self.low = low
        self.high = high
    }
}

#: A node's parameters, sorted by name.
pub class NodeParams {
    pub let node: str
    pub var entries: list[ParamEntry]

    pub fn init(self, node: str, entries: list[ParamEntry]) {
        self.node = node
        self.entries = entries.sort(key: |e| e.name)
    }
}

fn _await(wait: any, f: any) -> any {
    if not wait(f) { throw RuntimeError("no reply from the parameter services") }
    return f.result()
}

#: Read every parameter of `remote` (its fully qualified name) through `node`; `wait(future) -> bool`
#: spins until the reply arrives (an executor's `spin_until_future_complete`, for one).
pub fn fetch_node_params(node: Node, remote: str, wait: any) -> NodeParams {
    let client = AsyncParametersClient(node, remote)
    let names: list[str] = _await(wait, client.list_parameters([], 0)).names
    let values: list[Parameter] = _await(wait, client.get_parameters(names))
    let descriptors: list[any] = _await(wait, client.describe_parameters(names))
    var entries: list[ParamEntry] = []
    for (i, name) in names.enumerate() {
        let d = descriptors[i]
        var low: float? = null
        var high: float? = null
        if not d.floating_point_range.is_empty() {
            low = d.floating_point_range[0].from_value
            high = d.floating_point_range[0].to_value
        } elif not d.integer_range.is_empty() {
            low = float(d.integer_range[0].from_value)
            high = float(d.integer_range[0].to_value)
        }
        entries.push(ParamEntry(name, values[i].value, d.description, d.read_only, low, high))
    }
    return NodeParams(remote, entries)
}

#: Set parameter `name` of `remote` to `value`; returns whether the node accepted it, and its reason.
pub fn set_node_param(node: Node, remote: str, name: str, value: any, wait: any) -> (bool, str) {
    let client = AsyncParametersClient(node, remote)
    let results: list[any] = _await(wait, client.set_parameters([Parameter(name, value)]))
    return (results[0].successful, results[0].reason)
}

fn _text(v: any) -> str {
    if v is float { return f"{v:.6g}" }
    if v is str { return v }
    return str(v)
}

fn _slider(c: Canvas, x: int, y: int, w: int, e: ParamEntry) -> void {
    let lo = e.low ?? 0.0
    let hi = e.high ?? 1.0
    let v: float = float(e.value)
    let t = if hi > lo { max(0.0, min(1.0, (v - lo) / (hi - lo))) } else { 0.0 }
    c.text(x, y + 3, _text(lo), MUTED)
    let bar_x = x + 60
    let bar_w = w - 190
    c.fill_rect(bar_x, y + 7, bar_w, 4, RULE)
    c.fill_rect(bar_x, y + 7, int(float(bar_w) * t), 4, ACCENT)
    c.fill_circle(bar_x + int(float(bar_w) * t), y + 9, 6, if e.read_only { MUTED } else { ACCENT })
    c.text(bar_x + bar_w + 10, y + 3, _text(hi), MUTED)
    c.rect(x + w - 80, y, 78, 18, RULE)
    c.text(x + w - 76, y + 4, fit(c, _text(e.value), 70), INK)
}

#: The editor for `nodes` with node `selected` open, as an image.
pub fn render_reconfigure(nodes: list[NodeParams], selected: int = 0, width: int = 980) -> Image {
    let tree_w = 260
    let row_h = 26
    let open = if nodes.is_empty() {
        NodeParams("", [])
    } else {
        nodes[max(0, min(selected, nodes.len() - 1))]
    }
    let height = max(60 + nodes.len() * 20, 70 + open.entries.len() * row_h)
    let (image, c) = blank(width, height)
    c.fill_rect(0, 0, tree_w, height, rgb(240, 240, 240))
    c.text(10, 10, "Nodes", MUTED)
    for (i, n) in nodes.enumerate() {
        let y = 32 + i * 20
        if n.node == open.node { c.fill_rect(0, y - 3, tree_w, 19, SELECTED) }
        c.text(14, y, fit(c, n.node, tree_w - 20), INK)
    }
    c.line(tree_w, 0, tree_w, height, RULE)
    let x0 = tree_w + 16
    let w = width - x0 - 16
    c.text(x0, 10, fit(c, if open.node == "" { "no node selected" } else { open.node }, w), ACCENT)
    for (i, e) in open.entries.enumerate() {
        let y = 40 + i * row_h
        if i % 2 == 1 { c.fill_rect(tree_w + 1, y - 4, width - tree_w, row_h, rgb(246, 248, 251)) }
        c.text(x0, y + 4, fit(c, e.name, 220), if e.read_only { MUTED } else { INK })
        let ex = x0 + 230
        let ew = w - 230
        if e.value is bool {
            c.rect(ex, y + 2, 14, 14, INK)
            if e.value == true {
                c.line(ex + 3, y + 9, ex + 6, y + 13, ACCENT)
                c.line(ex + 6, y + 13, ex + 12, y + 4, ACCENT)
            }
        } elif (e.value is int or e.value is float) and e.low != null and e.high != null {
            _slider(c, ex, y, ew, e)
        } else {
            c.fill_rect(ex, y, ew, 18, rgb(255, 255, 255))
            c.rect(ex, y, ew, 18, RULE)
            c.text(ex + 4, y + 4, fit(c, _text(e.value), ew - 8), INK)
        }
    }
    if open.entries.is_empty() { c.text(x0, 40, "no parameters", MUTED) }
    return image
}
