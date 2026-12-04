#: rqt_graph: the computation graph as nodes (ellipses) and topics (boxes) joined by publish and subscribe
#: arrows, laid out in layers left to right, in rqt_graph's "Nodes/Topics (all)" and "Nodes only" modes.
from std.gui.canvas import Canvas
from std.gui.color import rgb
from std.gui.image import Image
from ..node import Node
from .draw import blank, arrow, fit, INK, MUTED, ACCENT

#: rqt_graph's "Debug" group: topics and nodes hidden by default.
pub let DEBUG_TOPICS = ["/rosout", "/parameter_events", "/clock", "/tf_static_debug"]

#: A node or topic box in the drawing.
pub class GraphItem {
    pub let name: str
    pub let kind: str
    pub var layer: int
    pub var row: int
    pub var x: float
    pub var y: float
    pub var w: float
    pub var h: float

    pub fn init(self, name: str, kind: str) {
        self.name = name
        self.kind = kind
        self.layer = 0
        self.row = 0
        self.x = 0.0
        self.y = 0.0
        self.w = 0.0
        self.h = 0.0
    }
}

#: The graph to draw: items, and edges `(from, to, label)` between item indices.
pub class RosGraph {
    pub var items: list[GraphItem]
    pub var edges: list[(int, int, str)]
    pub var index: dict[str, int]

    pub fn init(self) {
        self.items = []
        self.edges = []
        self.index = {}
    }

    #: The index of item `name` of `kind`, added if new.
    pub fn item(self, name: str, kind: str) -> int {
        let key = kind + ":" + name
        if self.index.has(key) { return self.index[key] }
        self.items.push(GraphItem(name, kind))
        self.index[key] = self.items.len() - 1
        return self.items.len() - 1
    }

    #: Add an edge once.
    pub fn edge(self, a: int, b: int, label: str = "") -> void {
        for e in self.edges {
            if e[0] == a and e[1] == b and e[2] == label { return }
        }
        self.edges.push((a, b, label))
    }

    #: Item names of `kind`, in insertion order.
    pub fn names(self, kind: str) -> list[str] {
        return self.items.filter(|i| i.kind == kind).map(|i| i.name)
    }
}

fn _fqn(name: str, ns: str) -> str {
    return if ns == "/" or ns == "" { "/" + name } else { ns + "/" + name }
}

#: The graph `node` sees. `mode` is `nodes_topics` (rqt_graph's "Nodes/Topics (all)") or `nodes` ("Nodes
#: only", node to node edges labelled with the topic); `hide_debug` drops `DEBUG_TOPICS` and hidden names,
#: `hide_dead_sinks` drops topics nobody subscribes to, `hide_leaf_topics` topics with one side only;
#: `filter` keeps only names containing it (and their neighbours).
pub fn graph_from_node(
    node: Node,
    mode: str = "nodes_topics",
    hide_debug: bool = true,
    hide_dead_sinks: bool = false,
    hide_leaf_topics: bool = false,
    filter: str = ""
) -> RosGraph {
    let g = RosGraph()
    let me = _fqn(node.get_name(), node.get_namespace())
    fn hidden(name: str) -> bool {
        if name == me { return true }
        if not hide_debug { return false }
        if DEBUG_TOPICS.contains(name) { return true }
        return name.split("/").any(|p| p.starts_with("_"))
    }
    for (name, ns) in node.get_node_names_and_namespaces() {
        let n = _fqn(name, ns)
        if not hidden(n) { g.item(n, "node") }
    }
    for (topic, types) in node.get_topic_names_and_types(include_hidden_topics: not hide_debug) {
        if hidden(topic) { continue }
        let pubs = node.get_publishers_info_by_topic(topic).map(|e| _fqn(e.node_name, e.node_namespace)).filter(
            |n| not hidden(n)
        )
        let subs = node.get_subscriptions_info_by_topic(topic).map(|e| _fqn(e.node_name, e.node_namespace)).filter(
            |n| not hidden(n)
        )
        if hide_dead_sinks and subs.is_empty() { continue }
        if hide_leaf_topics and (subs.is_empty() or pubs.is_empty()) { continue }
        if filter != "" and
            not topic.contains(filter) and
            not (pubs + subs).any(|n| n.contains(filter)) {
            continue
        }
        if mode == "nodes" {
            for p in pubs {
                for s in subs { g.edge(g.item(p, "node"), g.item(s, "node"), topic) }
            }
            continue
        }
        let t = g.item(topic, "topic")
        for p in pubs { g.edge(g.item(p, "node"), t) }
        for s in subs { g.edge(t, g.item(s, "node")) }
    }
    if filter != "" {
        var keep: dict[int, bool] = {}
        for e in g.edges {
            keep[e[0]] = true
            keep[e[1]] = true
        }
        for (i, item) in g.items.enumerate() {
            if item.name.contains(filter) { keep[i] = true }
        }
        let f = RosGraph()
        var remap: dict[int, int] = {}
        for (i, item) in g.items.enumerate() {
            if keep.has(i) { remap[i] = f.item(item.name, item.kind) }
        }
        for e in g.edges { f.edge(remap[e[0]], remap[e[1]], e[2]) }
        return f
    }
    return g
}

#: Assign layers (longest path from a source, cycles broken in discovery order) and rows (one barycentre
#: sweep), then pixel positions with `gap_x` between layers and `gap_y` between rows.
pub fn layout(g: RosGraph, c: Canvas, gap_x: float = 70.0, gap_y: float = 26.0) -> (int, int) {
    let n = g.items.len()
    var incoming: list[int] = [0] * n
    for e in g.edges { incoming[e[1]] += 1 }
    var order: list[int] = []
    for i in 0..n {
        if incoming[i] == 0 and g.items[i].kind == "node" { order.push(i) }
    }
    for i in 0..n {
        if not order.contains(i) { order.push(i) }
    }
    var state: list[int] = [0] * n
    var back: dict[int, bool] = {}
    fn visit(i: int) -> void {
        state[i] = 1
        for (k, e) in g.edges.enumerate() {
            if e[0] != i { continue }
            if state[e[1]] == 1 {
                back[k] = true
            } elif state[e[1]] == 0 {
                visit(e[1])
            }
        }
        state[i] = 2
    }
    for i in order {
        if state[i] == 0 { visit(i) }
    }
    var layer: list[int] = [0] * n
    var changed = true
    var rounds = 0
    while changed and rounds <= n {
        changed = false
        rounds += 1
        for (k, e) in g.edges.enumerate() {
            if back.has(k) { continue }
            if layer[e[1]] < layer[e[0]] + 1 {
                layer[e[1]] = layer[e[0]] + 1
                changed = true
            }
        }
    }
    var layers = 0
    for i in 0..n {
        g.items[i].layer = layer[i]
        layers = max(layers, layer[i] + 1)
    }
    var columns: list[list[int]] = []
    for l in 0..layers { columns.push([]) }
    for i in 0..n { columns[layer[i]].push(i) }
    var row_of: list[float] = [0.0] * n
    for (l, col) in columns.enumerate() {
        if l > 0 {
            var keys: list[float] = []
            for i in col {
                var s = 0.0
                var k = 0
                for e in g.edges {
                    if e[1] == i and layer[e[0]] < l {
                        s += row_of[e[0]]
                        k += 1
                    }
                }
                keys.push(if k > 0 { s / float(k) } else { 1e9 + float(i) })
            }
            var slots: list[int] = []
            for k in 0..col.len() { slots.push(k) }
            let ordered = slots.sort(key: |k| keys[k])
            columns[l] = ordered.map(|k| col[k])
        }
        for (r, i) in columns[l].enumerate() {
            row_of[i] = float(r)
            g.items[i].row = r
        }
    }
    for item in g.items {
        item.w = float(c.text_width(item.name)) + (if item.kind == "node" { 34.0 } else { 18.0 })
        item.h = if item.kind == "node" { 30.0 } else { 24.0 }
    }
    var x = 20.0
    var tallest = 0.0
    for col in columns {
        var wmax = 0.0
        var y = 20.0
        for i in col {
            wmax = max(wmax, g.items[i].w)
            g.items[i].y = y
            y += g.items[i].h + gap_y
        }
        for i in col {
            g.items[i].x = x + (wmax - g.items[i].w) / 2.0
        }
        tallest = max(tallest, y)
        x += wmax + gap_x
    }
    return (int(max(x - gap_x + 20.0, 200.0)), int(max(tallest, 80.0)))
}

fn _border_point(item: GraphItem, tx: float, ty: float) -> (float, float) {
    let cx = item.x + item.w / 2.0
    let cy = item.y + item.h / 2.0
    let dx = tx - cx
    let dy = ty - cy
    if dx == 0.0 and dy == 0.0 { return (cx, cy) }
    let sx = if dx == 0.0 { 1e9 } else { item.w / 2.0 / (if dx < 0.0 { -dx } else { dx }) }
    let sy = if dy == 0.0 { 1e9 } else { item.h / 2.0 / (if dy < 0.0 { -dy } else { dy }) }
    let s = min(sx, sy)
    return (cx + dx * s, cy + dy * s)
}

#: Draw `g` (laid out to fit) and return the image.
pub fn render_graph(g: RosGraph) -> Image {
    let (_probe, measure) = blank(8, 8)
    var widest = 0
    for e in g.edges { widest = max(widest, measure.text_width(fit(measure, e[2], 160))) }
    let (w, h0) = layout(g, measure, gap_x: max(70.0, float(widest + 30)))
    let back = g.edges.filter(|e| g.items[e[1]].layer <= g.items[e[0]].layer)
    let h = h0 + 18 * back.len()
    let (image, c) = blank(w, h)
    var lane = 0
    for e in g.edges {
        let a = g.items[e[0]]
        let b = g.items[e[1]]
        var lx = 0.0
        var ly = 0.0
        if b.layer <= a.layer {
            let y = float(h0 + 18 * lane)
            lane += 1
            let ax = a.x + a.w / 2.0
            let bx = b.x + b.w / 2.0
            c.line(int(ax), int(a.y + a.h), int(ax), int(y), MUTED)
            c.line(int(ax), int(y), int(bx), int(y), MUTED)
            arrow(c, bx, y, bx, b.y + b.h, MUTED)
            lx = (ax + bx) / 2.0
            ly = y + 2.0
        } else {
            let (x0, y0) = _border_point(a, b.x + b.w / 2.0, b.y + b.h / 2.0)
            let (x1, y1) = _border_point(b, a.x + a.w / 2.0, a.y + a.h / 2.0)
            arrow(c, x0, y0, x1, y1, MUTED)
            lx = (x0 + x1) / 2.0
            ly = (y0 + y1) / 2.0 - 12.0
        }
        if e[2] != "" {
            let label = fit(c, e[2], 160)
            c.text(int(lx - float(c.text_width(label)) / 2.0), int(ly), label, ACCENT)
        }
    }
    for item in g.items {
        let cx = int(item.x + item.w / 2.0)
        let cy = int(item.y + item.h / 2.0)
        if item.kind == "node" {
            c.fill_ellipse(cx, cy, int(item.w / 2.0), int(item.h / 2.0), rgb(255, 255, 255))
            c.ellipse(cx, cy, int(item.w / 2.0), int(item.h / 2.0), rgb(20, 60, 140))
        } else {
            c.fill_rect(int(item.x), int(item.y), int(item.w), int(item.h), rgb(255, 255, 255))
            c.rect(int(item.x), int(item.y), int(item.w), int(item.h), INK)
        }
        c.text(
            cx - c.text_width(item.name) // 2,
            cy - c.text_height(item.name) // 2,
            item.name,
            INK
        )
    }
    return image
}
