#: rqt_plot: numeric fields of topics over time, as rqt_plot takes them (`/topic/field/sub[2]`, the topic
#: found by the longest name the graph knows), drawn with jaiplot over a sliding time window.
from std.gui.image import Image
from jaiplot import Figure
from jaiplot.backend import render_image
from ..node import Node
from ..registry import lookup
from ..idl.gen import py_name

#: A plotted field: its spec, the topic and field path it splits into, and the samples so far.
pub class PlotSeries {
    pub let spec: str
    pub let topic: str
    pub let path: list[str]
    pub var times: list[float]
    pub var values: list[float]

    pub fn init(self, spec: str, topic: str, path: list[str]) {
        self.spec = spec
        self.topic = topic
        self.path = path
        self.times = []
        self.values = []
    }
}

#: Split `spec` into a topic among `topics` (the longest that prefixes it) and field steps; a step is a
#: field name, or `name[index]`, which becomes the name followed by `#index`.
pub fn split_spec(spec: str, topics: list[str]) -> (str, list[str]) {
    var topic = ""
    for t in topics {
        if (spec == t or spec.starts_with(t + "/")) and t.len() > topic.len() { topic = t }
    }
    if topic == "" { throw ValueError(f"no topic in the graph matches '{spec}'") }
    var path: list[str] = []
    for part in spec.slice(topic.len(), spec.len()).split("/") {
        if part == "" { continue }
        let open = part.find("[")
        if open != null {
            let o = open ?? 0
            path.push(part.slice(0, o))
            path.push("#" + part.slice(o + 1, part.len() - 1))
        } else {
            path.push(part)
        }
    }
    return (topic, path)
}

#: The number at `path` inside `msg`, or null when the path does not lead to one.
pub fn field_value(msg: any, path: list[str]) -> float? {
    var v: any = msg
    for step in path {
        if step.starts_with("#") {
            let i = step.slice(1, step.len()).to_int() ?? -1
            if not v is list { return null }
            let items: list[any] = v
            if i < 0 or i >= items.len() { return null }
            v = items[i]
        } else {
            try {
                v = __prim__.obj_get_field(v, py_name(step))
            } catch err: Error {
                return null
            }
        }
    }
    if v is bool { return if v == true { 1.0 } else { 0.0 } }
    if v is int { return float(v) }
    if v is float { return v }
    return null
}

#: The plot: series added by spec, each fed by a subscription on `node`, over the last `window` seconds.
pub class RqtPlot {
    pub let node: Node
    pub var series: list[PlotSeries]
    pub var window: float
    pub var subs: dict[str, any]
    pub var paused: bool

    pub fn init(self, node: Node, window: float = 10.0) {
        self.node = node
        self.series = []
        self.window = window
        self.subs = {}
        self.paused = false
    }

    #: Plot `spec` (a topic and field path as rqt_plot takes it); subscribes once per topic.
    pub fn add(self, spec: str) -> PlotSeries {
        let graph = self.node.get_topic_names_and_types()
        let (topic, path) = split_spec(spec, graph.map(|p| p[0]))
        var type_name = ""
        for (t, types) in graph {
            if t == topic and not types.is_empty() { type_name = types[0] }
        }
        let s = PlotSeries(spec, topic, path)
        self.series.push(s)
        if not self.subs.has(topic) {
            let cls = lookup(type_name)
            self.subs[topic] = self.node.subscribe(cls, topic, |m| self.on_message(topic, m))
        }
        return s
    }

    #: Record a sample of `msg` for every series on `topic` (also how a caller feeds samples directly).
    pub fn on_message(self, topic: str, msg: any) -> void {
        if self.paused { return }
        let now = float(self.node.now().nanoseconds) / 1e9
        for s in self.series {
            if s.topic != topic { continue }
            let v = field_value(msg, s.path)
            if v == null { continue }
            s.times.push(now)
            s.values.push(v ?? 0.0)
        }
    }

    #: Drop samples older than the window behind the newest one.
    pub fn trim(self) -> void {
        var newest = -1e300
        for s in self.series {
            if not s.times.is_empty() { newest = max(newest, s.times[s.times.len() - 1]) }
        }
        for s in self.series {
            var k = 0
            while k < s.times.len() and s.times[k] < newest - self.window { k += 1 }
            if k > 0 {
                s.times = s.times.slice(k, s.times.len())
                s.values = s.values.slice(k, s.values.len())
            }
        }
    }

    #: The plot as an image: one line per series against seconds since the window start, with a legend.
    pub fn render(self, width: int = 800, height: int = 480, title: str = "") -> Image {
        self.trim()
        var start = 1e300
        for s in self.series {
            if not s.times.is_empty() { start = min(start, s.times[0]) }
        }
        let figure = Figure(width: width, height: height)
        let axes = figure.axes()
        var any_data = false
        for s in self.series {
            if s.times.is_empty() { continue }
            any_data = true
            axes.line(s.times.map(|t| t - start), s.values, label: s.spec)
        }
        axes.set_xlabel("time (s)")
        axes.set_title(if title != "" {
            title
        } elif any_data {
            "rqt_plot"
        } else {
            "rqt_plot (no data)"
        })
        axes.grid(true)
        if any_data { axes.legend() }
        return render_image(figure.render(), width, height)
    }
}
