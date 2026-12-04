#: diagnostic_aggregator: analyzers that sort `/diagnostics` statuses into a tree, and the aggregator node
#: that publishes it on `/diagnostics_agg` with a summary on `/diagnostics_toplevel_state`.
from std.re import Regex
from ..node import Node
from ..runtime import Context
from ..msg.diagnostic_msgs import DiagnosticArray, DiagnosticStatus, KeyValue
from .updater import OK, WARN, ERROR, STALE

#: The aggregator's word for a level.
pub fn level_message(level: int) -> str {
    if level == OK { return "OK" }
    if level == WARN { return "Warning" }
    if level == ERROR { return "Error" }
    return "Stale"
}

#: An item name as it appears under an analyzer path: leading slashes dropped, others turned into spaces.
pub fn output_name(name: str) -> str {
    var n = name
    while n.starts_with("/") { n = n.slice(1, n.len()) }
    return n.replace("/", " ")
}

#: `name` without `prefix`, then without leading colons and spaces.
pub fn remove_leading_chaff(name: str, prefix: str) -> str {
    var n = name
    if prefix != "" and n.starts_with(prefix) { n = n.slice(prefix.len(), n.len()) }
    while n.starts_with(":") or n.starts_with(" ") { n = n.slice(1, n.len()) }
    return n
}

#: The latest status of one item and when it arrived.
pub class StatusItem {
    pub var name: str
    pub var level: int
    pub var message: str
    pub var hardware_id: str
    pub var values: list[KeyValue]
    pub var stamp_ns: int

    pub fn init(self, name: str, level: int, message: str, stamp_ns: int) {
        self.name = name
        self.level = level
        self.message = message
        self.hardware_id = ""
        self.values = []
        self.stamp_ns = stamp_ns
    }

    #: Take the content of `status` received at `stamp_ns`.
    pub fn update(self, status: DiagnosticStatus, stamp_ns: int) -> void {
        self.level = status.level
        self.message = status.message
        self.hardware_id = status.hardware_id
        self.values = status.values
        self.stamp_ns = stamp_ns
    }

    #: As a status under `path`.
    pub fn to_msg(self, path: str, stale: bool) -> DiagnosticStatus {
        let n = if path == "/" {
            "/" + output_name(self.name)
        } else {
            path + "/" + output_name(self.name)
        }
        return DiagnosticStatus(if stale {
            STALE
        } else {
            self.level
        }, n, self.message, self.hardware_id, self.values)
    }
}

#: The base of every analyzer: `matches` says whether it wants a status, `analyze` takes it, `report` returns
#: the statuses it contributes to the aggregated tree.
pub class Analyzer {
    pub var path: str
    pub var nice_name: str

    pub fn init(self, path: str, nice_name: str) {
        self.path = path
        self.nice_name = nice_name
    }

    #: Whether this analyzer handles statuses named `name`.
    pub fn matches(self, name: str) -> bool { return false }

    #: Take `status`; returns whether it is reported.
    pub fn analyze(self, status: DiagnosticStatus, now_ns: int) -> bool { return false }

    #: The statuses for the aggregated tree.
    pub fn report(self, now_ns: int) -> list[DiagnosticStatus] { return [] }
}

#: diagnostic_aggregator/GenericAnalyzer: matches by `startswith`, `contains`, `name` (exact), `expected`
#: and `regex`; reports a header at `<base>/<path>` with one child per item; items older than `timeout`
#: are stale (dropped with `discard_stale`); `num_items` checks the count; `remove_prefix` and
#: `find_and_remove_prefix` shorten item names.
pub class GenericAnalyzer extends Analyzer {
    pub var startswith: list[str]
    pub var contains: list[str]
    pub var names: list[str]
    pub var expected: list[str]
    pub var regexes: list[any]
    pub var chaff: list[str]
    pub var timeout: float
    pub var num_items: int
    pub var discard_stale: bool
    pub var items: dict[str, StatusItem]
    pub var order: list[str]

    pub fn init(self, base: str, params: dict[str, any]) {
        let p: str = params.get("path") ?? ""
        let full = if base == "" or base == "/" { "/" + p } else { base + "/" + p }
        self.path = full
        self.nice_name = p
        self.startswith = _strs(params.get("startswith"))
        self.contains = _strs(params.get("contains"))
        self.names = _strs(params.get("name"))
        self.expected = _strs(params.get("expected"))
        self.regexes = _strs(params.get("regex")).map(|r| Regex(r))
        let find = _strs(params.get("find_and_remove_prefix"))
        self.chaff = _strs(params.get("remove_prefix")) + find
        self.startswith = self.startswith + find
        self.timeout = float(params.get("timeout") ?? 5.0)
        self.num_items = int(params.get("num_items") ?? -1)
        self.discard_stale = params.get("discard_stale") ?? false
        self.items = {}
        self.order = []
        for e in self.expected { self.add_item(StatusItem(e, STALE, "Missing", 0)) }
    }

    fn add_item(self, item: StatusItem) -> void {
        if not self.items.has(item.name) { self.order.push(item.name) }
        self.items[item.name] = item
    }

    pub fn matches(self, name: str) -> bool {
        for e in self.expected { if name == e { return true } }
        for n in self.names { if name == n { return true } }
        for s in self.startswith { if name.starts_with(s) { return true } }
        for c in self.contains { if name.contains(c) { return true } }
        for r in self.regexes { if r.find(name) != null { return true } }
        return false
    }

    pub fn analyze(self, status: DiagnosticStatus, now_ns: int) -> bool {
        let existing = self.items.get(status.name)
        if existing != null {
            (existing ?? (throw RuntimeError("item"))).update(status, now_ns)
        } else {
            let item = StatusItem(status.name, status.level, status.message, now_ns)
            item.update(status, now_ns)
            self.add_item(item)
        }
        return true
    }

    fn display_name(self, name: str) -> str {
        for c in self.chaff {
            if name.starts_with(c) { return remove_leading_chaff(name, c) }
        }
        return name
    }

    pub fn report(self, now_ns: int) -> list[DiagnosticStatus] {
        let header = DiagnosticStatus(OK, self.path, "OK", "", [])
        var out: list[DiagnosticStatus] = [header]
        var all_stale = true
        var keep: list[str] = []
        var values: list[KeyValue] = []
        for n in self.order {
            let item = self.items[n]
            let stale = self.timeout > 0.0 and float(now_ns - item.stamp_ns) / 1e9 > self.timeout
            if self.discard_stale and stale {
                self.items.remove(n)
                continue
            }
            keep.push(n)
            if item.level > header.level { header.level = item.level }
            values.push(KeyValue(self.display_name(n), item.message))
            all_stale = all_stale and (item.level == STALE or stale)
            let shown = StatusItem(self.display_name(n), item.level, item.message, item.stamp_ns)
            shown.hardware_id = item.hardware_id
            shown.values = item.values
            out.push(shown.to_msg(self.path, stale))
            if stale { header.level = STALE }
        }
        self.order = keep
        header.values = values
        if all_stale {
            header.level = if self.discard_stale { OK } else { STALE }
        } elif header.level == STALE {
            header.level = ERROR
        }
        header.message = level_message(header.level)
        if self.num_items == 0 and self.items.len() == 0 {
            header.level = OK
            header.message = "OK"
        } elif self.num_items > 0 and self.items.len() != self.num_items {
            if header.level < ERROR { header.level = ERROR }
            header.message = f"Expected {self.num_items}, found {self.items.len()}"
        }
        return out
    }
}

#: diagnostic_aggregator/DiscardAnalyzer: matches like GenericAnalyzer and reports nothing.
pub class DiscardAnalyzer extends GenericAnalyzer {
    pub fn report(self, now_ns: int) -> list[DiagnosticStatus] { return [] }
}

#: diagnostic_aggregator/IgnoreAnalyzer: matches nothing and reports nothing.
pub class IgnoreAnalyzer extends Analyzer { }

#: diagnostic_aggregator/AnalyzerGroup: analyzers under one `path`, summarized by a header at that path.
pub class AnalyzerGroup extends Analyzer {
    pub var analyzers: list[Analyzer]
    pub var header: bool

    pub fn init(self, base: str, params: dict[str, any], header: bool = true) {
        let p: str = params.get("path") ?? ""
        let full = if p == "" {
            base
        } elif base == "" or base == "/" {
            "/" + p
        } else {
            base + "/" + p
        }
        self.path = full
        self.nice_name = p
        self.header = header and p != ""
        self.analyzers = []
        let nested: dict[str, any] = params.get("analyzers") ?? {}
        for name in sorted(nested.keys()) { self.analyzers.push(make_analyzer(full, nested[name])) }
    }

    pub fn matches(self, name: str) -> bool { return self.analyzers.any(|a| a.matches(name)) }

    pub fn analyze(self, status: DiagnosticStatus, now_ns: int) -> bool {
        var used = false
        for a in self.analyzers {
            if a.matches(status.name) and a.analyze(status, now_ns) { used = true }
        }
        return used
    }

    pub fn report(self, now_ns: int) -> list[DiagnosticStatus] {
        var out: list[DiagnosticStatus] = []
        var level = -1
        var values: list[KeyValue] = []
        var all_stale = true
        for a in self.analyzers {
            let r = a.report(now_ns)
            if r.len() > 0 {
                let top = r[0]
                values.push(KeyValue(a.nice_name, top.message))
                if top.level > level { level = top.level }
                all_stale = all_stale and top.level == STALE
            }
            out = out + r
        }
        if not self.header { return out }
        var lvl = if level < 0 { OK } else { level }
        if lvl == STALE and not all_stale { lvl = ERROR }
        return [DiagnosticStatus(lvl, self.path, level_message(lvl), "", values)] + out
    }
}

fn _strs(v: any) -> list[str] {
    if v == null { return [] }
    if v is str { return [v] }
    return v.map(|x| str(x))
}

#: Build an analyzer from its parameter dict (`type`, `path`, ...) under `base`.
pub fn make_analyzer(base: str, params: dict[str, any]) -> Analyzer {
    let t: str = params.get("type") ?? ""
    if t == "diagnostic_aggregator/GenericAnalyzer" or t == "GenericAnalyzer" {
        return GenericAnalyzer(base, params)
    }
    if t == "diagnostic_aggregator/DiscardAnalyzer" or t == "DiscardAnalyzer" {
        return DiscardAnalyzer(base, params)
    }
    if t == "diagnostic_aggregator/AnalyzerGroup" or t == "AnalyzerGroup" {
        return AnalyzerGroup(base, params)
    }
    if t == "diagnostic_aggregator/IgnoreAnalyzer" or t == "IgnoreAnalyzer" {
        return IgnoreAnalyzer(base, "")
    }
    throw ValueError(f"unknown analyzer type '{t}'")
}

fn _tree(flat: dict[str, any], prefix: str) -> dict[str, any] {
    var out: dict[str, any] = {}
    for (k, v) in flat.items() {
        if not k.starts_with(prefix) { continue }
        let parts = k.slice(prefix.len(), k.len()).split(".")
        var d = out
        for p in parts.slice(0, parts.len() - 1) {
            if not d.has(p) { d[p] = {} }
            d = d[p]
        }
        d[parts[parts.len() - 1]] = v
    }
    return out
}

#: The aggregator node (`diagnostic_aggregator/aggregator_node`). Parameters: `pub_rate` (Hz, default 1),
#: `base_path`, `critical` (publish at once when a status gets worse), `path`, and `analyzers.<name>.<param>`.
#: Statuses no analyzer takes are reported under `<base>/Other` and dropped after 5 s.
pub class Aggregator extends Node {
    pub var group: AnalyzerGroup
    pub var other: GenericAnalyzer
    pub var base: str
    pub var critical: bool
    pub var last_top: int
    pub var agg_pub: any
    pub var top_pub: any
    pub var timer: any

    pub fn init(
        self,
        name: str = "analyzers",
        namespace: str = "",
        context: Context? = null,
        parameter_overrides: dict[str, any] = {}
    ) {
        super.init(name, namespace, context, [], true, true, parameter_overrides, false, true)
        if not self.has_parameter("pub_rate") { self.declare_parameter("pub_rate", 1.0) }
        if not self.has_parameter("base_path") { self.declare_parameter("base_path", "") }
        if not self.has_parameter("critical") { self.declare_parameter("critical", false) }
        let bp: str = self.get_parameter("base_path").value
        self.base = if bp == "" { "" } elif bp.starts_with("/") { bp } else { "/" + bp }
        self.critical = self.get_parameter("critical").value
        var flat: dict[str, any] = {}
        for (k, p) in self.get_parameters_by_prefix("").items() { flat[k] = p.value }
        let tree = _tree(flat, "")
        var cfg: dict[str, any] = {"analyzers": tree.get("analyzers") ?? {}}
        if tree.has("path") { cfg["path"] = tree["path"] }
        self.group = AnalyzerGroup(self.base, cfg, false)
        self.other = GenericAnalyzer(
            self.base,
            {"path": "Other", "timeout": 5.0, "discard_stale": true}
        )
        self.last_top = OK
        self.agg_pub = self.publisher(DiagnosticArray, "/diagnostics_agg")
        self.top_pub = self.publisher(DiagnosticStatus, "/diagnostics_toplevel_state")
        self.subscribe(DiagnosticArray, "/diagnostics", self.on_diagnostics)
        let rate: float = self.get_parameter("pub_rate").value
        self.timer = self.create_timer(1.0 / rate, self.publish_data)
    }

    fn on_diagnostics(self, msg: DiagnosticArray) -> void {
        let now = self.now().nanoseconds
        var worse = false
        for s in msg.status {
            if self.group.matches(s.name) {
                self.group.analyze(s, now)
            } else {
                self.other.analyze(s, now)
            }
            if self.critical and s.level > self.last_top { worse = true }
        }
        if worse { self.publish_data() }
    }

    #: Build and publish the aggregated array and the top-level state.
    pub fn publish_data(self) -> void {
        let now = self.now().nanoseconds
        let processed = self.group.report(now) +
            self.other.report(now).filter(|s| s.name != self.other.path or s.values.len() > 0)
        let a = DiagnosticArray()
        a.header.stamp = self.now().to_msg()
        a.status = processed
        self.agg_pub.publish(a)
        var max_level = -1
        var max_no_stale = 0
        var depth = 0
        var report: DiagnosticStatus? = null
        for m in processed {
            let d = m.name.split("/").len() - 1
            if m.level > max_level or m.level == max_level and d > depth {
                max_level = m.level
                depth = d
                report = m
            }
            if m.level > max_no_stale and m.level != STALE { max_no_stale = m.level }
        }
        let top = DiagnosticStatus()
        top.name = "toplevel_state"
        if max_level > OK and report != null {
            let r = report ?? (throw RuntimeError("report"))
            top.message = r.name + ": " + r.message
            top.hardware_id = r.hardware_id
            top.values = r.values
        }
        top.level = if max_no_stale > OK {
            max_no_stale
        } elif max_level == STALE or max_level < 0 {
            STALE
        } else {
            OK
        }
        self.last_top = top.level
        self.top_pub.publish(top)
    }
}
