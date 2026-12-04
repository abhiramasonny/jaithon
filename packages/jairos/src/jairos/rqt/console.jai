#: rqt_console: `/rosout` messages in a table (message, severity, node, stamp, location) with rqt_console's
#: filters: minimum severity, text that must or must not appear, and node names; newest first.
from std.gui.canvas import Canvas
from std.gui.color import rgb
from std.gui.image import Image
from ..node import Node
from ..qos import QoS, Durability, Reliability
from ..msg.rcl_interfaces import Log
from .draw import blank, fit, INK, MUTED, RULE, ACCENT

#: Severity names as rqt_console shows them.
pub fn severity_name(level: int) -> str {
    if level >= 50 { return "Fatal" }
    if level >= 40 { return "Error" }
    if level >= 30 { return "Warn" }
    if level >= 20 { return "Info" }
    return "Debug"
}

fn _severity_color(level: int) -> int {
    if level >= 50 { return rgb(150, 0, 150) }
    if level >= 40 { return rgb(200, 30, 30) }
    if level >= 30 { return rgb(200, 130, 0) }
    if level >= 20 { return rgb(30, 30, 30) }
    return rgb(110, 110, 110)
}

#: One received log message.
pub class ConsoleEntry {
    pub let index: int
    pub let stamp_ns: int
    pub let level: int
    pub let node: str
    pub let message: str
    pub let location: str

    pub fn init(self, index: int, msg: Log) {
        self.index = index
        self.stamp_ns = msg.stamp.sec * 1_000_000_000 + msg.stamp.nanosec
        self.level = msg.level
        self.node = msg.name
        self.message = msg.msg
        self.location = f"{msg.file}:{msg.function}:{msg.line}"
    }
}

#: The console: entries as they arrive (up to `max_entries`), and the filters `visible` applies.
pub class RqtConsole {
    pub var entries: list[ConsoleEntry]
    pub var max_entries: int
    pub var min_level: int
    pub var include: list[str]
    pub var exclude: list[str]
    pub var nodes: list[str]
    pub var paused: bool
    pub var received: int
    pub var sub: any

    pub fn init(self, max_entries: int = 20000) {
        self.entries = []
        self.max_entries = max_entries
        self.min_level = 0
        self.include = []
        self.exclude = []
        self.nodes = []
        self.paused = false
        self.received = 0
        self.sub = null
    }

    #: Subscribe `node` to `topic` (rqt_console's QoS: reliable, transient local, depth 1000).
    pub fn attach(self, node: Node, topic: str = "/rosout") -> void {
        let q = QoS(1000)
        q.reliability = Reliability.RELIABLE
        q.durability = Durability.TRANSIENT_LOCAL
        self.sub = node.subscribe(Log, topic, self.add, qos: q)
    }

    #: Record `msg` unless paused.
    pub fn add(self, msg: Log) -> void {
        if self.paused { return }
        self.received += 1
        self.entries.push(ConsoleEntry(self.received, msg))
        if self.entries.len() > self.max_entries { self.entries.remove_at(0) }
    }

    #: Forget every entry.
    pub fn clear(self) -> void { self.entries = [] }

    #: Entries passing the filters, newest first.
    pub fn visible(self) -> list[ConsoleEntry] {
        var out: list[ConsoleEntry] = []
        var i = self.entries.len() - 1
        while i >= 0 {
            let e = self.entries[i]
            i -= 1
            if e.level < self.min_level { continue }
            if not self.include.is_empty() and not self.include.any(|t| e.message.contains(t)) {
                continue
            }
            if self.exclude.any(|t| e.message.contains(t)) { continue }
            if not self.nodes.is_empty() and not self.nodes.contains(e.node) { continue }
            out.push(e)
        }
        return out
    }

    #: The table as an image, `rows` entries at most.
    pub fn render(self, width: int = 1100, rows: int = 30) -> Image {
        let shown = self.visible()
        let n = min(rows, shown.len())
        let row_h = 18
        let head = 46
        let (image, c) = blank(width, head + row_h * max(n, 1) + 24)
        let cols = [
            ("#", 50),
            ("Message", width - 50 - 70 - 170 - 120 - 210),
            ("Severity", 70),
            ("Node", 170),
            ("Stamp", 120),
            ("Location", 210),
        ]
        c.text(
            8,
            6,
            f"Displaying {n} of {shown.len()} messages ({self.entries.len()} received)",
            MUTED
        )
        var x = 0
        for (title, w) in cols {
            c.fill_rect(x, 22, w, 20, rgb(235, 235, 235))
            c.rect(x, 22, w, 20, RULE)
            c.text(x + 5, 27, title, INK)
            x += w
        }
        for r in 0..n {
            let e = shown[r]
            let y = head + r * row_h
            if r % 2 == 1 { c.fill_rect(0, y, width, row_h, rgb(243, 246, 250)) }
            let stamp = f"{e.stamp_ns // 1_000_000_000}.{e.stamp_ns % 1_000_000_000 // 1000:06d}"
            let cells = [str(e.index), e.message, severity_name(e.level), e.node, stamp, e.location]
            var cx = 0
            for (k, (title, w)) in cols.enumerate() {
                let color = if k == 2 { _severity_color(e.level) } else { INK }
                c.text(cx + 5, y + 4, fit(c, cells[k], w - 10), color)
                cx += w
            }
        }
        if n == 0 { c.text(8, head + 4, "no messages", MUTED) }
        let filters = f"min level {severity_name(self.min_level)}  include {self.include}  exclude {self.exclude}  nodes {self.nodes}"
        c.text(8, head + row_h * max(n, 1) + 6, fit(c, filters, width - 16), ACCENT)
        return image
    }
}
