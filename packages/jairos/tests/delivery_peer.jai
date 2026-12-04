#: One process of test_delivery.jai: `jaithon run delivery_peer.jai SPEC PROC DOMAIN REPORT` runs every
#: cell of process PROC (isolate 0 here, the rest in spawned isolates) and reports what each received.
import jairos as ros
from jairos import Context, Node, QoS, Durability, SingleThreadedExecutor, MultiThreadedExecutor
from jairos.msg.std_msgs import String, Empty
from jairos.msg.std_srvs import Trigger
from std.io import Path, read_file, write_file
from std.json import parse, stringify
from std.os import argv
from std.time import monotonic_ns

class Inbound {
    pub let label: str
    pub let full: bool
    pub var seen: dict[str, int]
    pub var keys: dict[str, int]
    pub var dups: int
    pub var total: int
    pub var sub: any

    pub fn init(self, label: str, full: bool) {
        self.label = label
        self.full = full
        self.seen = {}
        self.keys = {}
        self.dups = 0
        self.total = 0
        self.sub = null
    }

    pub fn take(self, data: str, key: str) -> void {
        self.total += 1
        if self.seen.has(data) or self.keys.has(key) { self.dups += 1 }
        self.seen[data] = (self.seen.get(data) ?? 0) + 1
        self.keys[key] = 1
    }

    pub fn per_pub(self) -> dict[str, int] {
        var out: dict[str, int] = {}
        for k in self.seen.keys() {
            let p = k.slice(0, k.find(":"))
            out[p] = (out.get(p) ?? 0) + 1
        }
        return out
    }
}

fn listen(node: Node, topic: str, qos: QoS, box: Inbound) -> void {
    box.sub = node.subscribe(String, topic, fn(m: any, info: any) -> void {
        box.take(m.data, f"{info.publisher_gid}:{info.publication_sequence_number}")
    }, qos: qos, with_info: true)
}

fn churn(node: Node, pre: str, round: int) -> void {
    let extra = Node(
        f"churn_{node.get_name()}_{round}",
        context: node.context,
        enable_rosout: false
    )
    extra.client(Trigger, pre + "/churn_srv")
    extra.service(Trigger, pre + f"/churn_srv_{node.get_name()}_{round}", fn(rq: any, rs: any) -> any {
        return rs
    })
    extra.publisher(String, pre + "/churn_topic")
    extra.destroy_node()
}

fn put(report: str, lines: list[str]) -> void { write_file(report, "\n".join(lines) + "\n") }

#: Run cell `iso` of process `proc` from `spec` until the orchestrator says quit.
pub fn run_cell(ctx: Context, spec_text: str, proc: int, iso: int, report: str) -> int {
    let spec = parse(spec_text)
    let pre: str = spec["pre"]
    let topic = pre + "/data"
    let n: int = spec["n"]
    let transient: bool = spec["transient"]
    var cell: any = null
    for c in spec["cells"] { if c["proc"] == proc and c["iso"] == iso { cell = c } }
    let node = Node(f"cell_{proc}_{iso}", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var quit = false
    node.subscribe(Empty, pre + "/quit", fn(_m: any) -> void { quit = true }, qos: QoS(depth: 10))
    let latched = QoS(depth: 100, durability: Durability.TRANSIENT_LOCAL)
    var going: dict[str, bool] = {}
    node.subscribe(String, pre + "/go", fn(m: any) -> void { going[m.data] = true }, qos: latched)
    let go = node.publisher(String, pre + "/go", qos: latched)
    let qos = if transient {
        QoS(depth: 1000, durability: Durability.TRANSIENT_LOCAL)
    } else {
        QoS(depth: 1000)
    }
    var lines: list[str] = []
    var pubs: list[any] = []
    var labels: list[str] = []
    for p in cell["pubs"] {
        pubs.push(node.publisher(String, topic, qos: qos))
        labels.push(p)
    }
    var boxes: list[Inbound] = []
    var late: list[any] = []
    var flapping: list[Inbound] = []
    for s in cell["subs"] {
        if s["late"] {
            late.push(s)
            continue
        }
        let box = Inbound(s["name"], true)
        listen(node, topic, qos, box)
        boxes.push(box)
        if s["flap"] { flapping.push(box) }
    }
    let want_subs: int = spec["subs"]
    let total_pubs: int = spec["pubs"]
    var pub_cells = 0
    for c in spec["cells"] { if c["pubs"].len() > 0 { pub_cells += 1 } }
    let deadline = monotonic_ns() + 60_000_000_000
    var sent = 0
    var rounds = 0
    var spins = 0
    var completed: dict[str, bool] = {}
    var reported_pub = false
    while not quit and ctx.ok() and monotonic_ns() < deadline {
        ex.spin_once(0.002)
        spins += 1
        let matched = pubs.all(|p| p.get_subscription_count() >= want_subs)
        if matched and sent == 0 and pubs.len() > 0 { go.publish(String(data: node.get_name())) }
        if matched and sent < n {
            for p in 0..pubs.len() { pubs[p].publish(String(data: f"{labels[p]}:{sent}")) }
            sent += 1
        }
        if sent == n and not reported_pub and pubs.len() > 0 {
            reported_pub = true
            lines.push("published")
            put(report, lines)
        }
        if late.len() > 0 and going.len() >= pub_cells and spins >= cell["delay"] {
            for s in late {
                let box = Inbound(s["name"], transient)
                listen(node, topic, qos, box)
                boxes.push(box)
            }
            late = []
        }
        for box in flapping {
            if box.total >= n // 2 and box.sub != null {
                box.sub.destroy()
                box.sub = null
                let again = Inbound(box.label + "b", transient)
                listen(node, topic, qos, again)
                boxes.push(again)
            }
        }
        if cell["churn"] and rounds < 6 and spins % 7 == 3 {
            churn(node, pre, rounds)
            rounds += 1
        }
        for box in boxes {
            let have = box.per_pub()
            let expected = box.full and box.sub != null
            if expected and
                not completed.has(box.label) and
                have.len() == total_pubs and
                have.values().all(|c| c >= n) {
                completed[box.label] = true
                lines.push(f"complete {box.label}")
                put(report, lines)
            }
        }
    }
    for box in boxes {
        let full = box.full and not flapping.any(|f| f.label == box.label)
        lines.push(
            f"sub {box.label} {if full { 1 } else { 0 }} {box.dups} {stringify(box.per_pub())}"
        )
    }
    lines.push("done")
    put(report, lines)
    return 0
}

fn cell_isolate(ctx: Context, spec_text: str, proc: int, iso: int, report: str) -> int {
    ros.init(context: ctx)
    return run_cell(ctx, spec_text, proc, iso, report)
}

fn main() -> int {
    let args = argv()
    let spec_text = read_file(args[1])
    let proc = args[2].to_int() ?? 0
    let domain = args[3].to_int() ?? 0
    let report = args[4]
    let spec = parse(spec_text)
    let ctx = Context(args: [], domain_id: domain, host: true)
    let ex = MultiThreadedExecutor(context: ctx)
    var isolates = 0
    for c in spec["cells"] {
        if c["proc"] == proc and c["iso"] > 0 {
            ex.add_isolate(cell_isolate, [spec_text, proc, c["iso"], f"{report}.{c["iso"]}"])
            isolates += 1
        }
    }
    run_cell(ctx, spec_text, proc, 0, f"{report}.0")
    let waited = monotonic_ns() + 10_000_000_000
    for c in spec["cells"] {
        if c["proc"] != proc or c["iso"] == 0 { continue }
        let path = f"{report}.{c["iso"]}"
        while monotonic_ns() < waited and
            not (Path(path).exists() and read_file(path).split("\n").contains("done")) {
            __prim__.sleep(0.005)
        }
    }
    ctx.shutdown()
    if isolates > 0 { ex.join(20.0) }
    return 0
}
