#: Discovery time between processes: from a subscriber's creation in a peer process to the moment
#: this spinning process sees it in the graph.
#:     ./jaithon run packages/jairos/bench/bench_discovery.jai
from jairos import Context, Node, SingleThreadedExecutor
from std.io import Path, read_file
from std.os import exe_path, pid, spawn, temp_dir
from std.time import monotonic_ns

fn peer_script() -> str {
    let here = __prim__.traceback()[0]
    for line in __prim__.traceback() {
        let at = line.find("bench/bench_discovery.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if not dir.starts_with("/") { dir = __prim__.os_cwd() + "/" + dir }
            return dir + "tests/host_peer.jai"
        }
    }
    return here
}

fn main() -> int {
    let ctx = Context(args: [], domain_id: 62, host: true)
    let node = Node("discovery", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    var out: list[int] = []
    for round in 0..10 {
        let pre = f"/d{pid()}x{round}"
        let report = f"{temp_dir()}/jairos_disc_{pid()}_{round}.txt"
        let child = spawn([exe_path(), "run", peer_script(), "listener", "62", pre, "1", report])
        child.close_stdin()
        while node.count_subscribers(pre + "/chatter") == 0 { ex.spin_once(0.001) }
        let seen = monotonic_ns()
        var before = 0
        while before == 0 {
            if Path(report).exists() {
                for line in read_file(report).split("\n") {
                    if line.starts_with("before ") {
                        before = line.slice(7, line.len()).to_int() ?? 0
                    }
                }
            }
        }
        out.push(seen - before)
        child.kill()
        child.wait()
        Path(report).remove()
    }
    let s = sorted(out)
    print(f"discovery us: min {s[0] / 1000} median {s[5] / 1000} max {s[9] / 1000}")
    ctx.shutdown()
    return 0
}
