#: No sample is ever delivered twice to one subscription, and reliable links lose none, over every link
#: kind (same isolate, cross isolate, cross process) and random mixes with late joiners and churn.
import jairos as ros
from jairos.testing import claim_test_domain
from jairos import Context, Node, QoS, SingleThreadedExecutor
from jairos.msg.std_msgs import Empty
from std.io import Path, read_file, write_file
from std.json import parse, stringify
from std.os import env, exe_path, pid, spawn, temp_dir, Process
from std.random import Random
from std.time import monotonic_ns
from std.test import assert_eq, assert_true

let DOMAIN: int = claim_test_domain()
var _serial = 0

fn here() -> str {
    for line in __prim__.traceback() {
        let at = line.find("test_delivery.jai")
        if at >= 0 {
            var dir = line.slice(line.find(" (") + 2, at)
            if dir.starts_with("<test ") { dir = dir.slice(6, dir.len()) }
            if not dir.starts_with("/") { dir = __prim__.os_cwd() + "/" + dir }
            return dir
        }
    }
    throw RuntimeError("cannot locate the tests directory")
}

fn cell(proc: int, iso: int) -> dict[str, any] {
    return {"proc": proc, "iso": iso, "pubs": [], "subs": [], "churn": false, "delay": 0}
}

fn sub(name: str, late: bool = false, flap: bool = false) -> dict[str, any] {
    return {"name": name, "late": late, "flap": flap}
}

fn finish_spec(cells: list[dict[str, any]], n: int, transient: bool) -> dict[str, any] {
    _serial += 1
    var pubs = 0
    var subs = 0
    for c in cells {
        pubs += c["pubs"].len()
        for s in c["subs"] { if not s["late"] { subs += 1 } }
    }
    return {
        "pre": f"/dl{pid()}x{_serial}",
        "n": n,
        "transient": transient,
        "pubs": pubs,
        "subs": subs,
        "cells": cells,
    }
}

#: A random topology: 1 to 3 processes of 1 or 2 isolates, 1 to 3 publishers and 1 to 4
#: subscriptions placed anywhere, some joining late, some leaving and rejoining, some cells
#: creating and destroying unrelated endpoints while the stream runs.
fn random_spec(rng: Random) -> dict[str, any] {
    var cells: list[dict[str, any]] = []
    for p in 0..rng.int_range(1, 4) {
        for i in 0..rng.int_range(1, 3) {
            let c = cell(p, i)
            c["churn"] = rng.bool(0.3)
            c["delay"] = rng.int_range(0, 30)
            cells.push(c)
        }
    }
    for k in 0..rng.int_range(1, 4) { rng.choice(cells)["pubs"].push(f"p{k}") }
    var full = 0
    for k in 0..rng.int_range(1, 5) {
        let late = full > 0 and rng.bool(0.3)
        let flap = not late and rng.bool(0.2)
        if not late { full += 1 }
        rng.choice(cells)["subs"].push(sub(f"s{k}", late, flap))
    }
    return finish_spec(cells, 30, rng.bool(0.5))
}

fn expected_complete(spec: dict[str, any]) -> list[str] {
    var out: list[str] = []
    for c in spec["cells"] {
        for s in c["subs"] {
            if not s["late"] and not s["flap"] { out.push(s["name"]) }
            if spec["transient"] and s["late"] { out.push(s["name"]) }
            if spec["transient"] and s["flap"] { out.push(s["name"] + "b") }
        }
    }
    return out
}

fn report_lines(path: str) -> list[str] {
    if not Path(path).exists() { return [] }
    return read_file(path).split("\n")
}

fn describe(spec: dict[str, any]) -> str {
    var parts: list[str] = []
    for c in spec["cells"] {
        let subs = c["subs"].map(|s| s["name"] + (if s["late"] {
            "(late)"
        } elif s["flap"] {
            "(flap)"
        } else {
            ""
        }))
        parts.push(
            f"proc {c["proc"]} iso {c["iso"]}: pubs {c["pubs"]} subs {subs}{if c["churn"] { " churn" } else { "" }}"
        )
    }
    let mode = if spec["transient"] { "transient local" } else { "volatile" }
    return f"{mode}; " + "; ".join(parts)
}

#: Run the topology in `spec` across separate processes and check every subscription.
fn run_topology(spec: dict[str, any], context_note: str) -> void {
    let what = f"{context_note}: {describe(spec)}"
    let base = f"{temp_dir()}/jairos_delivery_{pid()}_{_serial}"
    let spec_file = base + ".json"
    write_file(spec_file, stringify(spec))
    var procs: list[Process] = []
    var reports: list[str] = []
    var cells_of: dict[int, list[int]] = {}
    for c in spec["cells"] {
        let p: int = c["proc"]
        if not cells_of.has(p) { cells_of[p] = [] }
        cells_of[p].push(c["iso"])
    }
    for p in sorted(cells_of.keys()) {
        let report = f"{base}_p{p}"
        let child = spawn(
            [
                exe_path(),
                "run",
                here() + "delivery_peer.jai",
                spec_file,
                f"{p}",
                f"{DOMAIN}",
                report,
            ]
        )
        child.close_stdin()
        procs.push(child)
        for i in cells_of[p] { reports.push(f"{report}.{i}") }
    }
    let ctx = Context(args: [], domain_id: DOMAIN, host: true)
    let node = Node("delivery_orchestrator", context: ctx, enable_rosout: false)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(node)
    let quit = node.publisher(Empty, spec["pre"] + "/quit", qos: QoS(depth: 10))
    try {
        let want = expected_complete(spec)
        let deadline = monotonic_ns() + 90_000_000_000
        loop {
            var done: dict[str, bool] = {}
            for r in reports {
                for line in report_lines(r) {
                    if line.starts_with("complete ") { done[line.slice(9, line.len())] = true }
                }
            }
            if want.all(|w| done.has(w)) { break }
            for pr in procs {
                if pr.poll() != null {
                    throw RuntimeError(f"{what}: a peer exited early: {pr.read_stderr()}")
                }
            }
            if monotonic_ns() > deadline {
                throw RuntimeError(
                    f"{what}: incomplete after 90 s: have {done.keys()}, want {want}"
                )
            }
            ex.spin_once(0.01)
        }
        let settle = monotonic_ns() + 300_000_000
        while monotonic_ns() < settle { ex.spin_once(0.01) }
        let cells = spec["cells"].len()
        let waited = monotonic_ns() + 10_000_000_000
        while quit.get_subscription_count() < cells and monotonic_ns() < waited {
            ex.spin_once(0.01)
        }
        quit.publish(Empty())
        for pr in procs {
            let end = monotonic_ns() + 20_000_000_000
            while pr.poll() == null and monotonic_ns() < end { ex.spin_once(0.01) }
        }
        let n: int = spec["n"]
        var checked = 0
        for r in reports {
            let lines = report_lines(r)
            assert_true(lines.contains("done"), f"{what}: {r} has no final report: {lines}")
            for line in lines {
                if not line.starts_with("sub ") { continue }
                let parts = line.split(" ")
                let label = parts[1]
                let full = parts[2] == "1"
                let dups = parts[3].to_int() ?? -1
                let counts = parse(" ".join(parts.slice(4, parts.len())))
                assert_eq(dups, 0, f"{what}: subscription {label} got {dups} duplicates ({counts})")
                for (pub_label, count) in counts.items() {
                    assert_true(count <= n, f"{what}: {label} got {count} of {n} from {pub_label}")
                    if full { assert_eq(count, n, f"{what}: {label} from {pub_label}") }
                }
                if full {
                    assert_eq(counts.len(), spec["pubs"], f"{what}: {label} heard {counts.keys()}")
                }
                checked += 1
            }
        }
        assert_true(checked > 0, what)
    } finally {
        for pr in procs {
            if pr.poll() == null { pr.kill() }
            pr.wait()
        }
        ctx.shutdown()
        __prim__.shm_unlink(f"/jairos.{DOMAIN}.registry")
        Path(spec_file).remove()
        for r in reports { if Path(r).exists() { Path(r).remove() } }
    }
}

fn test_same_isolate_links_deliver_each_sample_once() -> void {
    let c = cell(0, 0)
    c["pubs"] = ["p0", "p1"]
    c["subs"] = [sub("s0"), sub("s1"), sub("s2", late: true)]
    c["churn"] = true
    run_topology(finish_spec([c], 40, true), "same isolate")
}

fn test_cross_isolate_links_deliver_each_sample_once() -> void {
    let a = cell(0, 0)
    a["pubs"] = ["p0"]
    let b = cell(0, 1)
    b["subs"] = [sub("s0"), sub("s1", flap: true), sub("s2", late: true)]
    b["churn"] = true
    run_topology(finish_spec([a, b], 40, true), "cross isolate")
}

fn test_cross_process_links_deliver_each_sample_once() -> void {
    let a = cell(0, 0)
    a["pubs"] = ["p0"]
    a["churn"] = true
    let b = cell(1, 0)
    b["subs"] = [sub("s0"), sub("s1", flap: true)]
    let c = cell(2, 0)
    c["subs"] = [sub("s2"), sub("s3", late: true)]
    c["churn"] = true
    run_topology(finish_spec([a, b, c], 40, true), "cross process")
}

fn test_mixed_links_from_one_publisher_deliver_each_sample_once() -> void {
    let a = cell(0, 0)
    a["pubs"] = ["p0"]
    a["subs"] = [sub("same")]
    let b = cell(0, 1)
    b["subs"] = [sub("iso")]
    b["churn"] = true
    let c = cell(1, 0)
    c["subs"] = [sub("proc"), sub("proc_late", late: true)]
    run_topology(finish_spec([a, b, c], 40, false), "mixed")
}

fn test_random_topologies_never_duplicate_or_lose() -> void {
    let fixed = env("JAIROS_DELIVERY_SEED")
    let first = if fixed != null { fixed.to_int() ?? 1 } else { monotonic_ns() % 1_000_000 }
    let rounds = if fixed != null { 1 } else { 4 }
    for k in 0..rounds {
        let seed = first + k
        print(f"delivery property seed {seed} (replay with JAIROS_DELIVERY_SEED={seed})")
        run_topology(random_spec(Random.with_seed(seed)), f"seed {seed}")
    }
}
