#: Service round-trip latency (p50/p99/p99.9) and calls per second with one call in flight, client
#: and server in one isolate, in two isolates and in two processes.
#:     ./jaithon run packages/jairos/bench/bench_services.jai [-- --quick]
import jairos as ros
from jairos import Context, Node, SingleThreadedExecutor, MultiThreadedExecutor, Future
from jairos.msg.example_interfaces import AddTwoInts
from std.isolate import is_main
from std.os import argv, exe_path, pid, spawn
from std.time import monotonic_ns

let DOMAIN: int = 150 + pid() % 50

fn pct(sorted_ns: list[int], p: float) -> float {
    var i = int(float(sorted_ns.len()) * p)
    if i >= sorted_ns.len() { i = sorted_ns.len() - 1 }
    return float(sorted_ns[i]) / 1000.0
}

fn add(req: any, resp: any) -> any {
    resp.sum = req.a + req.b
    return resp
}

fn measure(ex: any, cli: any, n: int) -> list[float] {
    let req = AddTwoInts.Request(a: 1, b: 2)
    for _w in 0..200 {
        let f = cli.call_async(req)
        ex.spin_until_future_complete(f, 5.0)
    }
    var lat: list[int] = []
    for _i in 0..n {
        let t0 = monotonic_ns()
        let f = cli.call_async(req)
        while not f.done() { ex.spin_once(1.0) }
        lat.push(monotonic_ns() - t0)
    }
    let start = monotonic_ns()
    for _i in 0..n {
        let f = cli.call_async(req)
        while not f.done() { ex.spin_once(1.0) }
    }
    let rate = float(n) / (float(monotonic_ns() - start) / 1e9)
    let s = sorted(lat)
    return [pct(s, 0.5), pct(s, 0.99), pct(s, 0.999), rate]
}

fn same_isolate(n: int) -> list[float] {
    let ctx = Context(args: [])
    let server = Node("bench_server", context: ctx)
    server.service(AddTwoInts, "bench_add", add)
    let client_node = Node("bench_client", context: ctx)
    let cli = client_node.client(AddTwoInts, "bench_add")
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(server)
    ex.add_node(client_node)
    let out = measure(ex, cli, n)
    ctx.shutdown()
    return out
}

fn server_isolate(ctx: Context) -> int {
    ros.init(context: ctx)
    let server = Node("bench_server_remote")
    server.service(AddTwoInts, "bench_add_remote", add)
    ros.run(server)
    return 0
}

fn cross_isolate(n: int) -> list[float] {
    let ctx = Context(args: [])
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(server_isolate, name: "bench_server")
    let client_node = Node("bench_client_remote", context: ctx)
    ex.add_node(client_node)
    let cli = client_node.client(AddTwoInts, "bench_add_remote")
    cli.wait_for_service(10.0)
    let out = measure(ex, cli, n)
    ctx.shutdown()
    ex.join()
    return out
}

fn server_process(domain: int) -> int {
    let ctx = Context(args: [], domain_id: domain, host: true)
    let server = Node("bench_server_process", context: ctx)
    server.service(AddTwoInts, "bench_add_process", add)
    let quit = Future()
    server.service(AddTwoInts, "bench_quit", fn(req: any, resp: any) -> any {
        quit.set_result(true)
        return resp
    })
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(server)
    ex.spin_until_future_complete(quit, 600.0)
    ex.spin_once(0.1)
    ctx.shutdown()
    return 0
}

fn cross_process(n: int) -> list[float] {
    let child = spawn([exe_path(), "run", argv()[0], "--", "--server", f"{DOMAIN}"])
    child.close_stdin()
    let ctx = Context(args: [], domain_id: DOMAIN, host: true)
    let client_node = Node("bench_client_process", context: ctx)
    let ex = SingleThreadedExecutor(ctx)
    ex.add_node(client_node)
    let cli = client_node.client(AddTwoInts, "bench_add_process")
    cli.wait_for_service(30.0)
    let out = measure(ex, cli, n)
    let quit = client_node.client(AddTwoInts, "bench_quit")
    quit.wait_for_service(10.0)
    ex.spin_until_future_complete(quit.call_async(AddTwoInts.Request()), 10.0)
    child.wait()
    ctx.shutdown()
    return out
}

if is_main() and not argv().contains("--server") {
    let n = if argv().contains("--quick") { 500 } else { 5000 }
    print("| path | p50 us | p99 us | p99.9 us | calls/s |")
    print("|---|---|---|---|---|")
    let a = same_isolate(n)
    print(f"| jaiROS same isolate | {a[0]:.1f} | {a[1]:.1f} | {a[2]:.1f} | {int(a[3])} |")
    let b = cross_isolate(n)
    print(f"| jaiROS cross isolate | {b[0]:.1f} | {b[1]:.1f} | {b[2]:.1f} | {int(b[3])} |")
    let c = cross_process(n)
    print(f"| jaiROS cross process | {c[0]:.1f} | {c[1]:.1f} | {c[2]:.1f} | {int(c[3])} |")
}

if is_main() and argv().contains("--server") {
    server_process(argv()[argv().len() - 1].to_int() ?? 0)
}
