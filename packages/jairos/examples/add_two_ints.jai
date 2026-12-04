#: The ROS 2 demo_nodes add_two_ints_server and add_two_ints_client: the server runs in its own
#: isolate, the client waits for it, sends requests asynchronously and logs the sums.
#:     ./jaithon run packages/jairos/examples/add_two_ints.jai [-- --count 3]
import jairos as ros
from jairos import Context, Node, MultiThreadedExecutor
from jairos.msg.example_interfaces import AddTwoInts
from std.os import argv
from std.isolate import is_main

fn add(req: any, resp: any) -> any {
    resp.sum = req.a + req.b
    ros.get_logger("add_two_ints_server").info(f"Incoming request\na: {req.a} b: {req.b}")
    return resp
}

fn server_isolate(ctx: Context) -> int {
    ros.init(context: ctx)
    let server = Node("add_two_ints_server")
    server.service(AddTwoInts, "add_two_ints", add)
    ros.run(server)
    return 0
}

if is_main() {
    let args = argv()
    let at = if args.contains("--count") { args.index("--count") } else { -1 }
    let count = if at >= 0 and at + 1 < args.len() { args[at + 1].to_int() ?? 3 } else { 3 }
    let ctx = ros.init()
    let ex = MultiThreadedExecutor(context: ctx)
    ex.add_isolate(server_isolate, name: "add_two_ints_server")
    let client_node = Node("add_two_ints_client")
    ex.add_node(client_node)
    let client = client_node.client(AddTwoInts, "add_two_ints")
    while not client.wait_for_service(1.0) {
        client_node.get_logger().info("service not available, waiting again...")
    }
    var done = 0
    for i in 0..count {
        client.call_async(AddTwoInts.Request(a: 2 + i, b: 3)).add_done_callback(fn(f: any) -> void {
            client_node.get_logger().info(f"Result of add_two_ints: {f.result().sum}")
            done += 1
        })
    }
    while done < count { ex.spin_once(1.0) }
    let blocking = client.call(AddTwoInts.Request(a: 40, b: 2), 2.0)
    client_node.get_logger().info(f"Blocking call outside callbacks: {blocking.sum}")
    ros.shutdown()
    ex.join()
}
