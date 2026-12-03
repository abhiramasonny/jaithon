#: Round-trip latency of a 64 byte UDP datagram over loopback between two processes.
from std.net import UdpSocket
from std.os import argv, env_or, exe_path, spawn
from std.time import monotonic_ns

let LEVEL = env_or("BENCH_LEVEL", "hard")
let SCALE = if LEVEL == "easy" { 100 } elif LEVEL == "medium" { 10 } else { 1 }
let ROUNDS = 100_000 // SCALE
const TIMEOUT = 10.0

fn child(parent_port: int, rounds: int) -> int {
    let sock = UdpSocket()
    sock.bind("127.0.0.1", 0)
    sock.connect("127.0.0.1", parent_port)
    let _hello = sock.send(bytes("hello"))
    for _i in 0..rounds {
        let _sent = sock.send(sock.recv(2048, TIMEOUT))
    }
    sock.close()
    return 0
}

fn percentile(sorted_ns: list[int], p: float) -> float {
    let index = int(float(sorted_ns.len() - 1) * p)
    return float(sorted_ns[index]) / 1000.0
}

fn parent() -> int {
    let sock = UdpSocket()
    sock.bind("127.0.0.1", 0)
    let peer = spawn(
        [exe_path(), "run", argv()[0], "child", f"{sock.local_addr()[1]}", f"{ROUNDS}"]
    )
    let hello = sock.recv_from(64, TIMEOUT)
    sock.connect("127.0.0.1", hello[2])
    let payload = bytes("x").repeat(64)
    var samples: list[int] = []
    for _i in 0..ROUNDS {
        let start = monotonic_ns()
        let _sent = sock.send(payload)
        let echo = sock.recv(2048, TIMEOUT)
        samples.push(monotonic_ns() - start)
        if echo.len() != 64 {
            print("udp_pingpong invalid: short echo")
            return 1
        }
    }
    let status = peer.wait()
    sock.close()
    if status != 0 {
        print(f"udp_pingpong invalid: peer status {status}")
        return 1
    }
    samples.sort()
    print(
        f"udp_pingpong rounds={ROUNDS} rtt_p50={percentile(samples, 0.5)}us rtt_p99={percentile(samples, 0.99)}us max={percentile(samples, 1.0)}us"
    )
    return 0
}

fn main() -> int {
    let args = argv()
    if args.len() >= 4 and args[1] == "child" {
        return child(args[2].to_int() ?? 0, args[3].to_int() ?? 0)
    }
    return parent()
}
