from std.os import argv
from jaizebo.gz.server import SimServer
from jaizebo.gz.gzwire import GzWire

let a = argv()
let worlds = a.filter(|x| x.ends_with(".sdf"))
let s = SimServer(worlds[0], paused: not a.contains("-r"))
for i in s.issues { print("issue:", i) }
let w = GzWire(s.bus)
print("partition", s.bus.partition, "pub", w.pub_address, "srv", w.replier_address)
var next = 0
s.link_poll = fn() -> void {
    w.poll()
    if a.contains("--debug") and s.info.iterations >= next {
        next = s.info.iterations + 2000
        print("t", s.info.sim_time, "remote pubs", w.remote_pubs.keys(), "remote subs", w.remote_subs)
        for line in w.describe() {
            print("  ", line)
        }
    }
}
s.run(0, realtime: true)
