#: Call a gz-transport service from Jaithon over the wire: `gz_call.jai -- <service> <ReqType> <RepType> [<field>=<int|bool>...]`.
from std.os import argv
from jaizebo.gz.gzbus import GzBus, GzNode
from jaizebo.gz.gzwire import GzWire
from jaizebo.gz.gzmsgs import GzMsg

let a = argv()
var k = 0
while k < a.len() and not a[k].ends_with("gz_call.jai") { k += 1 }
k += 1
let bus = GzBus()
let w = GzWire(bus)
w.spin(2.5)
let req = GzMsg(a[k + 1])
for kv in a[k + 3:] {
    let parts = kv.split("=")
    let v: any = if parts[1] == "true" {
        true
    } elif parts[1] == "false" {
        false
    } else {
        parts[1].to_int() ?? 0
    }
    let _s = req.set(parts[0], v)
}
let rep = GzNode(bus).request(a[k], req, a[k + 2], 5.0)
print(if rep is null { "no reply" } else { rep.text() })
let rep2 = GzNode(bus).request(a[k], req, a[k + 2], 5.0)
print("second:", if rep2 is null { "no reply" } else { rep2.text() })
print("services seen:", bus.service_list().len())
w.spin(0.5)
for line in w.describe() { print("  ", line) }
w.close()
