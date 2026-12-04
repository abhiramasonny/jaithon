#: Relinks instances in compiled code while the interpreter allocates; under incremental GC stress
#: the calls that start while the collector is marking run interpreted instead.
class Node {
    pub var v: int
    pub var nxt: Node?

    pub fn init(self, v: int) {
        self.v = v
        self.nxt = null
    }
}

@compile
fn relink(a: Node, b: Node?) -> int {
    let old = a.nxt
    a.nxt = b
    if old == null { return a.v }
    return old.v + a.v
}

fn main() {
    var keep: list[Node] = []
    for i in 0..64 { keep.push(Node(i)) }
    var total = 0
    for r in 0..20000 {
        let fresh = Node(r)
        var junk: list[list[int]] = []
        for j in 0..8 { junk.push([j, r, j * r]) }
        total += relink(keep[r % 64], fresh) + junk.len()
    }
    var s = 0
    for n in keep {
        let x = n.nxt
        if x != null { s += x.v }
    }
    print(total, s)
    print(__prim__.tier_stats())
}
