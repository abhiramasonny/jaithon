#: vsc category=data typed=annot
#: Binary trees: build a depth-20 tree of heap nodes, sum it, drop it, repeated (allocation and GC against malloc/free).
const DEPTH: int = 20
const REPS: int = 20

class Node {
    pub var value: int
    pub var left: Node?
    pub var right: Node?

    fn init(self, value: int, left: Node?, right: Node?) {
        self.value = value
        self.left = left
        self.right = right
    }
}

fn build(depth: int, value: int) -> Node? {
    if depth == 0 { return null }
    return Node(value, build(depth - 1, value * 2), build(depth - 1, value * 2 + 1))
}

fn walk(node: Node?) -> int {
    if node == null { return 0 }
    return node.value + walk(node.left) + walk(node.right)
}

fn main() -> int {
    var total: int = 0
    for _rep in 0..REPS {
        let tree = build(DEPTH, 1)
        total = (total + walk(tree)) % 1000000007
    }
    print(DEPTH)
    print(total)
    return 0
}
