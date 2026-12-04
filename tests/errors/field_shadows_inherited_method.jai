# expect: E0709
class Base {
    pub fn client(self) -> int { return 1 }
}

class Node extends Base {
    pub var client: int

    pub fn init(self) { self.client = 2 }
}

print(Node().client)
