# `super` binds to the parent of the class that writes it, and passes keywords, defaults and spreads like any call.
class Base {
    pub var name: str
    pub var loud: bool
    pub var depth: int

    pub fn init(self, name: str, loud: bool = false, depth: int = 0) -> void {
        self.name = name
        self.loud = loud
        self.depth = depth
    }

    pub fn greet(self, punct: str = ".") -> str { return f"base {self.name}{punct}" }
}

class Mid extends Base {
    pub fn init(self, name: str, depth: int = 1) -> void {
        super.init(name, depth: depth)
    }

    pub fn greet(self, punct: str = "!") -> str {
        defer { print("mid defer:", super.greet(punct: "?")) }
        return "mid>" + super.greet(punct: punct)
    }
}

class Leaf extends Mid {
    pub fn init(self) -> void { super("leaf", depth: 2) }

    pub fn greet(self, punct: str = "~") -> str { return "leaf>" + super.greet(punct) }
}

class Loud extends Base {
    pub fn init(self, parts: list[any]) -> void { super.init(...parts) }
}

class Bare extends Base {
    pub fn init(self) -> void { super(name: "bare", loud: true) }
}

fn main() -> void {
    let mid = Mid("mid")
    print(mid.name, mid.loud, mid.depth)
    let leaf = Leaf()
    print(leaf.name, leaf.loud, leaf.depth)
    print(leaf.greet())
    let loud = Loud(["spread", true, 5])
    print(loud.name, loud.loud, loud.depth)
    let bare = Bare()
    print(bare.name, bare.loud, bare.depth)
    var total = 0
    for _ in 0..3000 { total += Leaf().depth }
    print(total)
}
