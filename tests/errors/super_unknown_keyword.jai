# expect: E0603
class Base {
    pub var name: str

    pub fn init(self, name: str, loud: bool = false) -> void { self.name = name }
}

class Child extends Base {
    pub fn init(self) -> void { super.init("child", quiet: true) }
}

print(Child().name)
