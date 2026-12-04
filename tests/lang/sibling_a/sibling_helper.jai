pub class Token {
    pub var label: str

    pub fn init(self, label: str) { self.label = label }
}

pub fn origin() -> str { return "a" }

pub fn make(label: str) -> Token { return Token(label) }
