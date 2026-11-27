#: Accumulate strings in a list and join them once.
#:
#: Repeated `text = text + piece` copies the whole string on every append, an
#: O(n^2) cost; a builder appends in O(1) amortised time and pays one copy in
#: `build()`.
#:
#: ```
#: StringBuilder.from_parts(["a", "b", "c"]).build()   # "abc"
#: ```
pub class StringBuilder {
    var parts: list[str]
    var total: int

    #: Create an empty builder.
    pub fn init(self) {
        self.parts = []
        self.total = 0
    }

    #: Create a builder already holding `parts`.
    pub static fn from_parts(parts: list[str]) -> StringBuilder {
        let builder = StringBuilder()
        builder.extend(parts)
        return builder
    }

    #: Append `text`.
    pub fn push(self, text: str) -> void {
        self.parts.push(text)
        self.total += text.len()
    }

    #: Append `text` followed by a newline.
    pub fn push_line(self, text: str = "") -> void {
        self.push(text)
        self.push("\n")
    }

    #: Append every element of `texts`, in order.
    pub fn extend(self, texts: list[str]) -> void {
        for text in texts { self.push(text) }
    }

    #: Total number of characters appended so far.
    pub fn len(self) -> int { return self.total }

    #: Whether nothing has been appended.
    pub fn is_empty(self) -> bool { return self.total == 0 }

    #: Discard everything appended so far.
    pub fn clear(self) -> void {
        self.parts = []
        self.total = 0
    }

    #: Join everything appended so far. The builder stays usable afterwards.
    pub fn build(self) -> str { return "".join(self.parts) }

    fn __len__(self) -> int { return self.total }

    fn __str__(self) -> str { return self.build() }
}
