#: One Huffman table, as a JPEG stores it: counts by length, then the values.
pub class HuffmanTable {
    #: Smallest code of each length, indexed by length minus one.
    pub let min_code: list[int]
    #: Largest code of each length, or -1 when that length is unused.
    pub let max_code: list[int]
    #: Index into `values` where each length's codes begin.
    pub let value_at: list[int]
    #: The symbols, in code order.
    pub let values: list[int]
    #: This table as `scan_fast` reads it (see `lookahead_for`), built the
    #: first time it is wanted.
    pub var lookahead: list[int]

    pub fn init(self, counts: list[int], values: list[int]) {
        self.values = values
        self.lookahead = []
        var min_code: list[int] = []
        var max_code: list[int] = []
        var value_at: list[int] = []
        var code = 0
        var index = 0
        for length in 0..16 {
            value_at.push(index)
            min_code.push(code)
            if counts[length] == 0 {
                max_code.push(-1)
            } else {
                max_code.push(code + counts[length] - 1)
                code += counts[length]
                index += counts[length]
            }
            code = code << 1
        }
        self.min_code = min_code
        self.max_code = max_code
        self.value_at = value_at
    }
}

#: One colour component of a frame.
pub class Component {
    pub let id: int
    pub var h: int
    pub var v: int
    pub let quant: int
    pub var dc_table: int
    pub var ac_table: int
    pub var predictor: int
    pub var samples: list[float]
    pub var width: int
    pub var height: int

    pub fn init(self, id: int, h: int, v: int, quant: int) {
        self.id = id
        self.h = h
        self.v = v
        self.quant = quant
        self.dc_table = 0
        self.ac_table = 0
        self.predictor = 0
        self.samples = []
        self.width = 0
        self.height = 0
    }
}
