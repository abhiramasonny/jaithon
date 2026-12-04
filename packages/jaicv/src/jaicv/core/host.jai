#: A `Buffer` held in host memory, the storage a `Mat` gets on a machine with no GPU: uploads, downloads
#: and fills work on it, and anything that would dispatch a kernel on it fails as it does without a device.
from std.gpu import Buffer

var _next_key: list[int] = [1 << 40]

#: `count` float slots in a host list; `view` windows share it.
pub class HostBuffer extends Buffer {
    pub var data: list[float]
    pub var base: int
    pub var key: int
    var released: bool

    pub fn init(self, count: int, data: list[float]? = null, base: int = 0, key: int = 0) {
        let k = if key != 0 { key } else { _next_key[0] }
        if key == 0 { _next_key[0] = k + 1 }
        super.init(count, handle: k)
        self.key = k
        self.base = base
        self.released = false
        if data != null {
            self.data = data ?? []
        } else {
            var fresh: list[float] = []
            for _i in 0..max(count, 1) { fresh.push(0.0) }
            self.data = fresh
        }
    }

    fn check(self, offset: int, count: int) -> void {
        if self.released { throw RuntimeError("this buffer has already been freed") }
        if offset < 0 or count < 0 or offset + count > self.count {
            throw ValueError(f"{count} values at {offset} exceed capacity {self.count}")
        }
    }

    pub fn view(self, offset: int, count: int) -> Buffer {
        self.check(offset, count)
        return HostBuffer(count, self.data, self.base + offset, self.key)
    }

    pub fn upload(self, values: list[float], offset: int = 0) -> void {
        self.check(offset, values.len())
        let start = self.base + offset
        for i in 0..values.len() { self.data[start + i] = values[i] }
    }

    pub fn upload_u8(
        self,
        data: bytes,
        source_offset: int = 0,
        count: int? = null,
        offset: int = 0,
        scale: float = 1.0
    ) -> void {
        let wanted = count ?? data.len() - source_offset
        self.check(offset, wanted)
        let start = self.base + offset
        for i in 0..wanted { self.data[start + i] = float(data[source_offset + i]) * scale }
    }

    pub fn download(self, offset: int = 0, count: int? = null) -> list[float] {
        let wanted = count ?? self.count - offset
        self.check(offset, wanted)
        return self.data.slice(self.base + offset, self.base + offset + wanted)
    }

    pub fn download_u8(self, offset: int = 0, count: int? = null, scale: float = 1.0) -> bytes {
        if scale == 0.0 { throw ValueError("download_u8 scale must not be zero") }
        return __prim__.bytes_quantise(self.download(offset, count), 1.0 / scale)
    }

    pub fn fill(self, value: float) -> void {
        self.check(0, self.count)
        for i in 0..self.count { self.data[self.base + i] = value }
    }

    pub fn fill_zero(self) -> void { self.fill(0.0) }

    pub fn free(self) -> void { self.released = true }

    pub fn is_freed(self) -> bool { return self.released }

    pub fn handle_of(self) -> int { return self.key }
}
