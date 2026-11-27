#: Baseline JPEG, both directions.
#:
#: Decoding covers baseline sequential DCT with Huffman coding — the encoding
#: every camera and every web image uses — at any chroma subsampling, with
#: restart markers. Progressive JPEG is refused rather than half-decoded.
#:
#: Encoding writes baseline 4:2:0 for colour and 4:4:4 for greyscale, with the
#: standard Annex K tables scaled by a quality setting.
from std.os import env_or
from ..core.mat import Mat
from ..core.types import CV_8U, CV_MAKETYPE
from .jpeg.tables import ZIGZAG, STANDARD_LUMA_QUANT, STANDARD_CHROMA_QUANT, DCT_BASIS
from .jpeg.tables import DC_LUMA_COUNTS, DC_LUMA_VALUES, DC_CHROMA_COUNTS, DC_CHROMA_VALUES
from .jpeg.tables import AC_LUMA_COUNTS, AC_LUMA_VALUES, AC_CHROMA_COUNTS, AC_CHROMA_VALUES
from .jpeg.core import HuffmanTable, Component
from .jpeg.fast import release_buffers, scan_fast
from .jpeg.encoder import encode
export { ZIGZAG, STANDARD_LUMA_QUANT, STANDARD_CHROMA_QUANT }
export { HuffmanTable, Component }
export { release_buffers }
export { encode }

#: Read once. On, a scan goes through `scan_fast`: a lookahead Huffman decode,
#: a sparse IDCT and integer planes, with the same arithmetic in the same
#: order as the reference loop in `scan`, so the picture is the same byte for
#: byte. A stream the fast path cannot reproduce exactly -- one that reads past
#: a restart marker, an odd sampling layout -- is handed back to the reference
#: loop. Off, every scan goes through the reference loop.
let _FAST_JPEG = env_or("JAICV_FAST_JPEG", "1") != "0"

#: Whether `data` starts with a JPEG marker.
pub fn looks_like(data: bytes) -> bool {
    return data.len() >= 3 and data[0] == 0xFF and data[1] == 0xD8 and data[2] == 0xFF
}

#: Reads the entropy-coded segment one bit at a time, unstuffing the `FF 00`
#: pairs a JPEG inserts so a marker can never appear inside the data.
pub class BitReader {
    pub let data: bytes
    pub var at: int
    var bits: int
    var count: int

    pub fn init(self, data: bytes, at: int) {
        self.data = data
        self.at = at
        self.bits = 0
        self.count = 0
    }

    pub fn next_bit(self) -> int {
        if self.count == 0 {
            if self.at >= self.data.len() { return 0 }
            var byte = self.data[self.at]
            self.at += 1
            if byte == 0xFF {
                let following = if self.at < self.data.len() { self.data[self.at] } else { 0 }
                if following == 0x00 {
                    self.at += 1
                } elif following >= 0xD0 and following <= 0xD7 {
                    self.at += 1
                    byte = self.data[self.at]
                    self.at += 1
                } else {
                    return 0
                }
            }
            self.bits = byte
            self.count = 8
        }
        self.count -= 1
        return self.bits >> self.count & 1
    }

    pub fn receive(self, length: int) -> int {
        var value = 0
        for _index in 0..length { value = value << 1 | self.next_bit() }
        return value
    }

    #: Sign-extend a value the standard stores in magnitude form.
    pub fn extend(self, value: int, length: int) -> int {
        if length == 0 { return 0 }
        if value < 1 << length - 1 { return value - (1 << length) + 1 }
        return value
    }

    pub fn decode(self, table: HuffmanTable) -> int {
        var code = 0
        for length in 0..16 {
            code = code << 1 | self.next_bit()
            if table.max_code[length] >= 0 and code <= table.max_code[length] {
                let index = table.value_at[length] + code - table.min_code[length]
                if index < table.values.len() { return table.values[index] }
                return 0
            }
        }
        return 0
    }

    pub fn align(self) -> void { self.count = 0 }
}

#: `scratch` is the caller's, not a local: a fresh 64-element list an inner
#: transform allocates is one allocation a block -- thousands a frame -- and
#: the JIT cannot see the element kind of a list the body itself built, so a
#: local scratch also left the whole function running interpreted.
fn idct_8x8(block: list[float], out: list[float], scratch: list[float]) -> void {
    #: A separable float IDCT: rows first, then columns. Slower than the
    #: integer approximations a production encoder uses and exact enough that
    #: the result never differs from a reference decoder by more than a unit.
    for u in 0..8 {
        for x in 0..8 {
            var total = 0.0
            for v in 0..8 {
                let coefficient = block[v * 8 + u]
                if coefficient == 0.0 { continue }
                total += coefficient * DCT_BASIS[v * 8 + x]
            }
            scratch[x * 8 + u] = total * 0.5
        }
    }
    for y in 0..8 {
        for x in 0..8 {
            var total = 0.0
            for u in 0..8 {
                let coefficient = scratch[y * 8 + u]
                if coefficient == 0.0 { continue }
                total += coefficient * DCT_BASIS[u * 8 + x]
            }
            out[y * 8 + x] = total * 0.5
        }
    }
}

#: Decode a baseline JPEG into a BGR (or single-channel) `Mat`.
pub fn decode(data: bytes) -> Mat { return decode_with(data, _FAST_JPEG) }

#: `decode`, choosing the scan: `fast` takes `scan_fast` where it can
#: reproduce the reference exactly, and false always takes the reference loop.
#: The two give the same bytes; this is how a test holds them to it.
pub fn decode_with(data: bytes, fast: bool) -> Mat {
    if not looks_like(data) { throw ValueError("this is not a JPEG") }
    var quant: dict[int, list[int]] = {}
    #: Seeded with the tables of the standard's Annex K. A conforming JPEG
    #: sends its own DHT and overwrites all four before the scan, so this
    #: changes nothing for one; a motion-JPEG frame out of an AVI usually sends
    #: no DHT at all, because the tables are the same in every frame and the
    #: format leaves them implied. Without this such a frame decodes to
    #: whatever the missing table would have said, which is nothing.
    var dc_tables: dict[int, HuffmanTable] = {
        0: HuffmanTable(DC_LUMA_COUNTS, DC_LUMA_VALUES),
        1: HuffmanTable(DC_CHROMA_COUNTS, DC_CHROMA_VALUES),
    }
    var ac_tables: dict[int, HuffmanTable] = {
        0: HuffmanTable(AC_LUMA_COUNTS, AC_LUMA_VALUES),
        1: HuffmanTable(AC_CHROMA_COUNTS, AC_CHROMA_VALUES),
    }
    var components: list[Component] = []
    var frame_width = 0
    var frame_height = 0
    var restart_interval = 0
    var at = 2

    while at + 4 <= data.len() {
        if data[at] != 0xFF {
            at += 1
            continue
        }
        let marker = data[at + 1]
        at += 2
        if marker == 0xD8 or marker == 0x01 or marker >= 0xD0 and marker <= 0xD7 { continue }
        if marker == 0xD9 { break }
        if at + 2 > data.len() { break }
        let length = data[at] << 8 | data[at + 1]
        let body = at + 2
        let body_end = at + length

        if marker == 0xDB {
            var cursor = body
            while cursor < body_end {
                let precision = data[cursor] >> 4
                let slot = data[cursor] & 15
                cursor += 1
                var table: list[int] = []
                for index in 0..64 {
                    if precision == 0 {
                        table.push(data[cursor + index])
                    } else {
                        table.push(data[cursor + index * 2] << 8 | data[cursor + index * 2 + 1])
                    }
                }
                cursor += if precision == 0 { 64 } else { 128 }
                quant[slot] = table
            }
        } elif marker == 0xC4 {
            var cursor = body
            while cursor < body_end {
                let kind = data[cursor] >> 4
                let slot = data[cursor] & 15
                cursor += 1
                var counts: list[int] = []
                var total = 0
                for index in 0..16 {
                    counts.push(data[cursor + index])
                    total += data[cursor + index]
                }
                cursor += 16
                var values: list[int] = []
                for index in 0..total { values.push(data[cursor + index]) }
                cursor += total
                let table = HuffmanTable(counts, values)
                if kind == 0 { dc_tables[slot] = table } else { ac_tables[slot] = table }
            }
        } elif marker == 0xC0 or marker == 0xC1 {
            frame_height = data[body + 1] << 8 | data[body + 2]
            frame_width = data[body + 3] << 8 | data[body + 4]
            let count = data[body + 5]
            components = []
            for index in 0..count {
                let base = body + 6 + index * 3
                components.push(
                    Component(data[base], data[base + 1] >> 4, data[base + 1] & 15, data[base + 2])
                )
            }
        } elif marker == 0xC2 {
            throw ValueError("progressive JPEG is not supported")
        } elif marker == 0xC3 or marker >= 0xC5 and marker <= 0xCF and marker != 0xC8 {
            throw ValueError(f"JPEG frame type {marker} is not supported")
        } elif marker == 0xDD {
            restart_interval = data[body] << 8 | data[body + 1]
        } elif marker == 0xDA {
            let count = data[body]
            for index in 0..count {
                let id = data[body + 1 + index * 2]
                let tables = data[body + 2 + index * 2]
                for component in components {
                    if component.id == id {
                        component.dc_table = tables >> 4
                        component.ac_table = tables & 15
                    }
                }
            }
            return scan(
                data,
                body_end,
                components,
                quant,
                dc_tables,
                ac_tables,
                frame_width,
                frame_height,
                restart_interval,
                fast
            )
        }
        at = body_end
    }
    throw ValueError("this JPEG has no scan")
}

fn scan(
    data: bytes,
    start: int,
    components: list[Component],
    quant: dict[int, list[int]],
    dc_tables: dict[int, HuffmanTable],
    ac_tables: dict[int, HuffmanTable],
    frame_width: int,
    frame_height: int,
    restart_interval: int,
    fast: bool
) -> Mat {
    if components.len() == 0 or frame_width == 0 or frame_height == 0 {
        throw ValueError("this JPEG has no frame")
    }
    var max_h = 1
    var max_v = 1
    for component in components {
        if component.h > max_h { max_h = component.h }
        if component.v > max_v { max_v = component.v }
    }
    let mcu_width = max_h * 8
    let mcu_height = max_v * 8
    let mcus_across = (frame_width + mcu_width - 1) // mcu_width
    let mcus_down = (frame_height + mcu_height - 1) // mcu_height

    for component in components {
        component.width = mcus_across * component.h * 8
        component.height = mcus_down * component.v * 8
    }

    #: Resolved once, not once a block. The lookup and its null check ran for
    #: every 8x8 block of every component -- thousands a frame -- and the JIT
    #: cannot settle a local that is sometimes null, so doing it inside
    #: `decode_block` also left that whole function interpreted.
    var quant_tables: list[list[int]] = []
    var block_dc: list[HuffmanTable] = []
    var block_ac: list[HuffmanTable] = []
    for component in components {
        let table = quant.get(component.quant, null)
        if table is null {
            throw ValueError("this JPEG names a quantisation table it never defined")
        }
        let dc = dc_tables.get(component.dc_table, null)
        let ac = ac_tables.get(component.ac_table, null)
        if dc is null or ac is null {
            throw ValueError("this JPEG names a Huffman table it never defined")
        }
        quant_tables.push(table)
        block_dc.push(dc)
        block_ac.push(ac)
    }

    if fast {
        let quick = scan_fast(
            data,
            start,
            components,
            quant_tables,
            block_dc,
            block_ac,
            frame_width,
            frame_height,
            restart_interval,
            max_h,
            max_v,
            mcus_across,
            mcus_down
        )
        if quick is not null { return quick }
    }

    for component in components {
        component.samples = [0.0 for _index in 0..component.width * component.height]
        component.predictor = 0
    }
    let reader = BitReader(data, start)
    var block = [0.0 for _index in 0..64]
    var pixels = [0.0 for _index in 0..64]
    var dct_scratch = [0.0 for _index in 0..64]
    var since_restart = 0

    for mcu_y in 0..mcus_down {
        for mcu_x in 0..mcus_across {
            if restart_interval > 0 and since_restart == restart_interval {
                reader.align()
                #: A restart marker resets every predictor, which is what makes
                #: a corrupt stream recoverable from the next one.
                skip_restart(reader)
                for component in components { component.predictor = 0 }
                since_restart = 0
            }
            for slot in 0..components.len() {
                let component = components[slot]
                for by in 0..component.v {
                    for bx in 0..component.h {
                        decode_block(
                            reader,
                            component,
                            quant_tables[slot],
                            block_dc[slot],
                            block_ac[slot],
                            block
                        )
                        idct_8x8(block, pixels, dct_scratch)
                        let origin_x = (mcu_x * component.h + bx) * 8
                        let origin_y = (mcu_y * component.v + by) * 8
                        for y in 0..8 {
                            for x in 0..8 {
                                #: Rounded and clamped here, as a reference
                                #: decoder does before upsampling, so the
                                #: triangle filter below sees whole samples.
                                component.samples[(origin_y + y) * component.width + origin_x + x] = clamp255(
                                    pixels[y * 8 + x] +
                                        128.0
                                )
                            }
                        }
                    }
                }
            }
            since_restart += 1
        }
    }
    return assemble(components, frame_width, frame_height, max_h, max_v)
}

fn skip_restart(reader: BitReader) -> void {
    while reader.at + 1 < reader.data.len() {
        if reader.data[reader.at] == 0xFF {
            let marker = reader.data[reader.at + 1]
            if marker >= 0xD0 and marker <= 0xD7 {
                reader.at += 2
                return
            }
        }
        reader.at += 1
    }
}

#: The tables are resolved by the caller, once a scan rather than once a
#: block; see the note where they are built.
fn decode_block(
    reader: BitReader,
    component: Component,
    table: list[int],
    dc: HuffmanTable,
    ac: HuffmanTable,
    block: list[float]
) -> void {
    for index in 0..64 { block[index] = 0.0 }

    let length = reader.decode(dc)
    let difference = reader.extend(reader.receive(length), length)
    component.predictor += difference
    block[0] = float(component.predictor * table[0])

    var index = 1
    while index < 64 {
        let symbol = reader.decode(ac)
        if symbol == 0 { break }
        let run = symbol >> 4
        let size = symbol & 15
        if size == 0 {
            if run != 15 { break }
            index += 16
            continue
        }
        index += run
        if index >= 64 { break }
        let value = reader.extend(reader.receive(size), size)
        block[ZIGZAG[index]] = float(value * table[index])
        index += 1
    }
}

#: Expand a subsampled plane to full resolution with the triangle filter a
#: reference decoder uses.
#:
#: Repeating the nearest sample instead is visibly blockier and disagrees with
#: libjpeg by up to thirteen units on a 4:2:0 image; the 3:1 weighting matches
#: it to within rounding.
fn upsample_axis(
    samples: list[float],
    width: int,
    height: int,
    factor: int,
    horizontal: bool
) -> tuple[list[float], int, int] {
    if factor <= 1 { return (samples, width, height) }
    let out_width = if horizontal { width * factor } else { width }
    let out_height = if horizontal { height } else { height * factor }
    var out = [0.0 for _index in 0..out_width * out_height]
    let length = if horizontal { width } else { height }
    let lanes = if horizontal { height } else { width }
    for lane in 0..lanes {
        for index in 0..length {
            let previous = samples[pick(if index > 0 {
                index - 1
            } else {
                0
            }, lane, width, horizontal)]
            let here = samples[pick(index, lane, width, horizontal)]
            let following = samples[pick(if index + 1 < length {
                index + 1
            } else {
                length - 1
            }, lane, width, horizontal)]
            if factor == 2 {
                #: Every sample reaching here came out of `clamp255`, so both
                #: weighted sums are non-negative and truncation is the floor.
                let first = float(int((3.0 * here + previous + 2.0) * 0.25))
                let second = float(int((3.0 * here + following + 1.0) * 0.25))
                out[pick(index * 2, lane, out_width, horizontal)] = first
                out[pick(index * 2 + 1, lane, out_width, horizontal)] = second
                continue
            }
            for step in 0..factor {
                out[pick(index * factor + step, lane, out_width, horizontal)] = here
            }
        }
    }
    return (out, out_width, out_height)
}

fn pick(index: int, lane: int, width: int, horizontal: bool) -> int {
    if horizontal { return lane * width + index }
    return index * width + lane
}

#: The planes put back together as one picture.
#:
#: This was moved onto the device once, upsampling by indexing and converting
#: from YCbCr in one kernel per pixel, and it bought 1.5% of a 720p decode --
#: about five milliseconds of three hundred and thirty. The colour conversion
#: is not where the time is. The entropy decode above it is: Huffman coding is
#: serial by construction, and it is the whole cost. Anything that matters here
#: has to attack that, or hand the file to a decoder that already has.
fn assemble(components: list[Component], width: int, height: int, max_h: int, max_v: int) -> Mat {
    for component in components {
        if component.h < max_h {
            let (grown, w, h) = upsample_axis(
                component.samples,
                component.width,
                component.height,
                max_h // component.h,
                true
            )
            component.samples = grown
            component.width = w
            component.height = h
            component.h = max_h
        }
        if component.v < max_v {
            let (grown, w, h) = upsample_axis(
                component.samples,
                component.width,
                component.height,
                max_v // component.v,
                false
            )
            component.samples = grown
            component.width = w
            component.height = h
            component.v = max_v
        }
    }
    let channels = if components.len() == 1 { 1 } else { 3 }
    var values: list[float] = []
    for y in 0..height {
        for x in 0..width {
            if channels == 1 {
                values.push(clamp255(sample(components[0], x, y, max_h, max_v)))
                continue
            }
            let luma = sample(components[0], x, y, max_h, max_v)
            let cb = sample(components[1], x, y, max_h, max_v) - 128.0
            let cr = sample(components[2], x, y, max_h, max_v) - 128.0
            #: JPEG stores YCbCr; the rest of jaicv works in BGR.
            values.push(clamp255(luma + 1.772 * cb))
            values.push(clamp255(luma - 0.344136 * cb - 0.714136 * cr))
            values.push(clamp255(luma + 1.402 * cr))
        }
    }
    return Mat.from_list(height, width, CV_MAKETYPE(CV_8U, channels), values)
}

fn sample(component: Component, x: int, y: int, max_h: int, max_v: int) -> float {
    #: A subsampled plane is expanded by repeating, which is what a baseline
    #: decoder does and what OpenCV's does.
    let sx = x * component.h // max_h
    let sy = y * component.v // max_v
    let cx = min(sx, component.width - 1)
    let cy = min(sy, component.height - 1)
    return component.samples[cy * component.width + cx]
}

fn clamp255(value: float) -> float {
    #: Clamping first leaves only a non-negative argument to round, and for
    #: one of those `int()` truncates to the same whole number `math.floor`
    #: returns -- but as a single JIT instruction rather than a call, which
    #: this tier declines. Every decoded sample passes through here.
    if value <= 0.0 { return 0.0 }
    if value >= 255.0 { return 255.0 }
    return float(int(value + 0.5))
}
