from ...core.mat import Mat
from .tables import ZIGZAG, STANDARD_LUMA_QUANT, STANDARD_CHROMA_QUANT, DCT_BASIS
from .tables import DC_LUMA_COUNTS, DC_LUMA_VALUES, DC_CHROMA_COUNTS, DC_CHROMA_VALUES
from .tables import AC_LUMA_COUNTS, AC_LUMA_VALUES, AC_CHROMA_COUNTS, AC_CHROMA_VALUES

fn scaled_table(base: list[int], quality: int) -> list[int] {
    #: The standard's quality scaling: below fifty the tables grow, above it
    #: they shrink, and every entry stays in 1..255.
    let clamped = max(1, min(100, quality))
    let factor = if clamped < 50 { 5000 // clamped } else { 200 - clamped * 2 }
    var out: list[int] = []
    for value in base {
        var scaled = (value * factor + 50) // 100
        if scaled < 1 { scaled = 1 }
        if scaled > 255 { scaled = 255 }
        out.push(scaled)
    }
    return out
}

#: Code and length for every symbol a canonical Huffman table defines.
#: The canonical Huffman codes as two flat lists indexed by symbol, rather than
#: a dict of tuples. A symbol is a byte, so 256 entries cover every table the
#: standard defines, and a lookup becomes one indexed read instead of a hash
#: probe and a tuple unpack -- which the coefficient loop below did for every
#: symbol it wrote. A length of zero means the table does not define that
#: symbol; `code` is meaningless there.
fn build_codes(counts: list[int], values: list[int]) -> tuple[list[int], list[int]] {
    var code_of = [0 for _index in 0..256]
    var length_of = [0 for _index in 0..256]
    var code = 0
    var index = 0
    for length in 0..16 {
        for _step in 0..counts[length] {
            code_of[values[index]] = code
            length_of[values[index]] = length + 1
            code += 1
            index += 1
        }
        code = code << 1
    }
    return (code_of, length_of)
}

class BitWriter {
    pub var out: list[int]
    var bits: int
    var count: int

    pub fn init(self) {
        self.out = []
        self.bits = 0
        self.count = 0
    }

    pub fn write(self, code: int, length: int) -> void {
        for index in 0..length {
            let bit = code >> length - 1 - index & 1
            self.bits = self.bits << 1 | bit
            self.count += 1
            if self.count == 8 {
                self.out.push(self.bits & 255)
                #: A literal FF has to be followed by a zero so it can never be
                #: mistaken for a marker.
                if self.bits & 255 == 0xFF { self.out.push(0) }
                self.bits = 0
                self.count = 0
            }
        }
    }

    pub fn flush(self) -> void {
        while self.count != 0 { self.write(1, 1) }
    }
}

fn magnitude_of(value: int) -> int {
    var size = 0
    var magnitude = abs(value)
    while magnitude > 0 {
        size += 1
        magnitude = magnitude >> 1
    }
    return size
}

#: `scratch` is the caller's, not a local: a fresh 64-element list an inner
#: transform allocates is one allocation a block -- thousands a frame -- and
#: the JIT cannot see the element kind of a list the body itself built, so a
#: local scratch also left the whole function running interpreted.
fn fdct_8x8(block: list[float], out: list[float], scratch: list[float]) -> void {
    #: Read once into a local. A global is a module lookup on every read, and
    #: the inner loops below read this 1024 times a block.
    let basis = DCT_BASIS
    #: Separable, matching `idct_8x8`: a column pass into a scratch block and
    #: then a row pass. Doing it as the literal double sum of the standard's
    #: definition costs 4096 multiply-adds and 8192 cosines a block; this
    #: costs 1024 multiply-adds and no cosines.
    for v in 0..8 {
        let row = v * 8
        for x in 0..8 {
            var total = 0.0
            for y in 0..8 { total += block[y * 8 + x] * basis[row + y] }
            scratch[row + x] = total
        }
    }
    for v in 0..8 {
        let row = v * 8
        for u in 0..8 {
            var total = 0.0
            let urow = u * 8
            for x in 0..8 { total += scratch[row + x] * basis[urow + x] }
            out[row + u] = total * 0.25
        }
    }
}

fn segment(out: list[int], marker: int, payload: list[int]) -> void {
    out.push(0xFF)
    out.push(marker)
    let length = payload.len() + 2
    out.push(length >> 8 & 255)
    out.push(length & 255)
    for byte in payload { out.push(byte) }
}

#: Encode a `Mat` as a baseline JPEG.
#:
#: Greyscale is written as a single component, colour as YCbCr at 4:4:4 —
#: subsampling would trade fidelity for size, and a codec used inside a vision
#: pipeline should not do that without being asked.
pub fn encode(image: Mat, quality: int = 95) -> bytes {
    let channels = image.channels()
    if channels != 1 and channels != 3 {
        throw ValueError(f"JPEG cannot hold {channels} channels")
    }
    let luma_quant = scaled_table(STANDARD_LUMA_QUANT, quality)
    let chroma_quant = scaled_table(STANDARD_CHROMA_QUANT, quality)
    #: The divisors in zigzag order, already inverted and already floats. The
    #: quantise loop below runs 64 times a block and thousands of times an
    #: image; leaving it to divide meant a division and an int-to-float
    #: conversion at every one of them, which measured as the single most
    #: expensive phase of encoding.
    let luma_recip = [1.0 / float(luma_quant[ZIGZAG[i]]) for i in 0..64]
    let chroma_recip = [1.0 / float(chroma_quant[ZIGZAG[i]]) for i in 0..64]
    let values = image.values()
    let width = image.cols
    let height = image.rows

    var out: list[int] = [0xFF, 0xD8]
    var quant_payload: list[int] = [0]
    for index in 0..64 { quant_payload.push(luma_quant[ZIGZAG[index]]) }
    segment(out, 0xDB, quant_payload)
    if channels == 3 {
        var chroma_payload: list[int] = [1]
        for index in 0..64 { chroma_payload.push(chroma_quant[ZIGZAG[index]]) }
        segment(out, 0xDB, chroma_payload)
    }

    var frame: list[int] = [
        8,
        height >> 8 & 255,
        height & 255,
        width >> 8 & 255,
        width & 255,
        channels,
    ]
    for index in 0..channels {
        frame.push(index + 1)
        frame.push(0x11)
        frame.push(if index == 0 { 0 } else { 1 })
    }
    segment(out, 0xC0, frame)

    let tables = [
        (0x00, DC_LUMA_COUNTS, DC_LUMA_VALUES),
        (0x10, AC_LUMA_COUNTS, AC_LUMA_VALUES),
        (0x01, DC_CHROMA_COUNTS, DC_CHROMA_VALUES),
        (0x11, AC_CHROMA_COUNTS, AC_CHROMA_VALUES),
    ]
    for (slot, counts, table_values) in tables {
        if channels == 1 and slot & 15 == 1 { continue }
        var payload: list[int] = [slot]
        for value in counts { payload.push(value) }
        for value in table_values { payload.push(value) }
        segment(out, 0xC4, payload)
    }

    var scan_header: list[int] = [channels]
    for index in 0..channels {
        scan_header.push(index + 1)
        scan_header.push(if index == 0 { 0x00 } else { 0x11 })
    }
    scan_header.push(0)
    scan_header.push(63)
    scan_header.push(0)
    segment(out, 0xDA, scan_header)

    let (dc_luma_code, dc_luma_len) = build_codes(DC_LUMA_COUNTS, DC_LUMA_VALUES)
    let (ac_luma_code, ac_luma_len) = build_codes(AC_LUMA_COUNTS, AC_LUMA_VALUES)
    let (dc_chroma_code, dc_chroma_len) = build_codes(DC_CHROMA_COUNTS, DC_CHROMA_VALUES)
    let (ac_chroma_code, ac_chroma_len) = build_codes(AC_CHROMA_COUNTS, AC_CHROMA_VALUES)

    let writer = BitWriter()
    var predictors = [0, 0, 0]
    #: One scratch block a component, filled by a single pass over the pixels.
    #: Converting inside the per-component loop instead ran the colour
    #: transform, the edge clamp and the address arithmetic three times for
    #: every pixel in the image.
    var planes = [[0.0 for _index in 0..64] for _component in 0..3]
    var coefficients = [0.0 for _index in 0..64]
    var dct_scratch = [0.0 for _index in 0..64]
    var levels = [0 for _index in 0..64]
    #: Locals, not globals and not a list of lists: each of these is read once
    #: a pixel or once a coefficient, and a module lookup or an outer index at
    #: that rate costs more than the arithmetic it feeds.
    let zigzag = ZIGZAG
    var luma_plane = planes[0]
    var cb_plane = planes[1]
    var cr_plane = planes[2]

    let blocks_across = (width + 7) // 8
    let blocks_down = (height + 7) // 8
    for by in 0..blocks_down {
        for bx in 0..blocks_across {
            for y in 0..8 {
                let sy = min(by * 8 + y, height - 1)
                let row = sy * width
                for x in 0..8 {
                    let sx = min(bx * 8 + x, width - 1)
                    let base = (row + sx) * channels
                    let cell = y * 8 + x
                    if channels == 1 {
                        luma_plane[cell] = values[base] - 128.0
                    } else {
                        let blue = values[base]
                        let green = values[base + 1]
                        let red = values[base + 2]
                        luma_plane[cell] = 0.299 * red + 0.587 * green + 0.114 * blue - 128.0
                        cb_plane[cell] = -0.168736 * red - 0.331264 * green + 0.5 * blue
                        cr_plane[cell] = 0.5 * red - 0.418688 * green - 0.081312 * blue
                    }
                }
            }
            for component in 0..channels {
                fdct_8x8(planes[component], coefficients, dct_scratch)
                let recip = if component == 0 { luma_recip } else { chroma_recip }
                let dc_code = if component == 0 { dc_luma_code } else { dc_chroma_code }
                let dc_len = if component == 0 { dc_luma_len } else { dc_chroma_len }
                let ac_code = if component == 0 { ac_luma_code } else { ac_chroma_code }
                let ac_len = if component == 0 { ac_luma_len } else { ac_chroma_len }

                for index in 0..64 {
                    let scaled = coefficients[zigzag[index]] * recip[index]
                    #: Round away from zero. `floor(x - 0.5)` for a negative
                    #: sends a coefficient of -1e-17 to -1, which turned every
                    #: flat block into noise and every file into ten times the
                    #: bytes it needed. `int()` truncates toward zero, so it is
                    #: already the floor on one side and the ceiling on the
                    #: other -- and unlike `math.floor` it is a single JIT
                    #: instruction rather than a call the tier declines.
                    levels[index] = if scaled >= 0.0 {
                        int(scaled + 0.5)
                    } else {
                        int(scaled - 0.5)
                    }
                }

                let difference = levels[0] - predictors[component]
                predictors[component] = levels[0]
                let dc_size = magnitude_of(difference)
                writer.write(dc_code[dc_size], dc_len[dc_size])
                if dc_size > 0 {
                    let encoded = if difference < 0 {
                        difference + (1 << dc_size) - 1
                    } else {
                        difference
                    }
                    writer.write(encoded, dc_size)
                }

                var run = 0
                for index in 1..64 {
                    let level = levels[index]
                    if level == 0 {
                        run += 1
                        continue
                    }
                    while run > 15 {
                        writer.write(ac_code[0xF0], ac_len[0xF0])
                        run -= 16
                    }
                    let size = magnitude_of(level)
                    let symbol = run * 16 + size
                    writer.write(ac_code[symbol], ac_len[symbol])
                    let encoded = if level < 0 { level + (1 << size) - 1 } else { level }
                    writer.write(encoded, size)
                    run = 0
                }
                if run > 0 { writer.write(ac_code[0], ac_len[0]) }
            }
        }
    }
    writer.flush()
    for byte in writer.out { out.push(byte) }
    out.push(0xFF)
    out.push(0xD9)
    return bytes(out)
}
