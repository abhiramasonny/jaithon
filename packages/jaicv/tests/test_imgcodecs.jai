#: The fast JPEG and PNG decoders against the reference decoders they replace.
#:
#: Both fast paths promise the same bytes as the code they stand in front of,
#: not merely a close picture, so every case here compares the two outputs
#: exactly. The inputs are made here with jaicv's own encoders: photographs
#: and datasets are checked by hash outside the suite (packages/jaicv/README.md
#: says how), and images do not go in the repo.
import std.gpu as gpu
import jaicv.imgcodecs.jpeg as jpeg
import jaicv.imgcodecs.png as png

from std.test import assert_eq, assert_true
from jaicv.core.mat import Mat
from jaicv.core.types import CV_8UC1, CV_8UC3, CV_8UC4, CV_16UC3

fn have_gpu() -> bool { return gpu.is_available() }

#: Deterministic texture: a gradient for the low frequencies, a hash for the
#: high ones, so the JPEG has long codes and large coefficients as well as
#: short ones.
fn texture(rows: int, cols: int, type_code: int, seed: int) -> Mat {
    let channels = if type_code == CV_8UC1 { 1 } elif type_code == CV_8UC4 { 4 } else { 3 }
    var values: list[float] = []
    var state = seed * 2654435761 % 4294967296
    for y in 0..rows {
        for x in 0..cols {
            for c in 0..channels {
                state = (state * 1103515245 + 12345) % 2147483648
                let noise = state >> 16 & 63
                let smooth = (x * 7 + y * 5 + c * 40) % 192
                values.push(float(smooth + noise))
            }
        }
    }
    return Mat.from_list(rows, cols, type_code, values)
}

fn same_jpeg(data: bytes) -> void {
    let fast = jpeg.decode_with(data, true)
    let reference = jpeg.decode_with(data, false)
    assert_eq(fast.rows, reference.rows)
    assert_eq(fast.cols, reference.cols)
    assert_eq(fast.channels(), reference.channels())
    assert_true(fast.to_bytes() == reference.to_bytes())
    fast.release()
    reference.release()
}

#: Whatever the reference does with `data` -- a picture or an error -- the
#: fast path does too.
fn same_outcome(data: bytes) -> void {
    var reference_error = ""
    var fast_error = ""
    var reference: Mat? = null
    var fast: Mat? = null
    try {
        reference = jpeg.decode_with(data, false)
    } catch error {
        reference_error = f"{error}"
    }
    try {
        fast = jpeg.decode_with(data, true)
    } catch error {
        fast_error = f"{error}"
    }
    assert_eq(fast_error, reference_error)
    if reference is not null and fast is not null {
        assert_true(fast.to_bytes() == reference.to_bytes())
    }
}

fn test_the_fast_jpeg_scan_matches_the_reference_byte_for_byte() -> void {
    if not have_gpu() { return }
    for size in [[1, 1], [5, 7], [16, 16], [17, 33], [48, 64]] {
        for type_code in [CV_8UC1, CV_8UC3] {
            let image = texture(size[0], size[1], type_code, size[0] * 31 + size[1])
            for quality in [100, 75, 15] { same_jpeg(jpeg.encode(image, quality)) }
            image.release()
        }
    }
}

fn be(value: int) -> list[int] {
    return [value >> 24 & 255, value >> 16 & 255, value >> 8 & 255, value & 255]
}

fn png_chunk(out: list[int], name: str, payload: list[int]) -> void {
    var tagged: list[int] = []
    for character in name.chars() { tagged.push(ord(character)) }
    for byte in payload { tagged.push(byte) }
    for byte in be(payload.len()) { out.push(byte) }
    for byte in tagged { out.push(byte) }
    for byte in be(__prim__.crc32(bytes(tagged))) { out.push(byte) }
}

#: A PNG put together by hand, so every filter type turns up: row y uses
#: filter `filters[y % filters.len()]` over arbitrary bytes, which any filter
#: turns into some picture. The data goes in `pieces` IDAT chunks.
fn handmade_png(
    width: int,
    height: int,
    colour: int,
    filters: list[int],
    pieces: int,
    seed: int
) -> bytes {
    let channels = if colour == 0 { 1 } elif colour == 2 { 3 } elif colour == 4 { 2 } else { 4 }
    var raw: list[int] = []
    var state = seed
    for y in 0..height {
        raw.push(filters[y % filters.len()])
        for _index in 0..width * channels {
            state = (state * 1103515245 + 12345) % 2147483648
            raw.push(state >> 16 & 255)
        }
    }
    let packed = __prim__.deflate(bytes(raw), 6).to_list()
    var out: list[int] = [137, 80, 78, 71, 13, 10, 26, 10]
    var header = be(width)
    for byte in be(height) { header.push(byte) }
    for byte in [8, colour, 0, 0, 0] { header.push(byte) }
    png_chunk(out, "IHDR", header)
    let step = (packed.len() + pieces - 1) // pieces
    var at = 0
    while at < packed.len() {
        let end = min(at + step, packed.len())
        png_chunk(out, "IDAT", packed.slice(at, end))
        at = end
    }
    png_chunk(out, "IEND", [])
    return bytes(out)
}

fn same_png(data: bytes) -> void {
    var reference_error = ""
    var fast_error = ""
    var reference: Mat? = null
    var fast: Mat? = null
    try {
        reference = png.decode_with(data, false)
    } catch error {
        reference_error = f"{error}"
    }
    try {
        fast = png.decode_with(data, true)
    } catch error {
        fast_error = f"{error}"
    }
    assert_eq(fast_error, reference_error)
    if reference is not null and fast is not null {
        assert_eq(fast.rows, reference.rows)
        assert_eq(fast.cols, reference.cols)
        assert_eq(fast.channels(), reference.channels())
        assert_eq(fast.depth(), reference.depth())
        assert_true(fast.to_bytes() == reference.to_bytes())
    }
}
