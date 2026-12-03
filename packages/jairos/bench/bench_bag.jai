#: MCAP write and read throughput for Twist and 640x480 Image streams under none, lz4 and zstd.
#: Run with `./jaithon run packages/jairos/bench/bench_bag.jai`.
from std.io import Path
from std.os import temp_dir
from std.time import monotonic_ns
from jairos.msg.geometry_msgs import Twist, Vector3
from jairos.msg.sensor_msgs import Image
from jairos.msg.std_msgs import Header
from jairos.msg.builtin_interfaces import Time
from jairos.bag import McapWriter, McapReader, available

fn _twist() -> bytes {
    return Twist(Vector3(1.0, 2.0, 3.0), Vector3(0.1, 0.2, 0.3)).to_cdr()
}

fn _image() -> bytes {
    var pixels: list[int] = []
    var seed = 12345
    for i in 0..921600 {
        seed = (seed * 1103515245 + 12345) % 2147483648
        pixels.push((i // 640 + i % 640 // 3 + (seed >> 16) % 24) % 256)
    }
    let data = __prim__.bytes_new(pixels)
    return Image(Header(Time(12, 34), "camera"), 480, 640, "rgb8", 0, 1920, data).to_cdr()
}

fn _seconds(ns: int) -> float { return ns / 1000000000.0 }

fn _row(
    label: str,
    compression: str,
    count: int,
    size: int,
    write_ns: int,
    read_ns: int,
    file: int
) -> void {
    let mb = count * size / 1000000.0
    let name = if compression == "" { "none" } else { compression }
    let w = f"{(mb / _seconds(write_ns)):.0f}".pad_left(6)
    let r = f"{(mb / _seconds(read_ns)):.0f}".pad_left(6)
    let wm = f"{(count / _seconds(write_ns)):.0f}".pad_left(8)
    let rm = f"{(count / _seconds(read_ns)):.0f}".pad_left(8)
    let ratio = f"{(count * size / file):.2f}".pad_left(5)
    print(
        f"{label.pad_right(7)} {name.pad_right(5)} {str(size).pad_left(7)} B x {str(count).pad_left(6)}   write {w} MB/s {wm} msg/s   read {r} MB/s {rm} msg/s   ratio {ratio}"
    )
}

fn _run(label: str, payload: bytes, count: int, compression: str, path: str) -> void {
    let start = monotonic_ns()
    let w = McapWriter(path, compression: compression)
    let channel = w.add_channel("/bench", 0)
    for i in 0..count { w.write(channel, 1000 + i * 1000, -1, payload, i) }
    w.close()
    let written = monotonic_ns()
    let r = McapReader(path)
    var seen = 0
    var bytes_read = 0
    for m in r.messages() {
        seen += 1
        bytes_read += m.data.len()
    }
    let finished = monotonic_ns()
    r.close()
    let file = Path(path).size()
    if seen != count or bytes_read != count * payload.len() {
        throw ValueError(f"{label} {compression}: read {seen} messages")
    }
    _row(label, compression, count, payload.len(), written - start, finished - written, file)
}

fn main() -> void {
    let dir = Path(temp_dir()).join("jairos-bench-bag")
    dir.mkdir(parents: true, exist_ok: true)
    let path = dir.join("bench.mcap").to_str()
    let twist = _twist()
    let image = _image()
    for compression in available() { _run("Twist", twist, 100000, compression, path) }
    for compression in available() { _run("Image", image, 100, compression, path) }
    dir.remove(recursive: true)
}
