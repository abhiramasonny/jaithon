#: Encode and decode throughput of the generated CDR and native encodings.
#:
#:     ./jaithon run packages/jairos/bench/bench_wire.jai
from jairos.msg.geometry_msgs import Twist, Vector3
from jairos.msg.sensor_msgs import Imu, Image, PointCloud2, PointField
from jairos.msg.std_msgs import Header
from jairos.msg.builtin_interfaces import Time
from std.time import monotonic_ns

let _BUDGET_NS = 400000000

fn _header() -> Header { return Header(Time(12, 34), "base_link") }

fn _twist() -> Twist { return Twist(Vector3(1.0, 2.0, 3.0), Vector3(0.1, 0.2, 0.3)) }

fn _imu() -> Imu {
    let imu = Imu()
    imu.header = _header()
    imu.linear_acceleration = Vector3(0.0, 0.0, 9.81)
    return imu
}

fn _image() -> Image {
    let data = __prim__.bytes_new([7] * 921600)
    return Image(_header(), 480, 640, "rgb8", 0, 1920, data)
}

fn _cloud() -> PointCloud2 {
    let fields = [
        PointField("x", 0, 7, 1),
        PointField("y", 4, 7, 1),
        PointField("z", 8, 7, 1),
        PointField("intensity", 12, 7, 1),
    ]
    let data = __prim__.bytes_new([3] * 1600000)
    return PointCloud2(_header(), 1, 100000, fields, false, 16, 1600000, data, true)
}

fn _rate(run: fn() -> any) -> float {
    run()
    var count = 0
    let start = monotonic_ns()
    var elapsed = 0
    while elapsed < _BUDGET_NS {
        run()
        count += 1
        elapsed = monotonic_ns() - start
    }
    return elapsed / count
}

fn _row(name: str, size: int, encode_ns: float, decode_ns: float) -> void {
    let enc_mb = size / encode_ns * 1000.0
    let dec_mb = size / decode_ns * 1000.0
    print(
        f"{name.pad_right(22)} {str(size).pad_left(8)} B  encode {(encode_ns / 1000.0).to_str().slice(0, 7).pad_left(9)} us {(enc_mb).to_str().slice(0, 8).pad_left(10)} MB/s   decode {(decode_ns / 1000.0).to_str().slice(0, 7).pad_left(9)} us {(dec_mb).to_str().slice(0, 8).pad_left(10)} MB/s"
    )
}

fn _bench(name: str, message: any, cls: any) -> void {
    let cdr = message.to_cdr()
    let native = message.to_native()
    _row(name + " cdr", cdr.len(), _rate(|| message.to_cdr()), _rate(|| cls.from_cdr(cdr)))
    _row(
        name + " native",
        native.len(),
        _rate(|| message.to_native()),
        _rate(|| cls.from_native(native))
    )
}

fn main() {
    _bench("Twist", _twist(), Twist)
    _bench("Imu", _imu(), Imu)
    _bench("Image 640x480 rgb8", _image(), Image)
    _bench("PointCloud2 100k", _cloud(), PointCloud2)
}
