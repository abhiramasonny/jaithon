#: Host handle for the flight core of `jaipx4.flight`: every buffer configured from the x500 parameters,
#: the MAVLink HIL link fed a chunk at a time, and the buffers as source text for a firmware build.
from std.linalg import zeros32
from std.math import is_nan, is_inf
from .params import x500
from .loops import InnerLoop, OuterLoop
from .estimator import Estimator
from .gnss_checks import gnss_checks_state
import .flight as flight
import .hil as hil

#: Buffer names in `flight.on_byte` argument order, with their element types.
pub let BUFFERS: list[tuple[str, str]] = [
    ("f", "float"),
    ("d", "float"),
    ("n", "int"),
    ("b", "bool"),
    ("gf", "float"),
    ("gd", "float"),
    ("gn", "int"),
    ("gb", "bool"),
    ("gy", "f32"),
    ("rc", "f32"),
    ("ca", "f32"),
    ("iv", "int"),
    ("bv", "bool"),
    ("io", "f32"),
    ("pc", "f32"),
    ("ac", "f32"),
    ("ob", "bool"),
    ("oo", "f32"),
    ("fs", "float"),
    ("fi", "int"),
    ("s", "float"),
    ("si", "int"),
    ("g", "float"),
    ("gi", "int"),
    ("pk", "int"),
    ("tx", "int"),
]

#: The JaiPX4 flight core (EKF2, GNSS checks, outer and inner loops, scenario sequencer) on a HIL link.
pub class FlightCore {
    pub var bufs: dict[str, any]
    var rx: list[int]

    pub fn init(self, gyro_rate_hz: float = 250.0) {
        let p = x500()
        let e = Estimator()
        let (gf, gd, gn, gb) = gnss_checks_state()
        let il = InnerLoop(p, gyro_rate_hz)
        let ol = OuterLoop(p)
        self.bufs = {
            "f": e.f,
            "d": e.d,
            "n": e.n,
            "b": e.b,
            "gf": gf,
            "gd": gd,
            "gn": gn,
            "gb": gb,
            "gy": il.gy,
            "rc": il.rc,
            "ca": il.ca,
            "iv": il.iv,
            "bv": il.bv,
            "io": il.io,
            "pc": ol.pc,
            "ac": ol.ac,
            "ob": ol.ob,
            "oo": ol.oo,
            "fs": [0.0] * flight.FS_SIZE,
            "fi": [0] * flight.FI_SIZE,
            "s": [0.0] * hil.S_SIZE,
            "si": [0] * 2,
            "g": [0.0] * hil.G_SIZE,
            "gi": [0] * 2,
            "pk": [0] * hil.PK_SIZE,
            "tx": [0] * hil.TX_SIZE,
        }
        self.rx = [0] * 4096
    }

    #: Feed received bytes; returns the last actuator reply frame they produced (empty when none).
    pub fn feed(self, data: bytes) -> bytes {
        var out = bytes([])
        var at = 0
        while at < data.len() {
            let count = min(data.len() - at, self.rx.len())
            for k in 0..count { self.rx[k] = data[at + k] }
            let m = self.bufs
            let r = flight.on_bytes(
                m["f"],
                m["d"],
                m["n"],
                m["b"],
                m["gf"],
                m["gd"],
                m["gn"],
                m["gb"],
                m["gy"],
                m["rc"],
                m["ca"],
                m["iv"],
                m["bv"],
                m["io"],
                m["pc"],
                m["ac"],
                m["ob"],
                m["oo"],
                m["fs"],
                m["fi"],
                m["s"],
                m["si"],
                m["g"],
                m["gi"],
                m["pk"],
                m["tx"],
                self.rx,
                count
            )
            if r > 0 {
                let tx: list[int] = m["tx"]
                out = bytes([tx[k] for k in 0..r])
            }
            at += count
        }
        return out
    }

    #: Float state slot `k` (`flight.FS_*`).
    pub fn state(self, k: int) -> float {
        let fs: list[float] = self.bufs["fs"]
        return fs[k]
    }

    #: Int state slot `k` (`flight.FI_*`).
    pub fn istate(self, k: int) -> int {
        let fi: list[int] = self.bufs["fi"]
        return fi[k]
    }
}

fn _float_text(x: float) -> str {
    if is_nan(x) { return "NAN" }
    if is_inf(x) { return if x > 0.0 { "INF" } else { "-INF" } }
    var t = f"{x}"
    if not (t.contains(".") or t.contains("e") or t.contains("E")) { t += ".0" }
    return t
}

#: `let` declarations of every buffer's current contents, for the body of a firmware `main`.
pub fn buffer_source(core: FlightCore, indent: str) -> str {
    var lines: list[str] = []
    for (name, kind) in BUFFERS {
        let v: list[any] = core.bufs[name]
        let ty = if kind == "f32" { "list[f32]" } else { f"list[{kind}]" }
        var nonzero = false
        for x in v {
            if kind == "bool" {
                if x { nonzero = true }
            } elif x != 0 or kind != "int" and _float_text(x) != "0.0" {
                nonzero = true
            }
        }
        if not nonzero {
            let zero = if kind == "int" { "0" } elif kind == "bool" { "false" } else { "0.0" }
            lines.push(f"{indent}var {name}: {ty} = [{zero}] * {v.len()}")
            continue
        }
        var items: list[str] = []
        for x in v {
            if kind == "int" {
                items.push(f"{x}")
            } elif kind == "bool" {
                items.push(if x { "true" } else { "false" })
            } else {
                items.push(_float_text(x))
            }
        }
        lines.push(f"{indent}var {name}: {ty} = [{', '.join(items)}]")
    }
    return "\n".join(lines)
}
