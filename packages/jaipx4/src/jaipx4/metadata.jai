#: PX4's component metadata for MAVLink (src/lib/component_information, streams/COMPONENT_METADATA.hpp): the SITL
#: build's general, parameter, events and actuator metadata copied into `<root>/etc/extras` for FTP download.
import std.io as io
import std.json as json
import std.os as os
from .paramstore import crc32part

#: Where COMPONENT_METADATA points and the CRC of the uncompressed general json.
pub class Metadata {
    pub var uri: str
    pub var crc: int

    pub fn init(self, uri: str, crc: int) {
        self.uri = uri
        self.crc = crc
    }
}

#: The PX4 SITL build directory (`$PX4_ROOT/build/px4_sitl_default`).
pub fn px4_build_dir() -> str {
    let root = os.env("PX4_ROOT") ?? f"{os.home_dir()}/Developer/forks/PX4-Autopilot"
    return f"{root}/build/px4_sitl_default"
}

fn _exists(path: str) -> bool { return __prim__.io_stat(path, true) is not null }

#: Copy the build's metadata into `<root>/etc/extras`; when a file is missing the general json is rewritten to list
#: only what is there. Null when the build has no general metadata (COMPONENT_METADATA is then unsupported).
pub fn install(root: str, build: str = "") -> Metadata? {
    let src = if build == "" { px4_build_dir() } else { build }
    let general = f"{src}/component_general.json"
    if not _exists(general) { return null }
    let extras = f"{root}/etc/extras"
    __prim__.io_mkdir(extras, true)
    let files: dict[int, str] = {
        1: f"{src}/parameters.json.xz",
        4: f"{src}/events/all_events.json.xz",
        5: f"{src}/actuators.json.xz",
    }
    var complete = _exists(f"{general}.xz")
    for t in files.keys() {
        let path = files[t]
        if _exists(path) {
            let name = path.split("/").last() ?? ""
            io.write_bytes(f"{extras}/{name}", io.read_bytes(path))
        } else {
            complete = false
        }
    }
    if complete {
        io.write_bytes(f"{extras}/component_general.json.xz", io.read_bytes(f"{general}.xz"))
        let text = io.read_bytes(general)
        return Metadata("mftp://etc/extras/component_general.json.xz", crc32part(text.to_list(), 0))
    }
    let doc: dict[str, any] = json.parse(io.read_file(general))
    let kept: list[any] = []
    for entry in doc["metadataTypes"] {
        let t: int = entry["type"]
        let path = files.get(t)
        if path is not null and _exists(path ?? "") { kept.push(entry) }
    }
    doc["metadataTypes"] = kept
    let text = json.stringify(doc)
    let plain = f"{extras}/component_general.json"
    io.write_file(plain, text)
    let crc = crc32part(text.to_bytes().to_list(), 0)
    if os.which("xz") is not null {
        let done = os.run(["xz", "-f", "-k", plain])
        if done.exit_code == 0 {
            return Metadata("mftp://etc/extras/component_general.json.xz", crc)
        }
    }
    return Metadata("mftp://etc/extras/component_general.json", crc)
}
