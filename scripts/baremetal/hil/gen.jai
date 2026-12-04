#: `jaithon run gen.jai <out.jai>`: write the HIL firmware source, firmware.jai.in with the flight core's
#: buffers baked in exactly as the host configures them (x500 parameters, EKF2 defaults, WMM tables).
from std.io import read_file, write_file
from std.os import argv, exit
from jaipx4.fc import FlightCore, buffer_source

fn main() -> void {
    let args = argv()
    if args.len() != 2 {
        print("usage: gen.jai <out.jai>")
        exit(2)
    }
    var dir = args[0]
    while dir.len() > 0 and not dir.ends_with("/") { dir = dir[:dir.len() - 1] }
    let template = read_file(dir + "firmware.jai.in")
    write_file(args[1], template.replace("@BUFFERS@", buffer_source(FlightCore(), "    ")))
}
