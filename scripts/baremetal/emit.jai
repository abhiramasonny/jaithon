#: Driver for `scripts/baremetal/build.sh`: `jaithon run emit.jai <program.jai> <out.c>` writes the firmware C.
from jaithon.tier.baremetal import firmware_c
from std.io import write_file
from std.os import argv, exit

fn main() -> void {
    let args = argv()
    if args.len() != 3 {
        print("usage: emit.jai <program.jai> <out.c>")
        exit(2)
    }
    try {
        write_file(args[2], firmware_c(args[1]))
    } catch e: ValueError {
        print(f"{e}")
        exit(1)
    }
}
