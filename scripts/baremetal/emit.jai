#: Driver for `scripts/baremetal/build.sh`: `jaithon run emit.jai <program.jai> <out.c>` writes the firmware C;
#: `jaithon run emit.jai --deps <program.jai>` lists the source files it is built from, one per line.
from jaithon.tier.baremetal import firmware_c, firmware_deps
from std.io import write_file
from std.os import argv, exit

fn main() -> void {
    let args = argv()
    if args.len() == 3 and args[1] == "--deps" {
        try {
            for p in firmware_deps(args[2]) { print(p) }
        } catch e: ValueError {
            print(f"{e}")
            exit(1)
        }
        return
    }
    if args.len() != 3 {
        print("usage: emit.jai <program.jai> <out.c> | emit.jai --deps <program.jai>")
        exit(2)
    }
    try {
        write_file(args[2], firmware_c(args[1]))
    } catch e: ValueError {
        print(f"{e}")
        exit(1)
    }
}
