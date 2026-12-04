# Thin an ekfref .out file into a test fixture: every Nth update (o, with its range/flow line t) and IMU output (y) line
# with its index, plus every update whose control or fault status changed.
# Run: uv run --no-project python thin.py in.out out.txt [o_stride] [y_stride]
import sys

src, dst = sys.argv[1], sys.argv[2]
ostride = int(sys.argv[3]) if len(sys.argv) > 3 else 10
ystride = int(sys.argv[4]) if len(sys.argv) > 4 else 25
o = y = 0
status = None
kept = False
with open(src) as fin, open(dst, "w") as fout:
    for line in fin:
        if line.startswith("O"):
            now = line.split()[55:57]
            kept = o % ostride == 0 or now != status
            if kept:
                fout.write(f"o {o}{line[1:]}")
            status = now
            o += 1
        elif line.startswith("T"):
            if kept:
                fout.write(f"t {o - 1}{line[1:]}")
        elif line.startswith("Y"):
            if y % ystride == 0:
                fout.write(f"y {y}{line[1:]}")
            y += 1
