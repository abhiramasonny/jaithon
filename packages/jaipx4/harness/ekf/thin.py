# Thin an ekfref .out file into a test fixture: every Nth update (o) and IMU output (y) line with its index.
# Run: python3 thin.py in.out out.txt [update_stride] [imu_stride]
import sys

src, dst = sys.argv[1], sys.argv[2]
ostride = int(sys.argv[3]) if len(sys.argv) > 3 else 10
ystride = int(sys.argv[4]) if len(sys.argv) > 4 else 25
o = y = 0
with open(src) as fin, open(dst, "w") as fout:
    for line in fin:
        if line.startswith("O"):
            if o % ostride == 0:
                fout.write(f"o {o}{line[1:]}")
            o += 1
        elif line.startswith("Y"):
            if y % ystride == 0:
                fout.write(f"y {y}{line[1:]}")
            y += 1
