#!/usr/bin/env python3
# Times a command in CPU cycles rather than wall clock, so A/B comparisons hold on a busy machine.

import argparse
import os
import re
import statistics
import subprocess
import sys

FIELDS = {
    "cycles": re.compile(r"^\s*(\d+)\s+cycles elapsed", re.M),
    "instr": re.compile(r"^\s*(\d+)\s+instructions retired", re.M),
    "peak": re.compile(r"^\s*(\d+)\s+peak memory footprint", re.M),
}
REAL = re.compile(r"^\s*([\d.]+) real", re.M)


def run_once(cmd, env):
    full = dict(os.environ)
    full.update(env)
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, env=full,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       text=True)
    err = p.stderr
    out = {}
    for k, rx in FIELDS.items():
        m = rx.search(err)
        out[k] = int(m.group(1)) if m else None
    m = REAL.search(err)
    out["real"] = float(m.group(1)) if m else None
    out["rc"] = p.returncode
    if out["cycles"] is None:
        sys.stderr.write(err[-2000:])
        raise SystemExit("cycles.py: /usr/bin/time -l printed no cycle count")
    return out


def summarise(rows, label):
    cyc = [r["cycles"] for r in rows]
    ins = [r["instr"] for r in rows]
    peak = [r["peak"] for r in rows if r["peak"]]
    rc = sorted({r["rc"] for r in rows})
    if rc != [0]:
        print(f"WARNING {label}: exit status {rc} -- a failing command measures"
              " nothing (a shell that did not split the command into words?)")
    med = statistics.median(cyc)
    spread = (max(cyc) - min(cyc)) / med * 100 if med else 0.0
    print(f"{label:>10}: cycles median {med/1e6:10.2f}M  min {min(cyc)/1e6:10.2f}M"
          f"  spread {spread:5.2f}%  instr {statistics.median(ins)/1e6:10.2f}M"
          f"  peak {max(peak)/1e6 if peak else 0:7.1f}MB  rc {rc}")
    return med, min(cyc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=5, help="samples per side")
    ap.add_argument("--warm", type=int, default=1, help="discarded runs first")
    ap.add_argument("--ab", nargs=2, metavar=("A", "B"),
                    help="two binaries; replaces the command's first word")
    ap.add_argument("--env", nargs=2, metavar=("A", "B"),
                    help="two KEY=VAL settings for one binary")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        ap.error("no command after --")

    if not a.ab and not a.env:
        for _ in range(a.warm):
            run_once(cmd, {})
        rows = [run_once(cmd, {}) for _ in range(a.n)]
        summarise(rows, "run")
        return

    def side(which):
        if a.ab:
            return [a.ab[which]] + cmd[1:], {}
        k, _, v = a.env[which].partition("=")
        return cmd, {k: v}

    A, B, A2 = [], [], []
    if a.ab:
        for rows, which in ((A, 0), (B, 1), (A2, 0)):
            run_once(*side(which))
            rows.extend(run_once(*side(which)) for _ in range(a.n))
    else:
        run_once(*side(0))
        run_once(*side(1))
        for i in range(a.n):
            A.append(run_once(*side(0)))
            B.append(run_once(*side(1)))
            A2.append(run_once(*side(0)))
    ma, na = summarise(A, "A")
    mb, nb = summarise(B, "B")
    ma2, na2 = summarise(A2, "A again")
    floor = abs(ma2 - ma) / ma * 100
    eff = (mb - ma) / ma * 100
    print(f"B vs A: {eff:+.2f}% cycles (A vs A floor {floor:.2f}%)"
          f"  speedup {ma / mb:.3f}x")
    fa = min(na, na2)
    print(f"by min: speedup {fa / nb:.3f}x  (A mins {na/1e6:.2f}M / {na2/1e6:.2f}M,"
          f" B min {nb/1e6:.2f}M)")


if __name__ == "__main__":
    main()
