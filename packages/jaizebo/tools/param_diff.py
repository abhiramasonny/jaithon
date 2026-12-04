"""Parameters that differ between two PX4 runs (their ULogs' initial parameter sets).

usage: uv run --with pyulog python param_diff.py <run-a> <run-b>
"""

import glob
import sys

from pyulog import ULog


def params(run):
    path = sorted(glob.glob(f"{run}/fs/log/*/*.ulg") + glob.glob(f"{run}/log/*/*.ulg"))[
        -1
    ]
    return ULog(path, []).initial_parameters


def main():
    a = params(sys.argv[1])
    b = params(sys.argv[2])
    for k in sorted(set(a) | set(b)):
        va = a.get(k)
        vb = b.get(k)
        if va != vb:
            print(f"{k:24} {va!s:>14} {vb!s:>14}")


if __name__ == "__main__":
    main()
