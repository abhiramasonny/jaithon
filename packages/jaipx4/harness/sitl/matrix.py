# Gate table: for each scenario, PX4 seed 1 vs seed 2 (PX4's own spread) and PX4 vs JaiPX4 for every seed pair, each
# metric checked against the fixed tolerance and against the larger of that tolerance and PX4's own spread.
# Run: uv run --with pyulog --with numpy python matrix.py DIR   (DIR holds px4_<s>_<seed> and jaipx4_<s>_<seed>)
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def compare(ref, run):
    out = subprocess.run(
        [sys.executable, "-I", f"{HERE}/compare.py", ref, run],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)[run]


def main():
    d = sys.argv[1]
    report = {}
    ok = True
    for s in ["mission", "steps", "wind"]:
        px = [f"{d}/px4_{s}_{k}" for k in (1, 2)]
        jp = [f"{d}/jaipx4_{s}_{k}" for k in (1, 2)]
        spread = {c["name"]: c["value"] for c in compare(px[0], px[1])["checks"]}
        rows = {}
        for a in px:
            for b in jp:
                r = compare(a, b)
                for c in r["checks"]:
                    rows.setdefault(c["name"], []).append(c["value"])
                    tol = c["tol"]
        table = []
        for name, values in rows.items():
            tol = next(
                c["tol"] for c in compare(px[0], jp[0])["checks"] if c["name"] == name
            )
            worst = max(values)
            bound = max(tol, spread.get(name, 0.0))
            passed = worst <= bound
            ok = ok and passed
            table.append(
                {
                    "metric": name,
                    "px4_vs_px4": spread.get(name),
                    "jaipx4_vs_px4_worst": round(worst, 4),
                    "jaipx4_vs_px4_mean": round(sum(values) / len(values), 4),
                    "fixed_tol": tol,
                    "within_fixed": worst <= tol,
                    "within_bound": passed,
                }
            )
        report[s] = table
        print(f"== {s}")
        print(
            f"{'metric':38s} {'px4/px4':>9s} {'jai/px4 mean':>13s} {'worst':>8s} {'tol':>6s} fixed bound"
        )
        for t in table:
            print(
                f"{t['metric']:38s} {t['px4_vs_px4']!s:>9.9s} {t['jaipx4_vs_px4_mean']:13.4f} {t['jaipx4_vs_px4_worst']:8.4f} {t['fixed_tol']:6.2f} {'ok' if t['within_fixed'] else 'OVER':5s} {'ok' if t['within_bound'] else 'OVER'}"
            )
    with open(f"{d}/matrix.json", "w") as f:
        json.dump(report, f, indent=1)
    print("ALL WITHIN BOUND" if ok else "SOME OVER BOUND")


main()
