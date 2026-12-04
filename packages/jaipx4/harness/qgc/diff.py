# Diffs two qgc_role.py transcripts (PX4 against JaiPX4) field by field, printing only what differs.
# Run: uv run python diff.py OUT/qgc_px4.json OUT/qgc_jaipx4.json
import json
import sys

SKIP = {"wall_s", "params", "statustext", "modes", "acks"}


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if not path and k in SKIP:
                continue
            walk(a.get(k), b.get(k), f"{path}.{k}" if path else k, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", out)
    elif a != b:
        out.append(f"{path}: px4={json.dumps(a)} jaipx4={json.dumps(b)}")


def main():
    a = json.load(open(sys.argv[1]))
    b = json.load(open(sys.argv[2]))
    out = []
    walk(a, b, "", out)
    print("\n".join(out) if out else "identical")


main()
