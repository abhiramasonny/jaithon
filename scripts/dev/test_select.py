#!/usr/bin/env python3
# Measures what every check in run_tests.sh covers, picks a small set by greedy set cover, and deletes the rest.
# Subcommands: build, measure, select, apply, report, count. See test_keep.txt for the last selection.
import argparse
import concurrent.futures
import heapq
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
COV_ROOT = ROOT / "build-cov"
COV_BIN = ROOT / "jaithon-cov"
REL_BIN = ROOT / "jaithon"
DATA = pathlib.Path(os.environ.get("TEST_SELECT_DATA", COV_ROOT / "select"))
KEEP = ROOT / "scripts/dev/test_keep.txt"
FORCE = ROOT / "scripts/dev/test_force.txt"

UNIT_DIRS = [
    "tests/lang",
    "tests/stdlib",
    "tests/checker",
    "packages/jaicv/tests",
    "packages/jaiplot/tests",
    "packages/jaitensor/tests",
    "packages/jainum/tests",
    "packages/jaiframe/tests",
    "packages/jailearn/tests",
    "packages/jaisci/tests",
    "packages/jaitoml/tests",
    "packages/jaiyaml/tests",
    "packages/jairos/tests",
]
VMSH = [
    "field_kind_disasm",
    "sidecar",
    "cache_corrupt",
    "osr_replace",
    "late_compile",
    "warm_edges",
    "hoist_rare_site",
    "shrink_wrap",
]
CUNITS = [
    "verify_chunk",
    "chunk_cfg",
    "crc32_equiv",
    "chunk_caches",
    "fmt_memo",
    "linetable_ltv1",
    "jit_arena",
    "jit_arm64",
    "field_natives",
    "invoke_result_kind",
]
FUZZ_CONFIGS = [
    "JAITHON_NO_JIT=1",
    "",
    "JAITHON_JIT_TICK_EDGES=64",
    "JAITHON_JIT_DEOPT_STRESS=1",
    "JAITHON_JIT_THRESHOLD=1",
    "JAITHON_JIT_SPLIT_STRESS=1",
]
VARIANTS = [
    "plain",
    "gc-stress",
    "deopt-stress",
    "jit-first-call",
    "cold-compile",
    "O0",
    "O1",
    "O3",
]
TEST_FN = re.compile(r"^(?:pub )?fn (test_\w+)\(\s*\)", re.M)
JAI_WEIGHT = int(os.environ.get("TEST_SELECT_JAI_WEIGHT", "5"))


def rel(p):
    return pathlib.Path(p).relative_to(ROOT).as_posix()


def header(src, key):
    m = re.search(
        r"^#: *" + re.escape(key) + r": *(\S.*)$", src.read_text(errors="replace"), re.M
    )
    return m.group(1).strip() if m else None


def golden_variants(src):
    out = ["plain", "gc-stress", "deopt-stress", "jit-first-call"]
    if (header(src, "jit-cold-compile") or "").startswith("yes"):
        out.append("cold-compile")
    return out + ["O0", "O1", "O3"]


def golden_cmd(binary, src, variant):
    env = {}
    args = [str(binary), "run"]
    if variant == "gc-stress":
        args.append(
            "--gc-stress=" + (header(src, "gc-stress-every") or "20").split()[0]
        )
    elif variant == "deopt-stress":
        env["JAITHON_JIT_DEOPT_STRESS"] = "1"
    elif variant == "jit-first-call":
        env["JAITHON_JIT_THRESHOLD"] = "1"
    elif variant == "cold-compile":
        args.append("--no-cache")
        env["JAITHON_JIT_THRESHOLD"] = "1"
    elif variant in ("O0", "O1", "O3"):
        args.append("-" + variant)
    return [(env, args + [str(src)], None)]


def enumerate_units():
    units = []
    for d in UNIT_DIRS:
        for f in sorted((ROOT / d).glob("test_*.jai")):
            for name in TEST_FN.findall(f.read_text(errors="replace")):
                units.append(
                    {
                        "id": f"unit:{rel(f)}::{name}",
                        "kind": "unit",
                        "path": rel(f),
                        "name": name,
                        "cost": 1,
                    }
                )
    for f in sorted((ROOT / "tests/golden").glob("*.jai")):
        if not f.with_suffix(".expected").exists():
            continue
        for v in golden_variants(f):
            units.append(
                {
                    "id": f"golden:{f.stem}::{v}",
                    "kind": "golden",
                    "path": rel(f),
                    "name": v,
                    "cost": 1,
                }
            )
    for f in sorted((ROOT / "tests/fuzz/found").glob("*.jai")):
        units.append(
            {"id": f"fuzz:{f.stem}", "kind": "fuzz", "path": rel(f), "cost": 1}
        )
    for f in sorted((ROOT / "tests/errors").glob("*.jai")):
        units.append(
            {"id": f"errors:{f.stem}", "kind": "errors", "path": rel(f), "cost": 1}
        )
    for f in sorted((ROOT / "tests/repl").glob("*.repl")):
        if f.with_suffix(".expected").exists():
            units.append(
                {"id": f"repl:{f.stem}", "kind": "repl", "path": rel(f), "cost": 1}
            )
    for s in VMSH:
        units.append(
            {
                "id": f"vmsh:{s}",
                "kind": "vmsh",
                "path": f"tests/vm/{s}.sh",
                "cost": None,
            }
        )
    for b in CUNITS:
        units.append(
            {
                "id": f"cunit:{b}",
                "kind": "cunit",
                "path": f"tests/vm/{b}.c",
                "cost": None if b == "verify_chunk" else 0,
            }
        )
    for m in sorted((ROOT / "packages").glob("*/jaithon.package.json")):
        units.append(
            {
                "id": f"import:{m.parent.name}",
                "kind": "import",
                "path": rel(m.parent),
                "cost": 1,
            }
        )
    return units


def commands(unit, binary, cunit_dir):
    kind, path = unit["kind"], ROOT / unit["path"]
    if kind == "unit":
        return [
            ({}, [str(binary), "test", str(path), "--filter=:" + unit["name"]], None)
        ]
    if kind == "golden":
        return golden_cmd(binary, path, unit["name"])
    if kind == "fuzz":
        return [
            (
                dict(c.split("=", 1) for c in [cfg] if c),
                [str(binary), "run", str(path)],
                None,
            )
            for cfg in FUZZ_CONFIGS
        ]
    if kind == "errors":
        return [({}, [str(binary), "check", str(path)], None)]
    if kind == "repl":
        line = path.read_text().splitlines()[0] if path.read_text() else ""
        extra = line[len("# args:") :].split() if line.startswith("# args:") else []
        return [
            (
                {"__cwd": str(ROOT / "tests/repl")},
                [str(binary), "repl"] + extra,
                str(path),
            )
        ]
    if kind == "vmsh":
        return [({"JAITHON": str(binary)}, [str(path)], None)]
    if kind == "cunit":
        return [({}, [str(cunit_dir / unit["id"].split(":", 1)[1])], None)]
    if kind == "import":
        probe = DATA / "probes" / f"probe_{unit['id'].split(':', 1)[1]}.jai"
        probe.parent.mkdir(parents=True, exist_ok=True)
        probe.write_text(
            f"import {unit['id'].split(':', 1)[1]}\nfn main() -> int {{ return 0 }}\n"
        )
        return [({}, [str(binary), str(probe)], None)]
    raise ValueError(kind)


def run_cmds(cmds, extra_env, timeout=900):
    outs = []
    for env, args, stdin in cmds:
        e = dict(os.environ, JAITHON_PATH=str(ROOT / "lib"), **extra_env)
        cwd = env.pop("__cwd", None) if "__cwd" in env else None
        e.update(env)
        try:
            p = subprocess.run(
                args,
                cwd=cwd or ROOT,
                env=e,
                stdin=open(stdin) if stdin else None,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
            outs.append((p.returncode, p.stdout, p.stderr))
        except subprocess.TimeoutExpired:
            outs.append((124, "", "timeout"))
    return outs


def safe(uid):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", uid)


def lcov_lines(profdata, objects):
    args = [
        "xcrun",
        "llvm-cov",
        "export",
        "-format=lcov",
        "-skip-expansions",
        "-skip-functions",
        f"-instr-profile={profdata}",
        str(objects[0]),
    ]
    for o in objects[1:]:
        args += ["-object", str(o)]
    out = subprocess.run(args, capture_output=True, text=True).stdout
    lines, cur = set(), None
    for ln in out.splitlines():
        if ln.startswith("SF:"):
            p = ln[3:]
            cur = os.path.relpath(p, ROOT) if p.startswith(str(ROOT)) else None
            if cur and not cur.startswith("src/"):
                cur = None
        elif cur and ln.startswith("DA:"):
            n, c = ln[3:].split(",")[:2]
            if int(c) > 0:
                lines.add(f"{cur}:{n}")
    return lines


ATTRIB = re.compile(r"^attrib (\S+)\s+(\d+)\s")


def measure_one(unit, cunit_dir):
    out = DATA / "units" / (safe(unit["id"]) + ".json")
    if out.exists():
        return unit["id"], "cached"
    work = pathlib.Path(tempfile.mkdtemp(dir=DATA / "tmp"))
    try:
        cmds = commands(unit, COV_BIN, cunit_dir)
        res = run_cmds(cmds, {"LLVM_PROFILE_FILE": str(work / "%p-%m.profraw")})
        raws = list(work.glob("*.profraw"))
        lines = set()
        if raws:
            prof = work / "merged.profdata"
            subprocess.run(
                ["xcrun", "llvm-profdata", "merge", "-sparse", "-o", str(prof)]
                + [str(r) for r in raws],
                capture_output=True,
            )
            obj = (
                cunit_dir / unit["id"].split(":", 1)[1]
                if unit["kind"] == "cunit"
                else COV_BIN
            )
            lines = lcov_lines(prof, [obj])
        fns = set()
        oks = None
        if unit["kind"] in ("unit", "golden", "fuzz", "errors", "repl", "import"):
            acmds = commands(unit, REL_BIN, cunit_dir)
            for env, args, stdin in acmds:
                args.insert(1, "--stats")
            for rc, so, se in run_cmds(acmds, {"JAI_JIT_ATTRIB": "1"}):
                for ln in se.splitlines():
                    m = ATTRIB.match(ln)
                    if m and int(m.group(2)) > 0:
                        fns.add(m.group(1))
        if unit["kind"] == "vmsh":
            oks = sum(
                1
                for _, so, se in res
                for ln in (so + se).splitlines()
                if ln.startswith("ok ")
            )
        if unit["kind"] == "cunit" and unit["id"] == "cunit:verify_chunk":
            oks = sum(
                1
                for _, so, se in res
                for ln in re.sub(r"\x1b\[[0-9;]*m", "", so + se).splitlines()
                if ln.startswith("  ok   ")
            )
        rec = {
            "id": unit["id"],
            "rc": [r[0] for r in res],
            "lines": sorted(lines),
            "fns": sorted(fns),
            "oks": oks,
        }
        out.write_text(json.dumps(rec))
        return unit["id"], f"{len(lines)} lines {len(fns)} fns rc={rec['rc']}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def cmd_units(_):
    units = enumerate_units()
    by = {}
    for u in units:
        by[u["kind"]] = by.get(u["kind"], 0) + 1
    print(json.dumps(by, indent=1))


def cmd_measure(a):
    if not COV_BIN.exists():
        sys.exit("build jaithon-cov first: see `scripts/dev/test_select.py build`")
    (DATA / "units").mkdir(parents=True, exist_ok=True)
    (DATA / "tmp").mkdir(parents=True, exist_ok=True)
    cunit_dir = COV_ROOT / "debug"
    units = [u for u in enumerate_units() if not a.only or a.only in u["id"]]
    units = [u for u in units if not (DATA / "units" / (safe(u["id"]) + ".json")).exists()]
    if a.batch:
        units = units[: a.batch]
    print(f"measuring {len(units)} units", flush=True)
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        for uid, msg in pool.map(lambda u: measure_one(u, cunit_dir), units):
            done += 1
            if msg != "cached":
                print(f"[{done}/{len(units)}] {uid}: {msg}", flush=True)


def cmd_build(a):
    flags = "-O1 -fprofile-instr-generate -fcoverage-mapping"
    base = [
        "make",
        "-j16",
        "--no-print-directory",
        "BUILD_ROOT=build-cov",
        "TARGET=jaithon-cov",
        "NATIVE_SPLIT=0",
        "BUILD_TYPE=debug",
        f"EXTRA_CFLAGS={flags}",
        "EXTRA_LDFLAGS=-fprofile-instr-generate",
    ]
    subprocess.run(base + ["jaithon-cov"], cwd=ROOT, check=True)
    plan = subprocess.run(base + ["-n", "-B"] + [f"build-cov/debug/{b}" for b in CUNITS],
                          cwd=ROOT, capture_output=True, text=True).stdout
    links = [ln for ln in plan.replace("\\\n", " ").splitlines() if " tests/vm/" in ln and " -o " in ln]
    for ln in links:
        subprocess.run(ln + f" {flags} -Wl,-undefined,dynamic_lookup", shell=True, cwd=ROOT, check=True)


def load_records(data=None):
    recs = {}
    for f in ((data or DATA) / "units").glob("*.json"):
        r = json.loads(f.read_text())
        recs[r["id"]] = r
    return recs


def jai_universe():
    entries = {}
    bases = [ROOT / "lib"] + sorted((ROOT / "packages").glob("*/src"))
    for base in bases:
        for f in base.rglob("*.jai"):
            if "__jaicache__" in f.parts:
                continue
            parts = list(f.relative_to(base).with_suffix("").parts)
            if parts[-1] == "mod":
                parts = parts[:-1]
            area = "lib" if base.name == "lib" else base.parent.name
            text = f.read_text(errors="replace")
            for m in re.finditer(r"^\s*(?:pub )?fn ([A-Za-z_]\w*)", text, re.M):
                entry = f"{area}:{'.'.join(parts)}.{m.group(1)}"
                for k in range(len(parts)):
                    alias = ".".join(parts[k:] + [m.group(1)])
                    entries.setdefault(alias, set()).add(entry)
    return entries


def resolve_fns(labels, entries):
    out = set()
    for label in labels:
        out |= entries.get(label, set())
    return out


def universe_lines():
    work = pathlib.Path(tempfile.mkdtemp(dir=DATA / "tmp"))
    try:
        env = dict(os.environ, LLVM_PROFILE_FILE=str(work / "u.profraw"))
        subprocess.run([str(COV_BIN), "--version"], env=env, capture_output=True)
        prof = work / "u.profdata"
        subprocess.run(
            [
                "xcrun",
                "llvm-profdata",
                "merge",
                "-sparse",
                "-o",
                str(prof),
                str(work / "u.profraw"),
            ],
            capture_output=True,
        )
        out = subprocess.run(
            [
                "xcrun",
                "llvm-cov",
                "export",
                "-format=lcov",
                "-skip-expansions",
                "-skip-functions",
                f"-instr-profile={prof}",
                str(COV_BIN),
            ],
            capture_output=True,
            text=True,
        ).stdout
    finally:
        shutil.rmtree(work, ignore_errors=True)
    total, cur = set(), None
    for ln in out.splitlines():
        if ln.startswith("SF:"):
            p = ln[3:]
            cur = os.path.relpath(p, ROOT) if p.startswith(str(ROOT)) else None
            if cur and not cur.startswith("src/"):
                cur = None
        elif cur and ln.startswith("DA:"):
            total.add(f"{cur}:{ln[3:].split(',')[0]}")
    return total


def eligible(unit, rec):
    if rec is None:
        return False
    if unit["kind"] in ("errors", "vmsh", "repl"):
        return 124 not in rec["rc"]
    return all(rc == 0 for rc in rec["rc"])


CHECKS = {"vmsh:field_kind_disasm": 10, "vmsh:sidecar": 8, "vmsh:cache_corrupt": 6, "vmsh:osr_replace": 3,
          "vmsh:late_compile": 3, "vmsh:warm_edges": 2, "vmsh:hoist_rare_site": 3, "vmsh:shrink_wrap": 8,
          "cunit:verify_chunk": 18}


def costs(units, recs):
    for u in units:
        if u["cost"] is None:
            u["cost"] = max(CHECKS.get(u["id"], 1), (recs.get(u["id"]) or {}).get("oks") or 1)
    return units


def forced(units, negate=False):
    lines = [ln.strip() for ln in FORCE.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    pats = [ln[1:] for ln in lines if ln.startswith("!")] if negate else [ln for ln in lines if not ln.startswith("!")]
    return [u["id"] for u in units if any(re.fullmatch(p, u["id"]) for p in pats)]


def deps(unit, units):
    want = FIXTURES.get(unit["id"])
    if not want:
        return []
    return [u["id"] for u in units if u["path"] == want][:1]


FIXTURES = {
    "vmsh:cache_corrupt": "tests/golden/cache_short_file.jai",
    "vmsh:field_kind_disasm": "tests/golden/field_kind.jai",
    "vmsh:shrink_wrap": "tests/lang/test_jit_early_return.jai",
}
GATED = ("jaicv", "jaitensor")


def export_targets():
    out = {}
    for pkg in GATED:
        src = ROOT / "packages" / pkg / "src" / pkg
        exported = (src / "mod.jai").read_text()
        names = set()
        for p in src.rglob("*.jai"):
            where = p.relative_to(src).as_posix()
            if (
                "__jaicache__" in p.parts
                or p.name == "mod.jai"
                or where == "highgui/window.jai"
            ):
                continue
            for n in re.findall(r"^pub fn ([a-z_][a-z_0-9]*)", p.read_text(), re.M):
                if re.search(r"\b" + re.escape(n) + r"\b", exported):
                    names.add(n)
        out[pkg] = names
    return out


def test_spans(path):
    raw = path.read_bytes()
    tree = json.loads(subprocess.run([str(REL_BIN), "ast", "--json", str(path)], capture_output=True,
                                     check=True, env=dict(os.environ, JAITHON_PATH=str(ROOT / "lib"))).stdout)
    spans = {}
    for node in tree["stmts"]:
        name = node.get("name") or ""
        if node["kind"] != "AST_FN_DECL" or not name.startswith("test_") or node["params"]:
            continue
        first = raw.count(b"\n", 0, node["span"]["start"])
        last = raw.count(b"\n", 0, node["span"]["end"])
        spans[name] = (first, last)
    return spans


def split_tests(path):
    lines = path.read_text().split("\n")
    spans = test_spans(path)
    owner = {}
    for name, (first, last) in spans.items():
        for k in range(first, last + 1):
            owner[k] = name
    bodies, rest = {}, []
    for k, ln in enumerate(lines):
        if k in owner:
            bodies.setdefault(owner[k], []).append(ln)
        else:
            rest.append(ln)
    return {n: "\n".join(b) for n, b in bodies.items()}, "\n".join(rest)


def export_calls(units):
    targets = export_targets()
    calls, rest = {}, {}
    for pkg, names in targets.items():
        pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names))) + r")\s*\(")
        for f in sorted((ROOT / "packages" / pkg / "tests").glob("*.jai")):
            bodies, other = split_tests(f)
            rest[rel(f)] = {f"{pkg}:{n}" for n in pat.findall(other)}
            for name, body in bodies.items():
                calls[f"unit:{rel(f)}::{name}"] = {
                    f"{pkg}:{n}" for n in pat.findall(body)
                }
    need = {f"{pkg}:{n}" for pkg, names in targets.items() for n in names}
    return need, calls, rest


def exports_reached(chosen, byid, calls, rest):
    got = set()
    for uid in chosen:
        got |= calls.get(uid, set())
        got |= rest.get(byid[uid]["path"], set()) if uid in byid else set()
    return got


def group_of(u):
    p = u["path"]
    if p.startswith("packages/"):
        return p.split("/")[1]
    if u["kind"] == "unit":
        return "/".join(p.split("/")[:2])
    return u["kind"]


def cmd_select(a):
    recs = load_records()
    units = costs(enumerate_units(), recs)
    byid = {u["id"]: u for u in units}
    unmeasured = [u["id"] for u in units if u["id"] not in recs]
    if unmeasured:
        print(
            f"warning: {len(unmeasured)} units unmeasured, e.g. {unmeasured[:3]}",
            file=sys.stderr,
        )
    broken = [
        u["id"] for u in units if u["id"] in recs and not eligible(u, recs[u["id"]])
    ]
    if broken:
        print(
            f"note: {len(broken)} units failed under the cov binary and are not candidates: {broken[:8]}",
            file=sys.stderr,
        )
    entries = jai_universe()
    index = {}

    def bit(key):
        return 1 << index.setdefault(key, len(index))

    masks = {}
    for u in units:
        r = recs.get(u["id"])
        if not eligible(u, r):
            continue
        m = 0
        for line in r["lines"]:
            m |= bit(line)
        for e in resolve_fns(r["fns"], entries):
            for k in range(JAI_WEIGHT):
                m |= bit(f"{e}#{k}")
        masks[u["id"]] = m

    for uid in forced(units, negate=True):
        masks.pop(uid, None)
    chosen, why = [], {}
    covered, spent = 0, 0

    def take(uid, reason):
        nonlocal covered, spent
        for dep in [uid] + deps(byid[uid], units):
            if dep in chosen:
                continue
            chosen.append(dep)
            why[dep] = reason if dep == uid else f"fixture of {uid}"
            covered |= masks.get(dep, 0)
            spent += byid[dep]["cost"]

    def bundle_cost(uid):
        return sum(
            byid[d]["cost"] for d in [uid] + deps(byid[uid], units) if d not in chosen
        )

    for uid in forced(units):
        take(uid, "forced")

    need, calls, rest = export_calls(units)
    reached = exports_reached(chosen, byid, calls, rest)
    while need - reached:

        def export_gain(uid):
            extra = calls.get(uid, set())
            if not any(byid[c]["path"] == byid[uid]["path"] for c in chosen):
                extra = extra | rest.get(byid[uid]["path"], set())
            return len(extra & (need - reached)), (
                masks.get(uid, 0) & ~covered
            ).bit_count()

        pool = [uid for uid in calls if uid in recs and uid not in chosen]
        best = max(pool, key=export_gain, default=None)
        if best is None or export_gain(best)[0] == 0:
            print(
                f"warning: exports with no measured caller: {sorted(need - reached)}",
                file=sys.stderr,
            )
            break
        take(best, f"exports gate +{export_gain(best)[0]}")
        reached = exports_reached(chosen, byid, calls, rest)

    groups = {}
    for u in units:
        if u["id"] in masks and byid[u["id"]]["cost"] > 0:
            groups.setdefault(group_of(u), []).append(u["id"])
    for g, ids in sorted(groups.items()):
        if any(i in chosen for i in ids):
            continue
        best = max(
            ids, key=lambda i: (masks[i] & ~covered).bit_count() / bundle_cost(i)
        )
        take(best, f"smoke for {g}")

    def value(uid):
        gain = masks[uid]
        for d in deps(byid[uid], units):
            gain |= masks.get(d, 0)
        return (gain & ~covered).bit_count() / bundle_cost(uid)

    heap = [(-value(uid), uid) for uid in masks if uid not in chosen and byid[uid]["cost"] > 0]
    heapq.heapify(heap)
    while heap:
        _, best = heapq.heappop(heap)
        if best in chosen:
            continue
        fresh = value(best)
        if heap and fresh < -heap[0][0]:
            heapq.heappush(heap, (-fresh, best))
            continue
        if fresh < a.min_gain:
            break
        if spent + bundle_cost(best) > a.budget:
            continue
        take(best, f"greedy +{(masks[best] & ~covered).bit_count()}")

    universe = universe_lines()
    summary = [
        coverage_report("all tests", [u["id"] for u in units], recs, universe, entries),
        coverage_report("kept", chosen, recs, universe, entries),
    ]
    out = [
        "# Checks kept by scripts/dev/test_select.py select (greedy set cover over C lines and Jaithon functions).",
        f"# budget {a.budget}, run_tests.sh cost {spent}, jai function weight {JAI_WEIGHT}",
    ]
    out += [f"# {json.dumps(s)}" for s in summary]
    out += [f"{uid}\t{why[uid]}" for uid in sorted(chosen)]
    KEEP.write_text("\n".join(out) + "\n")
    for s in summary:
        print(json.dumps(s))
    by = {}
    for uid in chosen:
        by[group_of(byid[uid])] = by.get(group_of(byid[uid]), 0) + byid[uid]["cost"]
    print(json.dumps(by, sort_keys=True))
    print(f"kept {len(chosen)} units costing {spent}")


def coverage_report(label, chosen, recs, universe, entries):
    lines, fns = set(), set()
    for uid in chosen:
        r = recs.get(uid)
        if r:
            lines.update(r["lines"])
            fns |= resolve_fns(r["fns"], entries)
    out = {"label": label}
    for area in ["src/", "src/vm/jit/", "src/vm/", "src/runtime/"]:
        tot = sum(1 for l in universe if l.startswith(area))
        hit = sum(1 for l in lines if l.startswith(area) and l in universe)
        out[area] = f"{hit}/{tot} {100.0 * hit / max(tot, 1):.1f}%"
    every = set().union(*entries.values())
    for area in ["lib", "packages"]:
        tot = {e for e in every if (e.startswith("lib:") == (area == "lib"))}
        hit = fns & tot
        out[area + " fns"] = (
            f"{len(hit)}/{len(tot)} {100.0 * len(hit) / max(len(tot), 1):.1f}%"
        )
    return out


def cmd_report(a):
    data = pathlib.Path(a.data) if a.data else DATA
    recs = load_records(data)
    (DATA / "tmp").mkdir(parents=True, exist_ok=True)
    units = enumerate_units()
    ids = [u["id"] for u in units if u["id"] in recs]
    print(
        json.dumps(
            coverage_report(
                f"{len(ids)} measured units in {data}",
                ids,
                recs,
                universe_lines(),
                jai_universe(),
            )
        )
    )


def kept_ids():
    return {
        ln.split("\t")[0]
        for ln in KEEP.read_text().splitlines()
        if ln and not ln.startswith("#")
    }


def delete_fns(path, names):
    lines = path.read_text().split("\n")
    spans = test_spans(path)
    gone = set(names)
    while True:
        drop = set()
        for name in gone:
            first, last = spans[name]
            while first > 0 and lines[first - 1].startswith(("#:", "@")):
                first -= 1
            drop.update(range(first, last + 1))
        rest = "\n".join(ln for k, ln in enumerate(lines) if k not in drop)
        called = {n for n in gone if re.search(r"\b" + n + r"\s*\(", rest)}
        if not called:
            break
        gone -= called
    text = re.sub(r"\n{3,}", "\n\n", rest).rstrip("\n") + "\n"
    for name in sorted(set(names) - gone):
        text = re.sub(r"\b" + name + r"\b", "_" + name, text)
    path.write_text(text)
    return sorted(set(names) - gone)


def cmd_apply(a):
    keep = kept_ids()
    recs = load_records()
    units = enumerate_units()
    unknown = [u["id"] for u in units if u["id"] not in keep and u["id"] not in recs]
    if unknown and not a.drop_unmeasured:
        print(
            f"keeping {len(unknown)} unmeasured units (run measure and select to score them): {unknown[:5]}"
        )
        keep |= set(unknown)
    byfile = {}
    for u in units:
        byfile.setdefault(u["path"], []).append(u)
    trimmed = []
    for path, us in sorted(byfile.items()):
        kind, f = us[0]["kind"], ROOT / path
        if kind == "unit":
            gone = {u["name"] for u in us if u["id"] not in keep}
            if len(gone) == len(us):
                f.unlink()
            elif gone:
                helpers = delete_fns(f, gone)
                trimmed.append(path)
                if helpers:
                    print(f"{path}: kept {len(helpers)} unselected tests that a kept test calls, renamed _test_*")
        elif kind == "golden":
            kept = [u["name"] for u in us if u["id"] in keep]
            if not kept:
                f.unlink()
                f.with_suffix(".expected").unlink()
            else:
                src = (
                    re.sub(r"\n#: *variants:.*\n?", "\n", f.read_text()).rstrip("\n")
                    + "\n"
                )
                if kept != [u["name"] for u in us]:
                    src += f"#: variants: {' '.join(kept)}\n"
                f.write_text(src)
        elif kind in ("errors", "fuzz") and us[0]["id"] not in keep:
            f.unlink()
        elif kind == "repl" and us[0]["id"] not in keep:
            for suffix in (".repl", ".expected", ".expected-err", ".expected-exit"):
                if f.with_suffix(suffix).exists():
                    f.with_suffix(suffix).unlink()
        elif kind == "vmsh" and us[0]["id"] not in keep:
            f.unlink()
    print(f"kept {len(keep)} units; trimmed {len(trimmed)} files: {' '.join(trimmed)}")


def cmd_count(_):
    recs = load_records()
    units = costs(enumerate_units(), recs)
    keep = kept_ids()
    print(
        sum(u["cost"] for u in units if u["id"] in keep),
        "of",
        sum(u["cost"] for u in units),
    )


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("units")
    m = sub.add_parser("measure")
    m.add_argument("--jobs", type=int, default=4)
    m.add_argument("--only", default="")
    m.add_argument("--batch", type=int, default=0)
    s = sub.add_parser("select")
    s.add_argument("--budget", type=int, default=220)
    s.add_argument("--min-gain", type=float, default=1.0)
    ap_apply = sub.add_parser("apply")
    ap_apply.add_argument("--drop-unmeasured", action="store_true")
    sub.add_parser("count")
    r = sub.add_parser("report")
    r.add_argument("--data", default="")
    a = ap.parse_args()
    {
        "build": cmd_build,
        "units": cmd_units,
        "measure": cmd_measure,
        "select": cmd_select,
        "apply": cmd_apply,
        "count": cmd_count,
        "report": cmd_report,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
