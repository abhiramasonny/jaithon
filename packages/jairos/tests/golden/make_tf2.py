"""Writes tests/golden/tf2.json: scenarios replayed through ROS 2 Jazzy's tf2_py BufferCore, with its results and messages.

cd ~/Developer/envs/ros2 && .pixi/envs/default/bin/python -I /path/to/make_tf2.py
"""

import json
import math
import pathlib
import random

import rclpy.time
import tf2_py as tf2
from builtin_interfaces.msg import Duration, Time
from geometry_msgs.msg import TransformStamped

here = pathlib.Path(__file__).resolve().parent
SEC = 10**9


def encode(v):
    if isinstance(v, float) and math.isnan(v):
        return "nan"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return v


def decode(v):
    return float(v) if isinstance(v, str) else v


def stamp_msg(t_ns):
    return Time(sec=t_ns // SEC, nanosec=t_ns % SEC)


def make_msg(op):
    m = TransformStamped()
    m.header.frame_id = op["parent"]
    m.header.stamp = stamp_msg(op["t"])
    m.child_frame_id = op["child"]
    m.transform.translation.x, m.transform.translation.y, m.transform.translation.z = [
        decode(v) for v in op["p"]
    ]
    q = op["q"]
    (
        m.transform.rotation.x,
        m.transform.rotation.y,
        m.transform.rotation.z,
        m.transform.rotation.w,
    ) = q
    return m


def T(ns):
    return rclpy.time.Time(nanoseconds=ns)


def pack(msg):
    t = msg.transform
    return {
        "t": msg.header.stamp.sec * SEC + msg.header.stamp.nanosec,
        "p": [encode(v) for v in (t.translation.x, t.translation.y, t.translation.z)],
        "q": [
            encode(v) for v in (t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w)
        ],
    }


def attempt(fn):
    try:
        return fn()
    except Exception as e:
        return {"err": type(e).__name__, "msg": str(e)}


def run_query(buf, q):
    kind = q["kind"]
    if kind == "lookup":
        return attempt(
            lambda: pack(buf.lookup_transform_core(q["target"], q["source"], T(q["t"])))
        )
    if kind == "adv":
        return attempt(
            lambda: pack(
                buf.lookup_transform_full_core(
                    q["target"], T(q["tt"]), q["source"], T(q["st"]), q["fixed"]
                )
            )
        )
    if kind == "can":
        ok, reason = buf.can_transform_core(q["target"], q["source"], T(q["t"]))
        return {"ok": bool(ok), "reason": reason or ""}
    if kind == "can_adv":
        ok, reason = buf.can_transform_full_core(
            q["target"], T(q["tt"]), q["source"], T(q["st"]), q["fixed"]
        )
        return {"ok": bool(ok), "reason": reason or ""}
    if kind == "yaml":
        return {"text": buf.all_frames_as_yaml()}
    if kind == "string":
        return {"text": buf.all_frames_as_string()}
    if kind == "latest":
        return attempt(
            lambda: {
                "t": buf.get_latest_common_time(q["target"], q["source"]).nanoseconds
            }
        )
    raise ValueError(kind)


def run_scenario(name, cache_s, ops, queries):
    buf = tf2.BufferCore(Duration(sec=cache_s))
    for op in ops:
        if op["op"] == "clear":
            buf.clear()
        elif op.get("static"):
            buf.set_transform_static(make_msg(op), op.get("auth", "me"))
        else:
            buf.set_transform(make_msg(op), op.get("auth", "me"))
    return {
        "name": name,
        "cache_s": cache_s,
        "ops": ops,
        "queries": [{"q": q, "expect": run_query(buf, q)} for q in queries],
    }


def tf(
    parent, child, t, p=(0.0, 0.0, 0.0), q=(0.0, 0.0, 0.0, 1.0), static=False, auth="me"
):
    return {
        "op": "set",
        "parent": parent,
        "child": child,
        "t": t,
        "p": [encode(v) for v in p],
        "q": list(q),
        "static": static,
        "auth": auth,
    }


def lookup(target, source, t):
    return {"kind": "lookup", "target": target, "source": source, "t": t}


def adv(target, tt, source, st, fixed):
    return {
        "kind": "adv",
        "target": target,
        "tt": tt,
        "source": source,
        "st": st,
        "fixed": fixed,
    }


def can(target, source, t):
    return {"kind": "can", "target": target, "source": source, "t": t}


def rand_quat(rng):
    v = [rng.gauss(0, 1) for _ in range(4)]
    n = math.sqrt(sum(c * c for c in v))
    return [c / n for c in v]


def fixed_scenarios():
    s = math.sqrt(0.5)
    out = []
    ops = [
        tf("a", "b", 1 * SEC, (1, 0, 0)),
        tf("a", "b", 2 * SEC, (3, 0, 0)),
        tf("a", "c", 3 * SEC // 2, (0, 1, 0)),
        tf("q", "r", 1 * SEC, (1, 0, 0)),
    ]
    queries = [
        lookup("a", "b", 3 * SEC // 2),
        lookup("a", "b", SEC // 2),
        lookup("a", "b", 5 * SEC // 2),
        lookup("a", "z", SEC),
        lookup("z", "a", SEC),
        lookup("z", "y", SEC),
        lookup("a", "r", 0),
        lookup("b", "c", 0),
        lookup("b", "c", 3 * SEC // 2),
        lookup("b", "c", 2 * SEC),
        lookup("a", "a", 0),
        lookup("a", "a", 5 * SEC),
        lookup("z", "z", 5 * SEC),
        lookup("", "a", 0),
        lookup("/a", "b", SEC),
        lookup("a", "", SEC),
        can("b", "c", 2 * SEC),
        can("a", "z", 0),
        can("a", "r", 0),
        can("", "a", 0),
        can("a", "a", 0),
        can("b", "c", 3 * SEC // 2),
        adv("a", SEC, "b", 2 * SEC, "a"),
        adv("b", SEC, "b", 2 * SEC, "a"),
        adv("a", SEC, "b", SEC, "zz"),
        adv("a", 0, "c", 0, "a"),
        {
            "kind": "can_adv",
            "target": "a",
            "tt": SEC,
            "source": "b",
            "st": 2 * SEC,
            "fixed": "a",
        },
        {
            "kind": "can_adv",
            "target": "a",
            "tt": SEC,
            "source": "b",
            "st": SEC,
            "fixed": "zz",
        },
        {"kind": "yaml"},
        {"kind": "string"},
        {"kind": "latest", "target": "a", "source": "b"},
        {"kind": "latest", "target": "b", "source": "c"},
        {"kind": "latest", "target": "a", "source": "r"},
        {"kind": "latest", "target": "a", "source": "zz"},
        {"kind": "latest", "target": "zz", "source": "a"},
        {"kind": "latest", "target": "zz", "source": "yy"},
        {"kind": "latest", "target": "", "source": "a"},
        {"kind": "latest", "target": "a", "source": ""},
        {"kind": "latest", "target": "/a", "source": "b"},
        {"kind": "latest", "target": "a", "source": "a"},
        can("/a", "b", 0),
        can("a", "/b", 0),
        can("a", "", 0),
        can("zz", "a", 0),
        lookup("a", "/b", 0),
    ]
    out.append(run_scenario("basic", 10, ops, queries))

    ops = [
        tf("a", "b", SEC, (1, 0, 0)),
        tf("b", "c", 3 * SEC, (1, 0, 0)),
    ]
    queries = [
        lookup("a", "c", 0),
        lookup("a", "c", SEC),
        lookup("a", "c", 3 * SEC),
        {"kind": "latest", "target": "a", "source": "c"},
        lookup("c", "a", 0),
        adv("a", SEC, "c", 3 * SEC, "b"),
        {"kind": "yaml"},
    ]
    out.append(run_scenario("unaligned_chain", 10, ops, queries))

    ops = [
        tf("a", "b", 1 * SEC, (1, 0, 0)),
        tf("b", "c", 1 * SEC, (0, 1, 0), (0, 0, s, s)),
        tf("a", "st", 0, (5, 0, 0), (s, 0, 0, s), static=True, auth="static_me"),
        tf("st", "st2", 0, (0, 0, 2), static=True, auth="static_me"),
        tf("a", "b", 3 * SEC, (2, 0, 0)),
        tf("b", "c", 3 * SEC, (0, 2, 0), (0, 0, 1, 0)),
    ]
    queries = [
        lookup("c", "st2", 0),
        lookup("c", "st2", 2 * SEC),
        lookup("st2", "c", 2 * SEC),
        lookup("st2", "c", 10 * SEC),
        lookup("st", "a", 12345),
        lookup("st2", "a", 0),
        lookup("a", "st2", 77 * SEC),
        adv("c", SEC, "st2", 3 * SEC, "a"),
        adv("st2", SEC, "c", 3 * SEC, "a"),
        {"kind": "yaml"},
        {"kind": "string"},
        {"kind": "latest", "target": "c", "source": "st2"},
    ]
    out.append(run_scenario("static_and_dynamic", 10, ops, queries))

    ops = [
        tf("a", "root", 1),
        tf("a", "a", 1),
        tf("a", "n1", 1, (float("nan"), 0, 0)),
        tf("a", "n2", 1, (float("inf"), 0, 0)),
        tf("a", "", 1),
        tf("", "n3", 1),
        tf("a", "n4", 1, q=(0, 0, 0, 0)),
        tf("a", "n5", 1, q=(0, 0, 0, 2)),
        tf("a", "n6", 1, q=(0, 0, 0, 1.001)),
        tf("a", "n7", 1, q=(0.1, 0.2, 0.3, 0.4)),
        tf("a", "/n8", 1),
        tf("/a", "n9", 1),
    ]
    queries = [
        lookup("a", name, 1)
        for name in ["root", "a", "n1", "n2", "n3", "n4", "n5", "n6", "n7", "n8", "n9"]
    ]
    queries += [lookup("n9", "n8", 1), {"kind": "yaml"}]
    out.append(run_scenario("insert_validation", 10, ops, queries))

    ops = [
        tf("a", "b", 20 * SEC, (1, 0, 0)),
        tf("a", "b", 5 * SEC, (2, 0, 0)),
        tf("a", "b", 12 * SEC, (3, 0, 0)),
        tf("a", "b", 30 * SEC + 1, (4, 0, 0)),
        tf("a", "b", 30 * SEC + 1, (5, 0, 0), auth="dup"),
        tf("a", "b", 31 * SEC, (6, 0, 0)),
        tf("c", "b", 33 * SEC, (1, 0, 0)),
        tf("a", "b", 32 * SEC, (7, 0, 0)),
    ]
    queries = [
        lookup("a", "b", t)
        for t in [
            5 * SEC,
            12 * SEC,
            20 * SEC,
            25 * SEC,
            30 * SEC + 1,
            31 * SEC,
            32 * SEC,
            33 * SEC,
            0,
        ]
    ]
    queries += [
        lookup("c", "b", 0),
        lookup("c", "b", 33 * SEC),
        lookup("c", "b", 32 * SEC + 5),
        lookup("c", "b", 32 * SEC - 5),
        {"kind": "yaml"},
    ]
    out.append(run_scenario("pruning_duplicates_reparent", 10, ops, queries))

    for cache_s in (2, 10):
        ops = [tf("a", "b", t * SEC, (float(t), 0, 0)) for t in (1, 2, 5, 9, 12, 20)]
        queries = [lookup("a", "b", t * SEC) for t in (1, 2, 5, 9, 12, 20)] + [
            {"kind": "yaml"}
        ]
        out.append(run_scenario(f"cache_{cache_s}s", cache_s, ops, queries))

    ops = [
        tf("a", "b", 2 * SEC, (1, 0, 0)),
        tf("a", "b", 4 * SEC, (3, 0, 0), (0, 0, 1, 0)),
        tf("a", "d", 2 * SEC),
        tf("a", "d", 4 * SEC, q=(0, 0, s, s)),
        tf("a", "e", 2 * SEC, q=(0, 0, s, s)),
        tf("a", "e", 4 * SEC, q=(0, 0, -s, -s)),
    ]
    tiny = 5e-3
    ops += [
        tf("a", "f", 2 * SEC),
        tf("a", "f", 4 * SEC, q=(0, 0, math.sin(tiny / 2), math.cos(tiny / 2))),
    ]
    tiny2 = 2e-3
    ops += [
        tf("a", "g", 2 * SEC),
        tf("a", "g", 4 * SEC, q=(0, 0, math.sin(tiny2 / 2), math.cos(tiny2 / 2))),
    ]
    queries = [
        lookup("a", n, t * SEC // 4) for n in "bdefg" for t in (8, 10, 12, 14, 16)
    ]
    out.append(run_scenario("slerp", 10, ops, queries))
    return out


def random_scenario(seed, frames, cache_s):
    rng = random.Random(seed)
    names = [f"f{i}" for i in range(frames)]
    parent = {names[i]: names[rng.randrange(i)] for i in range(1, frames)}
    ops = []
    statics = {n for n in names[1:] if rng.random() < 0.2}
    times = sorted({rng.randrange(1, 9 * SEC) for _ in range(6)})
    for n in names[1:]:
        if n in statics:
            ops.append(
                tf(
                    parent[n],
                    n,
                    0,
                    [rng.uniform(-2, 2) for _ in range(3)],
                    rand_quat(rng),
                    static=True,
                )
            )
        else:
            for t in times:
                if rng.random() < 0.85:
                    ops.append(
                        tf(
                            parent[n],
                            n,
                            t + rng.randrange(0, 1000),
                            [rng.uniform(-2, 2) for _ in range(3)],
                            rand_quat(rng),
                        )
                    )
    rng.shuffle(ops)
    lo, hi = times[0], times[-1]
    queries = []
    for _ in range(80):
        a, b = rng.sample(names, 2)
        t = rng.choice(
            [
                0,
                rng.randrange(lo, hi),
                rng.randrange(lo, hi),
                lo - 7,
                hi + 7,
                rng.randrange(0, 11 * SEC),
            ]
        )
        queries.append(lookup(a, b, t))
    for _ in range(25):
        a, b, f = rng.sample(names, 3)
        queries.append(adv(a, rng.randrange(lo, hi), b, rng.randrange(lo, hi), f))
    for _ in range(15):
        a, b = rng.sample(names, 2)
        queries.append(can(a, b, rng.choice([0, rng.randrange(lo, hi)])))
    for _ in range(10):
        a, b = rng.sample(names, 2)
        queries.append({"kind": "latest", "target": a, "source": b})
    queries.append({"kind": "yaml"})
    queries.append({"kind": "string"})
    return run_scenario(f"random_{frames}_{seed}", cache_s, ops, queries)


def main():
    scenarios = fixed_scenarios()
    for seed in range(1, 6):
        scenarios.append(random_scenario(seed, 30, 10))
    scenarios.append(random_scenario(11, 8, 10))
    (here / "tf2.json").write_text(
        json.dumps({"scenarios": scenarios}, separators=(",", ":"), allow_nan=False)
    )


main()
