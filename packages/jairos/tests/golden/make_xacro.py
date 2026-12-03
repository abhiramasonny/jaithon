"""Writes tests/golden/xacro.json: the output of ROS 2 Jazzy's `xacro` for the fixtures under tests/golden/xacro and some real files.

    cd ~/Developer/envs/ros2 && .pixi/envs/default/bin/python -I /path/to/make_xacro.py

Paths in the output are replaced by @DIR@ (the fixture directory) and @PKG@ (the test package `share` directory).
"""

import json
import os
import pathlib
import subprocess
import tempfile

here = pathlib.Path(__file__).resolve().parent
fixtures = here / "xacro"
prefix = fixtures / "prefix"
share = "~/Developer/envs/ros2/.pixi/envs/default/share"
xacro_bin = pathlib.Path(".pixi/envs/default/bin/xacro")

FILES = [
    ("features", str(fixtures / "features.xacro"), []),
    ("scopes_left", str(fixtures / "scopes.xacro"), []),
    (
        "scopes_right",
        str(fixtures / "scopes.xacro"),
        ["side:=right", "robot_name:=named"],
    ),
    ("rrbot", os.path.expanduser(f"{share}/ros_gz_sim_demos/models/rrbot.xacro"), []),
    (
        "test_desc",
        os.path.expanduser(f"{share}/robot_state_publisher/urdf/test-desc.urdf.xacro"),
        [],
    ),
    (
        "features_args",
        str(fixtures / "features.xacro"),
        ["prefix:=p_", "wheel_radius:=0.5"],
    ),
    ("arm_default", str(fixtures / "arm.xacro"), []),
    ("arm_five", str(fixtures / "arm.xacro"), ["links:=5"]),
]

SNIPPETS = {
    "empty_robot": '<robot name="r"/>',
    "unknown_macro": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:nothing/></robot>',
    "undefined_property": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><link name="${nope}"/></robot>',
    "missing_param": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:macro name="m" params="a"><l/></xacro:macro><xacro:m/></robot>',
    "extra_param": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:macro name="m" params="a"><l/></xacro:macro><xacro:m a="1" b="2"/></robot>',
    "missing_block": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:macro name="m" params="*b"><l/></xacro:macro><xacro:m/></robot>',
    "bad_conditional": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:if value="maybe"><l/></xacro:if></robot>',
    "undefined_arg": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><l v="$(arg nope)"/></robot>',
    "missing_include": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:include filename="nonexistent.xacro"/></robot>',
    "optional_include": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:include filename="nonexistent.xacro" optional="true"/><l/></robot>',
    "unknown_block": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:insert_block name="ghost"/></robot>',
    "division_by_zero": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><l v="${1/0}"/></robot>',
    "bad_syntax": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><l v="${1 +}"/></robot>',
    "circular": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:property name="a" value="${b}"/><xacro:property name="b" value="${a}"/><l v="${a}"/></robot>',
    "unterminated": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><l v="${1 + 2"/></robot>',
    "xml_error": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><l></robot>',
    "text_content": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:property name="m" value="2.5"/><mass>${m * 2}</mass><note>value ${m} kg</note></robot>',
    "nested_quotes": "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><l v=\"${'a' + '}'}\"/></robot>",
    "property_in_attribute_name_value": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><xacro:property name="n" value="x"/><l a_${n}="1"/></robot>',
    "list_repr": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><l v="${[1, 2.5, \'s\']}" w="${list(range(3))}" x="${sorted([3, 1])}"/></robot>',
    "string_methods": "<robot xmlns:xacro=\"http://www.ros.org/wiki/xacro\"><l v=\"${'Ab'.upper()}${'Ab'.lower()}\" w=\"${'a,b'.split(',')}\"/></robot>",
    "dollar_literals": '<robot xmlns:xacro="http://www.ros.org/wiki/xacro"><l v="cost $5 and $ alone $" w="$${x}"/></robot>',
}


def normalize(text):
    return text.replace(str(share_real(prefix)), "@PKG@").replace(
        str(fixtures), "@DIR@"
    )


def share_real(p):
    return p / "share" / "testpkg"


def run(path, args):
    env = dict(os.environ, AMENT_PREFIX_PATH=str(prefix))
    proc = subprocess.run(
        [str(xacro_bin), path, *args], capture_output=True, text=True, env=env
    )
    return proc


def entry(name, path, args):
    proc = run(path, args)
    if proc.returncode != 0:
        return {
            "name": name,
            "args": args,
            "ok": False,
            "error": proc.stderr.strip().splitlines()[0] if proc.stderr else "",
        }
    return {"name": name, "args": args, "ok": True, "output": normalize(proc.stdout)}


def main():
    out = {"files": [], "snippets": []}
    for name, path, args in FILES:
        if not pathlib.Path(path).exists():
            continue
        e = entry(name, path, args)
        e["path"] = path.replace(str(fixtures), "@DIR@").replace(
            os.path.expanduser("~"), "~"
        )
        out["files"].append(e)
    for name, text in SNIPPETS.items():
        with tempfile.NamedTemporaryFile(
            "w", suffix=".xacro", delete=False, dir=str(fixtures)
        ) as f:
            f.write(text)
            path = f.name
        e = entry(name, path, [])
        os.unlink(path)
        e["xml"] = text
        out["snippets"].append(e)
    (here / "xacro.json").write_text(json.dumps(out, separators=(",", ":")))
    print(
        sum(1 for f in out["files"] if f["ok"]),
        "files ok;",
        sum(1 for s in out["snippets"] if s["ok"]),
        "snippets ok of",
        len(out["snippets"]),
    )


main()
