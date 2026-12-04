"""Writes tests/golden/demos/<scenario>.json: what the real ROS 2 Jazzy demos print, per process and
stream, for each scenario in scenarios.json. test_demos.jai runs the same scenarios on jaiROS.

    cd ~/Developer/envs/ros2 && pixi run python -I /path/to/make_demo_golden.py [scenario ...]
"""

import json
import os
import pathlib
import pty
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

here = pathlib.Path(__file__).resolve().parent
spec = json.loads((here / "scenarios.json").read_text())
prefix = pathlib.Path(sys.prefix)
ros2 = shutil.which("ros2")
POLL = 0.05
START = [0.0]


def environment(domain, extra):
    env = dict(
        os.environ,
        ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
        ROS_DOMAIN_ID=str(domain),
        FASTDDS_BUILTIN_TRANSPORTS="UDPv4",
        PYTHONUNBUFFERED="1",
        RCUTILS_COLORIZED_OUTPUT="0",
        RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
    )
    env.pop("ROS_LOCALHOST_ONLY", None)
    env.pop("RCUTILS_LOGGING_USE_STDOUT", None)
    env.pop("RCUTILS_CONSOLE_OUTPUT_FORMAT", None)
    env.update(extra)
    return env


def command(proc):
    if "ros" in proc:
        words = [w.replace("{prefix}", str(prefix)) for w in proc["ros"]]
        if words[0].endswith(".py"):
            return [sys.executable, str(here / words[0])] + words[1:]
        return words
    if "run" in proc:
        pkg, exe = proc["run"][:2]
        return [str(prefix / "lib" / pkg / exe)] + proc["run"][2:]
    if "launch" in proc:
        return [ros2, "launch"] + proc["launch"]
    return [ros2] + proc["cli"]


def normalize(text):
    for pattern, repl in spec["normalize"]:
        text = re.sub(pattern, repl, text)
    return text


def number_addresses(found):
    seen = {}

    def name(m):
        seen.setdefault(m.group(0), f"<ADDR{len(seen) + 1}>")
        return seen[m.group(0)]

    return [re.sub(spec["addresses"], name, l) for l in found]


def lines(path):
    if not path.exists():
        return []
    found = [normalize(l) for l in path.read_text(errors="replace").splitlines()]
    return number_addresses(found)


class Proc:
    def __init__(self, conf, workdir, env):
        self.conf = conf
        self.id = conf["id"]
        self.out = workdir / f"{self.id}.out"
        self.err = workdir / f"{self.id}.err"
        self.env = env
        self.popen = None
        self.code = None
        self.stopped = False

    def start(self, procs):
        keys = self.conf.get("keys")
        if keys is not None:
            os.write(procs[keys["proc"]].master, keys["text"].encode())
            self.out.write_text("")
            self.err.write_text("")
            self.popen = subprocess.Popen(["true"])
            self.popen.wait()
            return
        stdin = subprocess.DEVNULL
        if self.conf.get("tty"):
            self.master, stdin = pty.openpty()
        with open(self.out, "w") as o, open(self.err, "w") as e:
            self.popen = subprocess.Popen(
                command(self.conf),
                env=self.env,
                stdin=stdin,
                cwd=self.out.parent,
                stdout=o,
                stderr=e,
                start_new_session=True,
            )

    def running(self):
        if self.popen is None:
            return False
        if self.code is None:
            self.code = self.popen.poll()
        return self.code is None

    def stream(self, name):
        return lines(self.out if name == "stdout" else self.err)

    def stop(self, grace=5.0):
        if not self.running():
            return
        self.stopped = True
        try:
            os.kill(self.popen.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            self.popen.wait(grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.popen.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.popen.wait()


def met(cond, procs):
    if "elapsed" in cond:
        return time.time() - START[0] >= cond["elapsed"]
    p = procs[cond["proc"]]
    if cond.get("exit"):
        return p.popen is not None and not p.running()
    if p.popen is None:
        return False
    found = [
        l
        for l in p.stream(cond.get("stream", "stderr"))
        if re.search(cond.get("pattern", ""), l)
    ]
    return len(found) >= cond.get("count", 1)


def run(scenario, domain):
    workdir = pathlib.Path(tempfile.mkdtemp(prefix=f"demo_{scenario['name']}_"))
    env = environment(domain, scenario.get("env", {}))
    procs = {c["id"]: Proc(c, workdir, env) for c in scenario["procs"]}
    order = list(procs.values())
    START[0] = time.time()
    deadline = time.time() + scenario.get("timeout", 60)
    started_at = {}
    try:
        while True:
            if time.time() > deadline:
                raise SystemExit(f"{scenario['name']}: timed out")
            for p in order:
                if p.popen is not None:
                    continue
                after = p.conf.get("after", [])
                if not all(met(c, procs) for c in after):
                    break
                if time.time() - last_change(started_at) < p.conf.get("delay", 0):
                    break
                p.start(procs)
                started_at[p.id] = time.time()
            if all(met(c, procs) for c in scenario["until"]):
                break
            time.sleep(POLL)
        time.sleep(scenario.get("settle", 0))
    finally:
        for p in reversed(order):
            p.stop()
        subprocess.run([ros2, "daemon", "stop"], env=env, capture_output=True)
    result = {}
    for p in order:
        take = p.conf.get("take", {})
        entry = {}
        for name in ("stdout", "stderr"):
            got = p.stream(name)
            if name in take:
                n = take[name]
                if len(got) < n:
                    raise SystemExit(
                        f"{scenario['name']}: {p.id} {name} has {len(got)} < {n} lines"
                    )
                got = got[:n]
            entry[name] = got
        entry["exit"] = None if p.stopped or p.conf.get("compare_exit") is False else p.code
        result[p.id] = entry
    shutil.rmtree(workdir, ignore_errors=True)
    return result


def last_change(started_at):
    return max(started_at.values()) if started_at else 0


def main():
    wanted = set(sys.argv[1:])
    for i, scenario in enumerate(spec["scenarios"]):
        if wanted and scenario["name"] not in wanted:
            continue
        if scenario.get("ros") is False:
            continue
        domain = 120 + i % 100
        try:
            result = run(scenario, domain)
        except SystemExit as e:
            print("FAILED", e)
            continue
        out = {"scenario": scenario["name"], "procs": result}
        (here / f"{scenario['name']}.json").write_text(json.dumps(out, indent=1) + "\n")
        print(
            scenario["name"],
            {
                k: {s: len(v[s]) for s in ("stdout", "stderr")}
                for k, v in result.items()
            },
        )


main()
