import json
import pathlib
import sys

share = pathlib.Path.home() / "Developer/envs/ros2/.pixi/envs/default/share"
packages = sys.argv[2:]
out = {}
for package in packages:
    for kind in ("msg", "srv", "action"):
        for path in sorted((share / package / kind).glob("*.json")):
            data = json.loads(path.read_text())
            for entry in data["type_hashes"]:
                out[entry["type_name"]] = entry["hash_string"]
pathlib.Path(sys.argv[1]).write_text(
    json.dumps(dict(sorted(out.items())), indent=1) + "\n"
)
print(len(out))
