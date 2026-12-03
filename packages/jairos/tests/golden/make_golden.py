"""Writes tests/golden/cdr.json from a ROS 2 Jazzy install: the CDR bytes rclpy produces for the
recipes in recipes.json and for every default-constructed interface type in hashes.json.

    cd ~/Developer/envs/ros2 && pixi run python /path/to/make_golden.py
"""

import copy
import importlib
import json
import pathlib

from rclpy.serialization import serialize_message
from rosidl_runtime_py.set_message import set_message_fields

here = pathlib.Path(__file__).resolve().parent


def resolve(name):
    package, kind, leaf = name.split("/")
    module = importlib.import_module(f"{package}.{kind}")
    if kind == "msg":
        return getattr(module, leaf)
    if kind == "srv":
        service = getattr(module, leaf.rsplit("_", 1)[0])
        return getattr(service, leaf.rsplit("_", 1)[1])
    for suffix, path in (
        ("_Goal", ("Goal",)),
        ("_Result", ("Result",)),
        ("_Feedback", ("Feedback",)),
        ("_FeedbackMessage", ("Impl", "FeedbackMessage")),
        ("_SendGoal_Request", ("Impl", "SendGoalService", "Request")),
        ("_SendGoal_Response", ("Impl", "SendGoalService", "Response")),
        ("_SendGoal_Event", ("Impl", "SendGoalService", "Event")),
        ("_GetResult_Request", ("Impl", "GetResultService", "Request")),
        ("_GetResult_Response", ("Impl", "GetResultService", "Response")),
        ("_GetResult_Event", ("Impl", "GetResultService", "Event")),
    ):
        if leaf.endswith(suffix):
            obj = getattr(module, leaf[: -len(suffix)])
            for step in path:
                obj = getattr(obj, step)
            return obj
    raise KeyError(name)


def hexed(message):
    return bytes(serialize_message(message)).hex()


def main():
    recipes = json.loads((here / "recipes.json").read_text())
    out_recipes = []
    for recipe in recipes:
        message = resolve(recipe["type"])()
        set_message_fields(message, copy.deepcopy(recipe["value"]))
        out_recipes.append({**recipe, "cdr": hexed(message)})
    hashes = json.loads((here / "hashes.json").read_text())
    defaults = {}
    skipped = []
    for name in hashes:
        package, kind, leaf = name.split("/")
        if kind == "srv" and "_" not in leaf:
            continue
        if kind == "action" and leaf.count("_") == 0:
            continue
        if kind == "action" and leaf.endswith(("_SendGoal", "_GetResult")):
            continue
        try:
            defaults[name] = hexed(resolve(name)())
        except Exception as error:
            skipped.append((name, repr(error)))
    (here / "cdr.json").write_text(
        json.dumps({"recipes": out_recipes, "defaults": defaults}, indent=1) + "\n"
    )
    print(len(out_recipes), "recipes", len(defaults), "defaults", "skipped", skipped)


main()
