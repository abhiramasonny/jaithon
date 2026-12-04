"""Writes tests/golden/cv_bridge.json: cv_bridge's imgmsg_to_cv2 from every common source encoding to every
common destination, on small deterministic images (the outputs, or the error when cv_bridge refuses).

cd ~/Developer/envs/ros2 && .pixi/envs/default/bin/python -I /path/to/make_cv_bridge.py
"""

import json
import math
import pathlib
import random

import numpy as np
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import Image

SOURCES = {
    "mono8": ("u1", 1),
    "mono16": ("u2", 1),
    "rgb8": ("u1", 3),
    "bgr8": ("u1", 3),
    "rgba8": ("u1", 4),
    "bgra8": ("u1", 4),
    "rgb16": ("u2", 3),
    "bgr16": ("u2", 3),
    "rgba16": ("u2", 4),
    "bgra16": ("u2", 4),
    "yuv422": ("u1", 2),
    "yuv422_yuy2": ("u1", 2),
    "bayer_rggb8": ("u1", 1),
    "bayer_bggr8": ("u1", 1),
    "bayer_gbrg8": ("u1", 1),
    "bayer_grbg8": ("u1", 1),
    "bayer_rggb16": ("u2", 1),
    "bayer_bggr16": ("u2", 1),
    "bayer_gbrg16": ("u2", 1),
    "bayer_grbg16": ("u2", 1),
    "16UC1": ("u2", 1),
    "32FC1": ("f4", 1),
    "8UC3": ("u1", 3),
}
TARGETS = [
    "passthrough",
    "mono8",
    "mono16",
    "rgb8",
    "bgr8",
    "rgba8",
    "bgra8",
    "rgb16",
    "bgr16",
    "rgba16",
    "bgra16",
    "8UC1",
    "8UC3",
    "16UC1",
    "32FC1",
]
W, H = 6, 4


def image(encoding, rng):
    kind, ch = SOURCES[encoding]
    n = W * H * ch
    if kind == "u1":
        values = [rng.randrange(256) for _ in range(n)]
    elif kind == "u2":
        values = [rng.randrange(65536) for _ in range(n)]
    else:
        values = [round(rng.uniform(0.2, 8.0), 3) for _ in range(n)]
    arr = np.array(values, dtype=np.dtype(kind).newbyteorder("<"))
    msg = Image(
        height=H, width=W, encoding=encoding, is_bigendian=0, step=W * ch * arr.itemsize
    )
    msg.data = arr.tobytes()
    return msg, values


def main():
    rng = random.Random(7)
    bridge = CvBridge()
    cases = []
    for src in SOURCES:
        msg, values = image(src, rng)
        for dst in TARGETS:
            try:
                out = bridge.imgmsg_to_cv2(msg, dst)
                flat = [
                    float(v) if out.dtype.kind == "f" else int(v)
                    for v in out.reshape(-1)
                ]
                shape = list(out.shape) + ([1] if out.ndim == 2 else [])
                cases.append(
                    {
                        "src": src,
                        "dst": dst,
                        "input": values,
                        "shape": shape,
                        "dtype": str(out.dtype),
                        "output": flat,
                    }
                )
            except (CvBridgeError, Exception) as err:
                cases.append(
                    {
                        "src": src,
                        "dst": dst,
                        "input": values,
                        "error": str(err).splitlines()[0],
                    }
                )
    path = pathlib.Path(__file__).with_name("cv_bridge.json")
    path.write_text(
        json.dumps({"width": W, "height": H, "cases": cases}, separators=(",", ":"))
        + "\n"
    )
    print(f"wrote {len(cases)} cases to {path}")


if __name__ == "__main__":
    main()
