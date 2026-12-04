# Writes the image_transport and message_filters goldens with the Jazzy pixi env (cv2 and rclpy's
# message_filters; no nodes, no sockets): ros2env python make_image_golden.py <out_dir>
import json
import sys

import cv2
import numpy as np
from builtin_interfaces.msg import Time
from message_filters import ApproximateTimeSynchronizer, SimpleFilter, TimeSynchronizer
from std_msgs.msg import Header

out = sys.argv[1]
h, w = 24, 32
rgb = np.zeros((h, w, 3), np.uint8)
for y in range(h):
    for x in range(w):
        rgb[y, x] = ((x * 8) % 256, (y * 10) % 256, (x * y) % 256)
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
cv2.imwrite(f"{out}/cv2_rgb.png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])
cv2.imwrite(f"{out}/cv2_rgb.jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
mono16 = (np.arange(h * w, dtype=np.uint16).reshape(h, w) * 77) % 65535
cv2.imwrite(f"{out}/cv2_mono16.png", mono16)
with open(f"{out}/pixels.json", "w") as f:
    json.dump(
        {
            "rgb8": rgb.flatten().tolist(),
            "mono16": mono16.flatten().tolist(),
            "width": w,
            "height": h,
        },
        f,
    )


class Msg:
    def __init__(self, ns, tag):
        self.header = Header(
            stamp=Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
        )
        self.tag = tag


def run(sync_cls, events, **kw):
    inputs = [SimpleFilter(), SimpleFilter(), SimpleFilter()]
    sync = sync_cls(inputs, **kw)
    got = []
    sync.registerCallback(lambda *ms: got.append([m.tag for m in ms]))
    for i, ns, tag in events:
        inputs[i].signalMessage(Msg(ns, tag))
    return got


ms = 1_000_000
events = [
    (0, 100 * ms, "a0"),
    (1, 103 * ms, "b0"),
    (2, 120 * ms, "c0"),
    (0, 200 * ms, "a1"),
    (2, 199 * ms, "c1"),
    (1, 230 * ms, "b1"),
    (1, 300 * ms, "b2"),
    (0, 300 * ms, "a2"),
    (2, 300 * ms, "c2"),
    (0, 400 * ms, "a3"),
    (1, 445 * ms, "b3"),
    (2, 410 * ms, "c3"),
    (2, 500 * ms, "c4"),
    (1, 505 * ms, "b4"),
    (0, 498 * ms, "a4"),
]
result = {
    "events": [[i, ns, tag] for i, ns, tag in events],
    "approx_slop_25ms": run(
        ApproximateTimeSynchronizer, events, queue_size=5, slop=0.025
    ),
    "approx_slop_50ms": run(
        ApproximateTimeSynchronizer, events, queue_size=5, slop=0.05
    ),
    "exact": run(TimeSynchronizer, events, queue_size=5),
}
with open(f"{out}/sync.json", "w") as f:
    json.dump(result, f, indent=1)
print(result)
