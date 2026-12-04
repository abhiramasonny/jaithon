"""Write the synthetic map_io inputs: PGM and PNG images (gray, RGB, alpha) with YAML for every mode."""

import os
import struct
import sys
import zlib

out = sys.argv[1]
os.makedirs(out, exist_ok=True)


def pgm(name, w, h, px):
    with open(f"{out}/{name}", "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode())
        f.write(bytes(px))


def png(name, w, h, channels, px):
    color = {1: 0, 2: 4, 3: 2, 4: 6}[channels]
    raw = b"".join(
        b"\0" + bytes(px[y * w * channels : (y + 1) * w * channels]) for y in range(h)
    )

    def chunk(kind, data):
        c = struct.pack(">I", len(data)) + kind + data
        return c + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    with open(f"{out}/{name}", "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, color, 0, 0, 0)))
        f.write(chunk(b"IDAT", zlib.compress(raw)))
        f.write(chunk(b"IEND", b""))


def yaml(name, image, mode, negate, occ, free, origin="[-1.5, 2.25, 0.3]", res="0.05"):
    with open(f"{out}/{name}", "w") as f:
        f.write(f"image: {image}\n")
        if mode:
            f.write(f"mode: {mode}\n")
        f.write(f"resolution: {res}\norigin: {origin}\nnegate: {negate}\n")
        f.write(f"occupied_thresh: {occ}\nfree_thresh: {free}\n")


w, h = 37, 23
ramp = [(x * 7 + y * 11) % 256 for y in range(h) for x in range(w)]
pgm("ramp.pgm", w, h, ramp)
raw = [(x * 3 + y * 5) % 140 for y in range(h) for x in range(w)]
pgm("raw.pgm", w, h, raw)
rgb = []
for y in range(h):
    for x in range(w):
        rgb += [(x * 13) % 256, (y * 17) % 256, (x * y) % 256]
png("rgb.png", w, h, 3, rgb)
ga = []
for i, v in enumerate(ramp):
    ga += [v, 255 if i % 5 else (i * 3) % 255]
png("gray_alpha.png", w, h, 2, ga)
rgba = []
for i in range(w * h):
    rgba += [rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2], 255 if i % 7 else 100]
png("rgba.png", w, h, 4, rgba)

cases = [
    ("ramp_trinary", "ramp.pgm", "trinary", 0, 0.65, 0.196),
    ("ramp_default_mode", "ramp.pgm", None, 0, 0.65, 0.25),
    ("ramp_scale", "ramp.pgm", "scale", 0, 0.65, 0.25),
    ("ramp_scale_negate", "ramp.pgm", "scale", 1, 0.9, 0.1),
    ("ramp_trinary_negate", "ramp.pgm", "trinary", 1, 0.65, 0.196),
    ("raw_raw", "raw.pgm", "raw", 0, 0.65, 0.196),
    ("ramp_raw", "ramp.pgm", "raw", 0, 0.65, 0.196),
    ("rgb_trinary", "rgb.png", "trinary", 0, 0.65, 0.25),
    ("rgb_scale", "rgb.png", "scale", 0, 0.7, 0.3),
    ("gray_alpha_scale", "gray_alpha.png", "scale", 0, 0.65, 0.25),
    ("gray_alpha_trinary", "gray_alpha.png", "trinary", 0, 0.65, 0.25),
    ("rgba_scale", "rgba.png", "scale", 0, 0.65, 0.25),
    ("rgba_raw", "rgba.png", "raw", 0, 0.65, 0.25),
]
for name, image, mode, neg, occ, free in cases:
    yaml(f"{name}.yaml", image, mode, neg, occ, free)
yaml("negate_bool.yaml", "ramp.pgm", "trinary", "true", 0.65, 0.196)
print(len(cases) + 1)
