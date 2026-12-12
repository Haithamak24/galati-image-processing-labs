"""Generates samples/shapes.png: a synthetic test scene for lab 3.

Touching discs are the textbook case for watershed (Otsu alone merges them),
and two of the discs are green so the HSV colour-range step has something
to find. Fixed seed, so the image is the same on every run.
"""
from pathlib import Path

import cv2
import numpy as np

rng = np.random.default_rng(7)
h, w = 360, 540
img = np.full((h, w, 3), 235, np.uint8)          # light background (BGR)

discs = [  # (centre x, centre y, radius, BGR colour)
    (120, 120, 62, (40, 40, 170)),   # red, touching the next one
    (215, 150, 55, (40, 40, 170)),
    (390, 110, 58, (40, 150, 40)),   # green, touching the next one
    (455, 190, 50, (40, 150, 40)),
    (160, 270, 60, (150, 60, 30)),   # blue
    (330, 275, 66, (30, 110, 160)),  # orange-brown, touching the blue one
]
for x, y, r, colour in discs:
    cv2.circle(img, (x, y), r, colour, -1, lineType=cv2.LINE_AA)

noise = rng.normal(0, 6, img.shape)
img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

out = Path(__file__).resolve().parent / "shapes.png"
cv2.imwrite(str(out), img)
print(f"saved {out}")
