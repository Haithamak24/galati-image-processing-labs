"""Lab 1 - Binarization (24 Oct 2025).

Loads an image in grayscale and turns it into a black-and-white image with
a fixed global threshold of 127.

Original: original/lab01_binarization_2025-10-24.py. Changes: the image path
is a command-line argument, and the two cv2.imshow windows became one
matplotlib figure so the result can also be saved.
"""
import cv2
import matplotlib.pyplot as plt

from _cli import parse_args, finish

args = parse_args("Global threshold binarization")

image = cv2.imread(args.image, 0)
if image is None:
    raise SystemExit(f"could not read {args.image}")
(thresh, binary) = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

plt.figure(figsize=(10, 4))
plt.subplot(121); plt.imshow(image, cmap="gray"); plt.title("Original Image"); plt.axis("off")
plt.subplot(122); plt.imshow(binary, cmap="gray"); plt.title("Binary Image (threshold 127)"); plt.axis("off")
finish(plt, args, "lab01_binarization")
