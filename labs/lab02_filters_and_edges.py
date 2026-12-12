"""Lab 2 - Smoothing filters, sharpening and edge detection (7 Nov 2025).

Compares four smoothing filters (mean, Gaussian, median, bilateral), a 3x3
sharpening kernel, and two edge detectors (Sobel gradient magnitude, Canny).

Original: original/lab02_filters_and_edges_2025-11-07.py. Changes: the image
path is a command-line argument, and the eight separate plt.show() windows
became one 2x4 figure. Every filter call and parameter is unchanged.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

from _cli import parse_args, finish

args = parse_args("Smoothing filters, sharpening and edge detection")

img = cv2.imread(args.image)
if img is None:
    raise SystemExit(f"could not read {args.image}")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mean_blur = cv2.blur(img_rgb, (5, 5))
gaussian = cv2.GaussianBlur(img_rgb, (5, 5), 0)
median = cv2.medianBlur(img_rgb, 5)
bilateral = cv2.bilateralFilter(img_rgb, 9, 75, 75)

kernel = np.array([[0, -1, 0],
                  [-1, 5, -1],
                  [0, -1, 0]])
sharpened = cv2.filter2D(img_rgb, -1, kernel)

sobelx = cv2.Sobel(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F, 1, 0, ksize=5)
sobely = cv2.Sobel(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F, 0, 1, ksize=5)
sobel = np.sqrt(sobelx**2 + sobely**2)

edges = cv2.Canny(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), 100, 200)

panels = [
    (img_rgb, "Original Image", None),
    (mean_blur, "Mean Blur", None),
    (gaussian, "Gaussian Blur", None),
    (median, "Median Blur", None),
    (bilateral, "Bilateral Filter", None),
    (sharpened, "Sharpened Image", None),
    (sobel, "Sobel Edge Detection", "gray"),
    (edges, "Canny Edge Detection", "gray"),
]
plt.figure(figsize=(16, 7))
for i, (im, title, cmap) in enumerate(panels, start=1):
    plt.subplot(2, 4, i)
    plt.imshow(im, cmap=cmap)
    plt.title(title)
    plt.axis("off")
finish(plt, args, "lab02_filters_and_edges")
