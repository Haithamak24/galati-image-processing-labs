"""Lab 3 - Image segmentation (14 Nov 2025).

Runs four segmentation methods on the same image:
  * watershed on an Otsu-thresholded image, with sure-background (dilation),
    sure-foreground (distance transform) and marker labelling
  * GrabCut, initialised with a rectangle 50 px inside the image border
  * colour-range segmentation in HSV (the green hue band, H 35-85)
  * k-means colour clustering with k = 4

Original: original/lab03_segmentation_2025-11-14.py. Changes: the image path
is a command-line argument, the figure can be saved, and the figure height
went from 12 to 7 inches to remove empty space. The algorithm code is
unchanged.
"""
import cv2
import numpy as np
import matplotlib.pyplot as plt

from _cli import parse_args, finish

args = parse_args("Watershed, GrabCut, HSV colour range and k-means segmentation")

# =======================
# 1. Load Image
# =======================
img = cv2.imread(args.image)
if img is None:
    raise SystemExit(f"could not read {args.image}")
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# =======================
# 2. Watershed Segmentation
# =======================
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

kernel = np.ones((3,3), np.uint8)
opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)

sure_bg = cv2.dilate(opening, kernel, iterations=3)
dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
ret, sure_fg = cv2.threshold(dist, 0.7 * dist.max(), 255, 0)

sure_fg = np.uint8(sure_fg)
unknown = cv2.subtract(sure_bg, sure_fg)

ret, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0

markers = cv2.watershed(img, markers)
watershed_result = img_rgb.copy()
watershed_result[markers == -1] = [255, 0, 0]  # Red boundaries

# =======================
# 3. GrabCut (GraphCut)
# =======================
mask = np.zeros(img.shape[:2], np.uint8)

# Initial rectangle around the main object (YOU ADJUST IT)
rect = (50, 50, img.shape[1] - 100, img.shape[0] - 100)

bgModel = np.zeros((1, 65), np.float64)
fgModel = np.zeros((1, 65), np.float64)

cv2.grabCut(img, mask, rect, bgModel, fgModel, 5, cv2.GC_INIT_WITH_RECT)

grabcut_mask = np.where((mask == 2) | (mask == 0), 0, 1).astype("uint8")
grabcut_result = img_rgb * grabcut_mask[:, :, np.newaxis]

# =======================
# 4. Color Range Segmentation (HSV)
# =======================
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Example: extract green colors (adjust if needed)
lower = np.array([35, 40, 40])
upper = np.array([85, 255, 255])
mask_color = cv2.inRange(hsv, lower, upper)
color_range_result = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_color)

# =======================
# 5. K-means Clustering (Color Segmentation)
# =======================
pixel_vals = img_rgb.reshape((-1, 3))
pixel_vals = np.float32(pixel_vals)

k = 4
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
_, labels, centers = cv2.kmeans(pixel_vals, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

centers = np.uint8(centers)
segmented_data = centers[labels.flatten()]
kmeans_result = segmented_data.reshape(img_rgb.shape)

# =======================
# 6. Plot all results
# =======================
plt.figure(figsize=(15, 7))

plt.subplot(231); plt.imshow(img_rgb); plt.title("Original"); plt.axis("off")
plt.subplot(232); plt.imshow(watershed_result); plt.title("Watershed"); plt.axis("off")
plt.subplot(233); plt.imshow(grabcut_result); plt.title("GrabCut"); plt.axis("off")
plt.subplot(234); plt.imshow(mask_color, cmap="gray"); plt.title("Color Range Mask"); plt.axis("off")
plt.subplot(235); plt.imshow(color_range_result); plt.title("Color Range Result"); plt.axis("off")
plt.subplot(236); plt.imshow(kmeans_result); plt.title("K-means Segmentation"); plt.axis("off")

finish(plt, args, "lab03_segmentation")
