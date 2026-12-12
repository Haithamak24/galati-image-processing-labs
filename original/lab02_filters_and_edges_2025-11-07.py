import cv2
import numpy as np
import matplotlib.pyplot as plt
img = cv2.imread(r"C:\Users\habwk\Downloads\Mountain.jpg")


img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
plt.title("Original Image")
plt.axis("off")
plt.show()

mean_blur = cv2.blur(img_rgb, (5, 5))
plt.imshow(mean_blur)
plt.title("Mean Blur")
plt.axis("off")
plt.show()

gaussian = cv2.GaussianBlur(img_rgb, (5, 5), 0)
plt.imshow(gaussian)
plt.title("Gaussian Blur")
plt.axis("off")
plt.show()

median = cv2.medianBlur(img_rgb, 5)
plt.imshow(median)
plt.title("Median Blur")
plt.axis("off")
plt.show()

bilateral = cv2.bilateralFilter(img_rgb, 9, 75, 75)
plt.imshow(bilateral)
plt.title("Bilateral Filter")
plt.axis("off")
plt.show()

kernel = np.array([[0, -1, 0],
                  [-1, 5, -1],
                  [0, -1, 0]])
sharpened = cv2.filter2D(img_rgb, -1, kernel)
plt.imshow(sharpened)
plt.title("Sharpened Image")
plt.axis("off")
plt.show()

sobelx = cv2.Sobel(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F, 1, 0, ksize=5)
sobely = cv2.Sobel(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), cv2.CV_64F, 0, 1, ksize=5)
sobel = np.sqrt(sobelx**2 + sobely**2)

plt.imshow(sobel, cmap='gray')
plt.title("Sobel Edge Detection")
plt.axis("off")
plt.show()

edges = cv2.Canny(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), 100, 200)
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis("off")
plt.show()
