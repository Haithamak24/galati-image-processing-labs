import cv2
import matplotlib.pyplot as plt

image = cv2.imread(r"C:\Users\habwk\Downloads\Flower.jpeg",0)
(thresh, binary) = cv2.threshold(image,127,255,cv2.THRESH_BINARY)

cv2.imshow("Original Image", image)
cv2.imshow("Binary Image", binary)
cv2.waitKey(0)
cv2.destroyAllWindows()
