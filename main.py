import cv2
import numpy as np
from skimage.feature import canny
from skimage.morphology import binary_closing, binary_opening, disk
import matplotlib.pyplot as plt

#downloading
image = cv2.imread('3.png')
if image is None:
    raise FileNotFoundError("Cannot find image")
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

#preprocessing
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (7, 7), 2)

#segmentation
_, thresh_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
edges_canny = canny(blurred, sigma=2.0)
combined = np.uint8(thresh_otsu) | np.uint8(edges_canny * 255)

#morphological filtering
kernel = disk(4)
cleaned = binary_closing(combined, kernel)
cleaned = binary_opening(cleaned, disk(2))
cleaned = np.uint8(cleaned) * 255

#counter detection
contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
min_area = 300
buildings = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]

#vizualisation
plt.figure(figsize=(18, 12))
steps = [
    ("Raw image", image_rgb),
    ("Gray+blur", cv2.cvtColor(blurred, cv2.COLOR_GRAY2RGB)),
    ("Otsu threshold", cv2.cvtColor(thresh_otsu, cv2.COLOR_GRAY2RGB)),
    ("Canny", cv2.cvtColor(np.uint8(edges_canny*255), cv2.COLOR_GRAY2RGB)),
    ("Combined mask", cv2.cvtColor(combined, cv2.COLOR_GRAY2RGB)),
    ("Cleaned mask", cv2.cvtColor(cleaned, cv2.COLOR_GRAY2RGB))
]

#promezhutok
for i, (title, img) in enumerate(steps, 1):
    plt.subplot(2, 3, i)
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')

#finals
result = image_rgb.copy()
cv2.drawContours(result, buildings, -1, (0, 255, 0), 3)
plt.subplot(2, 3, 6)
plt.imshow(result)
plt.title(f"Result: {len(buildings)} buildings")
plt.axis('off')

plt.tight_layout()
plt.savefig('building_detection_steps.jpg', dpi=200)
plt.show()

#saving
cv2.imwrite('detected_buildings.jpg', cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
print(f"There is: {len(buildings)}")