
from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import numpy as np

filepath = Path(r"C:\Daten\Briefmarken\AMPost\AMPost1_crops\crop_1_aligned.png")
image = cv2.imread(str(filepath), cv2.IMREAD_UNCHANGED)
if image is None:
    raise FileNotFoundError(f"{filepath} not found")

# Convert to grayscale (handle alpha channel if present)
if image.ndim == 3 and image.shape[2] == 4:
    gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
elif image.ndim == 3:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
else:
    gray = image.copy()

# Otsu's thresholding
_, otsu_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Apply morphological opening with a 5x5 kernel
kernel = np.ones((5, 5), np.uint8)
opened_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel)

# Apply Non-Local Means (NLM) denoising to the original image
if image.ndim == 3 and image.shape[2] == 4:
    # Remove alpha for denoising, then re-attach if needed
    bgr = image[:, :, :3]
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 10, 10, 7, 21)
elif image.ndim == 3:
    denoised = cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
else:
    denoised = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)

# Save and display
otsu_fname = filepath.parent / (filepath.stem + '_otsu.png')
opened_fname = filepath.parent / (filepath.stem + '_otsu_opened.png')
denoised_fname = filepath.parent / (filepath.stem + '_nlm.png')
cv2.imwrite(str(otsu_fname), otsu_mask)
cv2.imwrite(str(opened_fname), opened_mask)
cv2.imwrite(str(denoised_fname), denoised)

plt.figure(figsize=(15, 5))
plt.subplot(1, 3, 1)
plt.title('Otsu threshold')
plt.imshow(otsu_mask, cmap='gray')
plt.axis('off')
plt.subplot(1, 3, 2)
plt.title('Otsu + Opening (5x5)')
plt.imshow(opened_mask, cmap='gray')
plt.axis('off')
plt.subplot(1, 3, 3)
plt.title('NLM Denoised')
if denoised.ndim == 2:
    plt.imshow(denoised, cmap='gray')
else:
    plt.imshow(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.tight_layout()
plt.show()

