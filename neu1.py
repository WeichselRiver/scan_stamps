from pathlib import Path
import matplotlib.pyplot as plt
import cv2
import numpy as np

filepath = Path(r"C:\Daten\Briefmarken\AMPost\AMPostAmDruck12pf_Bogen92.png")
image = cv2.imread(str(filepath), cv2.IMREAD_UNCHANGED)
if image is None:
    raise FileNotFoundError(f"{filepath} not found")

# Step 1: NLM denoising
if image.ndim == 3 and image.shape[2] == 4:
    bgr = image[:, :, :3]
    denoised = cv2.fastNlMeansDenoisingColored(bgr, None, 5, 5, 7, 21)
elif image.ndim == 3:
    denoised = cv2.fastNlMeansDenoisingColored(image, None, 5, 5, 7, 21)
else:
    denoised = cv2.fastNlMeansDenoising(image, None, 10, 7, 21)

# Step 2: Otsu thresholding on grayscale of denoised image
if denoised.ndim == 3:
    gray = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
else:
    gray = denoised.copy()
_, otsu_mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Step 3: Compute mean color of true foreground (dark) and background (bright)
# Foreground: where mask==0, Background: where mask==255
if denoised.ndim == 2:
    # grayscale image
    fg_mean = denoised[otsu_mask == 0].mean() if np.any(otsu_mask == 0) else float('nan')
    bg_mean = denoised[otsu_mask == 255].mean() if np.any(otsu_mask == 255) else float('nan')
    print(f"Foreground mean intensity: {fg_mean:.2f}")
    print(f"Background mean intensity: {bg_mean:.2f}")
else:
    # color image
    fg_pixels = denoised[otsu_mask == 0]
    bg_pixels = denoised[otsu_mask == 255]
    fg_mean = fg_pixels.mean(axis=0) if fg_pixels.size else [float('nan')]*3
    bg_mean = bg_pixels.mean(axis=0) if bg_pixels.size else [float('nan')]*3
    print(f"Foreground mean color (BGR): {fg_mean}")
    print(f"Background mean color (BGR): {bg_mean}")

# Save masks and denoised image
denoised_fname = filepath.parent / (filepath.stem + '_nlm.png')
otsu_fname = filepath.parent / (filepath.stem + '_nlm_otsu.png')
cv2.imwrite(str(denoised_fname), denoised)
cv2.imwrite(str(otsu_fname), otsu_mask)

# Optional: show results
import matplotlib.pyplot as plt
# Prepare true foreground and background images
if denoised.ndim == 2:
    fg_img = np.zeros_like(denoised)
    fg_img[otsu_mask == 0] = denoised[otsu_mask == 0]
    bg_img = np.zeros_like(denoised)
    bg_img[otsu_mask == 255] = denoised[otsu_mask == 255]
else:
    fg_img = np.zeros_like(denoised)
    fg_img[otsu_mask == 0] = denoised[otsu_mask == 0]
    bg_img = np.zeros_like(denoised)
    bg_img[otsu_mask == 255] = denoised[otsu_mask == 255]

plt.figure(figsize=(18, 4))
plt.subplot(1, 5, 1)
plt.title('Original')
if image.ndim == 2:
    plt.imshow(image, cmap='gray')
else:
    plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.subplot(1, 5, 2)
plt.title('NLM Denoised')
if denoised.ndim == 2:
    plt.imshow(denoised, cmap='gray')
else:
    plt.imshow(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.subplot(1, 5, 3)
plt.title('Otsu Mask')
plt.imshow(otsu_mask, cmap='gray')
plt.axis('off')
plt.subplot(1, 5, 4)
plt.title('True Foreground')
if fg_img.ndim == 2:
    plt.imshow(fg_img, cmap='gray')
else:
    plt.imshow(cv2.cvtColor(fg_img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.subplot(1, 5, 5)
plt.title('True Background')
if bg_img.ndim == 2:
    plt.imshow(bg_img, cmap='gray')
else:
    plt.imshow(cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.tight_layout()
plt.show()