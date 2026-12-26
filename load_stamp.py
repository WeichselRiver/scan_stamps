import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

src_path = r"C:\Daten\Briefmarken\AMPost\AMPost1_stamp1.png"
img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)
if img is None:
    raise FileNotFoundError(src_path + " not found")

# ensure BGR image
if img.ndim == 2:
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
elif img.shape[2] == 4:
    bgr = img[:, :, :3].copy()
else:
    bgr = img.copy()

# --- detect printed ink (dark pixels) and draw bounding box around it ---
gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

# threshold for "ink" (tweak ink_th if needed)
ink_th = 50
ink_mask = (gray < ink_th).astype(np.uint8) * 255
k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_CLOSE, k, iterations=2)
ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, k, iterations=1)

# find contours of ink; combine all into one contour set
cnts_ink, _ = cv2.findContours(ink_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if not cnts_ink:
    raise RuntimeError("No ink (dark) foreground found")

all_pts = np.vstack(cnts_ink)

# bounding rect (axis-aligned) on original for visualization
x0, y0, w0, h0 = cv2.boundingRect(all_pts)
vis_bbox = bgr.copy()
cv2.rectangle(vis_bbox, (x0, y0), (x0 + w0, y0 + h0), (0, 255, 0), 3)
out_bbox_path = os.path.splitext(src_path)[0] + "_ink_bbox.png"
cv2.imwrite(out_bbox_path, vis_bbox)

# use minimum area rectangle of ink for deskew/alignment
rect = cv2.minAreaRect(all_pts)
angle = rect[2]
# adjust angle returned by minAreaRect
if angle < -45:
    angle += 90

# rotate around the image center (use full image size to avoid cropping)
(h, w) = bgr.shape[:2]
center = (w / 2.0, h / 2.0)
M = cv2.getRotationMatrix2D(center, angle, 1.0)
rotated = cv2.warpAffine(bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255,255,255))
rot_mask = cv2.warpAffine(ink_mask, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)

# crop to bounding box of rotated ink mask
cnts_rot, _ = cv2.findContours(rot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
if not cnts_rot:
    raise RuntimeError("No ink after rotation")
x, y, ww, hh = cv2.boundingRect(np.vstack(cnts_rot))
crop = rotated[y:y+hh, x:x+ww]

out_path = os.path.splitext(src_path)[0] + "_ink_aligned_crop.png"
cv2.imwrite(out_path, crop)

# create black/white image: white paper (255), black ink (0)
rot_mask_crop = rot_mask[y:y+hh, x:x+ww]
bw_crop = cv2.bitwise_not(rot_mask_crop)  # ink 255->0, bg 0->255

bw_path = os.path.splitext(src_path)[0] + "_ink_bw.png"
cv2.imwrite(bw_path, bw_crop)

plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()
