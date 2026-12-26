import cv2
import matplotlib.pyplot as plt
import numpy as np
import os
from typing import List, Tuple


def ensure_bgr(img: np.ndarray) -> np.ndarray:
	if img is None:
		return img
	# If image has alpha channel, convert to BGR
	if img.ndim == 3 and img.shape[2] == 4:
		return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
	return img


def detect_stamps(img: np.ndarray, min_area: int = 500, thresh_val: int = 50) -> List[Tuple[int, int, int, int]]:
	"""Detect rectangular-ish stamps and return bounding boxes (x,y,w,h).

	Args:
		img: BGR image.
		min_area: Minimum contour area to consider.
	Returns:
		List of bounding rectangles.
	"""
	img_bgr = ensure_bgr(img)
	gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	blur = cv2.GaussianBlur(gray, (5, 5), 0)
	# Use a simple fixed threshold: everything close to black becomes 0
	_, th = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY)

	# Morphological closing to connect edges of stamps
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
	closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

	contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	boxes: List[Tuple[int, int, int, int]] = []
	for cnt in contours:
		area = cv2.contourArea(cnt)
		if area < min_area:
			continue
		peri = cv2.arcLength(cnt, True)
		approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
		x, y, w, h = cv2.boundingRect(approx)
		aspect = w / float(h) if h > 0 else 0
		rect_area = w * h
		fill_ratio = area / rect_area if rect_area > 0 else 0

		# Heuristics: rectangular-ish (approx has 4 vertices) or good fill ratio
		if len(approx) == 4 or (0.2 < fill_ratio <= 1.0 and 0.3 < aspect < 4.0):
			boxes.append((x, y, w, h))

	# Optionally sort boxes left-to-right, top-to-bottom
	boxes.sort(key=lambda b: (b[1], b[0]))
	return boxes


def compute_intermediates(img: np.ndarray, thresh_val: int = 50) -> dict:
	"""Compute gray, blur, threshold, and closed mask for debugging."""
	img_bgr = ensure_bgr(img)
	gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	blur = cv2.GaussianBlur(gray, (5, 5), 0)
	# Simple fixed threshold: pixels <= thresh_val become black (0)
	_, th = cv2.threshold(blur, thresh_val, 255, cv2.THRESH_BINARY)
	kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
	closed = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)
	return {"gray": gray, "blur": blur, "th": th, "closed": closed}


def draw_boxes(img: np.ndarray, boxes: List[Tuple[int, int, int, int]], color=(0, 255, 0), thickness: int = 2) -> np.ndarray:
	out = img.copy()
	for i, (x, y, w, h) in enumerate(boxes, start=1):
		cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
		cv2.putText(out, str(i), (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
	return out


def crop_stamps(img: np.ndarray, boxes: List[Tuple[int, int, int, int]], padding: int = 5) -> List[np.ndarray]:
	"""Crop and return list of stamp images from the source image.

	Args:
		img: source BGR image
		boxes: list of (x,y,w,h)
		padding: pixels to pad around each box (clamped to image bounds)
	Returns:
		list of cropped BGR images
	"""
	h_img, w_img = img.shape[:2]
	crops: List[np.ndarray] = []
	for (x, y, w, h) in boxes:
		x1 = max(0, x - padding)
		y1 = max(0, y - padding)
		x2 = min(w_img, x + w + padding)
		y2 = min(h_img, y + h + padding)
		crop = img[y1:y2, x1:x2].copy()
		crops.append(crop)
	return crops


def align_to_reference(ref_img: np.ndarray, img: np.ndarray, min_matches: int = 8) -> np.ndarray:
	"""Align `img` to `ref_img` using ORB feature matching and homography.

	Returns the warped image with the same size as `ref_img`, or None on failure.
	"""
	if ref_img is None or img is None:
		return None

	ref_bgr = ensure_bgr(ref_img)
	img_bgr = ensure_bgr(img)
	ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
	img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

	orb = cv2.ORB_create(5000)
	kp1, des1 = orb.detectAndCompute(ref_gray, None)
	kp2, des2 = orb.detectAndCompute(img_gray, None)
	if des1 is None or des2 is None:
		return None

	bf = cv2.BFMatcher(cv2.NORM_HAMMING)
	# match descriptors: query=img, train=ref
	matches = bf.knnMatch(des2, des1, k=2)
	good = []
	for m_n in matches:
		if len(m_n) != 2:
			continue
		m, n = m_n
		if m.distance < 0.75 * n.distance:
			good.append(m)

	if len(good) < min_matches:
		return None

	src_pts = np.float32([kp2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
	dst_pts = np.float32([kp1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
	H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
	if H is None:
		return None

	h_ref, w_ref = ref_bgr.shape[:2]
	warped = cv2.warpPerspective(img_bgr, H, (w_ref, h_ref))
	return warped


def average_images(image_paths: List[str]) -> np.ndarray:
	"""Load images from paths, resize to first image if needed, and return their per-pixel average as uint8 BGR image."""
	if not image_paths:
		return None
	imgs = []
	for p in image_paths:
		im = cv2.imread(p, cv2.IMREAD_COLOR)
		if im is None:
			continue
		imgs.append(im)
	if not imgs:
		return None
	# ensure same size: resize others to first
	h, w = imgs[0].shape[:2]
	aligned = []
	for im in imgs:
		if im.shape[:2] != (h, w):
			im = cv2.resize(im, (w, h), interpolation=cv2.INTER_CUBIC)
		aligned.append(im.astype(np.float32))
	acc = np.zeros_like(aligned[0], dtype=np.float32)
	for a in aligned:
		acc += a
	avg = (acc / len(aligned)).astype(np.uint8)
	return avg


def highlight_difference(img: np.ndarray, avg: np.ndarray) -> np.ndarray:
	"""Return a visualization highlighting differences between `img` and `avg`.

	Produces a jet heatmap of the absolute difference and overlays it on the image.
	"""
	if img is None or avg is None:
		return None
	img_bgr = ensure_bgr(img)
	avg_bgr = ensure_bgr(avg)
	if img_bgr.shape != avg_bgr.shape:
		avg_bgr = cv2.resize(avg_bgr, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_CUBIC)

	diff = cv2.absdiff(img_bgr, avg_bgr)
	diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
	# normalize to full 0-255 range for visualization
	norm = np.zeros_like(diff_gray)
	cv2.normalize(diff_gray, norm, 0, 255, cv2.NORM_MINMAX)
	norm = norm.astype(np.uint8)
	# remove small noise using a 3x3 morphological opening
	kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
	denoised = cv2.morphologyEx(norm, cv2.MORPH_OPEN, kernel3)
	heat = cv2.applyColorMap(denoised, cv2.COLORMAP_JET)
	# overlay heatmap onto a grayscale version of the original for context
	base_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
	base_gray_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)
	vis = cv2.addWeighted(base_gray_bgr, 0, heat, 1, 0)
	return vis


def combine_images_grid(image_paths: List[str], out_path: str, cols: int = 3, thumb_height: int = 400) -> str:
	"""Combine images into a grid and save to out_path.

	- Resizes each image to have height `thumb_height` preserving aspect ratio.
	- Arranges images in `cols` columns (last row may be partially filled).
	Returns the `out_path` on success, or None if no images.
	"""
	import math
	import numpy as _np

	imgs = []
	for p in image_paths:
		im = cv2.imread(p, cv2.IMREAD_COLOR)
		if im is None:
			continue
		h, w = im.shape[:2]
		if h != thumb_height:
			scale = thumb_height / float(h)
			new_w = max(1, int(w * scale))
			im = cv2.resize(im, (new_w, thumb_height), interpolation=cv2.INTER_AREA)
		imgs.append(im)

	if not imgs:
		return None

	rows = math.ceil(len(imgs) / float(cols))
	row_images = []
	for r in range(rows):
		row = imgs[r * cols:(r + 1) * cols]
		# pad each image in the row to the same width
		widths = [im.shape[1] for im in row]
		max_w = max(widths) if widths else 0
		padded = []
		for im in row:
			if im.shape[1] < max_w:
				pad = _np.zeros((thumb_height, max_w - im.shape[1], 3), dtype=_np.uint8)
				im_p = _np.concatenate([im, pad], axis=1)
			else:
				im_p = im
			padded.append(im_p)
		# if this row has fewer than cols, append black panels
		while len(padded) < cols:
			padded.append(_np.zeros((thumb_height, max_w, 3), dtype=_np.uint8))
		row_concat = _np.concatenate(padded, axis=1)
		row_images.append(row_concat)

	# pad rows to same width
	max_row_w = max(r.shape[1] for r in row_images)
	rows_padded = []
	for rimg in row_images:
		if rimg.shape[1] < max_row_w:
			pad = _np.zeros((thumb_height, max_row_w - rimg.shape[1], 3), dtype=_np.uint8)
			rimg = _np.concatenate([rimg, pad], axis=1)
		rows_padded.append(rimg)

	final = _np.concatenate(rows_padded, axis=0)
	cv2.imwrite(out_path, final)
	return out_path


if __name__ == '__main__':
	# Paths - update these to your local images
	src_path_ref = r"C:\Daten\Briefmarken\AMPost\AMPost1_stamp1.png"
	src_path = r"C:\Daten\Briefmarken\AMPost\AMPost1a.png"

	img_ref = cv2.imread(src_path_ref, cv2.IMREAD_UNCHANGED)
	img = cv2.imread(src_path, cv2.IMREAD_UNCHANGED)

	if img is None:
		raise SystemExit(f"Could not read image at {src_path}")

	img_bgr = ensure_bgr(img)

	# Compute intermediates for debugging
	inter = compute_intermediates(img_bgr)

	# Show/save the threshold image (and related intermediates)
	# plt.show()

	# Save intermediate images next to source image for inspection
	base = src_path.replace('.png', '')

	boxes = detect_stamps(img_bgr, min_area=50000)
	print(f"Detected {len(boxes)} candidate stamp(s)")

	out = draw_boxes(img_bgr, boxes, color=(0, 255, 0), thickness=3)

	# Crop detected boxes into separate images and save them
	crops = crop_stamps(img_bgr, boxes, padding=6)
	# create subfolder for crops next to source image
	crops_dir = base + '_crops'
	os.makedirs(crops_dir, exist_ok=True)


	# Align each crop to the reference stamp image (if available)
	if img_ref is None:
		print("Reference image not found; skipping alignment.")
	else:
		img_ref_bgr = ensure_bgr(img_ref)
		aligned_saved = []
		for i, c in enumerate(crops, start=1):
			aligned = align_to_reference(img_ref_bgr, c, min_matches=8)
			if aligned is None:
				print(f"Alignment failed for crop {i}")
				continue
			aligned_path = os.path.join(crops_dir, f"crop_{i}_aligned.png")
			cv2.imwrite(aligned_path, aligned)
			aligned_saved.append(aligned_path)
		print(f"Saved aligned crops: {aligned_saved}")

		# Create an average image from the aligned crops
		if aligned_saved:
			avg = average_images(aligned_saved)
			if avg is not None:
				# avg_path = os.path.join(crops_dir, 'average_aligned.png')
				# cv2.imwrite(avg_path, avg)
				# print(f"Saved average image to {avg_path}")
				# # show average
				# plt.figure(figsize=(4, 4))
				# plt.title('Average aligned')
				# plt.imshow(cv2.cvtColor(avg, cv2.COLOR_BGR2RGB))
				# plt.axis('off')
				# plt.show()

				# For each aligned crop, generate and save a diff-highlight image vs. the average
				diff_paths = []
				for i, p in enumerate(aligned_saved, start=1):
					im = cv2.imread(p, cv2.IMREAD_COLOR)
					if im is None:
						continue
					vis = highlight_difference(im, avg)
					if vis is None:
						continue
					diff_path = os.path.join(crops_dir, f"crop_{i}_diff.png")
					cv2.imwrite(diff_path, vis)
					diff_paths.append(diff_path)
				print(f"Saved diff images: {diff_paths}")
				# create a single combined image from all diffs
				combined_path = os.path.join(crops_dir, 'combined_diff.png')
				combined = combine_images_grid(diff_paths, combined_path, cols=3, thumb_height=400)
				if combined:
					print(f"Saved combined diff image: {combined}")

	# Show with matplotlib (convert BGR->RGB)

	# Save result next to source image
	out_path = src_path.replace('.png', '_boxed.png')
	cv2.imwrite(out_path, out)
	print(f"Saved output to {out_path}")


