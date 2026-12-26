from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from stamp_detection import COLS, detect_stamps, load_image

IMG_PATH = Path("C:\\Daten\\Briefmarken\\AMPost\\ampost_3pf_engl.png")
OUT_DIR = Path("C:\\Daten\\Briefmarken\\AMPost\\englischer_druck")


def tilt_angle(boxes):
    """Average tilt in degrees of the stamp rows, from a line fitted through each row's stamp centres."""
    centres = [(x + w / 2, y + h / 2) for x, y, w, h in boxes]
    slopes = []
    for r in range(0, len(centres), COLS):
        xs, ys = zip(*centres[r:r + COLS])
        slopes.append(np.polyfit(xs, ys, 1)[0])
    return float(np.degrees(np.arctan(np.mean(slopes))))


def rotate(img, angle):
    """Rotate the image counter-clockwise by angle degrees around its centre."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def apply_clahe(img):
    """Contrast-limited adaptive histogram equalisation on the lightness channel, keeping the colours."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def perforation_box(boxes, i):
    """Box of stamp i cut halfway into the paper gaps of the grid, i.e. across the perforation."""
    gap_x = boxes[1][0] - (boxes[0][0] + boxes[0][2])
    gap_y = boxes[COLS][1] - (boxes[0][1] + boxes[0][3])
    x, y, w, h = boxes[i]
    return (max(0, round(x - gap_x / 2)), max(0, round(y - gap_y / 2)),
            round(x + w + gap_x / 2), round(y + h + gap_y / 2))


def save_pairs(img, boxes, out_dir):
    """Save each stamp as an ink crop (_zeichnung) and a perforation crop (_marke)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (x, y, w, h) in enumerate(boxes):
        px0, py0, px1, py1 = perforation_box(boxes, i)
        pairs = (("zeichnung", img[y:y + h, x:x + w]), ("marke", img[py0:py1, px0:px1]))
        for suffix, crop in pairs:
            path = out_dir / f"{IMG_PATH.stem}_{i + 1:02d}_{suffix}.png"
            if not cv2.imwrite(str(path), crop):
                raise RuntimeError(f"could not write {path}")
            print(f"saved {path}")


if __name__ == "__main__":
    img, _ = load_image(IMG_PATH)
    boxes = detect_stamps(img)
    for _ in range(3):
        angle = tilt_angle(boxes)
        if abs(angle) < 0.02:
            break
        img = rotate(img, angle)
        boxes = detect_stamps(img)
    print(f"residual tilt after alignment: {tilt_angle(boxes):.3f} degrees")
    save_pairs(img, boxes, OUT_DIR)
    img = apply_clahe(img)
    plt.figure(figsize=(10, 12))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title("Aligned scan after CLAHE")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    x, y, w, h = boxes[0]
    px0, py0, px1, py1 = perforation_box(boxes, 0)
    ink_crop = img[y:y + h, x:x + w]
    perf_crop = img[py0:py1, px0:px1]

    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    for ax, crop, title in zip(axes, (ink_crop, perf_crop), ("Cut along ink", "Cut across perforation")):
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{title} ({crop.shape[1]}x{crop.shape[0]})")
        ax.axis("off")
    plt.tight_layout()
    plt.show()
