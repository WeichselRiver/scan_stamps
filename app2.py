import itertools
from pathlib import Path

import cv2
import numpy as np

from stamp_detection import COLS, ROWS, detect_stamps, load_image, save_stamps_by_field

IMG_PATH = Path("C:\\Daten\\Briefmarken\\AMPost\\AmPost_Mn1_OL2.png")
NORM_SIZE = (640, 760)      # (w, h) every stamp is resized to before comparison
MAX_SHIFT = 12              # px tolerance for alignment inside NORM_SIZE

img, gray = load_image(IMG_PATH)


def crop_stamp(gray, box):
    x, y, w, h = box
    return cv2.resize(gray[y:y + h, x:x + w], NORM_SIZE, interpolation=cv2.INTER_AREA)


def similarity(a, b):
    """Max zero-normalised cross-correlation over small shifts (1.0 = identical)."""
    template = a[MAX_SHIFT:-MAX_SHIFT, MAX_SHIFT:-MAX_SHIFT].astype(np.float32)
    res = cv2.matchTemplate(b.astype(np.float32), template, cv2.TM_CCOEFF_NORMED)
    return float(res.max())


boxes = detect_stamps(img)
stamps = [crop_stamp(gray, b) for b in boxes]

pair_scores = {(i, j): similarity(stamps[i], stamps[j])
               for i, j in itertools.combinations(range(len(stamps)), 2)}
scores = np.array(list(pair_scores.values()))

print(f"Stamps detected: {len(stamps)}")
print(f"Similarity index (mean pairwise ZNCC): {scores.mean():.4f}")
print(f"  min {scores.min():.4f}  max {scores.max():.4f}  std {scores.std():.4f}")

i_min, j_min = min(pair_scores, key=pair_scores.get)
print(f"Least similar pair: stamp {i_min + 1} and {j_min + 1} "
      f"(row,col {divmod(i_min, COLS)[0] + 1},{divmod(i_min, COLS)[1] + 1} vs "
      f"{divmod(j_min, COLS)[0] + 1},{divmod(j_min, COLS)[1] + 1})")

per_stamp = np.zeros(len(stamps))
for (i, j), s in pair_scores.items():
    per_stamp[i] += s
    per_stamp[j] += s
per_stamp /= len(stamps) - 1
print("Per-stamp mean similarity to the others (rows top to bottom):")
print(np.array2string(per_stamp.reshape(ROWS, COLS), precision=4))


# ---- local anomaly detection (plate flaws, specks) -------------------------
ANOM_SIZE = (480, 564)
DEFECT_STAMP = 16           # stamp with the known plate flaw (1-based)


def normalise(a):
    core = a[100:-100, 100:-100]
    return (a - core.mean()) / core.std()


def align_to_reference(stamps_f, iterations=2):
    """Affine (ECC) alignment of all stamps to their pixel-wise median."""
    ref = np.median(stamps_f, axis=0)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6) 
    for _ in range(iterations):
        aligned = []
        for s in stamps_f:
            warp = np.eye(2, 3, dtype=np.float32)
            _, warp = cv2.findTransformECC(cv2.GaussianBlur(ref, (0, 0), 2), cv2.GaussianBlur(s, (0, 0), 2),
                                           warp, cv2.MOTION_AFFINE, criteria, None, 5)
            aligned.append(cv2.warpAffine(s, warp, ANOM_SIZE, flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
                                          borderMode=cv2.BORDER_REPLICATE))
        ref = np.median(aligned, axis=0)
    return aligned, ref


stamps_f = [normalise(cv2.resize(gray[y:y + h, x:x + w], ANOM_SIZE, interpolation=cv2.INTER_AREA).astype(np.float32))
            for x, y, w, h in boxes]
aligned, ref = align_to_reference(stamps_f)
diffs = [cv2.GaussianBlur(a - ref, (0, 0), 1.5) for a in aligned]
sigma = np.median([np.abs(d[30:-30, 30:-30]) for d in diffs]) * 1.4826   # robust noise level

# location of the known flaw: brightest deviation in the left strip, mid height, of the reference stamp
d_ref = diffs[DEFECT_STAMP - 1]
strip = d_ref[200:420, :60]
fy, fx = np.unravel_index(np.argmax(strip), strip.shape)
fy += 200
print(f"\nKnown flaw on stamp {DEFECT_STAMP} at x={fx}, y={fy} (of {ANOM_SIZE}), strength {d_ref[fy, fx] / sigma:.0f} sigma")

TOP_N = 10
SUPPRESS_RADIUS = 20        # px; peaks closer than this count as one deviation
EDGE_MARGIN = 50           # px; left/right strip ignored (neighbouring stamp / crop edge)


def top_deviations(d, n=TOP_N):
    """Strongest local deviations as (x, y, strength in sigma, lighter?) – borders are ignored."""
    m = np.abs(d).copy()
    m[:25] = 0
    m[-25:] = 0
    m[:, :EDGE_MARGIN] = 0
    m[:, -EDGE_MARGIN:] = 0
    found = []
    for _ in range(n):
        y, x = np.unravel_index(np.argmax(m), m.shape)
        found.append((int(x), int(y), float(m[y, x] / sigma), bool(d[y, x] > 0)))
        cv2.circle(m, (x, y), SUPPRESS_RADIUS, 0, -1)
    return found


print(f"\nTop {TOP_N} deviations per stamp (strength in sigma, x/y in {ANOM_SIZE[0]}x{ANOM_SIZE[1]} stamp coordinates):")
tiles = []
for n, d in enumerate(diffs, 1):
    devs = top_deviations(d)
    print(f"  stamp {n:2d}: " + " | ".join(f"{s:5.1f} ({x:3d},{y:3d}) {'L' if light else 'D'}"
                                           for x, y, s, light in devs))
    tile = cv2.cvtColor(np.clip(128 + aligned[n - 1] * 40, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for rank, (x, y, s, light) in enumerate(devs, 1):
        color = (0, 0, 255) if light else (255, 0, 0)   # red = lighter than reference, blue = darker
        cv2.circle(tile, (x, y), 14, color, 2)
        cv2.putText(tile, str(rank), (x + 16, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    cv2.putText(tile, f"#{n}", (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 160, 0), 2)
    tiles.append(tile)
montage = np.vstack([np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
cv2.imwrite(str(IMG_PATH.with_name(IMG_PATH.stem + "_anomalies.png")), montage)

vis = img.copy()
for n, box in enumerate(boxes, 1):
    x, y, w, h = box
    cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(vis, str(n), (x + 5, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
cv2.imwrite(str(IMG_PATH.with_name(IMG_PATH.stem + "_detected.png")), vis)

cv2.namedWindow("Detected stamps", cv2.WINDOW_NORMAL)   # makes the window resizable
cv2.imshow("Detected stamps", vis)
cv2.waitKey(0)
cv2.destroyAllWindows()

save_stamps_by_field(img, boxes, IMG_PATH.parent)