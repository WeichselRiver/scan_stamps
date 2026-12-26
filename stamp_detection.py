from pathlib import Path

import cv2

ROWS, COLS = 2, 2
DETECT_SCALE = 1          # detection runs on a downscaled copy


def load_image(path):
    """Read the scan and return (color image, grayscale image)."""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(f"could not read image: {path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def detect_stamps(img):
    """Locate stamps by their printing ink (bluish in Lab b) so perforation teeth/shadows on the paper are ignored."""
    small = cv2.resize(img, None, fx=DETECT_SCALE, fy=DETECT_SCALE, interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[:, :, 2], (0, 0), 2 * DETECT_SCALE)
    _, mask = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = max(3, int(round(15 * DETECT_SCALE)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # stamps are the large, roughly 0.85:1 (w:h) ink blobs; labels and specks are smaller or flatter
    big = [c for c in contours if cv2.contourArea(c) > 0.5 * max(cv2.contourArea(c2) for c2 in contours)] if contours else []
    boxes = [cv2.boundingRect(c) for c in big]
    boxes = [b for b in boxes if b[2] > 80 * DETECT_SCALE and b[3] > 100 * DETECT_SCALE and 0.7 < b[2] / b[3] < 1.0]
    if len(boxes) != ROWS * COLS:
        raise RuntimeError(f"expected {ROWS * COLS} stamps, found {len(boxes)}")
    # sort into grid: rows by y, then columns by x inside each row
    boxes.sort(key=lambda b: b[1] + b[3] / 2)
    ordered = []
    for r in range(ROWS):
        ordered.extend(sorted(boxes[r * COLS:(r + 1) * COLS], key=lambda b: b[0]))
    return [tuple(int(round(v / DETECT_SCALE)) for v in b) for b in ordered]


def save_stamps_by_field(img, boxes, out_dir):
    """Show each stamp's position, ask for its field number and save it to out_dir/<field>/<field>_NNN.png."""
    out_dir = Path(out_dir)
    window = "Stamp position"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    for n, (x, y, w, h) in enumerate(boxes, 1):
        overlay = img.copy()
        for bx, by, bw, bh in boxes:
            cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
        cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 8)
        cv2.putText(overlay, str(n), (x + 10, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 4)
        cv2.imshow(window, overlay)
        cv2.waitKey(1)
        if n == 1:
            _, _, win_w, win_h = cv2.getWindowImageRect(window)
            cv2.resizeWindow(window, win_w * 2, win_h * 2)
        row, col = divmod(n - 1, COLS)
        print(f"Stamp {n}/{len(boxes)} (row {row + 1}, col {col + 1}) at x={x}, y={y}, {w}x{h}")
        field = ""
        while not field:
            field = input("  Field number: ").strip()
        folder = out_dir / field
        folder.mkdir(parents=True, exist_ok=True)
        index = len(list(folder.glob(f"{field}_*.png"))) + 1
        cv2.imwrite(str(folder / f"{field}_{index:03d}.png"), img[y:y + h, x:x + w])
        print(f"  saved {folder / f'{field}_{index:03d}.png'}")
    cv2.destroyWindow(window)

if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "C:\\Daten\\Briefmarken\\AMPost\\AmPost_Mn1_OL1.png"
    img, gray = load_image(path)
    boxes = detect_stamps(img)
    save_stamps_by_field(img, boxes, Path(path).parent)
