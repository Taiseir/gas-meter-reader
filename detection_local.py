"""
detection_local.py - dial detection using our own YOLO model, on this machine.

Finds the meter dials with a local YOLO model. No API key, no internet.
"""

import math
import os
from pathlib import Path

import cv2

_HERE = Path(__file__).resolve().parent
_BUNDLED = _HERE / "models" / "best.pt"
DEFAULT_MODEL_PATH = _BUNDLED if _BUNDLED.exists() else (
    Path.home() / "runs" / "detect" / "gm" / "v1" / "weights" / "best.pt")
MODEL_PATH = Path(os.environ.get("GM_MODEL_PATH", DEFAULT_MODEL_PATH))

CONFIDENCE = 0.40
BOX_PAD = 0.03

DEBUG_DIR = Path(__file__).resolve().parent / "debug_detection"

_model = None


def _save_debug(name, img):
    DEBUG_DIR.mkdir(exist_ok=True)
    path = DEBUG_DIR / name
    cv2.imwrite(str(path), img)
    return f"{DEBUG_DIR.name}/{name}"


def _load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No model at {MODEL_PATH}. Set GM_MODEL_PATH to an existing best.pt."
            )
        from ultralytics import YOLO
        print(f"      Loading model: {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
    return _model


def _build_boxes(result, img_w, img_h, pad=BOX_PAD):
    boxes = []
    for b in result.boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
        conf = float(b.conf[0])
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        side = max(x2 - x1, y2 - y1) * (1.0 + 2.0 * pad)
        half = side / 2.0
        nx1 = int(max(0, cx - half))
        ny1 = int(max(0, cy - half))
        nx2 = int(min(img_w, cx + half))
        ny2 = int(min(img_h, cy + half))
        boxes.append({"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2,
                      "cx": cx, "cy": cy, "conf": conf,
                      "w": nx2 - nx1, "h": ny2 - ny1})
    return boxes


ROW_GAP = 0.70     # a dial further than this x its height from its row's line starts a new row
MAX_ROW_TILT = 20.0  # degrees; a steeper top row is more likely mis-grouped than tilted


def group_rows(pts, mult=ROW_GAP):
    """Group dials into rows. pts: [(cx, cy, h)]. Returns rows as lists of
    indices, top row first.

    On a tilted photo the dials of one row sit on a slanted line, so the lowest
    dial of the top row can be about as low as the highest dial of the row
    below. Comparing each dial with the previous one (the old rule) then chained
    a bottom-row dial into the top row. Instead: group by distance from the
    row's mean height, take the slope of the top row, level the photo by that
    slope and group again."""
    def chain(ys):
        rows = []
        for i in sorted(range(len(pts)), key=lambda i: ys[i]):
            if rows:
                row = rows[-1]
                mean_y = sum(ys[j] for j in row) / len(row)
                mean_h = (sum(pts[j][2] for j in row) / len(row) + pts[i][2]) / 2
                if abs(ys[i] - mean_y) <= mult * mean_h:
                    row.append(i)
                    continue
            rows.append([i])
        return rows

    if not pts:
        return []
    ys = [p[1] for p in pts]
    rows = chain(ys)
    slope = _slope([pts[i] for i in rows[0]])
    if slope:
        x0 = sum(p[0] for p in pts) / len(pts)
        ys = [p[1] - slope * (p[0] - x0) for p in pts]
        rows = chain(ys)
    return sorted(rows, key=lambda r: sum(ys[i] for i in r) / len(r))


def _slope(row):
    """Least-squares slope (dy/dx) of dial centres [(cx, cy, ...)]; 0 when it
    can't be told or is steeper than MAX_ROW_TILT."""
    if len(row) < 2:
        return 0.0
    mx = sum(p[0] for p in row) / len(row)
    my = sum(p[1] for p in row) / len(row)
    sxx = sum((p[0] - mx) ** 2 for p in row)
    if sxx == 0:
        return 0.0
    s = sum((p[0] - mx) * (p[1] - my) for p in row) / sxx
    return s if abs(math.degrees(math.atan(s))) <= MAX_ROW_TILT else 0.0


def _cluster_rows(boxes, height_multiplier=ROW_GAP):
    pts = [((b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2, b["y2"] - b["y1"]) for b in boxes]
    rows = [[boxes[i] for i in r] for r in group_rows(pts, height_multiplier)]
    return [sorted(row, key=lambda b: (b["x1"] + b["x2"]) / 2) for row in rows]


def _select_meter_dials(rows, expected_gauges):
    # Reading dials are the top row, returned right -> left (1,000 place first),
    # the order reading_main expects. On a 5-dial meter the 10,000,000 dial sits
    # bottom-left, so extra dials come from the bottom row, left first. The rest
    # of the bottom row holds test dials ("half foot", "five feet") that are not
    # part of the reading.
    if not rows:
        return []
    selected = sorted(rows[0], key=lambda b: (b["x1"] + b["x2"]) / 2, reverse=True)
    if len(rows) > 1 and len(selected) < expected_gauges:
        bottom_row = sorted(rows[1], key=lambda b: (b["x1"] + b["x2"]) / 2)
        selected.extend(bottom_row[:expected_gauges - len(selected)])
    return selected


def _save_debug_image(image, boxes, selected):
    vis = image.copy()
    for b in boxes:
        cv2.rectangle(vis, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (160, 160, 160), 1)
    for i, b in enumerate(selected):
        cv2.rectangle(vis, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 220, 0), 2)
        cv2.putText(vis, f"D{i+1}", (b["x1"] + 4, b["y1"] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
    out = _save_debug("debug_detections.png", vis)
    print(f"      Saved: {out}")


def d_main(image_path, expected_gauges=5, debug=False):
    from image_io import load_image
    image = load_image(image_path)  # JPG, PNG or HEIC, upright
    h, w = image.shape[:2]
    print(f"      Image: {image_path}  ({w}x{h})")

    model = _load_model()
    result = model.predict(source=image, conf=CONFIDENCE, verbose=False)[0]

    boxes = _build_boxes(result, w, h)
    print(f"      Detected {len(boxes)} dial(s) at conf >= {CONFIDENCE}")
    if not boxes:
        print("      Nothing found. Try lowering CONFIDENCE.")
        return []

    rows = _cluster_rows(boxes)
    print(f"      Clustered into {len(rows)} row(s): {[len(r) for r in rows]}")

    selected = _select_meter_dials(rows, expected_gauges)
    print(f"\n      Selected {len(selected)} dial(s) (top row right -> left, then bottom-left):")
    for i, b in enumerate(selected):
        print(f"        Dial {i+1}: cx={b['cx']:.0f} cy={b['cy']:.0f} "
              f"box=[{b['x1']},{b['y1']} -> {b['x2']},{b['y2']}] conf={b['conf']:.2f}")

    if len(selected) != expected_gauges:
        print(f"      Warning: expected {expected_gauges}, selected {len(selected)}. "
              "Dial count differs between meters - check EXPECTED_GAUGES.")

    if debug:
        _save_debug_image(image, boxes, selected)

    cropped = []
    for i, b in enumerate(selected):
        crop = image[b["y1"]:b["y2"], b["x1"]:b["x2"]]
        if crop.size == 0:
            print(f"      Dial {i+1} crop is empty - skipping.")
            continue
        cropped.append(crop)
        if debug:
            out = _save_debug(f"debug_crop_{i+1}.png", crop)
            print(f"      Saved: {out}")

    print(f"\n      Returning {len(cropped)} cropped dial(s).")
    return cropped


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python detection_local.py <image> [expected_gauges]")
        raise SystemExit(1)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    d_main(sys.argv[1], expected_gauges=n, debug=True)
