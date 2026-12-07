"""detection_local.py - find the meter dials with our own YOLO model, offline."""

import math
import os
from pathlib import Path

import cv2

# Where the YOLO model file is: models/best.pt in this project, unless the
# GM_MODEL_PATH environment variable points somewhere else.
_HERE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("GM_MODEL_PATH", _HERE / "models" / "best.pt"))

# CONFIDENCE: YOLO's boxes below this score (0-1) are ignored as probably not a dial.
# BOX_PAD: each box is made 3% bigger on every side so the dial's edge isn't cut off.
CONFIDENCE = 0.40
BOX_PAD = 0.03

DEBUG_DIR = Path(__file__).resolve().parent / "debug_detection"

# The model is loaded on first use and then kept here (loading takes a few seconds)
_model = None


# Save a picture into debug_detection/ so you can look at what the detector did
def _save_debug(name, img):
    DEBUG_DIR.mkdir(exist_ok=True)
    path = DEBUG_DIR / name
    cv2.imwrite(str(path), img)
    return f"{DEBUG_DIR.name}/{name}"


def _load_model():
    # "global" lets this function change the module-level _model variable
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No model at {MODEL_PATH}. Set GM_MODEL_PATH to an existing best.pt."
            )
        # imported here, not at the top: ultralytics is slow to import
        from ultralytics import YOLO
        print(f"      Loading model: {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
    return _model


# Turn YOLO's raw boxes into dicts. Each box is made square (dials are round),
# a little bigger (pad), and kept inside the photo.
def _build_boxes(result, img_w, img_h, pad=BOX_PAD):
    boxes = []
    for b in result.boxes:
        # xyxy = the box's corners (x1, y1) top-left and (x2, y2) bottom-right, in pixels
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
    # chain(ys): go through the dials from top to bottom; a dial joins the current
    # row if it is close enough to the row's average height, else it starts a new row.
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
    # First pass on the plain heights, then a second pass on heights corrected for the tilt
    ys = [p[1] for p in pts]
    rows = chain(ys)
    slope = _slope([pts[i] for i in rows[0]])
    if slope:
        # "Level" the photo: subtract how much the top row's line rises or falls at each x
        x0 = sum(p[0] for p in pts) / len(pts)
        ys = [p[1] - slope * (p[0] - x0) for p in pts]
        rows = chain(ys)
    # top row first: sort the rows by their average (levelled) height
    return sorted(rows, key=lambda r: sum(ys[i] for i in r) / len(r))


def _slope(row):
    """Least-squares slope (dy/dx) of dial centres [(cx, cy, ...)]; 0 when it
    can't be told or is steeper than MAX_ROW_TILT."""
    if len(row) < 2:
        # A straight line fitted through the dial centres (least squares):
        # slope = sum((x - mean x)(y - mean y)) / sum((x - mean x)^2)
        return 0.0
    mx = sum(p[0] for p in row) / len(row)
    my = sum(p[1] for p in row) / len(row)
    sxx = sum((p[0] - mx) ** 2 for p in row)
    if sxx == 0:
        return 0.0
    s = sum((p[0] - mx) * (p[1] - my) for p in row) / sxx
    return s if abs(math.degrees(math.atan(s))) <= MAX_ROW_TILT else 0.0


def _cluster_rows(boxes, height_multiplier=ROW_GAP):
    # (centre x, centre y, height) for each box, grouped into rows, each row sorted left -> right
    pts = [((b["x1"] + b["x2"]) / 2, (b["y1"] + b["y2"]) / 2, b["y2"] - b["y1"]) for b in boxes]
    rows = [[boxes[i] for i in r] for r in group_rows(pts, height_multiplier)]
    return [sorted(row, key=lambda b: (b["x1"] + b["x2"]) / 2) for row in rows]


def _select_meter_dials(rows, expected_gauges):
    if not rows:
        return []
    # Top row, right to left: the 1,000 dial (top right) comes first
    selected = sorted(rows[0], key=lambda b: (b["x1"] + b["x2"]) / 2, reverse=True)
    if len(rows) > 1 and len(selected) < expected_gauges:
        # 5-dial meter: the extra dial is the leftmost one in the bottom row
        bottom_row = sorted(rows[1], key=lambda b: (b["x1"] + b["x2"]) / 2)
        selected.extend(bottom_row[:expected_gauges - len(selected)])
    return selected


def _save_debug_image(image, boxes, selected):
    # Grey boxes: everything YOLO found. Green boxes with D1, D2...: the dials used for the reading.
    vis = image.copy()
    for b in boxes:
        cv2.rectangle(vis, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (160, 160, 160), 1)
    for i, b in enumerate(selected):
        cv2.rectangle(vis, (b["x1"], b["y1"]), (b["x2"], b["y2"]), (0, 220, 0), 2)
        cv2.putText(vis, f"D{i+1}", (b["x1"] + 4, b["y1"] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
    out = _save_debug("debug_detections.png", vis)
    print(f"      Saved: {out}")


# ── The detector, start to finish ─────────────────────────────────────────────
# Returns a list of cropped dial images: D1 (1,000 place) first.
def d_main(image_path, expected_gauges=5, debug=False):
    from image_io import load_image
    image = load_image(image_path)  # JPG, PNG or HEIC, upright
    h, w = image.shape[:2]
    print(f"      Image: {image_path}  ({w}x{h})")

    # Step 1: run YOLO on the whole photo. [0] = the result for our one image.
    model = _load_model()
    result = model.predict(source=image, conf=CONFIDENCE, verbose=False)[0]

    # Step 2: tidy the boxes
    boxes = _build_boxes(result, w, h)
    print(f"      Detected {len(boxes)} dial(s) at conf >= {CONFIDENCE}")
    if not boxes:
        print("      Nothing found. Try lowering CONFIDENCE.")
        return []

    # Step 3: sort the boxes into rows (top row = the reading dials)
    rows = _cluster_rows(boxes)
    print(f"      Clustered into {len(rows)} row(s): {[len(r) for r in rows]}")

    # Step 4: pick the reading dials in reading order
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

    # Step 5: cut each dial out of the photo. image[y1:y2, x1:x2] is a slice of the
    # pixel array: rows first (y), then columns (x).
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


# Run this file on its own to test the detector on one photo:
#   python detection_local.py photo.jpg 5
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python detection_local.py <image> [expected_gauges]")
        raise SystemExit(1)
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    d_main(sys.argv[1], expected_gauges=n, debug=True)
