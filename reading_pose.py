"""
reading_pose.py - read a meter with the dial keypoint model.

One YOLO pose model (models/dial_pose.pt, trained with training/train.py) finds
every dial, says whether it is a reading dial or a test dial, and marks the
needle's pivot (hub) and tip and the centre of the printed number ring. The
needle angle is ring centre -> tip (on an angled photo the raised hub looks
shifted against the printed numbers). From there: each dial's counting
direction, unread needles filled in from their neighbours (resolve_angles) and
carry-aware digits as in reading_main. Needle angles are
measured from the dials' own "up", found from the slope of the dial row, so a
rotated photo still reads right.

The meter type follows from the reading dials found (meter_from_dials: 4, or 5
when the 5th is a confident one), unless one is given.
"""
import math
import os
from pathlib import Path

import cv2

import detection_local as det
import image_io
import reading_main as rd

_MODELS = Path(__file__).resolve().parent / "models"
MODEL_PATH = Path(os.environ.get("GM_POSE_MODEL", _MODELS / "dial_pose.pt"))
# Optional second model: re-finds pivot and tip on a zoomed crop of each dial,
# which is more precise than the whole-photo model when dials are small.
CROP_MODEL_PATH = Path(os.environ.get("GM_POSE_CROP_MODEL", _MODELS / "dial_pose_crop.pt"))
CROP_SIZE = 320        # crop model input, pixels
CROP_MARGIN = 1.4      # crop side = this x the dial box
CONFIDENCE = 0.40      # minimum box confidence
KPT_CONFIDENCE = 0.50  # below this the needle counts as unread (neighbours fill it in)
FIRST_CCW = {"4-dial": False, "5-dial": True}  # does the 1,000 dial turn counter-clockwise?
DIALS = {"4-dial": 4, "5-dial": 5}
# Meter type from the dials: a 5th reading dial (bottom-left, 10,000,000) counts
# only this sure. On held-out photos real ones scored >= 0.93; test dials taken
# for a reading dial on 4-dial meters scored 0.42-0.89 on 6 of 7 photos (0.99 once).
FIFTH_CONF = 0.90


def meter_from_dials(reading_dials):
    """'5-dial', '4-dial' or None (fewer than 4 reading dials), from the reading
    dials in reading order."""
    if len(reading_dials) >= 5 and reading_dials[4]["conf"] >= FIFTH_CONF:
        return "5-dial"
    return "4-dial" if len(reading_dials) >= 4 else None

_models = {}


def _load(path):
    if path not in _models:
        if not path.exists():
            raise FileNotFoundError(f"No pose model at {path}. Train one with training/train.py.")
        from ultralytics import YOLO
        _models[path] = YOLO(str(path))
    return _models[path]


def square_crop(img, box, margin=CROP_MARGIN, size=CROP_SIZE):
    """Square crop around a dial box, padded at the image edge, resized to size.
    Returns (crop, x0, y0, scale): an original point = (x0, y0) + crop point * scale."""
    x1, y1, x2, y2 = box
    side = max(x2 - x1, y2 - y1) * margin
    x0, y0 = (x1 + x2) / 2 - side / 2, (y1 + y2) / 2 - side / 2
    ix0, iy0, s = int(round(x0)), int(round(y0)), int(round(side))
    h, w = img.shape[:2]
    pad = max(0, -ix0, -iy0, ix0 + s - w, iy0 + s - h)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    crop = img[iy0 + pad:iy0 + pad + s, ix0 + pad:ix0 + pad + s]
    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA if s > size else cv2.INTER_CUBIC), \
        ix0, iy0, s / size


def _refine(img, dials):
    """Re-find pivot and tip of each dial on a zoomed crop (if the crop model exists)."""
    if not CROP_MODEL_PATH.exists() or not dials:
        return
    crops = [square_crop(img, (d["x1"], d["y1"], d["x2"], d["y2"])) for d in dials]
    results = _load(CROP_MODEL_PATH).predict(source=[c[0] for c in crops], imgsz=CROP_SIZE,
                                            conf=0.25, verbose=False)
    for d, (_, x0, y0, s), r in zip(dials, crops, results):
        if r.keypoints is None or not len(r.boxes):
            continue
        best = int(r.boxes.conf.argmax())
        pts = [[x0 + x * s, y0 + y * s] for x, y in r.keypoints.xy[best].tolist()]
        d["pivot"], d["tip"] = pts[0], pts[1]
        if len(pts) > 2:
            d["face"] = pts[2]
        if r.keypoints.conf is not None:
            d["kconf"] = float(r.keypoints.conf[best][:2].min())
        d["refined"] = True


def row_tilt(boxes):
    """How far the photo is rotated, from the top row of reading dials.

    boxes: (x1, y1, x2, y2) of the reading dials. The dials of one row sit on a
    level line on the meter, so the slope of their centres in the photo is the
    photo's rotation (degrees, clockwise positive = the row drops to the right).
    Rows as in detection_local.group_rows (the annotator has the same rule).
    0 when the top row has < 2 dials or slopes more than MAX_ROW_TILT.
    """
    pts = [((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1) for x1, y1, x2, y2 in boxes]
    rows = det.group_rows(pts)
    if not rows:
        return 0.0
    return math.degrees(math.atan(det._slope([pts[i] for i in rows[0]])))


def unified_angle(pivot, tip, order, meter, tilt=0.0, squash=1.0):
    """Needle angle (0-360) along the dial's own counting direction.
    tilt: the photo's rotation (row_tilt), taken off so 0 is the dial's own top.
    squash: height / width of the number ring as it looks in the photo (an
    angled photo shows the round face as an oval). The oval is stretched back
    to a circle first, otherwise numbers bunched up at its flat sides read
    wrong."""
    t = math.radians(tilt)
    dx, dy = tip[0] - pivot[0], tip[1] - pivot[1]
    u = dx * math.cos(t) + dy * math.sin(t)            # along the dial's own right
    w = (-dx * math.sin(t) + dy * math.cos(t)) / squash  # along the dial's own down
    ang = rd._relative_angle(math.degrees(math.atan2(u, -w)) % 360.0)
    ccw = (order % 2 == 1) != FIRST_CCW[meter]
    return rd._to_unified_cw(ang, ccw)


OVAL_FROM_BOX = True    # take the ring's oval shape from the dial box's height / width
MAX_SQUASH = 1.6        # beyond this (or 1/this) the box is more likely wrong than the face that flat


def box_squash(box):
    """Height / width of a dial box, as the guess for how oval its face looks
    (the model marks the ring centre, not its shape). 1 when OVAL_FROM_BOX is off."""
    x1, y1, x2, y2 = box
    if not OVAL_FROM_BOX or x2 <= x1 or y2 <= y1:
        return 1.0
    return min(max((y2 - y1) / (x2 - x1), 1 / MAX_SQUASH), MAX_SQUASH)


def resolve_angles(angles):
    """Fill in dials whose needle couldn't be read (None) so they agree with
    their neighbours; read needles are kept as they are.

    Unlike reading_main._resolve_dials, a read needle is never turned 180°:
    that guess is for the OpenCV reader, which can mistake the needle's tail for
    its tip. The model marks tip and hub separately, and neighbouring dials
    often disagree a little (gear play, camera angle), which made the cheap
    flip "correct" right needles by 5 digits."""
    if None not in angles:
        return list(angles)
    grid = [float(a) for a in range(0, 360, 2)]
    options = [grid if a is None else [a] for a in angles]
    cost, back = [0.0] * len(options[0]), []
    for i in range(1, len(options)):
        new_cost, links = [], []
        for ang in options[i]:
            totals = [cost[j] + rd._pair_cost(options[i - 1][j], ang) for j in range(len(options[i - 1]))]
            j = min(range(len(totals)), key=totals.__getitem__)
            new_cost.append(totals[j])
            links.append(j)
        cost, back = new_cost, back + [links]
    k = min(range(len(cost)), key=cost.__getitem__)
    chosen = [options[-1][k]]
    for i in range(len(options) - 1, 0, -1):
        k = back[i - 1][k]
        chosen.append(options[i - 1][k])
    return list(reversed(chosen))


def order_dials(dials):
    """Reading order: top row right -> left (1,000 place first), then lower
    rows left -> right (the 10,000,000 dial sits bottom-left)."""
    if not dials:
        return []
    rows = det._cluster_rows(dials)
    ordered = sorted(rows[0], key=lambda b: b["cx"], reverse=True)
    for row in rows[1:]:
        ordered += sorted(row, key=lambda b: b["cx"])
    return ordered


def detect(image):
    """All dials in an image (path or BGR array): list of dicts with box, class,
    confidence, pivot, tip and keypoint confidence."""
    res = _load(MODEL_PATH).predict(source=image, conf=CONFIDENCE, verbose=False)[0]
    out = []
    kxy = res.keypoints.xy.tolist() if res.keypoints is not None else []
    kconf = res.keypoints.conf.tolist() if res.keypoints is not None and res.keypoints.conf is not None else []
    for i, b in enumerate(res.boxes):
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
                    "cls": res.names[int(b.cls[0])], "conf": float(b.conf[0]),
                    "pivot": kxy[i][0] if kxy else None, "tip": kxy[i][1] if kxy else None,
                    # centre of the printed number ring (3rd keypoint); older
                    # two-keypoint models fall back to the box centre
                    "face": kxy[i][2] if kxy and len(kxy[i]) > 2 else [(x1 + x2) / 2, (y1 + y2) / 2],
                    "kconf": min(kconf[i][:2]) if kconf else 1.0})
    return out


def load_image(image):
    """BGR image from a path (JPG, PNG or HEIC) or an image already loaded."""
    return image if hasattr(image, "shape") else image_io.load_image(image)


def find_dials(img, meter=None):
    """Model step: (meter, reading dials in order with pivot/tip/face/kconf, all
    dials found, photo tilt)."""
    found = detect(img)
    reading_dials = order_dials([d for d in found if d["cls"] == "reading"])
    if meter is None:
        meter = meter_from_dials(reading_dials) or "4-dial"
    reading_dials = reading_dials[:DIALS[meter]]
    _refine(img, reading_dials)
    tilt = row_tilt([(d["x1"], d["y1"], d["x2"], d["y2"]) for d in reading_dials]) if reading_dials else 0.0
    return meter, reading_dials, found, tilt


def needle_angles(dials, meter, tilt):
    """Unified angle of each dial (None where the needle wasn't read)."""
    angles = []
    for i, d in enumerate(dials):
        ok = d["pivot"] is not None and d["tip"] is not None and d["kconf"] >= KPT_CONFIDENCE
        # measured from the centre of the printed ring, not the hub: on an angled
        # photo the raised hub looks shifted, the printed numbers don't
        squash = box_squash((d["x1"], d["y1"], d["x2"], d["y2"]))
        angles.append(unified_angle(d["face"], d["tip"], i, meter, tilt, squash) if ok else None)
        d["angle"] = angles[-1]
    return angles


def digits_of(angles):
    """Digits right -> left and the reading, unread needles filled in from their neighbours."""
    digits = rd._digits_from_angles(resolve_angles(angles))
    return digits, sum(dg * 1000 * 10 ** i for i, dg in enumerate(digits))


def read_pose(image, meter=None, debug=False, adjust=None):
    """Read one photo. Returns a dict: reading (int or None), digits (left -> right),
    meter, dials (the reading dials in order, 1,000 place first).
    adjust(img, dials, tilt): optional step that may change each dial's tip and
    kconf before the angles are taken (reading_combined uses it)."""
    img = load_image(image)
    meter, reading_dials, found, tilt = find_dials(img, meter)
    if not reading_dials:
        return {"reading": None, "digits": [], "meter": meter, "dials": [], "found": found}
    if adjust is not None:
        adjust(img, reading_dials, tilt)
    digits, reading = digits_of(needle_angles(reading_dials, meter, tilt))

    result = {"reading": int(reading), "digits": list(reversed(digits)), "meter": meter,
              "dials": reading_dials, "found": found, "tilt": tilt}
    if debug:
        rd._save_debug("pose_reading.png", annotate(img, result, [f"{int(reading):,} cubic feet  ({meter})"]))
    return result


GREEN, ORANGE, YELLOW, RED, BLUE, MAGENTA, GREY = ((0, 200, 0), (0, 140, 255), (0, 214, 255), (60, 60, 255),
                                                   (255, 215, 63), (255, 0, 255), (170, 170, 170))


def annotate(img, result=None, lines=(), max_side=1600, good=True):
    """A copy of the photo, cropped to the dials, with what the model saw drawn on it:
    reading dials (green boxes, D1 = 1,000 place) and test dials (orange), each
    reading dial's ring centre (yellow cross), needle from there to the tip (red
    dot, magenta line), hub (blue dot), the dial's 0 direction (grey, follows the
    photo tilt) and its digit and needle value; `lines` go in a banner on top
    (green if good, else red). Without a result, the whole photo with the banner."""
    found = result["found"] if result else []
    H, W = img.shape[:2]
    if found:
        x1 = min(d["x1"] for d in found)
        y1 = min(d["y1"] for d in found)
        x2 = max(d["x2"] for d in found)
        y2 = max(d["y2"] for d in found)
        pad = 0.25 * max(x2 - x1, y2 - y1)
        x1, y1 = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        x2, y2 = min(W, int(x2 + pad)), min(H, int(y2 + pad))
    else:
        x1, y1, x2, y2 = 0, 0, W, H
    out = img[y1:y2, x1:x2].copy()
    u = max(out.shape[:2]) / 1000.0  # drawing size unit
    th = max(1, round(2 * u))

    def P(p):
        return int(round(p[0] - x1)), int(round(p[1] - y1))

    for d in found:
        cv2.rectangle(out, P((d["x1"], d["y1"])), P((d["x2"], d["y2"])),
                      GREEN if d["cls"] == "reading" else ORANGE, th)
    if result:
        n = len(result["dials"])
        tilt = math.radians(result.get("tilt", 0.0))
        for i, d in enumerate(result["dials"]):
            side = max(d["x2"] - d["x1"], d["y2"] - d["y1"])
            c = d["face"]
            zero = (c[0] + 0.45 * side * math.sin(tilt), c[1] - 0.45 * side * math.cos(tilt))
            cv2.line(out, P(c), P(zero), GREY, th)
            if d.get("tip") is not None and d.get("angle") is not None:
                cv2.line(out, P(c), P(d["tip"]), MAGENTA, th)
                cv2.circle(out, P(d["tip"]), 3 * th, RED, -1)
            if d.get("pivot") is not None:
                cv2.circle(out, P(d["pivot"]), 3 * th, BLUE, -1)
            cv2.drawMarker(out, P(c), YELLOW, cv2.MARKER_CROSS, 8 * th, th)
            digit = result["digits"][n - 1 - i] if len(result["digits"]) == n else "?"
            value = f"{d['angle'] / 36.0:.1f}" if d.get("angle") is not None else "filled in"
            label = f"D{i + 1}: {digit} ({value})"
            # fit the label to the dial's width, on a dark strip just above the box
            box_w = (d["x2"] - d["x1"]) * 0.95
            scale = 0.9 * u
            (tw, tht), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
            if tw > box_w:
                scale *= box_w / tw
                (tw, tht), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
            bx, by = P((d["x1"], d["y1"]))
            cv2.rectangle(out, (bx, by - tht - base - 2 * th), (bx + tw + 2 * th, by), (20, 20, 20), -1)
            cv2.putText(out, label, (bx + th, by - base - th), cv2.FONT_HERSHEY_SIMPLEX, scale, GREEN, th,
                        cv2.LINE_AA)

    s = min(1.0, max_side / max(out.shape[:2]))
    if s < 1:
        out = cv2.resize(out, (round(out.shape[1] * s), round(out.shape[0] * s)), interpolation=cv2.INTER_AREA)
    if lines:
        line_h = 34
        top = cv2.copyMakeBorder(out, line_h * len(lines) + 12, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
        for k, text in enumerate(lines):
            col = (255, 255, 255) if k else (GREEN if good else RED)
            cv2.putText(top, text, (10, 30 + line_h * k), cv2.FONT_HERSHEY_SIMPLEX, 0.85 if k else 1.0,
                        col, 2 if not k else 1, cv2.LINE_AA)
        out = top
    return out


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        r = read_pose(Path(p), debug=True)
        print(f"{Path(p).name}: {r['meter']}  {''.join(map(str, r['digits']))}  "
              f"({r['reading']:,} cubic feet)" if r["reading"] is not None else f"{p}: no dials")
