"""Shared helpers for the training scripts."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detection_local as det  # noqa: E402
import reading_main as rd  # noqa: E402
from reading_pose import box_squash, row_tilt, unified_angle  # noqa: E402,F401

CLASSES = ["reading", "test"]
# settings for the current (OpenCV) reader, as in main.METERS
LAYOUTS = {
    "4-dial": {"dials": 4, "first_ccw": False, "hub_centre": False},
    "5-dial": {"dials": 5, "first_ccw": True, "hub_centre": True},
}


def load_annotations(dataset):
    """annotations.json, with each reading dial's order worked out again (the
    stored one is whatever the annotator's rule was when the photo was saved)."""
    ann = json.loads((Path(dataset) / "annotations.json").read_text())
    for e in ann.values():
        assign_order(e)
    return ann


def assign_order(entry):
    """Reading order of the reading dials, as in the annotator and
    reading_pose.order_dials: top row right -> left, lower rows left -> right."""
    reading = [d for d in entry["dials"] if d["cls"] == "reading"]
    for d in entry["dials"]:
        d["order"] = None
    pts = [((d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2, d["box"][3] - d["box"][1])
           for d in reading]
    rows = det.group_rows(pts)
    ordered = []
    for k, row in enumerate(rows):
        ordered += sorted(row, key=lambda i: pts[i][0], reverse=(k == 0))
    for n, i in enumerate(ordered):
        reading[i]["order"] = n


def location(entry):
    """The folder a photo came from: photos from one meter visit stay together."""
    return "/".join(entry["source"].replace("\\", "/").split("/")[:-1])


# Whole locations are held out, so scores reflect meters the model never saw.
# Chosen for balance: each split has both meter types, and the test set includes
# two locations with spreadsheet readings (Sherman, Spring C-More).
HELD_OUT = {
    "Spring 26 Gas Meter Sample Images/4-dial/Sherman Laboratory": "test",
    "Fall 2026 Gas Meter Images/4-dial/Kahawai": "test",
    "Spring 26 Gas Meter Sample Images/5-dial/C-More": "test",
    "Spring 26 Gas Meter Sample Images/5-dial/Hale Wainani I": "test",
    "Spring 26 Gas Meter Sample Images/4-dial/Agricultural Science Building 2": "val",
    "Spring 26 Gas Meter Sample Images/5-dial/Hale Aloha Lokelani": "val",
    "Spring 26 Gas Meter Sample Images/5-dial/Art Building": "val",
}


def split_of(loc):
    """train / val / test for a location. Unlisted (new) locations go to train,
    except that a stable hash sends about 1 in 6 new ones to val."""
    if loc in HELD_OUT:
        return HELD_OUT[loc]
    h = int(hashlib.sha1(loc.encode()).hexdigest()[:8], 16)
    return "val" if h % 6 == 0 and not loc.startswith(("Spring 26", "Fall 2026")) else "train"


def dial_centre(d):
    """Centre of the dial's printed number ring: the aligned ring ("face") if
    there is one, else the box centre (same default as the annotator)."""
    if d.get("face"):
        return d["face"][:2]
    x1, y1, x2, y2 = d["box"]
    return [(x1 + x2) / 2, (y1 + y2) / 2]


def ring_squash(d):
    """Height / width of the ring as set in the annotator: face is [cx, cy, r]
    (a circle) or [cx, cy, rx, ry] (an oval)."""
    f = d.get("face")
    return f[3] / f[2] if f and len(f) > 3 and f[2] > 0 else 1.0


FACE_MAX_OFFSET = 0.08  # a fitted circle further than this (x box side) from the box centre is ignored


def fit_face(img, box):
    """Starting guess for the dial ring: [cx, cy, r] in image pixels, from the
    circle the current reader finds in the box (rd._calibrate), or the box's
    centre and a typical radius when that fails or lands far off."""
    import contextlib
    import io
    import cv2
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    side = max(x2 - x1, y2 - y1)
    bc = [(x1 + x2) / 2, (y1 + y2) / 2]
    default = [bc[0], bc[1], 0.42 * side]
    crop = img[max(0, y1):y2, max(0, x1):x2]
    if crop.size == 0:
        return default
    s = crop.shape[1] / rd.CROP_SIZE
    with contextlib.redirect_stdout(io.StringIO()):
        c = rd._calibrate(cv2.resize(crop, (rd.CROP_SIZE, max(1, round(crop.shape[0] / s)))))
    if not c:
        return default
    cx, cy = max(0, x1) + c[0] * s, max(0, y1) + c[1] * s
    if ((cx - bc[0]) ** 2 + (cy - bc[1]) ** 2) ** 0.5 > FACE_MAX_OFFSET * side:
        return default
    return [cx, cy, c[2] * s]


def photo_tilt(entry):
    """The photo's rotation in degrees: the one set by hand in the annotator
    (entry["tilt"]), else the automatic one from the top row of reading dials."""
    if entry.get("tilt") is not None:
        return float(entry["tilt"])
    return row_tilt([d["box"] for d in entry["dials"] if d["cls"] == "reading"])


def digits_from_annotation(entry, centre="ring", oval="hand"):
    """The reading the annotated dots give (left -> right), same rule as the tool.
    Needles are measured from the dial ring's centre to the tip (centre="hub":
    from the blue dot instead, the old way). The ring's oval shape is the one
    set by hand (oval="hand"), guessed from the box like at runtime ("box"), or
    ignored ("circle"). None when a reading dial's needle is marked hidden (the
    dots can't say)."""
    squash = {"hand": ring_squash, "box": lambda d: box_squash(d["box"]), "circle": lambda d: 1.0}[oval]
    reading = [d for d in entry["dials"] if d["cls"] == "reading"]
    if any(d.get("hidden") for d in reading):
        return None
    dials = sorted((d for d in reading if d.get("pivot")), key=lambda d: d["order"])
    if not dials:
        return None
    tilt = photo_tilt(entry)
    angles = [unified_angle(d["pivot"] if centre == "hub" else dial_centre(d), d["tip"],
                            d["order"], entry["meter"], tilt + d.get("turn", 0.0), squash(d)) for d in dials]
    return list(reversed(rd._digits_from_angles(angles)))


def angle_diff(a, b):
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)
