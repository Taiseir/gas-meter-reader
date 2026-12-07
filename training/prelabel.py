"""
training/prelabel.py - make starting annotations for the dial keypoint model.

usage: python training/prelabel.py SOURCE OUT [--truth readings.xlsx ...]

Copies each photo into OUT/images/ and marks its dials with the old reader in
OUT/annotations.json, ready to check in annotate.py. Photos already done are skipped.
"""
import argparse
import contextlib
import io
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# Add the project folder to sys.path so the readers can be imported from training/
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import detection_local as det  # noqa: E402
import reading_main as rd      # noqa: E402
from common import fit_face    # noqa: E402

# Photos are shrunk to at most MAX_SIDE px on their long side: plenty for the dials, much less disk space
MAX_SIDE = 2048
EXTS = {".jpg", ".jpeg", ".png", ".heic"}
TIP_FRAC = 0.75  # where along the needle to place the tip guess (fraction of radius)

# same layouts as main.METERS
LAYOUTS = {
    "4-dial": {"dials": 4, "first_ccw": False, "hub_centre": False},
    "5-dial": {"dials": 5, "first_ccw": True, "hub_centre": True},
}


# The meter type comes from a folder in the photo's path named "4-dial" or "5-dial"
def meter_type(path):
    for part in path.parts:
        if part.lower() in LAYOUTS:
            return part.lower()
    return None


def safe_name(path, source):
    # One flat file name from the photo's folders, e.g. 5-dial/C-More/IMG_0752.HEIC ->
    # 5-dial__C-More__IMG_0752.jpg; characters other than letters, digits, _ . - become _
    rel = path.relative_to(source).with_suffix("")
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", "__".join(rel.parts)) + ".jpg"


def load_upright(path):
    # Open the photo upright (exif_transpose) and shrink it; HEIC needs pillow-heif
    if path.suffix.lower() == ".heic":
        import pillow_heif
        pillow_heif.register_heif_opener()
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    return img


def read_truth(xlsx_paths):
    """{image stem: [digits left -> right, all 5 columns]} where the row is consistent."""
    import openpyxl
    truth = {}
    for xp in xlsx_paths:
        wb = openpyxl.load_workbook(xp, read_only=True, data_only=True)
        # Each spreadsheet row: photo name, ?, five dial digits (columns 3-7), final reading (column 8)
        for ws in wb.worksheets:
            for row in ws.iter_rows(min_row=2, values_only=True):
                if not row or not row[0] or len(row) < 8:
                    continue
                digits, final = row[2:7], row[7]
                if final is None or any(d is None for d in digits[1:]):
                    continue
                truth.setdefault(str(row[0]).strip(), (list(digits), int(final)))
    return truth


# The correct digits for one photo from the spreadsheet, or None if unknown or inconsistent
def truth_for(stem, n_dials, truth):
    if stem not in truth:
        return None
    digits, final = truth[stem]
    # a 4-dial meter uses only the last 4 of the 5 digit columns
    mine = [int(d) for d in digits[-n_dials:]]
    # keep only rows whose digits agree with their own final reading
    return mine if int("".join(map(str, mine))) == final else None


def read_dial(crop, ccw, hub_centre):
    """Returns (pivot_xy, radius, unified_cw_angle or None) in crop pixels."""
    # Same steps as reading_main._run_dial: resize to CROP_SIZE wide, fit the circle,
    # optionally move to the hub, find the needle. Then scale back to crop pixels.
    h, w = crop.shape[:2]
    scale = rd.CROP_SIZE / w
    img = cv2.resize(crop, (rd.CROP_SIZE, max(1, round(h * scale))),
                     interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    calib = rd._calibrate(img)
    if calib is None:
        return None, None, None
    cx, cy, r = calib
    if hub_centre:
        cx, cy = rd._hub_centre(img, cx, cy, r)
    tip, _, raw_rel, _ = rd._read_needle(img, cx, cy, r, 0, False)
    ang = None if tip is None else rd._to_unified_cw(raw_rel, ccw)
    return (cx / scale, cy / scale), r / scale, ang


def truth_angles(digits_lr):
    """Needle angles (unified CW, right -> left) implied by the correct digits.
    Each needle sits past its digit by the fraction the dial below it has turned."""
    # Work from the 1,000 dial (rightmost) to the left: each needle is past its digit
    # by a tenth of the value of the dial to its right
    angles, below = [], 0.5  # 1,000 dial: assume mid-digit
    for d in reversed(digits_lr):
        value = d + below
        angles.append((value * 36.0) % 360.0)
        below = value / 10.0
    return angles


# ── Starting annotations with the older OpenCV reader ──
def prelabel(img_bgr, meter, truth=None):
    lay = LAYOUTS[meter]
    h, w = img_bgr.shape[:2]
    # Find and order the dials the same way detection_local.d_main does
    result = det._load_model().predict(source=img_bgr, conf=det.CONFIDENCE, verbose=False)[0]
    boxes = det._build_boxes(result, w, h)
    rows = det._cluster_rows(boxes)
    selected = det._select_meter_dials(rows, lay["dials"])

    dials, geo = [], []
    # One entry per dial found; the selected ones are reading dials, the rest test dials
    for b in boxes:
        order = next((i for i, s in enumerate(selected) if s is b), None)
        dials.append({"box": [b["x1"], b["y1"], b["x2"], b["y2"]],
                      "cls": "reading" if order is not None else "test",
                      "order": order, "pivot": None, "tip": None})
    # read the reading dials in order, then resolve them together like r_main does
    reading = sorted((d for d in dials if d["order"] is not None), key=lambda d: d["order"])
    for i, d in enumerate(reading):
        x1, y1, x2, y2 = d["box"]
        ccw = (i % 2 == 1) != lay["first_ccw"]
        with contextlib.redirect_stdout(io.StringIO()):
            pivot, r, ang = read_dial(img_bgr[y1:y2, x1:x2], ccw, lay["hub_centre"])
        # the reader found no circle: use the box centre and a typical radius
        if pivot is None:
            pivot, r = ((x2 - x1) / 2, (y2 - y1) / 2), (x2 - x1) / 2.4
        d["pivot"] = [x1 + pivot[0], y1 + pivot[1]]
        geo.append((d, r, ccw, ang))

    # Make neighbouring dials agree, then turn the angles into digits
    angles = [g[3] for g in geo]
    resolved = rd._resolve_dials(angles) if geo else []
    digits = rd._digits_from_angles(resolved) if geo else []
    sources = ["reader"] * len(geo)
    if truth and len(truth) == len(geo):
        # Keep the reader's angle when it lands on the right digit (it is more
        # precise); otherwise use the angle the correct digits imply.
        for i, (got, want) in enumerate(zip(resolved, truth_angles(truth))):
            if rd._circular_diff_deg(got, want) > 18.0:
                resolved[i], sources[i] = want, "truth"
    # Turn each final angle back into a tip point on the photo, TIP_FRAC of the radius from the pivot
    for (d, r, ccw, raw), ang, digit, src in zip(geo, resolved, digits, sources):
        d["guess"] = src
        rel = (360.0 - ang) % 360.0 if ccw else ang
        a = math.radians((rel + rd.ZERO_ANGLE) % 360.0)
        d["tip"] = [d["pivot"][0] + TIP_FRAC * r * math.sin(a), d["pivot"][1] - TIP_FRAC * r * math.cos(a)]
        d["pred_digit"] = int(digit)
        d["unread"] = raw is None
    return dials, list(reversed(digits))  # digits left -> right


def prelabel_model(img_bgr, meter=None):
    """Starting annotations from the keypoint model (reading_pose), which is much
    closer than the OpenCV reader, so there is less to correct. meter None = let
    the model work it out. Returns (meter, dials, digits left -> right)."""
    # ── Starting annotations with the keypoint model (used when it is available) ──
    import reading_pose as rp
    meter, reading, found, tilt = rp.find_dials(img_bgr, meter)
    digits, _ = rp.digits_of(rp.needle_angles(reading, meter, tilt)) if reading else ([], 0)
    # id(d) = a unique number for each dict, used here to look up its place in the reading order
    order = {id(d): i for i, d in enumerate(reading)}
    dials = []
    for d in found:
        box = [round(d["x1"]), round(d["y1"]), round(d["x2"]), round(d["y2"])]
        if id(d) not in order:  # test dials, and reading-type dials beyond the meter's count
            dials.append({"box": box, "cls": "test", "order": None, "pivot": None, "tip": None})
            continue
        # the ring's size from the circle in the box, its centre from the model
        f = fit_face(img_bgr, box)
        dials.append({"box": box, "cls": "reading", "order": order[id(d)],
                      "pivot": [round(v, 1) for v in d["pivot"]], "tip": [round(v, 1) for v in d["tip"]],
                      "face": [round(d["face"][0], 1), round(d["face"][1], 1), round(f[2], 1)],
                      "guess": "model"})
    return meter, dials, [int(x) for x in reversed(digits)]


def add_photo(image_bgr, name, source, meter, out):
    """Add one photo to the dataset folder out: an upright JPEG copy (max side
    MAX_SIDE) in out/images/ and its starting annotation, returned as the entry.
    meter "4-dial"/"5-dial", or None to let the model decide. Uses the keypoint
    model; without it (no ultralytics 8.4 or no models/dial_pose.pt) the older
    OpenCV reader, which needs the meter type (4-dial when not given)."""
    # ── Adding one photo (used by annotate.py's Add photos button) ──
    h, w = image_bgr.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        image_bgr = cv2.resize(image_bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    (out / "images").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "images" / name), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    # Try the keypoint model first; fall back to the OpenCV reader if it can't be used
    try:
        meter, dials, pred = prelabel_model(image_bgr, meter)
    except Exception as exc:  # model missing or ultralytics too old
        print(f"  keypoint model unavailable ({exc}); using the OpenCV reader")
        meter = meter or "4-dial"
        dials, pred = prelabel(image_bgr, meter)
        for d in dials:
            if d["cls"] == "reading":
                d["face"] = [round(v, 1) for v in fit_face(image_bgr, d["box"])]
    return {"source": source, "meter": meter, "width": image_bgr.shape[1], "height": image_bgr.shape[0],
            "truth": None, "pred": pred, "status": "auto", "dials": dials}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--truth", type=Path, nargs="*", default=[])
    args = ap.parse_args()

    # Save annotations.json without losing what the annotator changed meanwhile:
    # only photos not already on disk are added, and the file is swapped in whole
    def write(new):
        # merge into what is on disk, so corrections made meanwhile are kept
        on_disk = json.loads(ann_path.read_text()) if ann_path.exists() else {}
        on_disk.update({k: v for k, v in new.items() if k not in on_disk})
        tmp = ann_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(on_disk, indent=1))
        tmp.replace(ann_path)

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    ann_path = args.out / "annotations.json"
    ann = json.loads(ann_path.read_text()) if ann_path.exists() else {}
    truth = read_truth(args.truth) if args.truth else {}

    # Every photo under SOURCE (rglob = all subfolders), except ones already in OUT
    photos = sorted(p for p in args.source.rglob("*")
                    if p.suffix.lower() in EXTS and args.out not in p.parents)
    stems = Counter(p.stem for p in photos)
    print(f"{len(photos)} photos, {len(ann)} already done, {len(truth)} spreadsheet rows")
    stats = {"done": 0, "skipped": 0, "truth": 0, "match": 0}
    # ── For each photo: copy it, find and read its dials, store the result ──
    for k, path in enumerate(photos, 1):
        name = safe_name(path, args.source)
        meter = meter_type(path)
        if name in ann or meter is None:
            stats["skipped"] += 1
            continue
        img = load_upright(path)
        img.save(args.out / "images" / name, quality=92)
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        # spreadsheet rows are keyed by file name, so only trust unique names
        t = truth_for(path.stem, LAYOUTS[meter]["dials"], truth) if stems[path.stem] == 1 else None
        dials, pred = prelabel(bgr, meter, t)
        for d in dials:  # starting number ring, lined up by eye in the annotator
            if d["cls"] == "reading":
                d["face"] = [round(v, 1) for v in fit_face(bgr, d["box"])]
        ann[name] = {"source": str(path.relative_to(args.source)), "meter": meter,
                     "width": img.width, "height": img.height, "truth": t,
                     "pred": pred, "status": "auto", "dials": dials}
        stats["done"] += 1
        if t:
            stats["truth"] += 1
            stats["match"] += pred == t
        # save every 10 photos, so a crash loses little work
        if k % 10 == 0 or k == len(photos):
            write(ann)
            print(f"  {k}/{len(photos)}  {name}  pred={''.join(map(str, pred))}"
                  f"  truth={''.join(map(str, t)) if t else '-'}")
    write(ann)
    print(f"\nDone: {stats['done']} new, {stats['skipped']} skipped. "
          f"Photos with known readings: {stats['truth']}, read correctly now: {stats['match']}")


if __name__ == "__main__":
    main()
