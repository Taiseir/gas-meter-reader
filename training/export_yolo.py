"""
training/export_yolo.py - turn checked annotations into YOLO pose datasets.

usage: python training/export_yolo.py DATASET [--include-auto]

Writes DATASET/yolo/ (whole photos) with images/ and labels/ for train, val and
test, plus data.yaml. Each dial is one object:
    class  cx cy w h  pivot_x pivot_y v  tip_x tip_y v  ring_x ring_y v   (all 0-1)
class 0 = reading dial, 1 = test dial. Test dials have no keypoints (v = 0).
pivot = the needle's hub (blue dot), tip = red dot, ring = centre of the
printed number ring (yellow cross; the box centre when it was never moved).
Readings are measured ring -> tip. A hidden needle keeps its box and ring;
its pivot and tip get v = 0.

Also writes DATASET/yolo_crops/: one zoomed square crop per reading dial
(class 0 = dial, same three keypoints), for the optional crop model that places
the points more precisely.

Photos are split by location (see common.split_of), so the test set contains
meters the model never saw while training. Only photos marked "checked" in the
annotator are used, unless --include-auto (useful for a first smoke test only:
unchecked needle guesses are often wrong).
"""
import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2

from common import CLASSES, dial_centre, load_annotations, location, split_of
from reading_pose import CROP_SIZE, square_crop

NO_KP = "0 0 0 0 0 0 0 0 0"


def keypoints(d, to):
    """'x y v' x 3 (pivot, tip, ring) for a reading dial; to() maps a point to 0-1."""
    ring = "{:.6f} {:.6f} 2".format(*to(dial_centre(d)))
    if d.get("pivot") and d.get("tip") and not d.get("hidden"):
        return " ".join("{:.6f} {:.6f} 2".format(*to(p)) for p in (d["pivot"], d["tip"])) + " " + ring
    return "0 0 0 0 0 0 " + ring  # hidden needle: dial and ring still known


def label_lines(entry):
    W, H = entry["width"], entry["height"]
    lines = []
    for d in entry["dials"]:
        x1, y1, x2, y2 = d["box"]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cls = CLASSES.index(d["cls"])
        box = f"{(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
        # A hidden needle keeps its box and ring (the model still learns to find
        # the dial) but its pivot and tip get visibility 0, so they don't count.
        kp = keypoints(d, lambda p: (p[0] / W, p[1] / H)) if d["cls"] == "reading" else NO_KP
        lines.append(f"{cls} {box} {kp}")
    return lines


def export_crops(entry, img, out_dir, split, stem):
    """One crop per reading dial with its keypoints. Returns how many."""
    n = 0
    for i, d in enumerate(entry["dials"]):
        if d["cls"] != "reading":
            continue
        crop, x0, y0, s = square_crop(img, d["box"])

        def to(p):
            return (p[0] - x0) / s / CROP_SIZE, (p[1] - y0) / s / CROP_SIZE

        bx1, by1 = to(d["box"][:2])
        bx2, by2 = to(d["box"][2:])
        name = f"{stem}__d{i}"
        cv2.imwrite(str(out_dir / "images" / split / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        label = (f"0 {(bx1 + bx2) / 2:.6f} {(by1 + by2) / 2:.6f} {bx2 - bx1:.6f} {by2 - by1:.6f} "
                 f"{keypoints(d, to)}")
        (out_dir / "labels" / split / f"{name}.txt").write_text(label + "\n")
        n += 1
    return n


def write_yaml(out, names):
    lines = [f"path: {out.resolve().as_posix()}",
             "train: images/train", "val: images/val", "test: images/test",
             "kpt_shape: [3, 3]   # pivot, tip, ring centre; (x, y, visible)",
             "flip_idx: [0, 1, 2]", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--include-auto", action="store_true")
    args = ap.parse_args()

    ann = load_annotations(args.dataset)
    out, crops_out = args.dataset / "yolo", args.dataset / "yolo_crops"
    for o in (out, crops_out):
        if o.exists():
            shutil.rmtree(o)
    use = {"checked"} | ({"auto"} if args.include_auto else set())

    counts, metas = Counter(), Counter()
    for name, e in sorted(ann.items()):
        if e.get("status", "auto") not in use:
            continue
        split = split_of(location(e))
        for o in (out, crops_out):
            (o / "images" / split).mkdir(parents=True, exist_ok=True)
            (o / "labels" / split).mkdir(parents=True, exist_ok=True)
        src = args.dataset / "images" / name
        dst = out / "images" / split / name
        try:
            os.link(src, dst)  # no extra disk space
        except OSError:
            shutil.copy2(src, dst)
        (out / "labels" / split / name).with_suffix(".txt").write_text("\n".join(label_lines(e)) + "\n")
        counts[split] += 1
        counts[split + " crops"] += export_crops(e, cv2.imread(str(src)), crops_out, split, Path(name).stem)
        metas[(split, e["meter"])] += 1

    write_yaml(out, CLASSES)
    write_yaml(crops_out, ["dial"])

    print(f"Exported to {out} and {crops_out.name}/")
    for split in ("train", "val", "test"):
        detail = ", ".join(f"{metas[(split, m)]} {m}" for m in ("4-dial", "5-dial"))
        print(f"  {split:<5} {counts[split]:>4} photos ({detail}), {counts[split + ' crops']} dial crops")
    if not counts["test"] or not counts["val"]:
        print("  Warning: an empty split. Check more photos from more locations.")


if __name__ == "__main__":
    main()
