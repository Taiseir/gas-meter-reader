"""
training/fill_rings.py - give every reading dial a starting number ring.

usage: python training/fill_rings.py DATASET [--redo]

The needle value is measured from the centre of the dial's printed number ring
(the yellow ring in the annotator). This fits a starting ring to each reading
dial that has none yet: the circle the current reader finds in the box, or the
box centre when that fails. You then line the ring up by eye in the annotator.
Rings you already moved are kept unless --redo. Stop the annotator first (it
would otherwise keep its own copy of the photo it has open).
"""
import argparse
import json
import os
from pathlib import Path

import cv2

from common import fit_face, load_annotations


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--redo", action="store_true", help="refit every ring, including ones you moved")
    args = ap.parse_args()

    ann = load_annotations(args.dataset)
    done = photos = 0
    for name, e in sorted(ann.items()):
        todo = [d for d in e["dials"] if d["cls"] == "reading" and (args.redo or not d.get("face"))]
        if not todo:
            continue
        img = cv2.imread(str(args.dataset / "images" / name))
        if img is None:
            print(f"  could not read {name}")
            continue
        for d in todo:
            d["face"] = [round(v, 1) for v in fit_face(img, d["box"])]
            done += 1
        photos += 1
    path = args.dataset / "annotations.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ann, indent=1))
    os.replace(tmp, path)
    print(f"Fitted {done} rings on {photos} photos.")


if __name__ == "__main__":
    main()
