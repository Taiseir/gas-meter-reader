"""
training/check_annotations.py - look for likely mistakes in the annotations
before training.

usage: python training/check_annotations.py DATASET [--sheet OUT.jpg]

For every checked photo it checks:
  - number of reading dials matches the meter type (4 or 5),
  - the reading from the dots matches the spreadsheet (where known),
  - neighbouring dials agree: a needle should sit past its number by about a
    tenth of what the dial to its right shows; a big miss means a dot or the
    ring on one of the two dials is off,
  - photos of the same meter taken together read (almost) the same,
  - the dots make sense: tip inside the ring, blue dot near the ring centre,
    ring about the size of the box, ring hand-turned or squashed a lot.
Also lists photos still to check. With --sheet, saves a picture of every
flagged dial (zoomed, with dots and ring) to look through.
"""
import argparse
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from common import (dial_centre, digits_from_annotation, load_annotations, location, photo_tilt,
                    ring_squash, unified_angle)

CHAIN_TOL = 0.35      # digits: how far a needle may sit from where the dial to its right says
GROUP_GAP = 12         # photos whose IMG numbers are this close, same place and meter = one visit
GROUP_TOL = 2          # a reading may differ from its visit's median by this many units


def img_no(name):
    m = re.search(r"(\d+)\.jpg$", name)
    return int(m.group(1)) if m else None


def values(e):
    """Needle values (0-10) of the reading dials, right -> left (None if hidden)."""
    tilt = photo_tilt(e)
    dials = sorted((d for d in e["dials"] if d["cls"] == "reading"), key=lambda d: d["order"])
    return dials, [None if d.get("hidden") or not d.get("tip") else
                   unified_angle(dial_centre(d), d["tip"], d["order"], e["meter"],
                                 tilt + d.get("turn", 0.0), ring_squash(d)) / 36.0 for d in dials]


def check_photo(e):
    """[(dial index or None, message)] for one checked photo."""
    out = []
    need = 5 if e["meter"] == "5-dial" else 4
    dials, vals = values(e)
    if len(dials) != need:
        out.append((None, f"{len(dials)} reading dials, a {e['meter']} meter has {need}"))
    dots = digits_from_annotation(e)
    sheet = e.get("truth")
    if sheet and dots and list(sheet) != list(dots):
        out.append((None, f"dots read {''.join(map(str, dots))}, spreadsheet {''.join(map(str, sheet))}"))
    below = None
    for i, (d, v) in enumerate(zip(dials, vals)):
        if v is None:
            below = None
            continue
        if below is not None:
            want = below / 10.0
            r = (v - want) - round(v - want)
            if abs(r) > CHAIN_TOL:
                out.append((i, f"D{i + 1} needle {v:.2f} is {abs(r):.2f} of a digit from where D{i} "
                               f"({below:.2f}) puts it; a dot or ring on D{i + 1} or D{i} is off"))
            below = round(v - want) % 10 + want
        else:
            below = v
        x1, y1, x2, y2 = d["box"]
        side = max(x2 - x1, y2 - y1)
        c = dial_centre(d)
        r = d["face"][2] if d.get("face") else 0.42 * side
        if math.dist(c, d["tip"]) > 1.35 * r * max(1, 1 / ring_squash(d)):
            out.append((i, f"D{i + 1} red dot is outside the ring"))
        elif math.dist(c, d["tip"]) < 0.25 * r:
            out.append((i, f"D{i + 1} red dot is very close to the centre"))
        if d.get("pivot") and math.dist(c, d["pivot"]) > 0.25 * side:
            out.append((i, f"D{i + 1} blue dot is far from the ring centre"))
        if not 0.25 * side < r < 0.75 * side:
            out.append((i, f"D{i + 1} ring is {r / side:.2f} x the box (usually ~0.4)"))
        if abs(d.get("turn", 0)) > 5:
            out.append((i, f"D{i + 1} ring turned {d['turn']:+.1f} deg by hand"))
        sq = ring_squash(d)
        if not 0.75 < sq < 1.33:
            out.append((i, f"D{i + 1} ring squashed to {sq:.2f}"))
    if e.get("tilt") is not None and abs(e["tilt"]) > 15:
        out.append((None, f"ring angle set to {e['tilt']:+.1f} deg"))
    return out


def visit_outliers(ann):
    """Photos whose reading is far from the other photos of the same visit."""
    groups = defaultdict(list)
    for name, e in ann.items():
        if e.get("status") != "checked":
            continue
        dots = digits_from_annotation(e)
        if dots:
            groups[(location(e), e["meter"])].append((img_no(name), name, int("".join(map(str, dots)))))
    # A folder can hold several meters or visits, so only compare a photo with
    # its closest photos (by IMG number) when those agree with each other, and
    # only flag a small difference: a different meter reads completely differently.
    out = {}
    for items in groups.values():
        items = [it for it in items if it[0] is not None]
        for k, (no, name, r) in enumerate(items):
            near = sorted((it for j, it in enumerate(items) if j != k and abs(it[0] - no) <= GROUP_GAP),
                          key=lambda it: abs(it[0] - no))[:4]
            if len(near) < 2:
                continue
            med = statistics.median(x for _, _, x in near)
            agree = sum(abs(x - med) <= GROUP_TOL for _, _, x in near)
            if agree >= max(2, len(near) - 1) and GROUP_TOL < abs(r - med) <= max(200, 0.02 * med):
                out[name] = f"reads {r}, the photos taken just before/after read about {int(med)}"
    return out


def draw(img, e, d, msg):
    x1, y1, x2, y2 = d["box"]
    side = max(x2 - x1, y2 - y1) * 1.5
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    M = np.float32([[300 / side, 0, 150 - cx * 300 / side], [0, 300 / side, 150 - cy * 300 / side]])
    t = cv2.warpAffine(img, M, (300, 300), borderMode=cv2.BORDER_REPLICATE)
    P = lambda p: (int(p[0] * M[0, 0] + M[0, 2]), int(p[1] * M[1, 1] + M[1, 2]))  # noqa: E731
    if d.get("face"):
        f = d["face"]
        ax = (int(f[2] * M[0, 0]), int((f[3] if len(f) > 3 else f[2]) * M[0, 0]))
        cv2.ellipse(t, P(f), ax, photo_tilt(e) + d.get("turn", 0), 0, 360, (0, 214, 255), 1)
        cv2.drawMarker(t, P(f), (0, 214, 255), cv2.MARKER_CROSS, 12, 2)
    if d.get("tip") and not d.get("hidden"):
        cv2.line(t, P(d["pivot"]), P(d["tip"]), (200, 60, 255), 2)
        cv2.circle(t, P(d["pivot"]), 5, (255, 215, 63), -1)
        cv2.circle(t, P(d["tip"]), 5, (77, 77, 255), -1)
    tile = np.zeros((360, 300, 3), np.uint8)
    tile[60:] = t
    for k, line in enumerate([msg[i:i + 40] for i in range(0, min(len(msg), 120), 40)]):
        cv2.putText(tile, line, (3, 16 + 18 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return tile


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--sheet", type=Path, help="save pictures of the flagged dials here (.jpg)")
    args = ap.parse_args()
    ann = load_annotations(args.dataset)

    status = defaultdict(int)
    for e in ann.values():
        status[e.get("status", "auto")] += 1
    print("Photos: " + ", ".join(f"{v} {k}" for k, v in sorted(status.items())))
    todo = sorted(n for n, e in ann.items() if e.get("status", "auto") == "auto")
    if todo:
        print(f"\nStill to check ({len(todo)}):")
        for n in todo:
            print("  " + n)

    outliers = visit_outliers(ann)
    flagged, tiles = 0, []
    print("\nPossible mistakes (checked photos):")
    for name, e in sorted(ann.items()):
        if e.get("status") != "checked":
            continue
        issues = check_photo(e)
        if name in outliers:
            issues.append((None, outliers[name]))
        if not issues:
            continue
        flagged += 1
        dots = digits_from_annotation(e)
        print(f"\n  {name}   reading {''.join(map(str, dots)) if dots else '?'}")
        for _, msg in issues:
            print(f"    - {msg}")
        if args.sheet:
            img = cv2.imread(str(args.dataset / "images" / name))
            dials = sorted((d for d in e["dials"] if d["cls"] == "reading"), key=lambda d: d["order"])
            for i, msg in issues:
                for k in ([i] if i is not None else []) + ([i - 1] if i and "puts it" in msg else []):
                    tiles.append(draw(img, e, dials[k], f"{img_no(name)} D{k + 1}: {msg}"))
    print(f"\n{flagged} of {status['checked']} checked photos flagged.")
    if args.sheet and tiles:
        cols = 6
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
        sheet = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
        cv2.imwrite(str(args.sheet), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"Pictures of the flagged dials: {args.sheet}")


if __name__ == "__main__":
    main()
