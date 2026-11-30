"""
training/evaluate.py - score the keypoint model against the current reader.

usage: python training/evaluate.py DATASET [--split test] [--include-auto] [--dots-truth] [--no-old]
                                    [--given-meter]

For every photo in the split (held-out locations by default) the correct
reading is:
  - checked photos with a spreadsheet reading (the star in the annotator):
    the spreadsheet reading, so a tilted photo whose correct dots give a
    slightly different number is still scored against the real answer;
  - other checked photos: the reading the corrected dots give;
  - with --include-auto, unchecked photos too, only where the spreadsheet
    has the answer.
Checked photos where the dots and the spreadsheet disagree are listed at the
end, so you can look for spreadsheet mistakes. --dots-truth uses the dots
for every checked photo instead.
A photo with a needle marked hidden has no reading from its dots, so it is
scored only when the spreadsheet has the reading (and not with --dots-truth);
hidden needles are left out of the needle angle error.

Needles are measured from the centre of the printed number ring to the tip.
At the end (or alone, with --centre-check) it shows, for checked photos with a
spreadsheet reading, whether measuring from the hub or from the ring centre
matches the spreadsheet more often.

Both readers get one photo at a time (no multi-photo vote). The current reader
is told the meter type; the keypoint model has to work it out itself, unless
--given-meter (as main.py runs it, with --meter).
"""
import argparse
import contextlib
import io
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from common import (LAYOUTS, ROOT, angle_diff, box_squash, dial_centre, digits_from_annotation,
                    load_annotations, location, ring_squash, row_tilt, split_of, unified_angle)

sys.path.insert(0, str(ROOT))
import detection_local as det  # noqa: E402
import reading_main as rd      # noqa: E402
import reading_pose as rp      # noqa: E402


def old_reader(path, meter):
    lay = LAYOUTS[meter]
    with contextlib.redirect_stdout(io.StringIO()):
        crops = det.d_main(path, expected_gauges=lay["dials"], debug=False)
        if not crops:
            return []
        _, digits = rd.r_main(crops, debug=False, first_ccw=lay["first_ccw"], hub_centre=lay["hub_centre"])
    return list(digits)


def match_dials(pred, entry):
    """Pair each annotated reading dial with the predicted dial nearest its box centre."""
    pairs = []
    for d in entry["dials"]:
        if d["cls"] != "reading" or not d.get("pivot") or d.get("hidden"):
            continue
        cx, cy = (d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2
        best = min(pred, key=lambda p: (p["cx"] - cx) ** 2 + (p["cy"] - cy) ** 2, default=None)
        if best is not None and best["pivot"] is not None and \
                abs(best["cx"] - cx) < (d["box"][2] - d["box"][0]) / 2:
            pairs.append((d, best))
    return pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--include-auto", action="store_true")
    ap.add_argument("--dots-truth", action="store_true",
                    help="use the dots' reading for checked photos even when the spreadsheet has one")
    ap.add_argument("--no-old", action="store_true", help="skip the current reader (faster)")
    ap.add_argument("--given-meter", action="store_true",
                    help="tell the keypoint model the meter type too, as main.py --meter does")
    ap.add_argument("--centre-check", action="store_true",
                    help="only compare hub- vs ring-measured readings with the spreadsheet (no model needed)")
    args = ap.parse_args()

    ann = load_annotations(args.dataset)
    if args.centre_check:
        centre_check(ann)
        return
    cases = []
    disagree = []  # (name, spreadsheet, dots) for checked photos
    for name, e in sorted(ann.items()):
        if args.split != "all" and split_of(location(e)) != args.split:
            continue
        status = e.get("status", "auto")
        if status == "checked":
            dots = digits_from_annotation(e)
            sheet = e.get("truth")
            if sheet and dots and list(sheet) != list(dots):
                disagree.append((name, sheet, dots))
            # dots is None when a needle is marked hidden: then only the
            # spreadsheet can say what the reading is
            truth = dots if (args.dots_truth or not sheet) else list(sheet)
        elif status == "auto" and args.include_auto and e.get("truth"):
            truth = e["truth"]
        else:
            continue
        if truth:
            cases.append((name, e, truth))
    if not cases:
        raise SystemExit("No photos to score in this split yet. Check some photos from its locations.")

    score = defaultdict(lambda: [0, 0])  # name -> [hits, total]
    errs, per_loc = [], defaultdict(lambda: [0, 0, 0])
    for k, (name, e, truth) in enumerate(cases, 1):
        path = args.dataset / "images" / name
        new = rp.read_pose(path, meter=e["meter"] if args.given_meter else None)
        got_new = new["digits"]
        score["new exact"][0] += got_new == truth
        score["new meter type"][0] += new["meter"] == e["meter"]
        score["new digits"][0] += sum(a == b for a, b in zip(got_new, truth)) if len(got_new) == len(truth) else 0
        score["new digits"][1] += len(truth)
        for d, p in match_dials(new["dials"], e):  # ring centre -> tip, as the reading uses
            want = unified_angle(dial_centre(d), d["tip"], d["order"], e["meter"], d.get("turn", 0.0),
                                 ring_squash(d))
            have = unified_angle(p["face"], p["tip"], d["order"], e["meter"], 0.0,
                                 box_squash((p["x1"], p["y1"], p["x2"], p["y2"])))
            errs.append(angle_diff(want, have))
        line = f"{k:>3}/{len(cases)} {name[:52]:<52} truth {''.join(map(str, truth))}  new {''.join(map(str, got_new)) or '-':<6}"
        loc = location(e)
        per_loc[loc][0] += 1
        per_loc[loc][1] += got_new == truth
        if not args.no_old:
            got_old = old_reader(path, e["meter"])
            score["old exact"][0] += got_old == truth
            score["old digits"][0] += sum(a == b for a, b in zip(got_old, truth)) if len(got_old) == len(truth) else 0
            score["old digits"][1] += len(truth)
            per_loc[loc][2] += got_old == truth
            line += f"  old {''.join(map(str, got_old)) or '-'}"
        print(line)

    n = len(cases)
    print(f"\n{'━' * 64}\n  {n} photos, split = {args.split}  (single photos, no vote)\n{'━' * 64}")
    print(f"  {'':<22}{'keypoint model':>18}{'current reader':>18}")
    old = lambda key, total=None: "" if args.no_old else f"{score[key][0]:>4} / {total or score[key][1]:<9}"
    print(f"  {'exact readings':<22}{score['new exact'][0]:>8} / {n:<7}  {old('old exact', n)}")
    print(f"  {'digits right':<22}{score['new digits'][0]:>8} / {score['new digits'][1]:<7}  {old('old digits')}")
    print(f"  {'meter type right':<22}{score['new meter type'][0]:>8} / {n:<7}  {'(given)' if not args.no_old else ''}"
          + ("   (model given it too)" if args.given_meter else ""))
    if errs:
        within = sum(e <= 10 for e in errs) / len(errs)
        print(f"  needle angle error: median {statistics.median(errs):.1f}°, within 10° for {within:.0%} of {len(errs)} dials")
    print(f"{'━' * 64}")
    for loc, (cnt, new_ok, old_ok) in sorted(per_loc.items()):
        print(f"  {new_ok:>3}/{cnt:<3} new" + ("" if args.no_old else f"   {old_ok:>3}/{cnt:<3} old") + f"   {loc}")
    if disagree:
        used = "the dots" if args.dots_truth else "the spreadsheet"
        print(f"\n  {len(disagree)} checked photo(s) where the dots and the spreadsheet disagree"
              f" (scored with {used}):")
        for name, sheet, dots in disagree:
            print(f"    sheet {''.join(map(str, sheet))}  dots {''.join(map(str, dots))}   {name}")
    centre_check(ann)


def centre_check(ann):
    """Which centre makes the dots read like the spreadsheet: the hub (blue dot)
    or the printed ring (yellow cross)? Uses every checked photo with a
    spreadsheet reading, in all splits (no model involved)."""
    ways = {"hub": ("hub", "hand"), "ring": ("ring", "hand"),
            "ring, oval from box": ("ring", "box"), "ring, always round": ("ring", "circle")}
    hits, n = dict.fromkeys(ways, 0), 0
    for e in ann.values():
        sheet = e.get("truth")
        if e.get("status") != "checked" or not sheet:
            continue
        got = {w: digits_from_annotation(e, centre=c, oval=o) for w, (c, o) in ways.items()}
        if None in got.values():
            continue
        n += 1
        for w in ways:
            hits[w] += got[w] == list(sheet)
    if n:
        print(f"\n  How the needle is measured, on {n} checked photo(s) with a spreadsheet reading"
              f" (ring = as you set it, oval or round):")
        for w in ways:
            print(f"    {w:<20} {hits[w]}/{n} match the spreadsheet")
    # single dials turned by hand: the model can't know about these, so if there
    # are many (or big ones), it needs a keypoint on the dial's 0 mark
    turns = sorted(abs(d["turn"]) for e in ann.values() if e.get("status") == "checked"
                   for d in e["dials"] if d["cls"] == "reading" and d.get("turn"))
    if turns:
        print(f"\n  Single dial rings turned by hand: {len(turns)} dial(s), median {statistics.median(turns):.1f} deg,"
              f" max {turns[-1]:.1f} deg, > 5 deg on {sum(t > 5 for t in turns)}")
    # does the box's shape say how oval the face looks? (the model can't mark the oval)
    pairs = [(ring_squash(d), box_squash(d["box"])) for e in ann.values() if e.get("status") == "checked"
             for d in e["dials"] if d["cls"] == "reading" and d.get("face") and len(d["face"]) > 3]
    if pairs:
        off = sorted(abs(h - b) for h, b in pairs)
        print(f"\n  Oval rings set by hand: {len(pairs)} dial(s). Box height/width vs your oval's:"
              f" median off {statistics.median(off):.3f}, max {off[-1]:.3f},"
              f" > 0.05 on {sum(o > 0.05 for o in off)}")
    # how far off the automatic tilt was where the ring angle was set by hand
    hand = [(e["tilt"], row_tilt([d["box"] for d in e["dials"] if d["cls"] == "reading"]))
            for e in ann.values() if e.get("status") == "checked" and e.get("tilt") is not None]
    checked = sum(e.get("status") == "checked" for e in ann.values())
    if hand:
        off = sorted(abs(m - a) for m, a in hand)
        print(f"\n  Ring angle set by hand on {len(hand)}/{checked} checked photo(s); automatic tilt was off by"
              f" median {statistics.median(off):.1f} deg, max {off[-1]:.1f} deg,"
              f" >2 deg on {sum(o > 2 for o in off)}")


if __name__ == "__main__":
    main()
