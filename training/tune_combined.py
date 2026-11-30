"""
training/tune_combined.py - tune and score reading_combined (model + OpenCV votes).

usage: python training/tune_combined.py DATASET [--cache FILE]

Runs the model and the three OpenCV needle finders once on every checked photo
of the val and test locations (cached in FILE, default dataset/combined_cache.pkl),
then tries vote settings on val, and scores the best one on test next to the
model alone. Meter type is given, as main.py runs it. Also shows how often
each needle finder points within AGREE_DEG of your dots.
"""
import argparse
import copy
import itertools
import pickle
import sys
import time
from pathlib import Path

from common import ROOT, digits_from_annotation, load_annotations, location, split_of

sys.path.insert(0, str(ROOT))
import reading_combined as rc  # noqa: E402
import reading_pose as rp      # noqa: E402

RADII = (0.40, 0.45, 0.50)
WEIGHTS = (1.25, 1.75, 2.25, 2.75, 3.25, 99.0)   # 99 = the model always wins
MIN_CV = (2, 3)


def truth_of(e):
    dots = digits_from_annotation(e)
    return list(e["truth"]) if e.get("truth") else dots


def build_cache(ds, ann):
    cache = {}
    names = [n for n, e in sorted(ann.items()) if e.get("status") == "checked"
             and split_of(location(e)) in ("val", "test") and truth_of(e)]
    t0 = time.time()
    for k, name in enumerate(names, 1):
        e = ann[name]
        img = rp.load_image(ds / "images" / name)
        meter, dials, _, tilt = rp.find_dials(img, e["meter"])
        for d in dials:
            d["cvs"] = {r: rc.opencv_directions(img, d, radius=r) if d["pivot"] is not None else None
                        for r in RADII}
        cache[name] = {"split": split_of(location(e)), "meter": meter, "tilt": tilt, "dials": dials,
                       "truth": truth_of(e), "loc": location(e)}
        if k % 20 == 0:
            print(f"  {k}/{len(names)}  {time.time() - t0:.0f} s", flush=True)
    return cache


def read(c, radius, weight, kconf_scale, min_cv):
    dials = copy.deepcopy(c["dials"])
    if weight is not None:
        for d in dials:
            if d["pivot"] is None:
                continue
            chosen, who = rc.vote(rc.model_direction(d), d["kconf"], d["cvs"][radius], weight,
                                  kconf_scale, rc.AGREE_DEG, min_cv)
            rc.apply_vote(d, chosen, who)
    if len(dials) != rp.DIALS[c["meter"]]:
        return [], dials
    digits, _ = rp.digits_of(rp.needle_angles(dials, c["meter"], c["tilt"]))
    return list(reversed(digits)), dials


def score(cache, split, cfg):
    exact = digits = total = changed = 0
    for c in cache.values():
        if c["split"] != split:
            continue
        got, dials = read(c, *cfg)
        exact += got == c["truth"]
        digits += sum(a == b for a, b in zip(got, c["truth"])) if len(got) == len(c["truth"]) else 0
        total += len(c["truth"])
        changed += sum(d.get("voted") == "opencv" for d in dials)
    n = sum(c["split"] == split for c in cache.values())
    return exact, n, digits, total, changed


def finder_accuracy(cache, ann, radius):
    """How often each finder points within AGREE_DEG of the annotated needle."""
    hits = {"model": [0, 0], "ray": [0, 0], "contour": [0, 0], "line": [0, 0], "rescue": [0, 0]}
    for name, c in cache.items():
        e = ann[name]
        for d in e["dials"]:
            if d["cls"] != "reading" or not d.get("tip") or d.get("hidden"):
                continue
            cx, cy = (d["box"][0] + d["box"][2]) / 2, (d["box"][1] + d["box"][3]) / 2
            p = min(c["dials"], key=lambda q: (q["cx"] - cx) ** 2 + (q["cy"] - cy) ** 2, default=None)
            if p is None or p["pivot"] is None or abs(p["cx"] - cx) > (d["box"][2] - d["box"][0]) / 2:
                continue
            want = rc.direction(d["pivot"], d["tip"])
            m = rc.model_direction(p)
            ok_m = m is not None and rc.rd._circular_diff_deg(m, want) <= rc.AGREE_DEG
            hits["model"][0] += ok_m
            hits["model"][1] += 1
            n_ok = 0
            for k, a in p["cvs"][radius].items():
                ok = a is not None and rc.rd._circular_diff_deg(a, want) <= rc.AGREE_DEG
                hits[k][0] += ok
                hits[k][1] += 1
                n_ok += ok
            if not ok_m:
                hits["rescue"][0] += n_ok >= 2
                hits["rescue"][1] += 1
    return hits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    ann = load_annotations(args.dataset)
    cache_path = args.cache or args.dataset / "combined_cache.pkl"
    if cache_path.exists() and not args.rebuild:
        cache = pickle.loads(cache_path.read_bytes())
    else:
        print("Running the model and the OpenCV finders on val + test ...")
        cache = build_cache(args.dataset, ann)
        cache_path.write_bytes(pickle.dumps(cache))

    for r in RADII:
        h = finder_accuracy(cache, ann, r)
        line = "  ".join(f"{k} {a / max(b, 1):.0%}" for k, (a, b) in h.items() if k != "rescue")
        print(f"radius {r:.2f}: within {rc.AGREE_DEG:.0f} deg of your dots: {line}; "
              f"model wrong on {h['rescue'][1]} dials, >=2 OpenCV right on {h['rescue'][0]} of them")

    base = (RADII[0], None, False, 2)
    print(f"\nmodel alone: val {score(cache, 'val', base)[:2]}  test {score(cache, 'test', base)[:2]}")
    results = []
    for cfg in itertools.product(RADII, WEIGHTS, (True, False), MIN_CV):
        ex, n, dg, tot, ch = score(cache, "val", cfg)
        results.append((ex, dg, -ch, cfg))
    results.sort(reverse=True)
    print("\nbest on val (exact, digits, needles changed by OpenCV):")
    for ex, dg, ch, cfg in results[:8]:
        print(f"  {ex}  {dg}  {-ch:>3}   radius {cfg[0]:.2f} weight {cfg[1]} kconf {cfg[2]} min_cv {cfg[3]}")
    best = results[0][3]
    for split in ("val", "test"):
        m = score(cache, split, base)
        b = score(cache, split, best)
        print(f"\n{split}: model alone {m[0]}/{m[1]} exact, {m[2]}/{m[3]} digits;  "
              f"combined {b[0]}/{b[1]} exact, {b[2]}/{b[3]} digits ({b[4]} needles changed)")


if __name__ == "__main__":
    main()
