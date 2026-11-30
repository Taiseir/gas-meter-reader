"""
reading_combined.py - the keypoint model, checked by the OpenCV needle finders.

The model (reading_pose) finds each reading dial, its needle's hub and tip and
the centre of the number ring. Here the three OpenCV methods of reading_main
(ray sweep, contour, Hough line) are run from the model's hub on a crop of
each dial, and the four needle directions vote: each direction gathers the
others within AGREE_DEG, the model counts MODEL_WEIGHT (times its keypoint
confidence), each OpenCV method 1, and the heaviest group wins. If the model
is in the winning group its direction is kept (it is the most precise);
otherwise the group's mean is used, at the model's needle length, and the
angle is then taken from the ring centre as usual. A needle the model couldn't
read is filled in when at least two OpenCV methods agree.

usage: python reading_combined.py photo.jpg [...]   (as reading_pose.py)
"""
import math
from pathlib import Path

import cv2

import reading_main as rd
import reading_pose as rp

MODEL_WEIGHT = 2.5   # votes the model's direction counts (x its keypoint confidence if KCONF_SCALE)
KCONF_SCALE = True
AGREE_DEG = 18.0     # directions this close count as agreeing (as in reading_main._combine_angles)
CV_MARGIN = 1.0      # OpenCV crop side = this x the dial box
CV_RADIUS = 0.45     # dial radius used by the OpenCV masks, x the crop side
MIN_CV_AGREE = 2     # OpenCV methods that must agree to replace / fill in the model's needle


def direction(p, q):
    """Photo-frame direction p -> q in degrees (0 = up, clockwise)."""
    return rd._point_angle(p[0], p[1], q[0], q[1])


def opencv_directions(img, d, margin=CV_MARGIN, radius=CV_RADIUS):
    """{'ray', 'contour', 'line'}: needle direction from the model's hub, or None."""
    crop, x0, y0, s = rp.square_crop(img, (d["x1"], d["y1"], d["x2"], d["y2"]), margin, rd.CROP_SIZE)
    cx = int(round((d["pivot"][0] - x0) / s))
    cy = int(round((d["pivot"][1] - y0) / s))
    r = int(round(radius * rd.CROP_SIZE))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = rd._make_reading_mask(rd._make_full_dark_mask(gray, cx, cy, r), cx, cy, r)
    return {"ray": rd._ray_angle(mask, cx, cy, r),
            "contour": rd._contour_angle(mask, cx, cy, r),
            "line": rd._line_angle(mask, cx, cy, r)}


def vote(model_dir, model_conf, cands, weight=MODEL_WEIGHT, kconf_scale=KCONF_SCALE,
         agree=AGREE_DEG, min_cv=MIN_CV_AGREE):
    """Pick a needle direction. model_dir None = the model didn't read it.
    Returns (direction or None, who won: 'model', 'opencv' or None)."""
    votes = [(a, 1.0, k) for k, a in cands.items() if a is not None]
    if model_dir is not None:
        votes.append((model_dir, weight * (model_conf if kconf_scale else 1.0), "model"))
    best, best_w = None, 0.0
    for a, _, _ in votes:
        group = [v for v in votes if rd._circular_diff_deg(a, v[0]) <= agree]
        w = sum(v[1] for v in group)
        if w > best_w + 1e-9:
            best, best_w = group, w
    if not best:
        return None, None
    names = [v[2] for v in best]
    if "model" in names:
        return model_dir, "model"
    if len(names) < min_cv:
        return model_dir, "model" if model_dir is not None else None
    xs = sum(math.sin(math.radians(v[0])) for v in best)
    ys = sum(math.cos(math.radians(v[0])) for v in best)
    return math.degrees(math.atan2(xs, ys)) % 360.0, "opencv"


def apply_vote(d, chosen, who):
    """Move the dial's tip to the chosen direction (keeping the model's needle length)."""
    d["voted"] = who
    if who != "opencv":
        return
    px, py = d["pivot"]
    if d["tip"] is not None:
        length = math.dist(d["pivot"], d["tip"])
    else:
        length = 0.3 * max(d["x2"] - d["x1"], d["y2"] - d["y1"])
    if length < 1:
        length = 0.3 * max(d["x2"] - d["x1"], d["y2"] - d["y1"])
    a = math.radians(chosen)
    d["tip"] = [px + length * math.sin(a), py - length * math.cos(a)]
    d["kconf"] = 1.0


def model_direction(d):
    ok = d["pivot"] is not None and d["tip"] is not None and d["kconf"] >= rp.KPT_CONFIDENCE
    return direction(d["pivot"], d["tip"]) if ok else None


def check_with_opencv(img, dials, tilt=0.0):
    """adjust step for reading_pose.read_pose."""
    for d in dials:
        if d["pivot"] is None:
            continue
        d["cv"] = opencv_directions(img, d)
        chosen, who = vote(model_direction(d), d["kconf"], d["cv"])
        apply_vote(d, chosen, who)


def read_combined(image, meter=None, debug=False):
    """Read one photo with the model checked by the OpenCV methods (same dict as read_pose)."""
    return rp.read_pose(image, meter=meter, debug=debug, adjust=check_with_opencv)


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        r = read_combined(Path(p), debug=True)
        if r["reading"] is None:
            print(f"{p}: no dials")
            continue
        who = " ".join(d.get("voted") or "-" for d in r["dials"])
        print(f"{Path(p).name}: {r['meter']}  {''.join(map(str, r['digits']))}  "
              f"({r['reading']:,} cubic feet)   needle from: {who}")
