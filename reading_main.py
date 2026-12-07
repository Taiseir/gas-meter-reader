"""reading_main.py - the old OpenCV reader: finds the needle on each cropped dial and turns it into a digit."""

from pathlib import Path

import cv2
import numpy as np
import math

DEBUG_DIR = Path(__file__).resolve().parent / "debug_reading"


def _save_debug(name, img):
    DEBUG_DIR.mkdir(exist_ok=True)
    path = DEBUG_DIR / name
    cv2.imwrite(str(path), img)
    return f"{DEBUG_DIR.name}/{name}"

# ── Tuning ─────────────────────────────────────────────────────────────────────

# ZERO_ANGLE: where the digit 0 is, in degrees clockwise from straight up
ZERO_ANGLE = 0.0

# Dial agreement: costs are in fractions of a digit
PAIR_WEIGHT = 1.0
FLIP_COST = 0.10
UNREAD_COST = 0.0

# Crops are resized to this width before reading. The pixel sizes below were
# tuned on ~260 px dials; high-resolution photos give much larger crops.
CROP_SIZE = 260

# Circle detection
HOUGH_DP = 1.2
HOUGH_PARAM1 = 100
HOUGH_PARAM2_LIST = (40, 30, 20)

# Hub refinement: search this far from the fitted centre; a hub thinner
# than this fraction of r is not trusted
HUB_SEARCH_FRAC = 0.40
HUB_MIN_RADIUS_FRAC = 0.08

# Mask sizes are fractions of the dial's radius r, so they work for any dial size
# Full dark mask
FULL_OUTER_MASK_FRAC = 0.86
FULL_INNER_MASK_FRAC = 0.28

# Reading mask (middle annulus only)
READ_INNER_FRAC = 0.24
READ_OUTER_FRAC = 0.72
# Ray scorer
RAY_STEP_DEG = 1.0
RAY_SAMPLES = 80
RAY_MIN_HITS = 6
RAY_MIN_RUN = 4
STRIP_HALF_WIDTH = 2
NEIGHBOR_OFFSET_DEG = 3.0

# Hough line
LINE_HOUGH_THRESHOLD = 14
LINE_MIN_LEN_FRAC = 0.22
LINE_MAX_GAP = 6

# ── Geometry helpers ───────────────────────────────────────────────────────────

# HoughCircles may return several circles: average their centres and radii
def _avg_circles(circles, n):
    avg_x = sum(circles[0][i][0] for i in range(n)) / n
    avg_y = sum(circles[0][i][1] for i in range(n)) / n
    avg_r = sum(circles[0][i][2] for i in range(n)) / n
    return int(avg_x), int(avg_y), int(avg_r)

def _point_angle(cx, cy, px, py):

    """
   Absolute angle in clockwise frame:
     0° = up
     90° = right
     180° = down
     270° = left
   """
    # atan2(dx, -dy): angle measured clockwise from "up" (image y grows downwards,
    # hence -dy). The + 360 and % 360 keep the result between 0 and 360.
    dx = px - cx
    dy = py - cy
    return (math.degrees(math.atan2(dx, -dy)) + 360.0) % 360.0

def _relative_angle(abs_ang):
    return (abs_ang - ZERO_ANGLE) % 360.0

# Neighbouring dials turn opposite ways. A counter-clockwise dial's angle is
# mirrored so every dial can be read as if it turned clockwise.
def _to_unified_cw(rel_ang, counter_clockwise):
    if counter_clockwise:
        return (360.0 - rel_ang) % 360.0
    return rel_ang

# 10 digits around the dial = 36 degrees each: 0-36 is 0, 36-72 is 1, ...
def _digit_from_angle(rel_ang):
    return int(rel_ang // 36.0) % 10

# Draw the 0-9 tick marks and labels on a debug picture
def _draw_ticks(img, cx, cy, r):
    for i in range(10):
        a = math.radians((ZERO_ANGLE + i * 36.0) % 360.0)
        inner = (int(cx + 0.85 * r * math.sin(a)), int(cy - 0.85 * r * math.cos(a)))
        outer = (int(cx + 1.00 * r * math.sin(a)), int(cy - 1.00 * r * math.cos(a)))
        label = (int(cx + 1.15 * r * math.sin(a)), int(cy - 1.15 * r * math.cos(a)))

        cv2.line(img, inner, outer, (0, 200, 0), 2)
        cv2.putText(img, str(i), label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 0), 2, cv2.LINE_AA, )

# ── Dial agreement ─────────────────────────────────────────────────────────────

def _dial_options(angle):
    """(unified angle, cost) choices for one dial: the angle as read, or turned
   180° (pointer tail mistaken for the tip). An unread dial may take any angle."""
    # Unread dial: try every angle (every 2 degrees), at no cost
    if angle is None:
        return [(float(a), UNREAD_COST) for a in np.arange(0.0, 360.0, 2.0)]
    return [(angle, 0.0), ((angle + 180.0) % 360.0, FLIP_COST)]

def _pair_cost(lower_ang, upper_ang):
    """How far the upper dial's position between digits is from what the lower
   dial (one place to the right) says it must be, in fractions of a digit."""
    # e.g. the dial to the right shows 7.5 -> this dial should be 0.75 of the way to its next digit
    expected = (lower_ang / 36.0) / 10.0
    actual = (upper_ang / 36.0) % 1.0
    # the shortest distance around the circle, so 0.95 and 0.05 are only 0.1 apart
    return abs((actual - expected + 0.5) % 1.0 - 0.5)

def _resolve_dials(angles):
    """
   Pick one angle per dial so neighbouring dials agree. Each dial's position
   between two digits must match the dial to its right: if the 1,000 dial is
   at 7.5, the 10,000 dial is 0.75 of the way past its digit. A 180° mistake
   shifts a dial by 5 digits, which breaks that agreement with its neighbour.
   Solved exactly along the chain of dials (right -> left).
   """
    options = [_dial_options(a) for a in angles]
    cost = [c for _, c in options[0]]
    back = []
    for i in range(1, len(options)):
        new_cost, links = [], []
        for ang, own in options[i]:
            totals = [cost[j] + PAIR_WEIGHT * _pair_cost(options[i - 1][j][0], ang)
                      for j in range(len(options[i - 1]))]
            j = int(np.argmin(totals))
            new_cost.append(totals[j] + own)
            links.append(j)
        cost = new_cost
        back.append(links)

    # Start from the cheapest option for the last dial and follow the links back
    k = int(np.argmin(cost))
    chosen = [options[-1][k][0]]
    for i in range(len(options) - 1, 0, -1):
        k = back[i - 1][k]
        chosen.append(options[i - 1][k][0])
    return list(reversed(chosen))

def _digits_from_angles(angles):
    """Digits right -> left. Each dial's digit is rounded using the dial to its
   right, so a needle sitting right on a digit is read correctly."""
    # a / 36 = the needle's position in digits, e.g. 266 degrees -> 7.39
    values = [a / 36.0 for a in angles]
    digits = [int(values[0]) % 10]
    below = values[0]  # the dial to the right, as already decided (digit + its own fraction)
    for i in range(1, len(values)):
        # compare with the decided value, not the raw needle: a needle at 9.9 that
        # was read as 0 (the dial to its right had passed 0) must count as 0.0x here
        digits.append(int(round(values[i] - below / 10.0)) % 10)
        below = digits[-1] + below / 10.0
    return digits

# ── Circle detection ───────────────────────────────────────────────────────────

def _calibrate(img_arr):
    # ── Step 2: find the dial's circle ──
    # img_arr.shape is (height, width, colour channels)
    h, w = img_arr.shape[:2]
    if h < 60 or w < 60:
        print(f"        ⚠️ Crop too small ({w}×{h}) - skipping.")
        return None

    # Grey and slightly blurred: fewer false edges for the circle finder
    gray = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    circles = None
    # Look for circles 28-55% of the crop's size, from strict to less strict
    for param2 in HOUGH_PARAM2_LIST:
        circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=HOUGH_DP, minDist=min(h, w) // 2, param1=HOUGH_PARAM1, param2=param2, minRadius=int(0.28 * min(h, w)), maxRadius=int(0.55 * min(h, w)), )
        if circles is not None:
            break

    if circles is None:
        print("        ❌ No circle detected.")
        return None

    cx, cy, r = _avg_circles(circles, circles.shape[1])
    return cx, cy, r

def _hub_centre(img_arr, cx, cy, r):
    """
   Move the centre onto the needle's pivot hub. The fitted circle follows the
   printed ring, which can sit off the pivot in blurry or angled photos. The hub
   is the thickest dark region near the middle, so the peak of the distance
   transform of the dark pixels lands on its centre.
   """
    # Only look near the fitted centre; Otsu's method picks the dark/light threshold
    gray = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    search = np.zeros_like(gray)
    cv2.circle(search, (cx, cy), int(HUB_SEARCH_FRAC * r), 255, -1)
    thr, _ = cv2.threshold(blur[search > 0].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    dark = np.where((blur < thr) & (search > 0), 255, 0).astype(np.uint8)
    # Distance transform: each dark pixel gets its distance to the nearest light pixel,
    # so the highest value is in the middle of the thickest dark blob (the hub).
    dist = cv2.distanceTransform(dark, cv2.DIST_L2, 5)
    _, max_val, _, (hx, hy) = cv2.minMaxLoc(dist)

    if max_val < HUB_MIN_RADIUS_FRAC * r:
        return cx, cy
    return int(hx), int(hy)

# ── Masks ──────────────────────────────────────────────────────────────────────

def _make_full_dark_mask(gray, cx, cy, r):
    # ── Step 3: keep only the dark pixels that may be the needle ──
    # CLAHE evens out the contrast in each small area (helps with shadows and glare)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    eq = clahe.apply(blur)

    # Adaptive threshold: a pixel is "dark" if darker than its neighbourhood (white = 255 in the mask)
    binary = cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 8, )

    # Keep only a ring between 28% and 86% of the radius (no hub, no outer rim)
    annulus = np.zeros_like(binary)
    cv2.circle(annulus, (cx, cy), int(FULL_OUTER_MASK_FRAC * r), 255, -1)
    cv2.circle(annulus, (cx, cy), int(FULL_INNER_MASK_FRAC * r), 0, -1)
    binary = cv2.bitwise_and(binary, annulus)

    # Opening removes small specks; closing fills small holes in the needle
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    return binary

def _make_reading_mask(full_mask, cx, cy, r):

    """
   Mask used only for angle reading: middle annulus only.
   This suppresses outer printed digits and inner hub shadow.
   """
    ring = np.zeros_like(full_mask)
    cv2.circle(ring, (cx, cy), int(READ_OUTER_FRAC * r), 255, -1)
    cv2.circle(ring, (cx, cy), int(READ_INNER_FRAC * r), 0, -1)

    reading_mask = cv2.bitwise_and(full_mask, ring)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    reading_mask = cv2.morphologyEx(reading_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    reading_mask = cv2.morphologyEx(reading_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    return reading_mask

# ── Method 1: Ray-strip scorer ────────────────────────────────────────────────

def _ray_strip_score(binary, cx, cy, ang_deg, r0, r1, strip_half_width=STRIP_HALF_WIDTH, n=RAY_SAMPLES):
    # Score one ray from the centre at angle ang_deg: how much dark mask lies along it.
    # (ux, uy) points along the ray, (px, py) across it, for a strip a few pixels wide.
    h, w = binary.shape[:2]
    a = math.radians(ang_deg)

    ux = math.sin(a)
    uy = -math.cos(a)
    px = math.cos(a)
    py = math.sin(a)

    radii = np.linspace(r0, r1, n)

    support = []
    weighted_sum = 0.0

    # Walk outwards along the ray; at each step look across the strip
    for rr in radii:
        vals = []
        for off in range(-strip_half_width, strip_half_width + 1):
            x = int(round(cx + rr * ux + off * px))
            y = int(round(cy + rr * uy + off * py))
            if 0 <= x < w and 0 <= y < h:
                vals.append(1 if binary[y, x] > 0 else 0)

        hit = 1 if sum(vals) >= max(1, len(vals) // 2) else 0
        support.append(hit)

        # dark pixels further out count more (the needle's tip is what matters)
        if hit:
            weight = (rr / max(r1, 1.0)) ** 1.5
            weighted_sum += weight

    # best_run = the longest unbroken stretch of dark: a needle is one solid line
    best_run = 0
    cur_run = 0
    for s in support:
        if s:
            cur_run += 1
            best_run = max(best_run, cur_run)
        else:
            cur_run = 0

    total_hits = sum(support)

    score = 1.6 * weighted_sum + 0.8 * total_hits + 2.0 * best_run
    return float(score), int(total_hits), int(best_run)

def _ray_angle(reading_mask, cx, cy, r):
    # Method 1: try every angle and keep the ray with the best score
    best_ang = None
    best_score = -1e9

    r0 = READ_INNER_FRAC * r
    r1 = READ_OUTER_FRAC * r

    for ang in np.arange(0.0, 360.0, RAY_STEP_DEG):
        score, hits, run = _ray_strip_score(reading_mask, cx, cy, ang, r0, r1)

        if hits < RAY_MIN_HITS or run < RAY_MIN_RUN:
            continue
        # Also score the rays 3 degrees either side: a real needle is thick, so they
        # should be dark too; a thin printed line is not
        s1, _, _ = _ray_strip_score(reading_mask, cx, cy, (ang - NEIGHBOR_OFFSET_DEG) % 360.0, r0, r1, strip_half_width=1, n=60)
        s2, _, _ = _ray_strip_score(reading_mask, cx, cy, (ang + NEIGHBOR_OFFSET_DEG) % 360.0, r0, r1, strip_half_width=1, n=60)

        final_score = score + 0.20 * (s1 + s2)

        if final_score > best_score:
            best_score = final_score
            best_ang = float(ang)

    return best_ang

# ── Method 2: Contour estimator ───────────────────────────────────────────────

def _contour_angle(reading_mask, cx, cy, r):
    # Method 2: look at each dark blob (contour) in the mask and the direction it points in
    contours, _ = cv2.findContours(reading_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_ang = None
    best_score = -1e9

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 8:
            continue

        # Keep the blob's outline points that lie in the middle band of the dial
        pts = cnt[:, 0, :].astype(np.float32)
        dx = pts[:, 0] - cx
        dy = pts[:, 1] - cy
        dists = np.sqrt(dx**2 + dy**2)

        keep = (dists > 0.30 * r) & (dists < 0.78 * r)
        outer_pts = pts[keep]
        if len(outer_pts) < 5:
            continue

        # Unit vectors from the centre to each point; their average points along the blob
        vx = outer_pts[:, 0] - cx
        vy = outer_pts[:, 1] - cy
        norms = np.sqrt(vx**2 + vy**2) + 1e-6
        ux = vx / norms
        uy = vy / norms

        mean_x = float(np.mean(ux))
        mean_y = float(np.mean(uy))
        # strength near 1: all points in one direction (needle-like); near 0: spread around
        strength = float(np.hypot(mean_x, mean_y))

        if strength < 0.15:
            continue

        tip_x = cx + mean_x * 0.60 * r
        tip_y = cy + mean_y * 0.60 * r
        ang = _point_angle(cx, cy, tip_x, tip_y)

        score = 3.0 * strength + 0.005 * area
        if score > best_score:
            best_score = score
            best_ang = float(ang)

    return best_ang

# ── Method 3: Constrained Hough line estimator ────────────────────────────────

def _line_centre_dist(cx, cy, x1, y1, x2, y2):
    # Distance from the centre (cx, cy) to the straight line through the two end points
    num = abs((y2 - y1) * cx - (x2 - x1) * cy + x2 * y1 - y2 * x1)
    den = math.hypot(y2 - y1, x2 - x1) + 1e-6
    return num / den

def _line_angle(reading_mask, cx, cy, r):
    # Method 3: find straight line segments in the mask (probabilistic Hough transform)
    lines = cv2.HoughLinesP(reading_mask, rho=1, theta=np.pi / 180, threshold=LINE_HOUGH_THRESHOLD, minLineLength=int(LINE_MIN_LEN_FRAC * r), maxLineGap=LINE_MAX_GAP, )

    if lines is None:
        return None
    best_ang = None
    best_score = -1e9

    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):

        d1 = float(np.hypot(x1 - cx, y1 - cy))
        d2 = float(np.hypot(x2 - cx, y2 - cy))

        # one endpoint should be closer to center, the other farther out
        near = min(d1, d2)
        far = max(d1, d2)

        # Keep only lines that start near the centre and end in the needle's band
        if near > 0.40 * r:
            continue
        if far < 0.35 * r or far > 0.80 * r:
            continue

        # ...and that point at the centre (a needle does; a printed tick mark doesn't)
        lc = _line_centre_dist(cx, cy, x1, y1, x2, y2)
        if lc > 0.18 * r:
            continue

        # the end further from the centre is the needle's tip
        if d1 > d2:
            tip = (x1, y1)
        else:
            tip = (x2, y2)

        ang = _point_angle(cx, cy, tip[0], tip[1])

        length = float(np.hypot(x2 - x1, y2 - y1))
        score = length - 3.0 * lc

        if score > best_score:
            best_score = score
            best_ang = float(ang)

    return best_ang

# ── Angle combination ──────────────────────────────────────────────────────────

def _circular_diff_deg(a, b):
    # Difference between two angles going the short way round: 350 and 10 are 20 apart
    return abs((a - b + 180.0) % 360.0 - 180.0)

def _mean_angle_deg(angles):
    # Average of angles as an average of directions, so the mean of 350 and 10 is 0 (not 180)
    rs = np.radians(angles)
    x = np.mean(np.cos(rs))
    y = np.mean(np.sin(rs))
    return float((np.degrees(np.arctan2(y, x)) + 360.0) % 360.0)

def _combine_angles(candidates):

    """
   candidates: dict like {'ray': angle_or_None, 'contour': angle_or_None, 'line':
    angle_or_None}
       """
    # Drop the methods that found nothing
    valid = {k: v for k, v in candidates.items() if v is not None}

    if not valid:
        return None, 0.0, []

    # Build groups of mutually agreeing angles
    names = list(valid.keys())
    angles = [valid[n] for n in names]

    best_group = []
    best_spread = 999.0

    # For each method, collect the methods within 18 degrees of it. Keep the biggest
    # group; between groups of the same size, keep the tighter one (smaller spread).
    for i in range(len(angles)):
        group = [names[i]]
        base = angles[i]

        for j in range(len(angles)):
            if i == j:
                continue
            if _circular_diff_deg(base, angles[j]) <= 18.0:
                group.append(names[j])

        group_angles = [valid[n] for n in group]
        if len(group) > len(best_group):
            best_group = group
            diffs = []
            m = _mean_angle_deg(group_angles)
            for a in group_angles:
                diffs.append(_circular_diff_deg(a, m))
            best_spread = max(diffs) if diffs else 0.0
        elif len(group) == len(best_group) and len(group) > 0:
            group_angles = [valid[n] for n in group]
            m = _mean_angle_deg(group_angles)
            diffs = [_circular_diff_deg(a, m) for a in group_angles]
            spread = max(diffs) if diffs else 0.0
            if spread < best_spread:
                best_group = group
                best_spread = spread

    # The answer: the average angle of the agreeing group
    group_angles = [valid[n] for n in best_group]
    combined = _mean_angle_deg(group_angles)

    # confidence
    method_count = len(best_group)
    spread_penalty = min(best_spread / 18.0, 1.0)

    # ray+contour are correlated, so cap them lower if line is absent
    if set(best_group) == {"ray", "contour"}:
        base_conf = 0.65
    elif method_count == 3:
        base_conf = 0.95
    elif method_count == 2:
        base_conf = 0.78
    else:
        base_conf = 0.45

    conf = max(0.05, base_conf * (1.0 - 0.6 * spread_penalty))
    return combined, conf, best_group

# ── Needle reading ─────────────────────────────────────────────────────────────

def _read_needle(img_arr, cx, cy, r, gauge_index, debug):
    # ── Steps 3-5 for one dial ──
    gray = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY)

    full_mask = _make_full_dark_mask(gray, cx, cy, r)
    reading_mask = _make_reading_mask(full_mask, cx, cy, r)

    # the three methods, each on the same mask
    ray_ang = _ray_angle(reading_mask, cx, cy, r)
    contour_ang = _contour_angle(reading_mask, cx, cy, r)
    line_ang = _line_angle(reading_mask, cx, cy, r)

    print(f"      📎 Candidates: " f"ray={f'{ray_ang:.1f}°' if ray_ang is not None else 'None'}      " f"contour={f'{contour_ang:.1f}°' if contour_ang is not None else 'None'}   " f"line={f'{line_ang:.1f}°' if line_ang is not None else 'None'}" )

    combined_ang, conf, used = _combine_angles({"ray": ray_ang, "contour": contour_ang, "line": line_ang} )

    if combined_ang is None:
        print("     ❌ No usable angle candidates.")
        if debug:
            _save_debug(f"failed_binary_{gauge_index}.png", reading_mask)
        return None, None, None, 0.0

    # Angle -> digit happens in _run_dial; here, also a tip point for the pictures
    raw_rel_ang = _relative_angle(combined_ang)

    tip_x = int(round(cx + 0.65 * r * math.sin(math.radians(combined_ang))))
    tip_y = int(round(cy - 0.65 * r * math.cos(math.radians(combined_ang))))
    tip = (tip_x, tip_y)

    print(f"      🎯 Combined: abs={combined_ang:.1f}° " f"raw_rel={raw_rel_ang:.1f}°     confidence={conf:.2f}   using={used}" )

    if debug:
        # Debug picture ("storyboard"): mask on the left, dial with circle, ticks and needle on the right
        vis = img_arr.copy()
        cv2.circle(vis, (cx, cy), r, (0, 0, 220), 2)
        _draw_ticks(vis, cx, cy, r)
        cv2.arrowedLine(vis, (cx, cy), tip, (220, 0, 0), 2, tipLength=0.15)
        cv2.circle(vis, tip, 5, (0, 0, 220), -1)
        cv2.putText(vis, f"conf={conf:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 160, 0), 2, )

        bin_bgr = cv2.cvtColor(reading_mask, cv2.COLOR_GRAY2BGR)
        board = np.hstack((bin_bgr, vis))
        path = _save_debug(f"storyboard_dial_{gauge_index}.png", board)
        print(f"     Saved: {path}")

    return tip, combined_ang, raw_rel_ang, conf

# ── Single dial pipeline ───────────────────────────────────────────────────────

def _run_dial(img_arr, counter_clockwise, gauge_index, debug, hub_centre=False):
    # Step 1: resize the crop to CROP_SIZE px wide (the tuning above assumes that size)
    h, w = img_arr.shape[:2]
    if w != CROP_SIZE:
        scale = CROP_SIZE / w
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        img_arr = cv2.resize(img_arr, (CROP_SIZE, max(1, round(h * scale))), interpolation=interp)

    calib = _calibrate(img_arr)
    if calib is None:
        if debug:
            _save_debug(f"failed_crop_{gauge_index}.png", img_arr)
        return 0, 0.0, 0.0

    cx, cy, r = calib
    print(f"        ⭕ Circle: centre=({cx},{cy}) r={r}px")
    # 5-dial meters: measure from the needle's hub instead of the printed ring's centre
    if hub_centre:
        hx, hy = _hub_centre(img_arr, cx, cy, r)
        if (hx, hy) != (cx, cy):
            print(f"        🎯 Hub: centre=({hx},{hy})  moved {math.hypot(hx - cx, hy - cy):.1f}px")
        cx, cy = hx, hy
    tip, _, raw_rel_ang, conf = _read_needle(img_arr, cx, cy, r, gauge_index, debug)

    if tip is None:
        if debug:
            _save_debug(f"failed_crop_{gauge_index}.png", img_arr)
        return 0, None, 0.0

    # Step 6 (first half): angle -> digit, after mirroring counter-clockwise dials
    rel_ang_cw = _to_unified_cw(raw_rel_ang, counter_clockwise)
    digit = _digit_from_angle(rel_ang_cw)

    print(f"        🔄 Dial direction: {'CCW ↺' if counter_clockwise else 'CW ↻'}")
    print(f"        📐 Unified CW angle={rel_ang_cw:.1f}° -> lower digit={digit}")
    return int(digit), float(rel_ang_cw), float(conf)
# ── Public API ─────────────────────────────────────────────────────────────────

def r_main(cropped_gauges, debug=False, first_ccw=False, hub_centre=False):
    # ── r_main: read every dial crop, then make the dials agree ──
    n = len(cropped_gauges)
    if n == 0:
        print("   ⚠️ No gauge crops to read.")
        return 0, []

    print(f"\n{'═' * 60}")
    print(f"     Reading {n} dial(s)     [right -> left]")
    print(f"{'═' * 60}")

    digits = []
    rel_angles = []
    confidences = []

    # Read each dial on its own first
    for i, crop in enumerate(cropped_gauges):
        ccw = (i % 2 == 1) != first_ccw   # default: 1k=CW, 10k=CCW, 100k=CW, 1M=CCW
        place = 1000 * (10 ** i)

        print(f"\n    ── Dial {i+1}   [{place:>12,} place]   " f"({'CCW ↺' if ccw else 'CW ↻'})    " f"{crop.shape[1]}×{crop.shape[0]} px" )

        d, a, c = _run_dial(crop, counter_clockwise=ccw, gauge_index=i + 1, debug=debug, hub_centre=hub_centre, )

        digits.append(d)
        rel_angles.append(a)
        confidences.append(c)

    print(f"\n     Raw digits    (right->left) : {digits}")
    print(f"     Rel angles     (right->left) : {[f'{a:.1f}°' if a is not None else 'None' for a in rel_angles]}")
    print(f"     Confidence     (right->left) : {[f'{c:.2f}' for c in confidences]}")
    print("\n   Checking neighbouring dials agree ...")
    # Step 6 (second half): fix needles that disagree with their neighbours, then round to digits
    chosen = _resolve_dials(rel_angles)
    for i, (a, b) in enumerate(zip(rel_angles, chosen)):
        if a is None:
            print(f"    🔧 Dial {i+1}: unread -> {b:.1f}° (inferred from neighbours)")
        elif _circular_diff_deg(a, b) > 1.0:
            print(f"    🔧 Dial {i+1}: {a:.1f}° -> {b:.1f}°")
    corrected = _digits_from_angles(chosen)
    print(f"    Corrected   (right->left) : {corrected}")

    # Digits right -> left: digit i is worth 1000 x 10^i cubic feet
    reading = sum(d * 1000 * (10 ** i) for i, d in enumerate(corrected))
    left_to_right = list(reversed(corrected))
    left_str = "".join(str(d) for d in left_to_right)

    print(f"\n{'═' * 60}")
    print(f"    Dials (left->right) : {left_to_right}")
    print(f"    Meter reading      : {left_str},000 cubic feet")
    print(f"    Numeric value      : {reading:,}")
    print(f"{'═' * 60}\n")

    return int(reading), left_to_right
