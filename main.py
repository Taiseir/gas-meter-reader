"""
main.py - read an analog gas meter from photos, folders or the Raspberry Pi camera.

  python main.py                                 the sample image
  python main.py photo.jpg --meter 5-dial        one photo (JPG, PNG or iPhone HEIC)
  python main.py folder --meter auto             every photo in a folder, each on its own
  python main.py photos --vote --meter 5-dial    photos of one reading, voted dial by dial
  python main.py captures --by-folder            one subfolder per day, each into its own readings.csv
  python main.py --camera --every 900            the Pi camera, a reading every 15 minutes

Results go to photo_readings.csv (camera readings to readings.csv).
"""
import argparse
import csv
import datetime
import re
from collections import Counter
from pathlib import Path
from time import sleep

import cv2

import image_io
import reading_pose
from detection_local import d_main
from reading_main import r_main

# ── Settings ─────────────────────────────────────────────────────────────────
DEBUG = True          # save pictures of each step in debug_detection/ and debug_reading/
SHOTS = 5             # camera photos per reading; each dial takes the digit most agree on
SHOT_GAP = 2.0        # seconds between those photos
KEEP_CAPTURES = 500   # newest camera photos kept in GM_captured_images (about 2 GB)
DARK_LEVEL = 15       # mean brightness (0-255) below which a photo is "too dark to read"

# dials = how many make up the reading; first_ccw = the 1,000 dial turns counter-clockwise;
# hub_centre = the old reader measures needles from the hub instead of the printed ring
METERS = {
    "4-dial": {"dials": 4, "first_ccw": False, "hub_centre": False},
    "5-dial": {"dials": 5, "first_ccw": True, "hub_centre": True},
}
METER, AUTO = "4-dial", "auto"   # default layout; "auto" = the model counts the dials
READERS = ("model", "opencv")
READER = "model" if reading_pose.MODEL_PATH.exists() else "opencv"

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_IMAGE = BASE_DIR / "GM_sample_images" / "meter1.jpg"
CAPTURE_DIR = BASE_DIR / "GM_captured_images"
READINGS_CSV = BASE_DIR / "readings.csv"              # camera readings
PHOTO_READINGS_CSV = BASE_DIR / "photo_readings.csv"  # photos and folders
FOLDER_CSV_NAME = "readings.csv"  # --by-folder: one inside each subfolder
ANNOTATED_DIR = "annotated"       # --annotate: marked-up copies, next to the photos
PHOTO_CSV_COLUMNS = ["read_at", "taken_at", "folder", "photos", "meter", "reading_cubic_feet",
                     "digits", "agreement", "reader", "note"]
CAMERA_CSV_COLUMNS = ["timestamp", "meter", "reading_cubic_feet", "agreement", "images"]
TIME = "%Y-%m-%d %H:%M:%S"


# ── Meter type and model ─────────────────────────────────────────────────────
_model_error = []  # holds the error after a failed load, so it is printed only once


def _model_ready():
    """Load the keypoint model once. If it can't load, say why (once) and return False:
    the OpenCV reader is used instead."""
    if not _model_error:
        try:
            reading_pose._load(reading_pose.MODEL_PATH)
            return True
        except Exception as exc:
            _model_error.append(exc)
            print(f"  Keypoint model not usable ({exc}).\n"
                  "  Using the OpenCV reader. Fix: pip install -U -r requirements.txt")
    return False


def resolve_meter(paths, reader=None):
    """--meter auto: each photo votes for the type its reading dials show (4 or 5);
    returns the most common one, or None."""
    if (reader or READER) != "model" or not _model_ready():
        print("  --meter auto needs the keypoint model (--reader model). Give --meter 4-dial or 5-dial.")
        return None
    votes = []
    for p in paths:
        try:
            found = reading_pose.detect(reading_pose.load_image(p))
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"  {Path(p).name}: {exc}")
            continue
        votes.append(reading_pose.meter_from_dials(
            reading_pose.order_dials([d for d in found if d["cls"] == "reading"])))
    n, counted, s = len(votes), Counter(v for v in votes if v), "s" if len(votes) != 1 else ""
    if not counted:
        print(f"  Meter type: not found (fewer than 4 reading dials on {'all ' if n > 1 else ''}{n} photo{s})")
        return None
    meter, backing = counted.most_common(1)[0]
    print(f"  Meter type: {meter}  (found by the model; {backing} of {n} photo{s})")
    return meter


# ── Reading one photo ────────────────────────────────────────────────────────
_last_pose = {}  # the model's last result {"path", "result"}, reused by --annotate


def read_one(path, meter, reader=None):
    """Read one photo: (reading, digits left -> right), or (None, None)."""
    reader = reader or READER
    if meter == AUTO:
        meter = resolve_meter([path], reader)
        if meter is None:
            return None, None
    print(f"\n{'─' * 60}\n    Image : {path}\n    Meter : {meter}\n{'─' * 60}")
    if reader == "model" and _model_ready():
        reading, digits = _read_with_model(path, meter)
    else:
        reading, digits = _read_with_opencv(path, meter)
    if reading is not None:
        print(f"    DIGITS (L -> R) : {digits}\n    FINAL READING   : {reading:,} cubic feet\n{'=' * 62}")
    return reading, digits


def _read_with_model(path, meter):
    """The keypoint model (reading_pose.py)."""
    need = METERS[meter]["dials"]
    r = reading_pose.read_pose(path, meter=meter, debug=DEBUG)
    _last_pose.update(path=str(path), result=r)
    n_test = sum(d["cls"] == "test" for d in r["found"])
    print(f"    Reader: keypoint model. Found {len(r['dials'])} reading dial(s) and {n_test} test dial(s).")
    if len(r["digits"]) != need:  # a missing dial would shift every digit, so don't guess
        print(f"  A {meter} meter has {need} reading dials - no reading from this photo.")
        return None, None
    for i, d in enumerate(r["dials"]):  # dial 1 is the 1,000 place, the last digit
        angle = "not read, filled in from its neighbours" if d.get("angle") is None else f"{d['angle']:6.1f} deg"
        print(f"    Dial {i + 1}  [{1000 * 10 ** i:>12,} place]  digit {r['digits'][need - 1 - i]}  {angle}")
    return r["reading"], list(r["digits"])


def _read_with_opencv(path, meter):
    """The older reader: YOLO cuts out the dials (detection_local.py), OpenCV finds
    each needle and turns the angles into digits (reading_main.py)."""
    layout = METERS[meter]
    crops = d_main(image_path=str(path), expected_gauges=layout["dials"], debug=DEBUG)
    if not crops:
        print("  No dials found.")
        return None, None
    reading, digits = r_main(crops, debug=DEBUG, first_ccw=layout["first_ccw"], hub_centre=layout["hub_centre"])
    return reading, list(digits)


# ── Several photos of one reading: vote ──────────────────────────────────────
def vote(digit_lists):
    """Combine readings of one meter dial by dial: each dial takes the digit most photos
    agree on; a tie goes to the photo most in line with the others. digit_lists holds
    one list per photo (None if unread). Returns (reading or None, agreement), where
    agreement is the fewest photos backing any dial's digit, e.g. 3 (of 5)."""
    usable = [d for d in digit_lists if d]
    if not usable:
        return None, 0
    # only photos with the most common number of dials can be lined up with each other
    n_dials = max(set(map(len, usable)), key=[len(d) for d in usable].count)
    usable = [d for d in usable if len(d) == n_dials]
    anchor = max(usable, key=lambda a: sum(x == y for b in usable for x, y in zip(a, b)))
    digits, agreement = [], len(usable)
    for i in range(n_dials):
        counts = Counter(d[i] for d in usable)
        tied = [v for v, c in counts.items() if c == max(counts.values())]
        digits.append(anchor[i] if anchor[i] in tied else tied[0])
        agreement = min(agreement, counts[digits[-1]])
    return int("".join(map(str, digits))) * 1000, agreement   # digits 3,5,6,0 = 3,560,000 cubic feet


def read_and_vote(paths, meter):
    """Read each photo, then vote. Returns (reading, agreement, number of photos, meter)."""
    if meter == AUTO:
        meter = resolve_meter(paths)
        if meter is None:
            return None, 0, len(paths), AUTO
    results = []
    for p in paths:
        try:
            results.append(read_one(p, meter)[1])
        except Exception as exc:  # the other photos can still vote
            print(f"  {Path(p).name}: {exc}")
            results.append(None)
    reading, agreement = vote(results)
    print(f"{'━' * 62}\n    VOTE OVER {len(paths)} PHOTOS  ({meter})")
    for p, d in zip(paths, results):
        print(f"    {Path(p).name:<28} {''.join(map(str, d)) if d else 'no reading'}")
    if reading is None:
        print("    RESULT: no photo could be read")
    else:
        low = "" if agreement * 2 > len(paths) else "   (low agreement - check the photos)"
        print(f"    RESULT: {reading:,} cubic feet   (weakest dial: {agreement} of {len(paths)} agree){low}")
    return reading, agreement, len(paths), meter


# ── Photos one by one, and CSV files ─────────────────────────────────────────
def _collect_images(paths):
    """The photos in the given files and folders."""
    images = []
    for p in map(Path, paths):
        images.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in image_io.IMAGE_EXTS)
                      if p.is_dir() else [p])
    return images


def _taken_at(path):
    """When a photo was taken: from its EXIF data, else from a Pi capture path
    (<YYYY-MM-DD>/<HHMMSS>.jpg)."""
    p = Path(path)
    t = image_io.taken_at(p)
    if t is None and re.fullmatch(r"\d{6}", p.stem) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.parent.name):
        try:
            t = datetime.datetime.strptime(p.parent.name + p.stem, "%Y-%m-%d%H%M%S")
        except ValueError:
            pass
    return t


def _photo_row(paths, meter, reading, digits, auto, note="", agreement=""):
    """One row of PHOTO_CSV_COLUMNS; taken_at is the earliest photo's time."""
    taken = [t for t in map(_taken_at, paths) if t]
    return {"read_at": datetime.datetime.now().strftime(TIME),
            "taken_at": min(taken).strftime(TIME) if taken else "",
            "folder": str(Path(paths[0]).resolve().parent),
            "photos": " ".join(Path(p).name for p in paths),
            "meter": (f"{meter} (auto)" if auto else meter) if meter else "",
            "reading_cubic_feet": "" if reading is None else reading,
            "digits": "".join(map(str, digits)) if digits else "",
            "agreement": agreement, "reader": READER, "note": note}


def save_photo_readings(rows, path, columns=PHOTO_CSV_COLUMNS):
    """Add rows (dicts) to a CSV file, with the header first if the file is new."""
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerows({k: row.get(k, "") for k in columns} for row in rows)
    print(f"    Saved {len(rows)} row(s) to {path}")


def annotated_path(photo):
    """Where --annotate saves the marked-up copy of a photo."""
    return Path(photo).parent / ANNOTATED_DIR / (Path(photo).stem + ".jpg")


def save_annotated(photo, row):
    """Save a copy of the photo with the dials, needles and reading drawn on it."""
    got = row["reading_cubic_feet"] != ""
    r = _last_pose.get("result") if _last_pose.get("path") == str(photo) else None  # not read twice
    head = (f"{row['reading_cubic_feet']:,} cubic feet   {row['meter']}" if got else
            f"No reading: {row['note'] or 'not read'}")
    info = f"{Path(photo).name}" + (f"   taken {row['taken_at']}" if row["taken_at"] else "") + \
        f"   reader: {row['reader']}"
    out = reading_pose.annotate(image_io.load_image(photo), r, [head, info], good=got)
    dest = annotated_path(photo)
    dest.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(dest), out, [cv2.IMWRITE_JPEG_QUALITY, 85])


def read_photos(paths, meter_arg, annotate=False):
    """Read each photo on its own. Returns one CSV row per photo; "note" says why a
    photo has no reading. With annotate, a marked-up copy of each is saved too."""
    auto, rows = meter_arg == AUTO, []
    for img in paths:
        meter = reading = digits = None
        note = ""
        _last_pose.clear()  # forget the previous photo's model result
        try:
            # [::8, ::8] = every 8th pixel each way: much faster, about the same average
            if float(image_io.load_image(img)[::8, ::8].mean()) < DARK_LEVEL:
                note = "too dark to read"
                print(f"  {Path(img).name}: too dark to read - skipped")
            else:
                meter = resolve_meter([img]) if auto else meter_arg  # a folder may hold several meters
                if meter is None:
                    note = "meter type not found"
                else:
                    reading, digits = read_one(img, meter)
                    note = "" if reading is not None else "dials not found"
        except Exception as exc:  # one bad photo shouldn't stop the folder
            print(f"  {Path(img).name}: {exc}")
            meter, reading, digits, note = None, None, None, str(exc)
        rows.append(_photo_row([img], meter, reading, digits, auto, note))
        if annotate:
            try:
                save_annotated(img, rows[-1])
            except Exception as exc:
                print(f"  {Path(img).name}: no annotated copy ({exc})")
    if len(rows) > 1:  # a summary, one line per photo
        print(f"{'━' * 62}\n    {len(rows)} IMAGES  ({meter_arg})")
        for r in rows:
            shown = (f"{r['reading_cubic_feet']:,} cubic feet" if r["reading_cubic_feet"] != "" else
                     f"no reading ({r['note'] or 'not read'})")
            kind = f"  {r['meter'].split()[0] if r['meter'] else 'type?'}" if auto else ""
            print(f"    {r['photos']:<24}{kind}  {shown}")
    return rows


def read_by_folder(parent, meter_arg, redo=False, annotate=False):
    """Read each subfolder of `parent` (e.g. one per day) into its own readings.csv.
    Photos already in that CSV are skipped, so a second run reads only new photos;
    redo=True starts afresh. With annotate, a photo already in the CSV but without a
    marked-up copy is read again for the picture only."""
    parent = Path(parent)
    folders = sorted(p for p in parent.iterdir() if p.is_dir() and _collect_images([p])) if parent.is_dir() else []
    if not folders:
        print(f"No subfolders with photos in {parent}")
        return
    summary = []
    for folder in folders:
        csv_path = folder / FOLDER_CSV_NAME
        if redo and csv_path.exists():
            csv_path.unlink()
        seen = set()  # the photos already in this folder's CSV
        if csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    seen.update((row.get("photos") or "").split())
        photos = _collect_images([folder])
        new = [p for p in photos if p.name not in seen]
        redraw = [p for p in photos if p.name in seen and not annotated_path(p).exists()] if annotate else []
        print(f"\n{'#' * 62}\n  {folder.name}: {len(photos)} photos, {len(new)} to read, "
              f"{len(redraw)} to annotate\n{'#' * 62}")
        read_photos(redraw, meter_arg, annotate=True)  # their rows are already in the CSV
        rows = read_photos(new, meter_arg, annotate)
        if rows:
            try:
                save_photo_readings(rows, csv_path)
            except PermissionError:
                print(f"  Could not write {csv_path} - is it open in Excel? Close it and run again.")
                rows = []
        got = [r for r in rows if r["reading_cubic_feet"] != ""]
        latest = max(got, key=lambda r: r["taken_at"] or r["photos"])["reading_cubic_feet"] if got else None
        dark = sum(r["note"] == "too dark to read" for r in rows)
        summary.append(f"    {folder.name:<16}{len(photos):>7}{len(rows):>6}{len(got):>6}{dark:>6}   "
                       + ("-" if latest is None else f"{latest:,}"))
    print(f"{'━' * 62}\n    {parent}   ({meter_arg})\n"
          f"    {'folder':<16}{'photos':>7}{'new':>6}{'read':>6}{'dark':>6}   latest reading")
    print("\n".join(summary))


# ── Raspberry Pi camera ──────────────────────────────────────────────────────
def camera_loop(meter, every=0, shots=SHOTS):
    """Take `shots` photos, read and vote, add the result to readings.csv.
    Repeat every `every` seconds until Ctrl-C (0 = only once)."""
    from RP_Camera.capture import CameraController  # needs picamera2, which only the Pi has
    camera = CameraController(save_dir=CAPTURE_DIR, keep=KEEP_CAPTURES)
    try:
        while True:
            started, names = datetime.datetime.now(), []
            for k in range(shots):
                if k:
                    sleep(SHOT_GAP)
                names.append(camera.capture()[0])
                print(f"  Photo {k + 1}/{shots}: {names[-1]}")
            reading, agreement, n, used = read_and_vote([CAPTURE_DIR / f for f in names], meter)
            save_photo_readings([{"timestamp": started.strftime(TIME),
                                  "meter": f"{used} (auto)" if meter == AUTO else used,
                                  "reading_cubic_feet": "" if reading is None else reading,
                                  "agreement": f"{agreement}/{n}", "images": " ".join(names)}],
                                READINGS_CSV, CAMERA_CSV_COLUMNS)
            if not every:
                break
            wait = max(every - (datetime.datetime.now() - started).total_seconds(), 0)
            print(f"  Next photo in {wait:.0f} s (Ctrl-C to stop)")
            sleep(wait)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        camera.stop()  # always release the camera, even after Ctrl-C or an error


# ── Command line ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="photos or folders (none: the sample image)")
    ap.add_argument("--meter", choices=sorted(METERS) + [AUTO], default=METER,
                    help=f"meter layout, or auto to let the model count the dials (default: {METER})")
    ap.add_argument("--reader", choices=READERS, default=READER,
                    help=f"model = keypoint model, opencv = older needle finder (default: {READER})")
    ap.add_argument("--vote", action="store_true", help="the photos show one reading: vote dial by dial")
    ap.add_argument("--by-folder", action="store_true",
                    help=f"read each subfolder into its own {FOLDER_CSV_NAME}, skipping photos already in it")
    ap.add_argument("--redo", action="store_true", help="with --by-folder: read every photo again")
    ap.add_argument("--annotate", action="store_true",
                    help=f"also save each photo with the reading drawn on it, in '{ANNOTATED_DIR}' next to it")
    ap.add_argument("--csv", type=Path, default=PHOTO_READINGS_CSV, metavar="FILE",
                    help=f"add the results to FILE (default: {PHOTO_READINGS_CSV.name})")
    ap.add_argument("--no-csv", action="store_true", help="don't save a CSV")
    ap.add_argument("--camera", action="store_true", help="take the photos with the Raspberry Pi camera")
    ap.add_argument("--every", type=float, default=0, metavar="SECONDS",
                    help="with --camera: a reading every SECONDS until Ctrl-C (default: once)")
    ap.add_argument("--shots", type=int, default=SHOTS, help=f"with --camera: photos per reading (default: {SHOTS})")
    args = ap.parse_args()
    READER = args.reader  # every function above uses the chosen reader
    if args.by_folder and not args.images:
        ap.error("--by-folder needs the folder that holds the day folders")
    if args.by_folder and args.vote:
        ap.error("--by-folder reads each photo on its own; it can't be combined with --vote")

    print("Gas Meter Reader started. Press Ctrl-C to stop.")
    images = [] if args.by_folder else _collect_images(args.images)
    if args.images and not images and not args.by_folder:
        print(f"No photos found ({', '.join(sorted(image_io.IMAGE_EXTS))}).")
    elif args.camera:
        camera_loop(args.meter, args.every, max(1, args.shots))
    elif args.by_folder:
        for parent in args.images:
            read_by_folder(parent, args.meter, args.redo, args.annotate)
    elif images and args.vote:
        reading, agreement, n, meter = read_and_vote(images, args.meter)
        if not args.no_csv:
            digits = f"{reading // 1000:0{METERS[meter]['dials']}d}" if reading is not None else ""
            save_photo_readings([_photo_row(images, meter if meter != AUTO else None, reading, digits,
                                            args.meter == AUTO, "" if reading is not None else
                                            "no photo could be read", f"{agreement}/{n}")], args.csv)
    elif images:
        rows = read_photos(images, args.meter, args.annotate)
        if not args.no_csv:
            save_photo_readings(rows, args.csv)
    elif SAMPLE_IMAGE.exists():
        read_one(SAMPLE_IMAGE, args.meter)
    else:
        print(f"No photos given, and no sample image at {SAMPLE_IMAGE}")
