"""
main.py - end-to-end gas meter pipeline

Recovered from the Spring 2026 PDF export on 2026-10-27.
Indentation and line breaks were rebuilt from the printout; logic is unchanged.
"""

"""
main.py
=======
End-to-end gas meter pipeline.


Reading order in this version:
- Dial 1 = top-right dial (1,000 place), then the top row right -> left.
- On a 5-dial meter the 10,000,000 dial is bottom-left and comes last.
- Other bottom-row dials ("half foot", "five feet") are test dials and
  are not part of the reading.

Pick the layout with --meter (see METERS):
      4-dial: D1..D4 = top row right -> left    (1,000 .. 1,000,000)
      5-dial: D1..D4 = top row right -> left, D5 = bottom-left (10,000,000)
      auto:   the keypoint model counts the reading dials (4 or 5); with
              several photos (--vote, --camera) the type is voted over all of
              them first. Needs --reader model. Right on 178/185 held-out photos
              one at a time; every miss was a 4-dial meter read as 5-dial.

Usage:
      python main.py                                  sample image
      python main.py photo.jpg --meter 5-dial         one photo
      python main.py path\\to\\folder --meter 5-dial    every photo in a folder
      python main.py --camera --meter 5-dial          one photo from the Pi camera
      python main.py --camera --every 900 --meter 5-dial
                                                      a reading every 15 minutes until Ctrl-C
      python main.py photos\\ --vote --meter 5-dial   photos of the same reading, voted
Photos can be JPG, PNG or HEIC (iPhone). Photos and folders given on the
command line are read and the results appended to photo_readings.csv (one row
per photo, or one row for a --vote; --csv FILE to pick the file, --no-csv to
skip), with the time each photo was taken.
      python main.py path\\to\\captures --by-folder --meter 4-dial
                                                      captures\\<day>\\*.jpg -> captures\\<day>\\readings.csv;
                                                      run again later and only new photos are read;
                                                      all days together: captures\readings.xlsx
Photos too dark to read (night) are noted as such without running the reader.
--annotate (photos, folders, --by-folder) also saves a copy of each photo with
the dials, needles, digits and reading drawn on it, in an "annotated" folder
next to the photos (reading_pose.annotate).
Each camera reading takes SHOTS photos and votes dial by dial (--shots to change).
Camera readings are appended to readings.csv.

Readers (--reader):
      model:  the dial keypoint model (reading_pose.py, models/dial_pose.pt);
              the default when that file exists
      opencv: the older YOLO boxes + OpenCV needle finder (detection_local.py
              + reading_main.py)
"""

from pathlib import Path
from time import sleep
from collections import Counter
import csv
import datetime
import re

from detection_local import d_main
from reading_main import r_main
import cv2

import image_io
import reading_pose

DEBUG = True
SAMPLE_IMAGE = "meter1.jpg"
KEEP_CAPTURES = 500  # newest camera photos kept in GM_captured_images (about 2 GB)
SHOTS = 5            # camera photos per reading; each dial takes the digit most agree on
SHOT_GAP = 2.0       # seconds between those photos

# Meter layouts. "dials" is how many dials make up the reading; "first_ccw" is
# True when the 1,000 dial (top-right) turns counter-clockwise; "hub_centre"
# measures needle angles from the pointer's hub rather than the printed ring.
METERS = {
    # Four reading dials in the top row; 1,000 dial turns clockwise (Hale Laulima).
    "4-dial": {"dials": 4, "first_ccw": False, "hub_centre": False},
    # Four dials in the top row plus the 10,000,000 dial bottom-left;
    # 1,000 dial turns counter-clockwise.
    "5-dial": {"dials": 5, "first_ccw": True, "hub_centre": True},
}
METER = "4-dial"  # default; override with --meter
AUTO = "auto"     # --meter auto: the keypoint model works out the layout
# Held-out test locations, single photos: model 78/105 exact, opencv 32/105.
READERS = ("model", "opencv")
READER = "model" if reading_pose.MODEL_PATH.exists() else "opencv"  # override with --reader
IMAGE_EXTS = image_io.IMAGE_EXTS  # .jpg .jpeg .png .heic .heif

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "GM_sample_images"
CAPTURE_DIR = BASE_DIR / "GM_captured_images"
CAPTURE_DIR.mkdir(exist_ok=True)
READINGS_CSV = BASE_DIR / "readings.csv"              # camera readings
PHOTO_READINGS_CSV = BASE_DIR / "photo_readings.csv"  # photos/folders given on the command line
FOLDER_CSV_NAME = "readings.csv"  # --by-folder: written inside each subfolder
ANNOTATED_DIR = "annotated"       # --annotate: marked-up copies go in this folder next to the photos
DARK_LEVEL = 15   # mean brightness (0-255) below which a photo is "too dark to read";
                  # night photos from the Kahawai camera were 1.5-9.5, the darkest one read was 42

def _digits_to_reading(digits_in_order):
    return int("".join(str(d) for d in digits_in_order)) * 1000

def _place_name_from_index(index, n_dials):
    power = index
    return f"{1000 * (10 ** power):,}"

def reading_loop(image_path=None, meter=METER, capture_time=None, with_digits=False, reader=None):
    """Read one photo. Returns the reading (or None); with_digits=True returns
    (reading, digits) where digits is the list of digits left -> right."""
    reader = reader or READER
    if meter == AUTO:
        meter = resolve_meter([image_path if image_path is not None else SAMPLE_DIR / SAMPLE_IMAGE], reader)
        if meter is None:
            return (None, None) if with_digits else None
    reading, digits = _read_one(image_path, meter, capture_time, reader)
    return (reading, digits) if with_digits else reading

def detect_meter(paths):
    """Meter type from the keypoint model's count of reading dials, voted over
    the photos. Returns (meter or None, photos backing it, photos looked at)."""
    votes = []
    for p in paths:
        try:
            found = reading_pose.detect(reading_pose.load_image(p))
        except (FileNotFoundError, RuntimeError) as exc:
            print(f"  {Path(p).name}: {exc}")
            continue
        votes.append(reading_pose.meter_from_dials(
            reading_pose.order_dials([d for d in found if d["cls"] == "reading"])))
    counted = [v for v in votes if v]
    if not counted:
        return None, 0, len(votes)
    meter, backing = Counter(counted).most_common(1)[0]
    return meter, backing, len(votes)

def resolve_meter(paths, reader=None):
    """--meter auto: the meter type for these photos (of one meter), or None."""
    if (reader or READER) != "model" or not _model_ready():
        print("  --meter auto needs the keypoint model (--reader model). Give --meter 4-dial or 5-dial.")
        return None
    meter, backing, n = detect_meter(paths)
    if meter is None:
        print(f"  Meter type: not found (fewer than 4 reading dials on {'all ' if n > 1 else ''}"
              f"{n} photo{'s' if n != 1 else ''}) - no reading.")
    else:
        print(f"  Meter type: {meter}  (found by the model; {backing} of {n} photo{'s' if n != 1 else ''})")
    return meter

_model_error = []

def _model_ready():
    """Load the keypoint model once. If it can't be loaded (file missing, or an
    ultralytics older than 8.4 that doesn't know YOLO26), say why once and
    return False so the OpenCV reader is used instead."""
    if _model_error:
        return False
    try:
        reading_pose._load(reading_pose.MODEL_PATH)
        return True
    except Exception as exc:
        _model_error.append(exc)
        print(f"  Keypoint model not usable ({exc}).")
        print("  Using the OpenCV reader. Fix: pip install -U -r requirements.txt")
        return False

_last_pose = {}  # the keypoint model's last result: {"path", "result"}

def _read_with_model(image_path, meter):
    """Keypoint model reading of one photo: (reading, digits left -> right) or (None, None)."""
    need = METERS[meter]["dials"]
    r = reading_pose.read_pose(image_path, meter=meter, debug=DEBUG)
    _last_pose.clear()
    _last_pose.update(path=str(image_path), result=r)  # for --annotate
    n_test = sum(d["cls"] == "test" for d in r["found"])
    print(f"  Found {len(r['dials'])} reading dial(s) and {n_test} test dial(s).")
    if len(r["digits"]) != need:
        # a missing dial would shift every digit, so don't guess
        print(f"  A {meter} meter has {need} reading dials - no reading from this photo.")
        return None, None
    print("\n" + "=" * 62)
    print("    DIAL-BY-DIAL  (Dial 1 = 1,000 place)")
    print("=" * 62)
    for i, d in enumerate(r["dials"]):
        place = _place_name_from_index(i, need)
        angle = "not read, filled in from its neighbours" if d.get("angle") is None else f"{d['angle']:6.1f} deg"
        print(f"    Dial {i + 1}   [{place:>12} place]   digit {r['digits'][need - 1 - i]}   {angle}")
    if DEBUG:
        print("    Debug image: debug_reading/pose_reading.png")
    return r["reading"], list(r["digits"])

def _read_one(image_path, meter, capture_time, reader="opencv"):
    layout = METERS[meter]
    try:
        if image_path is not None:
            capture_time = capture_time or datetime.datetime.now()
            image_path = str(image_path)
            image_name = Path(image_path).name
        else:
            capture_time = datetime.datetime.now()
            image_path = str(SAMPLE_DIR / SAMPLE_IMAGE)
            image_name = SAMPLE_IMAGE

        print(f"\n{'─' * 60}")
        print(f"    Image    : {image_path}")
        print(f"    Timestamp : {capture_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"    Meter     : {meter}")
        print(f"{'─' * 60}")

        if reader == "model" and not _model_ready():
            reader = "opencv"
        if reader == "model":
            print(f"    Reader    : keypoint model ({reading_pose.MODEL_PATH.name})")
            final_reading, final_digits = _read_with_model(image_path, meter)
            if final_reading is not None:
                print("=" * 62)
                print(f"   DIGITS (L -> R) : {final_digits}")
                print(f"   TIMESTAMP          : {capture_time.strftime('%Y-%m-%d %H:%M:%S')}")
                print(f"   FINAL READING      : {final_reading:,} cubic feet")
                print("=" * 62 + "\n")
            return final_reading, final_digits

        cropped_gauges = d_main(image_path=image_path, expected_gauges=layout["dials"], debug=DEBUG, )

        if not cropped_gauges:
            print("  ⚠️ No gauges detected - skipping this cycle.")
            return None, None

        print(f"  ✅ Cropped {len(cropped_gauges)} dial(s).")
        final_reading, final_digits = r_main(cropped_gauges, debug=DEBUG, first_ccw=layout["first_ccw"],
                                      hub_centre=layout["hub_centre"])

        print("\n" + "━" * 62)
        print("    DIAL-BY-DIAL SUMMARY")
        print("    (Dial 1 = top-right, then top row right -> left, then bottom-left)")
        print("━" * 62)
        for i in range(len(cropped_gauges)):
            place_name = _place_name_from_index(i, len(cropped_gauges))
            debug_file = f"debug_detection/debug_crop_{i+1}.png" if DEBUG else "-"
            print(f"    Dial {i+1}   [{place_name:>12} place]   ->   {debug_file}")
        print("━" * 62)
        print(f"   DIGITS (L -> R) : {final_digits}")
        print(f"   TIMESTAMP          : {capture_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"   FINAL READING      : {final_reading:,} cubic feet")
        print("━" * 62 + "\n")
        return final_reading, list(final_digits)

    except FileNotFoundError as exc:
        print(f" ❌ Image not found: {exc}")
        return None, None
    except Exception as exc:
        print(f"❌ Unexpected error: {exc}")
        raise

def _collect_images(paths):
    images = []
    for p in map(Path, paths):
        if p.is_dir():
            images.extend(sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS))
        else:
            images.append(p)
    return images

def vote(digit_lists):
    """Combine several readings of the same meter, dial by dial.

    digit_lists: one list of digits (left -> right) per photo; None for a photo
    that couldn't be read. Each dial takes the digit most photos agree on. A tie
    is settled by the photo that agrees most with the others overall.
    Returns (reading or None, agreement) where agreement is the smallest number
    of photos backing any one dial's digit, e.g. 3 of 5.
    """
    usable = [d for d in digit_lists if d]
    if not usable:
        return None, 0
    n_dials = max(set(map(len, usable)), key=[len(d) for d in usable].count)
    usable = [d for d in usable if len(d) == n_dials]

    def overlap(a):
        return sum(x == y for b in usable for x, y in zip(a, b))
    anchor = max(usable, key=overlap)  # the photo most in line with the rest

    digits, agreement = [], len(usable)
    for i in range(n_dials):
        counts = Counter(d[i] for d in usable)
        best = max(counts.values())
        tied = [v for v, c in counts.items() if c == best]
        digits.append(anchor[i] if anchor[i] in tied else tied[0])
        agreement = min(agreement, counts[digits[-1]])
    return _digits_to_reading(digits), agreement

def read_and_vote(paths, meter, capture_time=None):
    """Read each photo, then vote. Returns (reading, agreement, n_photos, meter);
    with meter "auto" the type is voted over the photos first."""
    if meter == AUTO:
        meter = resolve_meter(paths)
        if meter is None:
            return None, 0, len(paths), AUTO
    results = []
    for p in paths:
        try:
            _, digits = reading_loop(p, meter, capture_time, with_digits=True)
        except Exception:
            digits = None  # already printed; the other photos can still vote
        results.append(digits)
    reading, agreement = vote(results)

    print("━" * 62)
    print(f"    VOTE OVER {len(paths)} PHOTOS  ({meter})")
    print("━" * 62)
    for p, d in zip(paths, results):
        shown = "".join(map(str, d)) if d else "no reading"
        print(f"    {Path(p).name:<28} {shown}")
    if reading is None:
        print("    RESULT: no photo could be read")
    else:
        flag = "" if agreement * 2 > len(paths) else "   ⚠️ low agreement - check the photos"
        print(f"    RESULT: {reading:,} cubic feet   (weakest dial: {agreement} of {len(paths)} agree){flag}")
    print("━" * 62 + "\n")
    return reading, agreement, len(paths), meter

def _log_reading(capture_time, image_names, meter, reading, agreement, n_photos):
    new = not READINGS_CSV.exists()
    with open(READINGS_CSV, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp", "meter", "reading_cubic_feet", "agreement", "images"])
        w.writerow([capture_time.strftime("%Y-%m-%d %H:%M:%S"), meter,
                    "" if reading is None else reading, f"{agreement}/{n_photos}",
                    " ".join(image_names)])

PHOTO_CSV_COLUMNS = ["read_at", "taken_at", "folder", "photos", "meter", "reading_cubic_feet",
                     "digits", "agreement", "reader", "note"]

def save_photo_readings(rows, path):
    """Append rows (dicts with PHOTO_CSV_COLUMNS keys) to a CSV, header first if it's new."""
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PHOTO_CSV_COLUMNS)
        if new:
            w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in PHOTO_CSV_COLUMNS})
    print(f"    Saved {len(rows)} row(s) to {path}")

def _time_from_name(path):
    """Capture time from a folder named YYYY-MM-DD and a photo named HHMMSS
    (the Pi capture layout), for photos without EXIF data."""
    p = Path(path)
    if re.fullmatch(r"\d{6}", p.stem) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", p.parent.name):
        try:
            return datetime.datetime.strptime(p.parent.name + p.stem, "%Y-%m-%d%H%M%S")
        except ValueError:
            return None
    return None

def _too_dark(path):
    """True for a photo too dark to read (night, lens covered): mean brightness below DARK_LEVEL."""
    img = image_io.load_image(path)
    return float(img[::8, ::8].mean()) < DARK_LEVEL

def annotated_path(photo):
    """Where --annotate saves the marked-up copy of a photo."""
    p = Path(photo)
    return p.parent / ANNOTATED_DIR / (p.stem + ".jpg")

def save_annotated(photo, row):
    """Save a copy of the photo with the dials, needles and reading drawn on it
    (reading_pose.annotate), next to it in ANNOTATED_DIR."""
    img = image_io.load_image(photo)
    got = row["reading_cubic_feet"] != ""
    r = _last_pose.get("result") if _last_pose.get("path") == str(photo) else None
    head = (f"{row['reading_cubic_feet']:,} cubic feet   {row['meter']}" if got else
            f"No reading: {row['note'] or 'not read'}")
    info = f"{Path(photo).name}" + (f"   taken {row['taken_at']}" if row["taken_at"] else "") + \
        f"   reader: {row['reader']}"
    out = reading_pose.annotate(img, r, [head, info], good=got)
    dest = annotated_path(photo)
    dest.parent.mkdir(exist_ok=True)
    cv2.imwrite(str(dest), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return dest

def read_photos(paths, meter_arg, annotate=False):
    """Read each photo on its own. Returns one CSV row (dict) per photo; a photo
    that can't be read gets a row with the reason in "note". With annotate, a
    marked-up copy of each photo is saved (save_annotated)."""
    auto = meter_arg == AUTO
    rows = []
    for img in paths:
        meter = reading = digits = None
        note = ""
        _last_pose.clear()
        try:
            if _too_dark(img):
                note = "too dark to read"
                print(f"  {Path(img).name}: too dark to read - skipped")
            else:
                # with auto, each photo is typed on its own (a folder may hold several meters)
                meter = resolve_meter([img]) if auto else meter_arg
                reading, digits = reading_loop(img, meter, with_digits=True) if meter else (None, None)
                if meter is None:
                    note = "meter type not found"
                elif reading is None:
                    note = "dials not found"
        except Exception as exc:  # one bad photo shouldn't stop the folder
            print(f"  {Path(img).name}: {exc}")
            meter, reading, digits, note = None, None, None, str(exc)
        rows.append(_photo_row([img], meter, reading, digits, auto, note))
        if annotate:
            try:
                save_annotated(img, rows[-1])
            except Exception as exc:
                print(f"  {Path(img).name}: no annotated copy ({exc})")
    return rows

def _print_table(rows, meter_arg, title=None):
    if len(rows) < 2:
        return
    print("━" * 62)
    print(f"    {title or f'{len(rows)} IMAGES'}  ({meter_arg})")
    print("━" * 62)
    for r in rows:
        shown = f"{r['reading_cubic_feet']:,} cubic feet" if r["reading_cubic_feet"] != "" else \
            f"no reading ({r['note']})" if r["note"] else "no reading"
        kind = f"  {r['meter'].split()[0] if r['meter'] else 'type?'}" if meter_arg == AUTO else ""
        print(f"    {r['photos']:<24}{kind}  {shown}")
    print("━" * 62)
    if DEBUG:
        print("    Debug images show the last image only.\n")

def read_by_folder(parent, meter_arg, redo=False, annotate=False):
    """Read each subfolder of `parent` (e.g. one per day) into its own CSV
    (FOLDER_CSV_NAME inside that subfolder). Photos already in a subfolder's CSV
    are skipped, so running it again only reads new photos; redo=True starts
    each CSV afresh. With annotate, marked-up copies go in <subfolder>/annotated/;
    a photo already in the CSV but without one is read again for the picture
    only (no second row). Returns {subfolder name: rows read this time}."""
    parent = Path(parent)
    if not parent.is_dir():
        print(f"Not a folder: {parent}")
        return {}
    folders = sorted(p for p in parent.iterdir() if p.is_dir() and _collect_images([p]))
    if not folders:
        print(f"No subfolders with photos in {parent}")
        return {}
    done_all, summary = {}, []
    for folder in folders:
        csv_path = folder / FOLDER_CSV_NAME
        if redo and csv_path.exists():
            csv_path.unlink()
        seen = set()
        if csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    seen.update((row.get("photos") or "").split())
        photos = _collect_images([folder])
        new = [p for p in photos if p.name not in seen]
        pictures = [p for p in photos if p.name in seen and not annotated_path(p).exists()] if annotate else []
        print(f"\n{'#' * 62}\n  {folder.name}: {len(photos)} photos, {len(photos) - len(new)} already read, "
              f"{len(new)} to read" + (f", {len(pictures)} to annotate" if pictures else "") + f"\n{'#' * 62}")
        if pictures:
            read_photos(pictures, meter_arg, annotate=True)  # rows already in the CSV
        rows = read_photos(new, meter_arg, annotate) if new else []
        if rows:
            try:
                save_photo_readings(rows, csv_path)
            except PermissionError:
                print(f"  Could not write {csv_path} - is it open in Excel? Close it and run again "
                      f"(these photos will be read again then).")
                rows = []
        done_all[folder.name] = rows
        got = [r for r in rows if r["reading_cubic_feet"] != ""]
        latest = max(got, key=lambda r: r["taken_at"] or r["photos"])["reading_cubic_feet"] if got else None
        summary.append((folder.name, len(photos), len(rows), len(got),
                        sum(r["note"] == "too dark to read" for r in rows), latest))

    print("━" * 62)
    print(f"    {parent}   ({meter_arg})")
    print(f"    {'folder':<16}{'photos':>7}{'new':>6}{'read':>6}{'dark':>6}   latest reading")
    print("━" * 62)
    for name, n, new, got, dark, latest in summary:
        shown = f"{latest:,}" if latest is not None else "-"
        print(f"    {name:<16}{n:>7}{new:>6}{got:>6}{dark:>6}   {shown}")
    print("━" * 62)
    print(f"    Results are in each folder's {FOLDER_CSV_NAME}"
          + (f", pictures in its {ANNOTATED_DIR}\\ folder.\n" if annotate else ".\n"))
    return done_all

def save_workbook(parent):
    """--by-folder: all day folders' readings in one Excel workbook (excel_report.py)."""
    try:
        import excel_report
        out = excel_report.write_workbook(parent, FOLDER_CSV_NAME, ANNOTATED_DIR)
    except ImportError:
        print("    No Excel workbook: it needs openpyxl (pip install -r requirements.txt).")
        return None
    except PermissionError:
        print(f"    Could not write {Path(parent) / 'readings.xlsx'} - is it open in Excel? "
              f"Close it and run again.")
        return None
    if out:
        print(f"    All readings in one table: {out}\n")
    return out

def _photo_row(paths, meter, reading, digits, auto, note="", agreement=""):
    taken = [t for t in (image_io.taken_at(p) or _time_from_name(p) for p in paths) if t]
    return {"read_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "taken_at": min(taken).strftime("%Y-%m-%d %H:%M:%S") if taken else "",
            "folder": str(Path(paths[0]).resolve().parent),
            "photos": " ".join(Path(p).name for p in paths),
            "meter": (f"{meter} (auto)" if auto else meter) if meter else "",
            "reading_cubic_feet": "" if reading is None else reading,
            "digits": "".join(map(str, digits)) if digits else "",
            "agreement": agreement, "reader": READER, "note": note}

def camera_loop(meter, every=0, shots=SHOTS, gap=SHOT_GAP):
    """Take `shots` photos, read and vote, log it. Repeat every `every` seconds (0 = once)."""
    from RP_Camera.capture import CameraController
    camera = CameraController(save_dir=CAPTURE_DIR, keep=KEEP_CAPTURES)
    try:
        while True:
            started = datetime.datetime.now()
            names = []
            for k in range(shots):
                if k:
                    sleep(gap)
                filename, t = camera.capture()
                names.append(filename)
                print(f"  📷 Photo {k + 1}/{shots}: {filename}")
            reading, agreement, n, used = read_and_vote([CAPTURE_DIR / f for f in names], meter, started)
            _log_reading(started, names, used if meter != AUTO else f"{used} (auto)", reading, agreement, n)
            print(f"  Logged to {READINGS_CSV.name}")
            if not every:
                break
            wait = every - (datetime.datetime.now() - started).total_seconds()
            print(f"  Next photo in {max(wait, 0):.0f} s (Ctrl-C to stop)")
            sleep(max(wait, 0))
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        camera.stop()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Read an analog gas meter from photos.")
    parser.add_argument("images", nargs="*",
                        help="image files or folders (default: the sample image or camera)")
    parser.add_argument("--meter", choices=sorted(METERS) + [AUTO], default=METER,
                        help=f"meter layout, or auto to let the keypoint model count the dials (default: {METER})")
    parser.add_argument("--camera", action="store_true",
                        help="take the photo with the Raspberry Pi camera")
    parser.add_argument("--every", type=float, default=0, metavar="SECONDS",
                        help="with --camera: repeat every SECONDS until Ctrl-C (default: once)")
    parser.add_argument("--shots", type=int, default=SHOTS,
                        help=f"with --camera: photos per reading, combined by vote (default: {SHOTS})")
    parser.add_argument("--vote", action="store_true",
                        help="treat all the given photos as one reading and vote")
    parser.add_argument("--reader", choices=READERS, default=READER,
                        help=f"model = dial keypoint model, opencv = older needle finder (default: {READER})")
    parser.add_argument("--csv", type=Path, default=PHOTO_READINGS_CSV, metavar="FILE",
                        help=f"photos/folders: append the results to FILE (default: {PHOTO_READINGS_CSV.name})")
    parser.add_argument("--no-csv", action="store_true", help="photos/folders: don't save a CSV")
    parser.add_argument("--by-folder", action="store_true",
                        help=f"the folder given holds one subfolder per day (or any grouping): read each "
                             f"subfolder's photos into its own {FOLDER_CSV_NAME}, skipping photos already in it")
    parser.add_argument("--annotate", action="store_true",
                        help=f"photos/folders: also save a copy of each photo with the dials, needles and "
                             f"reading drawn on it, in a '{ANNOTATED_DIR}' folder next to the photos")
    parser.add_argument("--no-excel", action="store_true",
                        help="with --by-folder: don't write the combined readings.xlsx")
    parser.add_argument("--redo", action="store_true",
                        help=f"with --by-folder: start each {FOLDER_CSV_NAME} afresh and read every photo again")
    args = parser.parse_args()
    READER = args.reader
    auto = args.meter == AUTO

    print("Gas Meter Reader started. Press Ctrl-C to stop.")
    images = _collect_images(args.images) if args.images and not args.by_folder else []
    if args.by_folder and not args.images:
        parser.error("--by-folder needs the folder that holds the day folders")
    if args.images and not images and not args.by_folder:
        print(f"No photos found ({', '.join(sorted(IMAGE_EXTS))}).")
    elif args.camera:
        camera_loop(args.meter, args.every, max(1, args.shots))
    elif images and args.vote:
        reading, agreement, n, meter = read_and_vote(images, args.meter)
        if not args.no_csv:
            digits = f"{reading // 1000:0{METERS[meter]['dials']}d}" if reading is not None else ""
            save_photo_readings([_photo_row(images, meter if meter != AUTO else None, reading, digits, auto,
                                            "" if reading is not None else "no photo could be read",
                                            f"{agreement}/{n}")], args.csv)
    elif args.by_folder:
        if args.vote:
            parser.error("--by-folder reads each photo on its own; it can't be combined with --vote")
        for parent in args.images:
            read_by_folder(parent, args.meter, redo=args.redo, annotate=args.annotate)
            if not args.no_excel:
                save_workbook(parent)
    elif images:
        rows = read_photos(images, args.meter, args.annotate)
        if args.annotate:
            print(f"    Annotated copies: {ANNOTATED_DIR}\\ next to the photos")
        if not args.no_csv:
            save_photo_readings(rows, args.csv)
        _print_table(rows, args.meter)
    else:
        reading_loop(meter=args.meter)
