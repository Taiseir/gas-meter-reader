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

Usage:
      python main.py                                  sample image or camera
      python main.py photo.jpg --meter 5-dial         one photo
      python main.py path\\to\\folder --meter 5-dial    every photo in a folder
"""

from pathlib import Path
from time import sleep
import datetime

from detection_local import d_main
from reading_main import r_main

PERIOD = 15
DEBUG = True
USE_CAMERA = False
SAMPLE_IMAGE = "meter1.jpg"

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
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DIR = BASE_DIR / "GM_sample_images"
CAPTURE_DIR = BASE_DIR / "GM_captured_images"
CAPTURE_DIR.mkdir(exist_ok=True)

def _digits_to_reading(digits_in_order):
    return int("".join(str(d) for d in digits_in_order)) * 1000

def _place_name_from_index(index, n_dials):
    power = index
    return f"{1000 * (10 ** power):,}"

def reading_loop(image_path=None, meter=METER):
    layout = METERS[meter]
    try:
        if image_path is not None:
            capture_time = datetime.datetime.now()
            image_path = str(image_path)
            image_name = Path(image_path).name
        elif USE_CAMERA:
            from RP_Camera.capture import CameraController
            camera = CameraController(save_dir=str(CAPTURE_DIR))
            filename, capture_time = camera.capture()
            camera.stop()
            image_path = str(CAPTURE_DIR / filename)
            image_name = Path(filename).name
        else:
            capture_time = datetime.datetime.now()
            image_path = str(SAMPLE_DIR / SAMPLE_IMAGE)
            image_name = SAMPLE_IMAGE

        print(f"\n{'─' * 60}")
        print(f"    Image    : {image_path}")
        print(f"    Timestamp : {capture_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"    Meter     : {meter}")
        print(f"{'─' * 60}")

        cropped_gauges = d_main(image_path=image_path, expected_gauges=layout["dials"], debug=DEBUG, )

        if not cropped_gauges:
            print("  ⚠️ No gauges detected - skipping this cycle.")
            return None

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
        return final_reading

    except FileNotFoundError as exc:
        print(f" ❌ Image not found: {exc}")
        return None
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

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Read an analog gas meter from photos.")
    parser.add_argument("images", nargs="*",
                        help="image files or folders (default: the sample image or camera)")
    parser.add_argument("--meter", choices=sorted(METERS), default=METER,
                        help=f"meter layout (default: {METER})")
    args = parser.parse_args()

    print("Gas Meter Reader started. Press Ctrl-C to stop.")
    if args.images:
        images = _collect_images(args.images)
        results = [(img.name, reading_loop(img, args.meter)) for img in images]
        if len(results) > 1:
            print("━" * 62)
            print(f"    {len(results)} IMAGES  ({args.meter})")
            print("━" * 62)
            for name, reading in results:
                shown = f"{reading:,} cubic feet" if reading is not None else "no reading"
                print(f"    {name:<24} {shown}")
            print("━" * 62)
            if DEBUG:
                print("    Debug images show the last image only.\n")
    else:
        while True:
            reading_loop(meter=args.meter)
            sleep(PERIOD)
            break
