"""
RP_Camera/capture_loop.py - take a meter photo every few minutes, and read it.

  python -m RP_Camera.capture_loop                    a photo every 5 minutes
  python -m RP_Camera.capture_loop --read             ... and read each one on the Pi
  python -m RP_Camera.capture_loop --every 60         every minute
  python -m RP_Camera.capture_loop --once --read      one photo, read it, then stop (to test)
  python -m RP_Camera.capture_loop --light dark       light the meter when a photo is too dark
  python -m RP_Camera.capture_loop --once --light always
                                                      one photo with the light on (to test)
  python -m RP_Camera.capture_loop --read --print-service
                                                      a systemd unit to start it on boot

Photos go to OUT/<date>/<HHMMSS>.jpg (default ~/gas-meter-captures), each with a
line in OUT/log.csv. With --read, readings go to OUT/<date>/readings.csv, as
main.py --by-folder writes them. Stop any other camera program first.
"""
import argparse
import contextlib
import csv
import datetime
import getpass
import io
import os
import shutil
import sys
import time
from pathlib import Path

# ── Settings ─────────────────────────────────────────────────────────────────
# ROOT = the project folder (one up from RP_Camera/), so main.py can be imported
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path.home() / "gas-meter-captures"
EVERY = 300           # seconds between photos
MIN_FREE_GB = 1.0     # below this much free space, the oldest day folder is deleted
DARK_LEVEL = 15       # as main.DARK_LEVEL: mean brightness below this is too dark to read
RETRY_SECONDS = 30    # after a camera error, wait this long and reopen the camera
# the columns of log.csv, one row per photo
LOG_FIELDS = ["taken_at", "file", "brightness", "dark", "lux", "exposure_us", "gain", "size_bytes", "light"]
LIGHT_BELOW = 40      # --light dark: retake with the light below this mean brightness (daylight photos: ~100-150)
LIGHT_SECONDS = 2.0   # light on this long before the photo, for the auto exposure to settle


# ── Camera ───────────────────────────────────────────────────────────────────
class Camera:
    """The Pi camera, kept open between photos so auto exposure follows the light."""

    WARMUP_SECONDS = 2.0

    def __init__(self):
        # picamera2 only exists on the Pi, so it is imported here rather than at the top
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "picamera2 not found. On the Pi: sudo apt install -y python3-picamera2, "
                "and make the venv with: python3 -m venv --system-site-packages .venv") from exc
        if not Picamera2.global_camera_info():
            raise RuntimeError("No camera detected. Check the ribbon cable, then run: rpicam-hello --list-cameras")
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_still_configuration())  # full resolution
        self.cam.start()
        time.sleep(self.WARMUP_SECONDS)

    def take(self, path):
        """Save a JPEG to path. Returns (mean brightness 0-255, camera metadata)."""
        # One "request" = one frame from the camera: save it as a JPEG, also get it as a
        # numpy array (for the brightness) and its metadata (exposure, gain, lux)
        request = self.cam.capture_request()
        try:
            request.save("main", str(path))
            img = request.make_array("main")
            meta = request.get_metadata()
        finally:
            # give the frame back to the camera, or it runs out of buffers
            request.release()
        # mean of every 8th pixel = a quick brightness measure
        return float(img[::8, ::8].mean()), meta

    def close(self):
        # close quietly: this also runs after the camera has failed
        try:
            self.cam.stop()
            self.cam.close()
        except Exception:
            pass


# ── Reading photos on the Pi ─────────────────────────────────────────────────
class Reader:
    """Reads each new photo with main.py's reader (the keypoint model), into its
    day folder's readings.csv: the file main.py --by-folder writes and later
    skips. The models stay loaded between photos."""

    def __init__(self, out, meter="auto", annotate=False):
        # Python looks for "import main" in sys.path: add the project folder to it
        sys.path.insert(0, str(ROOT))
        import main  # cv2, the reader; the models load on the first photo
        main.DEBUG = False  # no debug pictures written for every photo
        self.main, self.out, self.meter, self.annotate = main, out, meter, annotate

    def read(self, path):
        """Read one photo; returns its CSV row."""
        m = self.main
        # main.read_photos prints a lot; redirect_stdout hides that so the log stays short
        with contextlib.redirect_stdout(io.StringIO()):  # main.py prints every dial
            row = m.read_photos([path], self.meter, self.annotate)[0]
            m.save_photo_readings([row], Path(path).parent / m.FOLDER_CSV_NAME)
        return row


# One short line about a reading, for the log
def describe(row):
    if row["reading_cubic_feet"] != "":
        return f"{row['reading_cubic_feet']:,} cubic feet ({row['meter']})"
    return f"no reading: {row['note'] or 'not read'}"


def next_slot(every, now=None):
    """The next time on the clock that is a multiple of `every` seconds."""
    # Seconds since midnight, rounded up to the next multiple of `every`.
    # e.g. every=300 at 10:07:12 -> 10:10:00
    now = now or datetime.datetime.now()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    done = (now - midnight).total_seconds()
    return midnight + datetime.timedelta(seconds=(int(done // every) + 1) * every)


# ── Folders, space and the log ───────────────────────────────────────────────
# Day folders are named like 2026-12-05; sorted by name = sorted by date
def day_folders(out):
    return sorted(p for p in out.iterdir() if p.is_dir() and _is_day(p.name))


# True for a name like "2026-12-05" (fromisoformat raises ValueError otherwise)
def _is_day(name):
    try:
        datetime.date.fromisoformat(name)
        return True
    except ValueError:
        return False


def free_space(out, keep_days, min_free_gb=MIN_FREE_GB):
    """Delete day folders older than keep_days (0 = keep all), then the oldest
    ones while free space is below min_free_gb. Today's folder is never deleted."""
    today = datetime.date.today()
    # 1) delete folders older than keep_days
    for d in day_folders(out):
        if keep_days and (today - datetime.date.fromisoformat(d.name)).days > keep_days:
            shutil.rmtree(d, ignore_errors=True)
            print(f"Deleted {d.name} (older than {keep_days} days)")
    # 2) then the oldest folders, one at a time, until there is enough free space
    for d in day_folders(out):
        if shutil.disk_usage(out).free >= min_free_gb * 1e9 or d.name == today.isoformat():
            break
        shutil.rmtree(d, ignore_errors=True)
        print(f"Deleted {d.name} to keep {min_free_gb:g} GB free")


def log_photo(out, row):
    # Append one row to log.csv (with a header line if the file is new)
    path = out / "log.csv"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            header = f.readline().strip()
        if header != ",".join(LOG_FIELDS):  # written by an older version: keep it, start a new one
            path.rename(out / f"log-until-{datetime.date.today()}.csv")
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


# ── Taking a photo ───────────────────────────────────────────────────────────
def take_lit(camera, path, light, seconds=LIGHT_SECONDS):
    """A photo with the light on for it (on `seconds` before, off right after).
    Returns (brightness, metadata, lit). If the light can't be switched, the
    photo is taken anyway, unlit."""
    lit = False
    try:
        light.on()
        lit = True
        time.sleep(seconds)
    except Exception as exc:
        print(f"    light failed, photo without it: {exc}", flush=True)
    # "finally": the light goes off even if taking the photo fails
    try:
        brightness, meta = camera.take(path)
    finally:
        if lit:
            try:
                light.off()
            except Exception as exc:
                print(f"    light failed to turn off: {exc}", flush=True)
    return brightness, meta, lit


def capture_one(camera, out, when, light=None, light_mode="off", light_below=LIGHT_BELOW,
                light_seconds=LIGHT_SECONDS):
    # Photos go into one folder per day, named by the time: 2026-12-05/143000.jpg
    folder = out / when.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / when.strftime("%H%M%S.jpg")
    lit = False
    # With the light: always lit, or only when the unlit photo came out too dark
    if light is not None and light_mode == "always":
        brightness, meta, lit = take_lit(camera, path, light, light_seconds)
    else:
        brightness, meta = camera.take(path)
        if light is not None and light_mode == "dark" and brightness < light_below:
            print(f"    brightness {brightness:.1f}: taking it again with the light", flush=True)
            brightness, meta, lit = take_lit(camera, path, light, light_seconds)
    # One log.csv row. meta.get(...) returns None when the camera didn't report a value.
    row = {"taken_at": when.strftime("%Y-%m-%d %H:%M:%S"), "file": f"{folder.name}/{path.name}",
           "brightness": f"{brightness:.1f}", "dark": "yes" if brightness < DARK_LEVEL else "no",
           "lux": f"{meta['Lux']:.1f}" if meta.get("Lux") is not None else "",
           "exposure_us": meta.get("ExposureTime", ""),
           "gain": f"{meta['AnalogueGain']:.2f}" if meta.get("AnalogueGain") is not None else "",
           "size_bytes": path.stat().st_size, "light": "on" if lit else ""}
    log_photo(out, row)
    print(f"{row['taken_at']}  {row['file']}  brightness {row['brightness']}{'  (lit)' if lit else ''}"
          f"{'  (too dark to read)' if row['dark'] == 'yes' else ''}", flush=True)
    return path


# ── Starting on boot (systemd) ───────────────────────────────────────────────
def service_unit(out, every, keep_days, read=False, meter="auto", annotate=False, light="off",
                 light_below=LIGHT_BELOW, light_seconds=LIGHT_SECONDS):
    """A systemd unit that runs this loop on boot and restarts it if it stops."""
    # Rebuild the command-line options this run was started with
    args = f"--out {out} --every {every:g}" + (f" --keep-days {keep_days}" if keep_days else "")
    if light != "off":
        args += f" --light {light} --light-below {light_below:g} --light-seconds {light_seconds:g}"
    env = ""
    if read:
        args += f" --read --meter {meter}" + (" --annotate" if annotate else "")
        for name in ("GM_POSE_MODEL", "GM_POSE_CROP_MODEL"):  # another model picked for this run: keep it
            if os.environ.get(name):
                env += f"\nEnvironment={name}={ROOT / os.environ[name]}"
    return f"""[Unit]
Description=Gas meter photo capture (every {every:g} s){' and reading' if read else ''}
After=multi-user.target

[Service]
User={getpass.getuser()}
WorkingDirectory={ROOT}
ExecStart={sys.executable} -m RP_Camera.capture_loop {args}
Environment=PYTHONUNBUFFERED=1{env}
Restart=always
RestartSec={RETRY_SECONDS}

[Install]
WantedBy=multi-user.target
"""


# ── The loop ─────────────────────────────────────────────────────────────────
# The reader and the light are optional: if one can't start, the photos still go on.
def start_reader(out, meter, annotate, reader_factory):
    try:
        reader = reader_factory(out, meter, annotate)
        print(f"Reading each photo on this computer (meter: {meter}).", flush=True)
        return reader
    except Exception as exc:  # e.g. packages not installed: keep taking photos
        print(f"Reading is off, photos only: {exc}", flush=True)
        return None


def start_light(mode, light_factory):
    """The spotlight, turned off until a photo needs it; None if it can't be switched."""
    try:
        light = light_factory()
        light.off()
        print(f"Light: {'on for every photo' if mode == 'always' else 'on when a photo is too dark'}.", flush=True)
        return light
    except Exception as exc:  # e.g. uhubctl not installed: keep taking photos
        print(f"Light can't be switched, photos without it: {exc}", flush=True)
        return None


# camera_factory / reader_factory / light_factory: what to create. Tests pass fake
# ones so the loop can be tried without a Pi.
def run(out, every, keep_days, once=False, camera_factory=Camera, read=False, meter="auto",
        annotate=False, reader_factory=Reader, light_mode="off", light_below=LIGHT_BELOW,
        light_seconds=LIGHT_SECONDS, light_factory=None):
    out.mkdir(parents=True, exist_ok=True)
    camera = None
    reader = start_reader(out, meter, annotate, reader_factory) if read else None
    if read and reader is None and once:
        raise RuntimeError("the reader could not be started (see above)")
    light = None
    if light_mode != "off":
        if light_factory is None:
            from RP_Camera.capture import Light as light_factory
        light = start_light(light_mode, light_factory)
        if light is None and once:
            raise RuntimeError("the light could not be switched (see above)")
    try:
        while True:
            # Wait for the next 5-minute mark (or take the photo now with --once)
            when = datetime.datetime.now() if once else next_slot(every)
            if not once:
                time.sleep(max(0.0, (when - datetime.datetime.now()).total_seconds()))
            path = None
            try:
                # (Re)open the camera if needed, make room, take the photo
                if camera is None:
                    camera = camera_factory()
                free_space(out, keep_days)
                path = capture_one(camera, out, datetime.datetime.now(), light, light_mode, light_below,
                                   light_seconds)
            # Close the camera and try again after RETRY_SECONDS; the next loop reopens it
            except Exception as exc:  # keep going: a missed photo is better than a stopped loop
                print(f"{when:%Y-%m-%d %H:%M:%S}  photo failed: {exc}", flush=True)
                if camera is not None:
                    camera.close()
                camera = None
                if once:
                    raise
                time.sleep(RETRY_SECONDS)
            # Read the photo just taken (if --read)
            if path is not None and reader is not None:
                try:  # the photo is already saved; a reading problem only skips this reading
                    print(f"    read: {describe(reader.read(path))}", flush=True)
                except Exception as exc:
                    print(f"    reading failed: {exc}", flush=True)
                    if once:
                        raise
            if once:
                return
    except KeyboardInterrupt:
        print("\nStopped.")
    # Clean up however the loop ended: Ctrl-C, --once, or an error
    finally:
        if camera is not None:
            camera.close()
        if light is not None and light.is_on:  # stopped while it was on
            try:
                light.off()
            except Exception:
                pass


# ── Command line ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help=f"where photos go (default {DEFAULT_OUT})")
    ap.add_argument("--every", type=float, default=EVERY, help=f"seconds between photos (default {EVERY})")
    ap.add_argument("--keep-days", type=int, default=0, help="delete day folders older than this (default: keep all)")
    ap.add_argument("--once", action="store_true", help="take one photo now and stop")
    ap.add_argument("--read", action="store_true", help="read each photo right after taking it")
    ap.add_argument("--meter", choices=["auto", "4-dial", "5-dial"], default="auto",
                    help="with --read: the meter type, or auto to let the model work it out (default auto)")
    ap.add_argument("--annotate", action="store_true",
                    help="with --read: also save a marked-up copy of each photo in <date>/annotated/")
    ap.add_argument("--light", choices=["off", "dark", "always"], default="off",
                    help="the USB spotlight: off (default), dark = retake too-dark photos with it, always = every photo")
    ap.add_argument("--light-below", type=float, default=LIGHT_BELOW,
                    help=f"with --light dark: retake photos darker than this mean brightness, 0-255 (default {LIGHT_BELOW})")
    ap.add_argument("--light-seconds", type=float, default=LIGHT_SECONDS,
                    help=f"light on this long before the photo (default {LIGHT_SECONDS:g})")
    ap.add_argument("--print-service", action="store_true", help="print a systemd unit for starting on boot")
    args = ap.parse_args()
    out = args.out.expanduser().resolve()
    if args.print_service:
        print(service_unit(out, args.every, args.keep_days, args.read, args.meter, args.annotate, args.light,
                           args.light_below, args.light_seconds), end="")
        return
    if not args.once:
        print(f"Taking a photo every {args.every:g} s into {out} (Ctrl-C to stop). First at {next_slot(args.every):%H:%M:%S}.")
    run(out, args.every, args.keep_days, args.once, read=args.read, meter=args.meter, annotate=args.annotate,
        light_mode=args.light, light_below=args.light_below, light_seconds=args.light_seconds)


if __name__ == "__main__":
    main()
