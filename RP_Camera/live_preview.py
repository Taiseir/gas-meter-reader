"""
RP_Camera/live_preview.py - live camera preview with the dial model drawn on it.

  python -m RP_Camera.live_preview                  the standard model
  GM_POSE_MODEL=models/dial_pose_640.pt python -m RP_Camera.live_preview
                                                    the faster 640 px model
  python -m RP_Camera.live_preview --meter 4-dial   name the meter instead of auto
  python -m RP_Camera.live_preview --light flash    flash the spotlight for a photo every
                                                    15 s (or when Enter is pressed)
  python -m RP_Camera.live_preview --light on       spotlight on the whole time

The window needs the Pi's desktop (over SSH the readings are only printed).
Nothing is saved unless --save. Stop the capture service first:
sudo systemctl stop gas-meter-capture
"""
import argparse
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

# ── Settings ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAVE = Path.home() / "gas-meter-demo"
FRAME_SIZE = (2028, 1520)   # camera frames read by the model (the sensor's 2x2-binned mode)
OVERLAY_WIDTH = 1014        # the drawing on top of the preview; the window scales it

# RGBA, as the preview overlay takes it
GREEN, ORANGE, RED, MAGENTA, YELLOW, BLUE, WHITE = (
    (0, 220, 0, 255), (255, 140, 0, 255), (255, 50, 50, 255), (255, 0, 255, 255),
    (255, 214, 0, 255), (63, 160, 255, 255), (255, 255, 255, 255))
BANNER_OK, BANNER_BAD = (0, 110, 0, 190), (150, 0, 0, 190)


# ── Camera with a preview window ─────────────────────────────────────────────
class LiveCamera:
    """The Pi camera with a preview window (or none, when there's no desktop)."""

    def __init__(self, window=True):
        try:
            from picamera2 import Picamera2, Preview
        except ImportError as exc:
            raise SystemExit("picamera2 not found. On the Pi: sudo apt install -y python3-picamera2, and make "
                             "the venv with: python3 -m venv --system-site-packages .venv") from exc
        if not Picamera2.global_camera_info():
            raise SystemExit("No camera detected. Check the ribbon cable, then run: rpicam-hello --list-cameras")
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_preview_configuration(
            # XRGB8888 (B, G, R, X bytes): the format the GL preview window can show
            main={"size": FRAME_SIZE, "format": "XRGB8888"}))
        # A window only when there's a desktop (DISPLAY / WAYLAND_DISPLAY are set by the desktop)
        self.window = window and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if self.window:
            try:
                self.cam.start_preview(Preview.QTGL)
            except Exception:  # no GPU preview: the plain Qt one
                self.cam.start_preview(Preview.QT)
        self.cam.start()
        time.sleep(1.0)

    def frame(self):
        """The newest frame (BGR) and its metadata."""
        request = self.cam.capture_request()
        # The frame has 4 bytes per pixel (B, G, R, unused): drop the 4th for OpenCV and the model
        try:
            return cv2.cvtColor(request.make_array("main"), cv2.COLOR_BGRA2BGR), request.get_metadata()
        finally:
            request.release()

    def show(self, overlay):
        if self.window:
            self.cam.set_overlay(overlay)

    def close(self):
        try:
            self.cam.stop_preview()
        except Exception:
            pass
        self.cam.stop()
        self.cam.close()


# ── Text and drawing ─────────────────────────────────────────────────────────
def camera_info(meta):
    """'lux 120  exposure 8.3 ms  gain 1.0' from the frame's metadata."""
    parts = []
    if meta.get("Lux") is not None:
        parts.append(f"lux {meta['Lux']:.0f}")
    if meta.get("ExposureTime") is not None:
        parts.append(f"exposure {meta['ExposureTime'] / 1000:.1f} ms")
    if meta.get("AnalogueGain") is not None:
        parts.append(f"gain {meta['AnalogueGain']:.1f}")
    return "  ".join(parts)


def summary(result):
    """The reading line, and whether it is a reading."""
    found = result["found"]
    n_read = sum(d["cls"] == "reading" for d in found)
    n_test = len(found) - n_read
    dials = f"{n_read} reading dial{'s' if n_read != 1 else ''}, {n_test} test"
    if result["reading"] is None:
        return f"No reading  ({dials})", False
    unread = sum(d.get("angle") is None for d in result["dials"])
    extra = f", {unread} needle{'s' if unread != 1 else ''} filled in" if unread else ""
    return f"{result['reading']:,} cubic feet  {result['meter']}  ({dials}{extra})", True


def draw_overlay(shape, result, lines, good, width=OVERLAY_WIDTH):
    """A transparent RGBA picture the size of the preview (scaled to `width`) with
    the dials, needles and a banner of `lines` drawn on it."""
    # The overlay is drawn smaller than the frame (s < 1); the preview window scales it back up
    H, W = shape[:2]
    s = width / W
    # all zeros = fully transparent to start with
    out = np.zeros((round(H * s), width, 4), np.uint8)
    th = 2

    def P(p):
        return int(round(p[0] * s)), int(round(p[1] * s))

    # Boxes around the dials: green = reading dial, orange = test dial
    for d in result["found"] if result else []:
        cv2.rectangle(out, P((d["x1"], d["y1"])), P((d["x2"], d["y2"])),
                      GREEN if d["cls"] == "reading" else ORANGE, th)
    if result and result["dials"]:
        n = len(result["dials"])
        for i, d in enumerate(result["dials"]):
            # The needle (magenta line to a red tip), ring centre (yellow cross) and hub (blue dot)
            if d.get("tip") is not None and d.get("angle") is not None:
                cv2.line(out, P(d["face"]), P(d["tip"]), MAGENTA, th, cv2.LINE_AA)
                cv2.circle(out, P(d["tip"]), 4, RED, -1, cv2.LINE_AA)
            cv2.drawMarker(out, P(d["face"]), YELLOW, cv2.MARKER_CROSS, 12, th)
            if d.get("pivot") is not None:
                cv2.circle(out, P(d["pivot"]), 3, BLUE, -1, cv2.LINE_AA)
            digit = result["digits"][n - 1 - i] if len(result["digits"]) == n else "?"
            label = f"D{i + 1}: {digit}" + ("" if d.get("angle") is not None else " (filled in)")
            bx, by = P((d["x1"], d["y1"]))
            (tw, tht), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (bx, by - tht - base - 4), (bx + tw + 4, by), (20, 20, 20, 200), -1)
            cv2.putText(out, label, (bx + 2, by - base - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREEN, 1, cv2.LINE_AA)
    # Banner at the top: green when there is a reading, red when not
    line_h = 24
    cv2.rectangle(out, (0, 0), (width, 8 + line_h * len(lines)), BANNER_OK if good else BANNER_BAD, -1)
    for k, text in enumerate(lines):
        cv2.putText(out, text, (8, 4 + line_h * (k + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65 if k == 0 else 0.5, WHITE, 2 if k == 0 else 1, cv2.LINE_AA)
    return out


# ── Reading frames ───────────────────────────────────────────────────────────
# The reader is imported only when needed: loading it takes a few seconds
def _load_reader(meter):
    sys.path.insert(0, str(ROOT))
    import reading_pose as rp
    print(f"Model: {rp.MODEL_PATH.name} (close-up: {rp.CROP_MODEL_PATH.name if rp.CROP_MODEL_PATH.exists() else 'none'}),"
          f" meter: {meter or 'auto'}. Ctrl-C to stop.", flush=True)
    return rp


def read_frame(rp, frame, meta, meter, title=""):
    """Read one frame: (result, [reading line, camera line], good)."""
    brightness = float(frame[::8, ::8].mean())
    # time how long the reading takes (perf_counter is a precise stopwatch)
    t = time.perf_counter()
    try:
        result = rp.read_pose(frame, meter=meter)
        head, good = summary(result)
    except Exception as exc:  # keep the preview going
        result, head, good = None, f"Reader error: {exc}", False
    took = time.perf_counter() - t
    info = f"brightness {brightness:.0f}  {camera_info(meta)}  read in {took:.1f} s"
    print(f"{time.strftime('%H:%M:%S')}  {title}{head}  |  {info}", flush=True)
    return result, [title + head, info], good


# ── Mode 1: read frame after frame ───────────────────────────────────────────
def run(camera, meter=None, frames=None, on_frame=None):
    """Read frames until Ctrl-C (or `frames` of them), drawing each result on the
    preview. on_frame(frame, overlay, line) is called after each (for tests)."""
    rp = _load_reader(meter)
    count = 0
    try:
        while frames is None or count < frames:
            frame, meta = camera.frame()
            result, lines, good = read_frame(rp, frame, meta, meter)
            overlay = draw_overlay(frame.shape, result, lines, good)
            camera.show(overlay)
            if on_frame:
                on_frame(frame, overlay, lines[0])
            count += 1
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        camera.close()


# ── Mode 2: flash the light for a photo every few seconds ────────────────────
def _watch_enter(event):
    """Set `event` each time Enter is pressed in the terminal."""
    try:
        for _ in sys.stdin:
            event.set()
    except Exception:
        pass


def run_flash(camera, light, meter=None, every=15.0, light_seconds=2.0, frames=None, on_frame=None, now_event=None,
              hold=5.0):
    """The spotlight flashed for a photo every `every` seconds (or when now_event
    is set, e.g. by Enter); that photo's reading stays on the preview, with a
    countdown to the next. The light stays on while the photo is read and `hold`
    seconds after, so the reading is seen drawn on the lit meter. `frames`
    photos, then stop (for tests)."""
    rp = _load_reader(meter)
    # threading.Event: a flag the Enter-key thread sets and this loop checks
    now_event = now_event or threading.Event()
    if sys.stdin is not None and sys.stdin.isatty():
        threading.Thread(target=_watch_enter, args=(now_event,), daemon=True).start()
    print(f"Flashing the light for a photo every {every:g} s; Enter = now.", flush=True)
    frame, _ = camera.frame()
    shape = frame.shape
    result, lines, good = None, ["Waiting for the first photo"], True
    next_at = time.monotonic() + min(3.0, every)
    count = 0
    try:
        light.off()
        # Each pass: either show the countdown and wait a bit, or take and read a lit photo
        while frames is None or count < frames:
            left = next_at - time.monotonic()
            if left > 0 and not now_event.is_set():
                camera.show(draw_overlay(shape, result, lines + [f"Next photo in {left:.0f} s  (Enter: now)"], good))
                now_event.wait(min(0.5, left))
                continue
            now_event.clear()
            camera.show(draw_overlay(shape, None, ["Light on: taking a photo..."], True))
            lit = False
            try:
                light.on()
                lit = True
                time.sleep(light_seconds)  # the camera's auto exposure settles to the light
            except Exception as exc:
                print(f"    light failed, photo without it: {exc}", flush=True)
            try:
                frame, meta = camera.frame()
                camera.show(draw_overlay(shape, None, ["Reading the photo..."], True))
                result, lines, good = read_frame(rp, frame, meta, meter, "With light: " if lit else "No light: ")
                overlay = draw_overlay(shape, result, lines, good)
                camera.show(overlay)
                if on_frame:
                    on_frame(frame, overlay, lines[0])
                if lit:
                    time.sleep(hold)  # the reading on the lit meter, for the viewer
            finally:
                if lit:
                    light.off()
            count += 1
            next_at = time.monotonic() + every
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        try:
            light.off()
        except Exception:
            pass
        camera.close()


# ── Saving photos (--save) ───────────────────────────────────────────────────
def annotated_copy(frame, overlay):
    """The frame (BGR) scaled to the overlay's size with the overlay (RGBA) drawn on it."""
    small = cv2.resize(frame, (overlay.shape[1], overlay.shape[0]), interpolation=cv2.INTER_AREA)
    a = overlay[..., 3:4].astype(np.float32) / 255.0
    return (small * (1 - a) + overlay[..., [2, 1, 0]] * a).astype(np.uint8)


class PhotoSaver:
    """on_frame for run_flash: keeps each photo and an annotated copy in FOLDER/<date>/."""

    def __init__(self, folder):
        self.folder = folder

    def __call__(self, frame, overlay, head):
        day = self.folder / time.strftime("%Y-%m-%d")
        day.mkdir(parents=True, exist_ok=True)
        stem, n = time.strftime("%H%M%S"), 1
        while (day / f"{stem}.jpg").exists():  # two in one second: keep both
            n += 1
            stem = f"{time.strftime('%H%M%S')}-{n}"
        cv2.imwrite(str(day / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(day / f"{stem}_annotated.jpg"), annotated_copy(frame, overlay), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"    saved {day / stem}.jpg (+ _annotated.jpg)", flush=True)


# ── Command line ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--meter", choices=["auto", "4-dial", "5-dial"], default="auto",
                    help="the meter type, or auto to let the model work it out (default auto)")
    ap.add_argument("--light", choices=["off", "on", "flash"], default="off",
                    help="the USB spotlight: off (default, left as it is), on the whole time, or flash for each photo")
    ap.add_argument("--flash-every", type=float, default=15.0,
                    help="with --light flash: seconds between photos (default 15)")
    ap.add_argument("--light-seconds", type=float, default=2.0,
                    help="with --light flash: light on this long before the photo (default 2)")
    ap.add_argument("--hold", type=float, default=5.0,
                    help="with --light flash: keep the light on this long after the reading is drawn (default 5)")
    ap.add_argument("--save", nargs="?", type=Path, const=DEFAULT_SAVE, metavar="FOLDER",
                    help=f"with --light flash: keep each lit photo and an annotated copy (default folder {DEFAULT_SAVE})")
    ap.add_argument("--no-window", action="store_true", help="no preview window, only the printed readings")
    args = ap.parse_args()
    if args.save and args.light != "flash":
        ap.error("--save works with --light flash")
    # None = let the model decide the meter type
    meter = None if args.meter == "auto" else args.meter
    light = None
    if args.light != "off":
        sys.path.insert(0, str(ROOT))
        from RP_Camera.capture import Light
        light = Light()  # stops here, with the reason, if it can't be switched
    camera = LiveCamera(window=not args.no_window)
    if args.light == "flash":
        saver = PhotoSaver(args.save.expanduser().resolve()) if args.save else None
        if saver:
            print(f"Saving each lit photo in {saver.folder}", flush=True)
        run_flash(camera, light, meter, args.flash_every, args.light_seconds, on_frame=saver, hold=args.hold)
        return
    if light is not None:
        light.on()
    # --light on: on for the whole preview, and off again when it stops
    try:
        run(camera, meter)
    finally:
        if light is not None:
            light.off()


if __name__ == "__main__":
    main()
