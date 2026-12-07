"""
RP_Camera/capture.py - the Pi's camera and USB spotlight.

  python -m RP_Camera.capture                   take one test photo
  python -m RP_Camera.capture light on          spotlight on
  python -m RP_Camera.capture light off         spotlight off
  python -m RP_Camera.capture light flash 3     spotlight on for 3 seconds, then off

Needs picamera2 (from apt, so make the venv with --system-site-packages) and,
for the light, uhubctl. The light switches all four USB ports off together.
"""

import datetime
import shutil
import subprocess
import sys
import time
from pathlib import Path

WARMUP_SECONDS = 2.0  # let auto-exposure and white balance settle after start
HUBS = ("2", "4")  # Pi 5: the hubs that switch the USB ports' power (USB 2 and 3 ports share it)


# ── Camera ─────────────────────────────────────────────────────────────────────

class CameraController:
    """Keep the camera open and save a full-resolution JPEG on each capture()."""

    def __init__(self, save_dir, keep=None):
        # picamera2 only exists on a Raspberry Pi, so it is imported here (not at
        # the top of the file): the rest of the project still runs on a PC.
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "picamera2 not found. On the Pi: sudo apt install -y python3-picamera2, "
                "and make the venv with: python3 -m venv --system-site-packages .venv"
            ) from exc

        # No camera found usually means the ribbon cable is loose or the wrong way round.
        if not Picamera2.global_camera_info():
            raise RuntimeError(
                "No camera detected. Check the ribbon cable (contacts facing the right way, "
                "latch closed), then run: rpicam-hello --list-cameras"
            )

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep  # how many photos to keep in save_dir (None = all of them)

        self.cam = Picamera2()
        # Full sensor resolution still (4056x3040 on the IMX500).
        self.cam.configure(self.cam.create_still_configuration())
        self.cam.start()
        time.sleep(WARMUP_SECONDS)  # the first frames are too dark / too blue

    def capture(self):
        """Save one photo. Returns (filename, capture_time)."""
        now = datetime.datetime.now()
        # e.g. meter_20261205_143000_123.jpg: sorting by name = sorting by time
        filename = f"meter_{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.jpg"
        self.cam.capture_file(str(self.save_dir / filename))
        self._prune()
        return filename, now

    def _prune(self):
        """Delete the oldest captures beyond `keep`, so the SD card doesn't fill up."""
        if not self.keep:
            return
        photos = sorted(self.save_dir.glob("meter_*.jpg"))  # oldest first (see the file names)
        for old in photos[:-self.keep]:
            old.unlink(missing_ok=True)

    def stop(self):
        # Release the camera so another program (e.g. rpicam-hello) can use it.
        self.cam.stop()
        self.cam.close()


# ── Spotlight ──────────────────────────────────────────────────────────────────

class Light:
    """The spotlight on the Pi's USB power. on() / off(); is_on is the last state set."""

    def __init__(self, hubs=HUBS, run=subprocess.run):
        # `run` can be swapped for a fake in a test, so no real USB power is switched.
        if run is subprocess.run and not shutil.which("uhubctl"):
            raise RuntimeError("uhubctl not found. Install it with: sudo apt install -y uhubctl")
        self.hubs, self._run, self.is_on = hubs, run, None

    def set(self, on):
        # One uhubctl command per USB hub: "-a 1" = power on, "-a 0" = power off.
        # "sudo -n" fails at once instead of waiting for a password nobody will type.
        for hub in self.hubs:
            cmd = ["sudo", "-n", "uhubctl", "-l", hub, "-a", "1" if on else "0"]
            r = self._run(cmd, capture_output=True, text=True, timeout=30)
            if r.returncode != 0:
                raise RuntimeError(f"{' '.join(cmd)} failed: {(r.stderr or r.stdout).strip()[:300]}")
        self.is_on = on

    def on(self):
        self.set(True)

    def off(self):
        self.set(False)


def light_main(args):
    """python -m RP_Camera.capture light on | off | flash [SECONDS]"""
    if not args or args[0] not in ("on", "off", "flash"):
        raise SystemExit(__doc__)
    light = Light()
    if args[0] == "flash":
        seconds = float(args[1]) if len(args) > 1 else 3.0
        light.on()
        try:
            time.sleep(seconds)
        finally:
            light.off()  # "finally": the light goes off even if Ctrl-C stops the wait
    else:
        light.set(args[0] == "on")
    print(f"Light {args[0]}.")


if __name__ == "__main__":
    if sys.argv[1:2] == ["light"]:
        light_main(sys.argv[2:])
    else:
        # Quick test: python -m RP_Camera.capture
        cam = CameraController(save_dir=Path(__file__).resolve().parent.parent / "GM_captured_images")
        name, t = cam.capture()
        cam.stop()
        print(f"Saved GM_captured_images/{name} at {t:%H:%M:%S}")
