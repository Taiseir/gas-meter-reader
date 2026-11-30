"""
RP_Camera/capture.py - take still photos with a Raspberry Pi camera module.

Written for the Raspberry Pi AI Camera (Sony IMX500, 12 MP), but works with any
camera that picamera2 supports. The IMX500's on-sensor AI accelerator is not
used: the dial detector runs on the Pi's CPU like it does on a PC.

The AI Camera has a manual focus ring (no autofocus). Set it once by eye with
a live preview before starting:  rpicam-hello -t 0

picamera2 comes from apt (python3-picamera2), not pip, so the venv must be made
with --system-site-packages. Needs the camera firmware: sudo apt install imx500-all
"""

import datetime
import time
from pathlib import Path

WARMUP_SECONDS = 2.0  # let auto-exposure and white balance settle after start


class CameraController:
    """Keep the camera open and save a full-resolution JPEG on each capture()."""

    def __init__(self, save_dir, keep=None):
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError(
                "picamera2 not found. On the Pi: sudo apt install -y python3-picamera2, "
                "and make the venv with: python3 -m venv --system-site-packages .venv"
            ) from exc

        if not Picamera2.global_camera_info():
            raise RuntimeError(
                "No camera detected. Check the ribbon cable (contacts facing the right way, "
                "latch closed), then run: rpicam-hello --list-cameras"
            )

        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.keep = keep

        self.cam = Picamera2()
        # Full sensor resolution still (4056x3040 on the IMX500).
        self.cam.configure(self.cam.create_still_configuration())
        self.cam.start()
        time.sleep(WARMUP_SECONDS)

    def capture(self):
        """Save one photo. Returns (filename, capture_time)."""
        now = datetime.datetime.now()
        filename = f"meter_{now:%Y%m%d_%H%M%S}_{now.microsecond // 1000:03d}.jpg"
        self.cam.capture_file(str(self.save_dir / filename))
        self._prune()
        return filename, now

    def _prune(self):
        """Delete the oldest captures beyond `keep`, so the SD card doesn't fill up."""
        if not self.keep:
            return
        photos = sorted(self.save_dir.glob("meter_*.jpg"))
        for old in photos[:-self.keep]:
            old.unlink(missing_ok=True)

    def stop(self):
        self.cam.stop()
        self.cam.close()


if __name__ == "__main__":
    # Quick test: python -m RP_Camera.capture
    cam = CameraController(save_dir=Path(__file__).resolve().parent.parent / "GM_captured_images")
    name, t = cam.capture()
    cam.stop()
    print(f"Saved GM_captured_images/{name} at {t:%H:%M:%S}")
