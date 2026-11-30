"""
image_io.py - open meter photos, including iPhone HEIC files.

load_image(path) returns an upright BGR image (as cv2.imread would) for JPG,
PNG and HEIC/HEIF. taken_at(path) is when the photo was taken, or None.

HEIC is decoded with pillow-heif (requirements.txt). Where that can't load
(on Windows with Smart App Control on, its unsigned DLL is blocked: "An
Application Control policy has blocked this file"), Windows' own HEIF decoder
is used instead, through PowerShell (needs the "HEIF Image Extensions" from
the Microsoft Store, which the Photos app uses too).
"""
import datetime
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
HEIF_EXTS = {".heic", ".heif"}

_heif = {}        # "ok": pillow-heif registered, or "error": why it can't be used
_taken = {}       # path -> datetime or None, from the Windows decoder
_last = {}        # the last HEIC decoded: {"key": (path, mtime), "img": BGR image}


def _pillow_heif_ok():
    if not _heif:
        try:
            import pillow_heif
            pillow_heif.register_heif_opener()
            _heif["ok"] = True
        except Exception as exc:  # ImportError, or the DLL blocked by Windows
            _heif["error"] = exc
    return "ok" in _heif


def _is_heif(path):
    return Path(path).suffix.lower() in HEIF_EXTS


# Decode with Windows Imaging Component (WPF), write a JPG, print when it was taken.
_WIC_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationCore
$fs = [IO.File]::OpenRead($env:GM_HEIC_IN)
try {
  $dec = [Windows.Media.Imaging.BitmapDecoder]::Create($fs, 'None', 'OnLoad')
  $frame = $dec.Frames[0]
  $taken = ''
  try { if ($frame.Metadata.DateTaken) { $taken = ([datetime]::Parse($frame.Metadata.DateTaken)).ToString('yyyy-MM-dd HH:mm:ss') } } catch {}
  $enc = New-Object Windows.Media.Imaging.JpegBitmapEncoder
  $enc.QualityLevel = 95
  $enc.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($frame))
  $out = [IO.File]::Create($env:GM_HEIC_OUT)
  try { $enc.Save($out) } finally { $out.Close() }
  "TAKEN=$taken"
} finally { $fs.Close() }
"""


def _load_heif_windows(path):
    if sys.platform != "win32":
        raise RuntimeError(f"Reading HEIC photos needs pillow-heif ({_heif.get('error')}). "
                           "Fix: pip install -r requirements.txt")
    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        env = dict(os.environ, GM_HEIC_IN=str(Path(path).resolve()), GM_HEIC_OUT=tmp)
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", _WIC_SCRIPT],
                           env=env, capture_output=True, text=True, timeout=120)
        img = cv2.imread(tmp) if r.returncode == 0 else None
        if img is None:
            raise RuntimeError("Could not read HEIC photo: pillow-heif is blocked or missing and Windows' "
                               "HEIF decoder failed (install 'HEIF Image Extensions' from the Microsoft "
                               f"Store). {r.stderr.strip()[:200]}")
        stamp = next((line[6:].strip() for line in r.stdout.splitlines() if line.startswith("TAKEN=")), "")
        _taken[str(path)] = datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S") if stamp else None
        return img
    finally:
        os.remove(tmp)


def load_image(path):
    """Upright BGR image. Raises FileNotFoundError if the file doesn't exist or
    can't be read, RuntimeError if a HEIC can't be decoded on this computer."""
    path = Path(path)
    if _is_heif(path):
        if not path.exists():
            raise FileNotFoundError(f"Could not read image: {path}")
        # main.py opens a photo twice in a row (meter type, then reading), and
        # decoding a HEIC is slow, so keep the last one
        key = (str(path.resolve()), path.stat().st_mtime)
        if _last.get("key") != key:
            if _pillow_heif_ok():
                from PIL import Image, ImageOps
                with Image.open(path) as im:
                    rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
                img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            else:
                img = _load_heif_windows(path)
            _last.update(key=key, img=img)
        return _last["img"].copy()
    img = cv2.imread(str(path))  # applies the EXIF orientation itself
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def taken_at(path):
    """When the photo was taken (EXIF DateTimeOriginal, else DateTime), or None."""
    if str(path) in _taken:
        return _taken[str(path)]
    if _is_heif(path) and not _pillow_heif_ok():
        try:
            _load_heif_windows(path)  # also notes when it was taken
        except Exception:
            return None
        return _taken.get(str(path))
    try:
        from PIL import Image
        with Image.open(path) as im:
            exif = im.getexif()
            stamp = exif.get_ifd(0x8769).get(0x9003) or exif.get(0x0132)
        return datetime.datetime.strptime(str(stamp).strip(), "%Y:%m:%d %H:%M:%S") if stamp else None
    except Exception:
        return None
