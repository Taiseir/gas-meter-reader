# Gas Meter Reader — UH Mānoa Energy & Sustainability VIP

Reads an analog gas meter from a photograph: find the dials, read each needle,
correct the digits, log a value.

Team π-oneers, Fall 2026. Carried forward from Fall 2025 (Mark Davis) and
Spring 2026 (Kristine Loquias).

## Provenance

The Spring 2026 code was only ever distributed as a PDF printout. The modules
here were reconstructed from that printout on 2026-10-27: indentation and line
breaks were rebuilt, logic is unchanged. They import cleanly but have not yet
been run end to end — treat them as a starting point, not a working baseline.

`classifier_infer.py` was never in the printout. See its docstring.

## Layout

Everything runs locally: no internet connection or API key is needed.

| File | What it does |
| --- | --- |
| `main.py` | Entry point. Load photos or take them with the Pi camera, read, vote, log. |
| `excel_report.py` | Puts all day folders' readings into one Excel workbook (`--by-folder`). |
| `image_io.py` | Opens photos for both readers: JPG, PNG and iPhone HEIC. |
| `reading_pose.py` | Default reader: a YOLO26 pose model (`models/dial_pose.pt`, `dial_pose_crop.pt`) finds each dial, its needle tip and the centre of its numbers. |
| `reading_combined.py` | Experiment: the model checked by the OpenCV needle finders. Not used: no better than the model alone. |
| `detection_local.py` | Older reader (`--reader opencv`): finds the dials with a local YOLO model (`models/best.pt`). |
| `reading_main.py` | Older reader: reads each needle (ray / contour / line), then checks neighbouring dials agree. |
| `training/` | Annotate photos, train and evaluate the pose model. `python training/annotate.py DATASET` opens the annotator; its *Add photos* button takes a folder of photos to label for training. |
| `RP_Camera/capture.py` | Raspberry Pi camera capture (picamera2). |
| `reading_ensemble.py`, `ensemble_utils.py`, `classifier_infer.py` | Older ensemble reader from Spring 2026. Not used by `main.py`. |

The Roboflow-hosted detector (`detection_main.py`) was removed in Nov 2026; it is
in the git history if needed.

## Known issues

- **Meter layout is a setting.** `METERS` in `main.py` holds each layout: dial
  count, which way the 1,000 dial turns, and whether to measure from the
  pointer hub. Pick one with `--meter 4-dial` or `--meter 5-dial`, or let the
  keypoint model work it out with `--meter auto` (right on 487 of 488 checked
  photos; several photos of one reading vote on it).
- **The pose model reads 78 of 105 held-out photos exactly** (single photos,
  the OpenCV reader: 32). Voting over several camera photos catches most of
  the rest. The OpenCV reader is weak on blurry photos: the pointer is grey and
  the printed digits are black, so the mask can lock onto digits.
- **After pulling on the Pi, run `pip install -U -r requirements.txt` once**:
  the pose model needs ultralytics 8.4+. Until then `main.py` falls back to the
  OpenCV reader and says so.
- **The classifier is disabled.** It was a car-colour demo model weighted
  higher than the three geometric methods.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate   # on the Pi add --system-site-packages
pip install -r requirements.txt
python main.py path/to/photos --meter auto                  # every photo in a folder
python main.py path/to/captures --by-folder --meter auto    # one subfolder per day (see below)
python main.py --camera --every 900 --meter 4-dial          # Pi camera, a reading every 15 min
```

`--meter` says which kind of meter is in the photos:

- `auto`: the model counts the reading dials and works it out for each photo
  (with several photos of one reading, they vote). Use it when you don't know
  the meter or a folder mixes meters.
- `4-dial` or `5-dial`: name it yourself. Slightly safer for a camera that
  always looks at the same meter (the Hale Kahawai camera's meter is 4-dial).
  The older OpenCV reader (`--reader opencv`) always needs one of these.
- Left out, it means `4-dial`.

A folder holding one subfolder per day (as the Pi camera saves them) can be
read with `python main.py path/to/captures --by-folder --meter 4-dial`: each
day folder gets its own `readings.csv`, and running it again later only reads
photos that are new since. Night photos are marked "too dark to read". All days also
go into one Excel workbook, `readings.xlsx`, next to the day folders: a table
of every photo (time taken, image, reading, likely misreads marked), a sheet
per day (gas used) and a chart of the reading over time. Add
`--annotate` to also get a copy of every photo with the dials, needles and
reading drawn on it, in an `annotated` folder next to the photos.

Photos can be JPG, PNG or HEIC. Readings of photos and folders given on the
command line are appended to `photo_readings.csv` (`--csv FILE` for another
file, `--no-csv` to skip), with the time each photo was taken. Camera readings
go to `readings.csv`. On Windows with Smart App Control on, HEIC photos are
decoded with Windows' own HEIF decoder (the HEIF Image Extensions from the
Microsoft Store, used by Photos).

The Roboflow key printed in the Spring 2026 PDF is public and should be rotated.
