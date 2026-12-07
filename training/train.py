"""
training/train.py - turn the checked annotations into YOLO files, then train the dial keypoint model.

usage: python training/train.py DATASET [--stage full|crop] [--epochs N] [--include-auto]
       python training/train.py DATASET --export-only

--stage full (default) trains models/dial_pose.pt on whole photos; --stage crop
trains models/dial_pose_crop.pt on zoomed dials. Uses the GPU when there is one.
"""
import argparse
import os
import re
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath, PureWindowsPath

import cv2

from common import CLASSES, ROOT, dial_centre, load_annotations, location, split_of
from reading_pose import CROP_SIZE, square_crop


# ── Step 1: annotations -> YOLO pose files ────────────────────────────────────

NO_KP = "0 0 0 0 0 0 0 0 0"  # 3 keypoints x (x, y, visible), all "not there"


def keypoints(d, to):
    """'x y v' x 3 (pivot, tip, ring) for a reading dial; to() maps a point to 0-1."""
    ring = "{:.6f} {:.6f} 2".format(*to(dial_centre(d)))  # v = 2: visible
    if d.get("pivot") and d.get("tip") and not d.get("hidden"):
        return " ".join("{:.6f} {:.6f} 2".format(*to(p)) for p in (d["pivot"], d["tip"])) + " " + ring
    return "0 0 0 0 0 0 " + ring  # hidden needle: dial and ring still known


def label_lines(entry):
    """The label file's lines for one whole photo: one line per dial."""
    W, H = entry["width"], entry["height"]
    lines = []
    for d in entry["dials"]:
        # keep the box inside the photo, and skip boxes too small to be a dial
        x1, y1, x2, y2 = d["box"]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cls = CLASSES.index(d["cls"])
        # YOLO boxes are centre x, centre y, width, height, as fractions of the photo
        box = f"{(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}"
        # A hidden needle keeps its box and ring (the model still learns to find
        # the dial) but its pivot and tip get visibility 0, so they don't count.
        kp = keypoints(d, lambda p: (p[0] / W, p[1] / H)) if d["cls"] == "reading" else NO_KP
        lines.append(f"{cls} {box} {kp}")
    return lines


def export_crops(entry, img, out_dir, split, stem):
    """One crop per reading dial with its keypoints. Returns how many."""
    n = 0
    for i, d in enumerate(entry["dials"]):
        if d["cls"] != "reading":
            continue
        # the same zoomed square the reader cuts out at reading time (reading_pose.square_crop)
        crop, x0, y0, s = square_crop(img, d["box"])

        def to(p):  # photo pixels -> 0-1 inside the crop
            return (p[0] - x0) / s / CROP_SIZE, (p[1] - y0) / s / CROP_SIZE

        bx1, by1 = to(d["box"][:2])
        bx2, by2 = to(d["box"][2:])
        name = f"{stem}__d{i}"
        cv2.imwrite(str(out_dir / "images" / split / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        label = (f"0 {(bx1 + bx2) / 2:.6f} {(by1 + by2) / 2:.6f} {bx2 - bx1:.6f} {by2 - by1:.6f} "
                 f"{keypoints(d, to)}")
        (out_dir / "labels" / split / f"{name}.txt").write_text(label + "\n")
        n += 1
    return n


def write_yaml(out, names):
    """data.yaml: tells YOLO where the train/val/test images are and what the classes are."""
    lines = [f"path: {out.resolve().as_posix()}",
             "train: images/train", "val: images/val", "test: images/test",
             "kpt_shape: [3, 3]   # pivot, tip, ring centre; (x, y, visible)",
             "flip_idx: [0, 1, 2]", "names:"]
    lines += [f"  {i}: {c}" for i, c in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(lines) + "\n")


def export(dataset, include_auto=False):
    """Rebuild DATASET/yolo/ and DATASET/yolo_crops/ from annotations.json."""
    ann = load_annotations(dataset)
    out, crops_out = dataset / "yolo", dataset / "yolo_crops"
    for o in (out, crops_out):  # start clean, so no photo from an older export is left over
        if o.exists():
            shutil.rmtree(o)
    use = {"checked"} | ({"auto"} if include_auto else set())

    counts, metas = Counter(), Counter()
    for name, e in sorted(ann.items()):
        if e.get("status", "auto") not in use:
            continue
        split = split_of(location(e))  # "train", "val" or "test", decided by the meter's location
        for o in (out, crops_out):
            (o / "images" / split).mkdir(parents=True, exist_ok=True)
            (o / "labels" / split).mkdir(parents=True, exist_ok=True)
        src = dataset / "images" / name
        dst = out / "images" / split / name
        try:
            os.link(src, dst)  # a hard link: the same file twice, no extra disk space
        except OSError:
            shutil.copy2(src, dst)
        (out / "labels" / split / name).with_suffix(".txt").write_text("\n".join(label_lines(e)) + "\n")
        counts[split] += 1
        counts[split + " crops"] += export_crops(e, cv2.imread(str(src)), crops_out, split, Path(name).stem)
        metas[(split, e["meter"])] += 1

    write_yaml(out, CLASSES)
    write_yaml(crops_out, ["dial"])

    print(f"Exported to {out} and {crops_out.name}/")
    for split in ("train", "val", "test"):
        detail = ", ".join(f"{metas[(split, m)]} {m}" for m in ("4-dial", "5-dial"))
        print(f"  {split:<5} {counts[split]:>4} photos ({detail}), {counts[split + ' crops']} dial crops")
    if not counts["test"] or not counts["val"]:
        print("  Warning: an empty split. Check more photos from more locations.")


# ── Step 2: train, then save the best weights without personal paths ─────────

# Paths that would reveal a user name (C:\Users\..., /home/..., OneDrive)
_LOCAL_PATH = re.compile(r"(?i)([A-Z]:\\Users\\|/Users/|/home/|OneDrive)")


def _strip_paths(v):
    """Local folder paths -> file names, inside the settings a checkpoint stores."""
    if isinstance(v, str) and _LOCAL_PATH.search(v):
        return (PureWindowsPath(v) if "\\" in v else PurePosixPath(v)).name
    # settings are nested dicts and lists: clean every level
    if isinstance(v, dict):
        return {k: _strip_paths(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return type(v)(_strip_paths(x) for x in v)
    return v


def save_clean(src, dest):
    """Copy a checkpoint to dest without local paths (user names) in its settings.
    The weights are untouched."""
    import torch
    ck = torch.load(src, map_location="cpu", weights_only=False)
    for k in list(ck):
        if k in ("model", "ema"):
            if ck[k] is not None and isinstance(getattr(ck[k], "args", None), dict):
                ck[k].args = _strip_paths(ck[k].args)
        elif k != "optimizer":
            ck[k] = _strip_paths(ck[k])
    torch.save(ck, dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--model", default="yolo26n-pose.pt",
                    help="starting weights: yolo26n-pose.pt (small, fast on the Pi) or yolo26s-pose.pt")
    ap.add_argument("--stage", choices=["full", "crop"], default="full")
    ap.add_argument("--epochs", type=int, default=0, help="0 = 150 (full) or 100 (crop)")
    ap.add_argument("--imgsz", type=int, default=0,
                    help="0 = 1280 for full photos (dials are small) or 320 for crops")
    ap.add_argument("--batch", type=int, default=0, help="0 = automatic")
    ap.add_argument("--name", default="")
    ap.add_argument("--include-auto", action="store_true",
                    help="also export photos not yet checked in the annotator (smoke tests only)")
    ap.add_argument("--export-only", action="store_true", help="write the YOLO files, don't train")
    args = ap.parse_args()

    # Step 1: always export first, so training sees the latest annotations
    export(args.dataset, args.include_auto)
    if args.export_only:
        return

    # Settings that differ between the whole-photo model and the crop model
    crop = args.stage == "crop"
    epochs = args.epochs or (100 if crop else 150)  # an epoch = one pass over every training photo
    imgsz = args.imgsz or (320 if crop else 1280)   # the size YOLO shrinks each image to
    name = args.name or ("dial_pose_crop" if crop else "dial_pose")
    data = args.dataset / ("yolo_crops" if crop else "yolo") / "data.yaml"

    # Step 2: train. torch and ultralytics are slow to import, so only now.
    import torch
    from ultralytics import YOLO
    gpu = torch.cuda.is_available()
    if gpu:
        print(f"Training on GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("No GPU visible to PyTorch - training on the CPU (slow). For an NVIDIA GPU, install "
              "the CUDA build of PyTorch: pip install torch torchvision --index-url "
              "https://download.pytorch.org/whl/cu126")
    batch = args.batch or (-1 if gpu else (32 if crop else 4))  # -1 = fit the GPU's memory

    model = YOLO(args.model)  # start from YOLO's pretrained pose model, not from scratch
    model.train(
        data=str(data), epochs=epochs, imgsz=imgsz, batch=batch,
        device=0 if gpu else "cpu", workers=0 if not gpu else 4,
        project=str(ROOT / "training" / "runs"), name=name, exist_ok=False,
        patience=40,              # stop early when val stops improving
        # "augmentation": random changes to each training photo, so the model
        # learns dials at other angles and not just these exact photos
        degrees=30 if crop else 10, fliplr=0.5,  # mirrored dials are still valid dials
        mosaic=0.0 if crop else 1.0, close_mosaic=15,
        plots=True,
    )
    # Copy the best epoch's weights into models/, where the reader looks for them
    best = Path(model.trainer.best)
    dest = ROOT / "models" / f"{name}.pt"
    try:
        save_clean(best, dest)
    except Exception as exc:  # never lose the weights over this
        print(f"Could not strip local paths ({exc}); copying as is - check before committing.")
        shutil.copy2(best, dest)
    print(f"\nBest weights: {best}\nCopied to:    {dest}\n"
          f"Next: python training/evaluate.py {args.dataset}")


if __name__ == "__main__":
    main()
