"""
training/train.py - train the dial keypoint model.

usage: python training/train.py DATASET [--stage full|crop] [--epochs N]

Two models, both trained from the same annotations (run export_yolo.py first):
  --stage full  (default) whole photo: finds dials, reading vs test, rough
                needle. Saved as models/dial_pose.pt.
  --stage crop  zoomed crop of one dial: precise pivot and tip.
                Saved as models/dial_pose_crop.pt. Optional but recommended.

Uses the NVIDIA GPU when PyTorch can see one (much faster); otherwise the CPU,
which is fine for the crop model but takes hours for the full one.
The best weights are copied into models/ for evaluate.py and reading_pose.py,
with the local folder paths Ultralytics stores in them (which include the
computer's user name) cut down to file names, since models/ is committed.
Training logs and plots go to training/runs/ (not in git).
"""
import argparse
import re
import shutil
from pathlib import Path, PurePosixPath, PureWindowsPath

ROOT = Path(__file__).resolve().parent.parent


_LOCAL_PATH = re.compile(r"(?i)([A-Z]:\\Users\\|/Users/|/home/|OneDrive)")


def _strip_paths(v):
    """Local folder paths -> file names, inside the settings a checkpoint stores."""
    if isinstance(v, str) and _LOCAL_PATH.search(v):
        return (PureWindowsPath(v) if "\\" in v else PurePosixPath(v)).name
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
    args = ap.parse_args()
    crop = args.stage == "crop"
    epochs = args.epochs or (100 if crop else 150)
    imgsz = args.imgsz or (320 if crop else 1280)
    name = args.name or ("dial_pose_crop" if crop else "dial_pose")

    data = args.dataset / ("yolo_crops" if crop else "yolo") / "data.yaml"
    if not data.exists():
        raise SystemExit(f"{data} not found. Run: python training/export_yolo.py {args.dataset}")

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

    model = YOLO(args.model)
    model.train(
        data=str(data), epochs=epochs, imgsz=imgsz, batch=batch,
        device=0 if gpu else "cpu", workers=0 if not gpu else 4,
        project=str(ROOT / "training" / "runs"), name=name, exist_ok=False,
        patience=40,              # stop early when val stops improving
        degrees=30 if crop else 10, fliplr=0.5,  # mirrored dials are still valid dials
        mosaic=0.0 if crop else 1.0, close_mosaic=15,
        plots=True,
    )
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
