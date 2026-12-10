"""
train_fire.py - Train YOLO26 on D-Fire (smoke + fire) on your own computer.

    python train_fire.py --check                        # download data, draw sample labels
    python train_fire.py                                # train
    python train_fire.py --resume                       # continue after an interruption
"""
import argparse
import random
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE / "datasets" / "dfire"
RUNS = HERE / "runs"
NAMES = ["smoke", "fire"]          # label 0, label 1
KAGGLE_ID = "sayedgamal99/smoke-fire-detection-yolo"   # D-Fire copy on Kaggle
IMG_TYPES = {".jpg", ".jpeg", ".png", ".bmp"}


def find_splits(root):
    """Find <split>/images folders that have a matching <split>/labels folder."""
    splits = {}
    for d in sorted(root.rglob("images")):
        if d.is_dir() and (d.parent / "labels").is_dir():
            name = d.parent.name.lower()
            name = "val" if name in ("valid", "validation") else name
            if name in ("train", "val", "test"):
                splits[name] = d
    return splits


def prepare(source):
    """Unzip if needed, then write the image lists and data.yaml."""
    if source:
        src = Path(source).expanduser().resolve()
        if not src.exists():
            sys.exit(f"Not found: {src}")
        if src.suffix.lower() == ".zip":
            root = WORK / "raw"
            print(f"Unzipping {src.name} (takes a few minutes)...")
            with zipfile.ZipFile(src) as z:
                z.extractall(root)
        else:
            root = src
    elif find_splits(WORK / "raw"):
        root = WORK / "raw"
    else:
        try:
            import kagglehub
        except ImportError:
            sys.exit("Run this first:  pip install kagglehub")
        print("Downloading D-Fire from Kaggle (a few GB)...")
        root = Path(kagglehub.dataset_download(KAGGLE_ID))

    splits = find_splits(root) if root.exists() else {}
    if "train" not in splits:
        sys.exit("No train/images + train/labels found. Try --source <D-Fire zip or folder>.")

    lists = {k: sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_TYPES)
             for k, d in splits.items()}
    if "val" not in lists:                       # hold out 10% of train
        imgs = lists["train"][:]
        random.Random(0).shuffle(imgs)
        n = max(1, len(imgs) // 10)
        lists["val"], lists["train"] = imgs[:n], imgs[n:]

    WORK.mkdir(parents=True, exist_ok=True)
    yaml = [f"path: {WORK.as_posix()}"]
    for k, imgs in lists.items():
        (WORK / f"{k}.txt").write_text("\n".join(p.as_posix() for p in imgs), encoding="utf-8")
        yaml.append(f"{k}: {k}.txt")
        print(f"  {k:5}: {len(imgs)} images")
    yaml.append("names:")
    yaml += [f"  {i}: {n}" for i, n in enumerate(NAMES)]
    (WORK / "data.yaml").write_text("\n".join(yaml) + "\n", encoding="utf-8")


def check_labels(count=8):
    """Draw boxes on sample images so the class order can be confirmed by eye."""
    from PIL import Image, ImageDraw

    out = HERE / "label_check"
    out.mkdir(exist_ok=True)
    imgs = (WORK / "train.txt").read_text(encoding="utf-8").splitlines()
    random.Random(1).shuffle(imgs)
    done = 0
    for line in imgs:
        img = Path(line)
        label = img.parent.parent / "labels" / (img.stem + ".txt")
        if not label.exists() or not label.read_text().strip():
            continue
        im = Image.open(img).convert("RGB")
        draw = ImageDraw.Draw(im)
        W, H = im.size
        for row in label.read_text().splitlines():
            if not row.strip():
                continue
            c, x, y, w, h = row.split()[:5]
            c, x, y, w, h = int(c), float(x) * W, float(y) * H, float(w) * W, float(h) * H
            draw.rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], outline="lime", width=2)
            draw.text((x - w / 2 + 3, y - h / 2 + 3), NAMES[c], fill="lime")
        im.save(out / img.name)
        done += 1
        if done == count:
            break
    print(f"Open the folder {out} and check that smoke/fire names are on the right things.")


def main():
    p = argparse.ArgumentParser(description="Train YOLO26 on D-Fire")
    p.add_argument("--source", default="", help="your own D-Fire zip or folder (default: download it)")
    p.add_argument("--check", action="store_true", help="prepare data, draw sample labels, exit")
    p.add_argument("--model", default="yolo26n.pt")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch", type=int, default=8, help="use 4 if you get CUDA out of memory")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    last = RUNS / "fire_yolo26" / "weights" / "last.pt"
    if not args.resume:
        if args.source or not (WORK / "data.yaml").exists():
            prepare(args.source)
        if args.check:
            check_labels()
            return

    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        sys.exit("PyTorch cannot see the GPU. Install the CUDA build: https://pytorch.org/get-started/locally/")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    if args.resume:
        if not last.exists():
            sys.exit(f"Nothing to resume: {last} not found")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(WORK / "data.yaml"),
            epochs=args.epochs,
            patience=args.patience,
            batch=args.batch,
            imgsz=640,
            workers=args.workers,
            device=0,
            amp=True,
            project=str(RUNS),
            name="fire_yolo26",
            exist_ok=True,
            plots=True,
        )

    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    split = "test" if (WORK / "test.txt").exists() else "val"
    m = YOLO(str(best)).val(data=str(WORK / "data.yaml"), split=split, device=0,
                            project=str(RUNS), name=f"fire_{split}", exist_ok=True)
    print(f"\nBest model: {best}")
    print(f"{split} results: mAP50 {m.box.map50:.3f} | mAP50-95 {m.box.map:.3f} | "
          f"precision {m.box.mp:.3f} | recall {m.box.mr:.3f}")


if __name__ == "__main__":      # required on Windows
    main()