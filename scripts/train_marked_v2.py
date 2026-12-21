#!/usr/bin/env python3

import torch
import shutil
import argparse

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO

BASE = Path(__file__).resolve().parents[1]

BASE_MODEL = BASE / (
    "models/egg_counting_marked_only_20261220_190440_934357.pt"
)

DATASET = BASE / "dataset/Marked_Training/data.yaml"
TRAINING_DIR = BASE / "training"

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.0005)

    args = parser.parse_args()

    for path in (BASE_MODEL, DATASET):

        if not path.is_file():
            raise FileNotFoundError(path)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    print("=" * 70)
    print("YOLO11N MARKED EGG RETRAINING - V2")
    print("=" * 70)
    print("Base model:", BASE_MODEL)
    print("Dataset:", DATASET)
    print("GPU:", torch.cuda.get_device_name(args.device))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    run_name = f"yolo11n_marked_v2_{args.imgsz}_{timestamp}"

    model = YOLO(str(BASE_MODEL), task="detect")

    if model.names != {0: "egg"}:
        raise RuntimeError(f"Unexpected model classes: {model.names}")

    model.train(

        data=str(DATASET),

        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        nbs=args.batch,
        device=args.device,

        workers=4,

        pretrained=True,
        resume=False,

        optimizer="AdamW",
        lr0=args.lr,
        lrf=0.01,
        cos_lr=True,

        momentum=0.9,
        weight_decay=0.0005,

        warmup_epochs=0.0,

        amp=True,
        freeze=None,

        scale=0.2,
        translate=0.05,
        degrees=5.0,

        hsv_h=0.015,
        hsv_s=0.3,
        hsv_v=0.3,

        fliplr=0.5,
        flipud=0.0,

        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        close_mosaic=0,

        patience=0,

        seed=42,
        deterministic=True,

        cache=False,

        project=str(TRAINING_DIR),
        name=run_name,
        exist_ok=False,

        save=True,
        save_period=10,
        plots=True,
        val=True
    )

    run_dir = Path(model.trainer.save_dir)

    for name in ("best", "last"):

        source = run_dir / "weights" / f"{name}.pt"

        if not source.is_file():
            raise FileNotFoundError(source)

        destination = BASE / "models" / (
            f"egg_counting_v2_{args.imgsz}_{timestamp}_{name}.pt"
        )

        shutil.copy2(source, destination)

        print(f"{name.upper()} MODEL:", destination)

    print("Training reports:", run_dir)
    print("Original and V1 models modified: NO")


if __name__ == "__main__":
    main()
