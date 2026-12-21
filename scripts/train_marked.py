#!/usr/bin/env python3

import torch
import json
import shutil
import argparse

from pathlib import Path
from datetime import datetime

from ultralytics import YOLO


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[1]

PRETRAINED_MODEL = BASE / "models/best11n.pt"

FINAL_MODEL = BASE / "models/egg_counting_retrained.pt"

DATASET = BASE / "dataset/Marked_Training/data.yaml"

TRAINING_DIR = BASE / "training"

HISTORY_DIR = BASE / "models/history"

DEVICE = 0

EPOCHS = 50

IMG_SIZE = 640

BATCH_SIZE = 2

LEARNING_RATE = 0.0005


# ==========================================================
# SAVE BEST MODEL
# ==========================================================

def save_best_model(model):

    run_dir = Path(model.trainer.save_dir)

    best_model = run_dir / "weights/best.pt"

    if not best_model.is_file():

        raise FileNotFoundError(best_model)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    candidate = BASE / "models" / (
        f"egg_counting_marked_only_{timestamp}.pt"
    )

    shutil.copy2(
        best_model,
        candidate
    )

    print("\n===== TRAINING COMPLETED =====")

    print("Best weights:", best_model)

    print("Candidate model:", candidate)

    print("Training reports:", run_dir)

    print("Original model modified: NO")

    print(
        "Validate candidate before replacing "
        "the production model."
    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMG_SIZE
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=BATCH_SIZE
    )

    parser.add_argument(
        "--device",
        type=int,
        default=DEVICE
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=LEARNING_RATE
    )

    args = parser.parse_args()

    if min(
        args.epochs,
        args.imgsz,
        args.batch
    ) < 1 or args.lr <= 0:

        parser.error("Training values must be positive.")

    if not PRETRAINED_MODEL.is_file():

        raise FileNotFoundError(
            PRETRAINED_MODEL
        )

    if not DATASET.is_file():

        raise FileNotFoundError(DATASET)

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA unavailable."
        )

    if not (
        0 <= args.device < torch.cuda.device_count()
    ):

        raise RuntimeError(
            f"GPU {args.device} unavailable."
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_name = (
        f"yolo11n_marked_only_"
        f"{args.imgsz}_{timestamp}"
    )

    # Load the existing trained YOLO11n weights.

    model = YOLO(
        str(PRETRAINED_MODEL),
        task="detect"
    )

    if model.task != "detect":

        raise RuntimeError(
            "Expected object detection model."
        )

    if model.names != {0: "egg"}:

        raise RuntimeError(
            f"Unexpected classes: {model.names}"
        )

    train_args = {

        "data": str(DATASET),

        "epochs": args.epochs,

        "imgsz": args.imgsz,

        "batch": args.batch,

        "device": args.device,

        "workers": 0,

        "pretrained": True,

        "optimizer": "AdamW",

        "lr0": args.lr,

        "lrf": 0.01,

        "cos_lr": True,

        "weight_decay": 0.0005,

        "momentum": 0.9,

        "amp": True,

        "scale": 0.5,

        "hsv_h": 0.015,

        "hsv_s": 0.5,

        "hsv_v": 0.4,

        "degrees": 10,

        "translate": 0.1,

        "shear": 0.0,

        "mosaic": 0.0,

        "mixup": 0.0,

        "close_mosaic": 10,

        "patience": 15,

        "seed": 42,

        "deterministic": True,

        "cache": False,

        "project": str(TRAINING_DIR),

        "name": run_name,

        "exist_ok": False,

        "resume": False,

        "save": True,

        "save_period": 10,

        "plots": True,

        "val": True

    }

    print("=" * 75)

    print(" YOLO11N EGG COUNTING RETRAINING")

    print("=" * 75)

    print("Existing model:", PRETRAINED_MODEL)

    print("Dataset:", DATASET)

    print(
        "GPU:",
        torch.cuda.get_device_name(args.device)
    )

    print("Class 0: egg")

    print(
        json.dumps(
            train_args,
            indent=4,
            default=str
        )
    )

    model.train(**train_args)

    save_best_model(model)


if __name__ == "__main__":
    main()

