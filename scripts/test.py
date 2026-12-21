#!/usr/bin/env python3

import cv2
import csv
import torch
import argparse
import numpy as np

from pathlib import Path
from datetime import datetime

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from ultralytics import YOLO


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[1]

ORIGINAL_MODEL = BASE / "models/best11n.pt"

RETRAINED_MODEL = BASE / (
    "models/"
    "egg_counting_marked_only_20261220_190440_934357.pt"
)

INPUT_DIR = BASE / "testing/input"

OUTPUT_DIR = BASE / "testing/output"

DEVICE = 0

IMG_SIZE = 640

CONFIDENCE = 0.20

MAX_DETECTIONS = 1000

EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".heic",
    ".heif"
}

register_heif_opener()


# ==========================================================
# READ IMAGE
# ==========================================================

def read_image(path):

    with Image.open(path) as image:

        image = ImageOps.exif_transpose(image)

        image = image.convert("RGB")

        return cv2.cvtColor(
            np.array(image),
            cv2.COLOR_RGB2BGR
        )


# ==========================================================
# ADD SUMMARY HEADER
# ==========================================================

def add_header(image, name, count, inference_ms):

    height, width = image.shape[:2]

    header_height = max(
        90,
        int(height * 0.08)
    )

    header = np.full(
        (header_height, width, 3),
        25,
        dtype=np.uint8
    )

    lines = [

        f"MODEL: {name}",

        f"EGG COUNT: {count} | "
        f"INFERENCE: {inference_ms:.2f} ms"

    ]

    scale = max(
        0.3,
        min(2.0, width / 1400)
    )

    thickness = max(
        1,
        int(scale * 2)
    )

    for index, text in enumerate(lines):

        text_width = cv2.getTextSize(
            text,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            thickness
        )[0][0]

        effective_scale = min(
            scale,
            scale * max(width - 30, 1) /
            max(text_width, 1)
        )

        cv2.putText(

            header,

            text,

            (
                15,
                int(
                    header_height *
                    (index + 1) / 2.6
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            effective_scale,

            (255, 255, 255),

            thickness,

            cv2.LINE_AA

        )

    return np.vstack(
        (header, image)
    )


# ==========================================================
# RUN INFERENCE
# ==========================================================

def predict(model, image, name, args):

    result = model.predict(

        source=image,

        imgsz=args.imgsz,

        conf=args.conf,

        iou=args.iou,

        device=args.device,

        max_det=MAX_DETECTIONS,

        classes=[0],

        verbose=False,

        save=False

    )[0]

    count = (

        len(result.boxes)

        if result.boxes is not None

        else 0

    )

    inference_ms = result.speed.get(
        "inference", 0.0
    )

    annotated = result.plot(

        labels=True,

        conf=True,

        line_width=2

    )

    annotated = add_header(

        annotated,

        name,

        count,

        inference_ms

    )

    return annotated, count, inference_ms


# ==========================================================
# SAVE IMAGE
# ==========================================================

def save_image(path, image):

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    success, encoded = cv2.imencode(

        ".jpg",

        image,

        [cv2.IMWRITE_JPEG_QUALITY, 100]

    )

    if not success:

        raise RuntimeError(
            f"Cannot encode image: {path}"
        )

    encoded.tofile(str(path))


# ==========================================================
# SIDE-BY-SIDE COMPARISON
# ==========================================================

def create_comparison(original, retrained):

    target_height = min(

        original.shape[0],

        retrained.shape[0],

        1400

    )

    images = []

    for image in (original, retrained):

        height, width = image.shape[:2]

        target_width = max(
            1,
            int(width * target_height / height)
        )

        resized = cv2.resize(

            image,

            (target_width, target_height),

            interpolation=cv2.INTER_AREA

        )

        images.append(resized)

    separator = np.full(

        (target_height, 8, 3),

        255,

        dtype=np.uint8

    )

    return np.hstack(

        (
            images[0],
            separator,
            images[1]
        )

    )


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_DIR
    )

    parser.add_argument(
        "--original",
        type=Path,
        default=ORIGINAL_MODEL
    )

    parser.add_argument(
        "--retrained",
        type=Path,
        default=RETRAINED_MODEL
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMG_SIZE
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=CONFIDENCE
    )

    parser.add_argument(
        "--iou",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--device",
        type=str,
        default=str(DEVICE)
    )

    args = parser.parse_args()

    if not 0 < args.conf <= 1:

        parser.error(
            "Confidence must be within (0, 1]."
        )

    if not 0 < args.iou <= 1:

        parser.error(
            "IoU must be within (0, 1]."
        )

    if args.imgsz <= 0:

        parser.error(
            "Image size must be positive."
        )

    if args.device != "cpu":

        if not args.device.isdigit():

            parser.error(
                "Device must be a GPU index or cpu."
            )

        if not torch.cuda.is_available():

            raise RuntimeError("CUDA unavailable.")

        if int(args.device) >= torch.cuda.device_count():

            raise RuntimeError(
                f"GPU {args.device} unavailable."
            )

    for path in (
        args.original,
        args.retrained
    ):

        if not path.is_file():

            raise FileNotFoundError(path)

    if args.input.is_file():

        images = [args.input]

    elif args.input.is_dir():

        images = sorted(

            p for p in args.input.rglob("*")

            if p.is_file()

            and p.suffix.lower() in EXTENSIONS

        )

    else:

        raise FileNotFoundError(args.input)

    if not images:

        raise RuntimeError(
            "No testing images found."
        )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    output = OUTPUT_DIR / (
        f"comparison_{timestamp}"
    )

    output.mkdir(
        parents=True,
        exist_ok=False
    )

    print("=" * 75)

    print(" YOLO11N EGG COUNTING MODEL COMPARISON")

    print("=" * 75)

    print("Original model:", args.original)

    print("Retrained model:", args.retrained)

    print("Input images:", len(images))

    print("Image size:", args.imgsz)

    print("Confidence:", args.conf)

    print("IoU:", args.iou)

    print("Device:", args.device)

    print("Output:", output)

    original_model = YOLO(
        str(args.original),
        task="detect"
    )

    retrained_model = YOLO(
        str(args.retrained),
        task="detect"
    )

    for model in (original_model, retrained_model):

        if model.names != {0: "egg"}:

            raise RuntimeError(
                f"Unexpected class mapping: {model.names}"
            )

    # Warm up both models.

    dummy = np.zeros(
        (640, 640, 3),
        dtype=np.uint8
    )

    predict(
        original_model,
        dummy,
        "ORIGINAL",
        args
    )

    predict(
        retrained_model,
        dummy,
        "RETRAINED",
        args
    )

    rows = []

    total_original = 0

    total_retrained = 0

    for index, path in enumerate(images, 1):

        image = read_image(path)

        original, count1, time1 = predict(

            original_model,

            image,

            "ORIGINAL",

            args

        )

        retrained, count2, time2 = predict(

            retrained_model,

            image,

            "RETRAINED",

            args

        )

        comparison = create_comparison(

            original,

            retrained

        )

        filename = (
            f"{index:04d}_{path.stem}.jpg"
        )

        save_image(

            output / "Original" / filename,

            original

        )

        save_image(

            output / "Retrained" / filename,

            retrained

        )

        save_image(

            output / "Comparison" / filename,

            comparison

        )

        total_original += count1

        total_retrained += count2

        rows.append({

            "image": str(path),

            "original_count": count1,

            "retrained_count": count2,

            "count_difference": count2 - count1,

            "original_inference_ms": round(time1, 3),

            "retrained_inference_ms": round(time2, 3)

        })

        print(

            f"[{index}/{len(images)}] "

            f"{path.name} | "

            f"Original: {count1} | "

            f"Retrained: {count2} | "

            f"Difference: {count2 - count1:+d}"

        )

    with (output / "comparison_report.csv").open(

        "w",

        newline="",

        encoding="utf-8"

    ) as file:

        writer = csv.DictWriter(

            file,

            fieldnames=list(rows[0].keys())

        )

        writer.writeheader()

        writer.writerows(rows)

    print("\n" + "=" * 75)

    print(" FINAL COMPARISON SUMMARY")

    print("=" * 75)

    print("Total images:", len(images))

    print("Original model egg count:", total_original)

    print("Retrained model egg count:", total_retrained)

    print(
        "Count difference:",
        total_retrained - total_original
    )

    print(
        "Average original inference:",
        round(
            sum(
                r["original_inference_ms"]
                for r in rows
            ) / len(rows),
            2
        ),
        "ms"
    )

    print(
        "Average retrained inference:",
        round(
            sum(
                r["retrained_inference_ms"]
                for r in rows
            ) / len(rows),
            2
        ),
        "ms"
    )

    print("Results:", output)

    print("=" * 75)


if __name__ == "__main__":
    main()
