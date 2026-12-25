#!/usr/bin/env python3

import cv2
import json
import random
import hashlib
import numpy as np

from pathlib import Path
from datetime import datetime
from ultralytics.data.augment import LetterBox


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

NORMAL_SOURCE = BASE / (
    "dataset/Original/dataset2/dataset2/train/images"
)

MARKED_SOURCE = BASE / (
    "dataset/Marked_Training/images/train"
)

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

DEST = (
    BASE / "conversion/calibration"
    / f"yolo11n_v2_128_{STAMP}"
)

RAW_DIR = DEST / "raw"

NORMAL_COUNT = 109
MARKED_COUNT = 19
TOTAL_COUNT = 128

SIZE = 640
SEED = 42

EXPECTED_BYTES = 4915200

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ==========================================================
# COLLECT AND SELECT CALIBRATION IMAGES
# ==========================================================

def get_images(folder):

    if not folder.is_dir():
        raise FileNotFoundError(folder)

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )


normal_images = get_images(NORMAL_SOURCE)
marked_images = get_images(MARKED_SOURCE)

assert len(normal_images) >= NORMAL_COUNT
assert len(marked_images) >= MARKED_COUNT

rng = random.Random(SEED)

selected_marked = rng.sample(
    marked_images,
    MARKED_COUNT
)

seen = set()

for path in selected_marked:

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest in seen:
        raise RuntimeError(
            f"Duplicate marked image: {path}"
        )

    seen.add(digest)

selected_normal = []

for path in rng.sample(
    normal_images,
    len(normal_images)
):

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    if digest in seen:
        continue

    seen.add(digest)

    selected_normal.append(path)

    if len(selected_normal) == NORMAL_COUNT:
        break

assert len(selected_normal) == NORMAL_COUNT

selected = (
    [("normal", p) for p in selected_normal]
    +
    [("marked", p) for p in selected_marked]
)

rng.shuffle(selected)

assert len(selected) == TOTAL_COUNT

RAW_DIR.mkdir(
    parents=True,
    exist_ok=False
)

print("=" * 75)
print(" YOLO11N V2 QNN CALIBRATION DATASET")
print("=" * 75)

print("Normal images:", len(selected_normal))
print("Marked images:", len(selected_marked))
print("Total images:", len(selected))
print("Output:", DEST)


# ==========================================================
# PREPROCESSING
# ==========================================================

letterbox = LetterBox(
    new_shape=(SIZE, SIZE),
    auto=False,
    stride=32
)

entries = []
manifest = []

for index, (category, path) in enumerate(
    selected
):

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(
            f"Cannot read image: {path}"
        )

    height, width = image.shape[:2]

    resized = letterbox(
        image=image
    )

    rgb = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    tensor = np.ascontiguousarray(
        rgb[None],
        dtype=np.float32
    ) / np.float32(255.0)

    assert tensor.shape == (
        1, SIZE, SIZE, 3
    )

    assert tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    assert np.isfinite(tensor).all()

    assert tensor.min() >= 0
    assert tensor.max() <= 1

    raw = RAW_DIR / (
        f"calib_{index:04d}.raw"
    )

    tensor.tofile(raw)

    assert raw.stat().st_size == EXPECTED_BYTES

    entries.append(
        str(raw.resolve())
    )

    manifest.append({

        "index": index,

        "category": category,

        "source": str(path),

        "raw": str(raw.resolve()),

        "original_width": width,

        "original_height": height,

        "shape": list(tensor.shape),

        "dtype": str(tensor.dtype),

        "min": float(tensor.min()),

        "max": float(tensor.max()),

        "sha256": hashlib.sha256(
            raw.read_bytes()
        ).hexdigest()
    })

    print(
        f"[{index + 1:03d}/{TOTAL_COUNT}] "
        f"{category:6} | "
        f"{path.name} -> {raw.name}"
    )


# ==========================================================
# SAVE CALIBRATION FILES
# ==========================================================

input_list = DEST / "input_list.txt"

input_list.write_text(
    "\n".join(entries) + "\n"
)

(DEST / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

total_bytes = sum(
    p.stat().st_size
    for p in RAW_DIR.glob("*.raw")
)

assert len(entries) == TOTAL_COUNT

assert total_bytes == (
    TOTAL_COUNT * EXPECTED_BYTES
)

benchmark_dir = (
    BASE / "conversion/benchmarks"
)

benchmark_dir.mkdir(
    parents=True,
    exist_ok=True
)

(
    benchmark_dir / "latest_calibration.txt"
).write_text(
    str(input_list.resolve()) + "\n"
)

print("\n" + "=" * 75)
print(" CALIBRATION SUMMARY")
print("=" * 75)

print("Normal images:", NORMAL_COUNT)
print("Marked images:", MARKED_COUNT)
print("Total images:", len(entries))

print("Input shape: [1, 640, 640, 3]")
print("Layout: NHWC")
print("Color format: RGB")
print("Data type: float32")

print("Bytes per input:", EXPECTED_BYTES)

print(
    "Total size:",
    round(total_bytes / 1024**2, 2),
    "MiB"
)

print("Input list:", input_list)
print("Original images modified: NO")

print("FINAL RESULT: PASSED")
