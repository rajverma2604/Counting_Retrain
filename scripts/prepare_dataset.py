import argparse
import csv
import math
import json
import random
import shutil
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[1]

ORIGINAL = BASE / "dataset/Original/dataset2/dataset2"
MARKED = BASE / "dataset/Marked_Eggs"
OUTPUT = BASE / "dataset/Combined"

SEED = 42

SPLITS = ("train", "val", "test")

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


# ==========================================================
# FIND DATASET STRUCTURE
# ==========================================================

def find_dataset(root):

    candidates = [root] + [
        p for p in root.iterdir() if p.is_dir()
    ]

    for candidate in candidates:

        pairs = {}

        for folder, split in [
            ("train", "train"),
            ("valid", "val"),
            ("val", "val"),
            ("test", "test")
        ]:

            layouts = [
                (
                    candidate / folder / "images",
                    candidate / folder / "labels"
                ),
                (
                    candidate / "images" / folder,
                    candidate / "labels" / folder
                )
            ]

            for images, labels in layouts:

                if images.is_dir() and labels.is_dir():

                    if split in pairs:
                        raise RuntimeError(
                            f"Ambiguous dataset: {candidate}"
                        )

                    pairs[split] = (images, labels)

        if pairs:
            return candidate, pairs

        images = candidate / "images"
        labels = candidate / "labels"

        if images.is_dir() and labels.is_dir():

            if any(
                p.is_file() and
                p.suffix.lower() in EXTENSIONS
                for p in images.iterdir()
            ):

                return candidate, {
                    "train": (images, labels)
                }

    raise RuntimeError(
        f"Dataset structure not found: {root}"
    )


# ==========================================================
# VALIDATE YOLO LABELS
# ==========================================================

def validate_label(path):

    annotations = []

    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        values = list(map(float, line.split()))

        if len(values) != 5:

            raise RuntimeError(
                f"Invalid YOLO detection label: {path}"
            )

        cls, xc, yc, w, h = values

        if not all(math.isfinite(v) for v in values):

            raise RuntimeError(
                f"Non-finite coordinates: {path}"
            )

        if cls != 0:

            raise RuntimeError(
                f"Expected class 0 (egg): {path}"
            )

        if not (
            0 <= xc <= 1 and
            0 <= yc <= 1 and
            0 < w <= 1 and
            0 < h <= 1
        ):

            raise RuntimeError(
                f"Invalid coordinates: {path}"
            )

        if (
            min(xc - w/2, yc - h/2) < -0.001 or
            max(xc + w/2, yc + h/2) > 1.001
        ):

            raise RuntimeError(
                f"Bounding box outside image: {path}"
            )

        annotations.append(tuple(values))

    return tuple(sorted(annotations))


# ==========================================================
# COLLECT DATASET
# ==========================================================

def collect_dataset(root, source):

    if not root.is_dir():
        raise FileNotFoundError(root)

    actual, pairs = find_dataset(root)

    records = []

    for split, (image_dir, label_dir) in pairs.items():

        images = sorted(
            p for p in image_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in EXTENSIONS
        )

        expected_labels = set()

        for image in images:

            relative = image.relative_to(image_dir)

            label = (
                label_dir / relative
            ).with_suffix(".txt")

            if not label.is_file():

                raise RuntimeError(
                    f"Missing label: {image}"
                )

            if label in expected_labels:

                raise RuntimeError(
                    f"Duplicate image stem: {image}"
                )

            expected_labels.add(label)

            annotations = validate_label(label)

            with Image.open(image) as im:
                im.verify()

            digest = hashlib.sha256(
                image.read_bytes()
            ).hexdigest()

            records.append({

                "source": source,

                "split": split,

                "image": image,

                "label": label,

                "key": image.relative_to(
                    actual
                ).as_posix(),

                "annotations": annotations,

                "hash": digest,

                "group": ""

            })

        extras = (
            set(label_dir.rglob("*.txt"))
            - expected_labels
        )

        if extras:

            raise RuntimeError(
                f"Unmatched label: {next(iter(extras))}"
            )

    if not records:

        raise RuntimeError(
            f"No images found: {root}"
        )

    print(source, "images:", len(records))

    return records


# ==========================================================
# SPLIT MARKED EGGS
# ==========================================================

def split_marked(records, args):

    existing = {
        record["split"] for record in records
    }

    mapping = {}

    if args.groups:

        with args.groups.open(
            newline="", encoding="utf-8-sig"
        ) as file:

            for row in csv.DictReader(file):

                key = row["image"].replace(
                    "\\", "/"
                ).strip()

                group = row["group"].strip()

                if not key or not group or key in mapping:

                    raise RuntimeError(
                        "Invalid groups CSV"
                    )

                mapping[key] = group

        if set(mapping) != {
            r["key"] for r in records
        }:

            raise RuntimeError(
                "Groups CSV must contain every marked image."
            )

    groups = defaultdict(list)

    for record in records:

        group = mapping.get(
            record["key"], record["hash"]
        )

        record["group"] = group

        groups[group].append(record)

    if existing == set(SPLITS):

        for items in groups.values():

            if len({
                r["split"] for r in items
            }) != 1:

                raise RuntimeError(
                    "Marked source group leakage detected"
                )

        print("Preserving marked dataset splits.")

        if not mapping:

            print(
                "WARNING: Related capture leakage "
                "has not been checked."
            )

        return records

    if existing != {"train"}:

        raise RuntimeError(
            "Expected train-only export or "
            "complete train/val/test splits."
        )

    if not args.groups and not args.independent_images:

        raise RuntimeError(
            "Use --groups for related captures or "
            "--independent-images for independent images."
        )

    keys = sorted(groups)

    if len(keys) < 3:

        raise RuntimeError(
            "At least three independent groups required."
        )

    random.Random(SEED).shuffle(keys)

    holdout = max(1, round(len(keys) * 0.10))

    if holdout * 2 >= len(keys):
        holdout = 1

    for index, key in enumerate(keys):

        if index < holdout:

            split = "val"

        elif index < holdout * 2:

            split = "test"

        else:

            split = "train"

        for record in groups[key]:

            record["split"] = split

    return records


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--independent-images",
        action="store_true"
    )

    parser.add_argument(
        "--groups",
        type=Path,
        default=None
    )

    args = parser.parse_args()

    if OUTPUT.exists():

        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    original = collect_dataset(
        ORIGINAL, "original"
    )

    if {
        r["split"] for r in original
    } != set(SPLITS):

        raise RuntimeError(
            "Original dataset requires train/val/test."
        )

    marked = collect_dataset(
        MARKED, "marked"
    )

    marked = split_marked(marked, args)

    records = []

    hashes = {}

    for record in original + marked:

        digest = record["hash"]

        if digest in hashes:

            previous = hashes[digest]

            if (
                previous["split"] != record["split"]
                or previous["annotations"]
                != record["annotations"]
            ):

                raise RuntimeError(
                    "Duplicate leakage or conflicting labels: "
                    f"{record['image']}"
                )

            print(
                "Skipping duplicate:", record["image"]
            )

            continue

        hashes[digest] = record

        records.append(record)

    counts = Counter(
        (r["source"], r["split"])
        for r in records
    )

    for source in ("original", "marked"):

        for split in SPLITS:

            if not counts[source, split]:

                raise RuntimeError(
                    f"Empty split: {source}/{split}"
                )

    stage = OUTPUT.with_name("Combined_building")

    stage.mkdir(parents=True, exist_ok=False)

    manifest = []

    try:

        for split in SPLITS:

            (stage / "images" / split).mkdir(
                parents=True
            )

            (stage / "labels" / split).mkdir(
                parents=True
            )

        for index, record in enumerate(records, 1):

            source = record["source"]

            split = record["split"]

            filename = (
                f"{source}_{index:06d}"
                f"{record['image'].suffix.lower()}"
            )

            image_output = (
                stage / "images" / split / filename
            )

            label_output = (
                stage / "labels" / split /
                Path(filename).with_suffix(".txt")
            )

            shutil.copy2(
                record["image"], image_output
            )

            shutil.copy2(
                record["label"], label_output
            )

            manifest.append({

                "source": source,

                "split": split,

                "group": record["group"],

                "original_image": str(record["image"]),

                "image": filename,

                "annotations": len(record["annotations"])

            })

        yaml = f"""path: {json.dumps(OUTPUT.as_posix())}
train: images/train
val: images/val
test: images/test

nc: 1

names:
  0: egg
"""

        (stage / "data.yaml").write_text(
            yaml, encoding="utf-8"
        )

        with (stage / "manifest.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(manifest[0])
            )

            writer.writeheader()

            writer.writerows(manifest)

        stage.rename(OUTPUT)

    except Exception:

        shutil.rmtree(stage)

        raise

    print("=" * 70)

    print(" COMBINED DATASET SUMMARY")

    print("=" * 70)

    for (source, split), count in sorted(
        counts.items()
    ):

        print(
            f"{source:10} | {split:5} | Images: {count}"
        )

    print("Total images:", len(records))

    print(
        "Total annotations:",
        sum(len(r["annotations"]) for r in records)
    )

    print("Output:", OUTPUT)

    print("Original dataset modified: NO")

    print("Image recompression: NO")


if __name__ == "__main__":
    main()

