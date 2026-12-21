import csv
import json
import shutil
import argparse

from pathlib import Path
from collections import Counter

from prepare_dataset import collect_dataset, split_marked

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[1]

SOURCE = BASE / "dataset/Marked_Eggs"

OUTPUT = BASE / "dataset/Marked_Training"

SPLITS = ("train", "val", "test")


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

    records = collect_dataset(
        SOURCE,
        "marked"
    )

    records = split_marked(
        records,
        args
    )

    hashes = {}

    unique_records = []

    for record in records:

        digest = record["hash"]

        if digest in hashes:

            previous = hashes[digest]

            if (
                previous["split"] != record["split"]
                or previous["annotations"]
                != record["annotations"]
            ):

                raise RuntimeError(
                    f"Duplicate conflict: {record['image']}"
                )

            print(
                "Skipping duplicate:", record["image"]
            )

            continue

        hashes[digest] = record

        unique_records.append(record)

    records = unique_records

    counts = Counter(
        record["split"]
        for record in records
    )

    for split in SPLITS:

        if not counts[split]:

            raise RuntimeError(
                f"Empty dataset split: {split}"
            )

    stage = OUTPUT.with_name("Marked_Training_building")

    stage.mkdir(
        parents=True,
        exist_ok=False
    )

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

            split = record["split"]

            filename = (
                f"marked_{index:05d}"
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
                record["image"],
                image_output
            )

            shutil.copy2(
                record["label"],
                label_output
            )

            manifest.append({

                "image": filename,

                "original_image": str(record["image"]),

                "split": split,

                "group": record["group"],

                "annotations": len(
                    record["annotations"]
                )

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
            yaml,
            encoding="utf-8"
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

    print(" MARKED EGG DATASET PREPARATION")

    print("=" * 70)

    for split in SPLITS:

        print(
            f"{split:10} | Images: {counts[split]}"
        )

    print("Total images:", len(records))

    print(
        "Total annotations:",
        sum(len(r["annotations"]) for r in records)
    )

    print("Output:", OUTPUT)

    print("Old dataset used: NO")

    print("Original images modified: NO")


if __name__ == "__main__":
    main()
