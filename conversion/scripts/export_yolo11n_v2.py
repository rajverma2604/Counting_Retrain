#!/usr/bin/env python3

import cv2
import json
import shutil
import hashlib

import torch
import onnx
import numpy as np
import onnxruntime as ort

from pathlib import Path
from datetime import datetime
from ultralytics import YOLO
from ultralytics.data.augment import LetterBox
from onnx import helper, TensorProto


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE = Path(__file__).resolve().parents[2]

SOURCE = BASE / (
    "models/egg_counting_v2_640_20261221_135910_362000_best.pt"
)

CONVERSION = BASE / "conversion"

IMG_SIZE = 640

OPSET = 13

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

DEST = CONVERSION / "onnx" / f"export_{STAMP}"

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

torch.set_num_threads(4)


# ==========================================================
# VERIFY SOURCE MODEL
# ==========================================================

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

source_sha = hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest()

DEST.mkdir(parents=True, exist_ok=False)

WEIGHTS = DEST / "egg_counting_v2.pt"

shutil.copy2(SOURCE, WEIGHTS)

print("=" * 75)
print(" YOLO11N V2 - ONNX EXPORT")
print("=" * 75)

print("Source:", SOURCE)
print("SHA256:", source_sha)
print("Image size:", IMG_SIZE)
print("ONNX opset:", OPSET)

model = YOLO(str(WEIGHTS))

assert model.task == "detect"
assert model.names == {0: "egg"}


# ==========================================================
# STANDARD ONNX EXPORT
# ==========================================================

STANDARD = Path(
    model.export(
        format="onnx",
        imgsz=IMG_SIZE,
        batch=1,
        opset=OPSET,
        dynamic=False,
        simplify=False,
        half=False,
        nms=False,
        device="cpu"
    )
)

assert STANDARD.is_file(), STANDARD

graph = onnx.load(str(STANDARD))

onnx.checker.check_model(graph)

options = ort.SessionOptions()
options.intra_op_num_threads = 4

session = ort.InferenceSession(
    str(STANDARD),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

assert len(session.get_inputs()) == 1
assert len(session.get_outputs()) == 1

input_info = session.get_inputs()[0]
output_info = session.get_outputs()[0]

print("\n===== STANDARD ONNX =====")

print("Input name:", input_info.name)
print("Input shape:", input_info.shape)
print("Output name:", output_info.name)
print("Output shape:", output_info.shape)
print("Graph nodes:", len(graph.graph.node))

assert input_info.name == "images"
assert input_info.shape == [1, 3, 640, 640]
assert input_info.type == "tensor(float)"

assert output_info.shape == [1, 5, 8400]
assert output_info.type == "tensor(float)"


# ==========================================================
# FIND FINAL CONCAT NODE
# ==========================================================

output_name = graph.graph.output[0].name

producers = [
    node for node in graph.graph.node
    if output_name in node.output
]

assert len(producers) == 1

final_node = producers[0]

print("\n===== FINAL OUTPUT NODE =====")

print("Name:", final_node.name)
print("Type:", final_node.op_type)
print("Inputs:", list(final_node.input))

assert final_node.op_type == "Concat"
assert len(final_node.input) == 2
assert len(final_node.output) == 1

axis = next(
    (
        a.i for a in final_node.attribute
        if a.name == "axis"
    ),
    None
)

assert axis == 1

assert not any(
    output_name in node.input
    for node in graph.graph.node
)

boxes_tensor = final_node.input[0]
scores_tensor = final_node.input[1]

existing_names = {
    name
    for node in graph.graph.node
    for name in node.output
}

assert "boxes" not in existing_names
assert "scores" not in existing_names


# ==========================================================
# SPLIT BOXES AND SCORES
# ==========================================================

graph.graph.node.remove(final_node)

del graph.graph.output[:]

graph.graph.node.extend([

    helper.make_node(
        "Identity",
        inputs=[boxes_tensor],
        outputs=["boxes"],
        name="egg_boxes_output"
    ),

    helper.make_node(
        "Identity",
        inputs=[scores_tensor],
        outputs=["scores"],
        name="egg_scores_output"
    )
])

graph.graph.output.extend([

    helper.make_tensor_value_info(
        "boxes",
        TensorProto.FLOAT,
        [1, 4, 8400]
    ),

    helper.make_tensor_value_info(
        "scores",
        TensorProto.FLOAT,
        [1, 1, 8400]
    )
])

SPLIT = DEST / "egg_counting_v2_split.onnx"

onnx.checker.check_model(graph)

onnx.save(graph, str(SPLIT))

split_session = ort.InferenceSession(
    str(SPLIT),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

print("\n===== SPLIT ONNX =====")

for output in split_session.get_outputs():
    print(output.name, output.shape, output.type)


# ==========================================================
# RANDOM TENSOR NUMERICAL VALIDATION
# ==========================================================

rng = np.random.default_rng(42)

random_results = []

for index in range(3):

    x = rng.random(
        (1, 3, 640, 640),
        dtype=np.float32
    )

    standard_output = session.run(
        None,
        {input_info.name: x}
    )[0]

    boxes, scores = split_session.run(
        ["boxes", "scores"],
        {input_info.name: x}
    )

    assert boxes.shape == (1, 4, 8400)
    assert scores.shape == (1, 1, 8400)

    combined = np.concatenate(
        [boxes, scores],
        axis=1
    )

    np.testing.assert_allclose(
        standard_output,
        combined,
        rtol=1e-5,
        atol=1e-5
    )

    difference = float(
        np.max(
            np.abs(standard_output - combined)
        )
    )

    random_results.append(difference)

    print(
        f"Random test {index + 1}: "
        f"Max difference = {difference:.8f}"
    )


# ==========================================================
# REAL IMAGE NUMERICAL VALIDATION
# ==========================================================

pt = YOLO(str(SOURCE)).model.cpu().float().eval()

pt.fuse()

letterbox = LetterBox(
    new_shape=(IMG_SIZE, IMG_SIZE),
    auto=False,
    stride=32
)

sources = {

    "normal": BASE / (
        "dataset/Original/dataset2/dataset2/train/images"
    ),

    "marked": BASE / (
        "dataset/Marked_Training/images/train"
    )
}

results = []

print("\n===== REAL IMAGE VALIDATION =====")

for category, folder in sources.items():

    images = sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONS
    )

    if not images:
        raise RuntimeError(
            f"No validation images found: {folder}"
        )

    indices = np.linspace(
        0,
        len(images) - 1,
        min(6, len(images)),
        dtype=int
    )

    for index in indices:

        path = images[index]

        image = cv2.imread(str(path))

        assert image is not None, path

        image = letterbox(image=image)

        rgb = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        x = np.ascontiguousarray(
            rgb.transpose(2, 0, 1)[None],
            dtype=np.float32
        ) / 255.0

        with torch.inference_mode():

            y_pt = pt(torch.from_numpy(x))

            if isinstance(y_pt, (tuple, list)):
                y_pt = y_pt[0]

            y_pt = y_pt.cpu().numpy()

        y_onnx = session.run(
            None,
            {input_info.name: x}
        )[0]

        boxes, scores = split_session.run(
            ["boxes", "scores"],
            {input_info.name: x}
        )

        y_split = np.concatenate(
            [boxes, scores],
            axis=1
        )

        assert y_pt.shape == y_onnx.shape == y_split.shape

        np.testing.assert_allclose(
            y_onnx,
            y_split,
            rtol=1e-5,
            atol=1e-5
        )

        box_diff = float(
            np.max(
                np.abs(y_pt[:, :4] - y_onnx[:, :4])
            )
        )

        score_diff = float(
            np.max(
                np.abs(y_pt[:, 4:] - y_onnx[:, 4:])
            )
        )

        split_diff = float(
            np.max(np.abs(y_onnx - y_split))
        )

        # Proposed numerical parity tolerances.
        assert box_diff <= 0.1, (
            f"PyTorch/ONNX box mismatch: {path}"
        )

        assert score_diff <= 0.001, (
            f"PyTorch/ONNX score mismatch: {path}"
        )

        results.append({

            "category": category,

            "image": str(path),

            "box_max_difference": box_diff,

            "score_max_difference": score_diff,

            "split_max_difference": split_diff
        })

        print(
            f"{category:7} | "
            f"{path.name} | "
            f"Box diff: {box_diff:.8f} | "
            f"Score diff: {score_diff:.8f} | "
            f"Split diff: {split_diff:.8f}"
        )


# ==========================================================
# EXPORT REPORT
# ==========================================================

report = {

    "source_model": str(SOURCE),

    "source_sha256": source_sha,

    "standard_onnx": str(STANDARD),

    "split_onnx": str(SPLIT),

    "opset": OPSET,

    "input_shape": [1, 3, 640, 640],

    "boxes_shape": [1, 4, 8400],

    "scores_shape": [1, 1, 8400],

    "standard_size_mib": (
        STANDARD.stat().st_size / 1024**2
    ),

    "split_size_mib": (
        SPLIT.stat().st_size / 1024**2
    ),

    "split_sha256": hashlib.sha256(
        SPLIT.read_bytes()
    ).hexdigest(),

    "random_validation_max_difference": max(
        random_results
    ),

    "real_images_tested": len(results),

    "max_box_difference": max(
        r["box_max_difference"]
        for r in results
    ),

    "max_score_difference": max(
        r["score_max_difference"]
        for r in results
    ),

    "validation_results": results
}

(DEST / "export_report.json").write_text(
    json.dumps(report, indent=2)
)

benchmark_dir = CONVERSION / "benchmarks"

benchmark_dir.mkdir(
    parents=True,
    exist_ok=True
)

(
    benchmark_dir / "latest_onnx.txt"
).write_text(str(SPLIT) + "\n")

print("\n" + "=" * 75)

print(" EXPORT AND VALIDATION PASSED")

print("=" * 75)

print("Standard ONNX:", STANDARD)
print("Split ONNX:", SPLIT)
print("Real images tested:", len(results))

print(
    "Maximum box difference:",
    report["max_box_difference"]
)

print(
    "Maximum score difference:",
    report["max_score_difference"]
)

print("Original model modified: NO")
print("Report:", DEST / "export_report.json")
