#!/usr/bin/env bash

set -eo pipefail

# ==========================================================
# CONFIGURATION
# ==========================================================

BASE="/home/plcadmin/Count"

CONVERSION="$BASE/conversion"

export QAIRT_VERSION="2.42.0.251225"

export QNN_SDK_ROOT="$HOME/qairt_sdk/qairt/$QAIRT_VERSION"

export QAIRT_SDK_ROOT="$QNN_SDK_ROOT"

QNN_ENV="$HOME/qairt_sdk/qnn_env"

QNN_PY="$QNN_ENV/bin/python"

CONVERTER="$QNN_SDK_ROOT/bin/x86_64-linux-clang/qnn-onnx-converter"

# ==========================================================
# CONFIGURE SDK ENVIRONMENT
# ==========================================================

source "$HOME/miniforge3/etc/profile.d/conda.sh"

conda activate "$QNN_ENV"

cd "$QNN_SDK_ROOT"

source bin/envsetup.sh

export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:$QNN_ENV/lib"

export PYTHONPATH="$QNN_SDK_ROOT/lib/python:${PYTHONPATH:-}"

cd "$BASE"

# ==========================================================
# VERIFY INPUTS
# ==========================================================

ONNX=$(cat "$CONVERSION/benchmarks/latest_onnx.txt")

CALIB=$(cat "$CONVERSION/benchmarks/latest_calibration.txt")

test -f "$ONNX"
test -f "$CALIB"
test -f "$CONVERTER"
test -x "$QNN_PY"

CALIB_COUNT=$(wc -l < "$CALIB")

if [ "$CALIB_COUNT" -ne 128 ]; then
    echo "ERROR: Expected 128 calibration inputs."
    exit 1
fi

while IFS= read -r RAW; do

    if [ ! -f "$RAW" ]; then
        echo "Missing calibration file: $RAW"
        exit 1
    fi

    if [ "$(stat -c%s "$RAW")" -ne 4915200 ]; then
        echo "Invalid calibration file size: $RAW"
        exit 1
    fi

done < "$CALIB"

# ==========================================================
# CREATE CONVERSION RUN
# ==========================================================

STAMP=$(date +%Y%m%d_%H%M%S_%N)

RUN="$CONVERSION/qnn/$STAMP"

mkdir -p "$RUN"

echo "======================================================"
echo " YOLO11N V2 - QUALCOMM QNN CONVERSION"
echo "======================================================"

echo "SDK: $QAIRT_VERSION"
echo "Python: $QNN_PY"

"$QNN_PY" --version

echo "ONNX: $ONNX"
echo "Calibration: $CALIB"
echo "Calibration images: $CALIB_COUNT"
echo "Output: $RUN"

# ==========================================================
# CHECK CONVERTER ARGUMENTS
# ==========================================================

"$QNN_PY" "$CONVERTER" --help > "$RUN/converter_help.txt"

for OPTION in \
    --input_network \
    --input_layout \
    --input_list \
    --act_bitwidth \
    --weights_bitwidth \
    --bias_bitwidth \
    --no_simplification \
    --output_path; do

    if ! grep -q -- "$OPTION" "$RUN/converter_help.txt"; then
        echo "Required converter argument unavailable: $OPTION"
        exit 1
    fi

done

DIM_ARGS=()

if grep -q -- "--input_dim" "$RUN/converter_help.txt"; then

    DIM_ARGS=(--input_dim images 1,3,640,640)

fi

# ==========================================================
# CONVERT W8A8 AND W8A16
# ==========================================================

for ACT in 8 16; do

    VARIANT="w8a${ACT}"

    NAME="egg_counting_v2_${VARIANT}"

    OUT="$RUN/$VARIANT"

    mkdir -p "$OUT/model"

    echo ""
    echo "======================================================"
    echo " CONVERTING $VARIANT"
    echo "======================================================"

    echo "Weights: 8 bit"
    echo "Activations: $ACT bit"
    echo "Bias: 32 bit"

    "$QNN_PY" "$CONVERTER" \
        --input_network "$ONNX" \
        "${DIM_ARGS[@]}" \
        --input_layout images NCHW \
        --input_list "$CALIB" \
        --act_bitwidth "$ACT" \
        --weights_bitwidth 8 \
        --bias_bitwidth 32 \
        --no_simplification \
        --output_path "$OUT/model/$NAME.cpp" \
        2>&1 | tee "$OUT/conversion.log"

    test -s "$OUT/model/$NAME.cpp"

    test -s "$OUT/model/$NAME.bin"

    echo ""
    echo "Conversion successful: $VARIANT"

    ls -lh "$OUT/model"

done

# ==========================================================
# SAVE CHECKSUMS AND CONVERSION REPORT
# ==========================================================

(
    cd "$RUN"

    find w8a8/model w8a16/model \
        -type f -print0 \
        | sort -z \
        | xargs -0 sha256sum > SHA256SUMS

    sha256sum -c SHA256SUMS
)

echo "$RUN" > "$CONVERSION/benchmarks/latest_qnn.txt"

echo ""
echo "======================================================"
echo " QNN CONVERSION COMPLETED"
echo "======================================================"

echo "Successful variants: 2/2"

echo "Output directory:"
echo "$RUN"

du -sh "$RUN"

echo "Original model modified: NO"
echo "ONNX model modified: NO"

