#!/bin/bash
# Check model/quantized against the SHA-256 checksums in model_manifest.json.
# Catches Git LFS pointers, incomplete downloads and a graph paired with the
# wrong weights before any of them end up in a build.
set -euo pipefail

cd "$(dirname "$0")/../.."

MODEL_DIR="model/quantized"

if command -v sha256sum >/dev/null 2>&1; then
    SHA256=(sha256sum)
else
    SHA256=(shasum -a 256)
fi

# model_signing.py writes "path" followed by "sha256" for every file. It also
# lists the previous manifest when it overwrites one, so skip that entry.
CHECKSUMS=$(awk -F'"' '
    $2 == "path" { path = $4 }
    $2 == "sha256" && path != "" {
        if (path != "model_manifest.json") print $4 "  " path
        path = ""
    }' "$MODEL_DIR/model_manifest.json")

if [ -z "$CHECKSUMS" ]; then
    echo "❌ No file checksums found in $MODEL_DIR/model_manifest.json"
    exit 1
fi

FAILED=0
while read -r expected path; do
    actual=$("${SHA256[@]}" "$MODEL_DIR/$path" | cut -d' ' -f1) || true
    if [ "$actual" = "$expected" ]; then
        echo "$path: OK"
    else
        echo "$path: FAILED"
        FAILED=1
    fi
done <<< "$CHECKSUMS"

if [ "$FAILED" -ne 0 ]; then
    echo "❌ $MODEL_DIR does not match model_manifest.json"
    echo "   To get the committed model, run: git lfs pull"
    echo "   If you replaced the model on purpose, update the manifest with:"
    echo "   python model/src/model_signing.py $MODEL_DIR"
    exit 1
fi

echo "✅ $MODEL_DIR matches model_manifest.json"
