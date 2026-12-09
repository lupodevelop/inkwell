#!/usr/bin/env bash
# Downloads a GGUF model into models/ using the Hugging Face CLI.
#
# Usage: scripts/download-model.sh [north-mini|olmoe]
set -euo pipefail

MODEL="${1:-north-mini}"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models"

case "$MODEL" in
  north-mini)
    REPO="unsloth/North-Mini-Code-1.0-GGUF"
    FILE="North-Mini-Code-1.0-UD-IQ2_XXS.gguf"
    SIZE="9.8 GB"
    ;;
  olmoe)
    REPO="allenai/OLMoE-1B-7B-0125-GGUF"
    FILE="OLMoE-1B-7B-0125-Q2_K.gguf"
    SIZE="2.6 GB"
    ;;
  *)
    echo "unknown model '$MODEL' (expected: north-mini, olmoe)" >&2
    exit 1
    ;;
esac

if ! command -v hf >/dev/null 2>&1; then
  echo "the Hugging Face CLI is required: pip install -U 'huggingface_hub[cli]'" >&2
  exit 1
fi

if [ -f "$DEST/$FILE" ]; then
  echo "$FILE is already in $DEST"
  exit 0
fi

echo "downloading $FILE ($SIZE) from $REPO into $DEST"
mkdir -p "$DEST"
hf download "$REPO" "$FILE" --local-dir "$DEST"
