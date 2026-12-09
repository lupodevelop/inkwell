#!/usr/bin/env bash
# Downloads the Inkling-Small UD-IQ1_S shards into models/, resumable, and
# verifies each against the sha256 HuggingFace records for it. Plain curl,
# so no Python dependency is needed. Re-running skips shards that already
# verify.
set -uo pipefail
cd "$(dirname "$0")/.."
DIR=models/UD-IQ1_S
BASE=https://huggingface.co/unsloth/Inkling-Small-GGUF/resolve/main/UD-IQ1_S
mkdir -p "$DIR"

# file                                        expected sha256
FILES=(
"Inkling-Small-UD-IQ1_S-00001-of-00003.gguf  eb600cf15a361c70fcb31adc14b4bb5d8ebe3056acff252f1aa210e49fe8ad98"
"Inkling-Small-UD-IQ1_S-00002-of-00003.gguf  3577440036e65e2209f735cf50d5bcfbb872365ae15f3b86139c296f0a6c42f3"
"Inkling-Small-UD-IQ1_S-00003-of-00003.gguf  da1f2395aea71a475623231d42801f3d997d1186e9c728c73ec307ae283d4d6b"
)

for entry in "${FILES[@]}"; do
    read -r name want <<<"$entry"
    out="$DIR/$name"
    if [ -f "$out.verified" ]; then
        echo "[$(date +%H:%M:%S)] $name already verified, skipping"
        continue
    fi
    echo "[$(date +%H:%M:%S)] fetching $name"
    # -C - resumes a partial file; retries survive a dropped connection.
    curl -fL -C - --retry 10 --retry-delay 15 --retry-all-errors \
        -o "$out" "$BASE/$name" || { echo "curl failed on $name"; exit 1; }
    echo "[$(date +%H:%M:%S)] hashing $name"
    got=$(shasum -a 256 "$out" | awk '{print $1}')
    if [ "$got" != "$want" ]; then
        echo "SHA MISMATCH $name: got $got want $want" >&2
        exit 1
    fi
    touch "$out.verified"
    echo "[$(date +%H:%M:%S)] $name OK"
done
echo "[$(date +%H:%M:%S)] all shards present and verified"
du -sh "$DIR"
