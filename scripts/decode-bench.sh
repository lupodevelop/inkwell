#!/usr/bin/env bash
# Runs the North-Mini decode benchmark (`--example benchmark`) for three
# rounds behind bench-guard and writes each round's output, plus peak RSS,
# to a dated file under target/bench. Round 1 runs cold: keep it in the
# file but leave it out of any average.
#
# Usage: scripts/decode-bench.sh <label>
set -euo pipefail
cd "$(dirname "$0")/.."

label="${1:?usage: scripts/decode-bench.sh <label>}"
mkdir -p target/bench
out="target/bench/$(date +%F)-${label}.txt"

echo "decode-bench: 3 rounds -> $out" | tee "$out"

for round in 1 2 3; do
    echo "" | tee -a "$out"
    echo "=== round $round ($(date '+%Y-%m-%d %H:%M:%S')) ===" | tee -a "$out"
    # /usr/bin/time -l prints "maximum resident set size" (bytes) on macOS;
    # capture its stderr alongside the benchmark's stdout in the same file.
    scripts/bench-guard.sh /usr/bin/time -l \
        cargo run -p inkwell-model-northmini --release --example benchmark \
        2>&1 | tee -a "$out"
done

echo "" | tee -a "$out"
echo "decode-bench: done, see $out" | tee -a "$out"
