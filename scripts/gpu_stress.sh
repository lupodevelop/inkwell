#!/usr/bin/env bash
# Heavier follow-up to gpu_isolation.sh: that script proved the crash is NOT
# a single-test/fresh-process problem (450/450 clean). This one goes after
# the two remaining hypotheses: (1) cumulative pressure from running many
# Metal tests back-to-back in ONE process, and (2) concurrent GPU command
# queues (default cargo test parallelism, not --test-threads=1).
#
# Usage:
#   scripts/gpu_stress.sh [ROUNDS]
#
#   ROUNDS   how many times to run the *entire* --ignored suite,
#            back-to-back, in fresh processes but with default test
#            parallelism (all 9 tests concurrent within a round).
#            Default 20.
#
# GPU events are captured with a single continuous `log stream` for the
# whole run (not repeated `log show` queries) to avoid the self-noise and
# window-overlap issues found earlier.

set -uo pipefail

ROUNDS="${1:-20}"
PKG="inkwell-backend-metal"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/scripts/gpu_stress_results/$(date +%Y%m%d-%H%M%S 2>/dev/null || echo run)"
mkdir -p "$OUT"
TESTLOG="$OUT/tests.log"
GPULOG="$OUT/gpu_stream.log"

echo "Building test binary once (release, no-run)..."
cargo test -p "$PKG" --release --no-run -- --ignored >/dev/null 2>"$OUT/build.log"
if [[ $? -ne 0 ]]; then
  echo "Build failed, see $OUT/build.log" >&2
  exit 1
fi

echo "Starting continuous GPU log stream -> $GPULOG"
/usr/bin/log stream --style compact \
  --predicate 'process != "log" AND (eventMessage CONTAINS[c] "IOGPU" OR eventMessage CONTAINS[c] "InnocentVictim")' \
  >"$GPULOG" 2>/dev/null &
STREAM_PID=$!
sleep 1  # let the stream attach before load starts

cleanup() {
  kill "$STREAM_PID" 2>/dev/null
}
trap cleanup EXIT

FAILS=0
for ((r=1; r<=ROUNDS; r++)); do
  echo "=== round $r/$ROUNDS: full --ignored suite, default parallelism ===" | tee -a "$TESTLOG"
  t0=$(date +%s 2>/dev/null || echo 0)
  if cargo test -p "$PKG" --release -- --ignored --nocapture >>"$TESTLOG" 2>&1; then
    result="pass"
  else
    result="FAIL"
    FAILS=$((FAILS + 1))
  fi
  t1=$(date +%s 2>/dev/null || echo 0)
  echo "round $r result=$result dur=$((t1 - t0))s"
done

sleep 2  # drain any trailing GPU log lines from the last round
kill "$STREAM_PID" 2>/dev/null
trap - EXIT

echo
echo "Done. $ROUNDS rounds, $FAILS test failures."
echo "Full test log: $TESTLOG"
echo "GPU stream log: $GPULOG"
echo
# drop `log stream`'s own preamble line ("Filtering the log data using...")
# which echoes the predicate text and would self-match "IOGPU"/"InnocentVictim"
REAL="$OUT/gpu_stream.real.log"
grep -v "^Filtering the log data using" "$GPULOG" > "$REAL" 2>/dev/null

echo "GPU crash-indicator lines (recover/reset/hang/innocentvictim/timeout/restart):"
n=$(grep -ciEw "recover(y|ed|ing)?|reset|hang|innocentvictim|timed?.?out|restart" "$REAL" 2>/dev/null)
echo "${n:-0}"
echo
echo "Matched lines with surrounding command-buffer labels (test#attempt), if any:"
grep -iEw "recover(y|ed|ing)?|reset|hang|innocentvictim|timed?.?out|restart" "$REAL" 2>/dev/null || echo "(none)"
