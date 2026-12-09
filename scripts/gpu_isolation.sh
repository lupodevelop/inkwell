#!/usr/bin/env bash
# Statistical isolation harness for the kIOGPUCommandBufferCallbackErrorInnocentVictim
# GPU-recovery events seen during `--ignored` Metal tests.
#
# Runs each test in its OWN process (cargo test --exact), N times, and greps
# the system log for GPU/IOGPU events in the window around that single run.
# A fresh process per attempt is the point: it lets us tell a single-kernel
# bug apart from cumulative GPU/driver pressure across repeated dispatches.
#
# Usage:
#   scripts/gpu_isolation.sh [N] [category...]
#
#   N          number of repetitions per test (default 30)
#   category   one or more of: baseline gemm icb quant real   (default: all)
#
# Output: scripts/gpu_isolation_results/<timestamp>/summary.csv
#         one row per attempt: category,test,attempt,result,gpu_events,duration_s
#         plus raw log excerpt per attempt with a GPU event, for inspection.

set -uo pipefail

N="${1:-30}"
shift || true
CATS=("$@")
[[ ${#CATS[@]} -eq 0 ]] && CATS=(baseline gemm icb quant real)

PKG="inkwell-backend-metal"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/scripts/gpu_isolation_results/$(date +%Y%m%d-%H%M%S 2>/dev/null || echo run)"
mkdir -p "$OUT/logs"
SUMMARY="$OUT/summary.csv"
echo "category,test,attempt,result,gpu_events,duration_s" > "$SUMMARY"

# category -> test names (space-separated)
baseline_tests="matvec_matches_cpu_across_n_boundaries"
gemm_tests="matmul_matches_per_row_matvec matmul_tiled_f16_matches_cpu_naive"
icb_tests="matmul_batch_matches_separate_matmul_calls matvec_multi_matches_separate_matvec_calls"
quant_tests="fused_q2k_matvec_matches_cpu_dequant_path fused_q3k_matvec_matches_cpu_dequant_path fused_q6k_matvec_matches_cpu_dequant_path"
real_tests="metal_matvec_matches_cpu_backend_on_real_router_weights"

echo "Building test binary once (release, no-run)..."
cargo test -p "$PKG" --release --no-run -- --ignored >/dev/null 2>"$OUT/build.log"
if [[ $? -ne 0 ]]; then
  echo "Build failed, see $OUT/build.log" >&2
  exit 1
fi

run_one() {
  local cat="$1" test="$2" attempt="$3"
  local t0 t1 dur result gpu_events
  local logfile="$OUT/logs/${cat}__${test}__${attempt}.log"

  t0=$(date +%s 2>/dev/null || echo 0)
  if cargo test -p "$PKG" --release -- --ignored --exact "$test" --test-threads=1 --nocapture \
      >"$logfile" 2>&1; then
    result="pass"
  else
    result="FAIL"
  fi
  t1=$(date +%s 2>/dev/null || echo 0)
  dur=$((t1 - t0))

  # Query GPU/IOGPU log events in a window covering just this attempt.
  local mins=$(( (dur / 60) + 2 ))
  local gpu_log="$OUT/logs/${cat}__${test}__${attempt}.gpu.log"
  # Narrow predicate: IOGPU subsystem only (plain "GPU" matches unrelated
  # WindowServer/compositor chatter constantly). Word-boundary grep on
  # actual crash tokens next, so e.g. "CaptureSet" can't match "reset".
  # process != "log": otherwise `log show` logs its own invocation (which
  # contains this very predicate string) and matches itself next time round.
  /usr/bin/log show --last "${mins}m" --style compact \
    --predicate 'process != "log" AND (eventMessage CONTAINS[c] "IOGPU" OR eventMessage CONTAINS[c] "InnocentVictim")' \
    >"$gpu_log" 2>/dev/null
  # grep -c always prints a count (0 on no match) but exits 1 in that case;
  # do not `|| echo 0` here, that would append a second "0" line.
  gpu_events=$(grep -ciEw "recover(y|ed|ing)?|reset|hang|innocentvictim|timed?.?out|restart" "$gpu_log" 2>/dev/null)
  gpu_events="${gpu_events:-0}"

  echo "$cat,$test,$attempt,$result,$gpu_events,$dur" >> "$SUMMARY"
  if [[ "$gpu_events" -gt 0 || "$result" == "FAIL" ]]; then
    echo "  [!] $cat/$test attempt=$attempt result=$result gpu_events=$gpu_events dur=${dur}s -> $logfile"
  else
    echo "  [.] $cat/$test attempt=$attempt result=$result dur=${dur}s"
  fi
}

for cat in "${CATS[@]}"; do
  varname="${cat}_tests"
  tests="${!varname:-}"
  if [[ -z "$tests" ]]; then
    echo "Unknown category: $cat (known: baseline gemm icb quant real)" >&2
    continue
  fi
  for test in $tests; do
    echo "=== $cat / $test  ($N runs) ==="
    for ((i=1; i<=N; i++)); do
      run_one "$cat" "$test" "$i"
    done
  done
done

echo
echo "Done. Summary: $SUMMARY"
echo
echo "Quick tally (gpu_events>0 count per test):"
awk -F, 'NR>1 && $5+0>0 {c[$1","$2]++} END {for (k in c) print c[k], k}' "$SUMMARY" | sort -rn
