#!/usr/bin/env bash
# Refuses to launch a benchmark while the machine is already swapping.
# Death (b) of 2026-08-21: 2.2 GB swap used, ~68 MB free pages, graphics
# process killed. Usage: scripts/bench-guard.sh <command...>
set -euo pipefail
# "Pages free" alone wildly undercounts: macOS parks reclaimable memory as
# inactive/speculative/purgeable (Activity Monitor counts it as available).
free_mb=$(vm_stat | awk '/Pages (free|inactive|speculative|purgeable)/ {gsub(/\./,""); s+=$NF} END {print int(s*16384/1048576)}')
swap_used_mb=$(sysctl -n vm.swapusage | awk '{gsub(/M/,""); print int($6)}')
# High swap alone is often stale (macOS never proactively frees it); it
# only signals danger when free pages are ALSO low — death (b) had both.
if (( free_mb < 512 )) || { (( swap_used_mb > 1500 )) && (( free_mb < 1024 )); }; then
    echo "bench-guard: refusing — free ${free_mb}MB, swap used ${swap_used_mb}MB." >&2
    echo "bench-guard: close apps or wait; rerun when pressure drops." >&2
    exit 1
fi
exec "$@"
