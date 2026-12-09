#!/usr/bin/env bash
# Runs the Metal --ignored suites serialized. Concurrent GPU and memory load
# from parallel tests can reset the GPU: never parallelize.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo test -p inkwell-backend-metal -- --ignored --test-threads=1 "$@"
cargo test -p inkwell-model-northmini -- --ignored --test-threads=1 "$@"
