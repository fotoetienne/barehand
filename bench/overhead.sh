#!/usr/bin/env bash
# Tier 1 runtime footprint: binary size, startup time, container bootstrap time, and peak
# memory during a 50-turn run against a local mock server. Competitors and the container
# runtime are optional: what is missing is reported as skipped.
#
# Usage: bench/overhead.sh [path/to/barehand]
#
#   BAREHAND_BIN        binary to measure (default: target/release/barehand)
#   BAREHAND_MUSL_BIN   static Linux binary for the container test (default: the
#                       target/<arch>-unknown-linux-musl/release build)
#   BENCH_RUNS          timed runs per command (default: 20)
#   BENCH_TURNS         turns of the memory run (default: 50)
#   BENCH_IMAGE         container image without Python or Node (default: debian:bookworm-slim)
#   BENCH_BOOTSTRAP_PYTHON=1  also time installing python3 there, as FreeHand must (network)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(dirname "$HERE")
BIN="${1:-${BAREHAND_BIN:-$REPO/target/release/barehand}}"
RUNS="${BENCH_RUNS:-20}"
TURNS="${BENCH_TURNS:-50}"
IMAGE="${BENCH_IMAGE:-debian:bookworm-slim}"
export PYTHONDONTWRITEBYTECODE=1

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is needed to run the benchmarks" >&2
  exit 1
fi
if [ ! -x "$BIN" ]; then
  echo "barehand binary not found: $BIN" >&2
  echo "run \`cargo build --release\`, or set BAREHAND_BIN" >&2
  exit 1
fi

row() { printf '  %-28s %s\n' "$1" "$2"; }
size_of() { awk -v b="$(wc -c <"$1")" 'BEGIN { printf "%.1f MB", b / 1000000 }'; }
now_ms() { python3 -c 'import time; print(int(time.time() * 1000))'; }

musl_for() {
  case "$1" in
    x86_64 | amd64) echo "$REPO/target/x86_64-unknown-linux-musl/release/barehand" ;;
    aarch64 | arm64) echo "$REPO/target/aarch64-unknown-linux-musl/release/barehand" ;;
  esac
}

echo "Binary size"
row "$(basename "$BIN")" "$(size_of "$BIN")"
for arch in x86_64 aarch64; do
  musl=$(musl_for "$arch")
  if [ -f "$musl" ]; then
    row "static musl $arch" "$(size_of "$musl")"
  else
    row "static musl $arch" "skipped (not built)"
  fi
done

echo "Startup (--version)"
# Assigned first, because a failure inside an argument would not stop the script.
startup=$(python3 "$HERE/harness.py" startup --runs "$RUNS" "$BIN" -- --version)
row barehand "$startup"
for other in freehand pi claude; do
  if ! command -v "$other" >/dev/null 2>&1; then
    row "$other" "skipped (not installed)"
  elif time=$(python3 "$HERE/harness.py" startup --runs "$RUNS" "$other" -- --version 2>/dev/null); then
    row "$other" "$time"
  else
    row "$other" "skipped (\`$other --version\` failed)"
  fi
done

echo "Container bootstrap ($IMAGE)"
CONTAINER="barehand-bench-$$"
RUNTIME=""
# shellcheck disable=SC2329 # run by the trap below
cleanup() {
  # By name, so a container that was created but did not start is removed too.
  if [ -n "$RUNTIME" ]; then "$RUNTIME" rm -f "$CONTAINER" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT

# Reports a failed step and lets the other measurements run; the script then exits 1.
FAILED=0
failed() {
  row "$1" "FAILED ($2)"
  FAILED=1
}

container_bench() {
  local arch musl started version
  for candidate in docker podman; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" info >/dev/null 2>&1; then
      RUNTIME=$candidate
      break
    fi
  done
  if [ -z "$RUNTIME" ]; then
    row barehand "skipped (no running Docker or Podman)"
    return 0
  fi
  if ! "$RUNTIME" run -d --name "$CONTAINER" --entrypoint sleep "$IMAGE" 600 >/dev/null; then
    row barehand "skipped (cannot start $IMAGE)"
    return 0
  fi
  if ! arch=$("$RUNTIME" exec "$CONTAINER" uname -m); then
    failed barehand "cannot run commands in the container"
    return 0
  fi
  musl="${BAREHAND_MUSL_BIN:-$(musl_for "$arch")}"
  if [ ! -f "$musl" ]; then
    row barehand "skipped (no static $arch binary; set BAREHAND_MUSL_BIN)"
    return 0
  fi
  if "$RUNTIME" exec "$CONTAINER" sh -c 'command -v python3 || command -v node' >/dev/null 2>&1; then
    failed barehand "$IMAGE already has Python or Node; choose a minimal BENCH_IMAGE"
    return 0
  fi
  started=$(now_ms)
  if ! "$RUNTIME" cp "$musl" "$CONTAINER:/barehand" >/dev/null; then
    failed barehand "cannot copy $musl into the container"
    return 0
  fi
  if ! version=$("$RUNTIME" exec "$CONTAINER" /barehand --version); then
    failed barehand "$musl does not run in the $arch container"
    return 0
  fi
  row barehand "$(($(now_ms) - started)) ms (copy the binary and run $version)"
  if [ "${BENCH_BOOTSTRAP_PYTHON:-0}" != 1 ]; then
    row "python3 install" "skipped (set BENCH_BOOTSTRAP_PYTHON=1; needs network)"
    return 0
  fi
  started=$(now_ms)
  if "$RUNTIME" exec "$CONTAINER" sh -c \
    'if command -v apk; then apk add --no-cache python3; else apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends python3; fi && python3 --version' \
    >/dev/null 2>&1; then
    row "python3 install" "$(($(now_ms) - started)) ms"
  else
    row "python3 install" "skipped (install failed)"
  fi
}
container_bench

echo "Peak memory (mock server)"
rss=$(python3 "$HERE/harness.py" rss --bin "$BIN" --turns "$TURNS")
row barehand "$rss"
exit "$FAILED"
