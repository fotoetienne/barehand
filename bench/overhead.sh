#!/usr/bin/env bash
# Tier 1 runtime footprint: binary size, cold startup, container bootstrap, peak RSS over
# a 50-turn mock-server run. Optional competitors and Docker/Podman are skipped when absent.
#
#   bench/overhead.sh                     # uses $BAREHAND_BIN or target/release/barehand
#   BAREHAND_LINUX_BIN=path bench/overhead.sh   # static musl binary for the container step
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(dirname "$HERE")"
BIN="${BAREHAND_BIN:-$ROOT/target/release/barehand}"
RUNS="${STARTUP_RUNS:-20}"
TURNS="${RSS_TURNS:-50}"
IMAGE="${BOOTSTRAP_IMAGE:-alpine:3.20}"

skip() { echo "SKIP  $*"; }
if [[ ! -x "$BIN" ]]; then
  skip "no barehand binary at $BIN (cargo build --release, or set BAREHAND_BIN)"
  exit 0
fi
PY="$(command -v python3 || true)"
[[ -n "$PY" ]] || { skip "python3 missing (needed for timing helpers)"; exit 0; }

# Mean wall-clock ms of N cold runs of a command.
mean_ms() {
  "$PY" - "$RUNS" "$@" <<'PYEOF'
import subprocess, sys, time
n, cmd = int(sys.argv[1]), sys.argv[2:]
ts = []
for _ in range(n):
    t = time.perf_counter()
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ts.append((time.perf_counter() - t) * 1000)
print(f"{sum(ts)/len(ts):.1f}")
PYEOF
}

echo "== binary size"
if size=$(stat -c %s "$BIN" 2>/dev/null || stat -f %z "$BIN"); then
  echo "barehand: $size bytes ($((size / 1024)) KiB)"
fi
case "$(file -b "$BIN")" in
  *static*|*"statically linked"*) echo "linkage: static" ;;
  *) echo "linkage: not static ($(uname -s); the musl number comes from the Linux release build)" ;;
esac

echo "== cold startup (mean of $RUNS runs, ms)"
echo "barehand --version: $(mean_ms "$BIN" --version)"
echo "python3 -c pass:    $(mean_ms "$PY" -c pass)"
if command -v node >/dev/null; then
  echo "node -e 0:          $(mean_ms node -e 0)"
else skip "node not installed (Pi and Claude Code startup)"; fi
for other in freehand pi claude; do
  if command -v "$other" >/dev/null; then echo "$other --version: $(mean_ms "$other" --version)"
  else skip "$other not installed"; fi
done

echo "== container bootstrap ($IMAGE, no Python or Node preinstalled)"
CT="$(command -v docker || command -v podman || true)"
LINUX_BIN="${BAREHAND_LINUX_BIN:-}"
if [[ -z "$LINUX_BIN" && "$(uname -s)" == Linux ]]; then LINUX_BIN="$BIN"; fi
if [[ -z "$CT" ]] || ! "$CT" info >/dev/null 2>&1; then
  skip "no running Docker/Podman"
elif [[ -z "$LINUX_BIN" || ! -x "$LINUX_BIN" ]]; then
  skip "no Linux musl binary (set BAREHAND_LINUX_BIN)"
elif ! "$CT" image inspect "$IMAGE" >/dev/null 2>&1 && ! "$CT" pull -q "$IMAGE" >/dev/null 2>&1; then
  skip "cannot pull $IMAGE"
else
  t() { "$PY" -c 'import time;print(time.perf_counter())'; }
  s=$(t); "$CT" run --rm -v "$LINUX_BIN:/barehand:ro" "$IMAGE" /barehand --version >/dev/null 2>&1; rc=$?
  e=$(t); echo "barehand copy+run: $("$PY" -c "print(f'{($e-$s)*1000:.0f}')") ms (exit $rc)"
  s=$(t); "$CT" run --rm "$IMAGE" sh -c 'apk add --no-cache python3 >/dev/null 2>&1 && python3 --version' >/dev/null 2>&1; rc=$?
  e=$(t); echo "install python3 (apk, FreeHand-style): $("$PY" -c "print(f'{($e-$s)*1000:.0f}')") ms (exit $rc; needs network)"
fi

echo "== peak RSS over a $TURNS-turn mock-server run"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/barehand-overhead.XXXXXX")"
URLF="$TMP/url"
"$PY" "$HERE/mock_server.py" openai-responses "$TURNS" >"$URLF" &
MOCK=$!; disown "$MOCK"
trap 'kill $MOCK 2>/dev/null; rm -rf "$TMP"' EXIT
for _ in $(seq 50); do [[ -s "$URLF" ]] && break; sleep 0.1; done
mkdir -p "$TMP/session" "$TMP/work"
echo "50-turn bench" >"$TMP/session/task.md"
cat >"$TMP/session/config.json" <<JSON
{"provider":"openai-responses","api_base":"$(cat "$URLF")","stream":false,"model":"bench-model","workdir":"$TMP/work"}
JSON
if /usr/bin/time -l true >/dev/null 2>&1; then TIMEV=(/usr/bin/time -l); KIND=bsd
elif /usr/bin/time -v true >/dev/null 2>&1; then TIMEV=(/usr/bin/time -v); KIND=gnu
else TIMEV=(); KIND=none; fi
if [[ $KIND == none ]]; then
  skip "no /usr/bin/time with RSS support"
else
  BAREHAND_HOME="$TMP/home" OPENAI_API_KEY=bench "${TIMEV[@]}" "$BIN" --session "$TMP/session" \
    >"$TMP/out" 2>"$TMP/err"
  if [[ $KIND == bsd ]]; then
    rss=$(awk '/maximum resident set size/ {printf "%d", $1/1024}' "$TMP/err")
  else
    rss=$(awk -F: '/Maximum resident set size/ {gsub(/ /,"",$2); printf "%d", $2}' "$TMP/err")
  fi
  turns=$(grep -c . "$TMP/session/log/journal.jsonl" 2>/dev/null || echo 0)
  echo "barehand peak RSS: ${rss:-?} KiB (journal lines: $turns)"
fi
