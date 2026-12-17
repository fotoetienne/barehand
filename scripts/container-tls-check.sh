#!/usr/bin/env bash
# Runs the static musl barehand binary in a container with no CA bundle and
# asserts the HTTPS request succeeds via the webpki-roots fallback.
# Usage: scripts/container-tls-check.sh [path/to/barehand]
set -euo pipefail

BIN="${1:-target/x86_64-unknown-linux-musl/release/barehand}"
URL="${TLS_CHECK_URL:-https://example.com/}"
IMAGE="${TLS_CHECK_IMAGE:-scratch}"

if [ ! -x "$BIN" ]; then
  echo "binary not found or not executable (chmod +x?): $BIN" >&2
  exit 1
fi

DIR=$(mktemp -d)
trap 'rm -rf "$DIR"' EXIT
cp "$BIN" "$DIR/barehand"

# Build a one-layer image containing only the binary (no CA certificates).
cat > "$DIR/Dockerfile" <<DOCKER
FROM $IMAGE
COPY barehand /barehand
ENTRYPOINT ["/barehand"]
DOCKER
TAG="barehand-tls-check:$$"
docker build -q -t "$TAG" "$DIR" >/dev/null
trap 'docker rmi -f "$TAG" >/dev/null 2>&1 || true; rm -rf "$DIR"' EXIT

set +e
OUT=$(timeout 120 docker run --rm "$TAG" __tls-check "$URL" 2>&1)
RC=$?
set -e
echo "$OUT"

if [ "$RC" -ne 0 ]; then
  echo "FAIL: tls-check exited $RC" >&2
  exit 1
fi
if ! grep -Eq '^roots=webpki-roots( |$)' <<<"$OUT"; then
  echo "FAIL: expected webpki-roots fallback" >&2
  exit 1
fi
if ! grep -Eq '^status=[0-9]{3}$' <<<"$OUT"; then
  echo "FAIL: no HTTP status in output" >&2
  exit 1
fi
echo "OK: request succeeded via webpki-roots in a container without CA certificates"
