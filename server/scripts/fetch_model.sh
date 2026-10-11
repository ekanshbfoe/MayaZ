#!/bin/sh
# Download the INT8 model at build time and verify it against the pinned sha256 (a mismatch fails the build).
# MAYAZ_MODEL_URL: direct download URL. Optional token: build secret MAYAZ_MODEL_TOKEN (sent as a Bearer header).
set -eu
dest="$1"
want="$(cat "$dest/MODEL_SHA256")"
: "${MAYAZ_MODEL_URL:?set MAYAZ_MODEL_URL}"
tok=""
[ -f /run/secrets/MAYAZ_MODEL_TOKEN ] && tok="$(cat /run/secrets/MAYAZ_MODEL_TOKEN)"
if [ -n "$tok" ]; then
  curl -fL --retry 3 -H "Authorization: Bearer $tok" -H "Accept: application/octet-stream" \
    -o "$dest/mayaz_int8.onnx" "$MAYAZ_MODEL_URL"
else
  curl -fL --retry 3 -o "$dest/mayaz_int8.onnx" "$MAYAZ_MODEL_URL"
fi
got="$(sha256sum "$dest/mayaz_int8.onnx" | cut -d' ' -f1)"
[ "$got" = "$want" ] || { echo "sha256 mismatch: got $got want $want" >&2; exit 1; }
echo "model ok $got"
