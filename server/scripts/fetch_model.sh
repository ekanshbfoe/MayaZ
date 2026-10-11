#!/bin/sh
# Download the served ONNX model at build time and verify it against the pinned sha256 (a mismatch fails the build).
# MAYAZ_MODEL_URL: direct download URL, e.g. the GitHub release asset API URL
#   https://api.github.com/repos/ekanshbfoe/MayaZ/releases/assets/631504829  (v1-onnx, mayaz_fp32.onnx)
set -eu
dest="$1"
want="$(cat "$dest/MODEL_SHA256")"
: "${MAYAZ_MODEL_URL:?set MAYAZ_MODEL_URL}"
tok="${MAYAZ_MODEL_TOKEN:-}"
[ -f /run/secrets/MAYAZ_MODEL_TOKEN ] && tok="$(cat /run/secrets/MAYAZ_MODEL_TOKEN)"
if [ -n "$tok" ]; then
  curl -fL --retry 3 -H "Authorization: Bearer $tok" -H "Accept: application/octet-stream" \
    -o "$dest/model.onnx" "$MAYAZ_MODEL_URL"
else
  curl -fL --retry 3 -o "$dest/model.onnx" "$MAYAZ_MODEL_URL"
fi
got="$(sha256sum "$dest/model.onnx" | cut -d' ' -f1)"
[ "$got" = "$want" ] || { echo "sha256 mismatch: got $got want $want" >&2; exit 1; }
echo "model ok $got"
