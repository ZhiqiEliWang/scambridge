#!/bin/bash
# Download the prebuilt llama.cpp xcframework this app was built and measured with (not committed; ~64 MB zip).
#   ./fetch_llama.sh            -> Frameworks/llama.xcframework
set -euo pipefail
TAG="b12189"   # ggml-org/llama.cpp release, commit 80d2c0c2c56e4a1bbf74be98f64b99927bf230bc (2026-11-07)
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl -fL -o "$tmp/llama.zip" "https://github.com/ggml-org/llama.cpp/releases/download/${TAG}/llama-${TAG}-xcframework.zip"
unzip -q "$tmp/llama.zip" -d "$tmp/unz"
rm -rf Frameworks/llama.xcframework
mkdir -p Frameworks
mv "$tmp/unz/build-apple/llama.xcframework" Frameworks/
echo "Frameworks/llama.xcframework <- llama.cpp ${TAG}"
