#!/bin/bash
# Build the macOS correctness check from the app's engine sources and the xcframework's macOS slice.
set -euo pipefail
cd "$(dirname "$0")/.."
FW=Frameworks/llama.xcframework/macos-arm64_x86_64
mkdir -p build
xcrun -sdk macosx swiftc -O -target arm64-apple-macos14.0 \
    -F "$FW" -framework llama -Xlinker -rpath -Xlinker "$PWD/$FW" \
    ScamBridgeBench/Engine/*.swift mac_check/main.swift -o build/mac_check
echo "built build/mac_check"
