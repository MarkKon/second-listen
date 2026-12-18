#!/bin/bash
# Builds "build/Second Listen.app" (release, ad-hoc signed). No Xcode needed.
set -euo pipefail
cd "$(dirname "$0")"
swift build -c release
BIN="$(swift build -c release --show-bin-path)/SecondListen"
APP="build/Second Listen.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/SecondListen"
cp Resources/Info.plist "$APP/Contents/Info.plist"
codesign --force --deep -s - "$APP"
echo "Built $(pwd)/$APP"
