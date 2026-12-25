#!/bin/bash
# Builds build/SILENT.app with Apple's command line tools (Xcode is not needed).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$ROOT/build/SILENT.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

xcrun swiftc -O -wmo -swift-version 5 -parse-as-library -module-name SILENT \
  -target arm64-apple-macos14.0 "$ROOT"/App/Sources/*.swift -o "$APP/Contents/MacOS/SILENT"

cp "$ROOT/App/Resources/Info.plist" "$APP/Contents/Info.plist"
cp "$ROOT"/App/Resources/*.{otf,ttf,icns} "$APP/Contents/Resources/"
rsync -a --exclude tests --exclude __pycache__ --exclude .pytest_cache --exclude .venv \
  "$ROOT/engine" "$APP/Contents/Resources/"
printf 'APPL????' > "$APP/Contents/PkgInfo"
codesign --force --sign - "$APP"
codesign --verify --strict "$APP"
echo "  Built $APP"
