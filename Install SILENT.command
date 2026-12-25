#!/bin/bash
# One-step installer. Safe to run again: it resumes downloads and rebuilds the app.
ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG="$ROOT/install-log.txt"
exec > >(tee "$LOG") 2>&1
SUPPORT="$HOME/Library/Application Support/SILENT"
step() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$1"; }
stop() { printf '\nINSTALL STOPPED: %s\n' "$1"; printf 'The full log is %s\n' "$LOG"; sleep 1; exit 1; }

echo "SILENT installer"
[ "$(uname -s)" = Darwin ] || stop "This installer is for macOS."
[ "$(uname -m)" = arm64 ] || stop "SILENT needs a Mac with Apple Silicon."
MAJOR=$(sw_vers -productVersion | cut -d. -f1)
[ "$MAJOR" -ge 14 ] || stop "SILENT needs macOS 14 or later."
echo "  macOS $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string), $(( $(sysctl -n hw.memsize) / 1073741824 )) GB memory"
mkdir -p "$SUPPORT"
FREE=$(df -g "$SUPPORT" | awk 'NR==2 {print $4}')
[ "$FREE" -ge 5 ] || stop "SILENT needs about 5 GB of free disk space. You have $FREE GB."

step "1 of 6  Checking Apple's command line tools"
if ! xcrun --find swiftc >/dev/null 2>&1; then
  xcode-select --install 2>/dev/null
  stop "Click Install in the window that just opened, wait for it to finish, then run this again."
fi
xcrun swiftc --version 2>&1 | head -1 | sed 's/^/  /'

step "2 of 6  Getting the Python installer (uv)"
UV="$(command -v uv || true)"
[ -n "$UV" ] || for p in "$SUPPORT/bin/uv" "$HOME/.local/bin/uv" /opt/homebrew/bin/uv; do [ -x "$p" ] && UV="$p" && break; done
if [ -z "$UV" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="$SUPPORT/bin" sh || stop "Could not download uv. Check your internet connection."
  UV="$SUPPORT/bin/uv"
fi
echo "  $("$UV" --version)"

step "3 of 6  Installing the AI libraries (about 1 GB, a few minutes)"
cd "$ROOT/engine" || stop "The engine folder is missing."
UV_PROJECT_ENVIRONMENT="$SUPPORT/venv" UV_PYTHON_PREFERENCE=only-managed \
  "$UV" sync --frozen --no-dev --python 3.12 || stop "The AI libraries could not be installed."
PY="$SUPPORT/venv/bin/python3"
export PYTHONDONTWRITEBYTECODE=1

step "4 of 6  Downloading the lip-reading model (1.2 GB)"
"$PY" fetch_models.py --dest "$SUPPORT/models" || stop "The model could not be downloaded. Run this again to resume."

step "5 of 6  Building the app"
xattr -dr com.apple.quarantine "$ROOT/App" "$ROOT/engine" "$ROOT/scripts" 2>/dev/null
bash "$ROOT/scripts/build_app.sh" || stop "The app did not compile."
mkdir -p "$HOME/Applications"
osascript -e 'tell application id "com.silent.app" to quit' >/dev/null 2>&1
rm -rf "$HOME/Applications/SILENT.app"
ditto "$ROOT/build/SILENT.app" "$HOME/Applications/SILENT.app"

step "6 of 6  Testing on this Mac"
"$PY" selftest.py --models "$SUPPORT/models" 2>/dev/null || {
  "$PY" selftest.py --models "$SUPPORT/models"
  stop "The self-test did not pass."
}

step "INSTALL COMPLETE. SILENT is in the Applications folder inside your home folder."
open "$HOME/Applications/SILENT.app"
sleep 1
