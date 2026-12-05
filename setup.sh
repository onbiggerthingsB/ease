#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# EASE affect-analysis — environment setup for macOS / Linux.
# Rebuilds the THREE isolated venvs (.venv, .venv-face, .venv-outcomes) from the
# pinned lockfiles. The venvs are NOT copied between machines — they are rebuilt
# here, so the install is reproducible on whatever computer the trial runs on.
#
# Requires: internet access. Uses `uv` (>= 0.13.4 — older versions are blocked, see
# UV_MIN below), which installs a user-local Python 3.11 (no admin needed for the
# Python side). The only system dependency is ffmpeg. Unsupported platforms (Intel
# Mac, macOS < 14) are rejected up front, before anything is downloaded.
#
# Usage:   bash setup.sh
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf "\n\033[1;36m== %s ==\033[0m\n" "$1"; }
warn() { printf "\033[1;33mWARNING: %s\033[0m\n" "$1"; }

# uv >= 0.13.4 is REQUIRED — GHSA-hq85-5cpj-mr62 (critical, 2026-10-20): older uv ships a
# bundled CA store that still trusts an emSign root whose intermediate-CA keys are
# compromised, so a network attacker could impersonate PyPI / python.org while uv downloads
# the stack. Keep in sync with $UvMin in setup.ps1 (test_install_hardening.py checks).
UV_MIN="0.13.4"
# Oldest macOS with a wheel for every pin: torch 2.12.0 + torchvision 0.27.0 (face venv) ship only
# macosx_14_0_arm64 wheels (the main venv no longer pins av / torch). Keep in sync with verify_install.py.
MACOS_MIN="14.0"

# version_ge A B → success if dotted version A >= B, compared NUMERICALLY per field
# (0.13.10 > 0.13.4, 0.9.30 < 0.13.4 — a plain string compare gets both wrong).
version_ge() {
  local IFS=.
  local -a a=($1) b=($2)
  local i x y
  for i in 0 1 2; do
    x="${a[i]:-0}"; y="${b[i]:-0}"
    x="${x//[!0-9]/}"; y="${y//[!0-9]/}"
    x=$((10#${x:-0})); y=$((10#${y:-0}))
    if [ "$x" -gt "$y" ]; then return 0; fi
    if [ "$x" -lt "$y" ]; then return 1; fi
  done
  return 0
}

# `uv --version` text on stdin → "0.13.6"  (from "uv 0.13.6 (329bf9448 2026-10-26 aarch64-apple-darwin)")
parse_uv_version() { awk 'NR==1 {print $2}' | sed 's/[+-].*//'; }
uv_version() { uv --version 2>/dev/null | parse_uv_version || true; }   # "" if uv is absent/broken

# uv_upgrade_hint <path-to-uv> → the exact upgrade command when a PACKAGE MANAGER installed
# that uv (those builds can't `uv self update`); "" for the standalone installer / unknown.
uv_upgrade_hint() {
  local p="$1" real dir
  real="$(readlink "$p" 2>/dev/null || true)"
  dir="$(dirname "$p")"
  case "$p:$real" in
    *Cellar/uv/*|*/homebrew/*|*/linuxbrew/*) echo "brew upgrade uv"; return 0 ;;
    */pipx/*)                                 echo "pipx upgrade uv"; return 0 ;;
  esac
  if ls "$dir"/../conda-meta/uv-[0-9]*.json >/dev/null 2>&1; then
    echo "conda update -p \"$(cd "$dir/.." && pwd)\" uv"; return 0
  fi
  # OS-managed dirs hold the system python too, but a uv there came from the distro's package
  # manager, not pip — fall through to the generic advice rather than suggest a wrong command
  case "$dir" in /usr/bin|/bin) echo ""; return 0 ;; esac
  if [ -x "$dir/python" ];  then echo "\"$dir/python\" -m pip install --upgrade \"uv>=$UV_MIN\"";  return 0; fi
  if [ -x "$dir/python3" ]; then echo "\"$dir/python3\" -m pip install --upgrade \"uv>=$UV_MIN\""; return 0; fi
  echo ""
}

# Test hook: `EASE_SETUP_LIB_ONLY=1 source setup.sh` defines the helpers above and stops here,
# so test_install_hardening.py can exercise them without installing anything.
if [ "${EASE_SETUP_LIB_ONLY:-}" = "1" ]; then return 0 2>/dev/null || exit 0; fi

# Hard stop on Intel Mac: the pinned torch ships NO macOS-x86_64 wheel, so the build
# cannot succeed there. Fail fast with a clear reason instead of a cryptic pip error.
case "$(uname -s)-$(uname -m)" in
  Darwin-x86_64|Darwin-i386)
    warn "Intel Mac (x86_64) detected — the pinned torch has no macOS-x86_64 wheel, so this build WILL fail."
    warn "Run the trial on an Apple-Silicon Mac, Windows, or Linux instead. See MIGRATION.md §2."
    exit 1 ;;
esac

# Hard stop on macOS < 14: the face venv's torch 2.12.0 / torchvision 0.27.0 have no wheel for it,
# so the 2 GB download would end in "no matching distribution". Fail before downloading.
if [ "$(uname -s)" = "Darwin" ]; then
  MACOS_VER="$(sw_vers -productVersion 2>/dev/null || true)"
  if [ -n "$MACOS_VER" ] && ! version_ge "$MACOS_VER" "$MACOS_MIN"; then
    warn "macOS $MACOS_VER detected — the pinned torch 2.12.0 / torchvision 0.27.0 (face venv)"
    warn "ship only macOS 14+ wheels (macosx_14_0_arm64), so this build WILL fail."
    warn "Update to macOS 14 Sonoma or later, or run the trial on Windows / Linux. See MIGRATION.md §2."
    exit 1
  fi
fi

say "1/5  uv (Python toolchain manager) — need >= $UV_MIN"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv not found — installing user-local (no admin)…"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
command -v uv >/dev/null 2>&1 || { warn "uv still not on PATH. Open a new terminal (or 'source ~/.local/bin/env') and re-run."; exit 1; }
UV_HAVE="$(uv_version)"
if ! version_ge "${UV_HAVE:-0}" "$UV_MIN"; then
  UV_PATH="$(command -v uv)"
  warn "uv ${UV_HAVE:-(unknown version)} at $UV_PATH is older than $UV_MIN — vulnerable to GHSA-hq85-5cpj-mr62 (trusts a compromised emSign root CA)."
  UV_HINT="$(uv_upgrade_hint "$UV_PATH")"
  if [ -z "$UV_HINT" ]; then
    # standalone installer (the usual case) → it can update itself; re-checked below either way
    echo "  updating with: uv self update"
    uv self update || true
    UV_HAVE="$(uv_version)"
  fi
  if ! version_ge "${UV_HAVE:-0}" "$UV_MIN"; then
    if [ -n "$UV_HINT" ]; then
      warn "This uv was installed by a package manager, so setup can't update it. Upgrade it, then re-run setup:"
      echo "    $UV_HINT"
    else
      warn "Could not update uv automatically ('uv self update' failed — offline, GitHub rate limit, or not a standalone install)."
      echo "    Update it, then re-run setup:   uv self update"
      echo "    or reinstall the standalone uv: curl -LsSf https://astral.sh/uv/install.sh | sh"
      echo "    (installed via brew / pipx / pip?  brew upgrade uv  |  pipx upgrade uv  |  pip install --upgrade 'uv>=$UV_MIN')"
    fi
    exit 1
  fi
fi
uv --version

say "2/5  Python 3.11 (uv-managed — no admin)"
uv python install 3.11

say "3/5  Rebuild the three venvs from the lockfiles"
build() {  # $1 = venv dir   $2 = lockfile
  echo "  → $1   (from $2)"
  rm -rf "$1"
  uv venv "$1" --python 3.11
  uv pip install -r "$2" --python "$1/bin/python"
}
build .venv          requirements-main.lock
build .venv-face     requirements-face.lock
build .venv-outcomes requirements-outcomes.lock

say "4/5  System dependency: ffmpeg / ffprobe (needed for the VOICE channel)"
if command -v ffmpeg >/dev/null 2>&1 && command -v ffprobe >/dev/null 2>&1; then
  echo "  found: $(ffmpeg -version | head -1)"
else
  warn "ffmpeg / ffprobe NOT on PATH."
  echo "    macOS (admin):   brew install ffmpeg"
  echo "    Debian/Ubuntu:   sudo apt-get install -y ffmpeg"
  echo "    No admin:        download a static build (https://www.gyan.dev/ffmpeg/ or"
  echo "                     https://johnvansickle.com/ffmpeg/), unzip, and add its folder"
  echo "                     to PATH  (export PATH=\"/path/to/ffmpeg/bin:\$PATH\"). See MIGRATION.md."
fi

say "5/5  Verify the install (packages, ffmpeg, platform, weights SHA-256)"
.venv/bin/python verify_install.py || warn "verification reported issues — read the FAIL lines above."

echo
echo "Setup complete. Start the app with:"
echo "    .venv/bin/python app.py        # then open http://127.0.0.1:7860"
