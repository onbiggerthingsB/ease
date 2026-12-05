#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# Build a clean, self-contained migration archive of this project to move to the
# MGH computer. INCLUDES: code + lockfiles + weights/ (OpenFace models) + weights_mp/
# (the pinned MediaPipe face landmarker, 3.7 MB) + setup scripts + verify + docs. EXCLUDES: the venvs (rebuilt on the target), ALL
# PHI/transient data, caches, and license-restricted OASIS images.
#
# Usage:
#   bash make_migration_bundle.sh                 # FULL bundle (code + weights) — first migration
#   bash make_migration_bundle.sh --code-only     # TINY update (code only, no venvs, no weights)
#   bash make_migration_bundle.sh [--code-only] output.zip
#
# Use --code-only to push CODE CHANGES to a machine that is ALREADY set up: it omits the
# 441 MB weights and everything heavy, so the zip is a few hundred KB. On the target, just
# extract it over the existing folder (overwrites the .py/.css; leaves venvs, weights, runs,
# and your ffmpeg.exe untouched). No rebuild needed unless a lockfile changed.
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail
cd "$(dirname "$0")"
SRC="$PWD"
NAME="ease-affect-test"

CODE_ONLY=0
if [ "${1:-}" = "--code-only" ]; then CODE_ONLY=1; shift; fi
if [ "$CODE_ONLY" = 1 ]; then
  OUT="${1:-$SRC/../ease-code-update.zip}"
  WEIGHTS_EXCLUDE=(--exclude='weights' --exclude='weights_mp' --exclude='*.pth' --exclude='*.onnx'
                   --exclude='*.pkl' --exclude='*.tar' --exclude='*.task')
else
  OUT="${1:-$SRC/../ease-affect-migration.tar.gz}"
  WEIGHTS_EXCLUDE=()
fi

command -v rsync >/dev/null 2>&1 || { echo "rsync is required (preinstalled on macOS/Linux)."; exit 1; }

STAGE="$(mktemp -d)"
DEST="$STAGE/$NAME"
mkdir -p "$DEST"

echo "Staging a clean copy (excluding venvs / PHI / caches / OASIS images)…"
# '.venv*' = every venv: .venv, .venv-face, .venv-outcomes, .venv-text AND any rollback copy
# kept beside them (e.g. .venv-old-2026-10-27, ~2 GB). Venvs are rebuilt on the target, never shipped.
rsync -a \
  --exclude='.venv*' \
  --exclude='runs' --exclude='_webapp_tmp' --exclude='_gradio_tmp' --exclude='_stage_tmp' --exclude='_exports' \
  --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='.git' --exclude='.gitattributes' --exclude='.claude' --exclude='.gstack' --exclude='.DS_Store' \
  --exclude='docs/oasis_selection.csv' \
  --exclude='compare_runs.csv' --exclude='compare_runs.csv.bak' \
  --exclude='ease_merged.csv' --exclude='*_results.csv' --exclude='voice_features.csv' --exclude='text_emotion.csv' \
  --exclude='assets/oasis/*.jpg' --exclude='assets/oasis/*.jpeg' --exclude='assets/oasis/*.png' \
  --exclude='assets/oasis/*.webp' --exclude='assets/oasis/*.gif' --exclude='assets/oasis/*.bmp' \
  --exclude='*.mp4' --exclude='*.webm' --exclude='*.mov' --exclude='*.m4a' \
  "${WEIGHTS_EXCLUDE[@]+"${WEIGHTS_EXCLUDE[@]}"}" \
  "$SRC"/ "$DEST"/

# Safety net: deny-by-default — abort if any PHI, venv, git tree, blinding key, or
# OASIS image (anything under assets/oasis/ except README.md) slipped through.
LEAK=$(cd "$DEST" && find . \( \
          -name '*.mp4' -o -name '*.webm' -o -name '*.mov' -o -name '*.m4a' \
          -o -path './runs/*' -o -path './.venv*/*' -o -path './.git/*' \
          -o -name 'oasis_selection.csv' \
          -o \( -path './assets/oasis/*' ! -name 'README.md' \) \
        \) | head)
if [ -n "$LEAK" ]; then echo "ABORT — PHI / venv / blinding key / OASIS image leaked into the bundle:"; echo "$LEAK"; rm -rf "$STAGE"; exit 1; fi

echo "Archiving…"
rm -f "$OUT"
case "$OUT" in
  *.zip) ( cd "$STAGE" && zip -rq "$OUT" "$NAME" ) ;;   # Windows-friendly (double-click extract)
  *)     tar -czf "$OUT" -C "$STAGE" "$NAME" ;;
esac
rm -rf "$STAGE"

echo
if [ "$CODE_ONLY" = 1 ]; then
  echo "Code update ready:  $OUT   ($(du -h "$OUT" | cut -f1))"
  echo "On the OTHER computer: extract this over the existing ease-affect-test folder (overwrite the"
  echo "code). It leaves venvs, weights, runs/, and your ffmpeg.exe untouched. Restart the app:"
  echo "    Windows:  .venv\\Scripts\\python.exe app.py        Mac/Linux:  .venv/bin/python app.py"
  echo "Only re-run setup if a requirements-*.lock changed (a new dependency was added)."
else
  echo "Bundle ready:  $OUT   ($(du -h "$OUT" | cut -f1))"
  echo "Move it to the MGH computer, unpack it, then follow MIGRATION.md (run setup.sh / setup.ps1)."
  echo "Includes: code + lockfiles + weights/ (~441 MB OpenFace models) + weights_mp/ (MediaPipe model)"
  echo "          + setup + verify + docs."
  echo "Excludes: venvs (rebuilt on target), all PHI/temp data, OASIS images (handle per license/IRB)."
fi
