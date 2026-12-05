#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# run_smoke_test.sh — EASE end-to-end smoke test (branch: test-integration)
#
# Re-runnable, idempotent pre-flight for a live session. Exercises every automated
# check across the venv-split stacks and prints one PASS/FAIL line per check.
# Exits non-zero if ANY check fails.
#
#   Phase A  automated suites (per-venv), incl. the install/update manager + release builder
#            (the slow manager end-to-end, test_manager_e2e.py, is run by hand — see Phase A)
#   Phase B  per-channel standalone on samples/  (+ ffmpeg AV fixtures)
#   Phase C  headless end-to-end do_analyze (no browser) → result JSON
#   Phase D  join_outcomes assertion (rows / face_* / no unknown-channel / schema v4)
#   Phase E  guardrails (no-face gating · self-report 🛑 banner · pyfeat rollback)
#
# NOTE on "pytest": the test files are self-contained __main__ scripts (they print
# their own RESULT: PASS/FAIL and sys.exit 0/1) and pytest is NOT installed in the
# split venvs — so `python -m pytest test_X.py` would error on import / collect 0
# tests. We therefore run each as a script in its module's venv, which is how they
# are designed to verify. Same checks, correct invocation.
#
# A static-image AV fixture is fine for the face/voice channels — only a hang /
# empty output / crash is a FAIL.
# ─────────────────────────────────────────────────────────────────────────────
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"

WORK="${EASE_SMOKE_WORK:-/tmp/ease_smoke}"   # override per checkout so parallel runs never share fixtures
JOIN="$WORK/join"
JOIN_RUNS="$WORK/join_runs"
PY=./.venv/bin/python
PY_OUT=./.venv-outcomes/bin/python
PY_FACE=./.venv-face/bin/python
SF=samples/sample_face.jpg
WPRE=samples/pre_speech.wav
WPOST=samples/post_speech.wav

PASS=0; FAIL=0; FAILED=()
banner(){ echo; echo "════════════════════════════════════════════════════════════"; echo "  $1"; echo "════════════════════════════════════════════════════════════"; }
pass(){ echo "PASS ✅  $1"; PASS=$((PASS+1)); }
fail(){ echo "FAIL ❌  $1"; FAIL=$((FAIL+1)); FAILED+=("$1"); }
# run <name> <cmd...> : stream output, exit 0 ⇒ PASS
run(){ local name="$1"; shift; echo "─── $name ───"; if "$@"; then pass "$name"; else fail "$name"; fi; echo; }

banner "SETUP — clean work dir + AV fixtures (idempotent)"
rm -rf "$WORK"; mkdir -p "$JOIN" "$JOIN_RUNS"
command -v ffmpeg >/dev/null || { echo "ffmpeg not found"; exit 2; }
# AV fixtures: looped face image + real speech (face from the video; voice-eGeMAPS
# from the ~6 s audio). The same clip stands in for both the silent and reading clips.
mkfix(){ # <jpg> <wav> <out>
  ffmpeg -y -loglevel error -loop 1 -i "$1" -i "$2" \
    -map 0:v -map 1:a -c:v libx264 -pix_fmt yuv420p -r 30 -t 12 \
    -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:a aac "$3"; }
mkfix "$SF" "$WPRE"  "$WORK/test_pre.mp4"  && echo "  built $WORK/test_pre.mp4"
mkfix "$SF" "$WPOST" "$WORK/test_post.mp4" && echo "  built $WORK/test_post.mp4"
# no-face fixture for the guardrail
ffmpeg -y -loglevel error -f lavfi -i color=c=gray:s=320x240:d=5 -r 30 -pix_fmt yuv420p "$WORK/noface.mp4" \
  && echo "  built $WORK/noface.mp4 (no face)"
[ -s "$WORK/test_pre.mp4" ] && [ -s "$WORK/test_post.mp4" ] || { echo "FIXTURE BUILD FAILED"; exit 2; }

banner "PHASE A — automated suites (per-venv) · active set: self-report + face + voice-eGeMAPS"
run "test_face.py (.venv-face / OpenFace 3.0)"                 $PY_FACE test_face.py
run "test_face_geometry.py — MediaPipe brow geometry (.venv-face)" $PY_FACE test_face_geometry.py
run "test_join_outcomes.py (.venv-outcomes)"                  $PY_OUT test_join_outcomes.py
run "test_selfreport_scores.py (.venv-outcomes)"              $PY_OUT test_selfreport_scores.py
run "test_voice_features_synthetic.py (.venv-outcomes)"       $PY_OUT test_voice_features_synthetic.py
run "test_outcomes_bridge.py — voice-acoustics bridge (.venv-outcomes)"        $PY_OUT test_outcomes_bridge.py
run "test_voice_sr.py — 16 kHz pin, voiced time, muted 48 kHz clip (.venv-outcomes)" $PY_OUT test_voice_sr.py
run "test_swiftf0.py — second pitch tracker: tone, silence, failure isolation, CSV (.venv-outcomes)" $PY_OUT test_swiftf0.py
run "test_scoring.py — v2 scoring (one vote per channel) + app drift guard (.venv)" $PY test_scoring.py
run "test_report_chart.py — honest change chart: rows, figure, pixels (.venv)" $PY test_report_chart.py
run "test_report.py (.venv)"                                  $PY test_report.py
run "test_routing.py — clip→channel wiring (.venv)"           $PY test_routing.py
run "test_analyze_live.py — Analyze status line: named steps + seconds (.venv)" $PY test_analyze_live.py
run "test_resume.py — load a participant's saved results after a refresh (.venv)" $PY test_resume.py
run "test_copy.py — page copy: no em dash punctuation, sentence-case upload text (.venv)" $PY test_copy.py
run "test_review_fixes.py — codex-review fixes (.venv)"       $PY test_review_fixes.py
run "test_review2_fixes.py — 2nd-review fixes (.venv)"        $PY test_review2_fixes.py
run "test_export.py — de-identified CSV export (.venv)"       $PY test_export.py
run "test_offline_fixes.py — offline review fixes, duplicate self-report rows (.venv)" $PY test_offline_fixes.py
run "test_compare.py — local vs Zoom capture comparison (.venv)" $PY test_compare.py
run "test_provenance_qc.py — provenance block + QC notes (.venv)" $PY test_provenance_qc.py
run "test_temp_cleanup.py — face-bridge temp dir + launch sweep (.venv)" $PY test_temp_cleanup.py
run "test_unicode_paths.py — clip under a non-ASCII folder: UTF-8 decoding, unopenable clip = backend error (.venv)" $PY test_unicode_paths.py
run "test_install_hardening.py — uv floor / weights SHA-256 / platform guards (.venv)" $PY test_install_hardening.py
run "test_install_env.py — launcher env: data/temp dirs, version header, About this install, linked weights (.venv)" $PY test_install_env.py
run "test_main_venv.py — slim main venv: lazy torch / analytics off / hashed lock (.venv)" $PY test_main_venv.py
run "test_make_figures.py — readable pre→post figures (.venv)" $PY test_make_figures.py
run "test_upload_ui.py — upload-mode UI (.venv)"              $PY test_upload_ui.py
run "test_ui_shell.py — page shell + status line + handler wiring (.venv)" $PY test_ui_shell.py
run "test_mp_integration.py — MediaPipe in its own subprocess, failure isolation (.venv)" $PY test_mp_integration.py
run "test_swiftf0_app.py — second pitch tracker: QC warning, details, CSV, provenance (.venv)" $PY test_swiftf0_app.py
# install-by-email / update-by-email: the stdlib-only manager (any Python 3.11) and the release
# builder. Laptops are simulated (faked Windows, scripted uv) and releases are signed with throwaway
# test keys in temp clones — nothing real is installed and ~/.ease is never read. The slow
# end-to-end check (real uv, real environments, the real app; ~5-15 min) is NOT run here; run it by
# hand before building a release:   .venv-outcomes/bin/python test_manager_e2e.py
run "test_manager_manifest.py — Ed25519 signing + verified text-only package (.venv-outcomes)" $PY_OUT test_manager_manifest.py
run "test_manager_layout.py — install layout, environments, verified downloads (.venv-outcomes)" $PY_OUT test_manager_layout.py
run "test_manager_gate.py — before/after gate + real fixture measure (.venv-outcomes → .venv)" $PY_OUT test_manager_gate.py
run "test_manager_winsys.py — Windows shortcuts / stale server / Edge + summer-copy import (.venv-outcomes)" $PY_OUT test_manager_winsys.py
run "test_manager_cli.py — install / update / rollback / start on a simulated laptop (.venv-outcomes)" $PY_OUT test_manager_cli.py
run "test_make_release.py — signed text-only release zip, test key, temp clones (.venv)" $PY test_make_release.py

banner "PHASE B — per-channel standalone on samples/"
run "voice_features.py on pre+post wav (.venv-outcomes)"      $PY_OUT voice_features.py "$WPRE" "$WPOST" --participant SMOKE --csv "$JOIN/voice_features.csv"
run "face_bridge.py on one AV fixture (.venv-face)"           $PY_FACE face_bridge.py --video "$WORK/test_pre.mp4" --out "$WORK/face_pre.json"

banner "PHASE C — headless end-to-end (no browser)"
run "headless_e2e.py: face + voice-eGeMAPS + result JSON (.venv)" $PY headless_e2e.py "$WORK/test_pre.mp4" "$WORK/test_post.mp4" "$WORK"

banner "PHASE D — join_outcomes integration assertion"
# scope the join to the SMOKE result JSONs the e2e just wrote
cp -R runs/SMOKE_pre runs/SMOKE_post "$JOIN_RUNS"/ 2>/dev/null || true
run "smoke_join_check.py (.venv-outcomes)"                    $PY_OUT smoke_join_check.py "$JOIN" "$JOIN_RUNS" "$WORK/smoke_merged.csv"

banner "PHASE E — guardrails (STEP 4)"
run "no-face video → None + report gates it"                 $PY guardrail_checks.py "$WORK/noface.mp4" "$WORK"
echo "─── EASE_FACE_BACKEND=pyfeat rollback routing (lazy) ───"
if EASE_FACE_BACKEND=pyfeat $PY -c "
import sys, app
assert app.FACE_BACKEND == 'pyfeat', 'backend not switched'
r = app.analyze_face_video(sys.argv[1])             # routes to legacy path; lazy-imports feat
feat_loaded = 'feat' in sys.modules
print('  routed to legacy pyfeat path: OK')
print('  Py-Feat installed in .venv:', feat_loaded, '(False = removed in Option D)')
print('  returned:', type(r).__name__, r if not feat_loaded else '')
# a face-containing clip must NEVER come back as None ('no face'): without Py-Feat it is the
# backend-error sentinel (face_status 'backend error'); with a manual install, a face dict
assert r is not None, 'face clip recorded as no face'
assert feat_loaded or 'not installed' in str(r.get('_backend_error', '')), 'expected the backend-error sentinel'
" "$WORK/test_pre.mp4"; then pass "pyfeat backend routes to legacy path (rollback wired; missing Py-Feat = backend error)"; else fail "pyfeat backend routing"; fi
echo

banner "PHASE F — comparability guard (existing markers must not move)"
run "golden_check.py — existing markers unchanged (.venv)"    $PY golden_check.py

banner "SUMMARY"
echo "checks passed: $PASS   ·   failed: $FAIL"
if [ "$FAIL" -ne 0 ]; then
  echo "FAILED CHECKS:"; for c in "${FAILED[@]}"; do echo "  ✗ $c"; done
  echo; echo "SMOKE TEST: FAIL ❌"; exit 1
fi
echo; echo "SMOKE TEST: PASS ✅  (all $PASS checks green — ready for live dry-run)"; exit 0
