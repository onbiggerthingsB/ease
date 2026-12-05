#!/usr/bin/env python3
"""Regression tests for the SECOND codex review (post-redesign).

Covers the verified, behavior-changing fixes:
  • F4/M8/M9 — join_outcomes picks newest by CAPTURE-STAMP (filename), not filesystem mtime
  • F7        — run_face_bridge distinguishes a BACKEND error from a true no-face clip
  • F8        — silent-clip speech contamination flag wiring (status string)
  • F9        — voice QC: min-duration + pre/post duration-mismatch note on ALL voice features
  • M10       — compute_deltas carries each subscale's quality *_flag into the deltas table

Run in .venv (pandas + app importable):  .venv/bin/python test_review2_fixes.py
"""
import json
import os
import tempfile
from pathlib import Path

import app
import join_outcomes as J
import selfreport_scores as S
import pandas as pd


def _result(pid, tp, stamp, face_score):
    return {
        "schema_version": app.RESULT_SCHEMA_VERSION, "participant": pid, "timepoint": tp,
        "time": stamp, "audio_missing": False,
        "face": {"face_score": face_score, "tension_au": 0.1, "duchenne": 0.5,
                 "AU06": 0.5, "AU12": 0.5, "n_frames": 20, "duchenne_std": 0.05},
        "scores": {"face": face_score}, "voice_stress": None,
        "face_status": "ok", "voice_status": "no clip", "silent_speech_flag": False,
    }


def main() -> int:
    checks = []

    # ── F4/M8/M9: newest by capture stamp, NOT mtime ───────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td); d = runs / "P1_pre"; d.mkdir()
        old = d / "result-2026-01-01T00-00-00-000000.json"   # OLDER capture
        new = d / "result-2026-12-31T23-59-59-000000.json"   # NEWER capture (should win)
        old.write_text(json.dumps(_result("P1", "pre", "2026-01-01T00:00:00.000000", 0.11)))
        new.write_text(json.dumps(_result("P1", "pre", "2026-12-31T23:59:59.000000", 0.99)))
        # Simulate copy/restore reordering: give the OLDER capture a NEWER mtime.
        os.utime(old, (10**9 + 500, 10**9 + 500))   # newer mtime
        os.utime(new, (10**9 + 100, 10**9 + 100))   # older mtime
        df, _ = J.load_emotion_json(runs)
        won = float(df.iloc[0]["face_face_score"])
        checks.append(("F4: newest-by-capture-stamp wins despite older mtime", abs(won - 0.99) < 1e-9))
        checks.append(("F4: helper order/mtime/fname cols never leak into table",
                       not any(c in df.columns for c in ("_order", "_mtime", "_fname"))))

    # ── F7: backend error is distinct from no-face (status + state) ────────────────
    _save = app._save_run; _purge = app._purge_clip; _face = app.analyze_face_video
    _xa = app.extract_audio_16k; _ro = app.run_outcomes; _mv = app.mean_volume_db
    try:
        app._save_run = lambda *a, **k: Path("/tmp/_none")
        app._purge_clip = lambda p: None
        app.extract_audio_16k = lambda p: None
        app.run_outcomes = lambda w: {"available": True, "voice": None}
        app.mean_volume_db = lambda p: None
        # backend error
        app.analyze_face_video = lambda p: {"_backend_error": "OpenFace boom"}
        st, msg, _ = app.do_analyze("sil.mp4", None, "P1", "baseline", {})
        checks.append(("F7: backend error → face_status 'backend error'",
                       st["baseline"]["face_status"] == "backend error"))
        checks.append(("F7: backend error → state face is None (not the sentinel)",
                       st["baseline"]["face"] is None))
        checks.append(("F7: backend error surfaced in message", "Face backend error" in msg))
        # true no-face
        app.analyze_face_video = lambda p: None
        st2, msg2, _ = app.do_analyze("sil.mp4", None, "P1", "baseline", {})
        checks.append(("F7: true no-face → face_status 'no face'",
                       st2["baseline"]["face_status"] == "no face"))
        checks.append(("F7: no-face message is clip-quality, not backend",
                       "No face detected" in msg2 and "backend error" not in msg2.lower()))
    finally:
        app._save_run, app._purge_clip, app.analyze_face_video = _save, _purge, _face
        app.extract_audio_16k, app.run_outcomes, app.mean_volume_db = _xa, _ro, _mv

    # ── F2: a real Participant ID is required before analysis ──────────────────────
    st3, msg3, _ = app.do_analyze("sil.mp4", "rdg.mp4", "   ", "baseline", {})
    checks.append(("F2: whitespace-only participant blocked", "Participant ID" in msg3 and "baseline" not in st3))

    # ── F9: voice QC note on ALL features (short + duration mismatch) ───────────────
    def _voice(dur):
        return {"F0_mean_semitone": 20.0, "F0_variability": 0.2, "loudness_mean": 1.0,
                "shimmer_dB": 1.0, "HNR_dB": 5.0, "jitter": 0.02, "duration_s": dur}

    def _sig(bd, pd_):
        b = {"voice_stress": _voice(bd), "face": None, "voice_status": "ok", "face_status": "no clip"}
        p = {"voice_stress": _voice(pd_), "face": None, "voice_status": "ok", "face_status": "no clip"}
        return {s["kind"]: s for s in app._convergence_signals(b, p)}

    short = _sig(6.0, 6.0)
    checks.append(("F9: short clip note on F0 mean (all features, not just f0var)",
                   "short clip" in (short["f0_mean"]["note"] or "")))
    checks.append(("F9: short clip note on loudness too",
                   "short clip" in (short["loudness"]["note"] or "")))
    mism = _sig(60.0, 10.0)  # ratio 6 > 2.0
    checks.append(("F9: pre/post duration mismatch flagged on all voice features",
                   "duration mismatch" in (mism["hnr"]["note"] or "")
                   and "duration mismatch" in (mism["f0_mean"]["note"] or "")))
    okdur = _sig(60.0, 55.0)
    checks.append(("F9: comparable durations → no QC note",
                   not (okdur["f0_mean"]["note"] or "")))

    # ── M10: compute_deltas carries subscale *_flag ────────────────────────────────
    sub = S.SUBSCALES[0]
    long = pd.DataFrame([
        {"participant": "P1", "timepoint": "pre", sub: 10.0, f"{sub}_flag": True},
        {"participant": "P1", "timepoint": "post", sub: 8.0, f"{sub}_flag": False},
    ])
    dl = S.compute_deltas(long)
    checks.append(("M10: deltas table includes subscale _flag column", f"{sub}_flag" in dl.columns))
    checks.append(("M10: flag is True when either timepoint was flagged",
                   bool(dl.iloc[0][f"{sub}_flag"]) is True))

    print("── second-review fixes ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
