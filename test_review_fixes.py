"""Regression tests for the codex-review fixes (run in .venv).

Covers the verified findings:
  • P1 participant binding + report() identity guard (no mixed-subject Δ)
  • P1 PHI purge happens even when face/audio analysis raises, AND on Reset
  • P5 missing channels show as n/a rows (not silently omitted) with a reason
  • channel status (face_status / voice_status) recorded for backend-vs-absence

Run:  .venv/bin/python test_review_fixes.py     (exit 0 = PASS, 1 = FAIL)
"""

import os
import sys
import tempfile
from pathlib import Path

import app

_REAL_PURGE = app._purge_clip  # capture the real deletion fn before any spies replace it

FACE = {"face_score": 0.5, "duchenne": 0.6, "tension_au": 0.1, "duchenne_std": 0.05,
        "AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6, "n_frames": 12}
VOICE = {"F0_mean_semitone": 28.0, "F0_variability": 0.2, "loudness_mean": 0.7,
         "shimmer_dB": 1.0, "HNR_dB": 12.0, "jitter": 0.02, "duration_s": 20.0}


def _spies(calls, *, face_raises=False):
    calls.clear()
    calls["purged"] = []

    def spy_face(path):
        if face_raises:
            raise RuntimeError("boom in face decode")
        return FACE

    app.analyze_face_video = spy_face
    app.extract_audio_16k = lambda p: "READING.wav"
    app.run_outcomes = lambda wav: {"available": True, "voice": (dict(VOICE) if wav else None)}
    app._save_run = lambda *a, **k: Path("/tmp/_none")
    app._purge_clip = lambda p: calls["purged"].append(p)


def main() -> int:
    checks = []
    calls = {}

    # ── P1: report() blocks a mixed-subject Δ ──
    _spies(calls)
    st = {}
    st, _, _ = app.do_analyze("SIL_A.mp4", "RDG_A.mp4", "P01", "baseline", st)
    st, _, _ = app.do_analyze("SIL_B.mp4", "RDG_B.mp4", "P02", "post", st)
    checks.append(("baseline state stores participant", st["baseline"].get("participant") == "P01"))
    checks.append(("post state stores participant", st["post"].get("participant") == "P02"))
    md, _ = app.report(st)
    checks.append(("mismatched participant → report blocked", "Participant mismatch" in md))
    checks.append(("blocked report names both IDs", "P01" in md and "P02" in md))

    # blank Participant ID is now blocked at ANALYSIS time (the do_analyze gate), so a
    # blank-side capture can never enter state to be mixed into a Δ — a stronger guarantee
    # than the report-time mismatch block (the likeliest operator slip is caught earlier).
    stb = {}
    stb, _, _ = app.do_analyze("S.mp4", "R.mp4", "P01", "baseline", stb)
    stb, gate_msg, _ = app.do_analyze("S2.mp4", "R2.mp4", "", "post", stb)
    checks.append(("blank participant blocked at analysis (gate message)", "Participant ID" in gate_msg))
    checks.append(("blank-participant capture never enters state", "post" not in stb))

    # IDs differing only by path-unsafe chars normalize equal (guard == disk identity)
    ste = {}
    ste, _, _ = app.do_analyze("S.mp4", "R.mp4", "P 01", "baseline", ste)
    ste, _, _ = app.do_analyze("S2.mp4", "R2.mp4", "P/01", "post", ste)
    checks.append(("path-unsafe ID variants normalize to same identity",
                   ste["baseline"]["participant"] == ste["post"]["participant"] == "P01"))
    mde, _ = app.report(ste)
    checks.append(("normalized-equal IDs → NOT blocked", "Participant mismatch" not in mde))

    # same participant → renders normally
    st2 = {}
    st2, _, _ = app.do_analyze("SIL.mp4", "RDG.mp4", "P09", "baseline", st2)
    st2, _, _ = app.do_analyze("SIL2.mp4", "RDG2.mp4", "P09", "post", st2)
    md2, _ = app.report(st2)
    checks.append(("matching participant → renders", "Participant mismatch" not in md2 and "## Before → after" in md2))

    # ── status fields recorded ──
    checks.append(("face_status ok when face present", st2["baseline"].get("face_status") == "ok"))
    checks.append(("voice_status ok when voice present", st2["baseline"].get("voice_status") == "ok"))

    # ── P1: PHI purged even when face analysis RAISES ──
    _spies(calls, face_raises=True)
    st3, msg3, _ = app.do_analyze("SIL_X.mp4", "RDG_X.mp4", "P01", "baseline", {})
    checks.append(("face raises → handler does not crash (error msg)", "error" in msg3.lower()))
    checks.append(("face raises → both raw clips STILL purged",
                   set(calls["purged"]) == {"SIL_X.mp4", "RDG_X.mp4"}))

    # ── P1: Reset purges recorded-but-unanalyzed clips ──
    # (the media sweep is stubbed: the real one empties THIS checkout's shared _gradio_tmp /
    # _webapp_tmp / _stage_tmp, which a running app instance — e.g. the researcher's — also uses;
    # test_temp_cleanup.py covers the sweep itself on private temp dirs)
    _spies(calls)
    real_sweep = app.sweep_gradio_temp
    app.sweep_gradio_temp = lambda at_launch=False: calls.setdefault("swept", []).append(at_launch)
    try:
        out = app.reset_session("BL_S.webm", "BL_R.webm", "PO_S.webm", "PO_R.webm")
    finally:
        app.sweep_gradio_temp = real_sweep
    checks.append(("reset runs the media-only sweep (not the launch sweep)", calls.get("swept") == [False]))
    checks.append(("reset purges all four clip paths",
                   set(calls["purged"]) == {"BL_S.webm", "BL_R.webm", "PO_S.webm", "PO_R.webm"}))
    checks.append(("reset still returns cleared session", out[0] == {}))

    # ── P5: a fully-missing channel shows as n/a with a reason, not omitted ──
    base = {"face": FACE, "face_score": 0.5, "voice_stress": dict(VOICE),
            "face_status": "ok", "voice_status": "ok"}
    post_novoice = {"face": FACE, "face_score": 0.6, "voice_stress": None,
                    "face_status": "ok", "voice_status": "no audio"}
    sigs = app._convergence_signals(base, post_novoice)
    kinds = {s["kind"]: s for s in sigs}
    checks.append(("voice rows still EMITTED when post voice missing",
                   all(k in kinds for k in ("f0_mean", "loudness", "hnr"))))
    checks.append(("missing voice rows are status=na", kinds["f0_mean"]["status"] == "na"))
    checks.append(("na voice row carries a reason note", "post" in (kinds["f0_mean"]["note"] or "")))
    checks.append(("face tension row still present + real when face ok", kinds["tension"]["status"] != "na"))

    # report() renders the n/a rows in the table (not vanished)
    st4 = {"baseline": base, "post": post_novoice}
    md4, _ = app.report(st4)
    checks.append(("report table shows the n/a voice rows", "F0 mean" in md4 and "n/a" in md4))

    # ── P1 (REAL, no mocks): do_analyze deletes the extracted WAV + raw clips on raise ──
    app.TMP_DIR.mkdir(exist_ok=True)
    real = {}

    def make_wav(_p):
        fd, wp = tempfile.mkstemp(suffix=".wav", dir=str(app.TMP_DIR))
        os.close(fd)
        Path(wp).write_bytes(b"RIFF0000WAVE")
        real["wav"] = wp
        return wp

    app.analyze_face_video = lambda p: FACE          # no raise here
    app.extract_audio_16k = make_wav                 # writes a REAL wav into TMP_DIR
    app.run_outcomes = lambda wav: (_ for _ in ()).throw(RuntimeError("boom in outcomes"))
    app._save_run = lambda *a, **k: Path("/tmp/_none")
    app._purge_clip = _REAL_PURGE                    # REAL rmtree/unlink
    # Simulate Gradio's per-upload hashed subdirs UNDER the real GRADIO_TEMP_DIR root, the way
    # real uploads land — _purge_clip now uses resolved-path containment (not a substring), so
    # only a dir genuinely inside the Gradio temp root is rmtree'd.
    _gtmp = Path(os.environ.get("GRADIO_TEMP_DIR", app.GRADIO_TMP)); _gtmp.mkdir(parents=True, exist_ok=True)
    d1 = Path(tempfile.mkdtemp(prefix="up_", dir=_gtmp)); c1 = d1 / "clip.webm"; c1.write_bytes(b"x")
    d2 = Path(tempfile.mkdtemp(prefix="up_", dir=_gtmp)); c2 = d2 / "clip.webm"; c2.write_bytes(b"x")
    _, msg_r, _ = app.do_analyze(str(c1), str(c2), "P01", "baseline", {})
    checks.append(("real: outcomes raise handled gracefully", "error" in msg_r.lower()))
    checks.append(("real: extracted WAV actually deleted on raise", not Path(real["wav"]).exists()))
    checks.append(("real: raw clip parent dirs actually purged", not d1.exists() and not d2.exists()))

    print("── codex-review fixes (app) ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
