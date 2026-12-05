"""Clip→channel routing + OASIS-loader test for the capture flow (runs in .venv).

Channel set: FACE ← SILENT-REST clip, VOICE ACOUSTICS (eGeMAPS) ← IMAGE-DESCRIPTION
clip (the "reading" recorder, now an OASIS image-description task). Spies on the
channel entry points to capture which clip path each receives, then drives do_analyze
with distinct sentinel clips and asserts:

  • FACE (OpenFace) reads the SILENT-REST clip — never the image-description clip.
  • VOICE acoustics read the IMAGE-DESCRIPTION clip's wav (run_outcomes gets that audio).
  • a missing clip GATES its channels to None (no silent↔reading substitution).
  • NO removed channels persist: state carries no 'voice'/'rppg'/'text_emotion' keys.
  • a description clip with no voiced speech (muted mic: the voice result is flagged
    no_voiced_speech) is recorded as voice_status "no voiced speech", never "ok", and the
    card says right away that it will not be scored and to check the microphone.

Also checks load_oasis_images(): loads image files from the assets folder in sorted
order (excluding non-images), and returns [] for an empty / missing folder.

No real models/media — the spies make this fast and deterministic.

Run:  .venv/bin/python test_routing.py     (exit 0 = PASS, 1 = FAIL)
"""

import sys
import tempfile
from pathlib import Path

import app

SILENT = "SILENT_CLIP.mp4"
READING = "READING_CLIP.mp4"
READING_WAV = "READING_AUDIO.wav"

FACE = {"face_score": 0.5, "duchenne": 0.6, "tension_au": 0.1,
        "AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6,
        "n_frames": 12, "duchenne_std": 0.05}


def install_spies(calls):
    calls.clear()

    def spy_face(path):
        calls["face_video"] = path
        return FACE

    def spy_extract(path):
        calls.setdefault("extract_audio", []).append(path)
        return READING_WAV

    def spy_outcomes(audio_wav):
        calls["outcomes_audio"] = audio_wav
        return {"available": True,
                "voice": ({"vocal_arousal_index": -0.2, "duration_s": 20.0} if audio_wav else None)}

    app.analyze_face_video = spy_face
    app.extract_audio_16k = spy_extract
    app.run_outcomes = spy_outcomes
    app._save_run = lambda *a, **k: Path("/tmp/_routing_none")
    app._purge_clip = lambda p: None


def main() -> int:
    checks = []
    calls = {}
    REMOVED = ("voice", "rppg", "rppg_source", "text_emotion", "voice_score", "composite")

    # ── full routing: both clips present ──
    install_spies(calls)
    state, _msg, _ = app.do_analyze(SILENT, READING, "ROUTE", "baseline", {})
    e = state.get("baseline", {})
    checks += [
        ("FACE reads the SILENT-REST clip", calls.get("face_video") == SILENT),
        ("FACE did NOT read the image-description clip", calls.get("face_video") != READING),
        ("audio extracted from IMAGE-DESCRIPTION clip only", calls.get("extract_audio") == [READING]),
        ("VOICE acoustics read the IMAGE-DESCRIPTION wav", calls.get("outcomes_audio") == READING_WAV),
        ("face + voice_stress populate", e.get("face") is not None and e.get("voice_stress") is not None),
        ("no removed-channel keys in state", all(k not in e for k in REMOVED)),
    ]

    # ── gating: no SILENT clip → face None, voice acoustics still from reading ──
    install_spies(calls)
    st2, _, _ = app.do_analyze(None, READING, "ROUTE", "baseline", {})
    e2 = st2.get("baseline", {})
    checks += [
        ("no SILENT → face gated None", e2.get("face") is None),
        ("no SILENT → analyze_face_video NOT called", "face_video" not in calls),
        ("no SILENT → voice acoustics still present", e2.get("voice_stress") is not None),
    ]

    # ── gating: no READING clip → voice acoustics None, face from silent ──
    install_spies(calls)
    st3, _, _ = app.do_analyze(SILENT, None, "ROUTE", "baseline", {})
    e3 = st3.get("baseline", {})
    checks += [
        ("no READING → voice_stress gated None", e3.get("voice_stress") is None),
        ("no READING → no audio extracted", "extract_audio" not in calls),
        ("no READING → face still present (silent)", e3.get("face") is not None),
    ]

    # ── both clips missing → early gate, no crash, no state entry ──
    install_spies(calls)
    st4, msg4, _ = app.do_analyze(None, None, "ROUTE", "baseline", {})
    checks += [
        ("both missing → no state entry", st4.get("baseline") is None),
        ("both missing → graceful message", "silent" in msg4.lower() and "description" in msg4.lower()),
    ]

    # ── voice status: a description clip with no voiced speech (muted microphone) ──
    install_spies(calls)
    checks.append(("voiced description clip → voice_status 'ok'",
                   app.do_analyze(SILENT, READING, "ROUTE", "baseline", {})[0]["baseline"]["voice_status"] == "ok"))
    nan = float("nan")
    app.run_outcomes = lambda audio_wav: {"available": True, "voice": {
        "F0_mean_semitone": nan, "jitter": nan, "shimmer_dB": nan, "HNR_dB": nan, "loudness_mean": 0.001,
        "vocal_arousal_index": nan, "duration_s": 30.0, "voiced_s": 0.0, "no_voiced_speech": True}}
    st5, msg5, _ = app.do_analyze(SILENT, READING, "ROUTE", "baseline", {})
    e5 = st5.get("baseline", {})
    checks += [
        ("no voiced speech → voice_status 'no voiced speech' (not 'ok')",
         e5.get("voice_status") == "no voiced speech"),
        ("  … the card says it will not be scored and why, right after capture",
         "will not be scored" in msg5 and "no voiced speech found before — check the microphone" in msg5),
    ]

    # ── OASIS image loader: sorted order, non-images excluded, empty handled ──
    _real_dir = app.OASIS_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for nm in ["3_c.png", "1_a.jpg", "2_b.jpeg"]:
                (d / nm).write_bytes(b"x")
            (d / "notes.txt").write_text("not an image")  # must be ignored
            app.OASIS_DIR = d
            loaded = app.load_oasis_images()
            names = [Path(p).name for p in loaded]
            checks.append(("OASIS loader returns image files sorted by name",
                           names == ["1_a.jpg", "2_b.jpeg", "3_c.png"]))
            checks.append(("OASIS loader excludes non-image files", "notes.txt" not in names))
        app.OASIS_DIR = Path(td) / "does_not_exist"   # td now removed
        checks.append(("OASIS loader → [] for missing/empty folder (no crash)",
                       app.load_oasis_images() == []))
    finally:
        app.OASIS_DIR = _real_dir

    print("── clip→channel routing + OASIS loader test ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
