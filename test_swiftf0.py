"""Tests for the second pitch tracker on the voice channel: SwiftF0 (added 2026-12, exploratory).

SwiftF0 runs in its own subprocess (swiftf0_pitch.py) after every openSMILE value of
voice_features.analyze_audio is computed. Asserts:
  • summarize(): SwiftF0's own voicing decision (confidence >= 0.5), semitones re 27.5 Hz exactly as
    eGeMAPS' F0semitoneFrom27.5Hz (12 * log2(f / 27.5)), median / mean / p20-p80 range / voiced time;
    no voiced frame → None pitch values and 0 voiced time.
  • a synthetic harmonic tone at 200 Hz (12 * log2(200 / 27.5) = 34.35 st) gives a SwiftF0 median
    within 0.3 st, at 16 kHz and at 44.1 kHz (resampled with openSMILE's own resampler); one ONNX
    thread, so two runs give the same bits.
  • analyze_audio: the SwiftF0 keys come after every existing key; the tracker gap is SwiftF0's
    median minus openSMILE's F0_median_semitone; silence → empty pitch values (null when saved).
  • failure isolation: swift-f0 missing, raising, crashing the process or hanging (a fake swift_f0
    package on PYTHONPATH) → the SwiftF0 keys None and a short swiftf0_error with no path, and every
    openSMILE value exactly as with SwiftF0 working; SwiftF0's own timeout is far inside the app's
    voice-bridge timeout, so a hang can never cost the openSMILE values.
  • the SwiftF0 pitch values blank with the other voiced-only values (VOICED_ONLY_KEYS, both modules).
  • the CLI CSV keeps every earlier column in place and appends the SwiftF0 columns last.
  • join_outcomes lifts the new numeric keys as va_swiftf0_* and nothing else changes.

Run:  .venv-outcomes/bin/python test_swiftf0.py
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

import scoring
import swiftf0_pitch as sp
import voice_features as vf

HERE = Path(__file__).resolve().parent
FS = 16000
TONE_HZ = 200.0
TONE_ST = 12 * math.log2(TONE_HZ / 27.5)      # 34.34996...
NEW_KEYS = ["swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
            "swiftf0_voiced_s", "swiftf0_opensmile_median_gap_st", "swiftf0_error"]
PITCH_KEYS = ["swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
              "swiftf0_opensmile_median_gap_st"]

checks: list[tuple[str, bool]] = []


def check(name, ok):
    checks.append((name, bool(ok)))


def section(name, fn):
    """Run one group of checks; an exception is one FAIL line with its reason, not a crash."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        checks.append((f"{name}  [{type(e).__name__}: {e}]", False))


def tone(f0=TONE_HZ, fs=FS, dur=4.0, seed=3):
    """A steady harmonic tone (fundamental + 4 harmonics, a little noise)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * dur)) / fs
    sig = sum(a * np.sin(2 * np.pi * h * f0 * t) for h, a in ((1, 1.0), (2, 0.5), (3, 0.33), (4, 0.25), (5, 0.2)))
    sig = sig + 0.003 * rng.standard_normal(t.size)
    return (0.5 * sig / np.max(np.abs(sig))).astype(np.float32)


def _same(a, b) -> bool:
    """Exact equality, NaN == NaN, recursing into dicts."""
    if isinstance(a, dict) and isinstance(b, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def _sanitized(res):
    """The voice dict as the run JSON stores it (bridge json → app json.loads → NaN → None)."""
    def clean(o):
        if isinstance(o, float):
            return o if math.isfinite(o) else None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        return o
    return clean(json.loads(json.dumps(res)))


def _with_fake_swiftf0(td: Path, body: str):
    """A fake swift_f0 package on PYTHONPATH (shadows the real one in the SwiftF0 subprocess).
    Returns a restore() callable."""
    pkg = td / "fake_swiftf0" / "swift_f0"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(body, encoding="utf-8")
    old = os.environ.get("PYTHONPATH")
    os.environ["PYTHONPATH"] = str(pkg.parent)

    def restore():
        if old is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = old
    return restore


def summarize_checks():
    conf = np.array([0.9, 0.5, 0.49, 0.0, 0.8, 0.7])
    hz = np.array([200.0, 220.0, 400.0, 100.0, 180.0, np.nan])
    s = sp.summarize(hz, conf, 0.016)
    st = 12 * np.log2(np.array([200.0, 220.0, 180.0]) / 27.5)
    check("summarize: voiced = confidence >= 0.5 (0.5 counts, 0.49 does not), finite pitch only",
          s["swiftf0_voiced_s"] == 0.048)
    check("summarize: semitones = 12 * log2(f / 27.5) (eGeMAPS F0semitoneFrom27.5Hz); 200 Hz → 34.35 st",
          abs(sp.semitones(200.0) - TONE_ST) < 1e-12 and abs(TONE_ST - 34.34996) < 1e-4)
    check("summarize: median / mean over the voiced frames",
          s["swiftf0_median_semitone"] == float(np.median(st)) and s["swiftf0_mean_semitone"] == float(np.mean(st)))
    p20, p80 = np.percentile(st, [20, 80])
    check("summarize: p20-p80 range = 80th minus 20th percentile", s["swiftf0_p20_p80_range_st"] == float(p80 - p20))
    check("summarize: plain Python floats (JSON-safe)", all(type(v) is float for v in s.values()))
    none = sp.summarize(np.array([200.0, 210.0]), np.array([0.1, 0.49]), 0.016)
    check("summarize: no voiced frame → pitch values None, voiced time 0.0",
          none == {"swiftf0_median_semitone": None, "swiftf0_mean_semitone": None,
                   "swiftf0_p20_p80_range_st": None, "swiftf0_voiced_s": 0.0})
    check("summarize keys = swiftf0_pitch.KEYS", list(s) == list(sp.KEYS))
    check("one ONNX Runtime thread (result independent of the core count)", sp.THREADS == 1)


def measure_checks(td: Path):
    w16, w44 = td / "tone16.wav", td / "tone44.wav"
    sf.write(w16, tone(), FS)
    sf.write(w44, tone(fs=44100), 44100)
    a, b = sp.measure(w16), sp.measure(w16)
    c = sp.measure(w44)
    print(f"  200 Hz tone: SwiftF0 median {a['swiftf0_median_semitone']:.4f} st (expected {TONE_ST:.4f}); "
          f"44.1 kHz {c['swiftf0_median_semitone']:.4f} st; voiced {a['swiftf0_voiced_s']} s")
    check(f"200 Hz tone at 16 kHz: SwiftF0 median within 0.3 st of {TONE_ST:.2f}",
          abs(a["swiftf0_median_semitone"] - TONE_ST) < 0.3)
    check("200 Hz tone: almost every frame voiced (> 3.5 of 4 s)", a["swiftf0_voiced_s"] > 3.5)
    check("200 Hz tone at 44.1 kHz (resampled to 16 kHz): median within 0.3 st",
          abs(c["swiftf0_median_semitone"] - TONE_ST) < 0.3)
    check("two runs on the same clip: identical bits", a == b)
    silent = td / "silence.wav"
    sf.write(silent, np.zeros(FS * 5, dtype=np.float32), FS)
    s = sp.measure(silent)
    check("silence: SwiftF0 median None (no voiced frame), voiced time 0.0",
          s["swiftf0_median_semitone"] is None and s["swiftf0_voiced_s"] == 0.0)


def analyze_checks(td: Path):
    wav = td / "tone_for_analyze.wav"
    sf.write(wav, tone(dur=6.0), FS)
    res = vf.analyze_audio(str(wav))
    keys = list(res)
    check("analyze_audio: the SwiftF0 keys come last, after no_voiced_speech, in order",
          keys[-len(NEW_KEYS):] == NEW_KEYS and keys[-len(NEW_KEYS) - 1] == "no_voiced_speech")
    check("analyze_audio: SwiftF0 ran (no error) and found the 200 Hz tone",
          res["swiftf0_error"] is None and abs(res["swiftf0_median_semitone"] - TONE_ST) < 0.3)
    check("tracker gap = SwiftF0 median minus openSMILE's F0_median_semitone (eGeMAPS percentile50)",
          res["swiftf0_opensmile_median_gap_st"] == res["swiftf0_median_semitone"] - res["F0_median_semitone"]
          and res["F0_median_semitone"] == res["egemaps"]["F0semitoneFrom27.5Hz_sma3nz_percentile50.0"])
    print(f"  tone: openSMILE median {res['F0_median_semitone']:.4f} st, SwiftF0 "
          f"{res['swiftf0_median_semitone']:.4f} st, gap {res['swiftf0_opensmile_median_gap_st']:+.4f} st")
    check("a clean tone: the two trackers agree within 1 st", abs(res["swiftf0_opensmile_median_gap_st"]) < 1.0)
    check("JSON-safe (the bridge writes it with json.dumps)", json.loads(json.dumps(res))["swiftf0_error"] is None)
    check("openSMILE values: same as extract_egemaps on the same file (SwiftF0 reads nothing back)",
          _same(res["egemaps"], vf.egemaps_dict(vf.extract_egemaps(str(wav)))))

    silent = td / "muted.wav"
    sf.write(silent, np.zeros(FS * 30, dtype=np.float32), FS)
    mute = vf.analyze_audio(str(silent))
    check("muted clip: SwiftF0 pitch values empty (NaN, null when saved), voiced time 0.0, no error",
          all(isinstance(mute[k], float) and math.isnan(mute[k]) for k in PITCH_KEYS)
          and all(_sanitized(mute)[k] is None for k in PITCH_KEYS)
          and mute["swiftf0_voiced_s"] == 0.0 and mute["swiftf0_error"] is None)
    check("muted clip: same keys in the same order as a voiced clip", list(mute) == keys)
    return wav, res


def isolation_checks(td: Path, wav: Path, res: dict):
    base = {k: v for k, v in res.items() if not k.startswith("swiftf0_")}
    cases = (
        ("swift-f0 not installed",
         "raise ModuleNotFoundError(\"No module named 'swift_f0'\", name='swift_f0')\n",
         lambda e: e == "swift_f0 not installed"),
        ("swift-f0 raises (message with a file path)",
         "FRAME_PERIOD = 256 / 16000\n"
         "class SwiftF0:\n"
         "    def __init__(self, *a, **k): pass\n"
         "    def detect(self, audio, sr):\n"
         f"        raise RuntimeError('cannot read ' + {str(wav)!r})\n",
         lambda e: e == "RuntimeError"),
        ("swift-f0 crashes the process (native abort)",
         "import os\nos.abort()\n",
         lambda e: isinstance(e, str) and e.startswith("exit ")),
        ("swift-f0 hangs (killed at its own timeout, here 3 s)",
         "import time\ntime.sleep(120)\n",
         lambda e: e == "TimeoutExpired"),
    )
    for name, body, want in cases:
        restore = _with_fake_swiftf0(td / name.split()[1], body)
        saved_timeout = vf.SWIFTF0_TIMEOUT_S
        if "hangs" in name:
            vf.SWIFTF0_TIMEOUT_S = 3
        try:
            r = vf.analyze_audio(str(wav))
        finally:
            restore()
            vf.SWIFTF0_TIMEOUT_S = saved_timeout
        err = r.get("swiftf0_error")
        print(f"  {name}: swiftf0_error = {err!r}")
        check(f"{name}: SwiftF0 keys None", all(r.get(k) is None for k in NEW_KEYS[:-1]))
        check(f"{name}: a short swiftf0_error ({err!r})", want(err) and len(err) <= 80)
        check(f"{name}: no path or file name in the error",
              isinstance(err, str) and wav.name not in err and str(td) not in err and "/" not in err
              and "\\" not in err)
        check(f"{name}: every openSMILE value exactly as with SwiftF0 working",
              _same({k: v for k, v in r.items() if not k.startswith("swiftf0_")}, base))
        check(f"{name}: same keys in the same order", list(r) == list(res))


def timeout_checks():
    import ast
    src = (Path(vf.__file__).parent / "app.py").read_text(encoding="utf-8")
    outer = next(n.value.value for n in ast.parse(src).body if isinstance(n, ast.Assign)
                 and any(getattr(t, "id", None) == "OUTCOMES_BRIDGE_TIMEOUT_S" for t in n.targets))
    check(f"SwiftF0's own timeout ({vf.SWIFTF0_TIMEOUT_S} s) is far inside the app's voice-bridge timeout "
          f"({outer} s), so a hang is cut off before it can cost the openSMILE values",
          4 * vf.SWIFTF0_TIMEOUT_S <= outer)


def voiced_only_checks():
    check("voice_features.VOICED_ONLY_KEYS ends with the SwiftF0 pitch keys",
          list(vf.VOICED_ONLY_KEYS[-4:]) == PITCH_KEYS)
    check("scoring.VOICED_ONLY_KEYS == voice_features.VOICED_ONLY_KEYS",
          tuple(scoring.VOICED_ONLY_KEYS) == tuple(vf.VOICED_ONLY_KEYS))
    old = {"F0_mean_semitone": 0.0, "swiftf0_median_semitone": 30.0, "swiftf0_mean_semitone": 30.1,
           "swiftf0_p20_p80_range_st": 0.5, "swiftf0_opensmile_median_gap_st": 30.0, "swiftf0_voiced_s": 1.2,
           "swiftf0_error": None, "loudness_mean": 0.1}
    b = scoring.blank_unvoiced(old)
    check("blank_unvoiced: no voiced speech → SwiftF0 pitch values blank, its voiced time kept",
          all(b[k] is None for k in PITCH_KEYS) and b["swiftf0_voiced_s"] == 1.2 and old["swiftf0_median_semitone"] == 30.0)


def cli_checks(td: Path, wav: Path):
    out = td / "voice_features.csv"
    r = subprocess.run([sys.executable, str(HERE / "voice_features.py"), str(wav), str(wav),
                        "--participant", "T1", "--csv", str(out)], capture_output=True, text=True, timeout=600)
    check("CLI runs (pre + post)", r.returncode == 0 or print(r.stdout[-800:], r.stderr[-800:]))
    header = list(pd.read_csv(out, nrows=0).columns)
    res = vf.analyze_audio(str(wav))
    # the header before the SwiftF0 columns existed: lead, the other scalars, the 88 functionals,
    # then the 2026-12 voiced_s / no_voiced_speech
    scalars = [k for k in res if k not in ("egemaps", "file") and not k.startswith("swiftf0_")]
    lead = ["participant", "timepoint", "duration_s"]
    added = ["voiced_s", "no_voiced_speech"]
    old = (lead + [k for k in scalars if k not in lead + added] + [f"egemaps.{n}" for n in res["egemaps"]]
           + added)
    check("CLI CSV: every earlier column in place, the SwiftF0 columns appended last",
          header == old + NEW_KEYS or print(header[-12:]))
    df = pd.read_csv(out)
    check("CLI CSV: SwiftF0 median written for both rows",
          df["swiftf0_median_semitone"].notna().all() and abs(df["swiftf0_median_semitone"][0] - TONE_ST) < 0.3)


def join_checks(td: Path, res: dict):
    import join_outcomes as J
    runs = td / "runs"
    voice = _sanitized(res)
    for tp in ("pre", "post"):
        d = runs / f"SF1_{tp}"
        d.mkdir(parents=True)
        (d / "result-2026-12-05T10-00-00-000000.json").write_text(json.dumps({
            "schema_version": 4, "participant": "SF1", "timepoint": tp, "time": "2026-12-05T10:00:00",
            "audio_missing": False, "face": None, "scores": {"face": None}, "voice_stress": voice,
            "face_status": "no clip", "voice_status": "ok", "silent_speech_flag": False,
            "provenance": {"pipeline_epoch": "2026-10"}}), encoding="utf-8")
    df, warns = J.load_emotion_json(runs)
    cols = set(df.columns)
    check("join_outcomes: the SwiftF0 numbers lift as va_swiftf0_* (no unknown-key warning)",
          {f"va_{k}" for k in NEW_KEYS[:-1]} <= cols and not any("unknown" in w for w in warns))
    check("join_outcomes: values carried over exactly",
          df["va_swiftf0_median_semitone"].iloc[0] == res["swiftf0_median_semitone"])
    check("join_outcomes: the text swiftf0_error is not lifted (numbers only, as before)",
          "va_swiftf0_error" not in cols)
    check("join_outcomes: the v2 columns still filled for the pair",
          df["voice_v2_verdict"].notna().all())


def main() -> int:
    print("── SwiftF0 second pitch tracker ──")
    section("summarize", summarize_checks)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        section("measure", lambda: measure_checks(td))
        state = {}

        def _analyze():
            state["wav"], state["res"] = analyze_checks(td)
        section("analyze_audio", _analyze)
        if "res" in state:
            section("failure isolation", lambda: isolation_checks(td, state["wav"], state["res"]))
            section("CLI CSV", lambda: cli_checks(td, state["wav"]))
            section("join_outcomes", lambda: join_checks(td, state["res"]))
    section("voiced-only keys", voiced_only_checks)
    section("timeout", timeout_checks)

    ok = True
    print()
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\n{sum(p for _, p in checks)}/{len(checks)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
