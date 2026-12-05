"""Synthetic-data test for voice_features.py.

Synthesizes a harmonic VOICED signal (fundamental + harmonics, with small
frequency jitter, amplitude shimmer, and additive noise so jitter/shimmer/HNR
are all finite and non-trivial), writes it to a temp WAV, runs the real
openSMILE eGeMAPSv02 extraction, and asserts the foregrounded stress features
populate with sensible values.

Also pins the ADDITIVE full-vector contract: every pre-existing key is still
returned, in the same order, and the new keys (all 88 functionals as `egemaps`,
its feature-set label, F0 median/p20/p80) come after them, as JSON-safe plain
floats that agree exactly with the stress subset. A too-short clip checks that
NaN survives a json.dumps → json.loads round trip (the bridge → app path).

MUTED CLIP (no voiced speech): 30 s of digital silence — what a muted microphone records.
openSMILE returns 0.0 for pitch / jitter / shimmer / HNR there, which used to be saved as
real data. The guard must blank (NaN) every voiced-frame value + the arousal index, set
no_voiced_speech, record voiced_s 0.0, and leave loudness and the raw eGeMAPS vector as they
are; a voiced clip must be untouched (no_voiced_speech False, every value as before). Then
scoring must block that capture with the microphone message — in memory (NaN) and as saved
(null) — and never show a pitch jump.

Run:  .venv-outcomes/bin/python test_voice_features_synthetic.py
"""

import json
import math
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

import scoring
import voice_features as vf
from voice_features import (EGEMAPS_FEATURE_SET, F0_PERCENTILE_FEATURES, STRESS_FEATURES,
                            _flatten_egemaps, analyze_audio, extract_egemaps, stress_subset,
                            vocal_arousal_index)

F0_HZ = 120.0
FS = 16000
DUR = 4.0

# analyze_audio's keys BEFORE the full-vector addition, in order. They must all stay, in
# this order, ahead of the new keys (the CLI CSV column order depends on it).
PRE_EXISTING_KEYS = list(STRESS_FEATURES) + [
    "vocal_arousal_index", "file", "duration_s", "sample_rate_hz", "egemaps_sr_hz"]
NEW_KEYS = list(F0_PERCENTILE_FEATURES) + ["egemaps_feature_set", "egemaps", "voiced_s", "no_voiced_speech"]
# the second pitch tracker (SwiftF0, 2026-12): appended after every earlier key (test_swiftf0.py)
NEW_KEYS += ["swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st", "swiftf0_voiced_s",
             "swiftf0_opensmile_median_gap_st", "swiftf0_error"]
# Values eGeMAPS computes over voiced frames only (+ the arousal index built from them): with no
# voiced frame openSMILE reports 0.0 for each, which is not a measurement → blanked (NaN).
VOICED_ONLY = ["F0_mean_semitone", "F0_variability", "jitter", "shimmer_dB", "HNR_dB", "alpha_ratio",
               "hammarberg_index", "vocal_arousal_index", *F0_PERCENTILE_FEATURES,
               # SwiftF0's pitch values (2026-12); its voiced time is a measurement (0.0) even then
               "swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
               "swiftf0_opensmile_median_gap_st"]


def _sanitized(res):
    """The voice dict as the run JSON stores it: bridge json → app json.loads → app._sanitize
    (NaN → None). Re-implemented here because app (gradio) does not import in .venv-outcomes."""
    def clean(o):
        if isinstance(o, float):
            return o if math.isfinite(o) else None
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        return o
    return clean(json.loads(json.dumps(res)))


def _same(a, b) -> bool:
    """Exact equality, with NaN == NaN."""
    return (math.isnan(a) and math.isnan(b)) if (math.isnan(a) or math.isnan(b)) else a == b


def synth_voice(f0=F0_HZ, fs=FS, dur=DUR,
                jitter_frac=0.012, shimmer_frac=0.04, noise=0.006, seed=2):
    """Continuously voiced harmonic tone with jitter + shimmer + noise."""
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    # instantaneous frequency with small random jitter → non-zero jitter feature
    f_inst = f0 * (1.0 + jitter_frac * rng.standard_normal(n))
    phase = 2 * np.pi * np.cumsum(f_inst) / fs
    sig = np.zeros(n)
    for h, a in [(1, 1.0), (2, 0.5), (3, 0.33), (4, 0.25), (5, 0.2)]:
        sig += a * np.sin(h * phase)
    # shimmer: amplitude modulation (deterministic wobble + small random)
    am = 1.0 + shimmer_frac * np.sin(2 * np.pi * 6.0 * t) + 0.5 * shimmer_frac * rng.standard_normal(n)
    sig *= am
    sig += noise * rng.standard_normal(n)          # additive noise → finite HNR
    sig /= np.max(np.abs(sig)) * 1.05
    return sig.astype(np.float32), fs


def main() -> int:
    sig, fs = synth_voice()
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "synth_voice.wav"
        sf.write(wav, sig, fs)

        full = extract_egemaps(str(wav))
        res = analyze_audio(str(wav))

        # 50 ms is below openSMILE's minimum segment → it fills every functional with NaN.
        short = Path(td) / "too_short.wav"
        sf.write(short, np.zeros(FS // 20, dtype=np.float32), FS)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # openSMILE's "Segment too short" UserWarning
            res_short = analyze_audio(str(short))

        # a muted microphone: 30 s of digital silence
        silent = Path(td) / "muted.wav"
        sf.write(silent, np.zeros(FS * 30, dtype=np.float32), FS)
        full_mute = extract_egemaps(str(silent))
        res_mute = analyze_audio(str(silent))

    print("── voice eGeMAPS synthetic test ──")
    print(f"  synth F0        : {F0_HZ:.0f} Hz  ({DUR:.0f}s @ {FS} Hz, with jitter+shimmer+noise)")
    print(f"  eGeMAPS vector  : {len(full)} features")
    for k in ["F0_mean_semitone", "F0_variability", "jitter", "shimmer_dB",
              "HNR_dB", "loudness_mean", "alpha_ratio", "hammarberg_index",
              "voiced_segments_per_sec"]:
        print(f"  {k:24s} {res[k]:.4f}")

    print(f"  {'vocal_arousal_index':24s} {res['vocal_arousal_index']:+.4f}")

    checks = [
        ("88-feature vector", len(full) == 88),
        ("F0 detected (>10 semitone)", np.isfinite(res["F0_mean_semitone"]) and res["F0_mean_semitone"] > 10),
        ("jitter non-zero", np.isfinite(res["jitter"]) and res["jitter"] > 0),
        ("shimmer non-zero", np.isfinite(res["shimmer_dB"]) and res["shimmer_dB"] > 0),
        ("HNR finite & >0", np.isfinite(res["HNR_dB"]) and res["HNR_dB"] > 0),
        ("voiced segments/sec >0", np.isfinite(res["voiced_segments_per_sec"]) and res["voiced_segments_per_sec"] > 0),
        ("vocal_arousal_index finite", np.isfinite(res["vocal_arousal_index"])),
    ]

    # ── full 88-functional vector (additive) ──
    eg = res.get("egemaps") or {}
    print(f"\n  egemaps         : {len(eg)} functionals  ({res.get('egemaps_feature_set')})")
    print(f"  F0 p20 / median / p80 : {res['F0_p20_semitone']:.4f} / "
          f"{res['F0_median_semitone']:.4f} / {res['F0_p80_semitone']:.4f} st")
    try:
        rt = json.loads(json.dumps(res))          # what the bridge writes + the app reads
        json_ok = list(rt["egemaps"]) == list(eg) and all(_same(rt["egemaps"][k], v) for k, v in eg.items())
    except (TypeError, ValueError):
        json_ok = False
    eg_short = res_short.get("egemaps") or {}
    rt_short = json.loads(json.dumps(res_short))["egemaps"]
    csv_row = _flatten_egemaps(res)
    checks += [
        ("pre-existing keys kept, in order, new keys after",
         list(res) == PRE_EXISTING_KEYS + NEW_KEYS),
        ("egemaps = all 88 functionals, openSMILE order", list(eg) == list(full.index) and len(eg) == 88),
        ("egemaps values are plain floats (JSON-safe, not numpy float32)",
         all(type(v) is float for v in eg.values())),
        ("egemaps values = openSMILE row exactly", all(_same(eg[k], float(full[k])) for k in eg)),
        ("stress subset agrees with egemaps exactly",
         all(_same(res[label], eg[col]) for label, col in STRESS_FEATURES.items())),
        ("F0 median/p20/p80 = their egemaps entries",
         all(_same(res[label], eg[col]) for label, col in F0_PERCENTILE_FEATURES.items())),
        ("F0 p20 ≤ median ≤ p80 (finite)",
         np.isfinite(res["F0_p20_semitone"]) and np.isfinite(res["F0_p80_semitone"])
         and res["F0_p20_semitone"] <= res["F0_median_semitone"] <= res["F0_p80_semitone"]),
        ("egemaps_feature_set label", res.get("egemaps_feature_set") == EGEMAPS_FEATURE_SET
         == "eGeMAPSv02 Functionals"),
        ("result JSON-serialisable, egemaps round-trips exactly", json_ok),
        ("too-short clip: 88 NaN kept as float('nan')",
         len(eg_short) == 88 and all(type(v) is float and math.isnan(v) for v in eg_short.values())),
        ("too-short clip: NaN survives json.dumps → json.loads",
         len(rt_short) == 88 and all(isinstance(v, float) and math.isnan(v) for v in rt_short.values())),
        ("CSV row: egemaps spread into 88 numeric egemaps.<name> columns after the rest",
         "egemaps" not in csv_row
         and list(csv_row)[:len(res) - 1] == [k for k in res if k != "egemaps"]
         and list(csv_row)[len(res) - 1:] == [f"egemaps.{k}" for k in eg]),
    ]

    # ── voiced-speech guard: a voiced clip is untouched ──
    sub = stress_subset(full)
    vps, mvl = eg.get("VoicedSegmentsPerSec"), eg.get("MeanVoicedSegmentLengthSec")
    checks += [
        ("voiced clip: no_voiced_speech is False", res.get("no_voiced_speech") is False),
        ("voiced clip: voiced_s = VoicedSegmentsPerSec × duration_s × MeanVoicedSegmentLengthSec, > 0",
         isinstance(res.get("voiced_s"), float) and res["voiced_s"] > 0
         and res["voiced_s"] == vps * res["duration_s"] * mvl),
        ("voiced clip: every stress value + the arousal index exactly as without the guard",
         all(_same(res[k], sub[k]) for k in STRESS_FEATURES)
         and _same(res["vocal_arousal_index"], vocal_arousal_index(sub))),
    ]

    # ── muted clip (30 s digital silence) ──
    eg_mute = res_mute.get("egemaps") or {}
    print(f"\n  muted clip      : voiced_s={res_mute.get('voiced_s')}  "
          f"no_voiced_speech={res_mute.get('no_voiced_speech')}  "
          f"F0={res_mute['F0_mean_semitone']}  loudness={res_mute['loudness_mean']:.4f}")
    checks += [
        ("muted clip: openSMILE itself reports 0.0 pitch / jitter / shimmer / HNR (the bug's source)",
         all(float(full_mute[STRESS_FEATURES[k]]) == 0.0
             for k in ("F0_mean_semitone", "jitter", "shimmer_dB", "HNR_dB"))),
        ("muted clip: no_voiced_speech True, voiced_s 0.0",
         res_mute.get("no_voiced_speech") is True and res_mute.get("voiced_s") == 0.0),
        ("muted clip: pitch / jitter / shimmer / HNR / other voiced-frame values + arousal index → NaN",
         all(isinstance(res_mute[k], float) and math.isnan(res_mute[k]) for k in VOICED_ONLY)),
        ("muted clip: loudness + voiced-segment rate kept as measured",
         all(_same(res_mute[k], float(full_mute[STRESS_FEATURES[k]]))
             for k in ("loudness_mean", "loudness_variability", "voiced_segments_per_sec"))
         and math.isfinite(res_mute["loudness_mean"])),
        ("muted clip: raw eGeMAPS vector untouched (its 0.0 pitch stays)",
         len(eg_mute) == 88 and all(_same(eg_mute[k], float(full_mute[k])) for k in eg_mute)
         and eg_mute["F0semitoneFrom27.5Hz_sma3nz_amean"] == 0.0),
        ("muted clip: same keys in the same order as a voiced clip", list(res_mute) == list(res)),
        ("muted clip: saved as null in the run JSON (NaN → None via the app's sanitize)",
         all(_sanitized(res_mute)[k] is None for k in VOICED_ONLY)
         and _sanitized(res_mute)["no_voiced_speech"] is True),
        ("too-short clip (all NaN) is flagged too", res_short.get("no_voiced_speech") is True),
    ]

    # ── the muted clip through scoring (in memory, and as the run JSON stores it) ──
    def entry(v):
        return {"face": None, "voice_stress": v, "voice_status": "no voiced speech", "face_status": "no clip"}

    mic = "no voiced speech found before — check the microphone"
    for form, mute in (("in memory (NaN)", res_mute), ("saved (null)", _sanitized(res_mute))):
        voiced = dict(res, duration_s=30.0)          # a normal voiced 'after' clip
        r = scoring.score_v2(entry(mute), entry(voiced))
        vr = r["channels"]["voice"]["reasons"]
        checks += [
            (f"scoring, muted before {form}: voice not evaluable with the microphone reason",
             r["channels"]["voice"]["verdict"] == "not_evaluable" and mic in vr
             and any(q["severity"] == "blocks" and q["message"].startswith("No voiced speech found before")
                     for q in r["qc"])),
            (f"  … {form}: no pitch-jump reason", not any("jumped" in s for s in vr)),
            (f"  … {form}: blocked right after capture too (timepoint_qc)",
             [q["message"] for q in scoring.timepoint_qc(entry(mute), "before")]
             == ["No voiced speech found before — check the microphone"]),
        ]
    r = scoring.score_v2(entry(_sanitized(res_mute)), entry(_sanitized(res_mute)))
    checks.append(("scoring, both clips muted: not evaluable — never 'pitch unchanged'",
                   r["channels"]["voice"]["verdict"] == "not_evaluable" and "unchanged" not in r["headline"][1]))
    checks.append(("scoring.VOICED_ONLY_KEYS == voice_features.VOICED_ONLY_KEYS (blank_unvoiced drift guard)",
                   tuple(scoring.VOICED_ONLY_KEYS) == tuple(vf.VOICED_ONLY_KEYS)))
    ok = True
    print()
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
