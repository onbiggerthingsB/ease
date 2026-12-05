"""EASE Framework — acoustic stress markers from speech (openSMILE eGeMAPS).

Extracts vocal-affect / vocal-effort outcome measures from the SAME voice
recordings you already capture for the audeering wav2vec2 model, with no extra
hardware. Pipeline:

    wav → openSMILE eGeMAPSv02 Functionals (88 features)
        → foreground a stress / vocal-effort subset
        → within-participant PRE→POST delta and % change

eGeMAPS (extended Geneva Minimalistic Acoustic Parameter Set; Eyben et al. 2016,
IEEE Trans. Affective Computing) is the standard, peer-reviewed minimal feature
set for voice affect research, which is why we foreground it rather than an
ad-hoc feature list.

STRESS SUBSET (raised vocal effort / arousal tends to ↑ F0, ↑ jitter/shimmer,
↓ HNR, ↑ loudness, and shift spectral energy upward via alpha-ratio /
Hammarberg index):
    - F0 mean & variability      (pitch level and instability)
    - jitter                     (cycle-to-cycle frequency perturbation)
    - shimmer                    (cycle-to-cycle amplitude perturbation)
    - HNR                        (harmonics-to-noise; ↓ with strain/breathiness)
    - loudness mean & variability
    - alpha ratio                (low vs high spectral energy balance)
    - Hammarberg index           (peak low- vs high-band energy)
    - voiced segments per second (speech-rate / fluency proxy)

ANALYSIS UNIT = within-subject change. Absolute voice values vary enormously
across people (vocal tract length, baseline pitch, mic gain), so the meaningful
quantity is each participant's PRE→POST delta and % change — NOT cross-person
absolute comparison. Both timepoints must use the same elicitation prompt and
the same microphone.

FULL VECTOR (persisted alongside the subset): raw clips are deleted after
analysis, so analyze_audio also returns all 88 functionals as `egemaps`
({feature name: float}) plus F0 median / 20th / 80th percentile by name. These
are computed from the SAME openSMILE row as the stress subset and never feed it,
so every pre-existing value is unchanged.

NO VOICED SPEECH (a muted microphone, silence): analyze_audio also returns `voiced_s`
(seconds of voiced speech) and `no_voiced_speech`. When openSMILE finds no voiced speech
at all it reports 0.0 for pitch, jitter, shimmer and HNR — not a measurement — so those
voiced-frame values and the arousal index are set to NaN (null in the saved JSON) and
the flag is set; loudness and the raw `egemaps` vector are left as measured. A clip with
any voiced speech keeps every value exactly as before.

CLI:
    python voice_features.py pre.wav post.wav
        → prints the PRE/POST values and their neutral change (no calmer/stress verdict:
          scoring.py decides what is read as calmer), writes voice_features.csv
          (the 88 functionals as trailing egemaps.<feature name> columns)

CSV rows are keyed by file + timepoint so they can join with your wav2vec2 /
Py-Feat per-participant, per-timepoint outputs later.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import opensmile
import pandas as pd
import soundfile as sf

HERE = Path(__file__).parent

# Friendly label → exact eGeMAPSv02 Functionals column name.
# (These names are fixed by the eGeMAPSv02 feature set.)
STRESS_FEATURES = {
    "F0_mean_semitone": "F0semitoneFrom27.5Hz_sma3nz_amean",
    "F0_variability": "F0semitoneFrom27.5Hz_sma3nz_stddevNorm",
    "jitter": "jitterLocal_sma3nz_amean",
    "shimmer_dB": "shimmerLocaldB_sma3nz_amean",
    "HNR_dB": "HNRdBACF_sma3nz_amean",
    "loudness_mean": "loudness_sma3_amean",
    "loudness_variability": "loudness_sma3_stddevNorm",
    "alpha_ratio": "alphaRatioV_sma3nz_amean",
    "hammarberg_index": "hammarbergIndexV_sma3nz_amean",
    "voiced_segments_per_sec": "VoicedSegmentsPerSec",
}

# F0 distribution percentiles (semitones re 27.5 Hz), surfaced by name next to the mean —
# the median is robust to the occasional octave error that drags the mean. Convenience
# copies of entries in the full vector; NOT part of the stress subset or the arousal index.
F0_PERCENTILE_FEATURES = {
    "F0_median_semitone": "F0semitoneFrom27.5Hz_sma3nz_percentile50.0",
    "F0_p20_semitone": "F0semitoneFrom27.5Hz_sma3nz_percentile20.0",
    "F0_p80_semitone": "F0semitoneFrom27.5Hz_sma3nz_percentile80.0",
}

# The openSMILE configuration _build_smile() runs, recorded next to the persisted full
# vector so a later reader knows exactly which 88 functionals the names refer to.
EGEMAPS_FEATURE_SET = "eGeMAPSv02 Functionals"

# Voiced-speech guard. With no voiced frame at all (a muted microphone, silence) openSMILE
# reports exactly 0.0 for every value it computes over voiced frames only — pitch, jitter,
# shimmer, HNR, the voiced-frame spectral balance — which is not a measurement (0.0 st is ~30
# semitones below any voice). Such a clip gets these blanked to NaN (null in the saved JSON)
# plus the arousal index built from them; loudness, the voiced-segment rate and the raw
# `egemaps` vector stay as measured. Any clip with voiced speech is untouched.
VOICED_RATE_COL = "VoicedSegmentsPerSec"
VOICED_LEN_COL = "MeanVoicedSegmentLengthSec"
VOICED_ONLY_KEYS = ("F0_mean_semitone", "F0_variability", "jitter", "shimmer_dB", "HNR_dB",
                    "alpha_ratio", "hammarberg_index", "vocal_arousal_index",
                    *F0_PERCENTILE_FEATURES)


# eGeMAPS features are sample-rate dependent (the SAME voice scores very differently at
# 16 kHz vs 48 kHz — e.g. loudness and HNR shift by tens of percent), so for a within-subject
# pre/post design every clip MUST be analyzed at one fixed rate. We pin openSMILE to 16 kHz
# and let it resample any input, matching the app's extract_audio_16k() path, so even the
# standalone CSV path can never mix rates between timepoints.
TARGET_SR = 16000


def _build_smile() -> opensmile.Smile:
    return opensmile.Smile(
        feature_set=opensmile.FeatureSet.eGeMAPSv02,
        feature_level=opensmile.FeatureLevel.Functionals,
        sampling_rate=TARGET_SR,
        resample=True,
    )


def extract_egemaps(path: str, smile: opensmile.Smile | None = None) -> pd.Series:
    """Return the full 88-feature eGeMAPSv02 Functionals vector for one file."""
    smile = smile or _build_smile()
    df = smile.process_file(path)
    return df.iloc[0]  # single row, indexed by the 88 feature names


def stress_subset(full: pd.Series) -> dict:
    """Pull the foregrounded stress features out of the full eGeMAPS vector."""
    out = {}
    for label, col in STRESS_FEATURES.items():
        out[label] = float(full[col]) if col in full.index else float("nan")
    return out


def egemaps_dict(full: pd.Series) -> dict:
    """The full eGeMAPS vector as a JSON-safe {feature name: float}, in openSMILE's order.

    openSMILE returns numpy float32, which json.dumps rejects, so each value is cast to a
    plain Python float — the same cast stress_subset() uses, so shared entries match it
    exactly. NaN stays float('nan'), exactly like the existing keys: the bridge's json.dumps
    writes it as a bare NaN token, app.run_outcomes' json.loads reads it back as NaN, and
    app._sanitize (recursive) turns it into null before the result JSON is persisted.
    """
    return {str(name): float(v) for name, v in full.items()}


# Approximate reference norms (adult conversational speech, sex-pooled) used to
# z-score features into ONE composite "vocal arousal" index. These are
# INTENTIONALLY rough: the valid research signal is the within-subject pre→post
# CHANGE, in which the reference mean cancels and the SD just sets each feature's
# relative weight. The absolute per-timepoint index is interpretive only.
#   feature: (ref_mean, ref_sd, orientation)   orientation +1 ⇒ higher = more arousal
_AROUSAL_NORMS = {
    "F0_mean_semitone": (30.0, 6.0, +1),   # higher pitch ⇒ more vocal-fold tension
    "jitter": (0.020, 0.012, +1),          # more pitch perturbation ⇒ less steady
    "shimmer_dB": (1.00, 0.50, +1),        # more amplitude perturbation ⇒ less steady
    "loudness_mean": (1.00, 0.60, +1),     # louder ⇒ more vocal effort
}


def vocal_arousal_index(stress: dict) -> float:
    """One composite 'vocal arousal' z-index from F0 + jitter + shimmer + loudness.

    Higher = more vocal arousal by construction. HNR and the spectral-balance features
    are deliberately EXCLUDED — their direction is ambiguous. The within-subject
    pre→post change is the meaningful quantity; the app's v2 scoring does not count
    this index or read it as calmer (only pitch is directional there).
    """
    zs = []
    for feat, (mu, sd, orient) in _AROUSAL_NORMS.items():
        v = stress.get(feat)
        if v is not None and np.isfinite(v) and sd > 0:
            zs.append(orient * (v - mu) / sd)
    return float(np.mean(zs)) if zs else float("nan")


def voiced_seconds(full: pd.Series, duration_s) -> float:
    """Seconds of voiced speech in the clip: VoicedSegmentsPerSec × duration_s ×
    MeanVoicedSegmentLengthSec (segments per second × seconds = voiced segments, × their mean
    length). NaN if any part is missing or non-finite. scoring._voiced_s rebuilds it the same
    way from a saved run, so runs saved before this key existed are checked too."""
    try:
        v = float(full[VOICED_RATE_COL]) * float(duration_s) * float(full[VOICED_LEN_COL])
    except (KeyError, TypeError, ValueError):
        return float("nan")
    return v if np.isfinite(v) else float("nan")


def has_voiced_speech(full: pd.Series, voiced_s: float) -> bool:
    """False when openSMILE found no voiced speech at all: no voiced segment (rate or mean length
    0 or non-finite — the latter is also a clip too short to analyse), or voiced_s 0. An unknown
    clip duration alone (voiced_s NaN) never blanks a clip that has voiced segments."""
    rate, seg = full.get(VOICED_RATE_COL), full.get(VOICED_LEN_COL)
    if rate is None or seg is None or not (np.isfinite(rate) and np.isfinite(seg)):
        return False
    return bool(rate > 0 and seg > 0 and not (np.isfinite(voiced_s) and voiced_s <= 0))


def analyze_audio(path: str, smile: opensmile.Smile | None = None) -> dict:
    full = extract_egemaps(path, smile)
    res = stress_subset(full)
    res["vocal_arousal_index"] = vocal_arousal_index(res)
    res["file"] = Path(path).name
    # Duration + sample rate OF THE WAV PASSED IN, for QC. Features are always computed at
    # TARGET_SR (openSMILE resamples). NOTE on provenance: when run as the standalone CLI,
    # `path` is the original recording, so sample_rate_hz IS the true source rate. In the
    # webapp path `path` is the already-extracted 16 kHz WAV, so this reads 16000 — the app
    # records the original clip's rate separately as voice_stress["source_sample_rate_hz"].
    try:
        info = sf.info(path)
        res["duration_s"] = round(info.duration, 2)
        res["sample_rate_hz"] = int(info.samplerate)
        res["egemaps_sr_hz"] = TARGET_SR
    except Exception:
        res["duration_s"] = float("nan")
        res["sample_rate_hz"] = None
        res["egemaps_sr_hz"] = TARGET_SR
    # ADDITIVE, after every pre-existing key (their values and the CLI CSV column order are
    # untouched): the complete functional vector. Raw clips are deleted after analysis, so
    # persisting it now is the only way to look at any other eGeMAPS feature later.
    for label, col in F0_PERCENTILE_FEATURES.items():
        res[label] = float(full[col]) if col in full.index else float("nan")
    res["egemaps_feature_set"] = EGEMAPS_FEATURE_SET
    res["egemaps"] = egemaps_dict(full)
    # ADDITIVE (after every key above): seconds of voiced speech, and the no-voiced-speech guard
    # (see VOICED_ONLY_KEYS). Only a clip with NO voiced speech has values blanked; a voiced clip,
    # however short, keeps every value exactly as before.
    res["voiced_s"] = voiced_seconds(full, res["duration_s"])
    res["no_voiced_speech"] = not has_voiced_speech(full, res["voiced_s"])
    if res["no_voiced_speech"]:
        for key in VOICED_ONLY_KEYS:
            res[key] = float("nan")
    return res


def _flatten_egemaps(row: dict) -> dict:
    """CSV form of an analyze_audio row: a cell can't hold the nested `egemaps` dict, so
    spread it into one numeric egemaps.<feature name> column per functional (the dot
    mirrors the JSON nesting), appended after every other column."""
    out = {k: v for k, v in row.items() if k != "egemaps"}
    out.update({f"egemaps.{name}": v for name, v in (row.get("egemaps") or {}).items()})
    return out


def compare(pre: dict, post: dict) -> pd.DataFrame:
    """Build a PRE/POST comparison table with delta and % change per feature — neutral numbers
    only, no calmer/stress direction (scoring.py is the one place that reads a direction)."""
    rows = []
    for label in STRESS_FEATURES:
        a, b = pre.get(label, float("nan")), post.get(label, float("nan"))
        delta = b - a if (np.isfinite(a) and np.isfinite(b)) else float("nan")
        pct = (delta / abs(a) * 100.0) if (np.isfinite(delta) and a != 0) else float("nan")
        rows.append({
            "feature": label,
            "pre": a,
            "post": b,
            "delta": delta,
            "pct_change": pct,
        })
    return pd.DataFrame(rows)


# ───────────────────────────── CLI ─────────────────────────────


def _print_timepoint(name: str, res: dict) -> None:
    print(f"\n── {name} ({res['file']}, {res['duration_s']}s) ──")
    for label in STRESS_FEATURES:
        print(f"  {label:24s} {res[label]:.4f}")
    print(f"  {'VOCAL AROUSAL INDEX':24s} {res['vocal_arousal_index']:+.4f}")
    print(f"  {'voiced speech (s)':24s} {res['voiced_s']:.2f}")
    if res["no_voiced_speech"]:
        print("  NO VOICED SPEECH FOUND — check the microphone. Pitch and voice-quality values are")
        print("  left blank (nan): there is no voice in this clip to measure.")


def main():
    ap = argparse.ArgumentParser(
        description="Acoustic stress markers from speech (openSMILE eGeMAPSv02)."
    )
    ap.add_argument("pre", help="PRE-massage speech file (wav, same prompt+mic as post)")
    ap.add_argument("post", nargs="?", help="POST-massage speech file")
    ap.add_argument("--participant", default="", help="participant ID for CSV keying")
    ap.add_argument("--csv", default=str(HERE / "voice_features.csv"), help="output CSV path")
    args = ap.parse_args()

    smile = _build_smile()

    pre = analyze_audio(args.pre, smile)
    pre["timepoint"] = "pre"
    pre["participant"] = args.participant
    _print_timepoint("PRE", pre)

    rows = [pre]
    if args.post:
        post = analyze_audio(args.post, smile)
        post["timepoint"] = "post"
        post["participant"] = args.participant
        rows.append(post)
        _print_timepoint("POST", post)

        d_idx = post["vocal_arousal_index"] - pre["vocal_arousal_index"]
        print(f"\n── COMPOSITE vocal arousal index: {pre['vocal_arousal_index']:+.3f} → "
              f"{post['vocal_arousal_index']:+.3f}   Δ={d_idx:+.3f} ──")

        table = compare(pre, post)
        print("\n── PRE → POST per-feature change (within-participant; values only) ──")
        print(f"  {'feature':24s} {'pre':>10s} {'post':>10s} {'Δ':>10s} {'%Δ':>9s}")
        for _, r in table.iterrows():
            print(f"  {r['feature']:24s} {r['pre']:10.4f} {r['post']:10.4f} "
                  f"{r['delta']:+10.4f} {r['pct_change']:+8.1f}%")
        print("\n  NOTE: interpret per-subject change, not absolute values. Requires the same")
        print("  elicitation prompt + microphone at both timepoints. N=1 is exploratory. This")
        print("  printout reads no direction as calmer; the app's report (scoring.py) does that.")

    df = pd.DataFrame([_flatten_egemaps(r) for r in rows])
    # De-identify the persisted CSV: don't write the raw filename (it can carry study IDs /
    # names / dates). It stays in the stdout summary above for the operator's reference only.
    df = df.drop(columns=["file"], errors="ignore")
    lead = [c for c in ["participant", "timepoint", "duration_s"] if c in df.columns]
    # added 2026-12: appended LAST, so every earlier column keeps its position
    added = [c for c in ("voiced_s", "no_voiced_speech") if c in df.columns]
    df = df[lead + [c for c in df.columns if c not in lead and c not in added] + added]
    df.to_csv(args.csv, index=False, encoding="utf-8")
    print(f"\nSaved → {args.csv}")


if __name__ == "__main__":
    sys.exit(main())
