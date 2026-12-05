"""Plain-language metadata for the EASE objective markers.

Shared by the in-app Δ report (app.py) and the paper-figure generator (make_figures.py)
so the labels, the "which way is calmer" direction, and the plain-English meanings are
identical everywhere a human reads them. The goal is that a non-specialist can look at a
result and immediately know WHAT the marker is and WHICH direction means "calmer".

`direction`: +1 means a HIGHER value = more relaxed/calmer; -1 means a LOWER value = calmer.
`key`: the field name inside result.json `face{}` / `voice_stress{}` and the export CSV.
`col`: the column name after join_outcomes.load_emotion_json (face_* for face, va_* for voice).
"""

MARKERS = [
    # FACE — OpenFace 3.0 action units (uncalibrated 0–1 occurrence scores, not intensities).
    # The only face marker is tension_au = (AU01+AU04+AU09)/3, an EXPLORATORY brow/forehead
    # composite — not a validated relaxation marker: at silent rest AU04/AU09 sit at the floor,
    # so it mostly reflects AU01 (inner-brow raise). Lower is read as calmer. The smile composite
    # ("smile − tension" / Duchenne) is dropped — at silent rest there is no smile, so it floors
    # near 0 and only adds noise.
    {"key": "tension_au",  "channel": "face",  "label": "Facial tension (brow)",
     "direction": -1, "unit": "",
     "plain": "exploratory brow/forehead composite (AU occurrence scores, 0–1) — at rest it mostly "
              "reflects the inner-brow raise (AU1); lower is read as a more relaxed face"},
    # VOICE — openSMILE / eGeMAPS acoustics
    {"key": "F0_mean_semitone", "channel": "voice", "label": "Voice pitch",
     "direction": -1, "unit": " st",
     "plain": "average pitch — lower pitch often goes with feeling calmer"},
    {"key": "F0_variability",   "channel": "voice", "label": "Pitch steadiness",
     "direction": -1, "unit": "",
     "plain": "how much the pitch jumps around — lower means a steadier voice"},
    {"key": "loudness_mean",    "channel": "voice", "label": "Loudness",
     "direction": -1, "unit": "",
     "plain": "vocal effort / loudness — lower means less effortful, calmer speech"},
    {"key": "shimmer_dB",       "channel": "voice", "label": "Voice shimmer",
     "direction": -1, "unit": " dB",
     "plain": "loudness wobble cycle-to-cycle — lower means a steadier voice"},
    {"key": "HNR_dB",           "channel": "voice", "label": "Voice clarity (HNR)",
     "direction": +1, "unit": " dB",
     "plain": "harmonics-to-noise ratio — higher means a clearer voice with less strain"},
    {"key": "jitter",           "channel": "voice", "label": "Voice jitter",
     "direction": -1, "unit": "",
     "plain": "pitch-period wobble — lower means a steadier voice"},
    {"key": "vocal_arousal_index", "channel": "voice", "label": "Overall vocal arousal",
     "direction": -1, "unit": "",
     "plain": "a combined index of vocal arousal — lower means calmer-sounding speech"},
]

# Markers shown by default in the headline readout (the most interpretable few), so a reader
# isn't flooded. The full set is still available in the detail table / figures.
HEADLINE_KEYS = ["tension_au", "F0_mean_semitone", "loudness_mean", "HNR_dB"]

_BY_KEY = {m["key"]: m for m in MARKERS}


def meta(key: str) -> dict:
    return _BY_KEY[key]


def join_column(key: str) -> str:
    """Column name for this marker after join_outcomes.load_emotion_json()."""
    m = _BY_KEY[key]
    return ("face_" if m["channel"] == "face" else "va_") + key


def result_value(result: dict, key: str):
    """Pull a marker's raw value out of a result.json payload (face{} or voice_stress{})."""
    m = _BY_KEY[key]
    block = result.get("face") if m["channel"] == "face" else result.get("voice_stress")
    if not isinstance(block, dict) or "error" in block:
        return None
    v = block.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def calmer_direction_word(key: str) -> str:
    """'lower' or 'higher' — the direction of this marker that means calmer."""
    return "higher" if _BY_KEY[key]["direction"] > 0 else "lower"


def moved_toward_calm(key: str, pre, post) -> bool | None:
    """True if post moved in the calmer direction vs pre, False if away, None if unknown."""
    try:
        d = (float(post) - float(pre)) * _BY_KEY[key]["direction"]
    except (TypeError, ValueError):
        return None
    if abs(float(post) - float(pre)) < 1e-12:
        return None
    return d > 0
