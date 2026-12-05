"""Plain-language metadata for the EASE objective markers, aligned with scoring.py (v2).

scoring.py is the source of truth for what is read as "calmer": exactly ONE directional marker
per channel — the face's brow/forehead composite and the voice's pitch, both lower = calmer.
Every other marker is TWO-SIDED (direction None): its change is described, never read as calmer
or not. Labels match scoring.py's. Neither the app's report nor make_figures.py imports this
module (both read scoring.py directly); it is kept as a plain-language reference, and
test_report.py fails if it drifts from scoring.py.

`direction`: -1 means a LOWER value is read as calmer (+1 would mean higher); None = two-sided.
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
    {"key": "tension_au",  "channel": "face",  "label": "Brow/forehead composite",
     "direction": -1, "unit": "",
     "plain": "exploratory brow/forehead composite (AU occurrence scores, 0–1) — at rest it mostly "
              "reflects the inner-brow raise (AU1); lower is read as a more relaxed face"},
    # VOICE — openSMILE / eGeMAPS acoustics. Only pitch is directional.
    {"key": "F0_mean_semitone", "channel": "voice", "label": "Pitch",
     "direction": -1, "unit": " st",
     "plain": "average pitch — lower is read as calmer"},
    {"key": "F0_variability",   "channel": "voice", "label": "Pitch variability",
     "direction": None, "unit": "",
     "plain": "how much the pitch moves around — two-sided: a change is described, not read as calmer or not"},
    {"key": "loudness_mean",    "channel": "voice", "label": "Loudness",
     "direction": None, "unit": "",
     "plain": "how loud the speech is — two-sided: a change is described, not read as calmer or not"},
    {"key": "shimmer_dB",       "channel": "voice", "label": "Voice shimmer",
     "direction": None, "unit": " dB",
     "plain": "loudness wobble from one cycle to the next — two-sided: described, not read as calmer or not"},
    {"key": "HNR_dB",           "channel": "voice", "label": "Voice clarity (HNR)",
     "direction": None, "unit": " dB",
     "plain": "harmonics-to-noise ratio — two-sided: described, not read as calmer or not"},
    {"key": "jitter",           "channel": "voice", "label": "Voice jitter",
     "direction": None, "unit": "",
     "plain": "pitch-period wobble from one cycle to the next — two-sided: described, not read as calmer or not"},
    {"key": "vocal_arousal_index", "channel": "voice", "label": "Overall vocal arousal",
     "direction": None, "unit": "",
     "plain": "a combined index of pitch, jitter, shimmer and loudness — not scored in v2; "
              "two-sided: described, not read as calmer or not"},
]

# The headline markers: exactly scoring.py's one-per-channel pair (face, then voice).
HEADLINE_KEYS = ["tension_au", "F0_mean_semitone"]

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


def calmer_direction_word(key: str) -> str | None:
    """'lower' or 'higher' — the direction read as calmer — for a directional (headline) marker;
    None for a two-sided marker, which has no calmer direction."""
    d = _BY_KEY[key]["direction"]
    if d is None:
        return None
    return "higher" if d > 0 else "lower"
