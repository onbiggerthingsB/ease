"""The in-app report's scoring-v2 decisions as table columns (standard library only).

Shared by app.export_csv (the de-identified CSV: on the Δ row) and join_outcomes (the merged
table: on both rows of a pre/post pair), so a group analysis sees the SAME decisions the report
made and can leave out a pair the report refused to score (too-short clip, length ratio, different
recording settings, too few face frames, ...).

    V2_COLS             scoring_version · face_v2_verdict · voice_v2_verdict · v2_qc_blocks · v2_qc_warnings
    v2_columns(b, p)    those columns from scoring.score_v2(b, p), called exactly as app.report_view does
    arousal_delta_ok(pre_voice, post_voice)
                        False when the vocal_arousal_index Δ would compare unlike things (below)
    arousal_index_delta(pre_voice, post_voice)
                        that Δ (post − pre), or None when it is not ok / a value is missing

vocal_arousal_index averages the z-scores of whichever of its components are finite
(voice_features._AROUSAL_NORMS). When a component is finite on one side only, the two indexes
average different sets and their difference moves with no real change, so that Δ is left blank.
"""

import math

import scoring

V2_COLS = ["scoring_version", "face_v2_verdict", "voice_v2_verdict", "v2_qc_blocks", "v2_qc_warnings"]
QC_SEP = " | "  # between QC messages in one cell (each message is one plain sentence)

# The components of voice_features.vocal_arousal_index, in _AROUSAL_NORMS order. Mirrored, not
# imported: voice_features needs openSMILE, which the app's main venv does not have.
# test_join_outcomes.py (.venv-outcomes) fails if the two ever drift apart.
AROUSAL_COMPONENTS = ("F0_mean_semitone", "jitter", "shimmer_dB", "loudness_mean")


def v2_columns(b, p) -> dict:
    """{column: text} for one PRE→POST pair: the scoring version, each channel's v2 verdict
    (toward / within_noise / away / at_floor / not_evaluable / missing), and the QC messages that
    block a channel / ask to read it with care, each prefixed with its channel."""
    s2 = scoring.score_v2(b, p)

    def _qc(severity):
        return QC_SEP.join(f"{q['channel']}: {q['message']}" for q in s2["qc"] if q["severity"] == severity)

    return {"scoring_version": s2["scoring_version"],
            "face_v2_verdict": s2["channels"]["face"]["verdict"],
            "voice_v2_verdict": s2["channels"]["voice"]["verdict"],
            "v2_qc_blocks": _qc("blocks"),
            "v2_qc_warnings": _qc("warns")}


def _finite(x) -> bool:
    if x is None or isinstance(x, bool):
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def arousal_components(voice) -> frozenset:
    """The arousal-index components that are finite in one timepoint's voice dict."""
    if not isinstance(voice, dict) or "error" in voice:
        return frozenset()
    return frozenset(k for k in AROUSAL_COMPONENTS if _finite(voice.get(k)))


def arousal_delta_ok(pre_voice, post_voice) -> bool:
    """True when the pre and post arousal indexes average the same set of components."""
    return arousal_components(pre_voice) == arousal_components(post_voice)


def arousal_index_delta(pre_voice, post_voice):
    """post − pre vocal_arousal_index, or None when either index is missing / non-finite or the
    two average different components (arousal_delta_ok)."""
    if not arousal_delta_ok(pre_voice, post_voice) or not arousal_components(pre_voice):
        return None
    a, b = pre_voice.get("vocal_arousal_index"), post_voice.get("vocal_arousal_index")
    return float(b) - float(a) if (_finite(a) and _finite(b)) else None
