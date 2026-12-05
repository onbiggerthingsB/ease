"""v2 PRE→POST scoring: one directional headline marker per channel, QC-aware.

Pure Python, standard library only, so the SAME scoring runs in every venv (.venv for the
Gradio app, .venv-outcomes / .venv-face for scripts and tests). Nothing here reads or
writes files; it only reads the stored timepoint dicts and returns plain numbers/strings.

WHY v2 (approved item 2). The v1 tally in app.py counts five voice features plus face
tension as six "channels", which over-weights voice (one recording → five votes) and gives
loudness / shimmer / HNR a calmer-direction they do not reliably have. v2 instead:

  * tallies exactly ONE headline marker per channel (one vote each, `of` = 2):
        face  → tension_au        "Brow/forehead composite" = (AU01 + AU04 + AU09) / 3
        voice → F0_mean_semitone  "Pitch"
    both with direction −1 (lower = calmer);
  * shows the other features as DESCRIPTORS: values and deltas only, never tallied, with no
    calmer/away direction and no yes/no "beyond noise" judgement;
  * refuses to give a direction when the comparison itself is untrustworthy (QC), or when
    the face composite sits at its floor at rest (nothing to relax).

VERDICTS (per channel)
    missing        — no usable value at PRE and/or POST (no clip / no face / no audio /
                     backend error / NaN)
    not_evaluable  — data present but the PRE↔POST comparison fails QC (see below)
    at_floor       — face only: composite < FACE_FLOOR at BOTH timepoints. HEURISTIC
                     threshold (not a validated floor): at silent rest there is almost no
                     brow activity, so a change cannot be read as relaxation.
    within_noise   — |delta| <= band
    toward / away  — beyond the band; toward if sign(delta) == direction, else away
Precedence: missing > not_evaluable > at_floor > within_noise/toward/away. One exception: a
voice clip that was analysed but has under VOICE_MIN_VOICED_S of voiced speech (a muted
microphone) is not_evaluable even though its pitch is null, so new runs (pitch saved as null)
and older runs (pitch saved as 0.0) read the same; no voice clip at all on a side stays missing.

QC (each check runs only on the timepoint(s) where its field is present and finite; the
pairwise checks — sample rate, PRE/POST ratios, pitch jump — need it at both. So old-format
runs that predate a field are scored without that check and are never falsely flagged)
    face  blocks: n_frames < FACE_MIN_FRAMES or det_rate < FACE_MIN_DET_RATE at either
                  timepoint; silent clip (face duration_s) under FACE_MIN_SILENT_S; face box at
                  the picture's edge (face_box_edge_frac) in more than FACE_EDGE_MAX_FRAC of frames
    face  warns : PRE/POST n_frames ratio > FACE_FRAMES_RATIO; speech detected in the
                  silent clip (silent_speech_flag); silent clip under FACE_SHORT_SILENT_S;
                  PRE/POST silent-clip length ratio > FACE_SILENT_RATIO; face at the edge in any frame
    voice blocks: under VOICE_MIN_VOICED_S seconds of voiced speech at either timepoint
                  ("no voiced speech found … — check the microphone"); source_sample_rate_hz
                  differs PRE vs POST; |delta F0| > VOICE_MAX_F0_JUMP semitones (skipped when a
                  side has too little voiced speech — that "jump" is only the missing pitch);
                  either duration_s < MIN_VOICE_S; PRE/POST duration ratio > VOICE_DUR_RATIO
    voice warns : under VOICE_WARN_VOICED_S seconds of voiced speech at either timepoint; the
                  second pitch tracker (SwiftF0, exploratory, added 2026-12) more than
                  SWIFTF0_GAP_WARN_ST semitones from openSMILE's median pitch at a timepoint
                  (swiftf0_opensmile_median_gap_st), a possible octave error: "read with care" only,
                  never a block, a verdict, a vote or a headline change
    Voiced time (_voiced_s) is read from what was saved, so older runs are checked too:
    voiced_s; else eGeMAPS VoicedSegmentsPerSec × duration_s × MeanVoicedSegmentLengthSec from
    the saved full vector; a saved pitch of exactly 0.0 (openSMILE's value with no voiced frame,
    before voice_features' guard) or the no_voiced_speech flag counts as none.

Bands are heuristic rule-of-thumb half-widths (no established MDC; same values as the
v1 report) pending the validation sub-study. MIN_VOICE_S and VOICE_DUR_RATIO mirror the
constants of the same name in app.py, and FACE_MIN_FRAMES / FACE_MIN_DET_RATE /
FACE_FRAMES_RATIO / VOICE_MAX_F0_JUMP mirror app.py's QC_* note thresholds (duplicated, not
imported, so this module stays dependency-free; test_scoring.py fails if they drift apart).

Numbers in QC reasons are printed with enough precision that a value just past a threshold
never reads as equal to it (e.g. 19.96 s, not "20 s, need at least 20 s").

timepoint_qc(entry, when) runs the blocking checks ONE timepoint can fail on its own (face frames
analysed, face found in enough frames, description clip long enough, voiced speech found) with the
same thresholds and words, so the app can say so on that timepoint's card — while the participant is
still there to re-record (e.g. a muted microphone) — instead of only when the report is generated.

Usage:
    from scoring import score_v2
    s = score_v2(state["baseline"], state["post"])
    s["tally"], s["headline"], s["qc"]
"""

from __future__ import annotations

import math

# v2-2026-12: same markers, bands and votes as v2-2026-10, plus the 2026-12 quality checks (voiced
# speech, silent-clip length, face at the picture's edge) — a pair can now be not evaluable where
# v2-2026-10 gave a verdict. No measured value changed.
SCORING_VERSION = "v2-2026-12"

# ── thresholds ──
FACE_FLOOR = 0.02          # heuristic: composite below this at PRE and POST = at floor
FACE_MIN_FRAMES = 10       # fewer analysed face frames than this = not evaluable
FACE_MIN_DET_RATE = 0.6    # face found in fewer than this fraction of sampled frames
FACE_FRAMES_RATIO = 2.0    # PRE/POST n_frames ratio above this = warning only
MIN_VOICE_S = 20.0         # mirrors app.MIN_VOICE_S
VOICE_DUR_RATIO = 2.0      # mirrors app.VOICE_DUR_RATIO
VOICE_MIN_VOICED_S = 2.0   # heuristic: less voiced speech than this (s) at a timepoint = not evaluable
VOICE_WARN_VOICED_S = 5.0  # heuristic: less than this = still scored, with a warning
SWIFTF0_GAP_WARN_ST = 1.0  # heuristic: SwiftF0 median more than this many semitones from openSMILE's
#                            (the second pitch tracker, exploratory) = warning only, never a block
_VOICED_RATE_COL = "VoicedSegmentsPerSec"          # eGeMAPS names in the saved full vector, to
_VOICED_LEN_COL = "MeanVoicedSegmentLengthSec"     # rebuild voiced time for runs before voiced_s
VOICE_MAX_F0_JUMP = 3.0    # |delta pitch| above this (semitones) is not a plausible calming change

_EPS = 1e-9                # float tolerance so a delta equal to the band counts as within it

VERDICTS = ("toward", "within_noise", "away", "at_floor", "not_evaluable", "missing")

# ── headline markers: exactly one per channel; the only things tallied ──
CHANNELS = {
    "face": {"key": "tension_au", "label": "Brow/forehead composite", "unit": "",
             "fmt": "{:+.3f}", "band": 0.05, "direction": -1},
    "voice": {"key": "F0_mean_semitone", "label": "Pitch", "unit": " st",
              "fmt": "{:+.2f}", "band": 0.5, "direction": -1},
}
_CHANNEL_ORDER = ("face", "voice")
_HEADLINE_UNIT = {"face": "", "voice": " semitones"}  # spelled out for plain sentences

# ── descriptors: shown, never tallied, no calmer/away direction ──
DESCRIPTORS = [
    {"key": "F0_variability", "channel": "voice", "label": "Pitch variability",
     "unit": "", "fmt": "{:+.3f}", "band": 0.05},
    {"key": "loudness_mean", "channel": "voice", "label": "Loudness",
     "unit": "", "fmt": "{:+.3f}", "band": 0.10},
    {"key": "shimmer_dB", "channel": "voice", "label": "Voice shimmer",
     "unit": " dB", "fmt": "{:+.3f}", "band": 0.20},
    {"key": "HNR_dB", "channel": "voice", "label": "Voice clarity (HNR)",
     "unit": " dB", "fmt": "{:+.2f}", "band": 1.0},
    {"key": "jitter", "channel": "voice", "label": "Voice jitter",
     "unit": "", "fmt": "{:+.4f}", "band": None},
    {"key": "AU01", "channel": "face", "label": "AU01 inner brow raise",
     "unit": "", "fmt": "{:+.3f}", "band": None},
    {"key": "AU04", "channel": "face", "label": "AU04 brow lowering",
     "unit": "", "fmt": "{:+.3f}", "band": None},
    {"key": "AU09", "channel": "face", "label": "AU09 nose wrinkle",
     "unit": "", "fmt": "{:+.3f}", "band": None},
]

_STATE_KEY = {"face": "face", "voice": "voice_stress"}
_STATUS_KEY = {"face": "face_status", "voice": "voice_status"}
_WHEN = (("before", 0), ("after", 1))


# ───────────────────────────── helpers ─────────────────────────────

def _num(x):
    """Finite float, or None for None / NaN / ±inf / non-numeric / bool."""
    if x is None or isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _block(tp, channel):
    """The channel's measurement dict at one timepoint, or None if absent / an error dict."""
    if not isinstance(tp, dict):
        return None
    blk = tp.get(_STATE_KEY[channel])
    if not isinstance(blk, dict) or not blk:
        return None
    if "error" in blk or "_backend_error" in blk:
        return None
    return blk


def _get(blk, key):
    return _num(blk.get(key)) if isinstance(blk, dict) else None


def _pair(blocks, key):
    """(pre, post) numeric values of `key`, each None if absent."""
    return _get(blocks[0], key), _get(blocks[1], key)


def _verdict(delta, band, direction):
    if abs(delta) <= band + _EPS:
        return "within_noise"
    return "toward" if (delta > 0) == (direction > 0) else "away"


def _khz(hz):
    return f"{hz / 1000:g}"


def _past(value, limit, decimals, spec="f", max_decimals=6):
    """`value` formatted with at least `decimals` digits, adding digits until it no longer
    prints the same as `limit` — so a reason never reads "60% … need at least 60%"."""
    d = decimals
    while True:
        out = format(value, f".{d}{spec}")
        if d >= max_decimals or out != format(limit, f".{d}{spec}"):
            return out
        d += 1


def _secs(s, limit=None):
    """Seconds for a reason: 1 dp, trailing zeros dropped ('12 s', '19.5 s'); when `limit`
    is given, more digits if needed so a just-short clip never prints as the limit."""
    if limit is not None and format(round(s, 1), "g") == format(limit, "g") and s != limit:
        return f"{_past(s, limit, 2).rstrip('0').rstrip('.')} s"
    return f"{round(s, 1):g} s"


def _sentence(msg):
    """Capitalise a reason fragment for stand-alone display in the QC list."""
    return msg[:1].upper() + msg[1:]


def _plain(fmt):
    """'{:+.3f}' → '{:.3f}' (magnitude format for plain sentences)."""
    return fmt.replace("+", "")


def _missing_reasons(channel, tps, blocks, pre, post):
    """Plain-language reasons the channel has no usable PRE/POST value."""
    what = "face" if channel == "face" else "voice"
    reasons = []
    for (when, i), val in zip(_WHEN, (pre, post)):
        if val is not None:
            continue
        tp = tps[i]
        if not isinstance(tp, dict) or not tp:
            reasons.append(f"no {when} capture")
            continue
        status = tp.get(_STATUS_KEY[channel])
        raw = tp.get(_STATE_KEY[channel])
        if blocks[i] is None:
            if isinstance(raw, dict) and ("error" in raw or "_backend_error" in raw):
                reasons.append(f"{what} analysis failed {when}")
            elif isinstance(status, str) and status and not status.startswith("ok"):
                reasons.append(f"no {what} data {when} ({status})")
            else:
                reasons.append(f"no {what} data {when}")
        else:
            label = CHANNELS[channel]["label"].lower()
            reasons.append(f"{label} not available {when}")
    return reasons


# ───────────────────────────── per-channel QC ─────────────────────────────

# face: the SILENT clip's length (face duration_s) and the face box at the picture's edge
# (face_box_edge_frac, see face_bridge.py); runs saved before these keys skip the checks
FACE_MIN_SILENT_S = 15.0    # silent clip shorter than this = not evaluable (protocol default ~20 s)
FACE_SHORT_SILENT_S = 18.0  # … shorter than this = warning only
FACE_SILENT_RATIO = 1.5     # PRE/POST silent-clip length ratio above this = warning only
FACE_EDGE_MAX_FRAC = 0.25   # face box at the picture's edge in more of the face frames = not
#                             evaluable; in any of them = warning only


def _face_qc(blocks, tps):
    """(blocking reasons, warnings) for the face channel. Blocks: too few face frames, a face in
    too few sampled frames, a silent clip under FACE_MIN_SILENT_S, the face at the picture's edge
    in more than FACE_EDGE_MAX_FRAC of its frames. Warns: frame counts or silent-clip lengths that
    differ a lot PRE vs POST, a silent clip under FACE_SHORT_SILENT_S, the face at the edge in any
    frame, speech in the silent clip. Each check skips a timepoint whose field is missing."""
    blocks_out, warns = [], []
    frames = _pair(blocks, "n_frames")
    for (when, _), n in zip(_WHEN, frames):
        if n is not None and n < FACE_MIN_FRAMES:
            blocks_out.append(f"too few face frames analysed {when} "
                              f"({_past(n, FACE_MIN_FRAMES, 0)}, need at least {FACE_MIN_FRAMES})")
    for (when, _), r in zip(_WHEN, _pair(blocks, "det_rate")):
        if r is not None and r < FACE_MIN_DET_RATE:
            blocks_out.append(f"face found in only {_past(r, FACE_MIN_DET_RATE, 0, '%')} of "
                              f"sampled frames {when} (need at least {FACE_MIN_DET_RATE:.0%})")
    if frames[0] is not None and frames[1] is not None:
        lo, hi = min(frames), max(frames)
        if lo > 0 and hi / lo > FACE_FRAMES_RATIO:
            warns.append(f"face frame counts differ a lot before vs after "
                         f"({frames[0]:.0f} vs {frames[1]:.0f}), so compare with care")
    dur = _pair(blocks, "duration_s")
    for (when, _), d in zip(_WHEN, dur):
        if d is not None and d < FACE_MIN_SILENT_S:
            blocks_out.append(f"silent clip too short {when} "
                              f"({_secs(d, FACE_MIN_SILENT_S)}, need at least {FACE_MIN_SILENT_S:g} s)")
        elif d is not None and d < FACE_SHORT_SILENT_S:
            warns.append(f"silent clip a bit short {when} "
                         f"({_secs(d, FACE_SHORT_SILENT_S)}, aim for at least {FACE_SHORT_SILENT_S:g} s)")
    if dur[0] is not None and dur[1] is not None:
        lo, hi = min(dur), max(dur)
        if lo > 0 and hi / lo > FACE_SILENT_RATIO:
            warns.append(f"silent clips differ a lot in length before vs after "
                         f"({_secs(dur[0])} vs {_secs(dur[1])}), so compare with care")
    for (when, _), f in zip(_WHEN, _pair(blocks, "face_box_edge_frac")):
        if f is not None and f > FACE_EDGE_MAX_FRAC:
            blocks_out.append(f"face partly outside the picture in {_past(f, FACE_EDGE_MAX_FRAC, 0, '%')} of "
                              f"frames {when} (allowed up to {FACE_EDGE_MAX_FRAC:.0%}); re-record with the "
                              f"whole face in view")
        elif f is not None and f > 0:
            warns.append(f"face partly outside the picture in {_past(f, 0.0, 0, '%')} of frames {when}, "
                         f"and a face cut off at the edge can distort brow/forehead readings")
    for (when, i) in _WHEN:
        tp = tps[i]
        if isinstance(tp, dict) and tp.get("silent_speech_flag") is True:
            warns.append(f"speech detected in the silent clip {when}, and "
                         f"talking can distort brow/forehead readings")
    return blocks_out, warns


def _voice_qc(blocks, pre, post):
    """(blocking reasons, warnings) for the voice channel (pre/post = pitch values, may be None).

    Voiced speech (_voiced_s) is checked first: under VOICE_MIN_VOICED_S at a timepoint blocks
    (a muted microphone or silence — there is no pitch to compare), under VOICE_WARN_VOICED_S
    warns. A side under VOICE_MIN_VOICED_S also skips the pitch-jump check, whose "jump" would
    only be the missing pitch (older runs saved it as 0.0, ~30 semitones below any voice). A
    tracker gap (SwiftF0 vs openSMILE median) over SWIFTF0_GAP_WARN_ST at a timepoint warns."""
    out, warns = [], []
    voiced = [_voiced_s(blk) for blk in blocks]
    for (when, _), v in zip(_WHEN, voiced):
        if v is None:
            continue
        if v < VOICE_MIN_VOICED_S and round(v, 1) <= 0:      # none, or a click that prints as 0 s
            out.append(f"no voiced speech found {when} (check the microphone)")
        elif v < VOICE_MIN_VOICED_S:
            out.append(f"only {_secs(v, VOICE_MIN_VOICED_S)} of voiced speech found {when} "
                       f"(need at least {VOICE_MIN_VOICED_S:g} s; check the microphone)")
        elif v < VOICE_WARN_VOICED_S:
            warns.append(f"only {_secs(v, VOICE_WARN_VOICED_S)} of voiced speech {when}, "
                         f"so the pitch rests on very little speech")
    # The second pitch tracker (SwiftF0) against openSMILE's median pitch: a warning only, so it can
    # never block, change a verdict, a vote or the headline. Skipped where the gap was not recorded
    # (older runs, SwiftF0 could not run, no voiced speech: then it is null / NaN, read through
    # blank_unvoiced as everywhere else).
    gaps = _pair(tuple(blank_unvoiced(blk) for blk in blocks), "swiftf0_opensmile_median_gap_st")
    for (when, _), gap in zip(_WHEN, gaps):
        if gap is not None and abs(gap) > SWIFTF0_GAP_WARN_ST + _EPS:
            warns.append(f"the two pitch trackers disagree {when}: SwiftF0's median pitch is "
                         f"{_past(abs(gap), SWIFTF0_GAP_WARN_ST, 2)} semitones "
                         f"{'above' if gap > 0 else 'below'} openSMILE's (more than "
                         f"{SWIFTF0_GAP_WARN_ST:g}), which can mean an octave error in one of them, so "
                         f"read the pitch with care (SwiftF0 is exploratory and not part of any verdict)")
    unvoiced = any(v is not None and v < VOICE_MIN_VOICED_S for v in voiced)
    sr = _pair(blocks, "source_sample_rate_hz")
    if sr[0] is not None and sr[1] is not None and abs(sr[0] - sr[1]) > 0.5:
        out.append(f"different recording settings before and after "
                   f"({_khz(sr[0])} vs {_khz(sr[1])} kHz)")
    if (not unvoiced and pre is not None and post is not None
            and abs(post - pre) > VOICE_MAX_F0_JUMP + _EPS):
        out.append(f"pitch jumped {_past(abs(post - pre), VOICE_MAX_F0_JUMP, 2)} semitones, "
                   f"more than a plausible "
                   f"calming change (limit {VOICE_MAX_F0_JUMP:g} semitones), so likely a "
                   f"recording or pitch-tracking artefact")
    dur = _pair(blocks, "duration_s")
    for (when, _), d in zip(_WHEN, dur):
        if d is not None and d < MIN_VOICE_S:
            out.append(f"description clip too short {when} "
                       f"({_secs(d, MIN_VOICE_S)}, need at least {MIN_VOICE_S:g} s)")
    if dur[0] is not None and dur[1] is not None:
        lo, hi = min(dur), max(dur)
        if lo > 0 and hi / lo > VOICE_DUR_RATIO:
            out.append(f"description clips differ a lot in length before vs after "
                       f"({_secs(dur[0])} vs {_secs(dur[1])})")
    return out, warns


def _voiced_s(blk):
    """Seconds of voiced speech at one timepoint, from what was saved; None if it can't be told.

    In order: 0.0 when the analyzer flagged no_voiced_speech or the saved pitch is exactly 0.0
    (openSMILE's value when it finds no voiced frame — runs saved before voice_features' guard);
    else voiced_s when recorded; else rebuilt as voice_features does it, VoicedSegmentsPerSec ×
    duration_s × MeanVoicedSegmentLengthSec from the saved eGeMAPS vector. So the check also
    applies to runs saved before voiced_s existed."""
    if not isinstance(blk, dict):
        return None
    if blk.get("no_voiced_speech") is True or _get(blk, "F0_mean_semitone") == 0.0:
        return 0.0
    v = _get(blk, "voiced_s")
    eg = blk.get("egemaps")
    if v is None and isinstance(eg, dict):
        rate, seg = _num(eg.get(_VOICED_RATE_COL)), _num(eg.get(_VOICED_LEN_COL))
        dur = _get(blk, "duration_s")
        if rate is not None and dur is not None and seg is not None:
            v = rate * dur * seg
    return v


# The voice values that exist only where there is voiced speech — the same keys as
# voice_features.VOICED_ONLY_KEYS (test_voice_features_synthetic fails if they drift apart; that
# module needs openSMILE, so it is not imported here). voice_features stores them as NaN for a clip
# with no voiced speech; an older run stored them as 0.0 (openSMILE's value then). blank_unvoiced()
# reads such an older run the way the current analyzer stores it, so the report, the CSV and the
# merged table never show a 0.0 pitch / jitter / shimmer / HNR, or a change from it.
VOICED_ONLY_KEYS = ("F0_mean_semitone", "F0_variability", "jitter", "shimmer_dB", "HNR_dB",
                    "alpha_ratio", "hammarberg_index", "vocal_arousal_index",
                    "F0_median_semitone", "F0_p20_semitone", "F0_p80_semitone",
                    # the second pitch tracker's pitch values (SwiftF0, 2026-12); its voiced time stays
                    "swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
                    "swiftf0_opensmile_median_gap_st")


def blank_unvoiced(voice):
    """`voice` with every VOICED_ONLY_KEYS value set to None and no_voiced_speech True when it has
    no voiced speech (_voiced_s == 0: flagged, or an older run's pitch of exactly 0.0) — a new dict,
    the saved one is never changed; _voiced_s still reads it as none. Any other input (a voiced
    clip, an error dict, None) is returned as it is."""
    if not isinstance(voice, dict) or "error" in voice or _voiced_s(voice) != 0:
        return voice
    out = {k: (None if k in VOICED_ONLY_KEYS else v) for k, v in voice.items()}
    out["no_voiced_speech"] = True
    return out


# ───────────────────────────── channel scoring ─────────────────────────────

def _score_channel(channel, b, p):
    spec = CHANNELS[channel]
    tps = (b, p)
    blocks = (_block(b, channel), _block(p, channel))
    pre, post = _pair(blocks, spec["key"])
    delta = (post - pre) if (pre is not None and post is not None) else None
    out = {"key": spec["key"], "label": spec["label"], "unit": spec["unit"],
           "fmt": spec["fmt"], "pre": pre, "post": post, "delta": delta,
           "band": spec["band"], "direction": spec["direction"],
           "verdict": None, "reasons": []}
    qc = []
    # A muted / silent description clip was analysed but has no pitch (saved as NaN → null): not
    # "missing" but not evaluable, with _voice_qc's microphone reason — as for older runs, whose
    # 0.0 pitch is a number and reaches _voice_qc anyway. No clip at all on a side stays missing.
    muted = (channel == "voice" and None not in blocks
             and any(v is not None and v < VOICE_MIN_VOICED_S for v in map(_voiced_s, blocks)))

    if delta is None and not muted:
        out["verdict"] = "missing"
        out["reasons"] = _missing_reasons(channel, tps, blocks, pre, post)
        return out, qc

    if channel == "face":
        blocking, warns = _face_qc(blocks, tps)
    else:
        blocking, warns = _voice_qc(blocks, pre, post)
    qc += [{"channel": channel, "severity": "blocks", "message": _sentence(m)} for m in blocking]
    qc += [{"channel": channel, "severity": "warns", "message": _sentence(m)} for m in warns]

    if blocking:
        out["verdict"] = "not_evaluable"
        out["reasons"] = blocking
    elif channel == "face" and pre < FACE_FLOOR and post < FACE_FLOOR:
        out["verdict"] = "at_floor"
        out["reasons"] = [f"brow/forehead composite is below {FACE_FLOOR:g} both before and "
                          f"after (heuristic floor): at rest there is almost no brow activity "
                          f"to relax, so a change is not interpretable"]
    else:
        out["verdict"] = _verdict(delta, spec["band"], spec["direction"])
    return out, qc


def _descriptors(b, p, channels):
    """Descriptor values only: before, after, change (and the rule-of-thumb band, for scale).
    No yes/no "beyond noise" judgement — a descriptor is described, never assessed — so the
    channel verdicts in `channels` don't change anything here."""
    out = []
    for d in DESCRIPTORS:
        ch = d["channel"]
        blocks = (_block(b, ch), _block(p, ch))
        if ch == "voice":   # an older muted run's 0.0 values are no values (blank_unvoiced)
            blocks = tuple(blank_unvoiced(blk) for blk in blocks)
        pre, post = _pair(blocks, d["key"])
        delta = (post - pre) if (pre is not None and post is not None) else None
        out.append({"key": d["key"], "channel": ch, "label": d["label"], "unit": d["unit"],
                    "fmt": d["fmt"], "pre": pre, "post": post, "delta": delta,
                    "band": d["band"]})
    return out


def _headline(channel, c):
    """One plain-English sentence for a scored channel. The band is named for what it is — a
    rule-of-thumb band in the channel's own unit (±0.05 face, ±0.5 st voice), not an established
    measurement-noise limit — and a change past it prints with enough digits (_past) that it never
    reads as equal to it (−0.503 st is "0.503", not "0.50 … beyond ±0.5")."""
    name = "Face" if channel == "face" else "Voice"
    what = c["label"][0].lower() + c["label"][1:]
    unit = _HEADLINE_UNIT[channel]
    mag = _plain(c["fmt"])
    v = c["verdict"]
    if v == "missing":
        why = "; ".join(c["reasons"]) or "no data"
        return f"{name}: no result. {_sentence(why)}."
    if v == "not_evaluable":
        return f"{name}: not evaluable. {_sentence('; '.join(c['reasons']))}."
    if v == "at_floor":
        return f"{name}: {what} is at its floor at rest, so it cannot be interpreted."
    delta = c["delta"]
    band = f"±{c['band']:g}{c['unit']} rule-of-thumb band"
    if v == "within_noise":
        shown = mag.format(abs(delta))
    else:   # past the band: digits until it no longer prints as the band
        shown = _past(abs(delta), c["band"], len(mag.format(0.0).partition(".")[2]))
    if delta == 0 or not shown.strip("0."):   # prints as zero at this precision → "unchanged"
        change = f"{what} unchanged"
    else:
        change = f"{what} {shown}{unit} {'higher' if delta > 0 else 'lower'}"
    if v == "within_noise":
        return f"{name}: {change}, within the {band} (no clear change)."
    side = "toward calmer" if v == "toward" else "away from calmer"
    return f"{name}: {change}, beyond the {band} ({side})."


# ───────────────────────────── public API ─────────────────────────────

def timepoint_qc(entry, when: str = "before") -> list:
    """The v2 blocking checks that ONE timepoint already fails on its own, as
    [{"channel", "severity": "blocks", "message"}] — exactly score_v2's own messages for that
    timepoint (same functions, same thresholds), with `when` ("before" / "after") in them:
      face   fewer than FACE_MIN_FRAMES frames analysed; a face in under FACE_MIN_DET_RATE of the
             sampled frames; a silent clip shorter than FACE_MIN_SILENT_S; the face partly outside
             the picture in more than FACE_EDGE_MAX_FRAC of its frames (each only when the
             capture recorded the field: duration_s / face_box_edge_frac are newer)
      voice  under VOICE_MIN_VOICED_S of voiced speech ("no voiced speech found … — check the
             microphone": a muted mic shows right after capture, while the participant can
             re-record); a description clip shorter than MIN_VOICE_S
    A capture that fails one is not scored, whatever the other timepoint looks like. The pairwise
    checks (recording settings, pitch jump, length / frame-count ratios) need both timepoints and
    stay with score_v2, and so do warnings (e.g. under VOICE_WARN_VOICED_S of voiced speech, or a
    face near the picture's edge in a few frames): only blocks are returned. [] for a missing /
    errored channel (that has its own status)."""
    i = 0 if when == "before" else 1
    tps = (entry, None) if i == 0 else (None, entry)
    out = []
    for ch in _CHANNEL_ORDER:
        blocks = (_block(entry, ch), None) if i == 0 else (None, _block(entry, ch))
        if blocks[i] is None:
            continue
        msgs = _face_qc(blocks, tps)[0] if ch == "face" else _voice_qc(blocks, None, None)[0]
        out += [{"channel": ch, "severity": "blocks", "message": _sentence(m)} for m in msgs]
    return out


def score_v2(b, p) -> dict:
    """Score one PRE→POST pair with the v2 rules.

    `b` / `p` are the stored timepoint dicts exactly as app.py keeps them in
    state["baseline"] / state["post"] (keys "face", "voice_stress", "face_status",
    "voice_status", "silent_speech_flag", ...). Either may be None/{} (not captured).
    Never raises on missing, NaN, error or old-format data. See the module docstring for
    the returned structure and rules.
    """
    channels, qc = {}, []
    for ch in _CHANNEL_ORDER:
        channels[ch], ch_qc = _score_channel(ch, b, p)
        qc += ch_qc
    tally = {v: 0 for v in VERDICTS}
    for ch in _CHANNEL_ORDER:
        tally[channels[ch]["verdict"]] += 1
    tally["of"] = len(_CHANNEL_ORDER)
    return {
        "scoring_version": SCORING_VERSION,
        "channels": channels,
        "descriptors": _descriptors(b, p, channels),
        "tally": tally,
        "headline": [_headline(ch, channels[ch]) for ch in _CHANNEL_ORDER],
        "qc": qc,
    }
