"""Verification for scoring.py — the v2 PRE→POST scoring (one vote per channel, QC-aware).

Pure standard library (like scoring.py), so it runs in any venv. Builds PRE/POST timepoint
dicts shaped exactly like app.py's state["baseline"] / state["post"] and checks: every
verdict state for each channel; descriptors are shown but never tallied; the tally sums to
2; old-format runs (no n_frames / det_rate / source_sample_rate_hz) score with no crash and
no QC; the 44.1-vs-48 kHz case with a large pitch jump is not evaluable with both reasons;
NaN / None handling; the input is not mutated; the result is strict-JSON serialisable;
QC reasons never print a just-past value as equal to its threshold; and the DRIFT GUARD —
scoring.py's noise bands and QC thresholds equal app.py's constants (app.py is parsed with
ast, never imported, so this needs no gradio).

Run:  .venv/bin/python test_scoring.py      (any venv's python works; the smoke suite uses .venv)
"""

import ast
import copy
import json
import re
import sys
from pathlib import Path

import scoring
from scoring import score_v2

NAN = float("nan")


def _tp(tension=0.30, f0=30.0, n_frames=20, det_rate=None, sr=None, dur=60.0,
        face=True, voice=True, face_status="ok", voice_status="ok", speech=False,
        au=(0.30, 0.30, 0.30), f0v=0.30, loud=0.80, shim=1.20, hnr=10.0, jit=0.02,
        fdur=None, edge=None):
    """One stored timepoint dict as app.py keeps it (new-format fields only when given).
    fdur = the SILENT clip's length (face duration_s); edge = face_box_edge_frac."""
    f = None
    if face:
        f = {"AU01": au[0], "AU04": au[1], "AU06": 0.1, "AU09": au[2], "AU12": 0.1,
             "duchenne": 0.1, "tension_au": tension, "face_score": 0.1 - (tension or 0.0),
             "duchenne_std": 0.05}
        if n_frames is not None:
            f["n_frames"] = n_frames
        if det_rate is not None:
            f["det_rate"] = det_rate
        if fdur is not None:
            f["duration_s"] = fdur
        if edge is not None:
            f["face_box_edge_frac"] = edge
    v = None
    if voice:
        v = {"F0_mean_semitone": f0, "F0_variability": f0v, "loudness_mean": loud,
             "shimmer_dB": shim, "HNR_dB": hnr, "jitter": jit,
             "vocal_arousal_index": -0.2}
        if dur is not None:
            v["duration_s"] = dur
        if sr is not None:
            v["source_sample_rate_hz"] = sr
    return {"face": f, "face_score": None if f is None else f["face_score"],
            "voice_stress": v, "face_status": face_status if face else "no face",
            "voice_status": voice_status if voice else "no audio",
            "silent_speech_flag": speech, "audio_missing": not voice,
            "participant": "P00", "time": "t"}


def _v(res, ch):
    return res["channels"][ch]["verdict"]


def _app_constants():
    """(module-level numeric constants, {result key: v1 noise band}) read from app.py's source.

    The bands come from the add(label, tier, kind, direction, b.get(KEY), p.get(KEY), unit,
    fmt, NOISE, ...) calls in app._convergence_signals — the v1 tally the report keeps for
    comparison — so a band edited on either side shows up here."""
    tree = ast.parse((Path(scoring.__file__).parent / "app.py").read_text(encoding="utf-8"))
    consts = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)):
            try:
                val = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                consts[node.targets[0].id] = val
    bands = {}
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_convergence_signals")
    for call in ast.walk(fn):
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "add"
                and len(call.args) >= 9 and isinstance(call.args[4], ast.Call) and call.args[4].args):
            key = ast.literal_eval(call.args[4].args[0])
            bands[key] = ast.literal_eval(call.args[8])
    return consts, bands


def _numbers(text):
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]


def _tally_ok(res):
    t = res["tally"]
    return (t["of"] == 2
            and sum(t[k] for k in scoring.VERDICTS) == 2
            and set(t) == set(scoring.VERDICTS) | {"of"})


def main() -> int:
    ok = True
    checks = []

    # ── contract shape ──
    r = score_v2(_tp(tension=0.30, f0=30.0), _tp(tension=0.10, f0=28.8))
    checks.append(("scoring_version == v2-2026-10", r["scoring_version"] == "v2-2026-10"))
    checks.append(("top-level keys exact",
                   set(r) == {"scoring_version", "channels", "descriptors", "tally", "headline", "qc"}))
    checks.append(("exactly two channels: face, voice", list(r["channels"]) == ["face", "voice"]))
    chan_keys = {"key", "label", "unit", "fmt", "pre", "post", "delta", "band", "direction",
                 "verdict", "reasons"}
    checks.append(("channel dict keys exact", all(set(c) == chan_keys for c in r["channels"].values())))
    fc, vc = r["channels"]["face"], r["channels"]["voice"]
    checks.append(("face headline marker spec",
                   (fc["key"], fc["label"], fc["unit"], fc["fmt"], fc["band"], fc["direction"])
                   == ("tension_au", "Brow/forehead composite", "", "{:+.3f}", 0.05, -1)))
    checks.append(("voice headline marker spec",
                   (vc["key"], vc["label"], vc["unit"], vc["fmt"], vc["band"], vc["direction"])
                   == ("F0_mean_semitone", "Pitch", " st", "{:+.2f}", 0.5, -1)))
    checks.append(("face pre/post/delta values",
                   fc["pre"] == 0.30 and fc["post"] == 0.10 and abs(fc["delta"] + 0.20) < 1e-12))
    checks.append(("headline: 2 sentences, face first",
                   len(r["headline"]) == 2 and r["headline"][0].startswith("Face:")
                   and r["headline"][1].startswith("Voice:")))
    checks.append(("result is strict-JSON serialisable",
                   bool(json.dumps(r, allow_nan=False))))

    # ── FACE: every verdict state ──
    r = score_v2(_tp(tension=0.30), _tp(tension=0.10))
    checks.append(("face ↓ beyond band → toward", _v(r, "face") == "toward"))
    checks.append(("face toward headline",
                   r["headline"][0] == "Face: brow/forehead composite 0.200 lower — beyond "
                                       "measurement noise (toward calmer)."))
    r = score_v2(_tp(tension=0.10), _tp(tension=0.35))
    checks.append(("face ↑ beyond band → away", _v(r, "face") == "away"))
    checks.append(("face away headline says 'away from calmer'", "away from calmer" in r["headline"][0]))
    r = score_v2(_tp(tension=0.30), _tp(tension=0.27))
    checks.append(("face |Δ| 0.03 ≤ 0.05 → within_noise", _v(r, "face") == "within_noise"))
    checks.append(("face within-noise headline", "within measurement noise" in r["headline"][0]))
    r = score_v2(_tp(tension=0.30), _tp(tension=0.25))
    checks.append(("face |Δ| == band (float 0.0499…) → within_noise", _v(r, "face") == "within_noise"))
    r = score_v2(_tp(tension=0.010), _tp(tension=0.015))
    checks.append(("face both < 0.02 → at_floor", _v(r, "face") == "at_floor"))
    checks.append(("at_floor reason names the heuristic",
                   any("heuristic" in s for s in r["channels"]["face"]["reasons"])))
    checks.append(("at_floor headline",
                   r["headline"][0] == "Face: brow/forehead composite is at its floor at rest "
                                       "— not interpretable."))
    r = score_v2(_tp(tension=0.010), _tp(tension=0.30))
    checks.append(("face only PRE < 0.02 → NOT at_floor (away)", _v(r, "face") == "away"))
    r = score_v2(_tp(tension=0.30, n_frames=6), _tp(tension=0.10))
    checks.append(("face n_frames < 10 at PRE → not_evaluable", _v(r, "face") == "not_evaluable"))
    checks.append(("  … reason + blocking QC entry",
                   any("frames" in s for s in r["channels"]["face"]["reasons"])
                   and any(q["channel"] == "face" and q["severity"] == "blocks" for q in r["qc"])))
    r = score_v2(_tp(tension=0.30, det_rate=0.9), _tp(tension=0.10, det_rate=0.45))
    checks.append(("face det_rate < 0.6 at POST → not_evaluable", _v(r, "face") == "not_evaluable"))
    checks.append(("  … reason mentions 45%", any("45%" in s for s in r["channels"]["face"]["reasons"])))
    r = score_v2(_tp(tension=0.30, det_rate=0.6), _tp(tension=0.10, det_rate=0.95))
    checks.append(("face det_rate == 0.6 → evaluable (toward)", _v(r, "face") == "toward"))
    r = score_v2(_tp(tension=0.005, n_frames=4), _tp(tension=0.005))
    checks.append(("not_evaluable takes precedence over at_floor", _v(r, "face") == "not_evaluable"))
    r = score_v2(_tp(face=False), _tp(tension=0.10))
    checks.append(("face None at PRE → missing", _v(r, "face") == "missing"))
    checks.append(("  … reason cites the stored status",
                   any("no face" in s and "before" in s for s in r["channels"]["face"]["reasons"])))
    checks.append(("  … missing headline", r["headline"][0].startswith("Face: no result")))
    p_err = _tp()
    p_err["face"] = {"error": "RuntimeError: boom"}
    r = score_v2(_tp(), p_err)
    checks.append(("face error dict → missing (no crash)", _v(r, "face") == "missing"))
    r = score_v2(_tp(tension=NAN), _tp(tension=0.10))
    checks.append(("face tension NaN → missing", _v(r, "face") == "missing"))

    # face WARN (not block): PRE/POST n_frames ratio > 2
    r = score_v2(_tp(tension=0.30, n_frames=30), _tp(tension=0.10, n_frames=12))
    warns = [q for q in r["qc"] if q["channel"] == "face" and q["severity"] == "warns"]
    checks.append(("face n_frames ratio 2.5 → warns, verdict still toward",
                   len(warns) == 1 and _v(r, "face") == "toward"
                   and not any(q["severity"] == "blocks" for q in r["qc"])))
    r = score_v2(_tp(tension=0.30, n_frames=20), _tp(tension=0.10, n_frames=10))
    checks.append(("face n_frames ratio exactly 2 → no warning", r["qc"] == []))
    r = score_v2(_tp(), _tp(speech=True))
    checks.append(("speech in silent clip → face warns",
                   any(q["channel"] == "face" and q["severity"] == "warns" and "speech" in q["message"].lower()
                       for q in r["qc"])))

    def _fq(res, sev):
        return [q["message"] for q in res["qc"] if q["channel"] == "face" and q["severity"] == sev]

    # ── FACE: the silent clip's length (face duration_s) — runs without it skip these checks ──
    r = score_v2(_tp(tension=0.30, fdur=12.0), _tp(tension=0.10, fdur=20.0))
    checks.append(("silent clip 12 s before → face not_evaluable, plain reason",
                   _v(r, "face") == "not_evaluable"
                   and "silent clip too short before (12 s, need at least 15 s)" in r["channels"]["face"]["reasons"]))
    r = score_v2(_tp(tension=0.30, fdur=20.0), _tp(tension=0.10, fdur=2.0))
    checks.append(("a 2 s silent clip (the stride still analyses ~20 frames) → not_evaluable",
                   _v(r, "face") == "not_evaluable" and any("after (2 s, need at least 15 s)" in m for m in _fq(r, "blocks"))))
    r = score_v2(_tp(tension=0.30, fdur=14.96), _tp(tension=0.10, fdur=20.0))
    checks.append(("silent clip 14.96 s → reason prints 14.96 s, not 15 s",
                   any("(14.96 s, need at least 15 s)" in m for m in r["channels"]["face"]["reasons"])))
    r = score_v2(_tp(tension=0.30, fdur=15.0), _tp(tension=0.10, fdur=20.0))
    checks.append(("silent clip exactly 15 s → scored (toward), a short-clip warning, no block",
                   _v(r, "face") == "toward" and not _fq(r, "blocks")
                   and _fq(r, "warns") == ["Silent clip a bit short before (15 s, aim for at least 18 s)"]))
    r = score_v2(_tp(tension=0.30, fdur=20.0), _tp(tension=0.10, fdur=17.96))
    checks.append(("silent clip 17.96 s after → warns only, prints 17.96 s, not 18 s",
                   _v(r, "face") == "toward"
                   and _fq(r, "warns") == ["Silent clip a bit short after (17.96 s, aim for at least 18 s)"]))
    r = score_v2(_tp(tension=0.30, fdur=18.0), _tp(tension=0.10, fdur=20.0))
    checks.append(("silent clips 18 s and 20 s → no face QC at all", r["qc"] == []))
    r = score_v2(_tp(tension=0.30, fdur=20.0), _tp(tension=0.10, fdur=31.0))
    checks.append(("silent clips 20 s vs 31 s (ratio 1.55 > 1.5) → warns, still scored",
                   _v(r, "face") == "toward" and _fq(r, "warns")
                   == ["Silent clips differ a lot in length before vs after (20 s vs 31 s), so compare with care"]))
    r = score_v2(_tp(tension=0.30, fdur=20.0), _tp(tension=0.10, fdur=30.0))
    checks.append(("silent clips 20 s vs 30 s (ratio exactly 1.5) → no warning", r["qc"] == []))
    r = score_v2(_tp(tension=0.30, fdur=NAN), _tp(tension=0.10, fdur=None))
    checks.append(("silent-clip length NaN / not recorded (old runs) → checks skipped, still scored",
                   r["qc"] == [] and _v(r, "face") == "toward"))

    # ── FACE: the face box at the picture's edge (face_box_edge_frac) ──
    r = score_v2(_tp(tension=0.30, edge=0.10), _tp(tension=0.10, edge=0.0))
    checks.append(("face at the edge in 10% of frames before → warns, still scored",
                   _v(r, "face") == "toward" and not _fq(r, "blocks") and len(_fq(r, "warns")) == 1
                   and _fq(r, "warns")[0].startswith("Face partly outside the picture in 10% of frames before")))
    r = score_v2(_tp(tension=0.30, edge=0.0), _tp(tension=0.10, edge=0.40))
    checks.append(("face at the edge in 40% of frames after → not_evaluable; re-record with the whole face in view",
                   _v(r, "face") == "not_evaluable"
                   and any(m.startswith("face partly outside the picture in 40% of frames after")
                           and "whole face in view" in m for m in r["channels"]["face"]["reasons"])))
    r = score_v2(_tp(tension=0.30, edge=0.25), _tp(tension=0.10))
    checks.append(("face at the edge in exactly 25% → warns, not blocked",
                   _v(r, "face") == "toward" and len(_fq(r, "warns")) == 1 and not _fq(r, "blocks")))
    r = score_v2(_tp(tension=0.30, edge=0.2501), _tp(tension=0.10))
    checks.append(("face at the edge in 25.01% → blocked, prints 25.01%, not 25%",
                   _v(r, "face") == "not_evaluable" and any("in 25.01% of frames" in m for m in _fq(r, "blocks"))))
    r = score_v2(_tp(tension=0.30, edge=0.004), _tp(tension=0.10))
    checks.append(("a tiny edge fraction never prints as 0%", any("in 0.4% of frames" in m for m in _fq(r, "warns"))))
    r = score_v2(_tp(tension=0.30, edge=0.0), _tp(tension=0.10, edge=None))
    checks.append(("face never at the edge / not recorded (old runs) → no QC", r["qc"] == []))

    # ── VOICE: every verdict state ──
    r = score_v2(_tp(f0=30.0), _tp(f0=28.8))
    checks.append(("voice pitch ↓ 1.2 st → toward", _v(r, "voice") == "toward"))
    checks.append(("voice toward headline",
                   r["headline"][1] == "Voice: pitch 1.20 semitones lower — beyond measurement "
                                       "noise (toward calmer)."))
    r = score_v2(_tp(f0=28.0), _tp(f0=29.0))
    checks.append(("voice pitch ↑ 1.0 st → away", _v(r, "voice") == "away"))
    r = score_v2(_tp(f0=28.0), _tp(f0=28.3))
    checks.append(("voice |Δ| 0.3 ≤ 0.5 → within_noise", _v(r, "voice") == "within_noise"))
    r = score_v2(_tp(f0=30.0), _tp(f0=29.5))
    checks.append(("voice |Δ| == 0.5 → within_noise", _v(r, "voice") == "within_noise"))
    r = score_v2(_tp(f0=28.0), _tp(f0=28.0))
    checks.append(("voice Δ 0 → within_noise, 'unchanged' headline",
                   _v(r, "voice") == "within_noise" and "unchanged" in r["headline"][1]))
    r = score_v2(_tp(f0=28.0, sr=44100), _tp(f0=27.0, sr=48000))
    checks.append(("voice sample-rate mismatch → not_evaluable", _v(r, "voice") == "not_evaluable"))
    checks.append(("  … headline",
                   r["headline"][1] == "Voice: not evaluable — different recording settings "
                                       "before and after (44.1 vs 48 kHz)."))
    r = score_v2(_tp(f0=28.0, sr=48000), _tp(f0=27.0, sr=48000.0))
    checks.append(("voice same sample rate (int vs float) → evaluable", _v(r, "voice") == "toward"))
    r = score_v2(_tp(f0=26.0), _tp(f0=30.5))
    checks.append(("voice |ΔF0| 4.5 > 3 st → not_evaluable", _v(r, "voice") == "not_evaluable"))
    r = score_v2(_tp(f0=26.0), _tp(f0=29.0))
    checks.append(("voice |ΔF0| == 3 st → evaluable (away)", _v(r, "voice") == "away"))
    r = score_v2(_tp(dur=12.0), _tp(f0=28.8))
    checks.append(("voice PRE duration 12 s < 20 → not_evaluable", _v(r, "voice") == "not_evaluable"))
    checks.append(("  … reason says too short",
                   any("too short" in s for s in r["channels"]["voice"]["reasons"])))
    r = score_v2(_tp(dur=20.0), _tp(f0=28.8, dur=20.0))
    checks.append(("voice duration exactly 20 s → evaluable", _v(r, "voice") == "toward"))
    r = score_v2(_tp(dur=25.0), _tp(f0=28.8, dur=70.0))
    checks.append(("voice duration ratio 2.8 > 2 → not_evaluable", _v(r, "voice") == "not_evaluable"))
    checks.append(("  … reason says differ in length",
                   any("differ a lot in length" in s for s in r["channels"]["voice"]["reasons"])))
    r = score_v2(_tp(voice=False), _tp())
    checks.append(("voice None at PRE → missing", _v(r, "voice") == "missing"))
    checks.append(("  … reason cites 'no audio'",
                   any("no audio" in s for s in r["channels"]["voice"]["reasons"])))
    p_err = _tp()
    p_err["voice_stress"] = {"error": "voice-acoustics analysis timed out"}
    p_err["voice_status"] = "backend error"
    r = score_v2(_tp(), p_err)
    checks.append(("voice error dict → missing", _v(r, "voice") == "missing"))
    checks.append(("  … reason says analysis failed",
                   any("failed" in s for s in r["channels"]["voice"]["reasons"])))
    r = score_v2(_tp(f0=NAN), _tp(f0=28.0))
    checks.append(("voice F0 NaN → missing", _v(r, "voice") == "missing"))
    checks.append(("voice QC never emits warns", not any(q["channel"] == "voice" and q["severity"] == "warns"
                                                         for q in score_v2(_tp(dur=10.0, sr=44100),
                                                                           _tp(dur=40.0, sr=48000))["qc"])))

    # ── the 44.1-vs-48 kHz case with a large pitch jump (24.50 → 33.47 st) ──
    r = score_v2(_tp(f0=24.50, sr=44100), _tp(f0=33.47, sr=48000))
    vr = r["channels"]["voice"]["reasons"]
    checks.append(("44.1/48 kHz + F0 24.50→33.47 → voice not_evaluable", _v(r, "voice") == "not_evaluable"))
    checks.append(("  … both reasons (sample rate AND pitch jump)",
                   len(vr) == 2 and "44.1 vs 48 kHz" in vr[0] and "8.97 semitones" in vr[1]))
    checks.append(("  … both are blocking QC entries",
                   sum(1 for q in r["qc"] if q["channel"] == "voice" and q["severity"] == "blocks") == 2))
    checks.append(("  … NOT tallied as away", r["tally"]["away"] == 0 and r["tally"]["not_evaluable"] == 1))
    checks.append(("  … values still reported (delta 8.97)",
                   abs(r["channels"]["voice"]["delta"] - 8.97) < 1e-9))
    checks.append(("  … voice descriptors not assessed (beyond_noise None)",
                   all(d["beyond_noise"] is None for d in r["descriptors"] if d["channel"] == "voice")))

    # ── descriptors: shown, never tallied ──
    base = score_v2(_tp(tension=0.30, f0=30.0), _tp(tension=0.10, f0=28.8))
    wild = score_v2(_tp(tension=0.30, f0=30.0, f0v=0.1, loud=0.2, shim=0.5, hnr=5.0, jit=0.01,
                        au=(0.1, 0.1, 0.1)),
                    _tp(tension=0.10, f0=28.8, f0v=0.9, loud=1.9, shim=3.0, hnr=25.0, jit=0.09,
                        au=(0.9, 0.9, 0.9)))
    checks.append(("descriptor changes never change the tally", base["tally"] == wild["tally"]))
    checks.append(("descriptor changes never change channel verdicts",
                   {c: _v(base, c) for c in ("face", "voice")} == {c: _v(wild, c) for c in ("face", "voice")}))
    keys = [d["key"] for d in wild["descriptors"]]
    checks.append(("descriptor set + order",
                   keys == ["F0_variability", "loudness_mean", "shimmer_dB", "HNR_dB", "jitter",
                            "AU01", "AU04", "AU09"]))
    desc_keys = {"key", "channel", "label", "unit", "fmt", "pre", "post", "delta", "band", "beyond_noise"}
    checks.append(("descriptor dict keys exact (no direction / verdict)",
                   all(set(d) == desc_keys for d in wild["descriptors"])))
    labels = {d["key"]: d["label"] for d in wild["descriptors"]}
    checks.append(("descriptor plain labels",
                   labels == {"F0_variability": "Pitch variability", "loudness_mean": "Loudness",
                              "shimmer_dB": "Voice shimmer", "HNR_dB": "Voice clarity (HNR)",
                              "jitter": "Voice jitter", "AU01": "AU01 inner brow raise",
                              "AU04": "AU04 brow lowering", "AU09": "AU09 nose wrinkle"}))
    bands = {d["key"]: d["band"] for d in wild["descriptors"]}
    checks.append(("descriptor bands",
                   bands == {"F0_variability": 0.05, "loudness_mean": 0.10, "shimmer_dB": 0.20,
                             "HNR_dB": 1.0, "jitter": None, "AU01": None, "AU04": None, "AU09": None}))
    bn = {d["key"]: d["beyond_noise"] for d in wild["descriptors"]}
    checks.append(("beyond_noise True for big banded moves",
                   all(bn[k] is True for k in ("F0_variability", "loudness_mean", "shimmer_dB", "HNR_dB"))))
    checks.append(("beyond_noise None when no band (jitter, AUs)",
                   all(bn[k] is None for k in ("jitter", "AU01", "AU04", "AU09"))))
    small = score_v2(_tp(hnr=10.0), _tp(hnr=10.5))
    checks.append(("HNR Δ 0.5 ≤ 1.0 → beyond_noise False",
                   {d["key"]: d["beyond_noise"] for d in small["descriptors"]}["HNR_dB"] is False))
    checks.append(("descriptor deltas = post − pre",
                   abs({d["key"]: d["delta"] for d in wild["descriptors"]}["AU04"] - 0.8) < 1e-12))

    # ── tally sums to 2 for every scenario exercised ──
    scenarios = [
        (_tp(), _tp()), (_tp(tension=0.3), _tp(tension=0.1)), (_tp(face=False), _tp(voice=False)),
        (None, None), ({}, {}), (_tp(tension=0.01), _tp(tension=0.01)),
        (_tp(f0=24.5, sr=44100), _tp(f0=33.47, sr=48000)), (_tp(n_frames=3), _tp(dur=5.0)),
    ]
    checks.append(("tally sums to 2 in every scenario", all(_tally_ok(score_v2(b, p)) for b, p in scenarios)))
    r = score_v2(_tp(tension=0.30, f0=30.0), _tp(tension=0.10, f0=31.0))
    checks.append(("tally counts verdicts (1 toward + 1 away)",
                   r["tally"]["toward"] == 1 and r["tally"]["away"] == 1 and r["tally"]["of"] == 2))
    r = score_v2(None, None)
    checks.append(("no captures at all → 2 missing, no crash",
                   r["tally"]["missing"] == 2 and r["qc"] == []
                   and any("no before capture" in s for s in r["channels"]["face"]["reasons"])))

    # ── old-format runs: no n_frames / det_rate / source_sample_rate_hz / duration_s ──
    def old(tension, f0):  # the shape test_report._state builds (no QC fields beyond n_frames/duration)
        return {"face": {"duchenne": 0.6, "tension_au": tension, "face_score": 0.1,
                         "AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6,
                         "n_frames": 20, "duchenne_std": 0.05},
                "face_score": 0.1,
                "voice_stress": {"F0_mean_semitone": f0, "F0_variability": 0.3, "loudness_mean": 0.8,
                                 "shimmer_dB": 1.2, "HNR_dB": 10.0, "jitter": 0.02, "duration_s": 20.0},
                "audio_missing": False, "time": "t"}

    def oldest(tension, f0):  # predates n_frames, duration_s, sample rate, *_status
        return {"face": {"duchenne": 0.6, "tension_au": tension, "face_score": 0.1},
                "voice_stress": {"F0_mean_semitone": f0, "loudness_mean": 0.8, "HNR_dB": 10.0},
                "time": "t"}

    try:
        r_old = score_v2(old(0.30, 30.0), old(0.10, 28.8))
        r_oldest = score_v2(oldest(0.30, 30.0), oldest(0.10, 28.8))
        crashed = False
    except Exception as e:  # noqa: BLE001
        print(f"  old-format crash: {type(e).__name__}: {e}")
        crashed = True
    checks.append(("old-format runs → no crash", not crashed))
    if not crashed:
        checks.append(("old-format (test_report shape) → no QC", r_old["qc"] == []))
        checks.append(("old-format → directional verdicts (toward / toward)",
                       _v(r_old, "face") == "toward" and _v(r_old, "voice") == "toward"))
        checks.append(("oldest-format (no n_frames/duration/SR) → no QC", r_oldest["qc"] == []))
        checks.append(("oldest-format → toward / toward",
                       _v(r_oldest, "face") == "toward" and _v(r_oldest, "voice") == "toward"))
        checks.append(("oldest-format missing descriptors → None, not a crash",
                       {d["key"]: d["pre"] for d in r_oldest["descriptors"]}["shimmer_dB"] is None))

    # ── NaN / None handling in QC fields (skip the check, don't flag) ──
    r = score_v2(_tp(dur=NAN, sr=NAN, n_frames=None), _tp(f0=28.8, dur=None, sr=None))
    checks.append(("NaN/None QC fields → checks skipped, no QC, still scored",
                   r["qc"] == [] and _v(r, "voice") == "toward"))
    b_bad = _tp()
    b_bad["face"]["n_frames"] = NAN
    b_bad["face"]["det_rate"] = None
    b_bad["voice_stress"]["source_sample_rate_hz"] = "unknown"
    r = score_v2(b_bad, _tp(sr=48000, det_rate=0.9))
    checks.append(("NaN n_frames / None det_rate / non-numeric SR → no false flags", r["qc"] == []))
    b_inf = _tp(f0=float("inf"))
    checks.append(("inf pitch → missing", _v(score_v2(b_inf, _tp()), "voice") == "missing"))
    b_bool = _tp()
    b_bool["face"]["tension_au"] = True
    checks.append(("bool value is not treated as a number → missing",
                   _v(score_v2(b_bool, _tp()), "face") == "missing"))
    checks.append(("NaN results stay strict-JSON serialisable",
                   bool(json.dumps(score_v2(_tp(f0=NAN, tension=NAN), _tp()), allow_nan=False))))

    # ── input dicts are never mutated ──
    b0, p0 = _tp(f0=24.5, sr=44100), _tp(f0=33.47, sr=48000)
    b1, p1 = copy.deepcopy(b0), copy.deepcopy(p0)
    score_v2(b0, p0)
    checks.append(("score_v2 does not mutate its inputs", b0 == b1 and p0 == p1))

    # ── QC reasons: a value just past a threshold never prints as the threshold ──
    r = score_v2(_tp(dur=19.96), _tp(f0=28.8))
    reason = next((s for s in r["channels"]["voice"]["reasons"] if "too short" in s), "")
    checks.append(("duration 19.96 s → reason prints 19.96 s, not 20 s",
                   "(19.96 s, need at least 20 s)" in reason))
    r = score_v2(_tp(det_rate=0.596), _tp(tension=0.10))
    reason = next((s for s in r["channels"]["face"]["reasons"] if "face found" in s), "")
    checks.append(("det_rate 0.596 → reason prints 59.6%, not 60%",
                   "only 59.6% of sampled frames" in reason and "need at least 60%" in reason))
    r = score_v2(_tp(f0=26.0), _tp(f0=29.004))
    reason = next((s for s in r["channels"]["voice"]["reasons"] if "jumped" in s), "")
    checks.append(("|ΔF0| 3.004 st → reason prints 3.004, not 3.00",
                   _v(r, "voice") == "not_evaluable" and "jumped 3.004 semitones" in reason))
    for name, res, ch, key in (("12 s clip", score_v2(_tp(dur=12.0), _tp()), "voice", "too short"),
                               ("45% det rate", score_v2(_tp(det_rate=0.45), _tp()), "face", "face found"),
                               ("6 face frames", score_v2(_tp(n_frames=6), _tp()), "face", "too few")):
        reason = next((s for s in res["channels"][ch]["reasons"] if key in s), "")
        nums = _numbers(reason)
        checks.append((f"{name}: printed value differs from its limit ({reason[:60]}…)",
                       len(nums) >= 2 and nums[0] != nums[1]))
    checks.append(("short-clip reason keeps the plain form for ordinary values ('12 s')",
                   "(12 s, need at least 20 s)" in score_v2(_tp(dur=12.0), _tp())["channels"]["voice"]["reasons"][0]))

    # ── headline: a change that prints as zero reads "unchanged", not "0.00 higher" ──
    r = score_v2(_tp(f0=28.000), _tp(f0=28.004))
    checks.append(("F0 28.000 → 28.004: headline says unchanged (no '0.00 semitones higher')",
                   "pitch unchanged" in r["headline"][1] and "0.00 semitones" not in r["headline"][1]
                   and _v(r, "voice") == "within_noise"))
    r = score_v2(_tp(tension=0.3000), _tp(tension=0.3004))
    checks.append(("face 0.3000 → 0.3004: headline says unchanged",
                   "brow/forehead composite unchanged" in r["headline"][0]))

    # ── timepoint_qc: the blocking checks ONE capture already fails (the card's status line) ──
    bad = _tp(n_frames=6, det_rate=0.3, dur=8.0)
    snap = copy.deepcopy(bad)
    tq_b, tq_a = scoring.timepoint_qc(bad, "before"), scoring.timepoint_qc(bad, "after")
    checks.append(("timepoint_qc: 6 frames / face in 30 % / 8 s clip → three blocking reasons",
                   len(tq_b) == 3 and all(q["severity"] == "blocks" for q in tq_b)
                   and [q["channel"] for q in tq_b] == ["face", "face", "voice"]))
    checks.append(("timepoint_qc: exactly score_v2's own messages for that timepoint, before and after",
                   all(q in score_v2(bad, _tp(det_rate=1.0))["qc"] for q in tq_b)
                   and all(q in score_v2(_tp(det_rate=1.0), bad)["qc"] for q in tq_a)
                   and all("before" in q["message"] for q in tq_b) and all("after" in q["message"] for q in tq_a)))
    checks.append(("timepoint_qc: no pairwise check (ratios, recording settings, pitch jump) — they need both",
                   not any("differ" in q["message"] or "settings" in q["message"] or "jumped" in q["message"]
                           for q in tq_b + tq_a)))
    checks.append(("timepoint_qc: clean / old-format / missing / errored capture → [] (no crash), input untouched",
                   scoring.timepoint_qc(_tp(det_rate=1.0), "before") == []
                   and scoring.timepoint_qc(_tp(n_frames=None, dur=None), "after") == []
                   and scoring.timepoint_qc(_tp(face=False, voice=False), "before") == []
                   and scoring.timepoint_qc({"face": {"_backend_error": "x"}, "voice_stress": {"error": "y"}},
                                            "before") == []
                   and scoring.timepoint_qc(None, "before") == [] and bad == snap))
    short_cut = _tp(fdur=8.0, edge=0.5)
    tq = scoring.timepoint_qc(short_cut, "after")
    checks.append(("timepoint_qc: 8 s silent clip + face at the edge in 50% → both blocks on the card, as score_v2",
                   [q["message"].split(" (")[0] for q in tq]
                   == ["Silent clip too short after", "Face partly outside the picture in 50% of frames after"]
                   and all(q in score_v2(_tp(), short_cut)["qc"] for q in tq)))
    checks.append(("timepoint_qc: face warnings only (16 s clip, edge in 10%) → [] (warnings wait for the report)",
                   scoring.timepoint_qc(_tp(fdur=16.0, edge=0.1), "before") == []))

    # ── DRIFT GUARD: scoring.py's bands / QC thresholds == app.py's constants ──
    consts, v1_bands = _app_constants()
    pairs = (("MIN_VOICE_S", scoring.MIN_VOICE_S), ("VOICE_DUR_RATIO", scoring.VOICE_DUR_RATIO),
             ("QC_MIN_FACE_FRAMES", scoring.FACE_MIN_FRAMES), ("QC_MIN_DET_RATE", scoring.FACE_MIN_DET_RATE),
             ("QC_FACE_FRAME_RATIO", scoring.FACE_FRAMES_RATIO), ("QC_F0_JUMP_ST", scoring.VOICE_MAX_F0_JUMP))
    for name, mine in pairs:
        checks.append((f"drift guard: app.{name} ({consts.get(name)}) == scoring ({mine})",
                       name in consts and consts[name] == mine))
    v2_bands = {c["key"]: c["band"] for c in scoring.CHANNELS.values()}
    v2_bands.update({d["key"]: d["band"] for d in scoring.DESCRIPTORS if d["band"] is not None})
    checks.append((f"drift guard: app v1 bands found for every banded marker ({sorted(v1_bands)})",
                   set(v1_bands) == set(v2_bands)))
    for key in sorted(v2_bands):
        checks.append((f"drift guard: {key} band app {v1_bands.get(key)} == scoring {v2_bands[key]}",
                       v1_bands.get(key) == v2_bands[key]))

    # ── standard library only (so it runs in every venv) ──
    tree = ast.parse(Path(scoring.__file__).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add((node.module or "").split(".")[0])
    stdlib = getattr(sys, "stdlib_module_names", None)
    std_ok = (mods <= set(stdlib) | {"__future__"}) if stdlib else (mods <= {"__future__", "math"})
    checks.append((f"scoring.py imports stdlib only ({', '.join(sorted(mods))})", std_ok))

    print("── v2 scoring verification ──")
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
