#!/usr/bin/env python3
"""Test the honest change chart (report_chart.py) against score_v2 dicts.

No media, no runs/ data — inputs are hand-built score_v2 dicts covering each verdict, None
deltas, missing bands, clipped extremes, empty descriptors and old/partial dicts, plus REAL
scoring.score_v2 output (a 48 vs 44.1 kHz pair, a face at its floor). Checks:
  • the pure row model (sign normalisation, clipping, notes, no recomputed noise judgement);
  • the drawn figure (build_figure): direction captions in the right places, the fixed short
    notes actually drawn (at_floor says "heuristic"), withheld descriptors never plotted or
    labelled beyond/within noise, band-less values drawn left of the noise band;
  • the PIXELS (render_change_chart): toward-calmer marks right of the x = 0 rule, away marks
    left of it, the noise band shaded on both sides, the clip arrowhead past +4 bands, and the
    triangle pointing the right way — so an axis flip, mirrored points, a colour or shape swap,
    missing markers, a missing noise band or missing arrowheads all FAIL.
Run in .venv (numpy + matplotlib):
    .venv/bin/python test_report_chart.py [--save-dir DIR]
With --save-dir, writes chart_<case>.png files for visual review.
"""
import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_chart as RC  # noqa: E402
import scoring  # noqa: E402  (stdlib only — real score_v2 output for the integration cases)


# ─────────────────────────── synthetic score_v2 builders ───────────────────────────


def _face(verdict, pre=0.20, post=0.12, reasons=None):
    delta = None if pre is None or post is None else post - pre
    return {"key": "tension_au", "label": "Brow/forehead composite", "unit": "", "fmt": "{:+.3f}",
            "pre": pre, "post": post, "delta": delta, "band": 0.05, "direction": -1,
            "verdict": verdict, "reasons": reasons or []}


def _voice(verdict, pre=24.0, post=22.8, reasons=None):
    delta = None if pre is None or post is None else post - pre
    return {"key": "F0_mean_semitone", "label": "Pitch", "unit": " st", "fmt": "{:+.2f}",
            "pre": pre, "post": post, "delta": delta, "band": 0.5, "direction": -1,
            "verdict": verdict, "reasons": reasons or []}


def _desc(key, channel, label, unit, fmt, pre, post, band, assessable=True):
    """A descriptor as score_v2 builds it: beyond_noise is None when there is no band, no
    delta, or its channel is not evaluable / missing (assessable=False)."""
    delta = None if pre is None or post is None else post - pre
    beyond = (None if (delta is None or band is None or not assessable)
              else abs(delta) > band + 1e-9)
    return {"key": key, "channel": channel, "label": label, "unit": unit, "fmt": fmt,
            "pre": pre, "post": post, "delta": delta, "band": band, "beyond_noise": beyond}


def _descriptors(voice_ok=True):
    return [
        _desc("F0_variability", "voice", "Pitch variability", "", "{:+.3f}", 0.22, 0.15, 0.05, voice_ok),
        _desc("loudness_mean", "voice", "Loudness", "", "{:+.2f}", 0.90, 0.86, 0.10, voice_ok),
        _desc("shimmer_dB", "voice", "Voice shimmer", " dB", "{:+.2f}", 1.10, 1.45, 0.20, voice_ok),
        _desc("HNR_dB", "voice", "Voice clarity (HNR)", " dB", "{:+.1f}", 5.0, 5.4, 1.0, voice_ok),
        _desc("jitter", "voice", "Voice jitter", "", "{:+.4f}", 0.020, 0.0215, None),
        _desc("AU01", "face", "AU01 inner brow raise", "", "{:+.3f}", 0.30, 0.24, None),
        _desc("AU04", "face", "AU04 brow lowering", "", "{:+.3f}", 0.25, 0.18, None),
        _desc("AU09", "face", "AU09 nose wrinkle", "", "{:+.3f}", 0.05, 0.06, None),
    ]


def _score(face, voice, descriptors=None):
    chans = {"face": face, "voice": voice}
    tally = {k: 0 for k in ("toward", "within_noise", "away", "at_floor", "not_evaluable", "missing")}
    for c in chans.values():
        tally[c["verdict"]] = tally.get(c["verdict"], 0) + 1
    tally["of"] = 2
    return {"scoring_version": "v2-2026-10", "channels": chans,
            "descriptors": _descriptors() if descriptors is None else descriptors,
            "tally": tally, "headline": ["Face sentence.", "Voice sentence."], "qc": []}


CASES = {
    # face toward (-0.08 / 0.05 = 1.6 bands right), voice toward (-1.20 st = 2.4 bands right)
    "typical": _score(_face("toward", 0.20, 0.12), _voice("toward", 24.0, 22.8)),
    "all_within_noise": _score(
        _face("within_noise", 0.20, 0.18), _voice("within_noise", 24.0, 24.3),
        [_desc("F0_variability", "voice", "Pitch variability", "", "{:+.3f}", 0.20, 0.21, 0.05),
         _desc("loudness_mean", "voice", "Loudness", "", "{:+.2f}", 0.90, 0.85, 0.10),
         _desc("shimmer_dB", "voice", "Voice shimmer", " dB", "{:+.2f}", 1.10, 1.00, 0.20),
         _desc("HNR_dB", "voice", "Voice clarity (HNR)", " dB", "{:+.1f}", 5.0, 5.5, 1.0)]),
    "voice_not_evaluable": _score(
        _face("away", 0.12, 0.21),
        _voice("not_evaluable", 24.0, 18.5,
               ["different recording settings before and after (48 vs 44.1 kHz)"]),
        _descriptors(voice_ok=False)),
    "face_at_floor": _score(
        _face("at_floor", 0.012, 0.009,
              ["brow/forehead composite is below 0.02 both before and after (heuristic floor): at "
               "rest there is almost no brow activity to relax, so a change is not interpretable"]),
        _voice("away", 22.0, 22.9)),
    # extremes: +12 bands toward (clipped right) and -9 bands away (clipped left)
    "clipped": _score(_face("toward", 0.80, 0.20), _voice("away", 20.0, 24.5),
                      [_desc("shimmer_dB", "voice", "Voice shimmer", " dB", "{:+.2f}", 1.0, 3.0, 0.20),
                       _desc("loudness_mean", "voice", "Loudness", "", "{:+.2f}", 2.0, 0.9, 0.10)]),
    "missing_both": _score(_face("missing", None, None), _voice("missing", 24.0, None),
                           descriptors=[]),
}


# ─────────────────────────── checks ───────────────────────────


def _is_rgb(a):
    return (isinstance(a, np.ndarray) and a.dtype == np.uint8 and a.ndim == 3
            and a.shape[2] == 3 and a.shape[0] > 50 and a.shape[1] > 500)


def _tp(sr=48000, f0=24.0, tension=0.20, au=(0.3, 0.2, 0.1), f0v=0.20, loud=0.9, shim=1.1, hnr=5.0):
    """A stored timepoint dict as app.py keeps it (for REAL score_v2 output)."""
    return {"face": {"tension_au": tension, "AU01": au[0], "AU04": au[1], "AU09": au[2],
                     "n_frames": 20, "det_rate": 1.0},
            "voice_stress": {"F0_mean_semitone": f0, "F0_variability": f0v, "loudness_mean": loud,
                             "shimmer_dB": shim, "HNR_dB": hnr, "jitter": 0.02, "duration_s": 60.0,
                             "source_sample_rate_hz": sr},
            "face_status": "ok", "voice_status": "ok", "silent_speech_flag": False}


# ── pixel geometry (from the chart's own layout constants) ──

def _rgb(hex_):
    return np.array([int(hex_[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.int16)


def _mask(img, hex_, tol=6):
    return (np.abs(img.astype(np.int16) - _rgb(hex_)) <= tol).all(axis=2)


def _px(inches):
    return int(round(inches * RC.DPI))


def _headline_band(img_h):
    """(row0, row1) pixel rows of the headline axes."""
    top = RC.TOP_PAD + RC.HEADER_H
    return _px(top), _px(top + 2 * RC.HEADLINE_ROW_H)


def _row_band(row):
    """Pixel rows of one headline row (0 = face, 1 = voice), inner 80 %."""
    top = RC.TOP_PAD + RC.HEADER_H + row * RC.HEADLINE_ROW_H
    return _px(top + 0.1 * RC.HEADLINE_ROW_H), _px(top + 0.9 * RC.HEADLINE_ROW_H)


def _plot_cols():
    return _px(RC.PLOT_X0), _px(RC.PLOT_X0 + RC.PLOT_W)


def _col_of(x_bands):
    """Pixel column of a band value on an UNflipped axis (used only for thresholds)."""
    c0, c1 = _plot_cols()
    return c0 + (x_bands + RC.XLIM) / (2 * RC.XLIM) * (c1 - c0)


def _zero_col(img, r0, r1):
    """The x = 0 rule, found in the image (the column with the most ZERO_RULE pixels)."""
    c0, c1 = _plot_cols()
    m = _mask(img[r0:r1, c0:c1], RC.ZERO_RULE, tol=10)
    counts = m.sum(axis=0)
    return c0 + int(np.argmax(counts)) if counts.max() > (r1 - r0) // 3 else None


def _cols(img, hex_, r0, r1, tol=6):
    c0, c1 = _plot_cols()
    ys, xs = np.nonzero(_mask(img[r0:r1, c0:c1], hex_, tol))
    return xs + c0, ys + r0


def _triangle_points_right(img, hex_, r0, r1):
    """True if the filled triangle of colour hex_ in rows r0..r1 points RIGHT (its tall base on
    the left, tapering to the right), False if LEFT, None if no marker-sized blob. The 2 pt
    stem is at most ~3 px tall, so only columns at least 4 px tall belong to the marker."""
    xs, ys = _cols(img, hex_, r0, r1)
    if xs.size == 0:
        return None
    heights = {}
    for x, y in zip(xs, ys):
        lo, hi = heights.get(x, (y, y))
        heights[x] = (min(lo, y), max(hi, y))
    tall = {x: hi - lo + 1 for x, (lo, hi) in heights.items() if hi - lo + 1 >= 4}
    if len(tall) < 3 or max(tall.values()) < 7:
        return None
    left, right = min(tall), max(tall)
    tallest = max(tall.values())
    base = np.mean([x for x, h in tall.items() if h >= tallest - 1])
    return bool(base < (left + right) / 2)


def _texts(fig):
    """[(text, x_px_centre, y_px_centre)] of every drawn text artist (figure + axes)."""
    r = fig.canvas.get_renderer()
    out = []
    for t in list(fig.texts) + [t for ax in fig.axes for t in ax.texts]:
        if not t.get_visible() or not t.get_text():
            continue
        bb = t.get_window_extent(r)
        out.append((t.get_text(), (bb.x0 + bb.x1) / 2, bb.x0, bb.x1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-dir", default=None, help="write chart_<case>.png here for review")
    args = ap.parse_args()
    checks = []

    def check(name, cond, detail=""):
        checks.append((name, bool(cond), detail))

    # ── row model: sign normalisation (direction -1 → a NEGATIVE delta plots RIGHT) ──
    hl, ds = RC.chart_rows(CASES["typical"])
    face, voice = hl
    check("headline order is face then voice", [r["key"] for r in hl] == ["tension_au", "F0_mean_semitone"])
    check("face toward: negative delta plots right (x = +1.6)",
          face["x"] is not None and math.isclose(face["x"], 1.6, rel_tol=1e-9), face["x"])
    check("voice toward: -1.20 st plots right (x = +2.4)",
          voice["x"] is not None and math.isclose(voice["x"], 2.4, rel_tol=1e-9), voice["x"])
    check("point label is the native change ('-1.20 st')", voice["point_label"] == "-1.20 st", voice["point_label"])
    check("face label uses its fmt ('-0.080')", face["point_label"] == "-0.080", face["point_label"])
    check("toward uses right-pointing triangle + sage", face["marker"] == ">" and face["color"] == RC.TOWARD)
    check("status is stated in words", face["status"] == "Toward calmer" and voice["status"] == "Toward calmer")
    check("sublabel states the calmer direction", "calmer = lower" in face["sublabel"], face["sublabel"])

    hl_hi, _ = RC.chart_rows(_score(dict(_face("toward"), direction=1, delta=0.08), _voice("toward")))
    check("direction +1: positive delta plots right", hl_hi[0]["x"] > 0 and "higher" in hl_hi[0]["sublabel"])

    hl, _ = RC.chart_rows(CASES["voice_not_evaluable"])
    check("away: positive delta (dir -1) plots LEFT with left triangle + amber",
          hl[0]["x"] is not None and hl[0]["x"] < 0 and hl[0]["marker"] == "<" and hl[0]["color"] == RC.AWAY,
          hl[0]["x"])
    check("not_evaluable: no point, fixed short note (full reasons are in the report text)",
          hl[1]["x"] is None and hl[1]["note"] == RC.HEADLINE_NOTE["not_evaluable"]
          and hl[1]["status"] == "Not evaluable", hl[1]["note"])
    _, ds = RC.chart_rows(CASES["voice_not_evaluable"])
    vds = [r for r in ds if r["key"] in ("F0_variability", "loudness_mean", "shimmer_dB", "HNR_dB")]
    check("not_evaluable voice: its banded descriptors are NOT plotted (beyond_noise None)",
          len(vds) == 4 and all(r["x"] is None for r in vds))
    check("  … and never labelled Beyond/Within noise — status 'Not assessed', value as text",
          all(r["status"] == "Not assessed" and r["note"].startswith("change ") for r in vds),
          [(r["status"], r["note"]) for r in vds])
    forced = _score(_face("toward"), _voice("not_evaluable", 24.0, 18.5),
                    [dict(_desc("shimmer_dB", "voice", "Voice shimmer", " dB", "{:+.2f}", 1.0, 3.0, 0.20),
                          beyond_noise=True)])
    _, ds = RC.chart_rows(forced)
    check("descriptor of a not_evaluable channel stays unplotted even if beyond_noise=True",
          ds[0]["x"] is None and ds[0]["status"] == "Not assessed")
    unset = _score(_face("toward"), _voice("toward"),
                   [dict(_desc("loudness_mean", "voice", "Loudness", "", "{:+.2f}", 2.0, 0.9, 0.10),
                         beyond_noise=None)])
    _, ds = RC.chart_rows(unset)
    check("beyond_noise None with a band → described only, never recomputed from delta/band",
          ds[0]["x"] is None and ds[0]["status"] == "Described only"
          and ds[0]["note"].startswith("change "), ds[0]["status"])
    # REAL score_v2 on a clean pair: descriptors carry no beyond_noise → "Described only" (never
    # "Not assessed", which reads as a failed quality check), no diamond, no Descriptor legend
    clean = scoring.score_v2(_tp(f0=24.0, loud=0.9, shim=1.1, hnr=5.0),
                             _tp(f0=23.0, loud=1.4, shim=1.3, hnr=7.0, tension=0.10))
    _, ds = RC.chart_rows(clean)
    banded = [r for r in ds if r["sublabel"] == "Voice" and r["status"] != "No noise band"]
    check("real score_v2, clean pair: banded voice descriptors say 'Described only', value as text",
          banded and all(r["status"] == "Described only" and r["x"] is None for r in banded),
          [(r["key"], r["status"]) for r in ds])
    fig = RC.build_figure(clean)
    legend_labels = lambda f: [t.get_text() for lg in f.legends for t in lg.get_texts()]
    check("real score_v2, clean pair: no 'Descriptor' legend entry when no diamond is drawn",
          "Descriptor" not in legend_labels(fig) and "Toward calmer" in legend_labels(fig),
          legend_labels(fig))
    legacy = _score(_face("toward"), _voice("toward"),
                    [dict(_desc("loudness_mean", "voice", "Loudness", "", "{:+.2f}", 2.0, 0.9, 0.10),
                          beyond_noise=True)])
    check("  … and the entry is there when a (legacy, judged) descriptor diamond is drawn",
          "Descriptor" in legend_labels(RC.build_figure(legacy)))

    hl, _ = RC.chart_rows(CASES["face_at_floor"])
    check("at_floor (scoring-length reason): no point, fixed note says heuristic",
          hl[0]["x"] is None and "heuristic" in hl[0]["note"] and hl[0]["status"] == "At floor"
          and len(hl[0]["note"]) < 60, hl[0]["note"])
    hl, _ = RC.chart_rows(_score(_face("at_floor", 0.01, 0.01), _voice("toward")))
    check("at_floor without reasons: default note still says heuristic", "heuristic" in hl[0]["note"])

    hl, ds = RC.chart_rows(CASES["all_within_noise"])
    check("within_noise: circle, grey, |x| <= 1",
          all(r["marker"] == "o" and r["color"] == RC.NEUTRAL and abs(r["x"]) <= 1 for r in hl))
    check("within_noise status text", all(r["status"] == "Within noise" for r in hl))

    # ── clipping ──
    hl, ds = RC.chart_rows(CASES["clipped"])
    check("clipped toward pinned at +4, true value kept",
          hl[0]["clipped"] and hl[0]["x"] == RC.CLIP and math.isclose(hl[0]["x_true"], 12.0))
    check("clipped label carries the true size ('12.0 bands')", "12.0 bands" in hl[0]["point_label"],
          hl[0]["point_label"])
    check("clipped away pinned at -4", hl[1]["clipped"] and hl[1]["x"] == -RC.CLIP and hl[1]["x_true"] < -4)
    check("clipped descriptor pinned (+10 bands → +4)", ds[0]["clipped"] and ds[0]["x"] == RC.CLIP)
    check("descriptor clipped negative pinned at -4", ds[1]["clipped"] and ds[1]["x"] == -RC.CLIP)

    # ── descriptors: neutral, un-normalised, no direction ──
    _, ds = RC.chart_rows(CASES["typical"])
    by = {r["key"]: r for r in ds}
    check("descriptor x = delta/band, NOT sign-normalised (pitch var -0.07/0.05 → -1.4)",
          math.isclose(by["F0_variability"]["x"], -1.4, rel_tol=1e-9), by["F0_variability"]["x"])
    check("descriptor drawn neutrally (hollow diamond, grey)",
          all(r["marker"] in ("D", None) and r["color"] in (RC.DESCRIPTOR, None) for r in ds))
    check("descriptor has no calmer/away verdict", all(r["verdict"] is None for r in ds))
    check("descriptor beyond/within noise text", by["F0_variability"]["status"] == "Beyond noise"
          and by["loudness_mean"]["status"] == "Within noise")
    check("descriptor without band: no point, native value as text (left edge)",
          by["jitter"]["x"] is None and by["jitter"]["note"] == "change +0.0015"
          and by["jitter"]["note_left"] and by["jitter"]["status"] == "No noise band",
          by["jitter"]["note"])
    check("AU descriptors have no band → text only",
          all(by[k]["x"] is None and by[k]["note"] for k in ("AU01", "AU04", "AU09")))

    # ── None deltas / missing bands / malformed fields ──
    hl, ds = RC.chart_rows(CASES["missing_both"])
    check("missing: no point, status 'Missing'", all(r["x"] is None and r["status"] == "Missing" for r in hl))
    check("empty descriptors → no descriptor rows", ds == [])
    bad = _score(dict(_face("toward"), delta=None), dict(_voice("away"), band=None),
                 [_desc("loudness_mean", "voice", "Loudness", "", "{:+.2f}", 0.9, None, 0.10),
                  dict(_desc("HNR_dB", "voice", "Voice clarity (HNR)", " dB", "{:+.1f}", 5.0, 5.4, 1.0),
                       band=0.0)])
    hl, ds = RC.chart_rows(bad)
    check("toward with None delta → note, no point", hl[0]["x"] is None and hl[0]["note"])
    check("away with None band → note, no point", hl[1]["x"] is None and hl[1]["note"])
    check("descriptor None delta → 'Missing'", ds[0]["x"] is None and ds[0]["status"] == "Missing")
    check("descriptor band 0 → treated as no band", ds[1]["x"] is None and ds[1]["status"] == "No noise band")
    weird = _score(dict(_face("toward"), delta=float("nan"), fmt="{bad}"),
                   dict(_voice("within_noise"), delta=True, direction="down"))
    hl, _ = RC.chart_rows(weird)
    check("NaN / bool / non-numeric fields never plot", all(r["x"] is None for r in hl))
    hl, _ = RC.chart_rows(_score(dict(_face("toward"), fmt="{bad}"), _voice("toward")))
    check("unusable fmt falls back to a plain number", hl[0]["point_label"] == "-0.08", hl[0]["point_label"])
    hl, _ = RC.chart_rows(_score(dict(_face("toward"), verdict="mystery"), _voice("toward")))
    check("unknown verdict → note, not a point", hl[0]["x"] is None and hl[0]["status"] == "Status unknown")

    # ── REAL score_v2 output: 48 vs 44.1 kHz → voice not evaluable (the review's repro) ──
    real = scoring.score_v2(_tp(sr=48000, f0=24.0, loud=0.9, shim=1.1, hnr=5.0),
                            _tp(sr=44100, f0=23.0, loud=0.5, shim=1.9, hnr=3.0, tension=0.10))
    hl, ds = RC.chart_rows(real)
    check("real score_v2 (48 vs 44.1 kHz): voice row not plotted",
          real["channels"]["voice"]["verdict"] == "not_evaluable" and hl[1]["x"] is None)
    check("real score_v2: no voice descriptor plotted or judged (loudness/shimmer/HNR moved > band)",
          all(r["x"] is None and r["status"] in ("Not assessed", "No noise band")
              for r in ds if r["sublabel"] == "Voice"), [(r["key"], r["status"]) for r in ds])
    fig = RC.build_figure(real)
    voice_rows = {r["label"] for r in ds if r["sublabel"] == "Voice"}
    drawn = [t for t, *_ in _texts(fig)]
    check("real score_v2: 'Beyond noise' / 'Within noise' never drawn for the voice descriptors",
          "Beyond noise" not in drawn and "Within noise" not in drawn, drawn)
    desc_ax = fig.axes[1]
    check("real score_v2: no diamond marker drawn in the descriptor group",
          not [ln for ln in desc_ax.get_lines() if ln.get_marker() == "D"])

    real_floor = scoring.score_v2(_tp(tension=0.010), _tp(tension=0.012))
    fig = RC.build_figure(real_floor)
    drawn = [t for t, *_ in _texts(fig)]
    check("real at_floor: the DRAWN note says heuristic (not a reason cut mid-sentence)",
          any("heuristic" in t for t in drawn) and not any("both before…" in t for t in drawn),
          [t for t in drawn if "floor" in t or "…" in t])

    # band-less / unassessed values sit left of the noise band, not on x = 0
    fig = RC.build_figure(CASES["typical"])
    ax = fig.axes[1]
    r = fig.canvas.get_renderer()
    band_left_px = ax.transData.transform((-1, 0))[0]
    notes = [t for t in ax.texts if t.get_text().startswith("change ")]
    check("band-less descriptor values drawn left of the noise band (never centred on 0)",
          len(notes) == 4 and all(t.get_window_extent(r).x1 < band_left_px for t in notes),
          [(t.get_text(), round(t.get_window_extent(r).x1), round(band_left_px)) for t in notes])

    # direction captions: "toward calmer →" on the RIGHT of "← away from calmer"
    caps = {t: (x0, x1) for t, _, x0, x1 in _texts(RC.build_figure(CASES["typical"]))}
    tw, aw = caps.get("toward calmer →"), caps.get("← away from calmer")
    check("caption 'toward calmer →' is right of '← away from calmer'",
          tw is not None and aw is not None and tw[0] > aw[1], (tw, aw))
    inc, dec = caps.get("increased →"), caps.get("← decreased")
    check("descriptor captions: 'increased →' right of '← decreased'",
          inc is not None and dec is not None and inc[0] > dec[1], (inc, dec))

    # ── PIXELS: what a reader actually sees ──
    img = RC.render_change_chart(CASES["typical"])
    r0, r1 = _headline_band(img.shape[0])
    zc = _zero_col(img, r0, r1)
    check("pixels: the x = 0 rule is found in the headline band", zc is not None, zc)
    xs, _ = _cols(img, RC.TOWARD, r0, r1)
    check("pixels: toward-calmer marks are drawn (sage)", xs.size > 150, xs.size)
    check("pixels: toward-calmer marks sit RIGHT of x = 0",
          zc is not None and xs.size and xs.min() >= zc - 2 and xs.mean() > zc + 20,
          (zc, xs.min() if xs.size else None, xs.mean() if xs.size else None))
    check("pixels: no away-coloured marks when both channels moved toward",
          _cols(img, RC.AWAY, r0, r1)[0].size == 0)
    fr0, fr1 = _row_band(0)
    check("pixels: the face toward triangle points RIGHT", _triangle_points_right(img, RC.TOWARD, fr0, fr1) is True)
    nx, _ = _cols(img, RC.NOISE_FILL, r0, r1, tol=3)
    check("pixels: noise band shaded on BOTH sides of x = 0",
          zc is not None and (nx < zc - 3).sum() > 200 and (nx > zc + 3).sum() > 200,
          (int((nx < (zc or 0) - 3).sum()), int((nx > (zc or 0) + 3).sum())))
    check("pixels: noise band spans about ±1 band around x = 0",
          nx.size and abs((nx.min() - _col_of(-1))) < 6 and abs(nx.max() - _col_of(1)) < 6,
          (nx.min() if nx.size else None, nx.max() if nx.size else None, _col_of(-1), _col_of(1)))

    img = RC.render_change_chart(CASES["voice_not_evaluable"])   # face moved AWAY
    r0, r1 = _headline_band(img.shape[0])
    zc = _zero_col(img, r0, r1)
    fr0, fr1 = _row_band(0)
    ax_, _ = _cols(img, RC.AWAY, fr0, fr1)
    check("pixels: away-from-calmer marks sit LEFT of x = 0",
          zc is not None and ax_.size > 100 and ax_.max() <= zc + 2 and ax_.mean() < zc - 20,
          (zc, ax_.size, ax_.mean() if ax_.size else None))
    check("pixels: the away triangle points LEFT", _triangle_points_right(img, RC.AWAY, fr0, fr1) is False)
    check("pixels: nothing toward-coloured in the face-away / voice-not-evaluable chart",
          _cols(img, RC.TOWARD, r0, r1)[0].size == 0)

    img = RC.render_change_chart(CASES["clipped"])               # +12 bands toward, clipped
    r0, r1 = _row_band(0)
    xs, _ = _cols(img, RC.TOWARD, r0, r1)
    check("pixels: clipped toward point has its arrowhead past +4.4 bands",
          xs.size and xs.max() > _col_of(4.4), (xs.max() if xs.size else None, _col_of(4.4)))
    r0, r1 = _row_band(1)
    xs, _ = _cols(img, RC.AWAY, r0, r1)
    check("pixels: clipped away point has its arrowhead past −4.4 bands",
          xs.size and xs.min() < _col_of(-4.4), (xs.min() if xs.size else None, _col_of(-4.4)))

    # ── renders: uint8 RGB for every case, plus degenerate inputs ──
    shapes = {}
    for name, score in CASES.items():
        try:
            img = RC.render_change_chart(copy.deepcopy(score))
            check(f"render[{name}] → uint8 RGB", _is_rgb(img), getattr(img, "shape", None))
            shapes[name] = img.shape
            if args.save_dir and _is_rgb(img):
                import matplotlib.image as mpimg
                out = Path(args.save_dir)
                out.mkdir(parents=True, exist_ok=True)
                mpimg.imsave(str(out / f"chart_{name}.png"), img)
        except Exception as e:  # noqa: BLE001
            check(f"render[{name}] → uint8 RGB", False, repr(e))
    check("width ~9 in (900 px at 100 dpi)", all(s[1] == 900 for s in shapes.values()), shapes)
    check("height grows with rows (typical > missing_both)",
          shapes.get("typical", (0,))[0] > shapes.get("missing_both", (0,))[0], shapes)
    check("background matches the page (#F1EFE8)",
          tuple(RC.render_change_chart(CASES["typical"])[2, 2]) == (0xF1, 0xEF, 0xE8))
    for label, s in (("None", None), ("{}", {}), ("old-format (no descriptors/tally)",
                     {"channels": {"face": _face("toward"), "voice": {"verdict": "missing"}}}),
                     ("bad types", {"channels": "nope", "descriptors": [None, 3, {"key": "x"}]})):
        try:
            img = RC.render_change_chart(s)
            check(f"render[{label}] never raises, returns RGB", _is_rgb(img), img.shape)
        except Exception as e:  # noqa: BLE001
            check(f"render[{label}] never raises, returns RGB", False, repr(e))

    print("── report_chart (honest change chart) ──")
    ok = True
    for name, passed, detail in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}" + (f"   — {detail}" if detail and not passed else ""))
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
