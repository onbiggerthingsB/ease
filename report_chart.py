"""Honest PRE→POST change chart for the participant report (scoring v2).

Renders the dict returned by ``scoring.score_v2(b, p)`` as ONE aligned dot plot:

  * top group    — the two HEADLINE markers (face, voice). These are the only things the
                   report tallies. Each is sign-normalised so "toward calmer" is ALWAYS to
                   the RIGHT:  x = direction * delta / band.  (direction -1 = lower is calmer,
                   so a negative delta lands on the right.)
  * bottom group — DESCRIPTORS, shown but never tallied and with no calmer/away direction.
                   They are drawn neutrally (grey, hollow diamonds), un-normalised
                   (x = delta / band, right = increased) and labelled "two-sided".

The x unit is the marker's rule-of-thumb band (not a validated measurement-noise limit):
|x| <= 1 is shaded as "within noise" (the verdict name),
x = 0 is drawn, and anything beyond +/-4 bands is pinned to the edge with an arrowhead and
the true size printed in its label. Every plotted point carries its native change as text
(e.g. "-1.20 st"). Rows that cannot be plotted get grey text instead of a point:
  * headline at floor / not evaluable / missing → a FIXED short note per verdict (the full
    reasons belong in the report text; a reason cut to fit would lose its key words);
  * a descriptor with no noise band (jitter, AU01/AU04/AU09) or whose noise status scoring
    withheld (beyond_noise None — e.g. its channel is not evaluable) → its native change as
    text at the LEFT edge of the plot, outside the noise band, so it never reads as "zero" or
    "within noise"; the status column says "No noise band" / "Not assessed";
  * a descriptor scoring only describes (no beyond_noise — scoring v2 never judges a
    descriptor) → likewise its change as text at the left edge, status "Described only".
The chart never makes a noise judgement scoring did not make: beyond_noise is taken from
the score as given (True / False), never recomputed from delta / band.
Status is never colour-only: toward = right-pointing triangle, away = left-pointing
triangle, within noise = circle, and every row also states its status in words in the
right-hand column.

This module codes against the score_v2 CONTRACT only (it does not import scoring.py) and
never raises on old-format or partial dicts — missing fields degrade to a grey note.

    render_change_chart(score: dict) -> numpy.ndarray   # uint8 RGB, shape (H, W, 3)
    build_figure(score: dict) -> matplotlib Figure      # the same chart, for inspection/tests

Matplotlib is driven through the object API on an Agg canvas (no pyplot global state), so
it is safe to call from Gradio worker threads and never changes the process backend.
Palette: Calm-sage page tokens (static/ease.css / app theme); validated with the dataviz
palette checker on the #F1EFE8 page surface (toward/away CVD dE 8.8, normal-vision >= 17).
"""
from __future__ import annotations

import math
import numbers

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

__all__ = ["render_change_chart", "build_figure", "chart_rows"]

# ─────────────────────────── palette (Calm-sage tokens) ───────────────────────────
PAGE_BG = "#F1EFE8"      # page background (ease.css html/body)
INK = "#2C2C2A"          # primary text (ease.css blockquote ink)
INK_2 = "#5F5E5A"        # secondary text (app placeholder ink), 5.6:1 on the page
RULE = "#D3D1C7"         # hairline rules (ease.css border)
ZERO_RULE = "#8C8A84"    # the x = 0 line — one step stronger than the grid
NOISE_FILL = "#E2DED3"   # |x| <= 1 measurement-noise shading, one step off the page
TOWARD = "#178A66"       # sage 500 (app theme) — toward calmer, 3.75:1 on the page
AWAY = "#B26B00"         # warm amber — away from calmer, 3.65:1 on the page
NEUTRAL = "#A3A19B"      # within noise — recessive by design; always direct-labelled
DESCRIPTOR = "#6B6A65"   # descriptor outline — neutral, 4.7:1 on the page
FONT = "DejaVu Sans"     # bundled with matplotlib → identical rendering on Windows / macOS

# ─────────────────────────── geometry (inches / points) ───────────────────────────
CLIP = 4.0               # bands; beyond this a point is pinned with an arrowhead
XLIM = 4.75              # plot half-width in bands (room for the arrowhead)
FIG_W = 9.0
LABEL_X0 = 0.15          # left label column starts here (in)
PLOT_X0 = 2.75           # plot area starts here (in)
PLOT_W = 4.30            # plot area width (in)
STATUS_GAP = 0.18        # gap between the plot and the right-hand status column (in)
TOP_PAD, BOTTOM_PAD = 0.12, 0.10
HEADER_H = 0.60          # group title + subtitle; direction captions on the subtitle line
HEADLINE_ROW_H = 0.66    # two-line label (marker + "calmer = lower")
DESCRIPTOR_ROW_H = 0.50
TICKS_H = 0.40
GROUP_GAP = 0.20
XLABEL_H = 0.34
LEGEND_H = 0.42
DPI = 100

FS = 11                  # body text size (pt) — nothing on the chart is smaller
FS_LABEL = 12            # row labels
FS_TITLE = 12            # group titles
MARKER_SIZE = 11         # pt (~15 px at 100 dpi; the dataviz floor is 8 px)
RING = 1.6               # surface-coloured ring around filled markers (~2 px)
STEM_W = 2.0

PLOTTED_VERDICTS = ("toward", "within_noise", "away")
HEADLINE_STATUS = {
    "toward": "Toward calmer",
    "within_noise": "Within noise",
    "away": "Away from calmer",
    "at_floor": "At floor",
    "not_evaluable": "Not evaluable",
    "missing": "Missing",
}
HEADLINE_STYLE = {   # verdict → (marker, face colour)
    "toward": (">", TOWARD),
    "within_noise": ("o", NEUTRAL),
    "away": ("<", AWAY),
}
# Fixed short notes for headline rows that are not plotted. Deliberately NOT scoring's first
# reason: those run to ~150 characters and, cut to fit, lose exactly the words that matter
# ("heuristic", the kHz values). The report text carries the full reasons.
HEADLINE_NOTE = {
    "at_floor": "near zero before and after (heuristic floor)",
    "not_evaluable": "quality checks failed — see the report text",
    "missing": "no data at one or both timepoints",
}
DESCRIPTOR_STATUS = {True: "Beyond noise", False: "Within noise"}
TEXT_ONLY_X = -XLIM + 0.12   # left edge of the plot: band-less / unassessed values go here
CHANNEL_ORDER = ("face", "voice")


# ─────────────────────────── row model (pure, testable) ───────────────────────────


def _num(x):
    """Finite float or None (bools, strings, NaN, inf and None all → None)."""
    if isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    v = float(x)
    return v if math.isfinite(v) else None


def _fmt_native(delta, fmt, unit):
    """The marker's own change text, e.g. "-1.20 st". Falls back if fmt is unusable."""
    try:
        s = str(fmt).format(delta) if fmt else "{:+.3g}".format(delta)
    except (ValueError, TypeError, IndexError, KeyError):
        s = "{:+.3g}".format(delta)
    return s + (str(unit) if unit else "")


def _place(x_true):
    """Clip a band value to the plot. Returns (x_plot, clipped)."""
    if abs(x_true) > CLIP:
        return math.copysign(CLIP, x_true), True
    return x_true, False


def _headline_row(name, ch):
    ch = ch if isinstance(ch, dict) else {}
    label = str(ch.get("label") or name.title())
    verdict = ch.get("verdict") if isinstance(ch.get("verdict"), str) else "missing"
    d = _num(ch.get("direction"))
    direction = None if not d else (1 if d > 0 else -1)
    sub = name.title()
    if direction is not None:
        sub += " · calmer = " + ("lower" if direction < 0 else "higher")
    row = {
        "group": "headline", "key": ch.get("key"), "label": label, "sublabel": sub,
        "verdict": verdict, "status": HEADLINE_STATUS.get(verdict, "Status unknown"),
        "x": None, "x_true": None, "clipped": False, "marker": None, "color": None,
        "point_label": None, "note": None,
    }
    delta, band = _num(ch.get("delta")), _num(ch.get("band"))
    if verdict in PLOTTED_VERDICTS and delta is not None and band and band > 0 and direction:
        x_true = direction * delta / band          # sign-normalised: toward calmer → right
        x, clipped = _place(x_true)
        native = _fmt_native(delta, ch.get("fmt"), ch.get("unit"))
        marker, color = HEADLINE_STYLE[verdict]
        row.update(x=x, x_true=x_true, clipped=clipped, marker=marker, color=color,
                   point_label=native + (f" · {abs(x_true):.1f} bands" if clipped else ""))
    elif verdict in PLOTTED_VERDICTS:
        row["note"] = "change not available"
    else:
        row["note"] = HEADLINE_NOTE.get(verdict, "status unknown")
    return row


def _descriptor_row(dsc, channel_verdicts=None):
    """One descriptor row. `channel_verdicts` = {channel: headline verdict}; a descriptor whose
    channel is not_evaluable / missing is never plotted, whatever beyond_noise says."""
    dsc = dsc if isinstance(dsc, dict) else {}
    label = str(dsc.get("label") or dsc.get("key") or "Descriptor")
    channel = dsc.get("channel")
    row = {
        "group": "descriptor", "key": dsc.get("key"), "label": label,
        "sublabel": channel.title() if isinstance(channel, str) else None,
        "verdict": None, "status": None, "x": None, "x_true": None, "clipped": False,
        "marker": None, "color": None, "point_label": None, "note": None, "note_left": False,
    }
    delta, band = _num(dsc.get("delta")), _num(dsc.get("band"))
    if delta is None:
        row.update(status="Missing", note=HEADLINE_NOTE["missing"])
        return row
    native = _fmt_native(delta, dsc.get("fmt"), dsc.get("unit"))
    if not band or band <= 0:                     # no noise band → value as text only
        row.update(status="No noise band", note=f"change {native}", note_left=True)
        return row
    beyond = dsc.get("beyond_noise")
    ch_verdict = (channel_verdicts or {}).get(channel)
    if ch_verdict in ("not_evaluable", "missing"):
        # the channel failed QC: undetermined — show the number, never a point or a claim
        row.update(status="Not assessed", note=f"change {native}", note_left=True)
        return row
    if not isinstance(beyond, bool):
        # scoring v2 describes a descriptor and never judges it against a band: the number as
        # text, never a point next to the shaded band (that would read as within / beyond it)
        row.update(status="Described only", note=f"change {native}", note_left=True)
        return row
    x_true = delta / band                         # two-sided: right = increased
    x, clipped = _place(x_true)
    row.update(x=x, x_true=x_true, clipped=clipped, marker="D", color=DESCRIPTOR,
               status=DESCRIPTOR_STATUS[beyond],
               point_label=native + (f" · {abs(x_true):.1f} bands" if clipped else ""))
    return row


def chart_rows(score):
    """Layout model for the chart: (headline_rows, descriptor_rows). Pure — no drawing.

    Headline rows come face then voice (then any other channel, sorted). A row with
    ``x`` set is plotted; otherwise ``note`` is shown as grey text in place of a point."""
    score = score if isinstance(score, dict) else {}
    chans = score.get("channels") if isinstance(score.get("channels"), dict) else {}
    names = list(CHANNEL_ORDER) + sorted(k for k in chans if k not in CHANNEL_ORDER)
    headline = [_headline_row(n, chans.get(n)) for n in names]
    verdicts = {n: r["verdict"] for n, r in zip(names, headline)}
    descs = score.get("descriptors") if isinstance(score.get("descriptors"), (list, tuple)) else []
    return headline, [_descriptor_row(d, verdicts) for d in descs]


# ─────────────────────────── drawing ───────────────────────────


def _to_rgb(fig):
    canvas = fig.canvas
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[..., :3], dtype=np.uint8)


def _fit_text(t, max_px, renderer):
    """Ellipsize a text artist until it is no wider than max_px (never clip mid-glyph)."""
    full = t.get_text()
    if t.get_window_extent(renderer).width <= max_px:
        return
    lo, hi = 1, len(full)
    while lo < hi:                                # longest prefix that fits with "…"
        mid = (lo + hi + 1) // 2
        t.set_text(full[:mid].rstrip() + "…")
        if t.get_window_extent(renderer).width <= max_px:
            lo = mid
        else:
            hi = mid - 1
    cut = full[:lo]
    if " " in cut[len(cut) // 2:]:               # prefer a word boundary
        cut = cut[: cut.rfind(" ")]
    t.set_text(cut.rstrip(" ,;:(—-") + "…")


def _point_label(ax, row, y, renderer):
    """Native-change label beside the point, on the outer side (away from zero) when it
    fits inside the plot; otherwise on the inner side, lifted just above the stem."""
    x = row["x"]
    side = 1 if x >= 0 else -1
    t = ax.annotate(row["point_label"], xy=(x, y), xytext=(side * 10, 0),
                    textcoords="offset points", ha="left" if side > 0 else "right",
                    va="center", fontsize=FS, color=INK, family=FONT, zorder=6)
    bb = t.get_window_extent(renderer)
    ab = ax.get_window_extent(renderer)
    if row["clipped"] or bb.x1 > ab.x1 - 2 or bb.x0 < ab.x0 + 2:
        t.set_position((-side * 6, 5))
        t.set_ha("right" if side > 0 else "left")
        t.set_va("bottom")


def _draw_group(ax, rows, renderer):
    n = len(rows)
    ax.set_facecolor(PAGE_BG)
    ax.set_xlim(-XLIM, XLIM)
    ax.set_ylim(n - 0.5, -0.5)                    # row 0 at the top
    ax.axvspan(-1, 1, color=NOISE_FILL, lw=0, zorder=0)
    for gx in (-4, -3, -2, 2, 3, 4):
        ax.axvline(gx, color=RULE, lw=0.8, zorder=0.5)
    ax.axvline(0, color=ZERO_RULE, lw=1.0, zorder=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.set_yticks([])
    ticks = [-4, -3, -2, -1, 0, 1, 2, 3, 4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([("+" if t > 0 else "") + str(t).replace("-", "−") for t in ticks],
                       fontsize=FS, color=INK_2, family=FONT)
    ax.tick_params(axis="x", length=3, color=RULE, pad=3)

    ab = ax.get_window_extent(renderer)
    plot_px = ab.width
    label_x = -(PLOT_X0 - LABEL_X0) / PLOT_W      # axes fraction → left label column
    status_x = 1 + STATUS_GAP / PLOT_W            # axes fraction → right status column
    label_max_px = (PLOT_X0 - LABEL_X0 - 0.12) * DPI
    status_max_px = (FIG_W - PLOT_X0 - PLOT_W - STATUS_GAP - 0.08) * DPI
    ytx = ax.get_yaxis_transform()                # x in axes fraction, y in data

    for i, row in enumerate(rows):
        ax.axhline(i, color=RULE, lw=0.6, zorder=0.6)
        two_line = row["group"] == "headline" and row.get("sublabel")
        t = ax.text(label_x, i - (0.13 if two_line else 0), row["label"], transform=ytx,
                    ha="left", va="center", fontsize=FS_LABEL, color=INK, family=FONT,
                    fontweight="bold" if row["group"] == "headline" else "normal")
        _fit_text(t, label_max_px, renderer)
        if two_line:
            t = ax.text(label_x, i + 0.2, row["sublabel"], transform=ytx, ha="left",
                        va="center", fontsize=FS, color=INK_2, family=FONT)
            _fit_text(t, label_max_px, renderer)
        if row["status"]:
            t = ax.text(status_x, i, row["status"], transform=ytx, ha="left", va="center",
                        fontsize=FS, color=INK_2 if row["x"] is None else INK, family=FONT)
            _fit_text(t, status_max_px, renderer)

        if row["x"] is None:                      # no point: grey text instead
            if row.get("note_left"):              # a number: left edge, clear of the noise band
                t = ax.text(TEXT_ONLY_X, i, row["note"] or "", ha="left", va="center",
                            fontsize=FS, color=INK_2, family=FONT, style="italic", zorder=5,
                            bbox=dict(boxstyle="round,pad=0.2", fc=PAGE_BG, ec="none"))
                _fit_text(t, plot_px * (XLIM - 1 - (TEXT_ONLY_X + XLIM)) / (2 * XLIM) - 8, renderer)
            else:                                 # a sentence: centred across the plot
                t = ax.text(0, i, row["note"] or "", ha="center", va="center", fontsize=FS,
                            color=INK_2, family=FONT, style="italic",
                            zorder=5, bbox=dict(boxstyle="round,pad=0.3", fc=PAGE_BG, ec="none"))
                _fit_text(t, plot_px - 16, renderer)
            continue

        x, color = row["x"], row["color"]
        ax.plot([0, x], [i, i], color=color, lw=STEM_W, solid_capstyle="round", zorder=2)
        if row["clipped"]:
            side = 1 if x > 0 else -1
            ax.annotate("", xy=(side * (XLIM - 0.08), i), xytext=(x, i), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=STEM_W,
                                        mutation_scale=14, shrinkA=0, shrinkB=0))
        hollow = row["group"] == "descriptor"
        ax.plot([x], [i], linestyle="none", marker=row["marker"], markersize=MARKER_SIZE,
                markerfacecolor=PAGE_BG if hollow else color,
                markeredgecolor=color if hollow else PAGE_BG,
                markeredgewidth=1.8 if hollow else RING, zorder=4)
        _point_label(ax, row, i, renderer)


def _header(fig, top_in, fig_h, title, subtitle, left_cap, right_cap):
    y1 = 1 - (top_in + HEADER_H * 0.28) / fig_h
    y = 1 - (top_in + HEADER_H * 0.70) / fig_h
    fig.text(LABEL_X0 / FIG_W, y1, title, ha="left", va="center", fontsize=FS_TITLE,
             fontweight="bold", color=INK, family=FONT)
    fig.text(LABEL_X0 / FIG_W, y, subtitle, ha="left", va="center", fontsize=FS,
             color=INK_2, family=FONT)
    fig.text(PLOT_X0 / FIG_W, y, left_cap, ha="left", va="center", fontsize=FS,
             color=INK_2, family=FONT)
    fig.text((PLOT_X0 + PLOT_W) / FIG_W, y, right_cap, ha="right", va="center", fontsize=FS,
             color=INK_2, family=FONT)


def _empty_figure():
    fig = Figure(figsize=(FIG_W, 1.6), dpi=DPI, facecolor=PAGE_BG)
    FigureCanvasAgg(fig)
    fig.text(0.5, 0.5, "No change scores to chart yet.", ha="center", va="center",
             fontsize=FS, color=INK_2, family=FONT)
    return fig


def render_change_chart(score: dict) -> np.ndarray:
    """Render a score_v2 dict as the report's change chart → uint8 RGB array (H, W, 3)."""
    return _to_rgb(build_figure(score))


def build_figure(score: dict) -> Figure:
    """The change chart as a drawn matplotlib Figure (Agg canvas attached). Pure function of
    `score`; render_change_chart() only rasterises it."""
    headline, descs = chart_rows(score)
    if not isinstance(score, dict) or (not isinstance(score.get("channels"), dict) and not descs):
        return _empty_figure()

    groups = [("Headline markers", "tallied · one per channel", "← away from calmer",
               "toward calmer →", headline, HEADLINE_ROW_H)]
    if descs:
        groups.append(("Descriptors", "two-sided · not tallied", "← decreased",
                       "increased →", descs, DESCRIPTOR_ROW_H))
    fig_h = TOP_PAD + BOTTOM_PAD + XLABEL_H + LEGEND_H + GROUP_GAP * (len(groups) - 1)
    fig_h += sum(HEADER_H + len(rows) * rh + TICKS_H for *_, rows, rh in groups)

    fig = Figure(figsize=(FIG_W, fig_h), dpi=DPI, facecolor=PAGE_BG)
    FigureCanvasAgg(fig)
    renderer = fig.canvas.get_renderer()

    cursor = TOP_PAD
    for gi, (title, sub, lcap, rcap, rows, rh) in enumerate(groups):
        if gi:
            cursor += GROUP_GAP
        _header(fig, cursor, fig_h, title, sub, lcap, rcap)
        cursor += HEADER_H
        h = len(rows) * rh
        ax = fig.add_axes([PLOT_X0 / FIG_W, 1 - (cursor + h) / fig_h, PLOT_W / FIG_W, h / fig_h])
        _draw_group(ax, rows, renderer)
        cursor += h + TICKS_H

    fig.text((PLOT_X0 + PLOT_W / 2) / FIG_W, 1 - (cursor + XLABEL_H * 0.35) / fig_h,
             "Change ÷ rule-of-thumb band  ·  shaded ±1 band = within the band (not a validated noise limit)",
             ha="center", va="center", fontsize=FS, color=INK_2, family=FONT)
    cursor += XLABEL_H

    ring = dict(linestyle="none", markersize=MARKER_SIZE, markeredgecolor=PAGE_BG,
                markeredgewidth=RING)
    handles = [
        Line2D([], [], marker=">", markerfacecolor=TOWARD, label="Toward calmer", **ring),
        Line2D([], [], marker="o", markerfacecolor=NEUTRAL, label="Within noise", **ring),
        Line2D([], [], marker="<", markerfacecolor=AWAY, label="Away from calmer", **ring),
        Patch(facecolor=NOISE_FILL, edgecolor="none", label="Rule-of-thumb band"),
    ]
    if any(r.get("x") is not None for r in descs):   # only when a diamond is actually drawn
        handles.append(Line2D([], [], linestyle="none", marker="D", markersize=MARKER_SIZE,
                              markerfacecolor=PAGE_BG, markeredgecolor=DESCRIPTOR,
                              markeredgewidth=1.8, label="Descriptor"))
    fig.legend(handles=handles, loc="upper left", ncol=len(handles), frameon=False,
               bbox_to_anchor=(LABEL_X0 / FIG_W, 1 - cursor / fig_h),
               prop={"family": FONT, "size": FS}, labelcolor=INK, handletextpad=0.4,
               columnspacing=1.6, borderaxespad=0.0)
    fig.canvas.draw()
    return fig
