#!/usr/bin/env python3
"""Make READABLE pre→post figures for the EASE study from the saved results — scoring v2.

Reads the de-identified per-capture JSON the app writes to runs/<id>_<pre|post>/ (newest capture
per participant × timepoint, the same rule join_outcomes uses), scores every participant's
pair with scoring.score_v2 — the SAME rules as the in-app report — and produces figures + a
plain-English summary that a non-specialist can read:

  figures/slopegraph.png       one panel per marker; each line = one participant, before→after.
                               The two HEADLINE markers (brow/forehead composite, pitch) carry
                               their calmer direction; the descriptors are drawn two-sided and
                               marked "not counted".
  figures/effect_direction.png one row per HEADLINE marker only: toward / within noise / away
                               beyond the marker's noise band, per participant.
  figures/estimation.png       (only at N>=12) Gardner-Altman paired plots for the 2 headline
                               markers, with 95% CIs — each from that marker's SCORED pairs only
                               (toward / within noise / away), and only when it has >=12 of them.
  figures/figures.pdf          all of the above in one PDF.
  figures/SUMMARY.txt          a plain-language readout + honest caveats.

v2 SEMANTICS (scoring.py): exactly ONE directional marker per channel — face: the brow/forehead
composite, voice: pitch — each judged against its noise band (toward / within noise / away), or
at floor / not evaluable / missing. Descriptors (pitch variability, loudness, shimmer, HNR,
jitter, AU01/AU04/AU09) are shown but NEVER counted and have no calmer direction. A channel
whose pair fails the quality checks (not evaluable — e.g. different recording settings before
and after) is EXCLUDED from that channel's panels and counts, and listed in SUMMARY.txt with the
reason. An at-floor face pair has no readable change: it is drawn in the slopegraph but is not a
scored pair, so it counts toward neither the effect-direction plot nor an estimation plot.

Why these and not fancier stats: at the pilot's tiny N you should SHOW EVERY PARTICIPANT'S
trajectory (slopegraph) and report direction only — group statistics (p-values, confidence
intervals) are not trustworthy below ~12 participants, so they are deliberately withheld.
References: Weissgerber 2015 PLoS Biol (show the data, not bar graphs); Ho 2019 Nat Methods
(estimation graphics); Thomson & Thomas 2013 (effect-direction plot).

Run (Mac/Linux):  .venv/bin/python make_figures.py
Run (Windows):    .venv\\Scripts\\python.exe make_figures.py
Options:  --runs runs   --out figures   --min-estimation-n 12
Lightweight: uses only numpy / matplotlib (no torch / cv2 / gradio).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

import scoring

HERE = Path(__file__).resolve().parent

# Calm-sage palette, matched to the app.
BG = "#F1EFE8"
INK = "#2C2C2A"
INK_2 = "#5F5E5A"
GREEN = "#0F6E56"
AMBER = "#B26B00"
GREY = "#9e9e9e"
# Colorblind-friendly participant colors (Okabe-Ito).
PCOLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
           "#56B4E9", "#F0E442", "#000000", "#999999", "#117733"]
_CHANNELS = ("face", "voice")
_CH_WORD = {"face": "face", "voice": "voice"}
_VERDICT_WORDS = {"toward": "toward calmer", "within_noise": "within noise", "away": "away from calmer",
                  "at_floor": "at floor (heuristic)", "not_evaluable": "not evaluable", "missing": "no data"}
# A headline pair whose change can be read: at_floor (no brow activity to relax) is not one, and
# not_evaluable / missing pairs never reach the panels (marker_pairs).
SCORED_VERDICTS = ("toward", "within_noise", "away")


# ─────────────────────────── loading + scoring ───────────────────────────


def load_results(runs_dir: Path):
    """{(participant, timepoint): result dict} — the NEWEST capture per participant×timepoint,
    chosen exactly like join_outcomes.load_emotion_json: by the filename stamp of
    result-<ISO>.json (a legacy result.json counts as oldest), then mtime, then file name.
    Returns (results, warnings)."""
    warns, best = [], {}
    if not runs_dir.exists():
        return {}, warns
    files = list(runs_dir.glob("**/result.json")) + list(runs_dir.glob("**/result-*.json"))
    for fp in files:
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            warns.append(f"⚠ unreadable {fp.name} — skipped")
            continue
        tp = d.get("timepoint") or {"baseline": "pre", "pre": "pre", "post": "post",
                                    "followup": "post"}.get(str(d.get("label", "")).lower())
        pid = str(d.get("participant", "") or "").strip()
        if not tp or not pid:
            continue
        name = fp.name
        order = name[len("result-"):-len(".json")] if (
            name.startswith("result-") and name.endswith(".json")) else ""
        key = (order, fp.stat().st_mtime, name)
        if (pid, tp) not in best or key > best[(pid, tp)][0]:
            best[(pid, tp)] = (key, d)
    return {k: v[1] for k, v in best.items()}, warns


def score_pairs(results: dict) -> dict:
    """{participant: score_v2(pre, post)} for every participant with BOTH timepoints."""
    pids = sorted({p for p, _ in results})
    return {p: scoring.score_v2(results[(p, "pre")], results[(p, "post")])
            for p in pids if (p, "pre") in results and (p, "post") in results}


def marker_pairs(scores: dict) -> dict:
    """marker key → [(participant, pre, post, verdict)] for the plots. Headline markers keep
    their v2 verdict; descriptors carry verdict None. A channel that is not evaluable (QC) or
    missing for a participant contributes NOTHING for that channel (headline or descriptor)."""
    out = {}
    for pid, s in scores.items():
        for ch in _CHANNELS:
            c = s["channels"][ch]
            if c["verdict"] in ("not_evaluable", "missing"):
                continue
            out.setdefault(c["key"], []).append((pid, c["pre"], c["post"], c["verdict"]))
        for d in s["descriptors"]:
            if s["channels"][d["channel"]]["verdict"] in ("not_evaluable", "missing"):
                continue
            if d["pre"] is not None and d["post"] is not None:
                out.setdefault(d["key"], []).append((pid, d["pre"], d["post"], None))
    return out


def excluded(scores: dict) -> list:
    """[(participant, channel, verdict, reasons)] for every channel left out of the figures."""
    rows = []
    for pid, s in scores.items():
        for ch in _CHANNELS:
            c = s["channels"][ch]
            if c["verdict"] in ("not_evaluable", "missing"):
                rows.append((pid, ch, c["verdict"], c["reasons"]))
    return rows


def _specs():
    """[(key, label, unit, headline?, direction|None)] in display order: the two headline
    markers first, then the descriptors."""
    out = [(c["key"], c["label"], c["unit"], True, c["direction"]) for c in
           (scoring.CHANNELS[ch] for ch in _CHANNELS)]
    out += [(d["key"], d["label"], d["unit"], False, None) for d in scoring.DESCRIPTORS]
    return out


def _calmer_word(direction):
    return "higher" if direction > 0 else "lower"


def _pcolor(participants):
    return {p: PCOLORS[i % len(PCOLORS)] for i, p in enumerate(participants)}


# ─────────────────────────── figures ───────────────────────────


def fig_slopegraph(pairs, participants):
    """Headline figure: one panel per marker, one line per participant, before→after.
    Headline panels name the calmer direction; descriptor panels say two-sided, not counted."""
    specs = [s for s in _specs() if s[0] in pairs]
    if not specs:
        return None
    pcol = _pcolor(participants)
    ncols = min(4, len(specs))
    nrows = (len(specs) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.0 * nrows),
                             facecolor=BG, squeeze=False)
    for ax in axes.flat:
        ax.set_facecolor(BG)
        ax.axis("off")
    for i, (key, label, unit, headline, direction) in enumerate(specs):
        ax = axes[i // ncols][i % ncols]
        ax.axis("on")
        ax.set_facecolor(BG)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for (p, pre, post, _v) in pairs[key]:
            ax.plot([0, 1], [pre, post], "-", color=pcol[p], lw=1.8, alpha=0.9, zorder=2)
            ax.scatter([0, 1], [pre, post], s=34, color=pcol[p], edgecolors="white",
                       linewidths=0.8, zorder=3)
        ax.set_xlim(-0.35, 1.35)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Before", "After"], fontsize=9, color=INK)
        ax.set_title(label, fontsize=10.5, fontweight="bold", color=INK, pad=12)
        sub = (f"counted · calmer = {_calmer_word(direction)}" if headline
               else "two-sided · not counted")
        ax.text(0.5, 1.005, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8,
                style="italic", color=GREEN if headline else INK_2)
        ax.tick_params(axis="y", labelsize=8, colors=INK)
        ax.margins(y=0.18)
    handles = [plt.Line2D([0], [0], color=pcol[p], lw=2.4, label=str(p)) for p in participants]
    spare = len(specs)
    if spare < nrows * ncols:
        lax = axes[spare // ncols][spare % ncols]
        lax.axis("off")
        lax.legend(handles=handles, title="Participant", loc="center", frameon=False, fontsize=9)
    else:
        fig.legend(handles=handles, title="Participant", loc="lower center", ncol=min(6, len(participants)),
                   frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("How each marker changed from before to after the massage",
                 fontsize=14, fontweight="bold", color=GREEN, y=0.995)
    fig.text(0.5, 0.965, "Each line is one participant. Only the two headline markers (brow/forehead "
             "composite, pitch) are counted, lower = calmer; the others are descriptive. Pairs that "
             "failed a quality check are left out (see SUMMARY.txt). Exploratory markers.",
             ha="center", fontsize=8.5, color=INK_2, wrap=True)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    return fig


def headline_counts(pairs):
    """{key: {verdict: n}} for the two headline markers (toward / within_noise / away / at_floor)."""
    out = {}
    for key, _label, _unit, headline, _d in _specs():
        if not headline:
            continue
        c = {v: 0 for v in ("toward", "within_noise", "away", "at_floor")}
        for (_p, _a, _b, v) in pairs.get(key, []):
            c[v] = c.get(v, 0) + 1
        out[key] = c
    return out


def fig_effect_direction(pairs, participants):
    """Overview, HEADLINE markers only: did the group move toward 'calmer' beyond the noise
    band? consensus = (toward − away) / scored pairs, where within-noise counts as neither.
    Direction only (no magnitude, no significance) — honest at small N."""
    counts = headline_counts(pairs)
    rows = []
    for key, label, _unit, headline, _d in _specs():
        if not headline or key not in pairs:
            continue
        c = counts[key]
        n = c["toward"] + c["within_noise"] + c["away"]
        consensus = (c["toward"] - c["away"]) / n if n else 0.0
        rows.append((label, consensus, c, n))
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.6, 0.8 * len(rows) + 1.9), facecolor=BG)
    ax.set_facecolor(BG)
    y = list(range(len(rows)))[::-1]
    for yi, (label, cons, c, n) in zip(y, rows):
        color = GREEN if cons > 0 else (GREY if cons == 0 else AMBER)
        ax.plot([0, cons], [yi, yi], "-", color=color, lw=2.5, zorder=2)
        ax.scatter([cons], [yi], s=90, color=color, edgecolors="white", linewidths=1, zorder=3)
        ax.text(-1.08, yi, label, ha="right", va="center", fontsize=9.5, color=INK)
        ax.text(1.08, yi, f"{c['toward']}/{n} toward · {c['within_noise']} within noise · {c['away']} away",
                ha="left", va="center", fontsize=8.5, color=INK_2)
    ax.axvline(0, color="#cccccc", lw=1, zorder=1)
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([-1, 0, 1])
    ax.set_xticklabels(["all moved away", "split / within noise", "all toward calmer"], fontsize=8.5, color=INK)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.set_title("Did each headline marker move toward 'calmer', past its rule-of-thumb band?",
                 fontsize=12, fontweight="bold", color=GREEN, loc="center", pad=14)
    ax.text(0.5, -0.2, "Each dot = (toward − away) ÷ scored pairs; within-noise pairs count as neither. "
            "Direction only, not effect size. Descriptors are never counted.",
            transform=ax.transAxes, ha="center", fontsize=8, color=INK_2)
    fig.subplots_adjust(left=0.27, right=0.70, top=0.84, bottom=0.24)
    return fig


def scored_pairs(pairs, key):
    """A headline marker's pairs whose change can be read (verdict toward / within noise / away)."""
    return [t for t in pairs.get(key, []) if t[3] in SCORED_VERDICTS]


def estimation_skipped(pairs, min_n):
    """[(label, n scored)] for the headline markers with fewer than `min_n` scored pairs — the
    ones fig_estimation leaves out."""
    return [(label, len(scored_pairs(pairs, key))) for key, label, _u, headline, _d in _specs()
            if headline and len(scored_pairs(pairs, key)) < min_n]


def _boot_ci(diffs, reps=5000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(diffs, float)
    means = d[rng.integers(0, len(d), size=(reps, len(d)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fig_estimation(pairs, participants, min_n=1):
    """Gardner-Altman paired estimation plot per HEADLINE marker, from its SCORED pairs only
    (scored_pairs: an at-floor pair has no readable change), for each marker with at least `min_n`
    of them — main() passes --min-estimation-n, since a CI from fewer (~12) is not trustworthy.
    None when no marker qualifies."""
    specs = [s for s in _specs() if s[3] and len(scored_pairs(pairs, s[0])) >= max(1, min_n)]
    if not specs:
        return None
    ncols = len(specs)
    fig, axes = plt.subplots(1, ncols, figsize=(3.6 * ncols, 3.4), facecolor=BG, squeeze=False)
    for ax, (key, label, _unit, _h, direction) in zip(axes[0], specs):
        ax.set_facecolor(BG)
        used = scored_pairs(pairs, key)
        pre = np.array([a for (_, a, _, _) in used])
        post = np.array([b for (_, _, b, _) in used])
        diffs = (post - pre) * direction  # sign so + = toward calmer
        for a, b in zip(pre, post):
            ax.plot([0, 1], [a, b], "-", color=GREY, lw=1, alpha=0.6)
        ax.scatter(np.zeros_like(pre), pre, s=20, color="#888")
        ax.scatter(np.ones_like(post), post, s=20, color=GREEN)
        md = float(diffs.mean())
        lo, hi = _boot_ci(diffs)
        ax2 = ax.twinx()
        ax2.errorbar([2.0], [md], yerr=[[md - lo], [hi - md]], fmt="o", color=GREEN, capsize=4)
        ax2.axhline(0, color="#cccccc", lw=0.8)
        ax.set_xlim(-0.3, 2.5)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Before", "After", "Δ"], fontsize=8)
        ax.set_title(f"{label} (n={len(used)})\nΔ(toward calmer)={md:+.2f}  95% CI [{lo:+.2f},{hi:+.2f}]",
                     fontsize=8.5, color=INK)
    fig.suptitle("Estimation plots, headline markers (paired mean difference, 95% CI)", fontsize=12,
                 fontweight="bold", color=GREEN)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    return fig


def write_summary(pairs, scores, out_dir, estimation_done, min_n=12):
    n = len(scores)
    lines = ["EASE — pre→post objective markers, plain-language summary",
             "=" * 60,
             f"N = {n} participant(s) with paired before/after data.  Scoring: {scoring.SCORING_VERSION}",
             ""]
    if n == 0:
        lines.append("No paired before/after data found yet. Run and analyze at least one")
        lines.append("participant's pre AND post, then re-run this.")
    else:
        lines.append("Headline markers — one per channel, the ONLY things counted (judged against a")
        lines.append("rule-of-thumb band; within-noise pairs are neither toward nor away):")
        lines.append("")
        counts = headline_counts(pairs)
        for key, label, unit, headline, direction in _specs():
            if not headline:
                continue
            c = counts[key]
            scored = c["toward"] + c["within_noise"] + c["away"]
            band = next(ch["band"] for ch in scoring.CHANNELS.values() if ch["key"] == key)
            lines.append(f"  • {label}: toward calmer in {c['toward']} of {scored} scored pair(s); "
                         f"{c['within_noise']} within noise (±{band:g}{unit}), {c['away']} away"
                         + (f", {c['at_floor']} at floor (heuristic, not interpretable)" if c["at_floor"] else "")
                         + f".  Calmer = {_calmer_word(direction)}.")
        lines.append("")
        lines.append("Descriptors — shown in the slopegraph, two-sided, NEVER counted (no calmer direction):")
        lines.append("  " + ", ".join(d["label"] for d in scoring.DESCRIPTORS) + ".")
        ex = excluded(scores)
        lines.append("")
        lines.append("Left out of the figures and counts (that channel only):")
        if not ex:
            lines.append("  none.")
        for pid, ch, verdict, reasons in ex:
            why = "; ".join(reasons) or _VERDICT_WORDS[verdict]
            lines.append(f"  • {pid} — {_CH_WORD[ch]} {_VERDICT_WORDS[verdict]}: {why}")
    lines.append("")
    lines.append("How to read this")
    lines.append("-" * 60)
    lines.append("  - Only the brow/forehead composite (face) and pitch (voice) have a 'calmer' direction")
    lines.append("    (lower = calmer); each participant gives each of them one vote.")
    lines.append("  - The slopegraph shows EVERY participant's before→after line, so you can see")
    lines.append("    individual change rather than just an average.")
    lines.append("")
    lines.append("Honest caveats (important for the write-up)")
    lines.append("-" * 60)
    lines.append("  - These face/voice markers are EXPLORATORY — interpret the change descriptively")
    lines.append("    (the bands are rules of thumb; there are no established clinical thresholds).")
    lines.append("  - This is a single-arm before/after design: a change could also reflect")
    lines.append("    practice, expectancy, or regression to the mean — not only the massage.")
    if not estimation_done:
        lines.append(f"  - Estimation plots (Gardner-Altman, with confidence intervals) need ~12+")
        lines.append(f"    participants to be trustworthy — skipped at N={n}. Showing individual")
        lines.append("    trajectories only; no p-values or confidence intervals are reported.")
    else:
        for label, k in estimation_skipped(pairs, min_n):
            lines.append(f"  - {label}: estimation plot skipped — {k} scored pair(s), need {min_n}.")
            lines.append("    At-floor and quality-blocked pairs are not scored pairs; no confidence")
            lines.append("    interval is reported for this marker.")
    lines.append("  - Voice markers depend on WHAT was said: keep the same six images in the same")
    lines.append("    order at before and after, or the voice change is confounded by content.")
    text = "\n".join(lines) + "\n"
    (out_dir / "SUMMARY.txt").write_text(text, encoding="utf-8")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description="Make readable pre→post EASE figures (scoring v2).")
    ap.add_argument("--runs", default=str(HERE / "runs"))
    ap.add_argument("--out", default=str(HERE / "figures"))
    ap.add_argument("--min-estimation-n", type=int, default=12)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results, warns = load_results(Path(args.runs))
    for w in warns:
        print(w)
    scores = score_pairs(results)
    pairs = marker_pairs(scores)
    participants = sorted(scores)
    n = len(participants)

    if n == 0:
        msg = write_summary(pairs, scores, out_dir, estimation_done=False)
        print("\n" + msg)
        print(f"No paired before/after data in {args.runs} — nothing to plot. "
              "Analyze a participant's pre and post, then re-run.")
        return 0

    figs = []
    f1 = fig_slopegraph(pairs, participants)
    if f1:
        f1.savefig(out_dir / "slopegraph.png", dpi=150, facecolor=BG, bbox_inches="tight")
        figs.append(f1)
    f2 = fig_effect_direction(pairs, participants)
    if f2:
        f2.savefig(out_dir / "effect_direction.png", dpi=150, facecolor=BG, bbox_inches="tight")
        figs.append(f2)

    estimation_done = n >= args.min_estimation_n
    f3 = fig_estimation(pairs, participants, args.min_estimation_n) if estimation_done else None
    if f3:
        f3.savefig(out_dir / "estimation.png", dpi=150, facecolor=BG, bbox_inches="tight")
        figs.append(f3)
    else:  # never leave an earlier run's estimation plot next to figures that no longer have one
        (out_dir / "estimation.png").unlink(missing_ok=True)

    with PdfPages(out_dir / "figures.pdf") as pdf:
        for f in figs:
            pdf.savefig(f, facecolor=BG, bbox_inches="tight")
    for f in figs:
        plt.close(f)

    summary = write_summary(pairs, scores, out_dir, estimation_done, args.min_estimation_n)
    print("\n" + summary)
    print(f"Wrote figures + SUMMARY.txt to: {out_dir}/")
    if not estimation_done:
        print(f"(Estimation plots skipped — need N>={args.min_estimation_n}, have {n}.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
