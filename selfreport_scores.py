"""EASE Framework — validated self-report scale scoring from REDCap exports.

Ingests item-level questionnaire responses (the study's PRIMARY endpoint),
computes published self-report scale scores, and writes them in the SAME
per-participant / per-timepoint CSV schema as voice_features.py
so the self-report joins the face / voice-acoustics channels.

This module does SCORING + JOIN only — REDCap data collection is configured
separately. Input is a REDCap CSV export (or a direct API pull, see --redcap-api)
with a record_id column, a timepoint column (redcap_event_name, values mapped to
"pre"/"post"), and item-level columns.

REDCap field names vary by project, so ALL field names and scoring rules live in
the CONFIG dict at the top — edit CONFIG to match your project; the scoring logic
itself never hardcodes a field name.

Scales implemented (standard published scoring — keep all three, delete unused):
  • PSS-10 — items 0–4; reverse-score items 4,5,7,8 (0↔4, 1↔3, 2=2);
             total = sum of all 10 (range 0–40).
  • PANAS-20 — items 1–5, no reverse; Positive Affect = items 1,3,5,9,10,12,14,16,
             17,19; Negative Affect = items 2,4,6,7,8,11,13,15,18,20 (each 10–50).
  • DASS-21 — items 0–3; subscale = sum of its items × 2 (range 0–42 each);
             Depression = 3,5,10,13,16,17,21; Anxiety = 2,4,7,9,15,19,20;
             Stress = 1,6,8,11,12,14,18.

Missing data (kept simple): if <20% of a subscale's items are missing, prorate
(mean of available items × n_items, then × the subscale multiplier); otherwise
return NaN for that subscale and set its *_flag to True.

ANALYSIS UNIT = within-participant change. Report each participant's PRE→POST
delta and % change; absolute cross-person scores are not the unit of analysis.

CLI (mirrors the other modules):
    python selfreport_scores.py redcap_export.csv
    python selfreport_scores.py redcap_export.csv --csv selfreport_scores.csv
    python selfreport_scores.py --redcap-api          # pull via REDCap API instead
        (reads REDCAP_URL and REDCAP_TOKEN from the environment)

Outputs:
    • <--csv> (long: one row per participant×timepoint, scores + *_flag columns) —
      JOINS the other tables on participant + timepoint.
    • <stem>_deltas.csv (wide: one row per participant, pre/post/delta/%change per scale).
    • a printed PRE→POST summary.
"""

import argparse
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


# ─────────────────────────── CONFIG (edit field names here) ───────────────────────────
# Map each scale's item NUMBER → the actual REDCap field name in YOUR export.
# Nothing below CONFIG hardcodes a field name.

CONFIG = {
    "record_id_col": "record_id",
    "timepoint_col": "redcap_event_name",
    # Map raw REDCap event values → canonical "pre"/"post". Add your project's values.
    "timepoint_map": {
        "pre": "pre", "pre_arm_1": "pre", "baseline": "pre", "baseline_arm_1": "pre",
        "post": "post", "post_arm_1": "post", "followup": "post", "followup_arm_1": "post",
    },

    "scales": {
        "PSS10": {
            "items": {i: f"pss_{i}" for i in range(1, 11)},
            "item_min": 0, "item_max": 4,
            "reverse_items": [4, 5, 7, 8],
            "subscales": {
                "PSS10_total": {"items": list(range(1, 11)), "multiplier": 1, "range": (0, 40)},
            },
        },
        "PANAS": {
            "items": {i: f"panas_{i}" for i in range(1, 21)},
            "item_min": 1, "item_max": 5,
            "reverse_items": [],
            "subscales": {
                "PANAS_PA": {"items": [1, 3, 5, 9, 10, 12, 14, 16, 17, 19], "multiplier": 1, "range": (10, 50)},
                "PANAS_NA": {"items": [2, 4, 6, 7, 8, 11, 13, 15, 18, 20], "multiplier": 1, "range": (10, 50)},
            },
        },
        "DASS21": {
            "items": {i: f"dass_{i}" for i in range(1, 22)},
            "item_min": 0, "item_max": 3,
            "reverse_items": [],
            "subscales": {
                "DASS_Depression": {"items": [3, 5, 10, 13, 16, 17, 21], "multiplier": 2, "range": (0, 42)},
                "DASS_Anxiety": {"items": [2, 4, 7, 9, 15, 19, 20], "multiplier": 2, "range": (0, 42)},
                "DASS_Stress": {"items": [1, 6, 8, 11, 12, 14, 18], "multiplier": 2, "range": (0, 42)},
            },
        },
    },
}

MISSING_THRESHOLD = 0.20  # prorate if missing fraction < this, else NaN + flag


# ─────────────────────────── scoring core ───────────────────────────


def _to_num(v) -> float:
    """Coerce a REDCap cell to float; blank / non-numeric → NaN."""
    if v is None:
        return float("nan")
    if isinstance(v, float) and np.isnan(v):
        return float("nan")
    s = str(v).strip()
    if s == "" or s.lower() in {"nan", "na", "n/a", "."}:
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def _reverse(value: float, item_min: int, item_max: int) -> float:
    """Reverse-score one item: e.g. 0↔4, 1↔3, 2=2 for a 0–4 item."""
    return item_min + item_max - value


def _score_subscale(values: list, n_items_total: int, multiplier: int):
    """Score one (sub)scale from its AVAILABLE item values.

    Returns (score, flagged). Prorates if <MISSING_THRESHOLD of items missing,
    otherwise NaN + flagged=True. Proration = mean(available) × n_items × multiplier.
    """
    n_avail = len(values)
    n_missing = n_items_total - n_avail
    miss_frac = n_missing / n_items_total if n_items_total else 1.0
    if n_avail == 0 or miss_frac >= MISSING_THRESHOLD:
        return float("nan"), True
    if n_missing == 0:
        raw = sum(values)
    else:
        raw = (sum(values) / n_avail) * n_items_total  # prorate to full item count
    return raw * multiplier, False


def score_record(row: dict) -> dict:
    """Score every configured scale for one participant×timepoint row.

    `row` is a mapping of REDCap field name → value. Returns a flat dict of
    {<subscale>: score, <subscale>_flag: bool}.
    """
    out = {}
    for _scale_name, cfg in CONFIG["scales"].items():
        imin, imax = cfg["item_min"], cfg["item_max"]
        rev = set(cfg["reverse_items"])
        # item number → (reverse-applied) value, NaN if missing or OUT OF RANGE. An out-of-
        # range REDCap value (miscode / bad export) is dropped to NaN and the affected
        # subscale is flagged, so it cannot silently produce a plausible-but-wrong score.
        vals = {}
        invalid = set()
        for item_no, field in cfg["items"].items():
            v = _to_num(row.get(field, float("nan")))
            if np.isfinite(v) and not (imin <= v <= imax):
                invalid.add(item_no)
                v = float("nan")
            elif np.isfinite(v) and item_no in rev:
                v = _reverse(v, imin, imax)
            vals[item_no] = v
        for sub_name, sub in cfg["subscales"].items():
            avail = [vals[i] for i in sub["items"] if np.isfinite(vals[i])]
            score, flagged = _score_subscale(avail, len(sub["items"]), sub["multiplier"])
            sub_invalid = bool(invalid & set(sub["items"]))
            out[sub_name] = round(score, 2) if np.isfinite(score) else float("nan")
            out[f"{sub_name}_flag"] = bool(flagged or sub_invalid)
    return out


SUBSCALES = [s for cfg in CONFIG["scales"].values() for s in cfg["subscales"]]


# ─────────────────────────── data loading ───────────────────────────


def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def load_redcap_api() -> pd.DataFrame:
    """Pull all records via the REDCap API (content=record, flat, raw).

    Reads REDCAP_URL and REDCAP_TOKEN from the environment.
    """
    import requests

    url = os.environ.get("REDCAP_URL")
    token = os.environ.get("REDCAP_TOKEN")
    if not url or not token:
        raise SystemExit("ERROR: set REDCAP_URL and REDCAP_TOKEN env vars to use --redcap-api.")
    payload = {
        "token": token,
        "content": "record",
        "format": "csv",
        "type": "flat",
        "rawOrLabel": "raw",
        "rawOrLabelHeaders": "raw",
        "exportCheckboxLabel": "false",
        "returnFormat": "json",
    }
    resp = requests.post(url, data=payload, timeout=60)
    resp.raise_for_status()
    return pd.read_csv(io.StringIO(resp.text), dtype=str)


# ─────────────────────────── orchestration ───────────────────────────


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Score every row → long DataFrame keyed by participant + timepoint."""
    rid_col = CONFIG["record_id_col"]
    tp_col = CONFIG["timepoint_col"]
    tp_map = CONFIG["timepoint_map"]
    if rid_col not in df.columns:
        raise SystemExit(f"ERROR: record_id column '{rid_col}' not found. Edit CONFIG['record_id_col'].")
    if tp_col not in df.columns:
        raise SystemExit(f"ERROR: timepoint column '{tp_col}' not found. Edit CONFIG['timepoint_col'].")

    rows = []
    for _, r in df.iterrows():
        raw_tp = str(r.get(tp_col, "")).strip()
        timepoint = tp_map.get(raw_tp, raw_tp)  # leave unmapped values as-is
        scored = score_record(r.to_dict())
        rows.append({
            "participant": str(r.get(rid_col, "")).strip(),
            "timepoint": timepoint,
            **scored,
        })
    out = pd.DataFrame(rows)
    lead = ["participant", "timepoint"]
    return out[lead + [c for c in out.columns if c not in lead]]


def compute_deltas(long: pd.DataFrame) -> pd.DataFrame:
    """Per-participant PRE→POST delta and % change for each (sub)scale."""
    rows = []
    for pid, g in long.groupby("participant"):
        pre = g[g["timepoint"] == "pre"]
        post = g[g["timepoint"] == "post"]
        if pre.empty or post.empty:
            continue
        # Duplicate (participant, timepoint) rows mean an ambiguous record (e.g. scored
        # twice). Flag it loudly and use the first of each rather than silently picking one.
        dup = len(pre) > 1 or len(post) > 1
        if dup:
            print(f"⚠ {pid}: duplicate rows ({len(pre)} pre, {len(post)} post) — using the "
                  f"first of each; resolve the duplicate in REDCap.", file=sys.stderr)
        pre, post = pre.iloc[0], post.iloc[0]
        row = {"participant": pid, "dup_flag": bool(dup)}
        for s in SUBSCALES:
            a, b = pre.get(s, np.nan), post.get(s, np.nan)
            a = float(a) if pd.notna(a) else np.nan
            b = float(b) if pd.notna(b) else np.nan
            d = b - a if (np.isfinite(a) and np.isfinite(b)) else np.nan
            pct = (d / abs(a) * 100.0) if (np.isfinite(d) and a not in (0, np.nan)) else np.nan
            row[f"{s}_pre"] = a
            row[f"{s}_post"] = b
            row[f"{s}_delta"] = round(d, 2) if np.isfinite(d) else np.nan
            row[f"{s}_pctchange"] = round(pct, 1) if np.isfinite(pct) else np.nan
            # Carry the subscale quality flag forward: a delta built on a prorated
            # (mean-imputed) or out-of-range-repaired subscale must not look identical to one
            # from two clean subscales in the deltas file (the file analysts read directly).
            pf, qf = pre.get(f"{s}_flag", False), post.get(f"{s}_flag", False)
            row[f"{s}_flag"] = bool((pd.notna(pf) and pf) or (pd.notna(qf) and qf))
        rows.append(row)
    return pd.DataFrame(rows)


# ─────────────────────────── CLI ───────────────────────────


def main():
    ap = argparse.ArgumentParser(
        description="Score validated self-report scales (PSS-10, PANAS-20, DASS-21) from a REDCap export."
    )
    ap.add_argument("export", nargs="?", help="REDCap CSV export (omit if using --redcap-api)")
    ap.add_argument("--redcap-api", action="store_true",
                    help="pull records via the REDCap API (REDCAP_URL / REDCAP_TOKEN env vars)")
    ap.add_argument("--csv", default=str(HERE / "selfreport_scores.csv"), help="output long CSV path")
    args = ap.parse_args()

    if args.redcap_api:
        print("Pulling records via REDCap API…")
        df = load_redcap_api()
    elif args.export:
        df = load_csv(args.export)
    else:
        ap.error("provide a REDCap CSV export path, or use --redcap-api")

    long = score_dataframe(df)
    long.to_csv(args.csv, index=False, encoding="utf-8")
    print(f"\nScored {len(long)} participant×timepoint rows from {len(df)} REDCap records.")

    # Per participant×timepoint scores
    print("\n── Scores (long, joins the other tables on participant+timepoint) ──")
    show = ["participant", "timepoint"] + SUBSCALES
    print(long[show].to_string(index=False))

    # Flag any subscales the scorer marked unreliable (>20% missing items → NaN, OR an
    # out-of-range item value that was dropped and the subscale flagged).
    flagged = []
    for s in SUBSCALES:
        fcol = f"{s}_flag"
        if fcol in long.columns:
            n = int(long[fcol].sum())
            if n:
                flagged.append(f"{s}: {n} row(s)")
    if flagged:
        print("\n  ⚠ flagged (>20% missing items OR out-of-range values dropped) — "
              + "; ".join(flagged))

    # Per-participant PRE→POST deltas
    deltas = compute_deltas(long)
    if not deltas.empty:
        deltas_path = str(Path(args.csv).with_name(Path(args.csv).stem + "_deltas.csv"))
        deltas.to_csv(deltas_path, index=False, encoding="utf-8")
        print("\n── PRE → POST change (within-participant; the analysis unit) ──")
        for _, r in deltas.iterrows():
            print(f"\n  participant {r['participant']}:")
            for s in SUBSCALES:
                a, b, d, p = r[f"{s}_pre"], r[f"{s}_post"], r[f"{s}_delta"], r[f"{s}_pctchange"]
                if pd.notna(d):
                    print(f"    {s:18s} {a:6.1f} → {b:6.1f}   Δ={d:+6.1f}   ({p:+.1f}%)")
                else:
                    print(f"    {s:18s} {'n/a':>6s} → {'n/a':>6s}   (incomplete at one timepoint)")
        print(f"\nSaved deltas → {deltas_path}")
    else:
        print("\n  (No participant has BOTH pre and post — deltas skipped.)")

    print(f"Saved scores → {args.csv}")


if __name__ == "__main__":
    sys.exit(main())
