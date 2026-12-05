"""EASE Framework — merge all outcome channels into one analysis-ready table.

Joins every per-participant/timepoint output produced by the other modules into a
single wide table keyed on **participant + timepoint**, ready to load into R /
pandas for the within-subject pre→post analysis.

Reduced channel set (schema v4): self-report + face (OpenFace) + voice acoustics.
Sources merged (each contributes source-prefixed columns; any missing source is
skipped with a note):

    selfreport_scores.csv  → sr_*    (PSS-10, PANAS, DASS — the PRIMARY endpoint)
    voice_features.csv     → va_*    (openSMILE / eGeMAPS acoustics + vocal_arousal_index)
    runs/**/result.json    → face_*  (OpenFace 3.0 AUs: duchenne / tension_au / face_score)

The CSVs key on participant+timepoint; the face AUs come only from the webapp's
result.json. (The wav2vec2 voice-emotion and linguistic channels were removed, and
rPPG HR/HRV was fully removed — so their CSV sources and JSON keys are gone.)

The merge is an OUTER join: a participant×timepoint with data from ANY source
appears, with NaN where a channel is missing — so partial data is never dropped.

CLI:
    python join_outcomes.py
    python join_outcomes.py --dir . --runs runs --out ease_merged.csv

Analysis unit: within-participant pre→post change. This module only assembles the
table; statistics are done downstream.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
KEYS = ["participant", "timepoint"]

# (source prefix, CSV filename). Reduced channel set (schema v4): self-report + voice
# acoustics only. Heart-rate and linguistic CSV sources were removed with rPPG
# (fully removed) and linguistic (deleted) channels.
CSV_SOURCES = [
    ("sr", "selfreport_scores.csv"),
    ("va", "voice_features.csv"),
]

# Webapp result.json → which fields to lift into the table.
# Face channel is AU-only (OpenFace 3.0): smile-vs-tension AUs, no emotion.
_FACE_KEYS = ["duchenne", "tension_au", "face_score", "AU01", "AU04", "AU06", "AU09", "AU12"]
_LABEL_TO_TIMEPOINT = {"baseline": "pre", "pre": "pre", "post": "post", "followup": "post"}
# Top-level result.json keys this join knows about. A NEW key (e.g. a new biomarker
# channel added to _save_run) will be flagged so it is never silently dropped.
# "provenance" (added 2026-10, still schema v4) describes the pipeline, not a channel: only
# its pipeline_epoch is lifted (as `pipeline_epoch`; blank for runs saved before 2026-10).
EXPECTED_SCHEMA_VERSION = 4
_KNOWN_RESULT_KEYS = {"schema_version", "participant", "timepoint", "time", "label",
                      "redcap_id", "selfreport_done", "audio_missing",
                      "face", "scores", "voice_stress",
                      "face_status", "voice_status", "silent_speech_flag",
                      "provenance"}


def _norm_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for k in KEYS:
        df[k] = df[k].astype(str).str.strip()
    return df


def load_csv_source(prefix: str, path: Path):
    """Load one CSV, normalize keys, dedupe, and source-prefix non-key columns.
    Returns (df, n_duplicates) or None if the file is missing / lacks join keys."""
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if not set(KEYS).issubset(df.columns):
        return None
    df = _norm_keys(df)
    n_dup = int(df.duplicated(KEYS).sum())
    if n_dup:
        df = df.drop_duplicates(KEYS, keep="first")
    df = df.rename(columns={c: f"{prefix}_{c}" for c in df.columns if c not in KEYS})
    return df, n_dup


def load_emotion_json(runs_dir: Path):
    """Parse runs/**/result*.json (webapp / ease_prepost.py) into a key+emotion table.

    Append-only captures write result-<ts>.json (legacy: result.json); the NEWEST file
    per participant×timepoint wins, chosen by file modification time. Lifts face emotion
    → face_*, voice emotion → vemo_*, composite → emo_composite. Returns (df_or_None, warnings)."""
    warns = []
    if not runs_dir.exists():
        return None, warns
    files = list(runs_dir.glob("**/result.json")) + list(runs_dir.glob("**/result-*.json"))
    rows = []
    for fp in files:
        try:
            d = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            warns.append(f"⚠ unreadable {fp.name} — skipped")
            continue
        sv = d.get("schema_version")
        if sv is not None and sv != EXPECTED_SCHEMA_VERSION:
            warns.append(f"⚠ {fp.name}: schema_version={sv} (join expects {EXPECTED_SCHEMA_VERSION}) — some fields may be missed")
        unknown = set(d.keys()) - _KNOWN_RESULT_KEYS
        if unknown:
            warns.append(f"⚠ {fp.name}: unknown channel(s) {sorted(unknown)} NOT lifted into the table — extend join_outcomes")
        timepoint = d.get("timepoint") or _LABEL_TO_TIMEPOINT.get(str(d.get("label", "")).lower())
        if not timepoint:
            continue
        participant = str(d.get("participant", "") or "").strip()
        face = d.get("face") or {}
        # Capture order from the FILENAME stamp (result-<ISO>.json is lexicographically
        # monotonic with capture time); a bare legacy result.json predates the append-only
        # scheme → treat as oldest. Filesystem mtime is only a deterministic tiebreak, never
        # the primary key — so copy / restore / cloud-sync (which reset mtimes to arbitrary
        # order) can no longer make an OLDER capture silently win the pre/post row.
        fname = fp.name
        order = fname[len("result-"):-len(".json")] if (
            fname.startswith("result-") and fname.endswith(".json")) else ""
        prov = d.get("provenance")
        row = {"participant": participant, "timepoint": timepoint,
               "_order": order, "_fname": fname, "_mtime": fp.stat().st_mtime,
               "redcap_id": d.get("redcap_id"), "selfreport_done": d.get("selfreport_done"),
               "pipeline_epoch": prov.get("pipeline_epoch") if isinstance(prov, dict) else None}
        for k in _FACE_KEYS:
            if k in face:
                row[f"face_{k}"] = face[k]
        # Voice acoustics (eGeMAPS) live ONLY in result.json now that raw clips are deleted —
        # lift them into va_* so the merged table keeps the voice channel (previously dropped:
        # the JSON's voice_stress was declared known but never lifted into columns).
        vs = d.get("voice_stress") or {}
        if isinstance(vs, dict) and "error" not in vs:
            for k, val in vs.items():
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    continue
                row[f"va_{k}"] = val
        rows.append(row)
    if not rows:
        return None, warns
    df = pd.DataFrame(rows)
    df = _norm_keys(df)
    # Several captures may share (participant, timepoint) — keep the newest by CAPTURE time
    # (filename stamp), with mtime then filename as deterministic tiebreaks for same-stamp files.
    df = df.sort_values(["_order", "_mtime", "_fname"]).drop_duplicates(KEYS, keep="last")
    df = df.drop(columns=["_order", "_fname", "_mtime"])  # internal helpers — never leak into the CSV
    return df, warns


def build_merged(base_dir: Path, runs_dir: Path):
    """Merge all available sources → (merged_df, report_lines)."""
    report = []
    merged = None

    for prefix, fname in CSV_SOURCES:
        res = load_csv_source(prefix, base_dir / fname)
        if res is None:
            report.append(f"  – {fname:24s} not found — skipped")
            continue
        df, n_dup = res
        dup_note = f"  (dropped {n_dup} duplicate key rows)" if n_dup else ""
        report.append(f"  + {fname:24s} {len(df):3d} rows, {df.shape[1] - 2:2d} cols → {prefix}_*{dup_note}")
        merged = df if merged is None else merged.merge(df, on=KEYS, how="outer")

    emo, emo_warns = load_emotion_json(runs_dir)
    if emo is None:
        report.append(f"  – {'runs/**/result*.json':24s} none found — skipped")
    else:
        n_cols = emo.shape[1] - len(KEYS)
        report.append(f"  + {'runs/**/result*.json':24s} {len(emo):3d} rows, {n_cols:2d} cols → face_* / va_*")
        if merged is None:
            merged = emo
        else:
            # A separate voice_features.csv may also contribute va_* columns; coalesce any
            # overlap (prefer the CSV value, fall back to the app's result.json) instead of
            # letting pandas emit _x/_y duplicate columns.
            overlap = [c for c in emo.columns if c not in KEYS and c in merged.columns]
            merged = merged.merge(emo, on=KEYS, how="outer", suffixes=("", "_app"))
            for c in overlap:
                merged[c] = merged[c].combine_first(merged[f"{c}_app"])
                merged = merged.drop(columns=[f"{c}_app"])
    report.extend(emo_warns)

    if merged is not None:
        merged = merged.sort_values(KEYS).reset_index(drop=True)
    return merged, report


# ─────────────────────────── CLI ───────────────────────────


def _coverage(merged: pd.DataFrame) -> str:
    """One-line per-source coverage: how many rows have any column from each source."""
    tags = {"sr_": "self-report", "va_": "voice-acoustics", "face_": "face-AU"}
    out = []
    for pre, name in tags.items():
        cols = [c for c in merged.columns if c.startswith(pre)]
        if not cols:
            continue
        n = int(merged[cols].notna().any(axis=1).sum())
        out.append(f"{name} {n}/{len(merged)}")
    return " · ".join(out)


def main():
    ap = argparse.ArgumentParser(description="Merge all EASE outcome channels into one table.")
    ap.add_argument("--dir", default=str(HERE), help="folder holding the *.csv outputs")
    ap.add_argument("--runs", default=str(HERE / "runs"), help="folder of webapp emotion result.json files")
    ap.add_argument("--out", default=str(HERE / "ease_merged.csv"), help="merged output CSV path")
    args = ap.parse_args()

    print("Merging EASE outcome channels on participant + timepoint…")
    merged, report = build_merged(Path(args.dir), Path(args.runs))
    print("\n".join(report))

    if merged is None or merged.empty:
        print("\nNo outcome files found — nothing to merge. Run the channel modules first.")
        return 1

    merged.to_csv(args.out, index=False, encoding="utf-8")
    print(f"\nMerged table: {len(merged)} participant×timepoint rows × {merged.shape[1]} columns")
    print(f"Coverage: {_coverage(merged)}")
    print(f"\nParticipants: {sorted(merged['participant'].unique())}")
    print(f"Saved → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
