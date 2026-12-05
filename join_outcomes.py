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

Linkage: participant and timepoint are read as TEXT ("001" stays "001"), and every source is
matched on participant_ids.join_key (the app's ID rule — only letters, digits, . _ - kept —
with case ignored), so REDCap's "EASE 001" meets the app's "EASE001". Every row of a participant
shows ONE ID: the app's (its runs/ folder name) when it has one, else the first CSV's, in that
canonical form. IDs present in one source but not another are listed in the report.

Scoring v2 (from the app's result JSONs; pair-level, on BOTH rows of a participant with a pre
AND a post capture, blank otherwise): scoring_version, face_v2_verdict, voice_v2_verdict,
v2_qc_blocks, v2_qc_warnings — the in-app report's own decisions (scoring.score_v2 on the same
two JSONs), so a group analysis can leave out a pair the report refused to score. Also on both
rows of any pre/post pair: vocal_arousal_index_delta (post − pre of the va_vocal_arousal_index
shown), BLANK when the index's finite components differ pre vs post (its Δ would then move with
no real change). face_status / voice_status are per timepoint.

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

import scoring
import v2_export
from participant_ids import join_key, normalize_participant

HERE = Path(__file__).parent
KEYS = ["participant", "timepoint"]
_JKEY = "_join_key"            # internal: participant_ids.join_key(participant); never written out
_ON = [_JKEY, "timepoint"]     # what every source is matched / de-duplicated on
# Pair-level columns (see the module docstring) and the per-timepoint statuses — QC metadata and a
# derived Δ, not measurements, so they never count as channel coverage.
PAIR_COLS = v2_export.V2_COLS + ["vocal_arousal_index_delta"]
STATUS_COLS = ["face_status", "voice_status"]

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
    df = pd.read_csv(path, dtype={k: str for k in KEYS})  # IDs are text: "001" must stay "001"
    if not set(KEYS).issubset(df.columns):
        return None
    df = _norm_keys(df)
    dup = df.assign(**{_JKEY: df["participant"].map(join_key)}).duplicated(_ON)
    n_dup = int(dup.sum())
    if n_dup:
        df = df[~dup]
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
               "_order": order, "_fname": fname, "_mtime": fp.stat().st_mtime, "_doc": d,
               "redcap_id": d.get("redcap_id"), "selfreport_done": d.get("selfreport_done"),
               "pipeline_epoch": prov.get("pipeline_epoch") if isinstance(prov, dict) else None,
               "face_status": d.get("face_status"), "voice_status": d.get("voice_status")}
        for k in _FACE_KEYS:
            if k in face:
                row[f"face_{k}"] = face[k]
        # Voice acoustics (eGeMAPS) live ONLY in result.json now that raw clips are deleted —
        # lift them into va_* so the merged table keeps the voice channel (previously dropped:
        # the JSON's voice_stress was declared known but never lifted into columns).
        vs = d.get("voice_stress") or {}
        if isinstance(vs, dict) and "error" not in vs:
            # an older muted run stored the voiced-only values as 0.0: lift them blank, as the
            # current analyzer stores them, so neither they nor the arousal Δ read as real values
            vs = scoring.blank_unvoiced(vs)
            for k, val in vs.items():
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    continue
                row[f"va_{k}"] = val
            # voiced time as scoring reads it (rebuilt for runs saved before voiced_s existed) and
            # the no-voicing flag, blank when it can't be told — so a muted row is visible here
            voiced = scoring._voiced_s(vs)
            if voiced is not None:
                row["va_voiced_s"] = voiced
            row["voice_no_voiced_speech"] = None if voiced is None else voiced == 0
        rows.append(row)
    if not rows:
        return None, warns
    df = pd.DataFrame(rows)
    df = _norm_keys(df)
    df[_JKEY] = df["participant"].map(join_key)
    # Several captures may share (participant, timepoint) — keep the newest by CAPTURE time
    # (filename stamp), with mtime then filename as deterministic tiebreaks for same-stamp files.
    df = df.sort_values(["_order", "_mtime", "_fname"]).drop_duplicates(_ON, keep="last")
    df = _add_pair_columns(df)
    # internal helpers — never leak into the CSV
    df = df.drop(columns=["_order", "_fname", "_mtime", "_doc", _JKEY])
    return df, warns


def _pairs(keys, timepoints):
    """[(i, j)] row positions of each participant's pre (i) and post (j) row."""
    pos = {(k, tp): i for i, (k, tp) in enumerate(zip(keys, timepoints))}
    return [(i, pos[(k, "post")]) for (k, tp), i in pos.items() if tp == "pre" and (k, "post") in pos]


def _add_pair_columns(df: pd.DataFrame) -> pd.DataFrame:
    """The V2 columns on BOTH rows of every participant with a pre AND a post capture (the newest
    of each, already chosen): the in-app report's own decisions — v2_export.v2_columns runs
    scoring.score_v2 on these two result JSONs exactly as the report runs it on the session."""
    df = df.copy()
    vals = {c: [None] * len(df) for c in v2_export.V2_COLS}
    docs = df["_doc"].tolist()
    for i, j in _pairs(df[_JKEY], df["timepoint"]):
        for c, v in v2_export.v2_columns(docs[i], docs[j]).items():
            vals[c][i] = vals[c][j] = v
    for c in v2_export.V2_COLS:
        df[c] = vals[c]
    return df


def _add_arousal_delta(merged: pd.DataFrame) -> pd.DataFrame:
    """vocal_arousal_index_delta on BOTH rows of every participant with a pre AND a post row:
    post − pre of the va_vocal_arousal_index the table shows, BLANK when the index's finite
    components (va_F0_mean_semitone, va_jitter, va_shimmer_dB, va_loudness_mean) differ pre vs post —
    the index averages whichever are finite, so that Δ would move with no real change."""
    merged = merged.copy()
    vals = [None] * len(merged)
    keys = [k for k in v2_export.AROUSAL_COMPONENTS + ("vocal_arousal_index",) if f"va_{k}" in merged.columns]
    voice = [{k: r[f"va_{k}"] for k in keys} for _, r in merged.iterrows()]
    for i, j in _pairs(merged["participant"].map(join_key), merged["timepoint"]):
        vals[i] = vals[j] = v2_export.arousal_index_delta(voice[i], voice[j])
    merged["vocal_arousal_index_delta"] = [float("nan") if v is None else v for v in vals]
    return merged


def _merge(left: pd.DataFrame, right: pd.DataFrame, suffixes=("_x", "_y")) -> pd.DataFrame:
    """OUTER join of two key tables on participant_ids.join_key + timepoint — never on raw ID
    text, so "EASE 001" / "ease001" / "EASE001" are one participant. Keeps the left table's
    participant text, else the right's (build_merged then shows one ID per participant)."""
    left = left.assign(**{_JKEY: left["participant"].map(join_key)})
    right = right.assign(**{_JKEY: right["participant"].map(join_key)})
    m = left.merge(right.rename(columns={"participant": "_participant_r"}), on=_ON, how="outer",
                   suffixes=suffixes)
    m["participant"] = m["participant"].combine_first(m["_participant_r"])
    return m.drop(columns=["_participant_r", _JKEY])


def _unmatched_ids(sources) -> list:
    """Report lines: for each source, the participant IDs (as that source wrote them) that another
    source lacks — matched on join_key, so a line here is a participant that cannot join."""
    ids = [(name, {join_key(p): p for p in df["participant"].unique()}) for name, df in sources]
    lines = []
    for name_a, a in ids:
        for name_b, b in ids:
            only = sorted(a[k] for k in a.keys() - b.keys()) if name_a != name_b else []
            if only:
                lines.append(f"  ⚠ {name_a}: {len(only)} participant ID(s) not in {name_b} → {', '.join(only)}")
    if lines:
        lines.insert(0, "  ⚠ Participant IDs that do NOT match across sources (compared by the app's ID rule — "
                        "letters, digits, . _ - kept, case ignored); their rows cannot join:")
    return lines


def build_merged(base_dir: Path, runs_dir: Path):
    """Merge all available sources → (merged_df, report_lines)."""
    report = []
    merged = None
    sources = []  # (label, table) for the unmatched-ID report

    for prefix, fname in CSV_SOURCES:
        res = load_csv_source(prefix, base_dir / fname)
        if res is None:
            report.append(f"  – {fname:24s} not found — skipped")
            continue
        df, n_dup = res
        dup_note = f"  (dropped {n_dup} duplicate key rows)" if n_dup else ""
        report.append(f"  + {fname:24s} {len(df):3d} rows, {df.shape[1] - 2:2d} cols → {prefix}_*{dup_note}")
        sources.append((fname, df))
        merged = df if merged is None else _merge(merged, df)

    emo, emo_warns = load_emotion_json(runs_dir)
    if emo is None:
        report.append(f"  – {'runs/**/result*.json':24s} none found — skipped")
    else:
        n_cols = emo.shape[1] - len(KEYS)
        report.append(f"  + {'runs/**/result*.json':24s} {len(emo):3d} rows, {n_cols:2d} cols → face_* / va_*")
        sources.append(("runs/**/result*.json", emo))
        if merged is None:
            merged = emo
        else:
            # A separate voice_features.csv may also contribute va_* columns; coalesce any
            # overlap (prefer the CSV value, fall back to the app's result.json) instead of
            # letting pandas emit _x/_y duplicate columns.
            overlap = [c for c in emo.columns if c not in KEYS and c in merged.columns]
            merged = _merge(merged, emo, suffixes=("", "_app"))
            for c in overlap:
                merged[c] = merged[c].combine_first(merged[f"{c}_app"])
                merged = merged.drop(columns=[f"{c}_app"])
    report.extend(emo_warns)
    report.extend(_unmatched_ids(sources))

    if merged is not None:
        # ONE shown ID per participant on every row: the app's (its runs/ folder name) when it has
        # one, else the first CSV's, in the canonical form — so a group-by never splits a person.
        shown = {}
        for _, df in sorted(sources, key=lambda s: s[1] is not emo):  # stable: CSVs keep their order
            for p in df["participant"]:
                shown.setdefault(join_key(p), normalize_participant(p))
        merged["participant"] = merged["participant"].map(lambda p: shown[join_key(p)])
        merged = _add_arousal_delta(merged)
        merged = merged.sort_values(KEYS).reset_index(drop=True)
    return merged, report


# ─────────────────────────── CLI ───────────────────────────


def _coverage(merged: pd.DataFrame) -> str:
    """One-line per-source coverage: how many rows have any column from each source."""
    tags = {"sr_": "self-report", "va_": "voice-acoustics", "face_": "face-AU"}
    out = []
    for pre, name in tags.items():
        cols = [c for c in merged.columns if c.startswith(pre) and c not in PAIR_COLS + STATUS_COLS]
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
