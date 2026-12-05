"""Regression tests for the offline-path codex-review fixes (run in .venv).

  • P1 join_outcomes lifts result.json voice_stress into va_* (was dropped → voice lost)
  • P1 selfreport_scores validates item ranges (out-of-range → dropped + subscale flagged)
  • P1 selfreport_scores compute_deltas flags duplicate (participant, timepoint) rows

Run:  .venv/bin/python test_offline_fixes.py     (exit 0 = PASS, 1 = FAIL)
"""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import join_outcomes as J
import selfreport_scores as S


def main() -> int:
    checks = []

    # ── join_outcomes: voice_stress → va_* ──
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td)
        d = runs / "P01_pre"
        d.mkdir()
        (d / "result-1.json").write_text(json.dumps({
            "schema_version": 4, "participant": "P01", "timepoint": "pre", "time": "t",
            "redcap_id": "R1", "selfreport_done": True,
            "face": {"duchenne": 0.6, "tension_au": 0.1, "face_score": 0.5},
            "voice_stress": {"F0_mean_semitone": 28.0, "loudness_mean": 0.7, "HNR_dB": 12.0,
                             "vocal_arousal_index": -0.2, "duration_s": 20.0,
                             "sample_rate_hz": 16000, "file": "x.wav"},
        }))
        df, warns = J.load_emotion_json(runs)
        cols = set(df.columns)
        checks.append(("voice F0 lifted to va_", "va_F0_mean_semitone" in cols))
        checks.append(("voice loudness lifted to va_", "va_loudness_mean" in cols))
        checks.append(("vocal_arousal_index lifted to va_", "va_vocal_arousal_index" in cols))
        checks.append(("sample_rate_hz lifted to va_", "va_sample_rate_hz" in cols))
        checks.append(("non-numeric 'file' NOT lifted", "va_file" not in cols))
        checks.append(("face still lifted alongside voice", "face_face_score" in cols))
        checks.append(("voice_stress not flagged as unknown channel",
                       not any("unknown channel" in w for w in warns)))

    # ── join_outcomes: build_merged coalesces overlapping va_ (CSV + JSON), no _x/_y/_app ──
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        runs = base / "runs"
        d = runs / "P01_pre"
        d.mkdir(parents=True)
        (d / "result-1.json").write_text(json.dumps({
            "schema_version": 4, "participant": "P01", "timepoint": "pre", "time": "t",
            "redcap_id": "R1", "selfreport_done": True,
            "face": {"face_score": 0.5},
            "voice_stress": {"F0_mean_semitone": 28.0, "loudness_mean": 0.7},  # va_F0_mean_semitone overlaps CSV
        }))
        # a voice_features.csv whose RAW cols become va_* via load_csv_source: F0_mean_semitone
        # overlaps the JSON's va_F0_mean_semitone (different value), plus a CSV-only column.
        (base / "voice_features.csv").write_text(
            "participant,timepoint,F0_mean_semitone,csv_only\nP01,pre,99.0,7.0\n")
        merged, _rep = J.build_merged(base, runs)
        mcols = list(merged.columns)
        checks.append(("merge: no _x/_y/_app suffix leakage",
                       not any(c.endswith(("_x", "_y", "_app")) for c in mcols)))
        checks.append(("merge: single va_F0_mean_semitone column", mcols.count("va_F0_mean_semitone") == 1))
        checks.append(("merge: CSV value wins the coalesce (99.0)",
                       float(merged.iloc[0]["va_F0_mean_semitone"]) == 99.0))
        checks.append(("merge: JSON-only va col preserved (loudness)", "va_loudness_mean" in mcols))
        checks.append(("merge: CSV-only va col preserved", "va_csv_only" in mcols))

    # ── selfreport: range validation ──
    valid = {f"pss_{i}": 2 for i in range(1, 11)}        # all in-range 0..4
    out = S.score_record(valid)
    checks.append(("valid PSS scores finite", np.isfinite(out["PSS10_total"])))
    checks.append(("valid PSS not flagged", out["PSS10_total_flag"] is False))

    bad = dict(valid)
    bad["pss_3"] = 9                                     # out of range (>4)
    out_bad = S.score_record(bad)
    checks.append(("out-of-range item → subscale flagged", out_bad["PSS10_total_flag"] is True))

    # ── selfreport: duplicate timepoint detection ──
    long = pd.DataFrame([
        {"participant": "P1", "timepoint": "pre", "PSS10_total": 20.0},
        {"participant": "P1", "timepoint": "pre", "PSS10_total": 22.0},   # duplicate pre
        {"participant": "P1", "timepoint": "post", "PSS10_total": 15.0},
        {"participant": "P2", "timepoint": "pre", "PSS10_total": 18.0},
        {"participant": "P2", "timepoint": "post", "PSS10_total": 17.0},
    ])
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        deltas = S.compute_deltas(long).set_index("participant")
    checks.append(("duplicate pre rows → dup_flag True", bool(deltas.loc["P1", "dup_flag"]) is True))
    checks.append(("clean participant → dup_flag False", bool(deltas.loc["P2", "dup_flag"]) is False))
    # the warning states the rule that settled it (no event names here → equally canonical/complete
    # → the first row), never a silent row-order pick
    checks.append(("duplicate warning names the participant + states the rule",
                   "P1" in err.getvalue() and "canonical" in err.getvalue() and "first" in err.getvalue()))
    checks.append(("tie → the first pre row is used (20.0)", float(deltas.loc["P1", "PSS10_total_pre"]) == 20.0))

    print("── codex-review fixes (offline: join + selfreport) ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
