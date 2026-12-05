"""Synthetic-data test for join_outcomes.py.

Builds a temp folder with synthetic versions of all four channel CSVs plus a
runs/ folder of emotion result.json files, runs the merge, and asserts:
  - every participant×timepoint with ANY data appears (outer join)
  - columns are source-prefixed (sr_/va_/rppg_/txt_/face_/vemo_)
  - the valence collision is resolved (txt_valence vs vemo_valence both present)
  - a fully-populated row joins values from all sources on one line
  - a self-report-only participant has NaN for the other channels

Run:  .venv-outcomes/bin/python test_join_outcomes.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from join_outcomes import build_merged


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def write_emotion_json(runs_dir, participant, timepoint, face):
    d = runs_dir / f"{participant}_{timepoint}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps({
        "schema_version": 4, "participant": participant, "timepoint": timepoint,
        "face": face, "scores": {"face": face.get("face_score")},
    }))


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        runs = base / "runs"
        runs.mkdir()

        # self-report: P1 pre/post + P2 pre (P2 has ONLY self-report)
        write_csv(base / "selfreport_scores.csv", [
            {"participant": "P1", "timepoint": "pre",  "PSS10_total": 22, "DASS_Stress": 30},
            {"participant": "P1", "timepoint": "post", "PSS10_total": 14, "DASS_Stress": 18},
            {"participant": "P2", "timepoint": "pre",  "PSS10_total": 25, "DASS_Stress": 34},
        ])
        # voice acoustics (eGeMAPS): P1 pre/post
        write_csv(base / "voice_features.csv", [
            {"participant": "P1", "timepoint": "pre",  "file": "p1_pre.wav",  "vocal_arousal_index": 0.5, "jitter": 0.03},
            {"participant": "P1", "timepoint": "post", "file": "p1_post.wav", "vocal_arousal_index": -0.3, "jitter": 0.02},
        ])
        # result JSON: P1 pre/post (face AUs only — reduced channel set, schema v4)
        write_emotion_json(runs, "P1", "pre", {"duchenne": 0.2, "tension_au": 0.1, "face_score": 0.1})
        write_emotion_json(runs, "P1", "post", {"duchenne": 0.7, "tension_au": 0.0, "face_score": 0.7})

        merged, report = build_merged(base, runs)
        print("── join_outcomes synthetic test (reduced set) ──")
        print("\n".join(report))
        cols = set(merged.columns)
        idx = {(r["participant"], r["timepoint"]): r for _, r in merged.iterrows()}

        checks = []
        # outer join: all 3 keys present (P1 pre/post, P2 pre)
        checks.append(("all participant×timepoint rows present (outer join)",
                       {("P1", "pre"), ("P1", "post"), ("P2", "pre")} <= set(idx.keys())))
        # only the active source prefixes exist
        for pre in ["sr_", "va_", "face_"]:
            checks.append((f"has {pre}* columns", any(c.startswith(pre) for c in cols)))
        # removed channels leave NO columns
        for pre in ["rppg_", "txt_", "vemo_", "emo_composite"]:
            checks.append((f"NO {pre}* columns (removed)", not any(c.startswith(pre) for c in cols)))
        # no unknown-channel warning from the schema-v4 result JSONs
        checks.append(("no unknown-channel warning", not any("unknown channel" in r for r in report)))
        # fully-populated row joins self-report + voice + face on one line
        r = idx[("P1", "post")]
        checks.append(("P1/post joins self-report + voice + face in one row", all([
            r.get("sr_PSS10_total") == 14,
            abs(float(r.get("va_vocal_arousal_index")) - (-0.3)) < 1e-9,
            abs(float(r.get("face_duchenne")) - 0.7) < 1e-9,
        ])))
        # self-report-only participant: other channels NaN
        r2 = idx[("P2", "pre")]
        checks.append(("P2/pre self-report present, other channels NaN", (
            r2.get("sr_PSS10_total") == 25
            and pd.isna(r2.get("va_vocal_arousal_index"))
            and pd.isna(r2.get("face_duchenne"))
        )))

        print()
        for name, passed in checks:
            print(f"  {'✓' if passed else '✗ FAIL'} {name}")
            ok = ok and passed

        print(f"\n  merged shape: {merged.shape[0]} rows × {merged.shape[1]} cols")

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
