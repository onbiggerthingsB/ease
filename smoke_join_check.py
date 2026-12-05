"""Scoped join_outcomes assertion for the smoke test (runs in .venv-outcomes).

Merges the per-channel CSVs in <base_dir> with the SMOKE-only result JSONs in
<runs_dir> and asserts the integration contract:
  • one row per participant×timepoint (no duplicate keys),
  • the new AU-only face_* columns are present (face channel reached the table; the
    face_status / face_v2_verdict metadata columns do not count),
  • NO "unknown channel" warning (every result.json key is known to the join),
  • every merged result JSON is schema_version == 4.

Usage:  .venv-outcomes/bin/python smoke_join_check.py <base_dir> <runs_dir> <out_csv>
Exit 0 = PASS, 1 = FAIL.
"""

import json
import sys
from pathlib import Path

from join_outcomes import PAIR_COLS, STATUS_COLS, build_merged


def main() -> int:
    base, runs, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    merged, report = build_merged(base, runs)
    print("\n".join(report))

    errs = []
    if merged is None or merged.empty:
        errs.append("merged table is empty")
    else:
        merged.to_csv(out, index=False)
        dups = int(merged.duplicated(["participant", "timepoint"]).sum())
        if dups:
            errs.append(f"{dups} duplicate participant×timepoint row(s)")
        # face MEASUREMENTS only: face_status / face_v2_verdict are QC metadata, present even
        # when no face value reached the table
        face_cols = [c for c in merged.columns if c.startswith("face_") and c not in PAIR_COLS + STATUS_COLS]
        if not face_cols:
            errs.append("no face_* columns in merged table")
        else:
            print(f"  face_* columns: {face_cols}")
        print(f"  merged shape: {merged.shape[0]} rows × {merged.shape[1]} cols")
        print(f"  rows: {[ (r['participant'], r['timepoint']) for _, r in merged.iterrows() ]}")

    if any("unknown channel" in r for r in report):
        errs.append("join emitted an 'unknown channel' warning")

    json_files = list(runs.glob("**/result-*.json")) + list(runs.glob("**/result.json"))
    if not json_files:
        errs.append(f"no result JSONs found under {runs}")
    for f in json_files:
        sv = json.loads(f.read_text()).get("schema_version")
        if sv != 4:
            errs.append(f"{f.name}: schema_version={sv} (want 4)")

    print()
    if errs:
        print("JOIN CHECK: FAIL ❌")
        for e in errs:
            print(f"   - {e}")
        return 1
    print("JOIN CHECK: PASS ✅  (rows unique, face_* present, no unknown-channel warning, schema v4)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
