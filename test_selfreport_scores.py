"""Synthetic-data test for selfreport_scores.py.

Builds a tiny REDCap-style CSV with KNOWN item responses, hand-calculates the
expected PSS-10 total, PANAS PA/NA, and DASS-21 subscale scores (including the
reverse-scoring and the DASS ×2 step), plus proration and NaN-flag cases, and
asserts the module reproduces those exact numbers.

Linkage checks (F2): record_id is read as text ("001" stays "001"); an unmapped REDCap event is
warned about (raw value + participants + CONFIG['timepoint_map']); several events that map to the
same timepoint are settled by the rule — canonical event name ("post", "post_arm_1") over an
alias ("followup…"), then the most complete row, then the first — always with a warning; deltas
pair pre with post on the shared join key (participant_ids.join_key).

Run:  .venv-outcomes/bin/python test_selfreport_scores.py
"""

import contextlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from selfreport_scores import CONFIG, compute_deltas, load_csv, resolve_duplicates, score_dataframe

PA = [1, 3, 5, 9, 10, 12, 14, 16, 17, 19]
NA = [2, 4, 6, 7, 8, 11, 13, 15, 18, 20]
DEP = [3, 5, 10, 13, 16, 17, 21]
ANX = [2, 4, 7, 9, 15, 19, 20]
STR = [1, 6, 8, 11, 12, 14, 18]


def _field(scale, item):
    return CONFIG["scales"][scale]["items"][item]


def set_scale(rec, scale, value):
    for item in CONFIG["scales"][scale]["items"]:
        rec[_field(scale, item)] = value


def set_items(rec, scale, items, value):
    for item in items:
        rec[_field(scale, item)] = value


def blank(rec, scale, items):
    for item in items:
        rec[_field(scale, item)] = ""


def build_records():
    recs = []

    # ── P1 pre — clean exact scoring ──────────────────────────────────────────
    # PSS all items = 1; reverse items 4,5,7,8 → 4-1=3.
    #   6 non-reverse ×1 + 4 reverse ×3 = 6 + 12 = 18
    # PANAS PA items = 4 → 10×4 = 40 ; NA items = 2 → 10×2 = 20
    # DASS Dep items = 1 → 7×1×2 = 14 ; Anx items = 2 → 7×2×2 = 28 ; Stress items = 3 → 7×3×2 = 42
    r = {"record_id": "P1", "redcap_event_name": "pre"}
    set_scale(r, "PSS10", 1)
    set_items(r, "PANAS", PA, 4); set_items(r, "PANAS", NA, 2)
    set_items(r, "DASS21", DEP, 1); set_items(r, "DASS21", ANX, 2); set_items(r, "DASS21", STR, 3)
    recs.append(r)

    # ── P1 post — different values for delta check ────────────────────────────
    # PSS all = 2 (reverse of 2 = 2) → 10×2 = 20
    # PANAS PA = 5 → 50 ; NA = 1 → 10
    # DASS Dep = 0 → 0 ; Anx = 1 → 14 ; Stress = 2 → 28
    r = {"record_id": "P1", "redcap_event_name": "post"}
    set_scale(r, "PSS10", 2)
    set_items(r, "PANAS", PA, 5); set_items(r, "PANAS", NA, 1)
    set_items(r, "DASS21", DEP, 0); set_items(r, "DASS21", ANX, 1); set_items(r, "DASS21", STR, 2)
    recs.append(r)

    # ── P2 pre — proration + NaN-flag cases (only one timepoint) ──────────────
    # PSS all = 2, blank 1 item → 9 avail (×2), prorate (18/9)×10 = 20, not flagged (1/10<0.2)
    # PANAS PA all = 3, blank 2 items → 2/10 = 0.2 ≥ 0.2 → NaN + flag ; NA all = 2 → 20
    # DASS Dep all = 2, blank 1 → 6 avail, prorate (12/6)×7×2 = 28, not flagged (1/7<0.2)
    # DASS Anx all = 2, blank 2 → 2/7 ≥ 0.2 → NaN + flag ; Stress all = 1 → 14
    r = {"record_id": "P2", "redcap_event_name": "pre"}
    set_scale(r, "PSS10", 2); blank(r, "PSS10", [1])
    set_items(r, "PANAS", PA, 3); set_items(r, "PANAS", NA, 2); blank(r, "PANAS", [1, 3])
    set_items(r, "DASS21", DEP, 2); blank(r, "DASS21", [3])
    set_items(r, "DASS21", ANX, 2); blank(r, "DASS21", [2, 4])
    set_items(r, "DASS21", STR, 1)
    recs.append(r)

    return recs


EXPECT = {
    ("P1", "pre"):  {"PSS10_total": 18, "PANAS_PA": 40, "PANAS_NA": 20,
                     "DASS_Depression": 14, "DASS_Anxiety": 28, "DASS_Stress": 42},
    ("P1", "post"): {"PSS10_total": 20, "PANAS_PA": 50, "PANAS_NA": 10,
                     "DASS_Depression": 0, "DASS_Anxiety": 14, "DASS_Stress": 28},
    ("P2", "pre"):  {"PSS10_total": 20, "PANAS_PA": np.nan, "PANAS_NA": 20,
                     "DASS_Depression": 28, "DASS_Anxiety": np.nan, "DASS_Stress": 14},
}
EXPECT_FLAG = {  # subscales expected to be NaN-flagged
    ("P2", "pre"): {"PANAS_PA", "DASS_Anxiety"},
}
EXPECT_DELTA = {  # P1 pre→post
    "PSS10_total": 2, "PANAS_PA": 10, "PANAS_NA": -10,
    "DASS_Depression": -14, "DASS_Anxiety": -14, "DASS_Stress": -14,
}


def _pss_record(rid, event, v, blank_items=()):
    """A REDCap row with PSS items all = v (total = 2v + 16 after reverse-scoring), the other
    scales complete; blank_items left empty."""
    r = {"record_id": rid, "redcap_event_name": event}
    set_scale(r, "PSS10", v)
    set_scale(r, "PANAS", 3)
    set_scale(r, "DASS21", 1)
    blank(r, "PSS10", blank_items)
    return r


def _stderr_of(fn, *args, **kw):
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        out = fn(*args, **kw)
    return out, buf.getvalue()


def linkage_checks(td):
    """F2: record_id read as text; unmapped events warned; duplicate events settled by the rule
    (canonical name > most complete > first), with a warning; deltas pair on the shared join key."""
    checks = []
    recs = [
        _pss_record("001", "pre", 1), _pss_record("001", "post", 2),
        # unmapped event: P6 has no usable pre
        _pss_record("P6", "pre_session_arm_1", 1), _pss_record("P6", "post_arm_1", 2),
        # P3: an alias (followup) row comes FIRST, the canonical post_arm_1 row second
        _pss_record("P3", "pre_arm_1", 1), _pss_record("P3", "followup_arm_1", 3), _pss_record("P3", "post_arm_1", 2),
        # P4: two canonical post rows; the first is less complete (PSS blank → NaN)
        _pss_record("P4", "pre", 1), _pss_record("P4", "post", 3, blank_items=(1, 2, 3)), _pss_record("P4", "post_arm_1", 2),
        # P5: two canonical, equally complete post rows → the first wins
        _pss_record("P5", "pre", 1), _pss_record("P5", "post", 1), _pss_record("P5", "post_arm_1", 2),
        # P7: the same person typed with and without a space across events
        _pss_record("EASE 007", "pre", 1), _pss_record("EASE007", "post", 2),
    ]
    path = Path(td) / "linkage_export.csv"
    pd.DataFrame(recs).to_csv(path, index=False)
    long, err = _stderr_of(score_dataframe, load_csv(str(path)))
    checks.append(("record_id '001' stays '001' (read as text)", "001" in set(long["participant"])))
    checks.append(("unmapped event warned: raw value + participant + CONFIG['timepoint_map']",
                   "pre_session_arm_1" in err and "P6" in err and "CONFIG['timepoint_map']" in err))
    checks.append(("mapped events never warned as unmapped",
                   "followup_arm_1" not in err and "'post_arm_1'" not in err and "'pre_arm_1'" not in err))

    deltas, err2 = _stderr_of(compute_deltas, long)
    by = deltas.set_index("participant")
    checks.append(("P6 (unmapped pre) gets no delta row", "P6" not in by.index))
    checks.append(("P3: canonical post_arm_1 beats the alias followup_arm_1 (even listed first)",
                   by.loc["P3", "PSS10_total_post"] == 20))
    checks.append(("P4: among canonical events the most complete row wins",
                   by.loc["P4", "PSS10_total_post"] == 20))
    checks.append(("P5: a full tie keeps the first row", by.loc["P5", "PSS10_total_post"] == 18))
    checks.append(("dup_flag set for every resolved duplicate",
                   all(bool(by.loc[p, "dup_flag"]) for p in ("P3", "P4", "P5"))
                   and not bool(by.loc["001", "dup_flag"])))
    checks.append(("duplicate warning names the participant and the raw events, and the rule",
                   all(p in err2 for p in ("P3", "P4", "P5"))
                   and "followup_arm_1" in err2 and "post_arm_1" in err2 and "canonical" in err2))
    checks.append(("deltas pair 'EASE 007' with 'EASE007' (shared join key)",
                   any(str(p).replace(" ", "") == "EASE007" for p in by.index)
                   and len([p for p in by.index if str(p).replace(" ", "") == "EASE007"]) == 1))

    resolved, err3 = _stderr_of(resolve_duplicates, long)
    p3_post = resolved[(resolved["participant"] == "P3") & (resolved["timepoint"] == "post")]
    checks.append(("resolve_duplicates: one row per participant × timepoint, the rule's pick",
                   not resolved.duplicated(["participant", "timepoint"]).any()
                   and len(p3_post) == 1 and p3_post["PSS10_total"].iloc[0] == 20
                   and p3_post["redcap_event"].iloc[0] == "post_arm_1" and "P3" in err3))
    return checks


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as td:
        csv = Path(td) / "redcap_export.csv"
        pd.DataFrame(build_records()).to_csv(csv, index=False)

        long = score_dataframe(load_csv(str(csv)))
        idx = {(r["participant"], r["timepoint"]): r for _, r in long.iterrows()}

        print("── self-report scoring test ──")
        for key, exp in EXPECT.items():
            row = idx[key]
            for sub, want in exp.items():
                got = row[sub]
                if np.isnan(want):
                    good = pd.isna(got)
                else:
                    good = pd.notna(got) and abs(float(got) - want) < 1e-9
                tag = "✓" if good else "✗ FAIL"
                wtxt = "NaN" if (isinstance(want, float) and np.isnan(want)) else f"{want}"
                gtxt = "NaN" if pd.isna(got) else f"{got:g}"
                print(f"  {tag} {key[0]}/{key[1]:4s} {sub:16s} expect {wtxt:>4s}  got {gtxt:>4s}")
                ok = ok and good

        # missing-data flags
        for key, flagged in EXPECT_FLAG.items():
            row = idx[key]
            for sub in flagged:
                got_flag = bool(row[f"{sub}_flag"])
                tag = "✓" if got_flag else "✗ FAIL"
                print(f"  {tag} {key[0]}/{key[1]:4s} {sub:16s} NaN-flag set = {got_flag}")
                ok = ok and got_flag

        # deltas (P1 only — P2 has no post)
        deltas = compute_deltas(long)
        drow = deltas[deltas["participant"] == "P1"].iloc[0]
        print("\n  PRE→POST deltas (P1):")
        for sub, want in EXPECT_DELTA.items():
            got = drow[f"{sub}_delta"]
            good = pd.notna(got) and abs(float(got) - want) < 1e-9
            tag = "✓" if good else "✗ FAIL"
            print(f"    {tag} {sub:16s} Δ expect {want:+d}  got {got:+g}")
            ok = ok and good
        # P2 must NOT appear in deltas (no post timepoint)
        if "P2" in set(deltas["participant"]):
            print("  ✗ FAIL P2 should be excluded from deltas (no post timepoint)")
            ok = False
        else:
            print("  ✓ P2 correctly excluded from deltas (no post timepoint)")

        print("\n  linkage (IDs as text · unmapped events · duplicate-event rule · join key):")
        for name, passed in linkage_checks(td):
            print(f"    {'✓' if passed else '✗ FAIL'} {name}")
            ok = ok and passed

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
