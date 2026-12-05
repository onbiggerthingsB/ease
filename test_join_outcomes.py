"""Synthetic-data test for join_outcomes.py.

Builds a temp folder with synthetic versions of all four channel CSVs plus a
runs/ folder of emotion result.json files, runs the merge, and asserts:
  - every participant×timepoint with ANY data appears (outer join)
  - columns are source-prefixed (sr_/va_/rppg_/txt_/face_/vemo_)
  - the valence collision is resolved (txt_valence vs vemo_valence both present)
  - a fully-populated row joins values from all sources on one line
  - a self-report-only participant has NaN for the other channels
Linkage + v2 (linkage_checks): a REDCap record_id "001" survives selfreport_scores → CSV → join;
"EASE 002" / "ease003" match the app's "EASE002" / "EASE003" (participant_ids.join_key on both
sides); IDs present in one source but not the other are listed; pairs carry the in-app report's
scoring_version + per-channel v2 verdicts + QC text; an arousal-index Δ whose components differ
pre vs post is blank.

Run:  .venv-outcomes/bin/python test_join_outcomes.py
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from join_outcomes import _add_arousal_delta, build_merged, load_emotion_json


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def write_emotion_json(runs_dir, participant, timepoint, face):
    d = runs_dir / f"{participant}_{timepoint}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(json.dumps({
        "schema_version": 4, "participant": participant, "timepoint": timepoint,
        "face": face, "scores": {"face": face.get("face_score")},
    }))


# ── linkage (F2) + v2 decisions (F3) ────────────────────────────────────────────────────────
def _face(tension, n=20):
    return {"tension_au": tension, "face_score": 0.1, "duchenne": 0.5, "AU01": tension,
            "AU04": tension, "AU09": tension, "n_frames": n, "n_sampled": 20, "det_rate": n / 20}


def _voice(f0, idx, dur=60.0, jitter=0.02):
    return {"F0_mean_semitone": f0, "jitter": jitter, "shimmer_dB": 1.0, "loudness_mean": 1.0,
            "F0_variability": 0.2, "HNR_dB": 10.0, "vocal_arousal_index": idx, "duration_s": dur,
            "source_sample_rate_hz": 48000}


def write_result(runs_dir, participant, timepoint, face, voice, speech=False):
    """A schema-v4 result JSON the way app._save_run writes it (NaN already → null)."""
    d = runs_dir / f"{participant}_{timepoint}"
    d.mkdir(parents=True, exist_ok=True)
    doc = {"schema_version": 4, "participant": participant, "timepoint": timepoint,
           "time": "2026-11-01T10:00:00", "audio_missing": False,
           "face": face, "scores": {"face": (face or {}).get("face_score")}, "voice_stress": voice,
           "face_status": "ok" if face else "no clip", "voice_status": "ok" if voice else "no clip",
           "silent_speech_flag": speech, "provenance": {"pipeline_epoch": "2026-10"}}
    (d / "result-2026-11-01T10-00-00-000000.json").write_text(json.dumps(doc))
    return doc


def linkage_checks():
    """F2: IDs read as text + ONE shared ID rule on both sides + unmatched IDs listed.
    F3: the merged table carries the report's v2 decisions and blanks an unsafe arousal-index Δ."""
    import participant_ids as PI
    import scoring
    import selfreport_scores as S
    import v2_export
    checks = []
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        runs = base / "runs"
        runs.mkdir()
        # REDCap export → selfreport_scores (the real path): record_id "001" must stay "001".
        recs = []
        for rid, ev in (("001", "pre"), ("001", "post"), ("EASE 002", "pre"), ("EASE 002", "post"),
                        ("ease003", "pre_arm_1"), ("ease003", "post_arm_1"), ("P9", "pre")):
            r = {"record_id": rid, "redcap_event_name": ev}
            r.update({f"pss_{i}": 2 for i in range(1, 11)})
            recs.append(r)
        pd.DataFrame(recs).to_csv(base / "redcap.csv", index=False)
        long = S.score_dataframe(S.load_csv(str(base / "redcap.csv")))
        long.to_csv(base / "selfreport_scores.csv", index=False)

        docs = {
            # 001: post description clip too short (voice blocked); jitter missing at post only
            ("001", "pre"): write_result(runs, "001", "pre", _face(0.30), _voice(30.0, 0.10)),
            ("001", "post"): write_result(runs, "001", "post", _face(0.20), _voice(29.0, -0.42, dur=10.0, jitter=None),
                                          speech=True),
            ("EASE002", "pre"): write_result(runs, "EASE002", "pre", _face(0.30), _voice(30.0, 0.20)),
            ("EASE002", "post"): write_result(runs, "EASE002", "post", _face(0.29), _voice(29.8, 0.05)),
            ("EASE003", "pre"): write_result(runs, "EASE003", "pre", _face(0.30), _voice(30.0, 0.0)),
            ("P8", "pre"): write_result(runs, "P8", "pre", _face(0.30), _voice(30.0, 0.0)),
            # P7: no silent clip at either timepoint (face_status "no clip", face verdict "missing")
            ("P7", "pre"): write_result(runs, "P7", "pre", None, _voice(30.0, 0.0)),
            ("P7", "post"): write_result(runs, "P7", "post", None, _voice(30.0, 0.0)),
        }
        merged, report = build_merged(base, runs)
        print("\n── linkage + v2 columns ──")
        print("\n".join(report))
        keyed = {}
        for _, r in merged.iterrows():
            keyed.setdefault((PI.join_key(r["participant"]), r["timepoint"]), []).append(r)

        def one(pid, tp):
            rows = keyed.get((PI.join_key(pid), tp), [])
            return rows[0] if len(rows) == 1 else None

        r001, p001 = one("001", "pre"), one("001", "post")
        r2, r3 = one("EASE002", "post"), one("EASE003", "pre")
        unmatched = [ln for ln in report if "not in" in ln]
        s001 = scoring.score_v2(docs[("001", "pre")], docs[("001", "post")])
        cov7 = _coverage_of(merged, "P7")
        checks += [
            _check("leading zeros: '001' self-report joins '001' face/voice on ONE row",
                   lambda: r001["participant"] == "001" and r001["sr_PSS10_total"] == 20
                   and abs(float(r001["face_tension_au"]) - 0.30) < 1e-9),
            _check("leading zeros: no stray participant '1' row", lambda: ("1", "pre") not in keyed),
            _check("spaces: 'EASE 002' (REDCap) joins 'EASE002' (app) on one row",
                   lambda: r2["sr_PSS10_total"] == 20 and pd.notna(r2["face_tension_au"])),
            _check("case: 'ease003' (REDCap) joins 'EASE003' (app) on one row",
                   lambda: r3["sr_PSS10_total"] == 20 and pd.notna(r3["face_tension_au"])),
            _check("one row per participant × timepoint after the shared ID rule",
                   lambda: all(len(v) == 1 for v in keyed.values())),
            _check("ONE shown ID per participant on every row — the app's form when it has one",
                   lambda: merged.groupby(merged["participant"].map(PI.join_key))["participant"].nunique().max() == 1
                   and one("EASE003", "post")["participant"] == one("EASE003", "pre")["participant"] == "EASE003"
                   and r2["participant"] == "EASE002"),
            _check("unmatched: P9 listed as in self-report but not in the app results",
                   lambda: any("selfreport_scores.csv" in ln.split("not in")[0] and "P9" in ln for ln in unmatched)),
            _check("unmatched: P8 listed as in the app results but not in self-report",
                   lambda: any("result" in ln.split("not in")[0] and "P8" in ln for ln in unmatched)),
            _check("unmatched: matched IDs (001 / EASE002 / EASE003) never listed",
                   lambda: not any(x in ln for ln in unmatched for x in ("001", "EASE002", "EASE 002", "ease003"))),
            # v2 decisions: the SAME score_v2 the in-app report runs, on the newest pre/post JSONs
            _check("v2: scoring_version on both rows of a pair",
                   lambda: r001["scoring_version"] == scoring.SCORING_VERSION == p001["scoring_version"]),
            _check("v2: per-channel verdicts = score_v2 (face toward, voice not_evaluable)",
                   lambda: p001["face_v2_verdict"] == s001["channels"]["face"]["verdict"] == "toward"
                   and p001["voice_v2_verdict"] == s001["channels"]["voice"]["verdict"] == "not_evaluable"),
            _check("v2: blocking reason (short clip) + warning (speech) carried as text",
                   lambda: "too short" in p001["v2_qc_blocks"].lower()
                   and "speech detected" in p001["v2_qc_warnings"].lower()),
            _check("v2: blank for a participant with no pair (P8 pre only)",
                   lambda: pd.isna(one("P8", "pre")["scoring_version"])),
            _check("per-timepoint face_status / voice_status lifted",
                   lambda: r001["face_status"] == "ok" and r001["voice_status"] == "ok"),
            # arousal-index Δ: blank when the finite components differ (jitter missing at post only)
            _check("arousal Δ blank when the component set differs pre vs post",
                   lambda: pd.isna(p001["vocal_arousal_index_delta"]) and pd.isna(r001["vocal_arousal_index_delta"])),
            _check("arousal Δ = post − pre when the components match",
                   lambda: abs(float(r2["vocal_arousal_index_delta"]) - (0.05 - 0.20)) < 1e-9),
            _check("arousal Δ never changes the stored per-timepoint index",
                   lambda: abs(float(p001["va_vocal_arousal_index"]) - (-0.42)) < 1e-12),
            _check("status / verdict columns do not count as face coverage (P7: no face data)",
                   lambda: one("P7", "pre")["face_status"] == "no clip"
                   and one("P7", "post")["face_v2_verdict"] == "missing"
                   and "face-AU 0/2" in cov7 and "voice-acoustics 2/2" in cov7),
        ]

    # leading zeros, the verified case: EVERY record_id looks numeric, so a plain pd.read_csv would
    # turn the self-report's "001" into 1 and it would never meet the app's runs/001_pre.
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        runs = base / "runs"
        runs.mkdir()
        recs = [dict({"record_id": rid, "redcap_event_name": ev}, **{f"pss_{i}": 2 for i in range(1, 11)})
                for rid, ev in (("001", "pre"), ("001", "post"), ("002", "pre"))]
        pd.DataFrame(recs).to_csv(base / "redcap.csv", index=False)
        S.score_dataframe(S.load_csv(str(base / "redcap.csv"))).to_csv(base / "selfreport_scores.csv", index=False)
        write_csv(base / "voice_features.csv", [{"participant": "001", "timepoint": "pre", "jitter": 0.03}])
        write_result(runs, "001", "pre", _face(0.30), _voice(30.0, 0.10))
        write_result(runs, "001", "post", _face(0.20), _voice(29.0, 0.0))
        merged, report = build_merged(base, runs)
        print("\n── numeric-looking IDs ──")
        print("\n".join(report))
        rows = {(r["participant"], r["timepoint"]): r for _, r in merged.iterrows()}
        checks += [
            _check("leading zeros (numeric IDs): self-report '001' joins the app's '001' on ONE row",
                   lambda: rows[("001", "pre")]["sr_PSS10_total"] == 20
                   and abs(float(rows[("001", "pre")]["face_tension_au"]) - 0.30) < 1e-9
                   and abs(float(rows[("001", "pre")]["va_jitter"]) - 0.03) < 1e-12),
            _check("leading zeros (numeric IDs): no '1' / '2' rows, '002' kept as text",
                   lambda: set(rows) == {("001", "pre"), ("001", "post"), ("002", "pre")}),
        ]

    # an OLDER muted run (pitch / jitter / shimmer / HNR / arousal saved as 0.0, no voiced_s, no flag)
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td) / "runs"
        runs.mkdir()
        muted = dict(_voice(0.0, -2.58, jitter=0.0), shimmer_dB=0.0, HNR_dB=0.0, F0_variability=0.0)
        write_result(runs, "M01", "pre", _face(0.2), muted)
        write_result(runs, "M01", "post", _face(0.2), _voice(24.0, 0.9))
        emo, _w = load_emotion_json(runs)
        r = {tp: row for tp, row in zip(emo["timepoint"], emo.to_dict("records"))}
        nan = lambda v: v is None or (isinstance(v, float) and v != v)
        checks += [
            _check("older muted run: 0.0 pitch / jitter / shimmer / HNR / arousal lifted blank, loudness kept",
                   lambda: all(nan(r["pre"].get(f"va_{k}")) for k in
                               ("F0_mean_semitone", "jitter", "shimmer_dB", "HNR_dB", "vocal_arousal_index"))
                   and r["pre"]["va_loudness_mean"] == 1.0),
            _check("older muted run: flagged (voice_no_voiced_speech True, va_voiced_s 0); voiced run not",
                   lambda: r["pre"]["voice_no_voiced_speech"] is True and r["pre"]["va_voiced_s"] == 0.0
                   and nan(r["post"].get("voice_no_voiced_speech"))),
            _check("older muted run: no arousal-index Δ from its 0.0 values",
                   lambda: nan(_add_arousal_delta(emo)["vocal_arousal_index_delta"].iloc[0])),
        ]

    # drift guard: the arousal components mirrored in v2_export == voice_features._AROUSAL_NORMS
    import voice_features
    checks.append(_check("v2_export.AROUSAL_COMPONENTS == voice_features._AROUSAL_NORMS keys",
                         lambda: tuple(v2_export.AROUSAL_COMPONENTS) == tuple(voice_features._AROUSAL_NORMS)))
    return checks


def _check(name, fn):
    """(name, passed) — an exception inside the check is a FAIL with its reason, not a crash."""
    try:
        return name, bool(fn())
    except Exception as e:  # noqa: BLE001
        return f"{name}  [{type(e).__name__}: {e}]", False


def _coverage_of(merged, pid):
    """The join's own coverage line for one participant's rows."""
    import join_outcomes
    return join_outcomes._coverage(merged[merged["participant"] == pid])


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

        # arousal Δ from the va_* values the table SHOWS (here voice_features.csv: jitter only, both sides)
        checks.append(_check("arousal Δ for a voice_features.csv pair = post − pre of the shown index",
                             lambda: abs(float(idx[("P1", "post")]["vocal_arousal_index_delta"]) - (-0.8)) < 1e-9
                             and abs(float(idx[("P1", "pre")]["vocal_arousal_index_delta"]) - (-0.8)) < 1e-9
                             and pd.isna(idx[("P2", "pre")]["vocal_arousal_index_delta"])))

        print(f"\n  merged shape: {merged.shape[0]} rows × {merged.shape[1]} cols")

    checks += linkage_checks()
    print()
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
