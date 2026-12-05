"""The second pitch tracker (SwiftF0, added 2026-12) in the app: scoring, report, CSV, provenance.

SwiftF0 is exploratory and descriptive only. Asserts:
  • scoring: a "read with care" warning (severity warns, channel voice) when the tracker gap
    (SwiftF0 median minus openSMILE median) is more than 1 semitone at either timepoint, and not at
    0.99 or exactly 1.0 or without a gap; with or without it every verdict, reason, descriptor, tally
    and headline is exactly as without the SwiftF0 keys; timepoint_qc is unchanged (blocks only).
  • report: the warning shows in the quality banner; the headline and the main table are exactly as
    without SwiftF0; the CLOSED details section has a second-pitch-tracker part with the SwiftF0
    median (before, after, change) and the tracker gap, labelled exploratory and not part of any
    verdict, says when SwiftF0 could not run or was not recorded, and the provenance table shows
    the swift-f0 version.
  • CSV export: the SwiftF0 columns are appended after every existing column (which keep their
    order); values on pre / post, a change for the median / mean / range / voiced time, none for the
    gap; blank cells, never "nan"; the warning reaches v2_qc_warnings; older runs give blank cells.
  • provenance: swift-f0 and onnxruntime versions recorded with the other outcomes-venv packages;
    swiftf0_pitch.py fingerprinted with the measurement code.

Run:  .venv/bin/python test_swiftf0_app.py
"""

import csv
import sys
import tempfile
import traceback
from pathlib import Path

import app
import scoring

SWIFTF0_EXPORT_COLS = ["swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
                       "swiftf0_voiced_s", "swiftf0_opensmile_median_gap_st", "swiftf0_error"]
# The whole export header before SwiftF0 (test_export.py pins each part of it).
PREV_EXPORT_COLS = (
    ["participant", "timepoint", "face_status", "voice_status", "silent_speech_flag",
     "face_score", "duchenne", "tension_au", "AU01", "AU04", "AU06", "AU09", "AU12", "n_frames", "duchenne_std",
     "F0_mean_semitone", "F0_variability", "loudness_mean", "shimmer_dB", "HNR_dB",
     "jitter", "vocal_arousal_index", "duration_s", "source_sample_rate_hz",
     "n_sampled", "det_rate", "au04_zero_frac", "F0_median_semitone", "pipeline_epoch",
     "qc_face_few_frames", "qc_face_frame_mismatch", "qc_face_brow_floor", "qc_voice_sr_mismatch", "qc_voice_f0_jump"]
    + [k for k in app.MP_SUMMARY_KEYS if k not in ("mp_model", "mp_version")] + ["mp_error"]
    + ["scoring_version", "face_v2_verdict", "voice_v2_verdict", "v2_qc_blocks", "v2_qc_warnings"]
    + ["face_duration_s", "face_box_edge_frac", "face_box_off_frame_frac", "mp_frame_errors", "voiced_s",
       "no_voiced_speech"])

checks: list[tuple[str, bool]] = []


def check(name, ok):
    checks.append((name, bool(ok)))


def section(name, fn):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        checks.append((f"{name}  [{type(e).__name__}: {e}]", False))


def tp(f0=26.0, swift=None, pid="SF1"):
    """A capture as do_analyze keeps it; `swift` = the SwiftF0 keys to add (None: an older run)."""
    voice = {"F0_mean_semitone": f0, "F0_variability": 0.2, "loudness_mean": 1.0, "shimmer_dB": 1.0,
             "HNR_dB": 10.0, "jitter": 0.02, "vocal_arousal_index": 0.0, "duration_s": 30.0,
             "source_sample_rate_hz": 48000, "F0_median_semitone": f0 - 0.1, "voiced_s": 12.0,
             "no_voiced_speech": False}
    if swift is not None:
        voice.update(swift)
    return {"participant": pid, "time": "t", "audio_missing": False,
            "face": {"tension_au": 0.10, "AU01": 0.1, "AU04": 0.1, "AU09": 0.1, "face_score": 0.1,
                     "duchenne": 0.5, "AU06": 0.5, "AU12": 0.5, "n_frames": 20, "n_sampled": 20,
                     "det_rate": 1.0, "duration_s": 20.0},
            "face_score": 0.1, "voice_stress": voice, "face_status": "ok", "voice_status": "ok",
            "provenance": {"pipeline_epoch": "2026-10",
                           "packages": {"outcomes": {"opensmile": "2.6.0", "swift-f0": "0.3.0",
                                                     "onnxruntime": "1.32.0"}}}}


def sw(median, gap, mean=None, rng=0.8, voiced=10.0, err=None):
    return {"swiftf0_median_semitone": median, "swiftf0_mean_semitone": median if mean is None else mean,
            "swiftf0_p20_p80_range_st": rng, "swiftf0_voiced_s": voiced,
            "swiftf0_opensmile_median_gap_st": gap, "swiftf0_error": err}


def _no_swift_qc(s):
    return [q for q in s["qc"] if "SwiftF0" not in q["message"]]


def scoring_checks():
    plain = scoring.score_v2(tp(26.0), tp(25.8))
    ok = scoring.score_v2(tp(26.0, sw(26.1, 0.2)), tp(25.8, sw(25.6, -0.1)))
    check("scoring: gaps under 1 st → exactly the same result as without the SwiftF0 keys", ok == plain)
    for name, b_gap, p_gap, when in (("before", 1.5, 0.1, "before"), ("after", 0.2, -1.2, "after")):
        s = scoring.score_v2(tp(26.0, sw(26.0 + b_gap, b_gap)), tp(25.8, sw(25.7 + p_gap, p_gap)))
        extra = [q for q in s["qc"] if q not in plain["qc"]]
        gap = b_gap if when == "before" else p_gap
        print(f"  warning ({name}): {extra[0]['message'] if extra else None}")
        check(f"scoring: |gap| {abs(gap):g} st {when} → one 'read with care' warning (voice, warns)",
              len(extra) == 1 and extra[0]["channel"] == "voice" and extra[0]["severity"] == "warns")
        msg = extra[0]["message"] if extra else ""
        check(f"  … it names the timepoint, the size, SwiftF0 and an octave error ({when})",
              f" {when}" in msg and f"{abs(gap):.2f}" in msg and "SwiftF0" in msg and "octave error" in msg
              and ("above" if gap > 0 else "below") in msg)
        check(f"  … no em dash in the new wording ({when})", "—" not in msg)
        check(f"  … verdicts, reasons, descriptors, tally, headline unchanged ({when})",
              s["channels"] == plain["channels"] and s["descriptors"] == plain["descriptors"]
              and s["tally"] == plain["tally"] and s["headline"] == plain["headline"]
              and _no_swift_qc(s) == plain["qc"] and s["scoring_version"] == plain["scoring_version"])
    both = scoring.score_v2(tp(26.0, sw(38.0, 12.0)), tp(25.8, sw(13.7, -12.0)))
    check("scoring: both timepoints over 1 st → two warnings (before, after)",
          [q["message"].split(":")[0] for q in both["qc"] if "SwiftF0" in q["message"]]
          == ["The two pitch trackers disagree before", "The two pitch trackers disagree after"])
    for gap in (0.99, 1.0, -1.0, None, float("nan")):
        s = scoring.score_v2(tp(26.0, sw(26.0, gap)), tp(25.8, sw(25.8, 0.0)))
        check(f"scoring: gap {gap} → no warning", s == plain)
    s = scoring.score_v2(tp(26.0, sw(27.01, 1.01)), tp(25.8))
    check("scoring: gap 1.01 → warning, printed so it never reads as 1 ('1.01')",
          any("1.01 semitones" in q["message"] for q in s["qc"]))
    s = scoring.score_v2(tp(26.0, sw(27.0004, 1.0004)), tp(25.8))
    check("scoring: gap 1.0004 → printed with the digits that show it is past 1 ('1.0004')",
          any("1.0004 semitones" in q["message"] for q in s["qc"]))
    # a channel already not evaluable keeps its verdict and reasons; the warning only adds a line
    jump = (tp(26.0), tp(21.0))
    s_jump = scoring.score_v2(*jump)
    s_jump2 = scoring.score_v2(tp(26.0, sw(38.0, 12.0)), tp(21.0))
    check("scoring: a not-evaluable pair stays exactly so (verdict, reasons, headline)",
          s_jump2["channels"] == s_jump["channels"] and s_jump2["headline"] == s_jump["headline"]
          and s_jump["channels"]["voice"]["verdict"] == "not_evaluable")
    check("timepoint_qc: unchanged by the gap (blocks only)",
          scoring.timepoint_qc(tp(26.0, sw(38.0, 12.0)), "before") == scoring.timepoint_qc(tp(26.0), "before"))


def _state(b_swift, p_swift):
    return {"baseline": tp(26.0, b_swift), "post": tp(25.8, p_swift)}


def report_checks():
    plain_head, _, plain_body = app.report_view(_state(None, None))
    head, _, body = app.report_view(_state(sw(26.12, 0.22), sw(25.61, -0.09)))
    warn_head, _, warn_body = app.report_view(_state(sw(38.0, 12.0), sw(25.61, -0.09)))
    check("report: headline + main table exactly as without SwiftF0",
          head == plain_head and body.split("<details")[0] == plain_body.split("<details")[0])
    check("report: no quality banner for small gaps", "Quality check" not in head)
    banner = [ln for ln in warn_head.splitlines() if "SwiftF0" in ln]
    check("report: gap over 1 st → a 'Voice — read with care' line in the quality banner",
          len(banner) == 1 and "read with care" in banner[0] and "octave error" in banner[0])
    check("report: the warning changes no headline line, table or chart row",
          [ln for ln in warn_head.splitlines() if ln.startswith("**")]
          == [ln for ln in plain_head.splitlines() if ln.startswith("**")]
          and warn_body.split("<details")[0] == plain_body.split("<details")[0])
    details = body[body.index("<details"):body.index("</details>")]
    check("report: a second-pitch-tracker part inside the CLOSED details",
          "#### Second pitch tracker" in details and "<details open" not in body
          and "Second pitch tracker" not in body.split("<details")[0])
    sec = details[details.index("#### Second pitch tracker"):]
    sec = sec[:sec.index("\n####", 1)] if "\n####" in sec[1:] else sec
    check("report: labelled exploratory and not part of any verdict",
          "exploratory" in sec and "not part of any verdict" in sec)
    rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")[2:-1]]
            for ln in sec.splitlines() if ln.startswith("| ") and not ln.startswith("| Measure")}
    print(f"  details rows: {rows}")
    check("report: SwiftF0 median row: before, after, change",
          rows.get("SwiftF0 median pitch") == ["26.12 st", "25.61 st", "-0.51 st"])
    gap_row = [v for k, v in rows.items() if k.startswith("Tracker gap")]
    check("report: tracker gap row (SwiftF0 median minus openSMILE median): before, after, no change",
          gap_row == [["+0.22 st", "-0.09 st", ""]])
    check("report: no em dash in the new details copy", "—" not in sec.replace("| — |", ""))
    _, _, old_body = app.report_view(_state(None, None))
    check("report: captures from before SwiftF0 → 'not recorded' in its part",
          "Second pitch tracker" in old_body and "not recorded for these captures" in old_body.lower())
    _, _, err_body = app.report_view(_state(sw(None, None, rng=None, voiced=None, err="swift_f0 not installed"),
                                            sw(25.61, -0.09)))
    check("report: SwiftF0 could not run before → said, with the reason, openSMILE unaffected",
          "SwiftF0 could not run before (swift_f0 not installed)" in err_body and "openSMILE" in err_body)
    check("report: provenance table shows the swift-f0 version",
          any("SwiftF0" in ln and "0.3.0" in ln for ln in body.splitlines() if ln.startswith("|")))


def _rows(state):
    with open(app.export_csv(state), newline="", encoding="utf-8") as f:
        return {r["timepoint"]: r for r in csv.DictReader(f)}, None


def export_checks():
    check("export: every earlier column unchanged, same order, at the front",
          app.EXPORT_COLS[:len(PREV_EXPORT_COLS)] == PREV_EXPORT_COLS)
    check("export: the SwiftF0 columns appended last", app.EXPORT_COLS[len(PREV_EXPORT_COLS):] == SWIFTF0_EXPORT_COLS)
    r, _ = _rows(_state(sw(26.125, 0.25, mean=26.2, rng=0.75, voiced=10.016), sw(25.625, -1.5, voiced=9.6)))
    check("export: SwiftF0 values on the pre / post rows",
          r["pre"]["swiftf0_median_semitone"] == "26.125" and r["post"]["swiftf0_opensmile_median_gap_st"] == "-1.5"
          and r["pre"]["swiftf0_voiced_s"] == "10.016")
    check("export: change for the median / mean / range / voiced time",
          r["delta"]["swiftf0_median_semitone"] == "-0.5" and r["delta"]["swiftf0_voiced_s"] == "-0.416"
          and r["delta"]["swiftf0_p20_p80_range_st"] == "0.05")
    check("export: no change for the tracker gap or the error (blank on the change row)",
          r["delta"]["swiftf0_opensmile_median_gap_st"] == "" and r["delta"]["swiftf0_error"] == "")
    check("export: the gap warning reaches v2_qc_warnings (change row)",
          "SwiftF0" in r["delta"]["v2_qc_warnings"] and "octave error" in r["delta"]["v2_qc_warnings"])
    check("export: the existing columns are exactly as without the SwiftF0 keys",
          all(r[t][c] == p[t][c] for p in [_rows(_state(None, None))[0]] for t in ("pre", "post", "delta")
              for c in PREV_EXPORT_COLS if c != "v2_qc_warnings"))
    st2 = _state(sw(float("nan"), None, mean=None, rng=float("inf"), voiced=0.0, err="exit -6"),
                 sw(None, None, rng=None, voiced=None))
    r2, _ = _rows(st2)
    with open(app.export_csv(st2), newline="", encoding="utf-8") as f:
        cells = [c.strip().lower() for row in csv.reader(f) for c in row]
    check("export: missing / non-finite → blank cells, never 'nan' / 'inf'",
          r2["pre"]["swiftf0_median_semitone"] == "" and r2["pre"]["swiftf0_p20_p80_range_st"] == ""
          and r2["post"]["swiftf0_voiced_s"] == "" and r2["delta"]["swiftf0_voiced_s"] == ""
          and not {"nan", "inf", "-inf", "none"} & set(cells))
    check("export: swiftf0_error exported as recorded", r2["pre"]["swiftf0_error"] == "exit -6")
    r3, _ = _rows(_state(None, None))
    check("export: runs from before SwiftF0 → blank SwiftF0 cells",
          all(r3[t][c] == "" for t in ("pre", "post", "delta") for c in SWIFTF0_EXPORT_COLS))
    muted = tp(0.0, sw(30.0, 30.1, voiced=1.0))           # an older-style muted run (pitch saved as 0.0)
    r4, _ = _rows({"baseline": muted, "post": tp(25.8, sw(25.6, -0.1))})
    check("export: no voiced speech → SwiftF0 pitch cells blank (blank_unvoiced), voiced time kept",
          r4["pre"]["swiftf0_median_semitone"] == "" and r4["pre"]["swiftf0_opensmile_median_gap_st"] == ""
          and r4["pre"]["swiftf0_voiced_s"] == "1.0" and r4["delta"]["swiftf0_median_semitone"] == "")


def provenance_checks():
    check("provenance: swift-f0 and onnxruntime recorded with the outcomes-venv packages",
          {"opensmile", "swift-f0", "onnxruntime"} <= set(app.PROVENANCE_PACKAGES["outcomes"]))
    check("provenance: swiftf0_pitch.py fingerprinted with the measurement code",
          "swiftf0_pitch.py" in app.PROVENANCE_CODE_FILES)
    pk = app.run_provenance().get("packages", {}).get("outcomes", {})
    print(f"  outcomes packages: {pk}")
    check("provenance: swift-f0 0.3.0 and an onnxruntime version read from .venv-outcomes",
          pk.get("swift-f0") == "0.3.0" and pk.get("onnxruntime") not in (None, "unavailable", "not installed"))


def main() -> int:
    print("── SwiftF0 in the app (scoring, report, CSV, provenance) ──")
    section("scoring", scoring_checks)
    section("report", report_checks)
    saved_exports = app.EXPORTS_DIR
    with tempfile.TemporaryDirectory(prefix="ease-swiftf0-export-") as td:   # synthetic CSVs, thrown away
        app.EXPORTS_DIR = Path(td)
        try:
            section("export", export_checks)
        finally:
            app.EXPORTS_DIR = saved_exports
    section("provenance", provenance_checks)
    ok = True
    print()
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\n{sum(p for _, p in checks)}/{len(checks)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
