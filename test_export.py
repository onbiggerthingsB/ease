#!/usr/bin/env python3
"""Tests for the de-identified results CSV export (download button → export_csv()).

Run in .venv:  .venv/bin/python test_export.py
"""
import csv
import json
import tempfile
from pathlib import Path

import numpy as np

import app
import participant_ids
import scoring

# The export header BEFORE the 2026-10 additions — new columns may only be appended after it.
OLD_EXPORT_COLS = ["participant", "timepoint", "face_status", "voice_status", "silent_speech_flag",
                   "face_score", "duchenne", "tension_au", "AU01", "AU04", "AU06", "AU09", "AU12",
                   "n_frames", "duchenne_std",
                   "F0_mean_semitone", "F0_variability", "loudness_mean", "shimmer_dB", "HNR_dB",
                   "jitter", "vocal_arousal_index", "duration_s", "source_sample_rate_hz"]
ADDED_EXPORT_COLS = ["n_sampled", "det_rate", "au04_zero_frac", "F0_median_semitone", "pipeline_epoch",
                     "qc_face_few_frames", "qc_face_frame_mismatch", "qc_face_brow_floor",
                     "qc_voice_sr_mismatch", "qc_voice_f0_jump"]
# MediaPipe brow geometry (exploratory, never tallied) — appended after the columns above.
MP_EXPORT_COLS = ["mp_brow_down", "mp_brow_inner_up", "mp_inner_brow_dist_iod", "mp_brow_eye_dist_iod",
                  "mp_eye_open", "mp_head_yaw", "mp_head_pitch", "mp_head_roll",
                  "mp_brow_down_median", "mp_brow_down_sd", "mp_brow_inner_up_median", "mp_brow_inner_up_sd",
                  "mp_inner_brow_dist_iod_median", "mp_inner_brow_dist_iod_sd",
                  "mp_brow_eye_dist_iod_median", "mp_brow_eye_dist_iod_sd",
                  "mp_n_frames", "mp_n_sampled", "mp_detect_rate", "mp_error"]
# The in-app report's scoring-v2 decisions (Δ row only) — appended after the MediaPipe columns.
V2_EXPORT_COLS = ["scoring_version", "face_v2_verdict", "voice_v2_verdict", "v2_qc_blocks", "v2_qc_warnings"]
# 2026-12 audit fixes: the recording-quality values behind the new checks — appended after v2.
QC_VALUE_EXPORT_COLS = ["face_duration_s", "face_box_edge_frac", "face_box_off_frame_frac",
                        "mp_frame_errors", "voiced_s", "no_voiced_speech"]
# 2026-12: the second pitch tracker (SwiftF0, exploratory) — appended after the QC values (test_swiftf0_app.py).
SWIFTF0_EXPORT_COLS = ["swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
                       "swiftf0_voiced_s", "swiftf0_opensmile_median_gap_st", "swiftf0_error"]


def _entry(pid, fs, f0, dur):
    return {
        "participant": pid,
        "face": {"face_score": fs, "duchenne": 0.6, "tension_au": 0.1,
                 "AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6,
                 "n_frames": 20, "duchenne_std": 0.05},
        "voice_stress": {"F0_mean_semitone": f0, "F0_variability": 0.2, "loudness_mean": 1.0,
                         "shimmer_dB": 1.0, "HNR_dB": 5.0, "jitter": 0.02,
                         "vocal_arousal_index": -0.5, "duration_s": dur, "source_sample_rate_hz": 48000,
                         "file": "SECRET_PATIENT_NAME.wav"},   # de-id: must NOT leak
        "face_status": "ok", "voice_status": "ok", "silent_speech_flag": False,
        "time": "2026-06-22T10:00:00",                          # de-id: must NOT leak
    }


def _entry_v2(pid, n=20, n_sampled=20, sr=48000, f0=20.0, au04=0.1):
    """A 2026-10 capture: the face/voice dicts carry the added QC fields + provenance."""
    e = _entry(pid, 0.1, f0, 60.0)
    e["face"].update({"n_sampled": n_sampled, "det_rate": n / n_sampled, "au04_zero_frac": 0.25,
                      "n_frames": n, "AU04": au04})
    e["voice_stress"].update({"source_sample_rate_hz": sr, "F0_median_semitone": f0 - 0.5})
    e["provenance"] = {"pipeline_epoch": "2026-10", "git_commit": "abc1234"}
    return e


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _check(name, fn):
    """(name, passed) — an exception inside the check is a FAIL with its reason, not a crash."""
    try:
        return name, bool(fn())
    except Exception as e:  # noqa: BLE001
        return f"{name}  [{type(e).__name__}: {e}]", False


def _rows(state):
    return {r["timepoint"]: r for r in _read(app.export_csv(state))}


def _pair(**post_voice):
    """A clean same-participant 2026-10 pair (face within noise, pitch 1 st lower → toward)."""
    st = {"baseline": _entry_v2("EASE-7", f0=20.0), "post": _entry_v2("EASE-7", f0=19.0)}
    st["post"]["voice_stress"].update(post_voice)
    return st


def _save_with_errors(home):
    """_save_run into a temp runs/ for an entry whose error text names the home folder."""
    saved_runs = app.RUNS_DIR
    with tempfile.TemporaryDirectory() as td:
        app.RUNS_DIR = Path(td)
        try:
            e = _entry_v2("EASE-7")
            e["voice_stress"] = {"error": f"RuntimeError: cannot read {home}/Desktop/EASE/clip.wav"}
            e["face"]["mp_error"] = f"exit 1 ({home}\\AppData\\x.task)"
            return app._save_run("EASE-7", "pre", e).read_text(encoding="utf-8")
        finally:
            app.RUNS_DIR = saved_runs


def v2_and_housekeeping_checks(st5, r5):
    """F3: the in-app report's v2 decisions on the Δ row; the arousal-index Δ rule.
    F8: blank (never 'nan') cells; the home folder never persisted in error text."""
    # ── v2 decisions: score_v2 exactly as app.report_view calls it ────────────────────────
    s5 = scoring.score_v2(st5["baseline"], st5["post"])
    d5 = r5["delta"]
    clean = _rows(_pair())["delta"]
    short = _rows(_pair(duration_s=12.0))["delta"]
    ratio = _rows(_pair(duration_s=25.0))["delta"]
    sp = _pair()
    sp["post"]["silent_speech_flag"] = True
    speech = _rows(sp)["delta"]
    checks = [
        _check("Δ row: scoring_version", lambda: d5["scoring_version"] == scoring.SCORING_VERSION),
        _check("Δ row: per-channel v2 verdicts = score_v2 (both not evaluable here)",
               lambda: d5["face_v2_verdict"] == s5["channels"]["face"]["verdict"] == "not_evaluable"
               and d5["voice_v2_verdict"] == s5["channels"]["voice"]["verdict"] == "not_evaluable"),
        _check("Δ row: blocking reasons as text (face frames + recording settings)",
               lambda: "too few face frames" in d5["v2_qc_blocks"].lower()
               and "different recording settings" in d5["v2_qc_blocks"].lower()),
        _check("Δ row: warnings as text (frame counts differ)",
               lambda: "frame counts differ" in d5["v2_qc_warnings"].lower()),
        _check("v2 columns blank on the pre / post rows",
               lambda: all(r5[tp][c] == "" for tp in ("pre", "post") for c in V2_EXPORT_COLS)),
        _check("clean pair: face within_noise · voice toward · no QC text",
               lambda: (clean["face_v2_verdict"], clean["voice_v2_verdict"], clean["v2_qc_blocks"],
                        clean["v2_qc_warnings"]) == ("within_noise", "toward", "", "")),
        _check("short description clip → voice not_evaluable, reason exported (face still scored)",
               lambda: short["voice_v2_verdict"] == "not_evaluable" and "too short" in short["v2_qc_blocks"]
               and short["face_v2_verdict"] == "within_noise"),
        _check("description-clip length ratio → voice not_evaluable, reason exported",
               lambda: ratio["voice_v2_verdict"] == "not_evaluable"
               and "differ a lot in length" in ratio["v2_qc_blocks"]),
        _check("speech in the silent clip → warning text on the Δ row",
               lambda: "speech detected" in speech["v2_qc_warnings"].lower()),
    ]

    # ── arousal-index Δ: blank when the finite components differ pre vs post ───────────────
    rs = _rows(_pair(vocal_arousal_index=-0.2))
    checks.append(_check("arousal Δ = post − pre when the same components are finite",
                         lambda: abs(float(rs["delta"]["vocal_arousal_index"]) - 0.3) < 1e-9))
    for comp in ("jitter", "shimmer_dB", "loudness_mean", "F0_mean_semitone"):
        rd = _rows(_pair(vocal_arousal_index=-0.2, **{comp: float("nan")}))
        checks.append(_check(f"arousal Δ blank when {comp} is missing at post only (index values still exported)",
                             lambda rd=rd: rd["delta"]["vocal_arousal_index"] == ""
                             and rd["pre"]["vocal_arousal_index"] == "-0.5"
                             and rd["post"]["vocal_arousal_index"] == "-0.2"))

    # ── F8: blank instead of 'nan' / 'inf' ───────────────────────────────────────────────
    st9 = _pair()
    st9["baseline"]["face"]["AU06"] = float("nan")
    st9["baseline"]["voice_stress"]["HNR_dB"] = float("nan")
    st9["post"]["face"]["duchenne_std"] = np.float32("nan")
    st9["post"]["voice_stress"]["F0_variability"] = float("inf")
    rows9 = _read(app.export_csv(st9))
    r9 = {r["timepoint"]: r for r in rows9}
    checks.append(_check("non-finite values → blank cells on the pre / post rows",
                         lambda: (r9["pre"]["AU06"], r9["pre"]["HNR_dB"], r9["post"]["duchenne_std"],
                                  r9["post"]["F0_variability"]) == ("", "", "", "")))
    checks.append(_check("no cell anywhere reads nan / inf",
                         lambda: not any(str(v).strip().lower() in ("nan", "inf", "-inf")
                                         for r in rows9 for v in r.values())))

    # ── F8: the home folder never persisted in error text ─────────────────────────────────
    home = str(Path.home())
    st10 = _pair()
    st10["post"]["face"]["mp_error"] = f"cannot open {home}/Library/EASE/model.task"
    r10 = _rows(st10)
    checks.append(_check("export: mp_error keeps the reason, home folder → '~'",
                         lambda: r10["post"]["mp_error"] == "cannot open ~/Library/EASE/model.task"))
    text = _save_with_errors(home)
    doc = json.loads(text)
    checks.append(_check("saved result JSON: home folder → '~' in error text",
                         lambda: home not in text
                         and doc["voice_stress"]["error"] == "RuntimeError: cannot read ~/Desktop/EASE/clip.wav"
                         and doc["face"]["mp_error"] == "exit 1 (~\\AppData\\x.task)"))
    checks.append(_check("saved result JSON: measurements untouched by the scrub",
                         lambda: doc["face"]["tension_au"] == 0.1 and doc["face"]["n_frames"] == 20
                         and doc["participant"] == "EASE-7"))

    # ── ONE participant-ID rule (participant_ids), unchanged for runs/ folder names ─────────
    cases = {"EASE 001": "EASE001", "ease-01": "ease-01", "P.1_x": "P.1_x", "": "", None: "",
             "Ünï 7/../": "Ünï7..", "a\tb": "ab"}
    checks.append(_check("app._norm_participant == participant_ids.normalize_participant, same output as before",
                         lambda: all(app._norm_participant(k) == v == participant_ids.normalize_participant(k)
                                     for k, v in cases.items())))
    checks.append(_check("join_key = the same rule + casefold",
                         lambda: participant_ids.join_key("EASE 001") == participant_ids.join_key("ease001")
                         == "ease001"))
    return checks


def main() -> int:
    checks = []

    # ── both timepoints, same participant → pre / post / delta rows ────────────────
    state = {"baseline": _entry("EASE-7", 0.10, 20.0, 60.0),
             "post": _entry("EASE-7", 0.50, 18.0, 58.0)}
    path = app.export_csv(state)
    rows = _read(path)
    by_tp = {r["timepoint"]: r for r in rows}
    checks.append(("three rows: pre, post, delta", set(by_tp) == {"pre", "post", "delta"}))
    checks.append(("pre face_score correct", abs(float(by_tp["pre"]["face_score"]) - 0.10) < 1e-9))
    checks.append(("delta face_score = post − pre", abs(float(by_tp["delta"]["face_score"]) - 0.40) < 1e-6))
    checks.append(("delta F0 = post − pre", abs(float(by_tp["delta"]["F0_mean_semitone"]) - (-2.0)) < 1e-6))
    checks.append(("statuses + flags present on pre row",
                   by_tp["pre"]["face_status"] == "ok" and by_tp["pre"]["voice_status"] == "ok"))
    checks.append(("delta row leaves status columns blank", by_tp["delta"]["face_status"] == ""))

    # ── DE-IDENTIFICATION: whitelist only — no file names / timestamps / paths ─────
    header = rows[0].keys() if rows else []
    raw = open(path).read()
    checks.append(("no 'file' column", "file" not in header))
    checks.append(("no 'time' column", "time" not in header))
    checks.append(("raw filename never appears in CSV", "SECRET_PATIENT_NAME" not in raw))
    checks.append(("header is exactly the whitelist", list(header) == app.EXPORT_COLS))
    checks.append(("study ID retained (de-identified key)", by_tp["pre"]["participant"] == "EASE-7"))
    checks.append(("NO redcap_id / selfreport_done columns",
                   "redcap_id" not in rows[0] and "selfreport_done" not in rows[0]))
    checks.append(("source sample rate exported for QC", by_tp["pre"]["source_sample_rate_hz"] == "48000"))

    # ── mismatched participants → NO delta row (can't Δ across subjects) ───────────
    state2 = {"baseline": _entry("EASE-7", 0.1, 20.0, 60.0),
              "post": _entry("EASE-9", 0.5, 18.0, 58.0)}
    rows2 = _read(app.export_csv(state2))
    checks.append(("mismatched participants → no delta row",
                   {r["timepoint"] for r in rows2} == {"pre", "post"}))

    # ── single timepoint → just that row, no crash ────────────────────────────────
    rows3 = _read(app.export_csv({"baseline": _entry("EASE-7", 0.1, 20.0, 60.0)}))
    checks.append(("baseline only → one pre row", [r["timepoint"] for r in rows3] == ["pre"]))

    # ── empty state → valid header-only CSV, no crash ─────────────────────────────
    rows4 = _read(app.export_csv({}))
    checks.append(("empty state → header-only CSV (no crash)", rows4 == []))

    # ── 2026-10 additions: APPENDED after every old column, never reordered ───────────
    checks.append(("old columns unchanged, same order, at the front",
                   app.EXPORT_COLS[:len(OLD_EXPORT_COLS)] == OLD_EXPORT_COLS))
    checks.append(("new columns appended at the end, in order (2026-10 QC, MediaPipe, v2, 2026-12 QC values, SwiftF0)",
                   app.EXPORT_COLS[len(OLD_EXPORT_COLS):] == ADDED_EXPORT_COLS + MP_EXPORT_COLS + V2_EXPORT_COLS
                   + QC_VALUE_EXPORT_COLS + SWIFTF0_EXPORT_COLS))
    checks.append(("CSV header == old whitelist + appended columns",
                   list(header) == OLD_EXPORT_COLS + ADDED_EXPORT_COLS + MP_EXPORT_COLS + V2_EXPORT_COLS
                   + QC_VALUE_EXPORT_COLS + SWIFTF0_EXPORT_COLS))
    # ── 2026-12 QC values: recorded values exported, old runs blank, muted run = no voicing ──
    e_new_b, e_new_p = _entry_v2("QC1"), _entry_v2("QC1")
    e_new_b["face"].update({"duration_s": 20.0, "face_box_edge_frac": 0.1, "face_box_off_frame_frac": 0.0,
                            "mp_frame_errors": 2})
    e_new_p["face"].update({"duration_s": 19.0, "face_box_edge_frac": 0.0, "face_box_off_frame_frac": 0.0,
                            "mp_frame_errors": 0})
    e_new_b["voice_stress"]["voiced_s"] = 6.5
    e_new_p["voice_stress"].update({"F0_mean_semitone": 0.0})   # an older muted clip: pitch saved as 0.0
    rq = {r["timepoint"]: r for r in _read(app.export_csv({"baseline": e_new_b, "post": e_new_p}))}
    checks.append(("2026-12 QC values exported (silent-clip length, face at edge, MediaPipe frame errors)",
                   rq["pre"]["face_duration_s"] == "20.0" and rq["pre"]["face_box_edge_frac"] == "0.1"
                   and rq["pre"]["mp_frame_errors"] == "2" and rq["delta"]["face_duration_s"] == "-1.0"))
    checks.append(("voiced speech: recorded seconds, and an older 0.0-pitch clip reads as none",
                   rq["pre"]["voiced_s"] == "6.5" and rq["pre"]["no_voiced_speech"] == "False"
                   and rq["post"]["voiced_s"] == "0.0" and rq["post"]["no_voiced_speech"] == "True"))
    # an older muted run: its 0.0 pitch / jitter / shimmer / HNR / arousal export blank, no Δ from them
    m_b, m_p = _entry("MUT", 0.1, 0.0, 60.0), _entry("MUT", 0.1, 24.0, 60.0)
    m_b["voice_stress"].update({"jitter": 0.0, "shimmer_dB": 0.0, "HNR_dB": 0.0, "F0_variability": 0.0,
                                "vocal_arousal_index": -2.58})
    rm = {r["timepoint"]: r for r in _read(app.export_csv({"baseline": m_b, "post": m_p}))}
    blanked = ("F0_mean_semitone", "F0_variability", "jitter", "shimmer_dB", "HNR_dB", "vocal_arousal_index")
    checks.append(("older muted run: voiced-only values blank on its row and on the Δ row, loudness kept",
                   all(rm["pre"][c] == "" and rm["delta"][c] == "" for c in blanked)
                   and rm["pre"]["loudness_mean"] == "1.0" and rm["delta"]["loudness_mean"] == "0.0"
                   and rm["pre"]["no_voiced_speech"] == "True"))
    checks.append(("old-format entries: 2026-12 QC value cells blank (can't be told)",
                   all(by_tp["pre"][c] == "" for c in QC_VALUE_EXPORT_COLS)))
    checks.append(("old-format entries: appended cells blank, qc flags False/blank",
                   by_tp["pre"]["n_sampled"] == "" and by_tp["pre"]["pipeline_epoch"] == ""
                   and by_tp["pre"]["qc_face_few_frames"] == "False"
                   and by_tp["pre"]["qc_voice_sr_mismatch"] == "False"))

    st5 = {"baseline": _entry_v2("EASE-7", sr=44100, f0=20.0),
           "post": _entry_v2("EASE-7", n=8, n_sampled=20, sr=48000, f0=19.0)}
    r5 = {r["timepoint"]: r for r in _read(app.export_csv(st5))}
    checks.append(("face QC values exported (n_sampled / det_rate / au04_zero_frac)",
                   r5["post"]["n_sampled"] == "20" and abs(float(r5["post"]["det_rate"]) - 0.4) < 1e-9
                   and r5["pre"]["au04_zero_frac"] == "0.25"))
    checks.append(("voice F0_median_semitone exported, with a Δ",
                   r5["pre"]["F0_median_semitone"] == "19.5" and abs(float(r5["delta"]["F0_median_semitone"]) + 1.0) < 1e-9))
    checks.append(("Δ for the appended face columns", float(r5["delta"]["n_sampled"]) == 0.0
                   and abs(float(r5["delta"]["det_rate"]) + 0.6) < 1e-9))
    checks.append(("pipeline_epoch on pre / post / delta",
                   all(r5[tp]["pipeline_epoch"] == "2026-10" for tp in ("pre", "post", "delta"))))
    checks.append(("only the epoch from provenance is exported (no commit / other provenance)",
                   "abc1234" not in open(app.export_csv(st5), encoding="utf-8").read()))
    checks.append(("few-frames flag: post row + delta row only",
                   (r5["pre"]["qc_face_few_frames"], r5["post"]["qc_face_few_frames"], r5["delta"]["qc_face_few_frames"])
                   == ("False", "True", "True")))
    checks.append(("sample-rate mismatch flag on all three rows",
                   all(r5[tp]["qc_voice_sr_mismatch"] == "True" for tp in ("pre", "post", "delta"))))
    checks.append(("frame-count mismatch (20 vs 8) flagged on all three rows",
                   all(r5[tp]["qc_face_frame_mismatch"] == "True" for tp in ("pre", "post", "delta"))))
    checks.append(("un-triggered pair flags are False",
                   all(r5[tp][c] == "False" for tp in ("pre", "post", "delta")
                       for c in ("qc_face_brow_floor", "qc_voice_f0_jump"))))
    checks.append(("statuses still exported as recorded (QC changes no status)",
                   r5["post"]["face_status"] == "ok" and r5["post"]["voice_status"] == "ok"))

    # ── MediaPipe columns: values + Δ, mp_error passed through, blank on old entries ──
    st7 = {"baseline": _entry_v2("EASE-7"), "post": _entry_v2("EASE-7")}
    st7["baseline"]["face"].update({k: None for k in app.MP_SUMMARY_KEYS})
    st7["baseline"]["face"].update(mp_brow_down=0.20, mp_inner_brow_dist_iod=0.45, mp_n_frames=20,
                                   mp_n_sampled=20, mp_detect_rate=1.0, mp_model="face_landmarker float16 v1")
    st7["post"]["face"].update({k: None for k in app.MP_SUMMARY_KEYS}, mp_error="exit -6")
    r7 = {r["timepoint"]: r for r in _read(app.export_csv(st7))}
    checks.append(("mp_* values exported (pre)", r7["pre"]["mp_brow_down"] == "0.2" and r7["pre"]["mp_n_frames"] == "20"))
    checks.append(("mp_error exported; failed side blank; no Δ across a failed side",
                   r7["post"]["mp_error"] == "exit -6" and r7["post"]["mp_brow_down"] == ""
                   and r7["delta"]["mp_brow_down"] == ""))
    st7["post"]["face"].update(mp_brow_down=0.15, mp_error=None)
    r7 = {r["timepoint"]: r for r in _read(app.export_csv(st7))}
    checks.append(("Δ for the mp_* columns", abs(float(r7["delta"]["mp_brow_down"]) + 0.05) < 1e-9))
    checks.append(("mp_model / mp_version stay out of the CSV",
                   "mp_model" not in app.EXPORT_COLS and "face_landmarker" not in open(app.export_csv(st7), encoding="utf-8").read()))
    checks.append(("old-format entries: mp_* cells blank", by_tp["pre"]["mp_brow_down"] == "" and by_tp["pre"]["mp_error"] == ""))

    st6 = {"baseline": _entry_v2("EASE-7", sr=44100), "post": _entry_v2("EASE-9", n=8, sr=48000)}
    r6 = {r["timepoint"]: r for r in _read(app.export_csv(st6))}
    checks.append(("mismatched participants → pre-vs-post flags blank, own few-frames flag kept",
                   r6["pre"]["qc_voice_sr_mismatch"] == "" and r6["post"]["qc_voice_sr_mismatch"] == ""
                   and r6["post"]["qc_face_few_frames"] == "True" and r6["pre"]["qc_face_few_frames"] == "False"))

    checks += v2_and_housekeeping_checks(st5, r5)

    print("── data-export (download CSV) ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
