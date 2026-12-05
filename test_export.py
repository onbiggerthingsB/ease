#!/usr/bin/env python3
"""Tests for the de-identified results CSV export (download button → export_csv()).

Run in .venv:  .venv/bin/python test_export.py
"""
import csv

import app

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
    checks.append(("new columns appended at the end, in order (2026-10 QC, then MediaPipe)",
                   app.EXPORT_COLS[len(OLD_EXPORT_COLS):] == ADDED_EXPORT_COLS + MP_EXPORT_COLS))
    checks.append(("CSV header == old whitelist + appended columns",
                   list(header) == OLD_EXPORT_COLS + ADDED_EXPORT_COLS + MP_EXPORT_COLS))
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

    print("── data-export (download CSV) ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
