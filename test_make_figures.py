#!/usr/bin/env python3
"""Test the readable pre→post figure generator (make_figures.py) — scoring v2 semantics.

Builds a temp runs/ with 5 fake participants (face + voice, pre + post) and checks that
make_figures scores them with scoring.score_v2, exactly like the in-app report:
  • only the TWO headline markers (brow/forehead composite, pitch) are counted, with
    toward / within noise / away judged against the noise band (within-noise is not "toward");
  • descriptors are plotted two-sided and never counted;
  • a QC-blocked pair (44.1 vs 48 kHz → voice not evaluable) is left out of that channel's
    panels and counts — headline AND voice descriptors — and listed with its reason, as is a
    channel with no data;
  • the newest capture per participant × timepoint wins, the same file join_outcomes picks.
A second run with 14 participants (past the N >= 12 estimation threshold) checks the estimation
plots: each headline marker's panel uses only its SCORED pairs (toward / within noise / away —
never an at-floor face pair) and is drawn only with >= 12 of them; a marker left with fewer
(here pitch: 10 pairs blocked by 44.1 vs 48 kHz) gets no confidence interval, and SUMMARY.txt
says so with its count. A stale estimation.png from an earlier run is removed.
Run in .venv:
    .venv/bin/python test_make_figures.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable
sys.path.insert(0, str(HERE))
import join_outcomes as J  # noqa: E402
import make_figures as MF  # noqa: E402


def _result(pid, tp, tens, f0, sr=48000, face=True, stamp="00"):
    face_d = None
    if face:
        face_d = {"AU01": tens, "AU04": tens, "AU06": 0.0, "AU09": tens, "AU12": 0.0,
                  "duchenne": 0.0, "tension_au": tens, "face_score": -tens,
                  "n_frames": 20, "n_sampled": 20, "det_rate": 1.0, "duchenne_std": 0.0}
    return {
        "schema_version": 4, "participant": pid, "timepoint": tp,
        "time": f"2026-06-22T10:00:{stamp}.000000", "audio_missing": False,
        "face": face_d, "scores": {"face": None if not face else -tens},
        "voice_stress": {"F0_mean_semitone": f0, "F0_variability": 0.2, "loudness_mean": 0.9,
                         "shimmer_dB": 1.0, "HNR_dB": 5.0, "jitter": 0.02,
                         "vocal_arousal_index": -0.3, "duration_s": 60.0,
                         "source_sample_rate_hz": sr, "egemaps_sr_hz": 16000, "sample_rate_hz": 16000},
        "face_status": "ok" if face else "no face", "voice_status": "ok", "silent_speech_flag": False,
        "provenance": {"pipeline_epoch": "2026-10", "git_commit": "abc1234"},
    }


# (pid, pre (tension, f0, sr, face), post (tension, f0, sr, face))
DATA = [
    ("P1", (0.30, 22.0, 48000, True), (0.10, 20.0, 48000, True)),   # face toward · voice toward
    ("P2", (0.25, 24.0, 48000, True), (0.23, 24.2, 48000, True)),   # face within · voice within
    ("P3", (0.20, 21.0, 48000, True), (0.35, 20.4, 48000, True)),   # face away   · voice toward
    ("P4", (0.30, 22.0, 44100, True), (0.20, 21.0, 48000, True)),   # face toward · voice NOT EVALUABLE
    ("P5", (0.30, 23.0, 48000, True), (None, 23.0, 48000, False)),  # face NO DATA · voice within
]


def _estimation_checks(checks):
    """14 participants: face — 12 readable pairs (toward / within / away) + 2 at floor; pitch —
    10 pairs blocked by 44.1 vs 48 kHz, 4 scored."""
    import numpy as np
    rows = []
    for i in range(14):
        pid = f"E{i:02d}"
        floor = i >= 12
        tb, tp = (0.010, 0.012) if floor else (0.30, 0.30 - 0.02 * (i % 6) + 0.01 * (i % 4))
        sr_b = 44100 if i < 10 else 48000
        rows.append((pid, (tb, 22.0, sr_b, True), (tp, 21.0 + 0.1 * i, 48000, True)))
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        runs, out = td / "runs", td / "figures"
        for pid, pre, post in rows:
            for tp, (tens, f0, sr, face) in (("pre", pre), ("post", post)):
                d = runs / f"{pid}_{tp}"
                d.mkdir(parents=True)
                stamp = "00" if tp == "pre" else "05"
                (d / f"result-2026-06-22T10-00-{stamp}-000000.json").write_text(
                    json.dumps(_result(pid, tp, tens, f0, sr, face, stamp)), encoding="utf-8")
        out.mkdir()
        (out / "estimation.png").write_bytes(b"an earlier run's plot")
        r = subprocess.run([PY, str(HERE / "make_figures.py"), "--runs", str(runs), "--out", str(out)],
                           capture_output=True, text=True, timeout=180, cwd=str(HERE))
        summary = (out / "SUMMARY.txt").read_text(encoding="utf-8") if (out / "SUMMARY.txt").exists() else ""
        checks.append(("N=14: make_figures exits 0, estimation.png drawn", r.returncode == 0
                       and (out / "estimation.png").stat().st_size > 1000, (r.stderr or "")[-300:]))
        checks.append(("N=14: SUMMARY says pitch's estimation plot was skipped, with its 4 scored pairs",
                       "Pitch: estimation plot skipped — 4 scored pair(s), need 12." in summary, summary[-600:]))
        checks.append(("N=14: the face (12 scored pairs) is not listed as skipped",
                       "Brow/forehead composite: estimation plot skipped" not in summary, ""))

        results, _ = MF.load_results(runs)
        pairs = MF.marker_pairs(MF.score_pairs(results))
        face_v = [v for *_, v in pairs["tension_au"]]
        checks.append(("N=14 fixture: 12 readable face pairs + 2 at floor; pitch 4 scored",
                       len(face_v) == 14 and face_v.count("at_floor") == 2
                       and len(MF.scored_pairs(pairs, "tension_au")) == 12
                       and len(MF.scored_pairs(pairs, "F0_mean_semitone")) == 4, face_v))
        fig = MF.fig_estimation(pairs, sorted({p for p, _ in results}), 12)
        titles = [ax.get_title() for ax in fig.axes if ax.get_title()] if fig else []
        used = MF.scored_pairs(pairs, "tension_au")
        md = float(np.mean([(post - pre) * -1 for _p, pre, post, _v in used]))
        checks.append(("estimation: one panel (face), none for pitch's 4 pairs",
                       len(titles) == 1 and titles[0].startswith("Brow/forehead composite (n=12)"), titles))
        checks.append(("estimation: the face Δ is the mean of the 12 scored pairs (at-floor pairs left out)",
                       bool(titles) and f"Δ(toward calmer)={md:+.2f}" in titles[0], (titles, md)))
        pts = [len(c.get_offsets()) for ax in fig.axes for c in ax.collections] if fig else []
        checks.append(("estimation: 12 before + 12 after points drawn, not 14", pts[:2] == [12, 12], pts))
        checks.append(("estimation: a marker under the minimum gets no panel even when called directly",
                       MF.fig_estimation({"F0_mean_semitone": pairs["F0_mean_semitone"]}, [], 12) is None, ""))

        out2 = td / "figures_n5"
        out2.mkdir()
        (out2 / "estimation.png").write_bytes(b"an earlier run's plot")
        r = subprocess.run([PY, str(HERE / "make_figures.py"), "--runs", str(runs), "--out", str(out2),
                            "--min-estimation-n", "20"], capture_output=True, text=True, timeout=180, cwd=str(HERE))
        checks.append(("estimation skipped (N below the minimum) → an earlier run's estimation.png is removed",
                       r.returncode == 0 and not (out2 / "estimation.png").exists(), ""))


def main() -> int:
    checks = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        runs = td / "runs"
        for pid, pre, post in DATA:
            for tp, (tens, f0, sr, face) in (("pre", pre), ("post", post)):
                d = runs / f"{pid}_{tp}"
                d.mkdir(parents=True)
                stamp = "00" if tp == "pre" else "05"
                (d / f"result-2026-06-22T10-00-{stamp}-000000.json").write_text(
                    json.dumps(_result(pid, tp, tens, f0, sr, face, stamp)), encoding="utf-8")
        # an OLDER P1 pre capture with a different value: the newest (above) must win
        (runs / "P1_pre" / "result-2026-06-21T09-00-00-000000.json").write_text(
            json.dumps(_result("P1", "pre", 0.90, 30.0)), encoding="utf-8")

        out = td / "figures"
        r = subprocess.run([PY, str(HERE / "make_figures.py"), "--runs", str(runs), "--out", str(out)],
                           capture_output=True, text=True, timeout=180, cwd=str(HERE))
        checks.append(("make_figures exits 0", r.returncode == 0, (r.stderr or "")[-300:]))
        for name in ("slopegraph.png", "effect_direction.png", "figures.pdf", "SUMMARY.txt"):
            checks.append((f"{name} produced", (out / name).exists(), ""))
        summary = (out / "SUMMARY.txt").read_text(encoding="utf-8") if (out / "SUMMARY.txt").exists() else ""

        checks.append(("summary reports N = 5 and the scoring version",
                       "N = 5" in summary and "Scoring: v2-2026-10" in summary, summary[:200]))
        checks.append(("face: toward 2 of 4 scored, 1 within noise, 1 away (P5 has no face data)",
                       "Brow/forehead composite: toward calmer in 2 of 4 scored pair(s); 1 within noise "
                       "(±0.05), 1 away" in summary, ""))
        checks.append(("voice: toward 2 of 4 scored, 2 within noise, 0 away (P4 excluded by QC)",
                       "Pitch: toward calmer in 2 of 4 scored pair(s); 2 within noise (±0.5 st), 0 away"
                       in summary, ""))
        checks.append(("QC-blocked pair listed with its reason",
                       "P4 — voice not evaluable: different recording settings before and after "
                       "(44.1 vs 48 kHz)" in summary, ""))
        checks.append(("channel without data listed", "P5 — face no data:" in summary, ""))
        checks.append(("descriptors listed as never counted (no 'toward calmer in' for them)",
                       "NEVER counted" in summary
                       and not any(f"{d['label']}: toward" in summary for d in MF.scoring.DESCRIPTORS), ""))
        checks.append(("no v1 counting of every voice feature (no 'Loudness: moved toward')",
                       "moved toward calmer in" not in summary, ""))
        checks.append(("v2 plain labels; smile composite / v1 labels gone",
                       "Facial tension" not in summary and "Warm smile" not in summary
                       and "Genuine smile" not in summary, ""))
        checks.append(("summary frames markers as exploratory", "exploratory" in summary.lower(), ""))
        checks.append(("summary has NO redcap / self-report wording",
                       "redcap" not in summary.lower() and "self-report" not in summary.lower(), ""))
        checks.append(("estimation skipped at N<12 (note present)", "skipped at N=5" in summary, ""))

        # ── in-process: what goes into the panels ──
        results, _ = MF.load_results(runs)
        df, _ = J.load_emotion_json(runs)
        join_p1 = float(df[(df.participant == "P1") & (df.timepoint == "pre")]["face_tension_au"].iloc[0])
        checks.append(("newest capture wins — the same file join_outcomes picks",
                       results[("P1", "pre")]["face"]["tension_au"] == 0.30 == join_p1, join_p1))
        scores = MF.score_pairs(results)
        pairs = MF.marker_pairs(scores)
        pitch_pids = sorted(p for p, *_ in pairs["F0_mean_semitone"])
        loud_pids = sorted(p for p, *_ in pairs["loudness_mean"])
        face_pids = sorted(p for p, *_ in pairs["tension_au"])
        checks.append(("QC-blocked P4: no pitch AND no voice-descriptor points",
                       "P4" not in pitch_pids and "P4" not in loud_pids, (pitch_pids, loud_pids)))
        checks.append(("P4's face still plotted; P5's face (no data) not",
                       "P4" in face_pids and "P5" not in face_pids, face_pids))
        checks.append(("descriptor points carry no verdict (never counted)",
                       all(v is None for k in ("loudness_mean", "AU04") for *_, v in pairs[k]), ""))
        fig = MF.fig_effect_direction(pairs, sorted(scores))
        labels = [t.get_text() for t in fig.axes[0].texts]
        checks.append(("effect-direction figure has exactly the 2 headline markers",
                       "Brow/forehead composite" in labels and "Pitch" in labels
                       and not any(d["label"] in labels for d in MF.scoring.DESCRIPTORS), labels))
        checks.append(("its counts: face 2/4 toward · 1 within · 1 away",
                       "2/4 toward · 1 within noise · 1 away" in labels, labels))
        fig = MF.fig_slopegraph(pairs, sorted(scores))
        subs = [t.get_text() for ax in fig.axes for t in ax.texts]
        checks.append(("slopegraph: headline panels say counted + calmer = lower; descriptors 'not counted'",
                       subs.count("counted · calmer = lower") == 2
                       and subs.count("two-sided · not counted") == len(MF.scoring.DESCRIPTORS), subs[:4]))

    _estimation_checks(checks)

    print("── make_figures (readable pre→post figures, scoring v2) ──")
    ok = True
    for name, passed, detail in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}" + (f"   — {detail}" if detail and not passed else ""))
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
