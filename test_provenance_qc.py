#!/usr/bin/env python3
"""Provenance block + QC notes (run in .venv).

  • run_provenance(): pipeline epoch, EASE release (ease_version), git commit, code hashes, OS/arch, Python + package
    versions per venv, ffmpeg line, weights SHA-256 from the committed manifest, face device.
    Collected once and cached (a second call never shells out); no username / home path.
  • _save_run writes it into every result JSON, still schema_version 4, with every
    pre-existing key kept in the same order with the same values.
  • join_outcomes reads new (with provenance) and old (without) result JSONs with no
    unknown-channel warning, and lifts pipeline_epoch (blank for old runs).
  • qc_notes: each note appears when triggered and is absent otherwise; old-format entries
    (no n_sampled / det_rate / source_sample_rate_hz) never crash or raise a false note.
  • the v1 notes are surfaced in the report — the brow-floor note in the quality banner, every
    note with the v1 comparison table (⚠ on that channel's rows) — and NEVER move a v1 status,
    noise band, direction or the v1 tally, nor any v2 verdict (report with vs without the notes).

Run:  .venv/bin/python test_provenance_qc.py     (exit 0 = PASS, 1 = FAIL)
"""
import copy
import getpass
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import app
import join_outcomes as J
import test_report
from verify_install import read_manifest

HERE = Path(__file__).resolve().parent

# The result-JSON keys _save_run wrote BEFORE provenance — they must stay, in this order.
OLD_RESULT_KEYS = ["schema_version", "participant", "timepoint", "time", "audio_missing", "face",
                   "scores", "voice_stress", "face_status", "voice_status", "silent_speech_flag"]


def _face(n=20, n_sampled=20, au04=0.10, au09=0.10, tension=0.20, new_fields=True):
    f = {"duchenne": 0.6, "tension_au": tension, "face_score": 0.6 - tension,
         "AU01": 0.4, "AU04": au04, "AU06": 0.6, "AU09": au09, "AU12": 0.6,
         "n_frames": n, "duchenne_std": 0.05}
    if new_fields:  # keys only the 2026-10 face bridge writes
        f.update({"n_sampled": n_sampled, "det_rate": n / n_sampled, "au04_zero_frac": 0.0})
    return f


def _voice(f0=28.0, sr=48000, new_fields=True):
    v = {"F0_mean_semitone": f0, "F0_variability": 0.2, "loudness_mean": 0.7,
         "shimmer_dB": 1.0, "HNR_dB": 12.0, "jitter": 0.02, "duration_s": 60.0}
    if new_fields:
        v["source_sample_rate_hz"] = sr
        v["F0_median_semitone"] = f0 - 0.1
    return v


def _entry(face, voice):
    return {"face": face, "face_score": (face or {}).get("face_score"), "voice_stress": voice,
            "face_status": "ok" if face else "no face", "voice_status": "ok" if voice else "no audio",
            "silent_speech_flag": False, "audio_missing": False, "participant": "P01",
            "time": "2026-10-27T10:00:00.000000"}


def _codes(notes):
    return sorted(n["code"] for n in notes)


def _texts(notes):
    return [n["text"] for n in notes]


def _qc_lines_removed(md: str) -> list:
    """The report with every v1-QC-note addition taken out (the v1 note list, the brow-floor
    banner line, ⚠ row markers), blank lines dropped — must equal the report rendered with
    qc_notes switched off. (The rest of the banner comes from scoring v2's own checks.)"""
    out = []
    for line in md.replace(" ⚠", "").splitlines():
        if ("v1 QC notes" in line or "AU04 and AU09 are at their floor" in line
                or re.match(r"^- (Face|Voice): ", line)):
            continue
        if line.strip():
            out.append(line)
    return out


def main() -> int:
    checks = []

    # ── provenance block ─────────────────────────────────────────────────────────────
    prov = app.run_provenance()
    want = {"pipeline_epoch", "git_commit", "git_dirty", "code_sha256", "os", "os_version", "arch",
            "python", "packages", "ffmpeg", "weights_sha256", "face_device"}
    checks.append(("provenance has every expected key", want <= set(prov)))
    checks.append(("pipeline_epoch == '2026-10'", prov.get("pipeline_epoch") == "2026-10"))
    checks.append(("ease_version == the installed release the app shows (EASE_VERSION; 'dev' in a checkout)",
                   prov.get("ease_version") == app.APP_VERSION and bool(prov.get("ease_version"))))
    checks.append(("face_device == 'cpu'", prov.get("face_device") == "cpu"))
    manifest, _ = read_manifest(HERE / "weights.sha256")
    checks.append(("weights_sha256 == the committed manifest (5 files)",
                   prov.get("weights_sha256") == manifest and len(manifest) == 5))
    mp_manifest, _ = read_manifest(HERE / "weights.sha256", "weights_mp")
    checks.append(("weights_mp_sha256 == the manifest's MediaPipe entry (added key)",
                   prov.get("weights_mp_sha256") == mp_manifest and list(mp_manifest) == ["face_landmarker.task"]))
    pk = prov.get("packages", {})
    checks.append(("package versions: gradio (.venv)", pk.get("main", {}).get("gradio") not in (None, "unavailable")))
    checks.append(("package versions: openface-test + torch (.venv-face)",
                   all(pk.get("face", {}).get(d) not in (None, "unavailable", "not installed")
                       for d in ("openface-test", "torch"))))
    checks.append(("package versions: mediapipe (.venv-face)",
                   pk.get("face", {}).get("mediapipe") not in (None, "unavailable", "not installed")))
    checks.append(("package versions: opensmile (.venv-outcomes)",
                   pk.get("outcomes", {}).get("opensmile") not in (None, "unavailable", "not installed")))
    checks.append(("python version recorded (app + each venv)",
                   bool(prov.get("python")) and all(pk.get(v, {}).get("python") for v in ("main", "face", "outcomes"))))
    checks.append(("ffmpeg version line recorded",
                   prov.get("ffmpeg", "").startswith("ffmpeg version") or not app.FFMPEG))
    checks.append(("code_sha256 covers the measurement code",
                   set(prov.get("code_sha256", {})) == set(app.PROVENANCE_CODE_FILES)
                   and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in prov["code_sha256"].values())))
    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                             capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        git = ""
    checks.append(("git_commit = short HEAD (or 'unknown' without git)",
                   prov.get("git_commit") == (git or "unknown")))

    # no username / home path anywhere in it
    dump = json.dumps(prov)
    home = Path.home()
    leaves = []

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, str):
            leaves.append(o)
    walk(prov)
    user = getpass.getuser()
    checks.append(("no home path in provenance", str(home) not in dump and home.as_posix() not in dump))
    checks.append(("no absolute path in any provenance value", not any(os.path.isabs(v) for v in leaves)))
    checks.append(("no username in provenance",
                   len(user) < 3 or not re.search(rf"(?<![0-9A-Za-z]){re.escape(user)}(?![0-9A-Za-z])", dump)))
    checks.append(("_scrub_home rewrites the home folder to ~",
                   app._scrub_home({"p": str(home / "x")})["p"].startswith("~")))

    # cached once: a second call must not shell out, and callers get a copy
    real_run = app.subprocess.run
    calls = []
    app.subprocess.run = lambda *a, **k: calls.append(a) or (_ for _ in ()).throw(RuntimeError("no"))
    try:
        again = app.run_provenance()
    finally:
        app.subprocess.run = real_run
    checks.append(("cached: second call does not shell out", calls == [] and again == prov))
    again["pipeline_epoch"] = "tampered"
    checks.append(("returned copy can't mutate the cache", app.run_provenance()["pipeline_epoch"] == "2026-10"))

    # never raises, even if collection blows up
    saved, real_collect = app._PROVENANCE, app._collect_provenance
    app._PROVENANCE = None
    app._collect_provenance = lambda: 1 / 0
    try:
        broken = app.run_provenance()
    finally:
        app._PROVENANCE, app._collect_provenance = saved, real_collect
    checks.append(("collection failure → minimal block, no raise",
                   broken.get("pipeline_epoch") == "2026-10" and "error" in broken))

    # ── _save_run: provenance in every result JSON, existing keys untouched ──────────
    real_runs = app.RUNS_DIR
    with tempfile.TemporaryDirectory() as td:
        app.RUNS_DIR = Path(td)
        try:
            e_new = dict(_entry(_face(), _voice()), provenance=app.run_provenance())
            e_bare = _entry(_face(), _voice())                 # no provenance on the entry
            d_new = json.loads(app._save_run("P01", "pre", e_new).read_text(encoding="utf-8"))
            e_bare["time"] = "2026-10-27T10:00:01.000000"
            d_bare = json.loads(app._save_run("P01", "post", e_bare).read_text(encoding="utf-8"))
        finally:
            app.RUNS_DIR = real_runs
    checks.append(("result JSON still schema_version 4", d_new["schema_version"] == 4 == app.RESULT_SCHEMA_VERSION))
    checks.append(("existing keys kept, same order, provenance appended last",
                   list(d_new) == OLD_RESULT_KEYS + ["provenance"]))
    checks.append(("existing values unchanged (face / voice / statuses)",
                   d_new["face"] == e_new["face"] and d_new["voice_stress"] == e_new["voice_stress"]
                   and d_new["scores"] == {"face": e_new["face_score"]} and d_new["face_status"] == "ok"))
    checks.append(("provenance written from the entry", d_new["provenance"] == app.run_provenance()))
    checks.append(("entry without provenance still gets the block", d_bare.get("provenance") == app.run_provenance()))
    checks.append(("no home path in the saved JSON's provenance",
                   str(home) not in json.dumps(d_new["provenance"])))

    # ── readers: join_outcomes on new + old JSONs ────────────────────────────────────
    with tempfile.TemporaryDirectory() as td:
        runs = Path(td)
        (runs / "P01_pre").mkdir()
        (runs / "P01_pre" / "result-2026-10-27T10-00-00-000000.json").write_text(json.dumps(d_new), encoding="utf-8")
        old = {k: d_new[k] for k in OLD_RESULT_KEYS}            # a pre-2026-10 run: no provenance
        old.update(participant="P00", timepoint="pre")
        (runs / "P00_pre").mkdir()
        (runs / "P00_pre" / "result-2026-06-22T10-00-00-000000.json").write_text(json.dumps(old), encoding="utf-8")
        df, warns = J.load_emotion_json(runs)
    by_pid = {r["participant"]: r for _, r in df.iterrows()}
    checks.append(("join: no unknown-channel / schema warning for provenance", warns == []))
    checks.append(("join: pipeline_epoch lifted for a new run", by_pid["P01"]["pipeline_epoch"] == "2026-10"))
    checks.append(("join: old run → blank pipeline_epoch (no crash)", by_pid["P00"]["pipeline_epoch"] is None
                   or str(by_pid["P00"]["pipeline_epoch"]) in ("nan", "None")))
    checks.append(("join: face/voice values unchanged by the new key",
                   abs(by_pid["P01"]["face_tension_au"] - 0.20) < 1e-12
                   and abs(by_pid["P01"]["va_F0_mean_semitone"] - 28.0) < 1e-12))

    # ── QC notes: present when triggered, absent otherwise ───────────────────────────
    ok_b, ok_p = _entry(_face(), _voice()), _entry(_face(), _voice())
    checks.append(("clean pair → no QC notes", app.qc_notes(ok_b, ok_p) == []))

    few = app.qc_notes(ok_b, _entry(_face(n=8, n_sampled=20), _voice()))
    checks.append(("few frames (8 of 20, post) → note", "few usable face frames: 8 of 20 (post)" in _texts(few)))
    low_rate = app.qc_notes(_entry(_face(n=12, n_sampled=24), _voice()), ok_p)
    checks.append(("det_rate 0.5 (12 of 24, pre) → note", "few usable face frames: 12 of 24 (pre)" in _texts(low_rate)))
    checks.append(("15 of 20 frames (det_rate 0.75) → no few-frames note",
                   "face_few_frames" not in _codes(app.qc_notes(_entry(_face(n=15), _voice()), ok_p))))

    mism = app.qc_notes(_entry(_face(n=24, n_sampled=25), _voice()), _entry(_face(n=11, n_sampled=12), _voice()))
    checks.append(("frame-count ratio 24/11 > 2 → mismatch note (only)",
                   _codes(mism) == ["face_frame_mismatch"]
                   and "face frame-count mismatch pre/post (24 vs 11 frames)" in _texts(mism)))
    checks.append(("frame-count ratio exactly 2 → no mismatch note",
                   app.qc_notes(_entry(_face(n=20), _voice()), _entry(_face(n=10, n_sampled=10), _voice())) == []))

    floor_b = _entry(_face(au04=0.001, au09=0.002), _voice())
    floor_p = _entry(_face(au04=0.0, au09=0.004), _voice())
    floor = app.qc_notes(floor_b, floor_p)
    checks.append(("AU04+AU09 < 0.005 at pre AND post → brow-floor note",
                   _texts(floor) == ["brow AUs at floor, so the composite reflects AU01 only"]))
    checks.append(("brow floor at one timepoint only → no note",
                   app.qc_notes(floor_b, _entry(_face(au04=0.01, au09=0.0), _voice())) == []))

    sr = app.qc_notes(_entry(_face(), _voice(sr=44100)), _entry(_face(), _voice(sr=48000)))
    checks.append(("44.1 vs 48 kHz → recording-settings note",
                   _texts(sr) == ["different recording settings pre vs post: 44.1 vs 48 kHz"]))

    jump = app.qc_notes(_entry(_face(), _voice(f0=30.0)), _entry(_face(), _voice(f0=26.5)))
    checks.append(("|ΔF0| 3.5 st → implausible pitch-change note",
                   _codes(jump) == ["voice_f0_jump"] and "check the recording" in _texts(jump)[0]))
    checks.append(("|ΔF0| exactly 3 st → no note",
                   app.qc_notes(_entry(_face(), _voice(f0=30.0)), _entry(_face(), _voice(f0=27.0))) == []))

    # ── old-format runs: no crash, no false note ─────────────────────────────────────
    old_b = _entry(_face(new_fields=False), _voice(sr=None, new_fields=False))
    old_p = _entry(_face(new_fields=False), _voice(f0=27.5, new_fields=False))
    checks.append(("old-format pair (no n_sampled/det_rate/sample rate) → no notes", app.qc_notes(old_b, old_p) == []))
    checks.append(("old-format pre vs new post (rate missing on one side) → no sr note",
                   "voice_sr_mismatch" not in _codes(app.qc_notes(old_b, _entry(_face(), _voice(sr=44100))))))
    checks.append(("old-format with genuinely few frames → note without 'of m'",
                   "few usable face frames: 8 (pre)" in _texts(app.qc_notes(_entry(_face(n=8, new_fields=False), None), None))))
    checks.append(("missing channels / None entries → no crash, no notes",
                   app.qc_notes(None, None) == [] and app.qc_notes(_entry(None, None), _entry(None, None)) == []
                   and app.qc_notes({"face": {"_backend_error": "x"}, "voice_stress": {"error": "y"}}, ok_p) == []))
    checks.append(("result-JSON payloads (old run read from disk) work too", app.qc_notes(old, d_new) == []))
    try:
        md_old, _ = app.report({"baseline": old_b, "post": old_p})
        export_old = app.export_csv({"baseline": old_b, "post": old_p})
        old_ok = "QC notes" not in md_old and "Quality notes" not in md_old and Path(export_old).exists()
    except Exception as e:  # noqa: BLE001
        old_ok = False
        print(f"  old-format report/export raised {type(e).__name__}: {e}")
    checks.append(("old-format report + export: no crash, no QC note", old_ok))

    # ── surfaced: banner (brow floor) + the v1 comparison table; face note marks the face row only ──
    st = {"baseline": dict(floor_b, voice_stress=_voice(f0=30.0)),
          "post": dict(floor_p, voice_stress=_voice(f0=29.0))}
    md, _ = app.report(st)
    banner = md[:md.index("**Face:**")]
    v1 = md[md.index(app.V1_TITLE):]
    checks.append(("brow-floor note shown in the quality banner, before any result",
                   "Quality check: read this first" in banner and "AU04 and AU09 are at their floor" in banner))
    checks.append(("note listed with the v1 comparison table", "brow AUs at floor" in v1 and "v1 QC notes" in v1))
    rows = {line.split("|")[1].strip(): line for line in v1.splitlines() if line.startswith("| ")}
    checks.append(("⚠ on the v1 face row, not on the voice rows",
                   "⚠" in rows["Brow/forehead composite"] and "⚠" not in rows["F0 mean"]))

    # ── the notes never move a status / band / direction / the tally ─────────────────
    heavy_b = _entry(_face(n=24, n_sampled=25, au04=0.001, au09=0.001, tension=0.30), _voice(f0=30.0, sr=44100))
    heavy_p = _entry(_face(n=8, n_sampled=20, au04=0.002, au09=0.0, tension=0.10), _voice(f0=26.0, sr=48000))
    heavy = {"baseline": heavy_b, "post": heavy_p}
    checks.append(("every QC note fires on the heavy fixture",
                   set(_codes(app.qc_notes(heavy_b, heavy_p))) == {"face_few_frames", *app.QC_PAIR_CODES}))
    # same scored values, QC-only inputs neutralized → identical signals (status, noise, direction, note)
    calm_b, calm_p = copy.deepcopy(heavy_b), copy.deepcopy(heavy_p)
    for e in (calm_b, calm_p):
        e["face"].update(n_frames=20, n_sampled=20, det_rate=1.0, AU04=0.1, AU09=0.1)
        e["voice_stress"]["source_sample_rate_hz"] = 48000
    checks.append(("signals identical with vs without the QC-triggering inputs",
                   app._convergence_signals(heavy_b, heavy_p) == app._convergence_signals(calm_b, calm_p)))
    sig = {s["kind"]: s for s in app._convergence_signals(heavy_b, heavy_p)}
    checks.append(("statuses still follow noise band + direction (F0 −4 st → toward; tension −0.2 → toward)",
                   sig["f0_mean"]["status"] == "green" and sig["tension"]["status"] == "green"
                   and sig["f0_mean"]["noise"] == 0.5 and sig["tension"]["noise"] == 0.05
                   and sig["f0_mean"]["direction"] == -1 and sig["tension"]["direction"] == -1))
    md_on, _ = app.report(heavy)
    real_qc = app.qc_notes
    app.qc_notes = lambda b, p: []
    try:
        md_off, _ = app.report(heavy)
    finally:
        app.qc_notes = real_qc
    tally = re.compile(r"v1's old tally: \d+ of \d+ rows labelled[^\n]*")
    checks.append(("v1 tally line identical with and without the notes",
                   tally.findall(md_on) == tally.findall(md_off) and len(tally.findall(md_on)) == 1))
    table = re.compile(r"^\| (Brow/forehead composite|Pitch) \|.*$", re.M)
    # the main table only: the v1 comparison's face row now carries the same name (and its ⚠)
    main_on, main_off = md_on[:md_on.index("<details")], md_off[:md_off.index("<details")]
    checks.append(("v2 headline + verdict rows identical with and without the notes",
                   table.findall(main_on) == table.findall(main_off) and len(table.findall(main_on)) == 2
                   and md_on[md_on.index("**Face:**"):md_on.index("| Marker |")]
                   == md_off[md_off.index("**Face:**"):md_off.index("| Marker |")]))
    checks.append(("report with notes == report without, plus only the note lines and ⚠ markers",
                   _qc_lines_removed(md_on) == _qc_lines_removed(md_off) and md_on != md_off))
    checks.append(("default test_report fixture keeps its 6-of-6 tally",
                   "v1's old tally: 6 of 6 rows labelled \"toward\" (0 \"away\", 0 \"within\")"
                   in app.report(test_report._state())[0]))

    # ── do_analyze puts provenance on the state entry (→ export / _save_run) ─────────
    saved_fns = (app.analyze_face_video, app.extract_audio_16k, app.run_outcomes, app._save_run,
                 app._purge_clip, app.mean_volume_db, app.probe_sample_rate)
    try:
        app.analyze_face_video = lambda p: _face()
        app.extract_audio_16k = lambda p: "R.wav"
        app.run_outcomes = lambda w: {"available": True, "voice": _voice(new_fields=False)}
        app._save_run = lambda *a, **k: Path("unused")
        app._purge_clip = lambda p: None
        app.mean_volume_db = lambda p: None
        app.probe_sample_rate = lambda p: 48000
        st2, _, _ = app.do_analyze("S.mp4", "R.mp4", "P01", "baseline", {})
    finally:
        (app.analyze_face_video, app.extract_audio_16k, app.run_outcomes, app._save_run,
         app._purge_clip, app.mean_volume_db, app.probe_sample_rate) = saved_fns
    checks.append(("do_analyze stores the provenance block on the state entry",
                   st2["baseline"].get("provenance") == app.run_provenance()))

    print("── provenance + QC notes ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
