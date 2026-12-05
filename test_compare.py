"""Tests for the local-vs-Zoom comparison scaffold (run in .venv).
Run:  .venv/bin/python test_compare.py     (exit 0 = PASS, 1 = FAIL)
"""
import sys
import gradio as gr
import app
import compare_capture as C

FACE = {"AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6,
        "duchenne": 0.6, "tension_au": 0.1, "face_score": 0.5,
        "n_frames": 18, "duchenne_std": 0.05}
VOICE = {"F0_mean_semitone": 28.0, "F0_variability": 0.20, "loudness_mean": 0.70,
         "shimmer_dB": 1.0, "HNR_dB": 12.0, "jitter": 0.02, "vocal_arousal_index": -0.2,
         "duration_s": 80.0, "sample_rate_hz": 48000}


def _spy(face=FACE, audio=True, voice=VOICE, err=None):
    app.analyze_face_video = lambda p: face
    app.has_audio_stream = lambda p: audio
    app.extract_audio_16k = lambda p: "/tmp/_cmp.wav"
    app.run_outcomes = lambda wav: {"available": True, "voice": voice, "error": err}
    # extract_audio_16k is mocked to return a path that is never created, so
    # analyze_video's Path(wav).unlink(missing_ok=True) is a harmless no-op.


def main() -> int:
    checks = []

    _spy()
    r = C.analyze_video("local.mp4")
    checks.append(("analyze_video returns video/face/voice/meta",
                   set(r) == {"video", "face", "voice", "voice_error", "meta"}))
    checks.append(("meta face_detected True", r["meta"]["face_detected"] is True))
    checks.append(("meta n_frames lifted", r["meta"]["n_frames"] == 18))
    checks.append(("meta audio_present True", r["meta"]["audio_present"] is True))
    checks.append(("meta sample_rate lifted", r["meta"]["sample_rate_hz"] == 48000))

    # no face detected
    _spy(face=None)
    rnf = C.analyze_video("x.mp4")
    checks.append(("no face → face None + meta False",
                   rnf["face"] is None and rnf["meta"]["face_detected"] is False
                   and rnf["meta"]["n_frames"] == 0))

    # no audio track
    _spy(audio=False)
    rna = C.analyze_video("x.mp4")
    checks.append(("no audio → voice None + meta audio_present False",
                   rna["voice"] is None and rna["meta"]["audio_present"] is False))
    checks.append(("no audio → voice_error explains why", rna["voice_error"] == "no audio track"))

    # empty path
    checks.append(("empty path → all absent",
                   C.analyze_video(None)["meta"]["face_detected"] is False))

    # ── build_comparison ──
    _spy()
    lo = C.analyze_video("local.mp4")
    zo_voice = dict(VOICE); zo_voice["loudness_mean"] = 1.40  # +100% vs 0.70
    _spy(voice=zo_voice)
    zo = C.analyze_video("zoom.mp4")
    md, rows = C.build_comparison(lo, zo)
    checks.append(("table has face + voice rows",
                   len(rows) == len(C.FACE_FIELDS) + len(C.VOICE_FIELDS)))
    checks.append(("loudness %Δ computed (+100%)",
                   any(r[0] == "loudness_mean" and r[4] == "+100.0%" for r in rows)))
    checks.append(("markdown has both sections",
                   "Face (OpenFace AUs)" in md and "Voice (eGeMAPS)" in md))

    # %Δ guard when local value is 0
    z0 = ("face_score", 0.0, 0.5)
    checks.append(("%Δ n/a when local is 0", C._row(*z0)[4] == "n/a"))

    # dramatic failure: Zoom broke face detection
    _spy(face=None)
    zbad = C.analyze_video("zoom_bad.mp4")
    md2, _ = C.build_comparison(lo, zbad)
    checks.append(("headline flags broken face detection", "BROKE face detection" in md2))

    # Zoom dropped audio
    _spy(audio=False)
    zna = C.analyze_video("zoom_noaudio.mp4")
    md3, _ = C.build_comparison(lo, zna)
    checks.append(("headline flags dropped audio", "dropped the audio" in md3))

    # ── guided-run widget ──
    import compare_app as A
    import tempfile, os
    paths = []
    tmpd = tempfile.mkdtemp()
    for i in range(3):
        p = os.path.join(tmpd, f"{i}.jpg")
        with open(p, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0JPEGDATA")  # fake jpeg bytes
        paths.append(p)
    html = A.guided_run_html(paths, silent_s=20, image_s=10)
    checks.append(("widget embeds one data URI per image", html.count("data:image") == 3))
    checks.append(("widget carries the silent + image durations",
                   '"silent":20' in html.replace(" ", "") and '"image":10' in html.replace(" ", "")))
    checks.append(("widget has a start button hook", "ease-cmp-start" in html))
    # gr.HTML doesn't execute <script> tags in its body, so the button must drive via an
    # inline onclick → a global defined in <head>, with config in a JSON data island.
    checks.append(("button uses inline onclick → global driver (not a dead <script>)",
                   "window.__easeGuided" in html and 'id="ease-cmp-cfg"' in html))
    checks.append(("guided-run driver defined in <head> (which executes)",
                   "window.__easeGuided=function" in A._FORCE_LIGHT_HEAD))
    # per-image read-aloud script shown under each image
    checks.append(("6 read-aloud scripts defined", len(A.READ_SCRIPTS) == 6))
    real_html = A.guided_run_html(app.load_oasis_images())
    checks.append(("script text embedded in cfg + script element present",
                   "mountain lake" in real_html and 'id="ease-cmp-script"' in real_html))
    checks.append(("driver wires the per-image script", "c.scripts" in A._FORCE_LIGHT_HEAD))
    # image-description-only mode (silent_s=0): header drops 'silent', driver skips silent step
    html0 = A.guided_run_html(paths, silent_s=0, image_s=10)
    checks.append(("image-description-only header (no silent rest)",
                   "image descriptions" in html0 and '"silent":0' in html0.replace(" ", "")))
    checks.append(("default guided run is image-description only (SILENT_S=0)", A.SILENT_S == 0))

    # ── compare_app UI + handler ──
    # do_compare runs analyze_video on each path then build_comparison → (markdown, results)
    _spy()
    md_h, res_h = A.do_compare("local.mp4", "zoom.mp4")
    checks.append(("do_compare returns a markdown comparison",
                   "capture-method comparison" in md_h))
    checks.append(("do_compare stashes (local, zoom) results for Save",
                   isinstance(res_h, tuple) and len(res_h) == 2))
    checks.append(("do_compare with no videos → guidance message",
                   "upload or record" in A.do_compare(None, None)[0].lower()))
    demo = A.build_ui()
    checks.append(("build_ui constructs a Blocks", isinstance(demo, gr.Blocks)))
    vids = [b for b in demo.blocks.values() if isinstance(b, gr.Video)]
    checks.append(("two video slots, upload+webcam",
                   len(vids) == 2 and all("upload" in v.get_config()["sources"]
                                          and "webcam" in v.get_config()["sources"] for v in vids)))
    checks.append(("video slots use passthrough (format None)",
                   all(v.get_config().get("format") is None for v in vids)))

    # ── CSV persistence ──
    import csv as _csv
    import os
    import tempfile
    _spy()
    lo = C.analyze_video("local.mp4")
    zv2 = dict(VOICE); zv2["loudness_mean"] = 1.40  # +100% vs local 0.70
    _spy(voice=zv2)
    zo = C.analyze_video("zoom.mp4")
    row = C.comparison_row(lo, zo, note="pair1", timestamp="2026-06-17T12:00:00")
    checks.append(("row carries timestamp + note",
                   row["timestamp"] == "2026-06-17T12:00:00" and row["note"] == "pair1"))
    checks.append(("row has RAW local/zoom/delta/pct for a feature",
                   row["local_loudness_mean"] == 0.70 and row["zoom_loudness_mean"] == 1.40
                   and abs(row["delta_loudness_mean"] - 0.70) < 1e-9
                   and abs(row["pct_loudness_mean"] - 100.0) < 1e-9))
    checks.append(("row has per-side meta columns",
                   row["local_face_detected"] is True and "zoom_n_frames" in row))
    csvp = os.path.join(tempfile.mkdtemp(), "runs.csv")
    n1 = C.append_csv_row(row, csvp)
    n2 = C.append_csv_row(C.comparison_row(lo, zo, note="pair2", timestamp="t2"), csvp)
    checks.append(("append writes header then accumulates rows (1→2)", n1 == 1 and n2 == 2))
    with open(csvp) as f:
        saved = list(_csv.DictReader(f))
    checks.append(("CSV reads back: 2 rows, notes preserved",
                   len(saved) == 2 and saved[0]["note"] == "pair1" and saved[1]["note"] == "pair2"))
    # do_save flow via state
    _spy(voice=zv2)
    _md, results = A.do_compare("local.mp4", "zoom.mp4")
    A.CSV_PATH = C.Path(os.path.join(tempfile.mkdtemp(), "saveruns.csv"))
    msg = A.do_save(results, "viatest")
    checks.append(("do_save persists + confirms", "Saved" in msg and A.CSV_PATH.exists()))
    checks.append(("do_save with no results → guidance", "Analyze" in A.do_save(None, "")))

    # ── video probe: actual captured resolution / fps / codec ──
    import shutil as _sh
    import subprocess as _sp
    _ff = _sh.which("ffmpeg")
    if app.FFPROBE and _ff:
        vp = os.path.join(tempfile.mkdtemp(), "probe.mp4")
        _sp.run([_ff, "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=1",
                 "-pix_fmt", "yuv420p", vp], capture_output=True)
        pv = C.probe_video(vp)
        checks.append(("probe_video reads real resolution", pv["width"] == 320 and pv["height"] == 240))
        checks.append(("probe_video reads fps + codec",
                       pv["fps"] == 15.0 and pv["vcodec"] in ("h264", "mpeg4", "hevc")))
        checks.append(("probe_video reads mp4 stream bitrate", pv["vbitrate_kbps"] is not None))
        # webm (VP8) typically has NO per-stream bitrate → must fall back (format/size÷dur)
        wp = os.path.join(tempfile.mkdtemp(), "probe.webm")
        _sp.run([_ff, "-y", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=15:duration=1",
                 "-c:v", "libvpx", wp], capture_output=True)
        pvw = C.probe_video(wp)
        if pvw["width"] == 320:
            checks.append(("probe_video fills webm bitrate via fallback", pvw["vbitrate_kbps"] is not None))
        else:
            checks.append(("probe_video webm bitrate (skipped — no libvpx encoder)", True))
    else:
        checks.append(("probe_video (skipped — no ffmpeg/ffprobe on PATH)", True))
    checks.append(("probe_video missing file → None (no crash)",
                   C.probe_video("/no/such/file.mp4")["width"] is None))
    _spy()
    rr = C.analyze_video("local.mp4")
    checks.append(("analyze_video meta carries resolution keys",
                   all(k in rr["meta"] for k in ("width", "height", "fps", "vbitrate_kbps", "vcodec"))))
    md_res, _ = C.build_comparison(rr, rr)
    checks.append(("comparison Meta table shows a resolution row", "resolution" in md_res))
    rowq = C.comparison_row(rr, rr)
    checks.append(("CSV row carries local/zoom resolution columns",
                   "local_width" in rowq and "zoom_height" in rowq))

    print("── compare_capture.analyze_video ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
