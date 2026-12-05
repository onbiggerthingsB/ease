#!/usr/bin/env python3
"""Raw-media leftovers on FAILURE paths (runs in .venv; no models, no network, no real temp dirs).

  • run_face_bridge hands the bridge an OS temp dir that app.py owns (TMP_DIR/face_run_*) and
    deletes it after the run — also when the bridge is KILLED on timeout and so can't clean up
    its per-frame jpgs (a full frame of the participant's face) itself. A fake bridge stands in
    for OpenFace.
  • sweep_gradio_temp(at_launch=True) removes what has no media extension: everything in
    STAGE_TMP, the extension-less top-level tmpXXXX file an aborted upload leaves in the Gradio
    temp root (gradio 6.30 stages uploads there), *.jpg under the Gradio temp dir, and orphaned
    face_run_* dirs. The mid-session sweep (Reset session) still removes media only, so an
    upload in flight is never pulled out from under gradio. Unrelated files are kept.
  • face_frame_dir() — where the bridge's frame jpgs go. On Windows OpenCV's file I/O takes
    narrow (ANSI) paths, so a TMP_DIR under a profile such as C:\\Users\\José Ramírez falls back to
    the first ASCII-only folder: TMP_DIR's 8.3 short form (still the profile's own folder), then
    the app folder's _webapp_tmp (every account can read it), else TMP_DIR (the bridge then
    reports a backend error). Windows is passed in, so every case
    runs here; on this machine it is TMP_DIR. run_face_bridge really uses it, and the launch sweep
    clears orphaned face_run_* there — only those older than the bridge timeout, since that folder
    can be shared by every Windows profile.

Every directory here is a throwaway temp dir patched into app — the running app's _gradio_tmp /
_stage_tmp / _webapp_tmp are never touched.

Run:  .venv/bin/python test_temp_cleanup.py     (exit 0 = PASS, 1 = FAIL)
"""
import inspect
import os
import sys
import tempfile
import time
from pathlib import Path

import app

HERE = Path(__file__).resolve().parent

# Stand-in for face_bridge.py: logs the OS temp dir it was given, writes a "frame" there the
# way the real bridge does (tempfile.TemporaryDirectory → f.jpg), then either hangs (killed on
# timeout, so its own cleanup never runs) or exits normally reporting no face.
FAKE_BRIDGE = r'''
import json, os, sys, tempfile, time
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
td = tempfile.mkdtemp()
Path(td, "f.jpg").write_bytes(b"\xff\xd8 not a real frame")
with open(os.environ["EASE_FAKE_BRIDGE_LOG"], "a", encoding="utf-8") as log:
    log.write(tempfile.gettempdir() + "\n")
if "hang" in args["--video"]:
    time.sleep(60)
Path(args["--out"]).write_text(json.dumps({"face": None}), encoding="utf-8")
'''


def _touch(p: Path) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def bridge_checks(root: Path) -> list:
    checks = []
    names = ("TMP_DIR", "FACE_PY", "FACE_BRIDGE", "FACE_AVAILABLE", "FACE_BRIDGE_TIMEOUT_S")
    saved = {k: getattr(app, k) for k in names}
    log = root / "bridge_log.txt"
    saved_env = os.environ.get("EASE_FAKE_BRIDGE_LOG")
    try:
        fake = root / "fake_bridge.py"
        fake.write_text(FAKE_BRIDGE, encoding="utf-8")
        app.TMP_DIR = root / "webapp"
        app.TMP_DIR.mkdir()
        app.FACE_PY, app.FACE_BRIDGE, app.FACE_AVAILABLE = Path(sys.executable), fake, True
        app.FACE_BRIDGE_TIMEOUT_S = 3
        os.environ["EASE_FAKE_BRIDGE_LOG"] = str(log)

        r = app.run_face_bridge("hang.mp4")
        given = Path(log.read_text(encoding="utf-8").splitlines()[-1])
        checks.append(("timed-out bridge → backend-error sentinel (not None / no face)",
                       isinstance(r, dict) and "Timeout" in str(r.get("_backend_error"))))
        checks.append(("bridge's OS temp dir is app-owned: TMP_DIR/face_run_*",
                       given.parent.resolve() == app.TMP_DIR.resolve()
                       and given.name.startswith(app.FACE_RUN_TMP_PREFIX)))
        checks.append(("…and is deleted after the KILLED run (no frame jpg left)", not given.exists()))
        checks.append(("…nothing left in TMP_DIR (no result json, no frames)", list(app.TMP_DIR.iterdir()) == []))

        r = app.run_face_bridge("ok.mp4")
        given = Path(log.read_text(encoding="utf-8").splitlines()[-1])
        checks.append(("normal run, no face → None", r is None))
        checks.append(("normal run → its temp dir is deleted too",
                       given.name.startswith(app.FACE_RUN_TMP_PREFIX) and not given.exists()
                       and list(app.TMP_DIR.iterdir()) == []))
    finally:
        for k, v in saved.items():
            setattr(app, k, v)
        if saved_env is None:
            os.environ.pop("EASE_FAKE_BRIDGE_LOG", None)
        else:
            os.environ["EASE_FAKE_BRIDGE_LOG"] = saved_env
    return checks


def sweep_checks(root: Path) -> list:
    checks = []
    saved = {"TMP_DIR": app.TMP_DIR, "STAGE_TMP": app.STAGE_TMP}
    saved_env = os.environ.get("GRADIO_TEMP_DIR")
    try:
        gtmp, stage, webapp = root / "gtmp", root / "stage", root / "webapp2"
        for d in (gtmp, stage, webapp):
            d.mkdir()
        os.environ["GRADIO_TEMP_DIR"] = str(gtmp)
        app.TMP_DIR, app.STAGE_TMP = webapp, stage

        clip = _touch(gtmp / "a1b2c3" / "recording.webm")         # finished upload (media)
        wav = _touch(webapp / "clip_audio_1_abcd.wav")             # extracted voice WAV (media)
        partial = _touch(gtmp / "tmpw876mupn")                     # aborted upload: extension-less
        cached = _touch(gtmp / "d4e5f6" / "frame.jpg")             # an image under the Gradio temp dir
        frame = _touch(stage / "tmp17pnihfw" / "f.jpg")            # bridge frame (pre-fix location)
        staged = _touch(stage / "tmpq2x9z0ab")                     # anything else in OS temp
        orphan = _touch(webapp / f"{app.FACE_RUN_TMP_PREFIX}1_ab" / "tmpzz" / "f.jpg")
        keep = [_touch(gtmp / "g7h8i9" / "data.json"), _touch(webapp / "notes.json"),
                _touch(gtmp / "tmpdir_like" / "x.json")]          # not raw media → kept
        leftovers = (partial, cached, frame, staged, orphan)

        app.sweep_gradio_temp()                                   # mid-session (Reset session)
        checks.append(("mid-session sweep removes media (clip + WAV)", not clip.exists() and not wav.exists()))
        checks.append(("mid-session sweep leaves tmpXXXX / jpgs / face_run_* alone (upload may be in flight)",
                       all(p.exists() for p in leftovers)))

        app.sweep_gradio_temp(at_launch=True)                     # launch
        checks.append(("launch sweep removes the extension-less top-level tmpXXXX (aborted upload)",
                       not partial.exists()))
        checks.append(("launch sweep removes *.jpg under the Gradio temp dir", not cached.exists()))
        checks.append(("launch sweep empties STAGE_TMP (tmpXXXX/f.jpg + files)",
                       stage.is_dir() and list(stage.iterdir()) == []))
        checks.append(("launch sweep removes orphaned face_run_* dirs", not orphan.parent.parent.exists()))
        checks.append(("launch sweep keeps non-media files and the temp roots themselves",
                       all(p.exists() for p in keep) and gtmp.is_dir() and webapp.is_dir()))
    finally:
        app.TMP_DIR, app.STAGE_TMP = saved["TMP_DIR"], saved["STAGE_TMP"]
        if saved_env is None:
            os.environ.pop("GRADIO_TEMP_DIR", None)
        else:
            os.environ["GRADIO_TEMP_DIR"] = saved_env

    launch = (HERE / "app.py").read_text(encoding="utf-8").split('if __name__ == "__main__":')[-1]
    reset = inspect.getsource(app.reset_session)
    checks.append(("app launch runs sweep_gradio_temp(at_launch=True); Reset session the media-only sweep",
                   "sweep_gradio_temp(at_launch=True)" in launch
                   and "sweep_gradio_temp()" in reset and "at_launch" not in reset))
    return checks


def frame_dir_checks(root: Path) -> list:
    """face_frame_dir(): the selection on Windows (passed in, so it runs on any OS), its use by
    run_face_bridge, and the age-limited launch sweep of a separate frame folder."""
    checks = []
    uni = Path("C:/Users/José Ramírez/AppData/Local/EASE/tmp/_webapp_tmp")
    asc = Path("C:/Users/jr/AppData/Local/EASE/tmp/_webapp_tmp")
    app_dir, uni_app = Path("C:/ProgramData/EASE/versions/2026.10.28.1"), Path("C:/Users/José Ramírez/EASE/app")
    no_short = lambda p: None  # noqa: E731
    pick = app.face_frame_dir
    checks.append(("frame dir: not Windows → TMP_DIR, even with non-ASCII letters (UTF-8 paths)",
                   pick(uni, app_dir, windows=False, short_path=no_short) == uni))
    checks.append(("frame dir: Windows, ASCII TMP_DIR → TMP_DIR (the usual case, unchanged)",
                   pick(asc, app_dir, windows=True, short_path=no_short) == asc))
    short_ok = lambda p: "C:\\Users\\JOSRAM~1\\TMP"  # noqa: E731
    checks.append(("frame dir: Windows, TMP_DIR under 'José Ramírez' with an 8.3 short form → that short "
                   "form (the profile's own folder), not the app folder every account can read",
                   pick(uni, app_dir, windows=True, short_path=short_ok) == Path("C:\\Users\\JOSRAM~1\\TMP")))
    checks.append(("frame dir: …no ASCII short form (8.3 names off) → the app folder's _webapp_tmp",
                   pick(uni, app_dir, windows=True, short_path=no_short) == app_dir / "_webapp_tmp"
                   and pick(uni, app_dir, windows=True, short_path=lambda p: str(p)) == app_dir / "_webapp_tmp"))
    checks.append(("frame dir: …app folder not ASCII either → TMP_DIR's 8.3 short form",
                   pick(uni, uni_app, windows=True, short_path=short_ok) == Path("C:\\Users\\JOSRAM~1\\TMP")))
    checks.append(("frame dir: …no ASCII short form (8.3 names off) → TMP_DIR (the bridge reports a backend error)",
                   pick(uni, uni_app, windows=True, short_path=lambda p: str(p)) == uni
                   and pick(uni, uni_app, windows=True, short_path=no_short) == uni))
    checks.append(("frame dir: on this machine with the real folders → TMP_DIR",
                   os.name == "nt" or app.face_frame_dir() == app.TMP_DIR))
    checks.append(("8.3 short-path lookup off Windows → None, no exception",
                   os.name == "nt" or app._windows_short_path(root) is None))

    names = ("TMP_DIR", "FACE_PY", "FACE_BRIDGE", "FACE_AVAILABLE", "FACE_BRIDGE_TIMEOUT_S", "face_frame_dir")
    saved = {k: getattr(app, k) for k in names}
    saved_env = {k: os.environ.get(k) for k in ("EASE_FAKE_BRIDGE_LOG", "GRADIO_TEMP_DIR")}
    log = root / "bridge_log.txt"
    try:
        fake = root / "fake_bridge.py"
        fake.write_text(FAKE_BRIDGE, encoding="utf-8")
        app.TMP_DIR, frames = root / "webapp", root / "ascii_frames"
        app.TMP_DIR.mkdir()
        app.face_frame_dir = lambda: frames
        app.FACE_PY, app.FACE_BRIDGE, app.FACE_AVAILABLE = Path(sys.executable), fake, True
        app.FACE_BRIDGE_TIMEOUT_S = 30
        os.environ["EASE_FAKE_BRIDGE_LOG"] = str(log)
        r = app.run_face_bridge("ok.mp4")
        given = Path(log.read_text(encoding="utf-8").splitlines()[-1])
        checks.append(("run_face_bridge: the bridge's temp dir is face_frame_dir()/face_run_*, deleted after",
                       r is None and given.parent.resolve() == frames.resolve()
                       and given.name.startswith(app.FACE_RUN_TMP_PREFIX) and not given.exists()))
        checks.append(("…the result JSON stays in TMP_DIR and is deleted too", list(app.TMP_DIR.iterdir()) == []))

        gtmp, stage = root / "gtmp", root / "stage"
        gtmp.mkdir()
        stage.mkdir()
        os.environ["GRADIO_TEMP_DIR"] = str(gtmp)
        saved_stage, app.STAGE_TMP = app.STAGE_TMP, stage
        try:
            old = _touch(frames / f"{app.FACE_RUN_TMP_PREFIX}1_old" / "tmpaa" / "f.jpg").parent.parent
            fresh = _touch(frames / f"{app.FACE_RUN_TMP_PREFIX}2_new" / "tmpbb" / "f.jpg").parent.parent
            other = _touch(frames / "notes.json")
            age = time.time() - (app.FACE_BRIDGE_TIMEOUT_S + 120)
            os.utime(old, (age, age))
            app.sweep_gradio_temp(at_launch=True)
            checks.append(("launch sweep: an orphaned face_run_* older than the bridge timeout in the "
                           "frame folder is removed", not old.exists()))
            checks.append(("…one younger than that (maybe another profile's run in flight) is kept, "
                           "and so are other files", fresh.exists() and other.exists()))
        finally:
            app.STAGE_TMP = saved_stage
    finally:
        for k, v in saved.items():
            setattr(app, k, v)
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return checks


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        b, s, f = Path(td) / "bridge", Path(td) / "sweep", Path(td) / "frames"
        b.mkdir()
        s.mkdir()
        f.mkdir()
        checks = bridge_checks(b) + sweep_checks(s) + frame_dir_checks(f)

    print("── raw-media leftovers on failure paths (face-bridge temp dir · launch sweep · frame folder) ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and bool(passed)
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
