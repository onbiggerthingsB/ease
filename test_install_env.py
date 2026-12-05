"""Launcher-environment test: the app reads its locations and version from the EASE manager
(run in .venv; no models, no network, no media).

The manager's `start` launches app.py with four environment variables:
  EASE_DATA_DIR        the laptop's shared results folder  → runs/ and exports/ go under it
  EASE_TEMP_DIR        this profile's own temp folder      → the Gradio upload dir, the OS-temp
                                                              staging dir and _webapp_tmp go under it
  EASE_VERSION         the installed version               → shown in the page header
  EASE_INSTALL_REPORT  data/install_reports/current.json   → the closed "About this install"
                                                              panel: version, pipeline epoch,
                                                              install fingerprint
Checks:
  • with the four variables (paths with a space and non-ASCII letters, folders not created yet):
    app.RUNS_DIR / EXPORTS_DIR / TMP_DIR / GRADIO_TMP / STAGE_TMP sit under them, GRADIO_TEMP_DIR
    and the OS temp vars point there, a saved run lands in <data>/runs and a CSV export in
    <data>/exports (nothing in the checkout, no path inside the saved JSON), the header shows the
    version and "About this install" (closed) shows version, epoch and fingerprint — no paths;
    while do_analyze runs (channels stubbed) one analysing-* marker sits in EASE_TEMP_DIR and the
    app counts one analysis running, both gone when the analysis ends;
  • EASE_STOP_WITH_MANAGER (stdin is the manager's pipe): when the pipe ends the app waits for an
    analysis that is running, then exits — never while one runs, never before the pipe ends, and
    an unreadable stdin never stops it; a launched `python app.py` (port 7881-7899) exits by
    itself, exit code 0, once its stdin is closed;
  • without them: every path equals today's project-local default, the header says "dev" and
    About says "not installed via the manager";
  • blank values count as unset; the About / header helpers handle a missing, unreadable or
    other-version report and escape what they show;
  • verify_install accepts weights/ and weights_mp/ that are directory links (a symlink here, a
    `mklink /J` junction on Windows) to the shared models folder, still rejects a symlinked FILE,
    and names the broken link when the linked folder is gone.
  • verify_install's Windows-only check that the face frames' folder (app.face_frame_dir()) is
    ASCII-only — OpenCV's file I/O there takes narrow (ANSI) paths — fails with a plain detail
    and no path; it is not run on other systems.
  • golden_check.py run through a cp1252 pipe (how the manager's gate would run it on Windows
    without PYTHONIOENCODING) prints a line with characters outside cp1252 instead of crashing
    on it. (verify_install.py's own cp1252 check is in test_install_hardening.py.)
  • Download CSV through Gradio itself, the way the manager runs the app: `python app.py` with
    the launcher variables, EASE_DATA_DIR outside the working directory and outside the system
    temp folder (the app pins that under EASE_TEMP_DIR). The button's file must be served — Gradio
    refuses a file outside its upload folder, the working directory, the system temp folder and
    launch(allowed_paths=…) — with the CSV kept in <data>/exports. Calling export_csv() directly
    can't show this: the check only runs inside a launched app.

The app is imported in subprocesses so each sees exactly one environment. Only throw-away temp
folders are written; the checkout's runs/, _exports/ and temp dirs (used by a running app) are
never touched.
Run:  .venv/bin/python test_install_env.py     (exit 0 = PASS, 1 = FAIL)
"""
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ui_shell as UI
import verify_install as V

HERE = Path(__file__).resolve().parent
ENV_VARS = ("EASE_DATA_DIR", "EASE_TEMP_DIR", "EASE_VERSION", "EASE_INSTALL_REPORT")
VERSION = "2026.10.28.1"
FINGERPRINT = "3F9A21C0"
PID = "ENV-TEST"
MARK = "@@RESULT@@"

# Imports app with whatever environment it was started with and reports what app.py made of it.
# argv[1] == "save": also saves one run and writes one CSV export (only ever with EASE_DATA_DIR).
CHILD = r'''
import json, os, sys
import gradio as gr
import app
out = {k: str(getattr(app, k)) for k in ("RUNS_DIR", "EXPORTS_DIR", "TMP_DIR", "GRADIO_TMP", "STAGE_TMP")}
out["env"] = {k: os.environ.get(k) for k in ("GRADIO_TEMP_DIR", "TMPDIR", "TEMP", "TMP")}
out["exists"] = {k: getattr(app, k).is_dir() for k in ("TMP_DIR", "STAGE_TMP")}
out["epoch"] = app.PIPELINE_EPOCH
demo = app.build_ui()
by_id = {b.elem_id: b for b in demo.blocks.values() if getattr(b, "elem_id", None)}
about, body = by_id.get("ease-about"), by_id.get("ease-about-body")
out["header"] = getattr(by_id.get("ease-header"), "value", None)
out["about_closed"] = isinstance(about, gr.Accordion) and about.open is False
out["about_label"] = getattr(about, "label", None)
out["about_body"] = getattr(body, "value", None)
if sys.argv[1] == "save":
    # Never write into the checkout: save only when BOTH output dirs really are under
    # EASE_DATA_DIR (an app that ignored the variable would otherwise write to runs/ here).
    from pathlib import Path
    data = Path(os.environ.get("EASE_DATA_DIR") or "\0")
    safe = all(Path(getattr(app, k)).is_relative_to(data) for k in ("RUNS_DIR", "EXPORTS_DIR"))
    out["saved"] = out["exported"] = None
if sys.argv[1] == "save" and safe:
    entry = {"participant": "ENV-TEST", "time": "2026-10-28T10:00:00",
             "face": {"tension_au": 0.1, "AU01": 0.1, "AU04": 0.1, "AU09": 0.1, "n_frames": 20},
             "voice_stress": {"F0_mean_semitone": 20.0, "duration_s": 60.0},
             "face_status": "ok", "voice_status": "ok", "silent_speech_flag": False,
             "provenance": {"pipeline_epoch": app.PIPELINE_EPOCH, "git_commit": "abc1234"}}
    out["saved"] = str(app._save_run("ENV-TEST", "pre", entry))
    out["exported"] = str(app.export_csv({"baseline": entry}))
    # an analysis (channels stubbed) marks itself in EASE_TEMP_DIR while it runs
    temp = Path(os.environ["EASE_TEMP_DIR"])
    seen = []
    counted = []
    def stub_face(path):
        seen.append(sorted(p.name for p in temp.glob(app.ANALYSING_PREFIX + "*")))
        counted.append(app._analyses_running)
        return None
    app.analyze_face_video = stub_face
    app.extract_audio_16k = lambda path: None
    app.run_outcomes = lambda wav: {"available": True, "voice": None}
    app.do_analyze("SILENT_STUB.mp4", None, "ENV-TEST", "post", {})
    out["analysing_during"] = seen
    out["analysing_after"] = sorted(p.name for p in temp.glob(app.ANALYSING_PREFIX + "*"))
    out["counted_during"], out["counted_after"] = counted, app._analyses_running
print("@@RESULT@@" + json.dumps(out))
'''


def _child(env: dict, mode: str) -> dict:
    r = subprocess.run([sys.executable, "-c", CHILD, mode], cwd=str(HERE), env=env,
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    for line in reversed(r.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    tail = "\n".join((r.stderr or r.stdout or "").strip().splitlines()[-8:])
    raise RuntimeError(f"child exited {r.returncode} without a result:\n{tail}")


def _clean_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ENV_VARS and k != "GRADIO_TEMP_DIR"}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _under(path: str, root: Path) -> bool:
    try:
        return Path(path).resolve().is_relative_to(root.resolve())
    except (TypeError, ValueError, OSError):
        return False


def _dir_link(link: Path, target: Path, kind: str) -> bool:
    """Make `link` a directory link to `target`: kind "symlink" or "junction" (Windows only,
    `mklink /J`, as the manager does — no admin needed). False when this machine can't."""
    try:
        if kind == "junction":
            if os.name != "nt":
                return False
            r = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                               capture_output=True, text=True, timeout=30)
            return r.returncode == 0 and link.is_dir()
        os.symlink(target, link, target_is_directory=True)
        return link.is_dir()
    except OSError:
        return False


def _remove_link(link: Path) -> None:
    if os.name == "nt":
        os.rmdir(link)       # removes a junction / directory symlink, never its target's files
    else:
        link.unlink()


def _failed(results):
    return [(n, d) for n, ok, d in results if not ok]


def _env_checks(checks):
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "José Ramírez" / "EASE root"            # space + non-ASCII (Review Focus 4)
        data, temp = root / "data", root / "Local" / "EASE" / "tmp"   # neither exists yet
        reports = data / "install_reports"
        reports.mkdir(parents=True)
        report = reports / "current.json"
        report.write_text(json.dumps({"version": VERSION, "kind": "first-install",
                                      "fingerprint": FINGERPRINT, "gate": {"ok": True},
                                      "platform": "Windows-AMD64", "python": "3.11.9",
                                      "ffmpeg": "ffmpeg version 7.1"}), encoding="utf-8")
        env = _clean_env()
        env.update(EASE_DATA_DIR=str(data), EASE_TEMP_DIR=str(temp), EASE_VERSION=VERSION,
                   EASE_INSTALL_REPORT=str(report))
        before = {p: p.exists() for p in (HERE / "runs" / f"{PID}_pre",
                                          HERE / "_exports" / f"ease_{PID}_results.csv")}
        got = _child(env, "save")

        checks.append(("RUNS_DIR == <EASE_DATA_DIR>/runs", Path(got["RUNS_DIR"]) == data / "runs"))
        checks.append(("EXPORTS_DIR == <EASE_DATA_DIR>/exports", Path(got["EXPORTS_DIR"]) == data / "exports"))
        for k in ("TMP_DIR", "GRADIO_TMP", "STAGE_TMP"):
            checks.append((f"{k} is under EASE_TEMP_DIR", _under(got[k], temp)))
        checks.append(("TMP_DIR / STAGE_TMP created, with their missing parent folders",
                       all(got["exists"].values())))
        checks.append(("GRADIO_TEMP_DIR (gradio's upload dir) == GRADIO_TMP under EASE_TEMP_DIR",
                       got["env"]["GRADIO_TEMP_DIR"] == got["GRADIO_TMP"]))
        checks.append(("OS temp vars (TMPDIR / TEMP / TMP) == STAGE_TMP under EASE_TEMP_DIR",
                       all(got["env"][k] == got["STAGE_TMP"] for k in ("TMPDIR", "TEMP", "TMP"))))

        saved = Path(got["saved"]) if got["saved"] else None
        checks.append(("a saved run lands in <data>/runs/<participant>_pre/",
                       saved is not None and saved.is_file()
                       and saved.parent == data / "runs" / f"{PID}_pre"))
        text = saved.read_text(encoding="utf-8") if saved is not None and saved.is_file() else ""
        checks.append(("…and the saved JSON holds no path (no data / temp folder, no user name)",
                       bool(text) and "José" not in text and str(Path(td)) not in text
                       and "EASE root" not in text))
        exported = Path(got["exported"]) if got["exported"] else None
        checks.append(("a CSV export lands in <data>/exports/",
                       exported is not None and exported.is_file() and exported.parent == data / "exports"))
        checks.append(("nothing written to the checkout's runs/ or _exports/",
                       all(p.exists() == was for p, was in before.items())))
        during, after = got.get("analysing_during") or [], got.get("analysing_after")
        checks.append(("while an analysis runs, EASE_TEMP_DIR holds one analysing-* marker (the manager waits "
                       "for it before stopping the app); gone afterwards",
                       len(during) == 1 and len(during[0]) == 1 and during[0][0].startswith("analysing-")
                       and after == []))
        checks.append(("…and the app counts it as running (EASE_STOP_WITH_MANAGER waits for it); 0 afterwards",
                       got.get("counted_during") == [1] and got.get("counted_after") == 0))

        header = got["header"] or ""
        checks.append(("header shows EASE_VERSION", VERSION in header and "ease-version" in header))
        checks.append(('"About this install" is a closed accordion',
                       got["about_closed"] and got["about_label"] == UI.ABOUT_TITLE))
        body = got["about_body"] or ""
        checks.append(("About shows the version, the pipeline epoch and the install fingerprint",
                       VERSION in body and got["epoch"] in body and FINGERPRINT in body))
        checks.append(("About shows no path (report location, data folder, user name)",
                       "José" not in body and "install_reports" not in body and str(Path(td)) not in body))

    got = _child(_clean_env(), "inspect")
    defaults = {"RUNS_DIR": HERE / "runs", "EXPORTS_DIR": HERE / "_exports",
                "TMP_DIR": HERE / "_webapp_tmp", "GRADIO_TMP": HERE / "_gradio_tmp",
                "STAGE_TMP": HERE / "_stage_tmp"}
    for k, want in defaults.items():
        checks.append((f"no launcher env: {k} == today's {want.name}/", Path(got[k]) == want))
    checks.append(("no launcher env: GRADIO_TEMP_DIR + OS temp vars as today",
                   got["env"]["GRADIO_TEMP_DIR"] == str(HERE / "_gradio_tmp")
                   and all(got["env"][k] == str(HERE / "_stage_tmp") for k in ("TMPDIR", "TEMP", "TMP"))))
    checks.append(("no launcher env: header shows 'dev'",
                   f"Version {UI.DEV_VERSION}" in (got["header"] or "")))
    checks.append(("no launcher env: About says 'not installed via the manager'",
                   got["about_closed"] and UI.NOT_MANAGED in (got["about_body"] or "")))


def _free_port() -> int:
    """A free local port the OS picks (never the researcher's 7860)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_port(port: int, proc, timeout_s: float) -> bool:
    """True once something listens on 127.0.0.1:port; False if `proc` exits or time runs out."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.5)
    return False


# _exit_when_manager_gone on a pipe of its own (the "manager"), with one analysis running.
WATCH_CHILD = r'''
import json, os, threading, time
import app
r, w = os.pipe()
exits = []
marker = app._begin_analysis()
t = threading.Thread(target=app._exit_when_manager_gone, args=(r,),
                     kwargs={"exit_fn": exits.append, "poll_s": 0.05}, daemon=True)
t.start()
time.sleep(0.4)
before_eof = list(exits)
os.close(w)                                  # the manager is gone
time.sleep(0.6)
while_analysing = list(exits)
app._end_analysis(marker)                    # the analysis finishes
t.join(10)
after = list(exits)
bad_fd = os.open(os.devnull, os.O_RDONLY)
os.close(bad_fd)                             # an unreadable stdin
unread = []
app._exit_when_manager_gone(bad_fd, exit_fn=unread.append, poll_s=0.05)
print("@@RESULT@@" + json.dumps({"before_eof": before_eof, "while_analysing": while_analysing,
                                 "after": after, "running": app._analyses_running, "unread": unread}))
'''


def _ease_test_port() -> int:
    """A free port in 7881-7899 (never the researcher's 7860)."""
    for port in range(7881, 7900):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
            return port
    raise RuntimeError("no free port in 7881-7899")


def _stop_with_manager_checks(checks):
    """EASE_STOP_WITH_MANAGER: the manager starts the app with stdin a pipe only it holds (and, on
    Windows, outside its console window), so that closing the manager's window neither kills an
    analysis that is running nor leaves the app running on."""
    with tempfile.TemporaryDirectory() as td:
        env = _clean_env()
        env.update(EASE_TEMP_DIR=str(Path(td) / "tmp"), EASE_DATA_DIR=str(Path(td) / "data"))
        got = _child_script(env, WATCH_CHILD)
    checks.append(("stop with the manager: nothing happens while the manager's pipe is open",
                   got.get("before_eof") == []))
    checks.append(("…the pipe ends while an analysis runs → the app waits for it (no exit yet)",
                   got.get("while_analysing") == []))
    checks.append(("…the analysis ends → the app exits, code 0, exactly once", got.get("after") == [0]
                   and got.get("running") == 0))
    checks.append(("…an unreadable stdin never stops the app", got.get("unread") == []))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "José Ramírez"
        port = _ease_test_port()
        env = _clean_env()
        env.update(EASE_DATA_DIR=str(root / "data"), EASE_TEMP_DIR=str(root / "tmp"), EASE_VERSION=VERSION,
                   EASE_PORT=str(port), EASE_STOP_WITH_MANAGER="1")
        log = Path(td) / "app.log"
        with open(log, "wb") as out:
            proc = subprocess.Popen([sys.executable, "app.py"], cwd=str(HERE), env=env, stdin=subprocess.PIPE,
                                    stdout=out, stderr=subprocess.STDOUT)
        code = None
        try:
            ready = _wait_port(port, proc, 180)
            alive = ready and proc.poll() is None
            proc.stdin.close()                       # the manager is gone
            try:
                code = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                code = None
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        if not ready or code != 0:
            tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
            print("  app log tail:\n    " + "\n    ".join(tail))
        checks.append(("python app.py with EASE_STOP_WITH_MANAGER=1 runs while its stdin is open (port 7881-7899)",
                       alive))
        checks.append(("…and exits by itself, code 0, once its stdin (the manager's pipe) is closed", code == 0))


def _child_script(env: dict, script: str) -> dict:
    r = subprocess.run([sys.executable, "-c", script], cwd=str(HERE), env=env,
                       capture_output=True, text=True, encoding="utf-8", timeout=300)
    for line in reversed(r.stdout.splitlines()):
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    tail = "\n".join((r.stderr or r.stdout or "").strip().splitlines()[-8:])
    raise RuntimeError(f"child exited {r.returncode} without a result:\n{tail}")


def _download_checks(checks):
    """Download CSV through a launched app (see the module docstring). The app runs as the
    manager starts it — `python app.py`, launcher variables, EASE_VERSION set so it opens no
    browser tab — on a free port, and is stopped afterwards."""
    from gradio_client import Client
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "José Ramírez"
        data, temp, dl = root / "EASE data", root / "Local" / "EASE" / "tmp", Path(td) / "downloads"
        port = _free_port()
        env = _clean_env()
        env.update(EASE_DATA_DIR=str(data), EASE_TEMP_DIR=str(temp), EASE_VERSION=VERSION, EASE_PORT=str(port))
        log = Path(td) / "app.log"
        got, err = None, ""
        with open(log, "wb") as out:
            proc = subprocess.Popen([sys.executable, "app.py"], cwd=str(HERE), env=env,
                                    stdout=out, stderr=subprocess.STDOUT)
        try:
            ready = _wait_port(port, proc, 180)
            if ready:
                try:
                    client = Client(f"http://127.0.0.1:{port}/", verbose=False, download_files=str(dl))
                    got = client.predict(api_name="/export_csv")
                except Exception as e:  # noqa: BLE001
                    err = f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        exported = data / "exports" / "ease_participant_results.csv"
        text = Path(got).read_text(encoding="utf-8") if got and Path(got).is_file() else ""
        if not ready or err:
            tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-6:]
            print("  app log tail:\n    " + "\n    ".join(tail) + (f"\n  client: {err}" if err else ""))
        checks.append(("python app.py with the launcher variables comes up on EASE_PORT", ready))
        checks.append(("Download CSV through Gradio: the file is served (no InvalidPathError)",
                       ready and not err and bool(text)))
        checks.append(("…it is the CSV export_csv wrote to <data>/exports (header row, numbers only)",
                       exported.is_file() and text.startswith("participant,timepoint,")
                       and text == exported.read_text(encoding="utf-8")))


def _helper_checks(checks):
    import app  # this process has no launcher env (run_smoke_test.sh / a dev shell)
    blank = {"EASE_DATA_DIR": "", "EASE_TEMP_DIR": "   "}
    checks.append(("blank EASE_DATA_DIR / EASE_TEMP_DIR count as unset",
                   app._env_path("EASE_DATA_DIR", blank) is None
                   and app._env_path("EASE_TEMP_DIR", blank) is None
                   and app._env_path("EASE_DATA_DIR", {}) is None))
    rel = app._env_path("EASE_DATA_DIR", {"EASE_DATA_DIR": "some data"})
    checks.append(("a relative value becomes an absolute path", rel is not None and rel.is_absolute()))
    checks.append(("app_version: EASE_VERSION, blank / unset → 'dev'",
                   UI.app_version({"EASE_VERSION": f" {VERSION} "}) == VERSION
                   and UI.app_version({"EASE_VERSION": "  "}) == UI.DEV_VERSION
                   and UI.app_version({}) == UI.DEV_VERSION))
    checks.append(("header_html escapes the version",
                   "<b>" not in UI.header_html("<b>x</b>") and "&lt;b&gt;" in UI.header_html("<b>x</b>")))

    with tempfile.TemporaryDirectory() as td:
        rep = Path(td) / "current.json"
        a = UI.about_html(VERSION, "2026-10", rep)
        checks.append(("About: EASE_INSTALL_REPORT set but no file → not installed via the manager",
                       UI.NOT_MANAGED in a and VERSION in a and "2026-10" in a))
        checks.append(("About: no EASE_INSTALL_REPORT → not installed via the manager",
                       UI.NOT_MANAGED in UI.about_html(UI.DEV_VERSION, "2026-10", None)))
        rep.write_text("{not json", encoding="utf-8")
        a = UI.about_html(VERSION, "2026-10", rep)
        checks.append(("About: unreadable report → says so (no traceback, no path)",
                       UI.REPORT_UNREADABLE in a and FINGERPRINT not in a and td not in a))
        rep.write_text(json.dumps({"version": VERSION, "fingerprint": "<script>x</script>"}), encoding="utf-8")
        checks.append(("About: a fingerprint that is not hex is not shown",
                       "<script>" not in UI.about_html(VERSION, "2026-10", rep)))
        rep.write_text(json.dumps({"version": "2026.10.27.1", "fingerprint": FINGERPRINT}), encoding="utf-8")
        a = UI.about_html(VERSION, "2026-10", rep)
        checks.append(("About: a report from another version says which version it was recorded for",
                       FINGERPRINT in a and "2026.10.27.1" in a))
        rep.write_text(json.dumps({"version": VERSION, "fingerprint": FINGERPRINT}), encoding="utf-8")
        a = UI.about_html(VERSION, "2026-10", rep)
        checks.append(("About: the report of this version → its fingerprint, no extra note",
                       FINGERPRINT in a and "recorded for" not in a))
        rep.write_text(json.dumps({"version": VERSION, "fingerprint": FINGERPRINT.lower()}), encoding="utf-8")
        checks.append(("About: a lower-case hex fingerprint is shown upper-case",
                       FINGERPRINT in UI.about_html(VERSION, "2026-10", rep)))
        checks.append(("About escapes the version", "<i>" not in UI.about_html("<i>v</i>", "2026-10", None)))
    uni = Path("C:/Users/José Ramírez/AppData/Local/EASE/tmp/_webapp_tmp")
    bad = V.face_frame_check(uni, windows=True)
    checks.append(("verify_install (Windows): a frame folder with non-ASCII letters → FAIL, no path in the detail",
                   bad is not None and bad[1] is False and "José" not in bad[2] and "ASCII" in bad[2]))
    good = V.face_frame_check(Path("C:/ProgramData/EASE/versions/2026.10.28.1/_webapp_tmp"), windows=True)
    checks.append(("verify_install (Windows): an ASCII-only frame folder → PASS", good is not None and good[1] is True))
    checks.append(("verify_install: the frame-folder check is not run off Windows",
                   V.face_frame_check(uni, windows=False) is None))
    managed, dev = V.face_frame_check(uni, windows=True, managed=True), V.face_frame_check(uni, windows=True,
                                                                                          managed=False)
    checks.append(("verify_install (Windows, under the manager): the fix it names is the shared install, not "
                   "EASE_TEMP_DIR (the manager sets that); a development checkout still gets the EASE_TEMP_DIR hint",
                   "EASE_TEMP_DIR" not in managed[2] and "C:\\ProgramData" in managed[2]
                   and "EASE_TEMP_DIR" in dev[2]))
    main_src = Path(V.__file__).read_text(encoding="utf-8").split("def main()")[-1]
    checks.append(("verify_install.main() checks app.face_frame_dir() (the folder the app really uses)",
                   "face_frame_check(app.face_frame_dir())" in main_src))
    copy = " ".join(str(v) for k, v in vars(UI).items() if k.isupper() and isinstance(v, str)).lower()
    checks.append(("header / About copy names no venv or runs/ folder",
                   ".venv" not in copy and "runs/" not in copy))


def _fake_models(root: Path) -> tuple[Path, Path, Path]:
    """shared/models/openface (the 5 weight files) + shared/models/mediapipe (the landmarker),
    and a manifest listing them as weights/<f> and weights_mp/<f> — the installed layout."""
    of, mp = root / "shared" / "models" / "openface", root / "shared" / "models" / "mediapipe"
    of.mkdir(parents=True)
    mp.mkdir(parents=True)
    lines = []
    for i, name in enumerate(V.EXPECTED_WEIGHTS):
        data = f"fake weight {i} {name}".encode("utf-8") * 500
        (of / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  weights/{name}")
    data = b"fake landmarker" * 500
    (mp / "face_landmarker.task").write_bytes(data)
    lines.append(f"{hashlib.sha256(data).hexdigest()}  weights_mp/face_landmarker.task")
    man = root / "weights.sha256"
    man.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return of, mp, man


def _link_checks(checks):
    kinds = ("junction", "symlink") if os.name == "nt" else ("symlink",)
    tried = 0
    for kind in kinds:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "EASE root"
            of, mp, man = _fake_models(root)
            ver = root / "versions" / "2026.10.28.1"
            ver.mkdir(parents=True)
            w, wmp = ver / "weights", ver / "weights_mp"
            if not (_dir_link(w, of, kind) and _dir_link(wmp, mp, kind)):
                print(f"  (directory {kind}s not permitted here — skipped the {kind} case)")
                continue
            tried += 1
            checks.append((f"{kind}: is_dir_link sees weights/ + weights_mp/ as links, a real folder not",
                           V.is_dir_link(w) and V.is_dir_link(wmp) and not V.is_dir_link(of)
                           and not V.is_dir_link(root / "missing")))
            res = V.weight_checks(w, man)
            res_mp = V.weight_checks(wmp, man, "weights_mp", V.EXPECTED_MP_WEIGHTS, report_problems=False)
            checks.append((f"{kind}: linked weights/ → all 5 PASS", len(res) == 5 and not _failed(res)))
            checks.append((f"{kind}: linked weights_mp/ → the landmarker PASSes",
                           len(res_mp) == 1 and not _failed(res_mp)))

            victim = of / V.EXPECTED_WEIGHTS[3]
            data = victim.read_bytes()
            victim.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
            bad = _failed(V.weight_checks(w, man))
            checks.append((f"{kind}: a changed file behind the link still FAILs 'MISMATCH'",
                           len(bad) == 1 and "MISMATCH" in bad[0][1]))
            victim.write_bytes(data)

            try:
                (of / V.EXPECTED_WEIGHTS[0]).unlink()
                (of / V.EXPECTED_WEIGHTS[0]).symlink_to(of / V.EXPECTED_WEIGHTS[1])
                bad = _failed(V.weight_checks(w, man))
                checks.append((f"{kind}: a symlinked FILE inside the linked folder still FAILs",
                               any(V.EXPECTED_WEIGHTS[0] in n and "symlink" in d for n, d in bad)))
            except OSError:
                print("  (file symlinks not permitted here — skipped that case)")

            of.rename(of.with_name("openface-moved"))           # the link's target is gone
            bad = _failed(V.weight_checks(w, man))
            checks.append((f"{kind}: weights/ linked to a folder that is gone → every file FAILs, "
                           "naming the broken link",
                           len(bad) == 5 and all("link" in d and "MISSING" in d for _, d in bad)))
            _remove_link(w)
            _remove_link(wmp)
    checks.append(("at least one kind of directory link was exercised", tried >= 1))

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        of, _mp, man = _fake_models(root)
        (of / V.EXPECTED_WEIGHTS[2]).unlink()
        bad = _failed(V.weight_checks(of, man))
        checks.append(("a real (unlinked) weights/ missing a file → the usual 'MISSING — re-copy' FAIL",
                       len(bad) == 1 and "re-copy" in bad[0][1] and "link" not in bad[0][1]))


def _golden_encoding_checks(checks):
    """golden_check.py through a cp1252 pipe — how Windows Python encodes a piped stdout when the
    caller sets no PYTHONIOENCODING. Its ✓ / ✗ / ── / → / ✅ are not in cp1252; a clip path with
    letters outside cp1252 makes it print one at once (the "clip not found" line), so no media or
    measurement is needed. The path is never created."""
    env = _clean_env()
    env["PYTHONIOENCODING"] = "cp1252"
    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "Ελένη ─ 測試" / "clip.mp4"   # Greek, a box-drawing line, CJK
        r = subprocess.run([sys.executable, str(HERE / "golden_check.py"), "--clip", str(missing)],
                           cwd=str(HERE), env=env, capture_output=True, timeout=300)
    out = r.stdout.decode("cp1252", errors="replace")
    err = r.stderr.decode("cp1252", errors="replace")
    print(f"  golden_check under a cp1252 pipe: exit {r.returncode} · "
          f"{next((ln for ln in out.splitlines() if 'clip not found' in ln), '(no clip line)')[:60]}…")
    checks.append(("golden_check with a cp1252 pipe: printing a non-cp1252 path raises nothing",
                   "UnicodeEncodeError" not in err and "Traceback" not in err))
    checks.append(("…prints its 'clip not found' line (the letters cp1252 lacks escaped), exit 1",
                   "clip not found:" in out and "\\u0395" in out and r.returncode == 1))


def main() -> int:
    checks = []
    _env_checks(checks)
    _download_checks(checks)
    _stop_with_manager_checks(checks)
    _helper_checks(checks)
    _link_checks(checks)
    _golden_encoding_checks(checks)

    print("── launcher environment + linked weights ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
