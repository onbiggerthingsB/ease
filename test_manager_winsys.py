"""Windows integration + summer-copy import checks for the EASE manager (stdlib only, no network).

Runs on macOS with a fake Windows (sys.platform monkeypatched to "win32") and a recording runner,
so every Windows command is checked by its exact argument list instead of being executed:

  • create_shortcut → `powershell -NoProfile -NonInteractive -Command <fixed one-line script>`
    (never -EncodedCommand); the exact OneDrive-redirected, non-ASCII .lnk path and every other
    value reach it as EASE_PS_* environment variables, unchanged (quotes need no escaping).
  • desktop_dir / downloads_dir / search_folders read the shell's known folders (no PowerShell);
    a Desktop Windows will not name → WinSysError, never a guessed %USERPROFILE%\\Desktop.
  • stop_stale_server / port_holder: own EASE server → "stopped"; own EASE that `analysing(pid)`
    says is mid-analysis → never killed, "analysing" (asked with the port owner's PID); access
    denied → "other_account"; another account's EASE → never killed, "other_account"; this account's listener that is not
    EASE's app.py under the EASE root (an older copy) → never killed, "this_account"; nothing → "none".
  • open_app_window: exact Edge app-mode argument list (background mode off); Edge missing → None.
  • vc_runtime_x64: registry (either view) or both DLLs in System32; neither → False.
  • find_summer_copies (also in redirected known folders; OneDrive online-only copies skipped) /
    import_results (files still being written, unparsable JSON, ~$ / .tmp files left out) /
    retire_shortcuts for summer-era hand installs.
  • every generated PowerShell script is one ASCII line with no double quotes and Windows
    PowerShell 5.1 safe (no '&&' / '||' / '??').

Run:  .venv-outcomes/bin/python test_manager_winsys.py     (exit 0 = PASS, 1 = FAIL)
"""

import base64
import contextlib
import dataclasses
import os
import socket
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

PS_PREFIX = ["powershell", "-NoProfile", "-NonInteractive", "-Command"]
PS_KEY = ("powershell", "-NoProfile")
KILL_KEY = ("taskkill", "/PID")
RETIRED = "EASE (old summer version - don't use)"
SCRIPTS: list[str] = []   # every decoded PowerShell script seen, for the PS 5.1 static check


class FakeRunner:
    """Stand-in for Task 2's RecordingRunner: records every call and returns scripted results keyed
    by tuple(args[:2]); unscripted calls succeed with empty output; a scripted exception is raised.
    winsys/summer only rely on the Runner protocol `run(args, *, env, cwd, timeout)`."""

    def __init__(self, results=None):
        self.results = dict(results or {})
        self.calls: list[list[str]] = []
        self.envs: list[dict] = []

    def run(self, args, *, env=None, cwd=None, timeout=None):
        args = list(args)
        self.calls.append(args)
        self.envs.append(dict(env or {}))
        if args[:4] == PS_PREFIX and len(args) == 5:
            SCRIPTS.append(args[4])
        r = self.results.get(tuple(args[:2]))
        if isinstance(r, BaseException):
            raise r
        if r is None:
            return subprocess.CompletedProcess(args, 0, "", "")
        return subprocess.CompletedProcess(args, r.returncode, r.stdout, r.stderr)


def _res(stdout="", stderr="", rc=0):
    return subprocess.CompletedProcess([], rc, stdout, stderr)


def _b64(s: str) -> str:
    return base64.b64encode(s.encode("utf-8")).decode("ascii")


def _decode_ps(call) -> str:
    """The -Command script of a recorded PowerShell call (plain text on the command line)."""
    return call[4]


@contextlib.contextmanager
def fake_platform(name: str):
    old = sys.platform
    sys.platform = name
    try:
        yield
    finally:
        sys.platform = old


@contextlib.contextmanager
def patched_env(values: dict):
    """Set (str) or remove (None) environment variables for the duration of the block."""
    old = {k: os.environ.get(k) for k in values}
    try:
        for k, v in values.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


@contextlib.contextmanager
def listener():
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    s.listen(64)   # never accept()s, so leave room for every port_in_use probe in a check
    try:
        yield s.getsockname()[1]
    finally:
        s.close()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _win(p: Path) -> str:
    """A temp path rendered the way Windows would print it (backslashes)."""
    return str(p).replace("/", "\\")


def _fake_copy(folder: Path, *, runs=False, exports=False, face=True) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "app.py").write_text("# summer app\n", encoding="utf-8")
    if face:
        (folder / "face_bridge.py").write_text("# summer face bridge\n", encoding="utf-8")
    if runs:
        (folder / "runs").mkdir(exist_ok=True)
    if exports:
        (folder / "_exports").mkdir(exist_ok=True)
    return folder


def _paths_for(root: Path):
    """Task 2's Paths when it is importable (same field names), else a duck-typed stand-in."""
    try:
        from ease_manager.layout import paths as layout_paths  # noqa: WPS433
        return layout_paths(root)
    except ImportError:
        return SimpleNamespace(runs=root / "data" / "runs", exports=root / "data" / "exports")


def _age(base: Path, seconds: float = 3600) -> None:
    """Make every file under `base` look written `seconds` ago (import_results leaves files changed
    in the last two minutes for next time)."""
    t = __import__("time").time() - seconds
    for f in base.rglob("*"):
        if f.is_file():
            os.utime(f, (t, t))


def _files(base: Path) -> dict:
    return {str(p.relative_to(base)): p.read_bytes() for p in sorted(base.rglob("*")) if p.is_file()}


# ───────────────────────────────── winsys ─────────────────────────────────

def check_create_shortcut(winsys, tmp: Path, checks: list) -> None:
    lnk = Path(r"C:\Users\José Ramírez\OneDrive - MGB\Desktop\Start EASE.lnk")
    target = Path(r"C:\ProgramData\EASE\Start EASE.cmd")
    workdir = Path(r"C:\ProgramData\EASE")
    icon = Path(r"C:\ProgramData\EASE\manager\ease.ico")
    r = FakeRunner()
    with fake_platform("win32"):
        winsys.create_shortcut(lnk, target, "", workdir, r, icon=icon)
    call = r.calls[0] if r.calls else []
    env = r.envs[0] if r.envs else {}
    checks.append(("create_shortcut: one call, exactly powershell -NoProfile -NonInteractive -Command <script>, "
                   "never -EncodedCommand",
                   len(r.calls) == 1 and call[:4] == PS_PREFIX and len(call) == 5
                   and "-EncodedCommand" not in call))
    script = _decode_ps(call) if len(call) == 5 else ""
    checks.append(("create_shortcut: the script is fixed text — no path or user name in it; the exact "
                   "OneDrive/non-ASCII .lnk path arrives as $env:EASE_PS_LNK",
                   "$sh.CreateShortcut($env:EASE_PS_LNK)" in script and env.get("EASE_PS_LNK") == str(lnk)
                   and "José" not in script and "ProgramData" not in script and script.isascii()))
    checks.append(("create_shortcut: script calls WScript.Shell CreateShortcut and saves it",
                   "WScript.Shell" in script and "CreateShortcut" in script and ".Save()" in script))
    checks.append(("create_shortcut: target, working folder and icon are passed as values",
                   env.get("EASE_PS_TARGET") == str(target) and env.get("EASE_PS_WORKDIR") == str(workdir)
                   and env.get("EASE_PS_ICON") == f"{icon},0" and "$env:EASE_PS_ICON" in script))
    checks.append(("create_shortcut: no arguments → the literal '' (an empty environment variable does not "
                   "exist on Windows)", "$s.Arguments = ''" in script and "EASE_PS_ARGS" not in env))

    # quotes need no escaping: ASCII apostrophe, the typographic one, double quotes in arguments
    r2 = FakeRunner()
    lnk2 = Path("C:\\Users\\Seán O'Brien\\Desktop\\Start EASE.lnk")
    target2 = Path("C:\\Users\\Kerun\u2019s files\\EASE\\Start EASE.cmd")
    with fake_platform("win32"):
        winsys.create_shortcut(lnk2, target2, '--flag "quoted value"', workdir, r2)
    s2 = _decode_ps(r2.calls[0]) if r2.calls else ""
    e2 = r2.envs[0] if r2.envs else {}
    checks.append(("create_shortcut: a path with an apostrophe (ASCII or ’) reaches PowerShell unchanged",
                   e2.get("EASE_PS_LNK") == str(lnk2) and e2.get("EASE_PS_TARGET") == str(target2)
                   and "O'Brien" not in s2))
    checks.append(("create_shortcut: arguments with double quotes pass through unchanged",
                   e2.get("EASE_PS_ARGS") == '--flag "quoted value"' and "$s.Arguments = $env:EASE_PS_ARGS" in s2
                   and '"' not in s2))
    checks.append(("create_shortcut: no icon given → IconLocation not set", "IconLocation" not in s2))

    # PowerShell failure → plain error, not a stack trace
    r3 = FakeRunner({PS_KEY: _res(stderr="Exception calling Save: access denied", rc=1)})
    raised = None
    with fake_platform("win32"):
        try:
            winsys.create_shortcut(lnk, target, "", workdir, r3)
        except winsys.WinSysError as e:
            raised = str(e)
    checks.append(("create_shortcut: PowerShell failure → WinSysError with a plain message",
                   bool(raised) and "Traceback" not in raised and "Start EASE" in raised))

    # elsewhere (dev Mac): a .command shell file, no runner call
    desk = tmp / "mac desk"
    r4 = FakeRunner()
    winsys.create_shortcut(desk / "Start EASE.lnk", tmp / "EASE root" / "Start EASE.cmd", "start",
                           tmp / "EASE root", r4)
    cmd = desk / "Start EASE.command"
    body = cmd.read_text(encoding="utf-8") if cmd.exists() else ""
    checks.append(("create_shortcut (non-Windows): writes an executable '<name>.command', no runner call",
                   cmd.exists() and bool(cmd.stat().st_mode & stat.S_IXUSR) and not r4.calls
                   and str(tmp / "EASE root" / "Start EASE.cmd") in body and "start" in body))


def check_desktop_dir(winsys, checks: list) -> None:
    od = Path(r"C:\Users\José Ramírez\OneDrive - MGB\Desktop")
    dl = Path(r"\\fileserver\home$\jramirez\Downloads")
    docs = Path(r"C:\Users\José Ramírez\OneDrive - MGB\Documents")
    asked = []
    known = {winsys.FOLDERID_DESKTOP: od, winsys.FOLDERID_DOWNLOADS: dl, winsys.FOLDERID_DOCUMENTS: docs}
    orig = winsys._known_folder
    winsys._known_folder = lambda fid: (asked.append(fid), known.get(fid))[1]
    try:
        r = FakeRunner()
        with fake_platform("win32"):
            d = winsys.desktop_dir(r)
            got_dl = winsys.downloads_dir()
            roots = winsys.search_folders()
        checks.append(("desktop_dir (Windows): the shell's known Desktop folder (SHGetKnownFolderPath "
                       "{B4BFCC3A-…}), OneDrive-redirected non-ASCII path exactly, no PowerShell",
                       d == od and asked[0] == "B4BFCC3A-DB2C-424C-B029-7FE99A87C641" and not r.calls))
        checks.append(("downloads_dir / search_folders (Windows): the known Downloads ({374DE290-…}) and "
                       "Documents folders, redirected ones included",
                       got_dl == dl and roots == [od, dl, docs]
                       and "374DE290-123F-4565-9164-39C4925E467B" in asked
                       and "FDD39AD0-238F-46AF-ADB4-6C85480369C7" in asked))
        known.clear()
        raised = None
        with fake_platform("win32"):
            try:
                winsys.desktop_dir(r)
            except winsys.WinSysError as e:
                raised = str(e)
            dl_fallback = winsys.downloads_dir()
        checks.append(("desktop_dir (Windows): Windows will not say → WinSysError (plain), never a guessed "
                       "%USERPROFILE%\\Desktop (not the visible desktop under Known Folder Move)",
                       bool(raised) and "desktop" in raised and not r.calls))
        checks.append(("downloads_dir (Windows): lookup failed → ~/Downloads (the update can still use the "
                       "file picker)", dl_fallback == Path.home() / "Downloads"))
    finally:
        winsys._known_folder = orig
    with fake_platform("win32"):
        real = winsys._known_folder(winsys.FOLDERID_DESKTOP)
    checks.append(("_known_folder off Windows (no ctypes.windll) → None, no exception", real is None))
    r2 = FakeRunner()
    checks.append(("desktop_dir (non-Windows): ~/Desktop, no runner call",
                   winsys.desktop_dir(r2) == Path.home() / "Desktop" and not r2.calls))


def check_edge(winsys, tmp: Path, checks: list) -> None:
    pf86 = tmp / "pf86"
    pf = tmp / "pf"
    empty = tmp / "empty"
    for base in (pf86, pf):
        (base / "Microsoft" / "Edge" / "Application").mkdir(parents=True)
        (base / "Microsoft" / "Edge" / "Application" / "msedge.exe").write_bytes(b"MZ")
    empty.mkdir()
    edge86 = pf86 / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    edge64 = pf / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    spawned = []
    orig_spawn = winsys._spawn
    winsys._spawn = lambda args: (spawned.append(list(args)), "POPEN")[1]
    try:
        with patched_env({"ProgramFiles(x86)": str(pf86), "ProgramFiles": str(pf)}):
            checks.append(("find_edge: %ProgramFiles(x86)% Edge first", winsys.find_edge() == edge86))
        with patched_env({"ProgramFiles(x86)": str(empty), "ProgramFiles": str(pf)}):
            checks.append(("find_edge: falls back to %ProgramFiles%", winsys.find_edge() == edge64))
        profile = tmp / "José Ramírez" / "AppData" / "Local" / "EASE" / "edge"
        url = "http://127.0.0.1:7860"
        with fake_platform("win32"), patched_env({"ProgramFiles(x86)": str(pf86), "ProgramFiles": None}):
            res = winsys.open_app_window(url, profile, FakeRunner())
        checks.append(("open_app_window: Edge --app/--user-data-dir/--no-first-run/--no-default-browser-check/"
                       "--disable-background-mode",
                       res == "POPEN" and spawned == [[str(edge86), f"--app={url}", f"--user-data-dir={profile}",
                                                       "--no-first-run", "--no-default-browser-check",
                                                       "--disable-background-mode"]]))
        spawned.clear()
        with patched_env({"ProgramFiles(x86)": str(empty), "ProgramFiles": str(empty)}):
            missing = winsys.find_edge()
            res2 = winsys.open_app_window(url, profile, FakeRunner())
        checks.append(("open_app_window: Edge missing → None (caller uses the default browser)",
                       missing is None and res2 is None and not spawned))
        with patched_env({"ProgramFiles(x86)": None, "ProgramFiles": None}):
            checks.append(("find_edge: no Program Files variables (macOS) → None", winsys.find_edge() is None))
    finally:
        winsys._spawn = orig_spawn


def check_ports(winsys, checks: list) -> None:
    with listener() as port:
        busy = winsys.port_in_use(port)
    checks.append(("port_in_use: True while something listens on 127.0.0.1:<port>", busy is True))
    checks.append(("port_in_use: False on a free port", winsys.port_in_use(_free_port()) is False))

    ease_cmd = r'"C:\ProgramData\EASE\versions\2026.10.28.1\.venv\Scripts\python.exe" app.py'

    def ps_out(cmdline: str, own: bool = True) -> str:
        return f"PID=4242\r\nOWN={int(own)}\r\nCMD={_b64(cmdline)}\r\n"

    winsys._KILL_WAIT_S = 0.2   # the fake taskkill never frees the test listener
    env = {"EASE_ROOT": r"C:\ProgramData\EASE", "ProgramData": None, "PUBLIC": None, "LOCALAPPDATA": None}
    with fake_platform("win32"), patched_env(env):
        # own EASE server → killed
        r = FakeRunner({PS_KEY: _res(ps_out(ease_cmd)),
                        KILL_KEY: _res("SUCCESS: The process with PID 4242 has been terminated.\r\n")})
        with listener() as port:
            got = winsys.stop_stale_server(port, r)
        ps_script = _decode_ps(r.calls[0]) if r.calls and r.calls[0][:4] == PS_PREFIX else ""
        checks.append(("stop_stale_server: owner found via Get-NetTCPConnection -LocalPort <port> -State Listen",
                       f"Get-NetTCPConnection -LocalPort {port} -State Listen" in ps_script))
        checks.append(("stop_stale_server: own EASE app.py under the root → taskkill /PID <pid> /F → 'stopped'",
                       got == "stopped" and r.calls[-1] == ["taskkill", "/PID", "4242", "/F"]))

        # own EASE server in the middle of an analysis → never killed (the result would be lost)
        asked = []
        r = FakeRunner({PS_KEY: _res(ps_out(ease_cmd)), KILL_KEY: _res("SUCCESS")})
        with listener() as port:
            got = winsys.stop_stale_server(port, r, analysing=lambda pid: asked.append(pid) or True)
        checks.append(("stop_stale_server: own EASE that is analysing (asked with the port owner's PID) → "
                       "not killed, 'analysing'",
                       got == "analysing" and asked == [4242] and not any(c[:1] == ["taskkill"] for c in r.calls)))
        r = FakeRunner({PS_KEY: _res(ps_out(ease_cmd)), KILL_KEY: _res("SUCCESS")})
        with listener() as port:
            got = winsys.stop_stale_server(port, r, analysing=lambda pid: False)
        checks.append(("stop_stale_server: own EASE that is not analysing → taskkill, 'stopped'",
                       got == "stopped" and r.calls[-1] == ["taskkill", "/PID", "4242", "/F"]))
        asked.clear()
        r = FakeRunner({PS_KEY: _res(ps_out(ease_cmd, own=False)), KILL_KEY: _res("SUCCESS")})
        with listener() as port:
            got = winsys.stop_stale_server(port, r, analysing=lambda pid: asked.append(pid) or False)
        checks.append(("stop_stale_server: another account's EASE → 'other_account' (its markers are never "
                       "asked about)", got == "other_account" and not asked))

        # taskkill refused (another profile's process)
        r = FakeRunner({PS_KEY: _res(ps_out(ease_cmd)),
                        KILL_KEY: _res(stderr="ERROR: The process with PID 4242 could not be terminated.\r\n"
                                              "Reason: Access is denied.\r\n", rc=1)})
        with listener() as port:
            got = winsys.stop_stale_server(port, r)
        checks.append(("stop_stale_server: taskkill 'Access is denied' → 'other_account'", got == "other_account"))

        # an elevated session can read another profile's EASE command line — still never killed
        r = FakeRunner({PS_KEY: _res(ps_out(ease_cmd, own=False)), KILL_KEY: _res("SUCCESS")})
        with listener() as port:
            got = winsys.stop_stale_server(port, r)
        checks.append(("stop_stale_server: EASE owned by another account (owner SID differs) → not killed",
                       got == "other_account" and not any(c[:1] == ["taskkill"] for c in r.calls)
                       and "GetOwnerSid" in ps_script))

        # this account's listeners that are not EASE's app.py under the EASE root are never killed:
        # the person is told an older EASE copy (or another program) of theirs holds the port
        for label, cmdline in (("command line lacks app.py", r'"C:\Program Files\Other\server.exe" --port 7860'),
                               ("app.py outside the EASE root (summer / interim copy)",
                                r'"C:\Users\Jo\Downloads\ease-affect-test\.venv\Scripts\python.exe" app.py'),
                               ("compare_app.py is not app.py",
                                r'"C:\ProgramData\EASE\versions\1\.venv\Scripts\python.exe" compare_app.py')):
            r = FakeRunner({PS_KEY: _res(ps_out(cmdline)), KILL_KEY: _res("SUCCESS")})
            with listener() as port:
                got = winsys.stop_stale_server(port, r)
                held = winsys.port_holder(port, FakeRunner({PS_KEY: _res(ps_out(cmdline))}))
            checks.append((f"stop_stale_server: this account's {label} → not killed, 'this_account'",
                           got == "this_account" and held == "this_account"
                           and not any(c[:1] == ["taskkill"] for c in r.calls)))
        r = FakeRunner({PS_KEY: _res(ps_out("", own=False)), KILL_KEY: _res("SUCCESS")})
        with listener() as port:
            got = winsys.stop_stale_server(port, r)
        checks.append(("stop_stale_server: unreadable command line of another account → not killed, "
                       "'other_account'", got == "other_account" and not any(c[:1] == ["taskkill"] for c in r.calls)))
        with listener() as port:
            held = winsys.port_holder(port, FakeRunner({PS_KEY: _res(ps_out(ease_cmd))}))
        checks.append(("port_holder: this account's EASE under the root → 'ease' (nothing killed)", held == "ease"))

        # port held but PowerShell could not name an owner → refuse rather than guess
        r = FakeRunner({PS_KEY: _res("")})
        with listener() as port:
            got = winsys.stop_stale_server(port, r)
        checks.append(("stop_stale_server: port busy but no owner found → 'other_account', nothing killed",
                       got == "other_account" and not any(c[:1] == ["taskkill"] for c in r.calls)))

        # nothing listening
        r = FakeRunner({KILL_KEY: _res("SUCCESS")})
        got = winsys.stop_stale_server(_free_port(), r)
        checks.append(("stop_stale_server: nothing listening → 'none', nothing killed",
                       got == "none" and not any(c[:1] == ["taskkill"] for c in r.calls)))

    # dev Mac: never kills anything (the researcher's own app may hold the port)
    r = FakeRunner()
    with listener() as port:
        busy_mac = winsys.stop_stale_server(port, r)
    free_mac = winsys.stop_stale_server(_free_port(), r)
    checks.append(("stop_stale_server (non-Windows): never kills — busy → 'other_account', free → 'none'",
                   busy_mac == "other_account" and free_mac == "none" and not r.calls))


# ───────────────────────────────── summer ─────────────────────────────────

def check_find(summer, tmp: Path, checks: list) -> Path:
    home = tmp / "José Ramírez"
    want_dl = _fake_copy(home / "Downloads" / "ease-affect-test", runs=True)
    want_od = _fake_copy(home / "OneDrive - MGB" / "Desktop" / "ease-affect-test-main" / "ease-affect-test-main",
                         exports=True)
    _fake_copy(home / "Desktop" / "old" / "ease-no-results")                           # no runs/ or _exports/
    root = home / "Documents" / "EASE"
    _fake_copy(root / "versions" / "2026.10.28.1", runs=True)                          # the EASE root itself
    _fake_copy(home / "Documents" / "a" / "b" / "c" / "ease", runs=True)              # depth 4 → too deep
    _fake_copy(home / "Documents" / "proj" / "only-app", runs=True, face=False)       # no face_bridge.py
    _fake_copy(home / "Pictures" / "ease", runs=True)                                 # not a searched folder
    found = summer.find_summer_copies(home, root)
    got = sorted(p.resolve() for p in found)
    checks.append(("find_summer_copies: finds Downloads/ease-affect-test and a OneDrive Desktop copy (depth 2)",
                   got == sorted([want_dl.resolve(), want_od.resolve()]) and len(found) == 2))
    rels = [p.resolve().relative_to(home.resolve()).parts for p in found]
    checks.append(("find_summer_copies: ignores the EASE root, no-results, too-deep, no-face_bridge, Pictures",
                   all(not {"EASE", "only-app", "c", "Pictures", "ease-no-results"} & set(r) for r in rels)))
    checks.append(("find_summer_copies: missing home → []", summer.find_summer_copies(tmp / "nobody", root) == []))
    redirected = _fake_copy(tmp / "fileserver" / "jramirez" / "Documents" / "ease-affect-test", runs=True)
    found2 = summer.find_summer_copies(home, root, extra_roots=[tmp / "fileserver" / "jramirez" / "Documents"])
    checks.append(("find_summer_copies: also searches the known folders Windows reports (a Documents "
                   "folder redirected to a file server)",
                   redirected.resolve() in [q.resolve() for q in found2] and len(found2) == 3))
    orig = summer._file_attributes
    summer._file_attributes = lambda q: 0x400000 if "OneDrive" in str(q) and q.name == "app.py" else 0
    try:
        found3 = summer.find_summer_copies(home, root)
    finally:
        summer._file_attributes = orig
    checks.append(("find_summer_copies: a OneDrive online-only copy (app.py is a cloud placeholder, synced "
                   "from another laptop) is not imported here",
                   [q.resolve() for q in found3] == [want_dl.resolve()]))
    return want_dl


def check_import(summer, tmp: Path, copy: Path, checks: list) -> None:
    src_runs = copy / "runs"
    A, XS, YS, B, E = (b'{"a": 1}', b'{"x": "summer"}', b'{"y": "summer"}', b'{"b": 2}', b"participant,face\nP01,1\n")
    for rel, data in (("P01_pre/result-a.json", A), ("P01_pre/result-x.json", XS),
                      ("P01_pre/result-y.json", YS), ("P02_post/result-b.json", B)):
        (src_runs / rel).parent.mkdir(parents=True, exist_ok=True)
        (src_runs / rel).write_bytes(data)
    (copy / "_exports").mkdir(exist_ok=True)
    (copy / "_exports" / "ease_export_20260801.csv").write_bytes(E)
    _age(copy)
    before = _files(copy)

    p = _paths_for(tmp / "EASE root")
    (p.runs / "P01_pre").mkdir(parents=True)
    (p.runs / "P01_pre" / "result-a.json").write_bytes(A)                      # identical → skipped
    (p.runs / "P01_pre" / "result-x.json").write_bytes(b'{"x": "shared"}')     # clash → "(summer)"
    (p.runs / "P01_pre" / "result-y.json").write_bytes(b'{"y": "shared"}')     # clash, "(summer)" taken too
    (p.runs / "P01_pre" / "result-y (summer).json").write_bytes(b'{"y": "older import"}')

    rep = summer.import_results(copy, p)
    checks.append(("ImportReport fields: copied, identical_skipped, renamed, deferred",
                   [f.name for f in dataclasses.fields(summer.ImportReport)]
                   == ["copied", "identical_skipped", "renamed", "deferred"]))
    checks.append(("import_results: counts — 2 copied, 1 identical skipped, 2 renamed",
                   (rep.copied, rep.identical_skipped, rep.renamed) == (2, 1, 2)))
    d = p.runs / "P01_pre"
    checks.append(("import_results: conflicting file kept, summer one saved as 'result-x (summer).json'",
                   (d / "result-x.json").read_bytes() == b'{"x": "shared"}'
                   and (d / "result-x (summer).json").read_bytes() == XS))
    checks.append(("import_results: '(summer)' taken by different content → 'result-y (summer 2).json'",
                   (d / "result-y.json").read_bytes() == b'{"y": "shared"}'
                   and (d / "result-y (summer).json").read_bytes() == b'{"y": "older import"}'
                   and (d / "result-y (summer 2).json").read_bytes() == YS))
    checks.append(("import_results: new run and export copied into the shared runs/ and exports/",
                   (p.runs / "P02_post" / "result-b.json").read_bytes() == B
                   and (p.exports / "ease_export_20260801.csv").read_bytes() == E
                   and (d / "result-a.json").read_bytes() == A))
    checks.append(("import_results: summer copy untouched (nothing moved or deleted)", _files(copy) == before))
    leftovers = [q for q in (tmp / "EASE root").rglob("*") if q.name.endswith((".importing", ".part", ".tmp"))]
    checks.append(("import_results: no temporary files left behind", not leftovers))

    snapshot = _files(tmp / "EASE root")
    rep2 = summer.import_results(copy, p)
    checks.append(("import_results: re-run is a no-op (5 identical skipped, nothing written)",
                   (rep2.copied, rep2.identical_skipped, rep2.renamed) == (0, 5, 0)
                   and _files(tmp / "EASE root") == snapshot))

    bare = _fake_copy(tmp / "bare copy", exports=True)
    rep3 = summer.import_results(bare, p)
    checks.append(("import_results: copy with no runs/ and an empty _exports/ → all zero",
                   (rep3.copied, rep3.identical_skipped, rep3.renamed, rep3.deferred) == (0, 0, 0, 0)))

    # an older EASE copy that is still running: it writes result JSONs and rewrites its CSV in place
    busy = _fake_copy(tmp / "busy copy", runs=True, exports=True)
    (busy / "runs" / "P09_pre").mkdir()
    (busy / "runs" / "P09_pre" / "result-done.json").write_bytes(b'{"done": 1}')
    (busy / "runs" / "P09_pre" / "result-half.json").write_bytes(b'{"half": ')      # being written
    (busy / "_exports" / "~$ease_P09_results.xlsx").write_bytes(b"lock")            # Office lock file
    (busy / "_exports" / "ease_P09_results.csv.tmp").write_bytes(b"x")
    _age(busy)
    (busy / "_exports" / "ease_P09_results.csv").write_bytes(b"participant\nP09\n")  # just rewritten
    rep4 = summer.import_results(busy, p)
    checks.append(("import_results: a file changed in the last 2 minutes and a JSON that does not parse yet "
                   "are left for next time (deferred); ~$ lock files and *.tmp are never imported",
                   (rep4.copied, rep4.deferred) == (1, 2)
                   and (p.runs / "P09_pre" / "result-done.json").is_file()
                   and not (p.runs / "P09_pre" / "result-half.json").exists()
                   and not (p.exports / "ease_P09_results.csv").exists()
                   and not list(p.exports.glob("~$*")) and not list(p.exports.glob("*.tmp"))))
    (busy / "runs" / "P09_pre" / "result-half.json").write_bytes(b'{"half": 2}')
    _age(busy)
    rep5 = summer.import_results(busy, p)
    checks.append(("import_results: the next import takes them once they are complete",
                   (rep5.copied, rep5.identical_skipped, rep5.deferred) == (2, 1, 0)
                   and (p.runs / "P09_pre" / "result-half.json").read_bytes() == b'{"half": 2}'))


def check_retire(summer, tmp: Path, copy: Path, checks: list) -> None:
    desktop = tmp / "José Ramírez" / "OneDrive - MGB" / "Desktop"
    desktop.mkdir(parents=True, exist_ok=True)
    sibling = copy.parent / "ease-affect-test-2"
    for name in ("EASE.lnk", "Old EASE 2.lnk", "Start EASE.lnk", "Zoom.lnk", "sibling.lnk"):
        (desktop / name).write_bytes(b"L\x00\x00\x00 fake shell link")
    (desktop / "run ease.bat").write_bytes(f'@echo off\r\ncd /d "{_win(copy)}"\r\n'
                                           f'.venv\\Scripts\\python.exe app.py\r\n'.encode("utf-8"))
    (desktop / "other.cmd").write_bytes(b"@echo off\r\nstart https://example.org\r\n")
    (desktop / "notes.txt").write_text(f"summer copy lives in {copy}\n", encoding="utf-8")

    def line(name, target="", args="", wd=""):
        return "\t".join(_b64(x) for x in (name, target, args, wd))

    out = "\r\n".join([
        line("EASE.lnk", _win(copy) + r"\.venv\Scripts\python.exe", "app.py", _win(copy)),
        line("Old EASE 2.lnk", r"C:\Windows\System32\cmd.exe", f'/k cd /d "{_win(copy)}"', ""),
        line("Start EASE.lnk", r"C:\ProgramData\EASE\Start EASE.cmd", "", r"C:\ProgramData\EASE"),
        line("Zoom.lnk", r"C:\Program Files\Zoom\bin\Zoom.exe"),
        line("sibling.lnk", _win(sibling) + r"\app.py", "", _win(sibling)),
    ]) + "\r\n"
    r = FakeRunner({PS_KEY: _res(out)})
    with fake_platform("win32"):
        renamed = summer.retire_shortcuts(desktop, [copy], r)
    script = _decode_ps(r.calls[0]) if r.calls and r.calls[0][:4] == PS_PREFIX else ""
    checks.append(("retire_shortcuts: reads .lnk targets via WScript.Shell on the given Desktop (passed as "
                   "$env:EASE_PS_DIR)",
                   "WScript.Shell" in script and "CreateShortcut" in script and "$env:EASE_PS_DIR" in script
                   and r.envs and r.envs[0].get("EASE_PS_DIR") == str(desktop) and "José" not in script))
    checks.append(("retire_shortcuts: renames exactly the 3 shortcuts that point into the summer copy",
                   [q.name for q in renamed] == [RETIRED + ".lnk", RETIRED + " 2.lnk", RETIRED + ".bat"]
                   and all(q.parent == desktop and q.exists() for q in renamed)))
    names = sorted(q.name for q in desktop.iterdir())
    checks.append(("retire_shortcuts: other shortcuts (new Start EASE, Zoom, sibling folder, .cmd, .txt) untouched",
                   names == sorted([RETIRED + ".lnk", RETIRED + " 2.lnk", RETIRED + ".bat", "Start EASE.lnk",
                                    "Zoom.lnk", "sibling.lnk", "other.cmd", "notes.txt"])))

    # second pass: the already-retired shortcuts still point at the copy but are left alone
    out2 = "\r\n".join([
        line(RETIRED + ".lnk", _win(copy) + r"\.venv\Scripts\python.exe", "app.py", _win(copy)),
        line(RETIRED + " 2.lnk", r"C:\Windows\System32\cmd.exe", f'/k cd /d "{_win(copy)}"', ""),
        line("Start EASE.lnk", r"C:\ProgramData\EASE\Start EASE.cmd", "", r"C:\ProgramData\EASE"),
    ]) + "\r\n"
    with fake_platform("win32"):
        again = summer.retire_shortcuts(desktop, [copy], FakeRunner({PS_KEY: _res(out2)}))
    checks.append(("retire_shortcuts: re-run renames nothing (already retired)",
                   again == [] and sorted(q.name for q in desktop.iterdir()) == names))

    # PowerShell unavailable → .lnk skipped, .bat still retired, no exception
    desk2 = tmp / "desk2"
    desk2.mkdir()
    (desk2 / "EASE.lnk").write_bytes(b"L")
    (desk2 / "ease.bat").write_bytes(f'cd "{copy}"\r\n'.encode("utf-8"))
    with fake_platform("win32"):
        got = summer.retire_shortcuts(desk2, [copy], FakeRunner({PS_KEY: FileNotFoundError("powershell")}))
    checks.append(("retire_shortcuts: PowerShell failure → .lnk left, .bat still retired, no crash",
                   [q.name for q in got] == [RETIRED + ".bat"] and (desk2 / "EASE.lnk").exists()))


def check_ps51(winsys, checks: list) -> None:
    bad = [s for s in SCRIPTS if any(op in s for op in ("&&", "||", "??"))]
    checks.append((f"all {len(SCRIPTS)} generated PowerShell scripts avoid '&&' / '||' / '??' (PS 5.1)",
                   len(SCRIPTS) >= 5 and not bad))
    odd = [s for s in SCRIPTS if not s.isascii() or '"' in s or "\n" in s or "\r" in s]
    checks.append(("… and each is one ASCII line with no double quote (so it survives the command line "
                   "as one -Command argument)", not odd))
    braces = [s for s in SCRIPTS if s.count("{") != s.count("}") or s.count("(") != s.count(")")]
    checks.append(("… with balanced braces and parentheses", not braces))
    refused = False
    try:
        winsys._ps_args('Write-Host "x"')
    except ValueError:
        refused = True
    checks.append(("_ps_args refuses a script with a double quote (it would not reach PowerShell intact)", refused))


def check_vc_runtime(winsys, tmp: Path, checks: list) -> None:
    class Key:
        def __init__(self, installed):
            self.installed = installed

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_winreg(views: dict):
        """views: {64 or 32: Installed value or None (no key)}"""
        return SimpleNamespace(
            HKEY_LOCAL_MACHINE="HKLM", KEY_READ=0x20019, KEY_WOW64_64KEY=0x100, KEY_WOW64_32KEY=0x200,
            OpenKey=lambda hive, path, res, access: (
                Key(views[64 if access & 0x100 else 32]) if views.get(64 if access & 0x100 else 32) is not None
                and hive == "HKLM" and path == r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
                else (_ for _ in ()).throw(FileNotFoundError(2, "no key"))),
            QueryValueEx=lambda key, name: (key.installed, 4))

    windir = tmp / "Windows"
    (windir / "System32").mkdir(parents=True)
    results = {}
    with fake_platform("win32"), patched_env({"SystemRoot": str(windir), "SYSTEMROOT": None}):
        for label, views in (("64-bit view", {64: 1}), ("32-bit view (WOW6432Node)", {32: 1}),
                             ("Installed = 0", {64: 0}), ("no key", {})):
            sys.modules["winreg"] = fake_winreg(views)
            try:
                results[label] = winsys.vc_runtime_x64()
            finally:
                sys.modules.pop("winreg", None)
        (windir / "System32" / "vcruntime140.dll").write_bytes(b"MZ")
        sys.modules["winreg"] = fake_winreg({})
        try:
            one_dll = winsys.vc_runtime_x64()
            (windir / "System32" / "msvcp140.dll").write_bytes(b"MZ")
            both_dlls = winsys.vc_runtime_x64()
        finally:
            sys.modules.pop("winreg", None)
    checks.append(("vc_runtime_x64: registry Runtimes\\x64 Installed=1 in either view → True; Installed=0 or no "
                   "key (and no DLLs) → False",
                   results == {"64-bit view": True, "32-bit view (WOW6432Node)": True, "Installed = 0": False,
                               "no key": False}))
    checks.append(("vc_runtime_x64: no registry entry but vcruntime140.dll + msvcp140.dll in System32 → True "
                   "(only one of them → False)", one_dll is False and both_dlls is True))
    checks.append(("vc_runtime_x64 (non-Windows) → True", winsys.vc_runtime_x64() is True))


def main() -> int:
    checks: list = []
    try:
        from ease_manager import summer, winsys
    except ImportError as e:
        print(f"  ✗ FAIL import ease_manager.winsys / ease_manager.summer: {e}")
        print("\nRESULT: FAIL ❌")
        return 1

    with tempfile.TemporaryDirectory(prefix="ease winsys ") as td:
        tmp = Path(td)
        groups = [
            ("create_shortcut", lambda: check_create_shortcut(winsys, tmp / "sc", checks)),
            ("desktop_dir", lambda: check_desktop_dir(winsys, checks)),
            ("edge", lambda: check_edge(winsys, tmp / "edge", checks)),
            ("ports", lambda: check_ports(winsys, checks)),
        ]
        for name, fn in groups:
            try:
                fn()
            except Exception as e:  # report and keep going so one crash does not hide the rest
                checks.append((f"{name}: raised {type(e).__name__}: {e}", False))
        copy = None
        try:
            copy = check_find(summer, tmp / "find", checks)
        except Exception as e:
            checks.append((f"find_summer_copies: raised {type(e).__name__}: {e}", False))
        if copy is not None:
            for name, fn in (("import_results", lambda: check_import(summer, tmp / "imp", copy, checks)),
                             ("retire_shortcuts", lambda: check_retire(summer, tmp / "ret", copy, checks))):
                try:
                    fn()
                except Exception as e:
                    checks.append((f"{name}: raised {type(e).__name__}: {e}", False))
        try:
            check_vc_runtime(winsys, tmp / "vc", checks)
        except Exception as e:
            checks.append((f"vc_runtime_x64: raised {type(e).__name__}: {e}", False))
        check_ps51(winsys, checks)

    print("── manager: Windows integration (fake win32) + summer-copy import ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and bool(passed)
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
