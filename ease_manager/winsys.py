"""Windows integration for the EASE manager: the profile's Desktop / Downloads / Documents folders,
.lnk shortcuts, the Edge app-mode window, the console window, and the "is an EASE server already
holding the port?" check.

Standard library only (it runs on a bare Python 3.11 before any environment exists). Every Windows
command goes through an injectable Runner (ease_manager.runner) so the exact command lines can be
tested on macOS with a fake ``sys.platform``.

Known folders come from the shell's own SHGetKnownFolderPath (ctypes), which follows OneDrive's
Known Folder Move and Group Policy redirection — no PowerShell. If Windows will not say where the
Desktop is, nothing is guessed (under Known Folder Move %USERPROFILE%\\Desktop is not the desktop
the person sees): the caller reports that the icons could not be made.

PowerShell (shortcuts, the port's owner, old .lnk targets) — Windows PowerShell 5.1, so no '&&',
'||', '??' or ternary:
  * the script is a fixed, plain-ASCII, single-line ``-Command`` with only single quotes in it —
    never ``-EncodedCommand`` (base64 on a command line is what endpoint-security tools flag);
  * every value (a path, a user name) reaches it as an environment variable EASE_PS_<NAME>, read
    as ``$env:EASE_PS_<NAME>``, so quotes and non-ASCII user names
    (``C:\\Users\\José Ramírez\\OneDrive - MGB\\Desktop``) arrive intact and nothing needs escaping;
  * anything PowerShell prints back (paths, command lines) is base64 of UTF-8, so the console's
    OEM code page cannot mangle it.
"""

from __future__ import annotations

import base64
import contextlib
import ctypes
import logging
import ntpath
import os
import re
import shlex
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:  # Task 2's runner; only the run(args, *, env, cwd, timeout) protocol is used
    from .runner import Runner

log = logging.getLogger("ease_manager.winsys")
log.addHandler(logging.NullHandler())   # details go to the manager's log file, never the console

_PS_TIMEOUT_S = 60
_KILL_TIMEOUT_S = 30
_KILL_WAIT_S = 10.0          # how long to wait for the port to be released after taskkill
_PORT_PROBE_TIMEOUT_S = 0.5

_PS_HEADER = "$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; "
_PS_B64_FN = ("function ConvertTo-EaseB64([string]$s) "
              "{ [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($s)) }; ")
_PS_ENV = "EASE_PS_"                      # values reach a script as $env:EASE_PS_<NAME>

# Known folder ids (KNOWNFOLDERID, ShlObj.h)
FOLDERID_DESKTOP = "B4BFCC3A-DB2C-424C-B029-7FE99A87C641"
FOLDERID_DOWNLOADS = "374DE290-123F-4565-9164-39C4925E467B"
FOLDERID_DOCUMENTS = "FDD39AD0-238F-46AF-ADB4-6C85480369C7"


class WinSysError(Exception):
    """A Windows step failed. ``str(e)`` is a plain-language message; details go to the log."""


# ─────────────────────────────── helpers ───────────────────────────────

def _is_windows() -> bool:
    return sys.platform == "win32"


def _ps_args(script: str) -> list[str]:
    # One line, ASCII, single quotes only: subprocess passes it as one quoted argument that
    # powershell.exe reads back unchanged (a double quote or a line break would not survive).
    if not script.isascii() or '"' in script or "\n" in script or "\r" in script:
        raise ValueError("a PowerShell -Command script must be one ASCII line without double quotes")
    return ["powershell", "-NoProfile", "-NonInteractive", "-Command", script]


def _run_ps(script: str, runner: "Runner", values: Optional[dict] = None) -> subprocess.CompletedProcess:
    """Run a Windows PowerShell 5.1 script (header: stop on errors, no progress bars); `values`
    {NAME: value} are passed as the environment variables EASE_PS_<NAME>."""
    env = {f"{_PS_ENV}{k}": str(v) for k, v in (values or {}).items()}
    return runner.run(_ps_args(_PS_HEADER + script), env=env or None, timeout=_PS_TIMEOUT_S)


def _unb64(text: str) -> str:
    """Decode one base64-of-UTF-8 value printed by PowerShell. Raises ValueError if malformed."""
    text = text.strip().lstrip("\ufeff")
    if not text:
        return ""
    return base64.b64decode(text, validate=True).decode("utf-8", errors="replace")


def _detail(result: Optional[subprocess.CompletedProcess]) -> str:
    if result is None:
        return ""
    return " ".join(f"{result.stdout or ''} {result.stderr or ''}".split())[:500]


def _display_name(path) -> str:
    """'Start EASE' for C:\\…\\Start EASE.lnk (Windows or POSIX separators)."""
    return ntpath.splitext(ntpath.basename(str(path)))[0]


# ─────────────────────────────── known folders ───────────────────────────────

class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8)]


def _known_folder(folder_id: str) -> Optional[Path]:
    """The shell's known folder `folder_id` for this profile (SHGetKnownFolderPath), which follows
    OneDrive's Known Folder Move and Group Policy redirection. None if Windows will not say."""
    try:
        guid = _GUID.from_buffer_copy(uuid.UUID(folder_id).bytes_le)
        shell32, ole32 = ctypes.windll.shell32, ctypes.windll.ole32
        get = shell32.SHGetKnownFolderPath
        get.argtypes = [ctypes.POINTER(_GUID), ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        get.restype = ctypes.c_long                      # HRESULT
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole32.CoTaskMemFree.restype = None
        buf = ctypes.c_void_p()
        hr = get(ctypes.byref(guid), 0, None, ctypes.byref(buf))
        try:
            found = ctypes.wstring_at(buf.value) if hr == 0 and buf.value else ""
        finally:
            if buf.value:
                ole32.CoTaskMemFree(buf)
        if not found:
            log.warning("known folder %s: SHGetKnownFolderPath failed (0x%08x)", folder_id, hr & 0xFFFFFFFF)
            return None
        return Path(found)
    except Exception as e:                                   # noqa: BLE001 — no windll (not Windows) …
        log.warning("known folder %s: lookup failed: %s", folder_id, type(e).__name__)
        return None


def desktop_dir(runner: Optional["Runner"] = None) -> Path:
    """This profile's Desktop. Windows: the shell's known folder, which follows OneDrive's Desktop
    redirection (``C:\\Users\\<name>\\OneDrive - MGB\\Desktop``); elsewhere ``~/Desktop``. Raises
    WinSysError if Windows will not say where it is — never a guess: under Known Folder Move
    %USERPROFILE%\\Desktop exists but is not the desktop the person sees."""
    if not _is_windows():
        return Path.home() / "Desktop"
    found = _known_folder(FOLDERID_DESKTOP)
    if found is None:
        raise WinSysError("Windows did not say where this account's desktop folder is.")
    return found


def downloads_dir() -> Path:
    """This profile's Downloads folder (the known folder on Windows, which follows a moved or
    redirected Downloads); ~/Downloads if Windows will not say, and elsewhere."""
    found = _known_folder(FOLDERID_DOWNLOADS) if _is_windows() else None
    return found or Path.home() / "Downloads"


def search_folders() -> list[Path]:
    """Windows: this profile's Desktop, Downloads and Documents as the shell knows them (redirected
    folders included), for the summer-copy search; [] elsewhere or if Windows will not say."""
    if not _is_windows():
        return []
    found = (_known_folder(f) for f in (FOLDERID_DESKTOP, FOLDERID_DOWNLOADS, FOLDERID_DOCUMENTS))
    return [f for f in found if f is not None]


# ─────────────────────────────── Visual C++ runtime ───────────────────────────────

_VC_RUNTIME_KEY = r"SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"


def vc_runtime_x64() -> bool:
    """Windows: is the Microsoft Visual C++ 2015-2022 x64 runtime installed? PyTorch needs it
    (msvcp140.dll / vcruntime140.dll); without it `import torch` fails with "DLL load failed" —
    found only by the install check after the whole download. Like setup.ps1's
    Test-VCRedistX64: the registry first (64- and 32-bit views), then the DLLs themselves in the
    64-bit System32. True elsewhere."""
    if not _is_windows():
        return True
    try:
        import winreg
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _VC_RUNTIME_KEY, 0,
                                    winreg.KEY_READ | view) as key:
                    if int(winreg.QueryValueEx(key, "Installed")[0]) == 1:
                        return True
            except (OSError, TypeError, ValueError):
                continue
    except ImportError:
        pass
    windir = Path(os.environ.get("SystemRoot") or os.environ.get("SYSTEMROOT") or r"C:\Windows")
    for system in (windir / "System32", windir / "Sysnative"):   # Sysnative: a 32-bit Python
        if (system / "vcruntime140.dll").is_file() and (system / "msvcp140.dll").is_file():
            return True
    log.warning("no Visual C++ 2015-2022 x64 runtime found (registry or System32)")
    return False


# ─────────────────────────────── shortcuts ───────────────────────────────

def create_shortcut(lnk: Path, target: Path, arguments: str, workdir: Path, runner: "Runner",
                    icon: Optional[Path] = None) -> None:
    """Create (or replace) a Windows ``.lnk`` shortcut via WScript.Shell. Elsewhere (development
    only) write an executable ``<name>.command`` shell file next to where the .lnk would be.
    Raises WinSysError with a plain message if Windows refuses."""
    if not _is_windows():
        _write_command_file(Path(lnk), target, arguments, workdir)
        return
    # An empty environment variable does not exist on Windows: no arguments is the literal ''.
    values = {"LNK": lnk, "TARGET": target, "WORKDIR": workdir}
    if arguments:
        values["ARGS"] = arguments
    body = [
        "$sh = New-Object -ComObject WScript.Shell",
        f"$s = $sh.CreateShortcut($env:{_PS_ENV}LNK)",
        f"$s.TargetPath = $env:{_PS_ENV}TARGET",
        f"$s.Arguments = $env:{_PS_ENV}ARGS" if arguments else "$s.Arguments = ''",
        f"$s.WorkingDirectory = $env:{_PS_ENV}WORKDIR",
    ]
    if icon is not None:
        values["ICON"] = f"{icon},0"
        body.append(f"$s.IconLocation = $env:{_PS_ENV}ICON")
    body.append("$s.Save()")
    script = ("try { " + "; ".join(body)
              + " } catch { [Console]::Error.WriteLine($_.Exception.Message); exit 1 }")
    name = _display_name(lnk)
    try:
        result = _run_ps(script, runner, values)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("create_shortcut %r: PowerShell could not run: %s", name, e)
        raise WinSysError(f'Could not create the desktop shortcut "{name}" '
                          "(Windows PowerShell did not start).") from e
    if result.returncode != 0:
        log.warning("create_shortcut %r failed (exit %s): %s", name, result.returncode, _detail(result))
        raise WinSysError(f'Could not create the desktop shortcut "{name}".')


def _write_command_file(lnk: Path, target, arguments: str, workdir) -> None:
    cmd = lnk.with_suffix(".command")
    cmd.parent.mkdir(parents=True, exist_ok=True)
    run = f"exec {shlex.quote(str(target))}" + (f" {arguments}" if arguments else "")
    cmd.write_text("#!/bin/sh\n"
                   "# EASE shortcut (development stand-in for a Windows .lnk)\n"
                   f"cd {shlex.quote(str(workdir))} || exit 1\n"
                   f"{run}\n", encoding="utf-8")
    cmd.chmod(0o755)


# ─────────────────────────────── Edge app window ───────────────────────────────

def find_edge() -> Optional[Path]:
    """Microsoft Edge's msedge.exe from %ProgramFiles(x86)%, then %ProgramFiles%; None if absent."""
    for var in ("ProgramFiles(x86)", "ProgramFiles"):
        base = os.environ.get(var)
        if not base:
            continue
        exe = Path(base) / "Microsoft" / "Edge" / "Application" / "msedge.exe"
        if exe.is_file():
            return exe
    return None


def _spawn(args: list[str]) -> subprocess.Popen:
    return subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def open_app_window(url: str, profile_dir: Path, runner: "Runner") -> Optional[subprocess.Popen]:
    """Open ``url`` in an Edge app-mode window with its own profile folder, so the returned process
    lives exactly as long as the window. None if Edge is missing (caller uses webbrowser.open).
    --disable-background-mode: extensions the hospital force-installs (background pages) must not
    keep this Edge running after its window is closed — EASE would never notice the close."""
    edge = find_edge()
    if edge is None:
        return None
    with contextlib.suppress(OSError):
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
    args = [str(edge), f"--app={url}", f"--user-data-dir={profile_dir}",
            "--no-first-run", "--no-default-browser-check", "--disable-background-mode"]
    try:
        return _spawn(args)
    except OSError as e:
        log.warning("open_app_window: Edge did not start: %s", e)
        return None


# ─────────────────────────────── console window ───────────────────────────────

_SW_MINIMIZE, _SW_RESTORE = 6, 9


def _show_console(how: int) -> None:
    if not _is_windows():
        return
    try:
        hwnd = ctypes.windll.kernel32.GetConsoleWindow()
        if hwnd:
            ctypes.windll.user32.ShowWindow(hwnd, how)
    except (AttributeError, OSError) as e:
        log.info("console window: %s", type(e).__name__)


def minimize_console() -> None:
    """Windows: minimise this console (best effort) once EASE's own window is open, so it is not
    closed by mistake — closing it stops EASE. Kept visible while EASE starts, so progress and any
    start-up problem are seen."""
    _show_console(_SW_MINIMIZE)


def restore_console() -> None:
    """Windows: bring this console back (best effort) when it has something to say."""
    _show_console(_SW_RESTORE)


# ─────────────────────────────── port / stale server ───────────────────────────────

def port_in_use(port: int) -> bool:
    """True if something accepts TCP connections on 127.0.0.1:<port> (any profile on the laptop)."""
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=_PORT_PROBE_TIMEOUT_S):
            return True
    except OSError:
        return False


def _wait_port_free(port: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not port_in_use(port):
            return True
        time.sleep(0.2)
    return not port_in_use(port)


def _port_owner(port: int, runner: "Runner") -> tuple[Optional[int], str, bool]:
    """(PID, command line, owned by this account) for the process listening on ``port``;
    (None, "", False) if not found. The command line is "" when Windows will not show it
    (another account's process); ownership compares the process owner's SID with ours, so an
    elevated session can never end a colleague's EASE in another profile."""
    script = _PS_B64_FN + (
        "$c = $null; "
        f"try {{ $c = Get-NetTCPConnection -LocalPort {int(port)} -State Listen -ErrorAction Stop"
        " | Select-Object -First 1 } catch { $c = $null }; "
        "if ($c) { "
        "$id = [int]$c.OwningProcess; $cl = ''; $own = '0'; $p = $null; "
        "try { "
        "$p = Get-CimInstance -ClassName Win32_Process -Filter ('ProcessId = ' + $id) -ErrorAction Stop; "
        "if ($p -and $p.CommandLine) { $cl = [string]$p.CommandLine } "
        "} catch { $cl = '' }; "
        "try { "
        "$sid = (Invoke-CimMethod -InputObject $p -MethodName GetOwnerSid -ErrorAction Stop).Sid; "
        "$me = [Security.Principal.WindowsIdentity]::GetCurrent().User.Value; "
        "if ($sid -and ($sid -eq $me)) { $own = '1' } "
        "} catch { $own = '0' }; "
        "[Console]::Out.WriteLine('PID=' + $id); "
        "[Console]::Out.WriteLine('OWN=' + $own); "
        "[Console]::Out.WriteLine('CMD=' + (ConvertTo-EaseB64 $cl)) "
        "}"
    )
    try:
        result = _run_ps(script, runner)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("port %d: PowerShell owner lookup failed: %s", port, e)
        return None, "", False
    pid: Optional[int] = None
    cmdline = ""
    own = False
    for raw in (result.stdout or "").splitlines():
        line = raw.strip().lstrip("\ufeff")
        m = re.fullmatch(r"PID=(\d+)", line)
        if m:
            pid = int(m.group(1)) or None
        elif line == "OWN=1":
            own = True
        elif line.startswith("CMD="):
            try:
                cmdline = _unb64(line[4:])
            except ValueError:
                cmdline = ""
    return pid, cmdline, own


def _norm(text: str) -> str:
    return text.replace("/", "\\").casefold()


def _ease_roots() -> list[str]:
    """Every folder an EASE install can live in on this machine (see layout.choose_root)."""
    roots: list[str] = []
    if os.environ.get("EASE_ROOT"):
        roots.append(os.environ["EASE_ROOT"])
    for var in ("ProgramData", "PUBLIC", "LOCALAPPDATA"):
        base = os.environ.get(var)
        if base:
            roots.append(ntpath.join(base, "EASE"))
    here = Path(__file__).resolve()
    if len(here.parents) > 2 and here.parents[1].name.casefold() == "manager":  # <root>\manager\ease_manager
        roots.append(str(here.parents[2]))
    return roots


_APP_PY = re.compile(r"""(?:^|[\\\s"'])app\.py(?:$|[\s"'])""")


def _is_ease_server(cmdline: str) -> bool:
    """True only for EASE's own ``app.py`` run from inside an EASE root."""
    if not cmdline:
        return False
    c = _norm(cmdline)
    if not _APP_PY.search(c):
        return False
    for root in _ease_roots():
        r = _norm(root).rstrip("\\")
        if r and (r + "\\") in c:
            return True
    return False


def _holder(port: int, runner: "Runner") -> tuple[str, Optional[int]]:
    if not port_in_use(port):
        return "none", None
    if not _is_windows():
        return "other_account", None
    pid, cmdline, own = _port_owner(port, runner)
    if pid is None:
        log.warning("port %d is in use but its owner could not be identified", port)
        return ("other_account" if port_in_use(port) else "none"), None
    if not own:
        log.info("port %d is held by PID %d of another account", port, pid)
        return "other_account", pid
    if not _is_ease_server(cmdline):
        log.info("port %d is held by PID %d of this account, which is not an installed EASE", port, pid)
        return "this_account", pid
    return "ease", pid


def port_holder(port: int, runner: "Runner") -> str:
    """Who is listening on ``port``: "none"; "ease" (this account's EASE server, under an EASE
    root); "this_account" (another program of this account — e.g. an older, hand-installed EASE
    copy started from Downloads); "other_account" (another profile's process, or the owner could
    not be identified). Elsewhere than Windows: "none" or "other_account"."""
    return _holder(port, runner)[0]


def stop_stale_server(port: int, runner: "Runner",
                      analysing: Optional[Callable[[int], bool]] = None) -> str:
    """Free ``port`` from an earlier EASE left running in *this* profile.

    Returns "none" (nothing listening), "stopped" (our own stale EASE was ended), "analysing" (our
    own EASE, but ``analysing(pid)`` says it is in the middle of an analysis: never stopped — that
    would lose the result, and the next start deletes the clip), "this_account" (another program of
    this account holds it — an older EASE copy, say: never stopped, the person closes it) or
    "other_account" (EASE open in another profile, an owner that could not be identified, or one
    taskkill may not end). Only a process owned by this Windows account, whose command line shows
    EASE's ``app.py`` under the EASE root, that is not analysing, and that ``taskkill`` is allowed
    to end, is ever stopped. On non-Windows (development Macs) nothing is ever killed."""
    holder, pid = _holder(port, runner)
    if holder != "ease":
        return holder
    if analysing is not None and analysing(pid):
        log.info("port %d: this account's EASE (PID %d) is analysing a clip: not stopped", port, pid)
        return "analysing"
    result = None
    try:
        result = runner.run(["taskkill", "/PID", str(pid), "/F"], timeout=_KILL_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("taskkill /PID %d could not run: %s", pid, e)
    if result is not None and result.returncode == 0:
        _wait_port_free(port, _KILL_WAIT_S)
        log.info("stopped an earlier EASE server (PID %d) on port %d", pid, port)
        return "stopped"
    log.info("taskkill /PID %d refused (%s): %s", pid, getattr(result, "returncode", "?"), _detail(result))
    return "other_account" if port_in_use(port) else "none"
