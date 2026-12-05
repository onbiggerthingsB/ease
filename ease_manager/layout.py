"""Where EASE lives on a laptop, and the small file-system operations the manager relies on.

Python 3.11 standard library only. Windows-only commands (icacls, mklink) go through a Runner;
everything reads sys.platform at call time so tests can fake Windows on macOS.

Layout of a root (normally C:\\ProgramData\\EASE):
    state.json              which version is current / previous (written atomically)
    versions\\<version>\\     code; .venv / .venv-face / .venv-outcomes / weights are links
    envs\\<name>-<lockhash>\\ the Python environments, shared between versions
    shared\\                 uv, python, uv-cache, models, ffmpeg
    manager\\                the manager copy the desktop launchers run
    data\\                   runs, exports, install_reports — shared results, never touched by updates
    logs\\
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import stat
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

from .runner import Runner

log = logging.getLogger(__name__)

USERS_MODIFY_GRANT = "*S-1-5-32-545:(OI)(CI)M"     # local Users group, by SID, Modify, inherited
STATE_NAME = "state.json"
_PROBE_OK = "ease-root-probe-ok"
_REPARSE_POINT = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
_TAG_JUNCTION = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)
_CMD_SPECIAL = "&|<>^%\""                         # characters cmd.exe acts on (see link_dir)


class LayoutError(Exception):
    """A layout step failed. str(e) is a plain-language message for the person at the laptop;
    `details` holds technical output for the log."""

    def __init__(self, message: str, details: str = ""):
        super().__init__(message)
        self.message = message
        self.details = details


class RootUnavailable(LayoutError):
    """No folder EASE may use on this laptop (plain message)."""


class LinkError(LayoutError):
    """A folder link could not be made, or would have replaced real data (plain message)."""


class StillScanning(LayoutError):
    """A finished folder could not be renamed into place: Windows security scanning (or another
    reader) still holds files in it (plain message)."""

    def __init__(self, details: str = ""):
        super().__init__("Windows security scanning is still checking EASE's new files, so EASE could "
                         "not finish setting them up. Wait a few minutes, then try again.", details)


def _is_windows() -> bool:
    return sys.platform == "win32"


def _env(name: str) -> str | None:
    value = os.environ.get(name) or os.environ.get(name.upper())
    return value or None


# ───────────────────────── root ─────────────────────────

def shared_root_candidates() -> list[Path]:
    """%ProgramData%\\EASE, then %PUBLIC%\\EASE (only those whose variable is set)."""
    out = []
    for var in ("ProgramData", "PUBLIC"):
        base = _env(var)
        if base:
            out.append(Path(base) / "EASE")
    return out


def per_user_root() -> Path:
    """%LOCALAPPDATA%\\EASE (a per-profile install: results are not shared)."""
    base = _env("LOCALAPPDATA")
    if base:
        return Path(base) / "EASE"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "EASE"
    return Path.home() / ".local" / "share" / "EASE"


def _root_usable(root: Path, python: Path, exe: Path | None = None) -> bool:
    """Can this account create a folder in `root`, write a file there, have `python` run a script
    copied into it, and (with `exe`, the uv program) run a copy of `exe` from it (`--version`)? An
    AppLocker / software-restriction rule that blocks programs under a folder lets the script
    through but would later block EASE's own uv.exe and python.exe there. Leaves nothing behind
    (and removes `root` again if it created it)."""
    created_root = not root.exists()
    probe = root / f".ease-probe-{uuid.uuid4().hex[:12]}"
    ok = False
    try:
        root.mkdir(parents=True, exist_ok=True)
        probe.mkdir()
        script = probe / "probe.py"
        script.write_text(f"import sys\nsys.stdout.write({_PROBE_OK!r})\n", encoding="utf-8")
        r = subprocess.run([os.fspath(python), "-I", os.fspath(script)], cwd=os.fspath(probe),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120, check=False)
        ok = r.returncode == 0 and r.stdout.strip() == _PROBE_OK
        if ok and exe is not None:
            copy = probe / Path(exe).name
            shutil.copy2(exe, copy)
            r = subprocess.run([os.fspath(copy), "--version"], cwd=os.fspath(probe),
                               stdin=subprocess.DEVNULL, capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=120, check=False)
            ok = r.returncode == 0
            if not ok:
                log.warning("a program copied into %s did not run (exit %s)", root, r.returncode)
    except (OSError, subprocess.SubprocessError, ValueError):
        ok = False
    finally:
        with contextlib.suppress(OSError):
            remove_tree(probe)
        if not ok and created_root:
            with contextlib.suppress(OSError):
                root.rmdir()                     # only if still empty
    return ok


def choose_root(per_user: bool = False, *, python: Path | None = None, exe: Path | None = None) -> Path:
    """The folder EASE is (or will be) installed in.

    1. EASE_ROOT (tests, development) wins, unchecked.
    2. per_user=True → %LOCALAPPDATA%\\EASE, if usable.
    3. An existing install (state.json present) in %ProgramData%\\EASE or %PUBLIC%\\EASE wins —
       if this account cannot use it, stop rather than silently starting a second install.
    4. Otherwise the first of those two where a test folder can be created, written, a copied
       tiny script executed by `python` (default: the Python running the manager) and, given
       `exe` (uv), a copy of that program run.
    A per-user install is only ever chosen with per_user=True (or EASE_ROOT): no silent fallback.
    Raises RootUnavailable with a plain message.
    """
    override = _env("EASE_ROOT")
    if override:
        return Path(os.path.abspath(os.path.expanduser(override)))
    py = Path(python) if python is not None else Path(sys.executable)

    if per_user:
        root = per_user_root()
        if _root_usable(root, py, exe):
            return root
        raise RootUnavailable(
            f"EASE cannot use the folder {root} for this Windows account. "
            "Nothing was changed. Please send Kerun a photo of this message.")

    candidates = shared_root_candidates()
    for root in candidates:
        if (root / STATE_NAME).is_file():
            if _root_usable(root, py, exe):
                return root
            raise RootUnavailable(
                f"EASE is installed in {root}, but this Windows account is not allowed to change "
                "files there. Nothing was changed. Please ask Kerun to fix the folder permissions.")
    for root in candidates:
        if _root_usable(root, py, exe):
            return root
    where = " or ".join(str(c) for c in candidates) or "a shared folder (ProgramData / Public)"
    raise RootUnavailable(
        f"This laptop does not allow EASE to be installed in {where}. Nothing was changed. "
        "Kerun can install it for this Windows account only with --per-user (results will then "
        "not be shared with the other accounts).")


# ───────────────────────── paths ─────────────────────────

@dataclass(frozen=True)
class Paths:
    root: Path
    versions: Path
    envs: Path
    shared: Path
    uv_dir: Path
    python_dir: Path
    uv_cache: Path
    models: Path
    ffmpeg: Path
    manager: Path
    data: Path
    runs: Path
    exports: Path
    reports: Path
    logs: Path
    state_file: Path


def paths(root: Path) -> Paths:
    root = Path(os.path.abspath(root))
    shared = root / "shared"
    data = root / "data"
    return Paths(
        root=root,
        versions=root / "versions",
        envs=root / "envs",
        shared=shared,
        uv_dir=shared / "uv",
        python_dir=shared / "python",
        uv_cache=shared / "uv-cache",
        models=shared / "models",
        ffmpeg=shared / "ffmpeg",
        manager=root / "manager",
        data=data,
        runs=data / "runs",
        exports=data / "exports",
        reports=data / "install_reports",
        logs=root / "logs",
        state_file=root / STATE_NAME,
    )


# ───────────────────────── state.json ─────────────────────────

def read_state(p: Paths) -> dict:
    """state.json as a dict; {} when there is none. A leftover state.json.tmp (a write that was
    interrupted before it took effect) is ignored. Raises ValueError if state.json is unreadable."""
    try:
        text = p.state_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    try:
        state = json.loads(text)
    except ValueError as e:
        raise ValueError(f"EASE's state file {p.state_file} is damaged.") from e
    if not isinstance(state, dict):
        raise ValueError(f"EASE's state file {p.state_file} is damaged.")
    return state


def write_state(p: Paths, state: dict) -> None:
    """Atomically replace state.json: write state.json.tmp, fsync, os.replace. A crash at any
    point leaves either the old or the new state.json, never a partial one."""
    data = (json.dumps(state, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    p.root.mkdir(parents=True, exist_ok=True)
    tmp = p.state_file.with_name(p.state_file.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        replace_path(tmp, p.state_file)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    _fsync_dir(p.root)


def _fsync_dir(folder: Path) -> None:
    if os.name == "nt":
        return
    with contextlib.suppress(OSError):
        fd = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


_replace = os.replace
_sleep = time.sleep
DIR_RENAME_PATIENCE_S = 60.0


def rename_dir(src: Path, dst: Path, *, patience: float = DIR_RENAME_PATIENCE_S) -> None:
    """Rename a just-built folder (an environment, a version) into place. On Windows the rename
    fails (WinError 5 / 32) while any file inside is open without delete sharing — Defender scans
    the thousands of new .pyd / .dll files of a fresh environment for a while — so it is retried
    with growing pauses for up to `patience` seconds, each failure logged, and then raises
    StillScanning (plain message). Elsewhere a PermissionError is raised at once."""
    delay, waited = 0.25, 0.0
    while True:
        try:
            _replace(src, dst)
            return
        except PermissionError as e:
            if not _is_windows():
                raise
            winerror = getattr(e, "winerror", None)
            if waited >= patience:
                log.warning("rename %s -> %s still failing after %.0f s (winerror %s)", Path(src).name,
                            Path(dst).name, waited, winerror)
                raise StillScanning(details=f"{src} -> {dst}: {e!r}") from e
            log.info("rename %s -> %s failed (winerror %s); retrying in %.2g s", Path(src).name,
                     Path(dst).name, winerror, delay)
            _sleep(delay)
            waited += delay
            delay = min(delay * 2, 8.0)


def replace_path(src: Path, dst: Path, *, attempts: int = 20, delay: float = 0.25) -> None:
    """os.replace, retried briefly on Windows where antivirus / another reader can hold a file."""
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if os.name != "nt" or i == attempts - 1:
                raise
            time.sleep(delay)


# ───────────────────────── permissions, links, disk ─────────────────────────

def grant_users_modify(root: Path, runner: Runner) -> None:
    """Windows: give the local Users group (by SID, so it works in any language) Modify rights on
    `root`, inherited by everything below. No-op elsewhere. Raises LayoutError on failure."""
    if not _is_windows():
        return
    r = runner.run(["icacls", str(root), "/grant", USERS_MODIFY_GRANT, "/T", "/C", "/Q"])
    if r.returncode != 0:
        raise LayoutError(
            f"EASE could not let the other Windows accounts on this laptop use {root}.",
            details=f"icacls exit {r.returncode}: {(r.stdout or '').strip()} {(r.stderr or '').strip()}")


def is_link(path: Path) -> bool:
    """True for a symlink or a Windows directory junction (never follows it)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _REPARSE_POINT) and getattr(st, "st_reparse_tag", 0) == _TAG_JUNCTION


def link_dir(link: Path, target: Path, runner: Runner) -> None:
    """Make `link` point at the existing folder `target`: a directory junction on Windows
    (`cmd /c mklink /J`, no admin needed), a symlink elsewhere. An existing link is replaced (the
    folder it pointed to is left alone); a real folder or file at `link` is never replaced.
    On Windows a path containing a cmd.exe special character (& | < > ^ % ") is refused with a
    LinkError before anything changes: subprocess quotes an argument only when it has a space, so
    cmd would split `C:\\Users\\R&D\\…` at '&', and it expands %NAME% even inside quotes."""
    link = Path(os.path.abspath(link))
    target = Path(os.path.abspath(target))
    if _is_windows():
        bad = sorted({c for c in str(link) + str(target) if c in _CMD_SPECIAL})
        if bad:
            raise LinkError(
                f"EASE cannot make its folder links in {link.parent} because the folder path "
                f"contains {' '.join(bad)}. Nothing was changed. Please tell Kerun; EASE needs to "
                "be installed in a folder whose path has none of these characters: "
                f"{' '.join(_CMD_SPECIAL)}",
                details=f"link={link} target={target}")
    if not target.is_dir():
        raise LinkError(f"EASE could not link {link.name}: the folder {target} is missing.")
    if is_link(link):
        os.unlink(link)                          # removes only the link itself
    elif os.path.lexists(link):
        raise LinkError(f"EASE will not replace the real folder {link} with a link. Nothing was deleted.")
    link.parent.mkdir(parents=True, exist_ok=True)
    if _is_windows():
        r = runner.run(["cmd", "/c", "mklink", "/J", str(link), str(target)])
        if r.returncode != 0:
            raise LinkError(f"EASE could not link {link} to {target}.",
                            details=f"mklink exit {r.returncode}: {(r.stdout or '').strip()} "
                                    f"{(r.stderr or '').strip()}")
    else:
        os.symlink(target, link, target_is_directory=True)


def remove_tree(path: Path) -> None:
    """Delete a folder tree (or a file). A link is removed itself — never what it points to —
    and links inside the tree are not followed. Read-only files (Windows) are made writable first."""
    path = Path(path)
    if is_link(path):
        os.unlink(path)
        return
    if not os.path.lexists(path):
        return
    if not path.is_dir():
        with contextlib.suppress(OSError):
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
        os.unlink(path)
        return

    def _retry_writable(func, p, exc_info):
        if isinstance(exc_info[1], FileNotFoundError):
            return
        if not is_link(p):                       # chmod would follow a link to its target
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
        func(p)

    shutil.rmtree(path, onerror=_retry_writable)


def free_bytes(path: Path) -> int:
    """Free space on the drive holding `path` (or its nearest existing parent)."""
    p = Path(os.path.abspath(path))
    while not p.exists() and p.parent != p:
        p = p.parent
    return shutil.disk_usage(p).free
