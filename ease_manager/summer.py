"""Summer-era hand installs ("summer copies"): find them in this profile, import their results into
the laptop's shared data folder, and retire their desktop shortcuts.

Nothing here overwrites or deletes anything: identical results are skipped, a name clash with
different content is saved beside the existing file as ``<name> (summer)<ext>``, the old folders
are left in place, and old shortcuts are only renamed. A file the old copy may still be writing
(changed in the last 2 minutes, or a result JSON that does not parse yet) is left for the next
import, and Office lock files (~$…) and *.tmp files are never imported. A copy whose app.py is a
OneDrive online-only placeholder (synced from another laptop) is not imported: its results belong
to the laptop that made them. Standard library only.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import ntpath
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Optional

from . import winsys

if TYPE_CHECKING:  # Task 2; only .runs / .exports and run(args, *, env, cwd, timeout) are used
    from .layout import Paths
    from .runner import Runner

log = logging.getLogger("ease_manager.summer")
log.addHandler(logging.NullHandler())   # details go to the manager's log file, never the console

SEARCH_FOLDERS = ("Desktop", "Downloads", "Documents")
MAX_DEPTH = 3
RETIRED_NAME = "EASE (old summer version - don't use)"

_SKIP_DIRS = {"runs", "_exports", "_webapp_tmp", "_gradio_tmp", "_stage_tmp", "weights", "weights_mp",
              "node_modules", "__pycache__", "site-packages", "$recycle.bin"}
_JUNK_FILES = {"thumbs.db", "desktop.ini", ".ds_store"}
RECENT_S = 120                     # a file changed this recently may still be being written
# OneDrive Files On-Demand: RECALL_ON_DATA_ACCESS, RECALL_ON_OPEN, OFFLINE — the bytes are not here
_CLOUD_ONLY = 0x400000 | 0x40000 | 0x1000
_SHORTCUT_EXTS = (".lnk", ".cmd", ".bat")
_SCRIPT_MAX_BYTES = 1 << 20
_PATH_END = set("\\\"' \t\r\n;&|)<>,")


# ─────────────────────────────── find ───────────────────────────────

def _real(path) -> str:
    return os.path.normcase(os.path.realpath(path))


def _under(real: str, base: Optional[str]) -> bool:
    if not base:
        return False
    return real == base or real.startswith(base.rstrip(os.sep) + os.sep)


def _subdirs(folder: Path) -> list[os.DirEntry]:
    """Real (non-symlink) sub-folders, sorted; unreadable folders yield nothing."""
    out = []
    try:
        with os.scandir(folder) as it:
            for entry in it:
                try:
                    if entry.is_dir(follow_symlinks=False) and not entry.is_symlink():
                        out.append(entry)
                except OSError:
                    continue
    except OSError:
        return []
    return sorted(out, key=lambda e: e.name.casefold())


def _file_attributes(path: Path) -> int:
    return getattr(os.stat(path), "st_file_attributes", 0)      # Windows only; 0 elsewhere


def cloud_only(path: Path) -> bool:
    """True for a OneDrive online-only placeholder (Windows; reading its attributes downloads
    nothing)."""
    try:
        return bool(_file_attributes(path) & _CLOUD_ONLY)
    except OSError:
        return False


def has_results(folder: Path) -> bool:
    try:
        return (folder / "runs").is_dir() or (folder / "_exports").is_dir()
    except OSError:
        return False


def _is_summer_copy(folder: Path) -> bool:
    try:
        if not ((folder / "app.py").is_file() and (folder / "face_bridge.py").is_file() and has_results(folder)):
            return False
    except OSError:
        return False
    if cloud_only(folder / "app.py"):
        log.info("summer copy %s is a OneDrive online-only copy (synced from elsewhere): not imported",
                 folder.name)
        return False
    return True


def find_summer_copies(home: Path, exclude: Path, extra_roots=()) -> list[Path]:
    """Summer copies of EASE under this profile's Desktop, Downloads and Documents (and the same
    folders inside any ``OneDrive*`` folder, and `extra_roots` — the folders Windows reports, which
    Group Policy may have redirected elsewhere), at most 3 levels down: folders holding ``app.py``
    and ``face_bridge.py`` and a ``runs/`` or ``_exports/`` folder, unless app.py is a OneDrive
    online-only placeholder. Anything under ``exclude`` (the EASE root) is ignored. Returned in a
    stable order, without duplicates."""
    home = Path(home)
    roots = [home / name for name in SEARCH_FOLDERS]
    for entry in _subdirs(home):
        if entry.name.casefold().startswith("onedrive"):
            roots.extend(Path(entry.path) / name for name in SEARCH_FOLDERS)
    roots.extend(Path(r) for r in extra_roots)
    excluded = _real(exclude) if exclude is not None else None
    found: list[Path] = []
    seen: set[str] = set()

    def walk(folder: Path, depth: int) -> None:
        for entry in _subdirs(folder):
            name = entry.name
            if name.startswith(".") or name.casefold() in _SKIP_DIRS:
                continue
            child = Path(entry.path)
            real = _real(child)
            if _under(real, excluded) or real in seen:
                continue
            if _is_summer_copy(child):
                seen.add(real)
                found.append(child)
                continue
            if depth < MAX_DEPTH:
                walk(child, depth + 1)

    walked: set[str] = set()
    for root in roots:
        real_root = _real(root)
        if real_root in walked or _under(real_root, excluded) or not root.is_dir():
            continue
        walked.add(real_root)
        walk(root, 1)
    return sorted(found, key=lambda p: str(p).casefold())


# ─────────────────────────────── import ───────────────────────────────

@dataclass
class ImportReport:
    """Per-file outcome counts: ``copied`` under the original name, ``identical_skipped`` (same
    content already there), ``renamed`` (saved as ``<name> (summer[ N])<ext>`` beside a different
    file), ``deferred`` (possibly still being written: left for the next import). Each file is
    counted exactly once."""
    copied: int = 0
    identical_skipped: int = 0
    renamed: int = 0
    deferred: int = 0


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _same_content(src: Path, existing: Path) -> bool:
    if existing.is_symlink() or not existing.is_file():
        return False
    if src.stat().st_size != existing.stat().st_size:
        return False
    return _sha256(src) == _sha256(existing)


def _candidates(target: Path) -> Iterator[Path]:
    yield target
    stem, suffix = target.stem, target.suffix
    yield target.with_name(f"{stem} (summer){suffix}")
    n = 2
    while True:
        yield target.with_name(f"{stem} (summer {n}){suffix}")
        n += 1


def _copy_new(src: Path, dest: Path) -> None:
    """Copy via a hidden temp file in the same folder, then move it into place (never onto an
    existing file)."""
    tmp = dest.with_name(f".{dest.name}.importing")
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()
    try:
        shutil.copy2(src, tmp)
        if os.path.lexists(dest):
            raise FileExistsError(f"{dest.name} appeared while importing")
        os.replace(tmp, dest)
    finally:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()


def _import_file(src: Path, target: Path, report: ImportReport) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    for n, candidate in enumerate(_candidates(target)):
        if not os.path.lexists(candidate):
            _copy_new(src, candidate)
            if n == 0:
                report.copied += 1
            else:
                report.renamed += 1
            return
        if _same_content(src, candidate):
            report.identical_skipped += 1
            return


def _files_under(folder: Path) -> Iterator[Path]:
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        dirnames.sort(key=str.casefold)
        for name in sorted(filenames, key=str.casefold):
            path = Path(dirpath) / name
            low = name.casefold()
            if low in _JUNK_FILES or low.startswith("~$") or low.endswith(".tmp") \
                    or path.is_symlink() or not path.is_file():
                continue
            yield path


def _not_ready(path: Path, now: float) -> Optional[str]:
    """Why `path` should wait for the next import (the old copy may still be writing it), or None.
    The summer app writes a result JSON in place and rewrites its CSV export in place."""
    try:
        if now - path.stat().st_mtime < RECENT_S:
            return "changed in the last two minutes"
        if path.suffix.lower() == ".json":
            json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError):
        return "could not be read"
    except ValueError:
        return "incomplete JSON"
    return None


def import_results(copy: Path, p: "Paths") -> ImportReport:
    """Copy a summer copy's ``runs/**`` into ``p.runs`` and ``_exports/**`` into ``p.exports``,
    keeping relative paths. Identical files (SHA-256) are skipped; a clash with different content
    is saved as ``<name> (summer)<ext>`` (then ``(summer 2)``, …). Never overwrites or deletes,
    so re-running it is safe."""
    report = ImportReport()
    now = time.time()
    for sub, dest in (("runs", p.runs), ("_exports", p.exports)):
        src_root = Path(copy) / sub
        if src_root.is_symlink() or not src_root.is_dir():
            continue
        for src in _files_under(src_root):
            why = _not_ready(src, now)
            if why:
                report.deferred += 1
                log.info("summer import: %s left for next time (%s)", src.name, why)
                continue
            _import_file(src, Path(dest) / src.relative_to(src_root), report)
    log.info("summer import: %d copied, %d identical skipped, %d saved under a '(summer)' name, "
             "%d left for next time", report.copied, report.identical_skipped, report.renamed, report.deferred)
    return report


# ─────────────────────────────── retire shortcuts ───────────────────────────────

def _needles(copies: list[Path]) -> list[str]:
    out: set[str] = set()
    for c in copies:
        for variant in (str(c), os.path.realpath(c)):
            n = variant.replace("/", "\\").casefold().rstrip("\\")
            if n:
                out.add(n)
    return sorted(out, key=len, reverse=True)


def _points_into(text: str, needles: list[str]) -> bool:
    """True if ``text`` names a summer copy folder (or something inside it) as a whole path."""
    for variant in {text, ntpath.expandvars(text)}:
        t = variant.replace("/", "\\").casefold()
        for needle in needles:
            start = t.find(needle)
            while start != -1:
                end = start + len(needle)
                if end == len(t) or t[end] in _PATH_END:
                    return True
                start = t.find(needle, start + 1)
    return False


def _script_texts(path: Path) -> list[str]:
    """A .cmd/.bat file's text in the encodings such files are written in on Windows."""
    try:
        if path.stat().st_size > _SCRIPT_MAX_BYTES:
            return []
        data = path.read_bytes()
    except OSError:
        return []
    texts = []
    for enc in ("utf-8", "cp1252", "cp437"):
        try:
            texts.append(data.decode(enc))
        except UnicodeDecodeError:
            continue
    return texts


def _lnk_targets(desktop: Path, runner: "Runner") -> dict[str, tuple[str, ...]]:
    """{file name (casefolded): (target, arguments, working folder)} for every .lnk on ``desktop``,
    read through WScript.Shell. Empty if PowerShell is unavailable or fails."""
    script = winsys._PS_B64_FN + (
        "$sh = New-Object -ComObject WScript.Shell; "
        "$tab = [char]9; "
        f"Get-ChildItem -LiteralPath $env:{winsys._PS_ENV}DIR -Filter '*.lnk' -File"
        " -ErrorAction SilentlyContinue | ForEach-Object { "
        "try { "
        "$l = $sh.CreateShortcut($_.FullName); "
        "$line = (ConvertTo-EaseB64 $_.Name) + $tab + (ConvertTo-EaseB64 $l.TargetPath) + $tab"
        " + (ConvertTo-EaseB64 $l.Arguments) + $tab + (ConvertTo-EaseB64 $l.WorkingDirectory); "
        "[Console]::Out.WriteLine($line) "
        "} catch { } "
        "}"
    )
    try:
        result = winsys._run_ps(script, runner, {"DIR": desktop})
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("retire_shortcuts: could not read .lnk targets: %s", e)
        return {}
    if result.returncode != 0:
        log.warning("retire_shortcuts: reading .lnk targets failed (exit %s): %s",
                    result.returncode, winsys._detail(result))
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for line in (result.stdout or "").splitlines():
        parts = line.strip(" \r\n").lstrip("﻿").split("\t")   # keep tabs: empty last field
        if len(parts) != 4:
            continue
        try:
            name, target, args, workdir = (winsys._unb64(x) for x in parts)
        except ValueError:
            continue
        if name:
            out[name.casefold()] = (target, args, workdir)
    return out


def _free_name(desktop: Path, ext: str) -> Path:
    candidate = desktop / f"{RETIRED_NAME}{ext}"
    n = 2
    while os.path.lexists(candidate):
        candidate = desktop / f"{RETIRED_NAME} {n}{ext}"
        n += 1
    return candidate


def retire_shortcuts(desktop: Path, copies: list[Path], runner: "Runner") -> list[Path]:
    """Rename this profile's desktop shortcuts (.lnk, .cmd, .bat) that point into a summer copy to
    ``EASE (old summer version - don't use)<ext>`` (``… 2<ext>`` etc. if taken), so nobody starts
    the old version by habit. A .lnk is matched on its target, arguments and working folder (read
    via WScript.Shell, Windows only); a .cmd/.bat on its contents. Shortcuts already retired are
    left alone. Returns the new paths."""
    desktop = Path(desktop)
    needles = _needles(list(copies or []))
    if not needles or not desktop.is_dir():
        return []
    lnk_info = _lnk_targets(desktop, runner) if winsys._is_windows() else {}
    try:
        with os.scandir(desktop) as it:
            entries = sorted(it, key=lambda e: e.name.casefold())
    except OSError:
        return []
    retired_prefix = RETIRED_NAME.casefold()
    renamed: list[Path] = []
    for entry in entries:
        name = entry.name
        ext = os.path.splitext(name)[1].lower()
        if ext not in _SHORTCUT_EXTS or name.casefold().startswith(retired_prefix):
            continue
        try:
            if not entry.is_file(follow_symlinks=False):
                continue
        except OSError:
            continue
        texts = lnk_info.get(name.casefold(), ()) if ext == ".lnk" else _script_texts(Path(entry.path))
        if not any(t and _points_into(t, needles) for t in texts):
            continue
        new = _free_name(desktop, ext)
        try:
            os.rename(entry.path, new)
        except OSError as e:
            log.warning("retire_shortcuts: could not rename %r: %s", name, e)
            continue
        log.info("retired old summer shortcut %r → %r", name, new.name)
        renamed.append(new)
    return renamed
