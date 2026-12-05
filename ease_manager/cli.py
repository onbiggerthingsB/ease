"""EASE manager command line (Python 3.11 standard library only).

    python -m ease_manager install --package ZIP [--per-user] [--accept-reference-drift]
                                   [--assets-from FOLDER]       first install (Kerun, once per laptop)
    python -m ease_manager update [--package ZIP] [--pick] [--offline] [--assets-from FOLDER]
                                                                newest signed update: from the EASE
                                                                GitHub page, else in Downloads
    python -m ease_manager rollback                             toggle current <-> previous version
    python -m ease_manager start                                start EASE, open its window
    python -m ease_manager add-shortcuts [--import-from FOLDER] this profile's desktop icons
    python -m ease_manager status                               version, fingerprint, root

Exit codes: 0 ok, 1 refused / failed (a plain-language message was printed), 2 usage.
Every run that finds an EASE root logs to <root>\\logs\\manager-YYYYMMDD.log (no participant data,
no clip paths; this profile's home folder is written as "~", so no user names); every sentence
shown to a person comes from messages.py.

Safety rules this module keeps:
  • state.json only ever names complete versions: a version is built in versions\\<v>.installing
    and renamed to versions\\<v> only after the install check and the before/after gate passed;
    the state switch is the last step.
  • install / update / rollback hold an exclusive lock (busy.lock in the root, released by the OS
    if the process dies), and start them with a recovery pass that removes what an interrupted
    run left behind (unfinished version folders, .building environments, a half-swapped manager
    folder) and puts back shared files an unfinished update or rollback had replaced.
  • "Start EASE" holds a lock of its own in <root>\\running for as long as it runs (taken before
    it checks busy.lock), so an update or rollback started from any account is refused even
    while the app is still starting and has not opened its port yet.
  • an analysis that is running is never cut short: "Start EASE" never stops an EASE of this
    account that is analysing (it says to wait), and the app runs outside the console window
    (on Windows) so closing that window lets the analysis finish before the app stops.
  • an update measures the CURRENT version on the package's fixture clips (fixture.mp4 and, when
    the package ships it, the moving-brow fixture_brow.mp4) before it touches any shared
    model / ffmpeg file, and every shared file it replaces is kept as <name>.replaced-by-<version>
    until the switch, so a refused update leaves the current version exactly as it was. A package
    without the brow clip (an older release) is gated on fixture.mp4 alone, as before — but only
    onto a version that did not ship it either: once the installed version came with the brow clip
    (its versions\\<v>\\.ease-manifest.json names fixture_brow), an update without it is refused
    before anything is unpacked, so the check can never quietly fall back to fixture.mp4, where the
    brow AUs and tension_au are exactly 0.
  • "Update EASE" (no --package) first downloads the newest release from the EASE GitHub page
    (feed.py) into this profile's EASE temp folder and checks its signature with the pinned key;
    only a verified zip that is newer than this laptop's version is saved in Downloads (as
    ease-<version>.zip), where the usual Downloads search finds it. GitHub being unreachable never
    fails an update (one plain line, then Downloads is searched as before); --offline or
    EASE_OFFLINE=1 skips the online look.
  • every version keeps the signed manifest it was installed from (versions\\<v>\\.ease-manifest.json).
    Models and ffmpeg live at fixed shared paths, so a replaced model is filed under
    shared\\kept\\<SHA-256> while the version that needs it is kept, and a rollback first puts back
    exactly the models / ffmpeg that version was checked with (ffmpeg's programs are re-extracted
    from its versioned zip) — or refuses.
Windows commands go through the injectable Runner, so everything here is testable on macOS with a
faked sys.platform.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import webbrowser
import zipfile
import zlib
from pathlib import Path

from . import envs, feed, fetch, gate, layout, manifest, summer, winsys
from . import messages as MSG
from .runner import Runner

if os.name == "nt":
    import msvcrt
else:
    import fcntl

log = logging.getLogger("ease_manager.cli")
logging.getLogger("ease_manager").addHandler(logging.NullHandler())   # never print raw log lines

DEFAULT_PORT = 7860
GB = 1024 ** 3
FREE_FIRST_INSTALL = 8 * GB
FREE_UPDATE_ENV = 4 * GB          # an update that builds at least one Python environment
FREE_UPDATE_MIN = 1 * GB          # any other update
PER_USER_ROOT_MAX = 45            # longer --per-user roots get close to Windows' MAX_PATH (260)
UV_MIN = "0.13.4"                 # GHSA-hq85-5cpj-mr62
PORT_WAIT_S = 120.0
EDGE_HANDOFF_S = 10.0             # an Edge window that "closes" this fast handed off to a running Edge
STOP_WAIT_S = 10.0
ANALYSIS_WAIT_S = 30 * 60.0       # window closed mid-analysis: wait this long at most for it to end
ANALYSING_PREFIX = "analysing-"   # app.py: <EASE_TEMP_DIR>/analysing-<pid>-<id> while it analyses a clip
ANALYSING_GLOB = ANALYSING_PREFIX + "*"
STOP_WITH_MANAGER = "EASE_STOP_WITH_MANAGER"   # app.py: stdin is this manager's pipe (see _spawn)
_CREATE_NO_WINDOW = 0x08000000                 # subprocess.CREATE_NO_WINDOW (defined only on Windows)
_CREATE_NEW_PROCESS_GROUP = 0x00000200         # subprocess.CREATE_NEW_PROCESS_GROUP
BROWSER_FLAG = "use-default-browser"   # <root>/use-default-browser[.txt]: never Edge app mode
VERIFY_TIMEOUT_S = 1800.0
PYTHON_INSTALL_TIMEOUT_S = 1800.0

INSTALLING = ".installing"
REPLACED = ".replaced-by-"
LOCK_NAME = "busy.lock"
RUNNING_DIR = "running"           # <root>/running/start-*.lock: one per "Start EASE" that is running
VERSION_MANIFEST = ".ease-manifest.json"   # versions/<v>/: the signed manifest <v> was installed from
KEPT_DIR = "kept"                 # shared/kept/<sha256>: replaced shared files a kept version needs
PUBKEY_NAME = "release_pubkey.txt"
ENV_LINKS = {"main": ".venv", "face": ".venv-face", "voice": ".venv-outcomes"}
BROW_FIELDS = ("fixture_brow", "reference_brow")   # manifest: the moving-brow clip (optional, newer)
MODEL_LINKS = (("weights", "openface"), ("weights_mp", "mediapipe"))   # link in a version → shared/models/<sub>
ONLINE_ZIP = "ease-latest-download.zip"   # <this profile's EASE folder>/tmp: the zip fetched from GitHub
# what Update EASE's look on the EASE GitHub page found (_check_online)
ONLINE_SKIPPED, ONLINE_FAILED, ONLINE_SAVED, ONLINE_UP_TO_DATE, ONLINE_ROLLED_BACK = (
    "skipped", "failed", "saved", "up to date", "rolled back from")
KNOWN_ERRORS = (manifest.PackageError, layout.LayoutError, envs.EnvError, fetch.FetchError,
                gate.GateError, winsys.WinSysError)

_ENV_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SAFE_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ +-]{0,119}")
_UV_VERSION = re.compile(r"\buv (\d+)\.(\d+)\.(\d+)")


# ───────────────────────── errors and output ─────────────────────────

class Refused(Exception):
    """Stop with this plain-language message (exit 1)."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class _Step(Exception):
    """A step failed; the message template still needs {outcome} and {send}."""

    def __init__(self, template: str, **kw):
        super().__init__(template)
        self.template = template
        self.kw = kw


def _say(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:                     # output redirected to a file in a narrow code page
        enc = getattr(sys.stdout, "encoding", None) or "ascii"
        print(text.encode(enc, "replace").decode(enc, "replace"), flush=True)


def _home_patterns() -> list[re.Pattern]:
    """This profile's home folder as it may appear in log text (either slash, doubled backslashes
    in a repr, any letter case), so the shared laptop log never holds a user name."""
    homes = set()
    for value in (os.environ.get("USERPROFILE"), os.environ.get("HOME")):
        if value:
            homes.add(value)
    with contextlib.suppress(Exception):
        homes.add(str(Path.home()))
    out = []
    for home in sorted(homes, key=len, reverse=True):
        parts = [part for part in re.split(r"[\\/]+", home) if part]
        if len(parts) < 2:                         # never "/" or "C:" on its own
            continue
        lead = r"[\\/]+" if home[:1] in "\\/" else ""
        out.append(re.compile(lead + r"[\\/]+".join(re.escape(part) for part in parts) + r"(?![\w.-])",
                              re.IGNORECASE))
    return out


class _RedactingFormatter(logging.Formatter):
    """Writes this profile's home folder as "~" (also inside tracebacks)."""

    def __init__(self, fmt: str):
        super().__init__(fmt)
        self._patterns = _home_patterns()

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for pattern in self._patterns:
            text = pattern.sub("~", text)
        return text


class Ctx:
    """One run: the runner, the root's paths once known, and the log file."""

    def __init__(self, runner: Runner, command: str):
        self.runner = runner
        self.command = command
        self.p: layout.Paths | None = None
        self.log_file: Path | None = None
        self.assets_from: Path | None = None       # install / update --assets-from
        self._handler: logging.Handler | None = None

    def attach(self, p: layout.Paths) -> layout.Paths:
        """Use this root; start logging into its logs folder (only if the root exists)."""
        self.p = p
        if self._handler is None and p.root.is_dir():
            try:
                p.logs.mkdir(parents=True, exist_ok=True)
                path = p.logs / f"manager-{time.strftime('%Y%m%d')}.log"
                handler = logging.FileHandler(path, encoding="utf-8")
            except OSError:
                return p
            handler.setFormatter(_RedactingFormatter(
                "%(asctime)s pid=%(process)d %(levelname)s %(name)s: %(message)s"))
            pkg_log = logging.getLogger("ease_manager")
            pkg_log.addHandler(handler)
            if pkg_log.level == logging.NOTSET or pkg_log.level > logging.INFO:
                pkg_log.setLevel(logging.INFO)
            self._handler, self.log_file = handler, path
            log.info("---- %s (pid %d, %s)", self.command, os.getpid(), sys.platform)
        return p

    def send(self) -> str:
        return MSG.SEND_LOG.format(log=self.log_file) if self.log_file else MSG.TELL_KERUN

    def close(self) -> None:
        if self._handler is not None:
            logging.getLogger("ease_manager").removeHandler(self._handler)
            with contextlib.suppress(Exception):
                self._handler.close()
            self._handler = None


def _as_refusal(ctx: Ctx, e: BaseException, outcome: str) -> Refused:
    send = ctx.send()
    if isinstance(e, Refused):
        return e
    if isinstance(e, _Step):
        return Refused(e.template.format(outcome=outcome, send=send, **e.kw))
    if isinstance(e, KNOWN_ERRORS):
        details = getattr(e, "details", "")
        log.warning("%s: %s%s", type(e).__name__, e, f" | {details}" if details else "")
        return Refused(MSG.STEP_FAILED.format(reason=str(e), outcome=outcome, send=send))
    if isinstance(e, KeyboardInterrupt):
        log.warning("interrupted by the user")
        return Refused(MSG.INTERRUPTED.format(outcome=outcome))
    if isinstance(e, OSError):
        log.error("file system error", exc_info=e)
        why = e.strerror or type(e).__name__
        return Refused(MSG.STEP_FAILED.format(reason=MSG.FILE_ERROR.format(why=why), outcome=outcome,
                                              send=send))
    log.error("unexpected failure", exc_info=e)
    return Refused(MSG.UNEXPECTED.format(outcome=outcome, send=send))


# ───────────────────────── small helpers ─────────────────────────

def _port() -> int:
    try:
        return int(os.environ.get("EASE_PORT") or DEFAULT_PORT)
    except ValueError:
        return DEFAULT_PORT


def _uv_name() -> str:
    return "uv.exe" if sys.platform == "win32" else "uv"


def user_dir() -> Path:
    """This profile's own EASE folder (%LOCALAPPDATA%\\EASE): temp files and the Edge profile."""
    return layout.per_user_root()


def launch_env(p: layout.Paths, version: str) -> dict:
    """Exactly the variables the app (and verify_install / golden_check) get on top of the
    profile's environment. PYTHONIOENCODING: their output goes to a pipe (Runner) or a log file,
    which Windows Python would otherwise encode in the ANSI code page (cp1252) and crash on the
    first character outside it (verify_install's box-drawing heading did); the Runner reads UTF-8."""
    tmp = user_dir() / "tmp"
    with contextlib.suppress(OSError):
        tmp.mkdir(parents=True, exist_ok=True)
    return {
        "EASE_DATA_DIR": str(p.data),
        "EASE_TEMP_DIR": str(tmp),
        "EASE_VERSION": version,
        "EASE_INSTALL_REPORT": str(p.reports / "current.json"),
        "EASE_PORT": str(_port()),
        "GRADIO_ANALYTICS_ENABLED": "False",
        "PYTHONIOENCODING": "utf-8",
        "PATH": str(p.ffmpeg) + os.pathsep + os.environ.get("PATH", ""),
    }


def _main_python(version_dir: Path) -> Path:
    return envs.env_python(version_dir / ENV_LINKS["main"])


def _env_link(name: str) -> str:
    return ENV_LINKS.get(name, f".venv-{name}")


def package_fingerprint(zip_path: Path) -> str:
    """First 8 hex characters (upper case) of the SHA-256 of the package's manifest.json."""
    with zipfile.ZipFile(zip_path) as zf:
        return hashlib.sha256(zf.read(manifest.MANIFEST_NAME)).hexdigest()[:8].upper()


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    layout.replace_path(tmp, path)


def _read_state(p: layout.Paths) -> dict:
    try:
        return layout.read_state(p)
    except ValueError:
        raise Refused(MSG.STATE_DAMAGED.format(send=MSG.TELL_KERUN)) from None


def _pinned_key(p: layout.Paths, *, required: bool) -> bytes | None:
    try:
        text = (p.shared / PUBKEY_NAME).read_text(encoding="utf-8")
    except FileNotFoundError:
        if required:
            raise Refused(MSG.KEY_MISSING.format(send=MSG.TELL_KERUN)) from None
        return None
    except OSError:
        raise Refused(MSG.KEY_MISSING.format(send=MSG.TELL_KERUN)) from None
    try:
        return manifest.parse_public_key(text)
    except manifest.PackageError:
        raise Refused(MSG.KEY_MISSING.format(send=MSG.TELL_KERUN)) from None


def _need_space(p: layout.Paths, need: int, what: str) -> None:
    free = layout.free_bytes(p.root)
    if free < need:
        log.info("refused: %.1f GB free, %d GB needed (%s)", free / GB, need // GB, what)
        raise Refused(MSG.LOW_DISK.format(need=need // GB, what=what, free=f"{free / GB:.1f}"))


def _keys(keys: list[str], limit: int = 8) -> str:
    shown = ", ".join(keys[:limit])
    return shown + (f" and {len(keys) - limit} more" if len(keys) > limit else "")


# ───────────────────────── the busy lock ─────────────────────────

class _BusyLock:
    """Exclusive lock on <root>/busy.lock for install / update / rollback. The operating system
    releases it if the process dies, so a crash never leaves EASE 'busy' for ever."""

    def __init__(self, path: Path):
        self.path = path
        self._f = None

    def acquire(self) -> bool:
        f = open(self.path, "a+b")
        try:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            return False
        self._f = f
        return True

    def release(self) -> None:
        if self._f is None:
            return
        try:
            if os.name == "nt":
                self._f.seek(0)
                msvcrt.locking(self._f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(self._f.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            self._f.close()
            self._f = None


@contextlib.contextmanager
def _exclusive(p: layout.Paths):
    lock = _BusyLock(p.root / LOCK_NAME)
    if not lock.acquire():
        raise Refused(MSG.BUSY)
    try:
        yield
    finally:
        lock.release()


def _busy(p: layout.Paths) -> bool:
    if not (p.root / LOCK_NAME).exists():
        return False
    lock = _BusyLock(p.root / LOCK_NAME)
    try:
        if lock.acquire():
            lock.release()
            return False
    except OSError:
        return False
    return True


# "Start EASE" takes its running lock BEFORE it checks busy.lock, and update / rollback look for
# running locks only while they hold busy.lock. So whichever comes second sees the other: an update
# never starts while an EASE is starting up (before its port is open), and a start never runs while
# an update or rollback is under way.

def _hold_running(p: layout.Paths) -> _BusyLock | None:
    """Start EASE: a lock file of its own in <root>/running, held for as long as this EASE runs.
    None if it could not be made (EASE still starts; the port check still protects updates)."""
    folder = p.root / RUNNING_DIR
    try:
        folder.mkdir(exist_ok=True)
        lock = _BusyLock(folder / f"start-{os.getpid()}-{os.urandom(4).hex()}.lock")
        if lock.acquire():
            return lock
    except OSError as e:
        log.warning("could not take the running lock: %s", type(e).__name__)
    return None


def _release_running(lock: _BusyLock | None) -> None:
    if lock is None:
        return
    lock.release()
    with contextlib.suppress(OSError):
        lock.path.unlink()


def _running_elsewhere(p: layout.Paths) -> bool:
    """Is a "Start EASE" (in any account) starting or running EASE right now? A lock file whose
    process has gone (killed, laptop restarted) is not held any more: it is removed."""
    try:
        files = sorted((p.root / RUNNING_DIR).iterdir())
    except OSError:
        return False
    held = False
    for f in files:
        if not f.name.endswith(".lock"):
            continue
        probe = _BusyLock(f)
        try:
            free = probe.acquire()
        except OSError as e:                       # cannot even open it: not a lock anyone holds
            log.warning("could not check %s: %s", f.name, type(e).__name__)
            continue
        if not free:
            held = True
            continue
        probe.release()
        with contextlib.suppress(OSError):
            f.unlink()
    return held


def _refuse_if_open(ctx: Ctx, p: layout.Paths) -> None:
    """Update / rollback (under busy.lock): refuse while EASE is starting or open in any account,
    or while another program of this account (an older EASE copy, say) holds EASE's port."""
    if _running_elsewhere(p):
        raise Refused(MSG.OPEN_ELSEWHERE)
    port = _port()
    if winsys.port_in_use(port):
        if winsys.port_holder(port, ctx.runner) == "this_account":
            raise Refused(MSG.OLD_COPY_OPEN.format(port=port))
        raise Refused(MSG.OPEN_ELSEWHERE)


# ───────────────────────── where EASE is ─────────────────────────

def _installed_root() -> Path:
    """The root of an existing install: EASE_ROOT; else the root this manager copy runs from
    (<root>\\manager\\ease_manager); else the shared / per-user locations holding a state.json."""
    if os.environ.get("EASE_ROOT"):
        return layout.choose_root()
    mgr = Path(__file__).resolve().parent.parent
    if mgr.name.casefold() in ("manager", "manager.old", "manager.new") \
            and (mgr.parent / layout.STATE_NAME).is_file():
        return mgr.parent
    for root in [*layout.shared_root_candidates(), layout.per_user_root()]:
        if (root / layout.STATE_NAME).is_file():
            return root
    raise Refused(MSG.NOT_INSTALLED)


# ───────────────────────── package contents ─────────────────────────

def _safe_rel(path) -> bool:
    if not isinstance(path, str) or not path or "\\" in path or path.startswith("/"):
        return False
    return all(_SAFE_PART.fullmatch(part) and part not in (".", "..") for part in path.split("/"))


def _check_manifest(pkg: manifest.Package) -> None:
    """The parts of the (already signature-checked) manifest this module acts on."""
    man = pkg.manifest
    files = man.get("files") or {}
    payload_targets = set((man.get("payloads") or {}).keys())

    def bad(what: str) -> Refused:
        return Refused(MSG.PACKAGE_INVALID.format(name=Path(pkg.zip_path).name, what=what))

    env_map = man.get("envs")
    if not isinstance(env_map, dict) or "main" not in env_map:
        raise bad("it lists no Python environments")
    for name, lock in env_map.items():
        if not isinstance(name, str) or not _ENV_NAME.fullmatch(name) or lock not in files:
            raise bad(f"environment {name!r}")
    # the moving-brow clip is optional (packages made before it shipped have neither field), but a
    # package that names one of the two must carry both
    brow = BROW_FIELDS if any(man.get(f) is not None for f in BROW_FIELDS) else ()
    for field in ("fixture", "reference", *brow):
        value = man.get(field)
        if not _safe_rel(value) or (value not in files and value not in payload_targets):
            raise bad(f"its {field} file is missing")
    declared = man.get("declared_changes", [])
    if not isinstance(declared, list) or not all(isinstance(d, dict) and isinstance(d.get("key"), str)
                                                 for d in declared):
        raise bad("its list of declared changes")
    assets = man.get("assets", [])
    if not isinstance(assets, list):
        raise bad("its list of downloads")
    for a in assets:
        if not _valid_asset(a):
            raise bad("one of its downloads")
    if VERSION_MANIFEST in files or VERSION_MANIFEST in payload_targets:
        raise bad(f"it contains a file named {VERSION_MANIFEST}")


def _brow_files(man: dict) -> tuple[str, str] | None:
    """(fixture_brow, reference_brow) of a manifest _check_manifest accepted; None for a package
    made before the moving-brow clip shipped."""
    if man.get("fixture_brow") is None:
        return None
    return man["fixture_brow"], man["reference_brow"]


def _refuse_weaker_gate(p: layout.Paths, current: str, pkg: manifest.Package) -> None:
    """An update package without the moving-brow clip is gated on fixture.mp4 alone, where the
    brow AUs and tension_au are exactly 0 — a change to the primary face marker would pass. That is
    the old behaviour for a laptop whose version never had the brow clip; once the installed
    version came with it (its kept manifest names fixture_brow), such a package is refused before
    anything is unpacked. A missing or unreadable kept manifest cannot tell: the package is then
    gated as before (logged)."""
    if _brow_files(pkg.manifest) is not None:
        return
    installed = _version_manifest(p, current)
    if installed is None:
        log.warning("gate: versions/%s has no usable %s; cannot tell whether it shipped the moving-brow "
                    "clip, so %s is gated on fixture.mp4 alone", current, VERSION_MANIFEST, pkg.version)
        return
    if installed.get("fixture_brow") is not None:
        log.warning("refused %s: it ships no moving-brow clip, but the installed %s did", pkg.version, current)
        raise Refused(MSG.UPDATE_DROPS_BROW.format(version=pkg.version, current=current))


def _valid_asset(a) -> bool:
    return bool(isinstance(a, dict) and _safe_rel(a.get("dest"))
                and a["dest"].split("/")[0] in ("models", "ffmpeg") and a["dest"].count("/") >= 1
                and isinstance(a.get("url"), str) and isinstance(a.get("sha256"), str)
                and _SHA256.fullmatch(a["sha256"].lower())
                and (a.get("size") is None or (type(a.get("size")) is int and a["size"] >= 0))
                and a.get("platform", "any") in ("any", "windows")
                and (a.get("extract") is None or (isinstance(a["extract"], list)
                                                   and all(isinstance(m, str) and m for m in a["extract"]))))


def _save_version_manifest(pkg: manifest.Package, vdir: Path) -> None:
    """Keep the (signature-checked) manifest in the version folder: a rollback to this version
    needs its exact list of models and ffmpeg."""
    _write_atomic(vdir / VERSION_MANIFEST, manifest.canonical_bytes(pkg.manifest))


def _version_manifest(p: layout.Paths, version: str) -> dict | None:
    """The manifest versions/<version> was installed from; None if missing or unusable."""
    try:
        man = json.loads((p.versions / version / VERSION_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    assets = man.get("assets", []) if isinstance(man, dict) else None
    if not isinstance(assets, list) or not all(_valid_asset(a) for a in assets):
        return None
    return man


def _platform_assets(man: dict) -> list[dict]:
    here = "windows" if sys.platform == "win32" else "other"
    return [a for a in man.get("assets", []) if a.get("platform", "any") in ("any", here)]


def _asset_dest(p: layout.Paths, a: dict) -> Path:
    return p.shared.joinpath(*a["dest"].split("/"))


def _members_current(zip_path: Path, members: list[str], dest_dir: Path) -> bool:
    """Are the listed zip members already extracted in dest_dir, byte-identical (size + CRC-32)?"""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            infos = [i for i in zf.infolist() if not i.filename.endswith("/")]
            for member in members:
                want = member.replace("\\", "/").strip("/")
                hits = [i for i in infos if i.filename == want or i.filename.endswith("/" + want)]
                if len(hits) != 1:
                    return False
                target = dest_dir / want.rsplit("/", 1)[-1]
                if not target.is_file() or target.stat().st_size != hits[0].file_size:
                    return False
                crc = 0
                with open(target, "rb") as f:
                    for block in iter(lambda: f.read(1 << 20), b""):
                        crc = zlib.crc32(block, crc)
                if crc != hits[0].CRC:
                    return False
    except (OSError, zipfile.BadZipFile):
        return False
    return True


def _envs_to_build(p: layout.Paths, man: dict) -> list[str]:
    """Environments whose envs/<name>-<lockhash> folder is missing (the lock hash is the first 12
    hex of the lockfile's SHA-256, which the signed manifest already lists)."""
    return [name for name, lock in man["envs"].items()
            if not (p.envs / f"{name}-{man['files'][lock][:12]}").is_dir()]


# ───────────────────────── shared files an update replaces ─────────────────────────

def _stash(path: Path, tag: str, stash: list, *, keep: bool) -> None:
    """Keep the file an update / rollback is about to replace as <name>.replaced-by-<tag> until it
    has switched. `keep`: after the switch, file it under shared/kept (a downloaded model or zip
    the other kept version needs) instead of deleting it (ffmpeg's programs, which can be
    re-extracted from their zip)."""
    if not os.path.lexists(path):
        return
    bak = path.with_name(f"{path.name}{REPLACED}{tag}")
    layout.remove_tree(bak)
    layout.replace_path(path, bak)
    stash.append((path, bak, keep))
    log.info("kept %s as %s until the switch to %s", path.name, bak.name, tag)


def _unstash(stash: list) -> None:
    for path, bak, _keep in reversed(stash):
        try:
            layout.remove_tree(path)
            layout.replace_path(bak, path)
        except OSError as e:
            log.error("could not put back %s: %s", path.name, e)
    stash.clear()


def _kept_dir(p: layout.Paths) -> Path:
    return p.shared / KEPT_DIR


def _keep_file(p: layout.Paths, path: Path) -> None:
    """Move a replaced shared file into shared/kept/<its SHA-256>."""
    if layout.is_link(path) or not path.is_file():
        layout.remove_tree(path)
        return
    store = _kept_dir(p)
    store.mkdir(parents=True, exist_ok=True)
    digest = fetch.sha256_file(path)
    layout.replace_path(path, store / digest)
    log.info("filed the replaced %s under %s/%s", path.name, KEPT_DIR, digest[:12])


def _keep_stash(p: layout.Paths, stash: list) -> None:
    """After a switch: file the replaced downloads under shared/kept (the version that is now
    `previous` needs them to roll back) and delete the replaced ffmpeg programs. Best effort: a
    backup left behind is filed by the next run's recovery pass."""
    for _path, bak, keep in stash:
        try:
            if keep:
                _keep_file(p, bak)
            else:
                layout.remove_tree(bak)
        except OSError as e:
            log.error("could not file away %s: %s", bak.name, e)
    stash.clear()


def _copy_in(src: Path, a: dict, dest: Path, where: str) -> bool:
    """Copy `src` to `dest` (via <dest>.part), checked against asset `a`'s size and SHA-256;
    False (and nothing at `dest` changed) if the copy does not match or cannot be made."""
    tmp = dest.with_name(dest.name + ".part")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, tmp)
        if fetch.file_matches(tmp, a["sha256"], a.get("size")):
            layout.replace_path(tmp, dest)
            log.info("took %s from %s", a["dest"], where)
            return True
        log.warning("the copy of %s in %s does not match; downloading it instead", a["dest"], where)
    except OSError as e:
        log.warning("could not use the copy of %s in %s: %s", a["dest"], where, e)
    with contextlib.suppress(OSError):
        tmp.unlink()
    return False


def _take_kept(p: layout.Paths, a: dict, dest: Path) -> bool:
    """Put the kept copy of asset `a` (shared/kept/<sha256>) at `dest`, checked; False if there is
    no usable copy (the caller downloads it). The kept copy stays (housekeeping removes it once
    no kept version needs it)."""
    src = _kept_dir(p) / a["sha256"].lower()
    return src.is_file() and _copy_in(src, a, dest, KEPT_DIR)


ASSETS_FROM_DEPTH = 3


def _take_local(folder: Path | None, a: dict, dest: Path) -> bool:
    """install / update --assets-from FOLDER: use a file found in FOLDER (up to 3 levels down, any
    name) whose size and SHA-256 are the ones the signed manifest pins — e.g. the five OpenFace
    files in an older EASE copy's weights folder, or an ffmpeg zip downloaded by hand where the
    hospital network blocks the download. False if none matches (the caller downloads it)."""
    if folder is None:
        return False
    size, name = a.get("size"), Path(a["dest"]).name.casefold()
    found: list[Path] = []
    base_depth = len(folder.parts)
    for dirpath, dirnames, filenames in os.walk(folder):
        if len(Path(dirpath).parts) - base_depth >= ASSETS_FROM_DEPTH:
            dirnames[:] = []
        for fn in filenames:
            f = Path(dirpath) / fn
            try:
                if not f.is_file() or (size is not None and f.stat().st_size != size) \
                        or (size is None and fn.casefold() != name):
                    continue
            except OSError:
                continue
            found.append(f)
    for src in sorted(found, key=lambda f: (f.name.casefold() != name, str(f).casefold())):
        if fetch.file_matches(src, a["sha256"], size) and _copy_in(src, a, dest, "--assets-from"):
            _say(MSG.STEP_ASSET_LOCAL.format(name=a.get("name") or dest.name, folder=folder))
            return True
    return False


def _gc_kept(p: layout.Paths, versions: set[str]) -> None:
    """Remove kept files that neither kept version needs (or that are already in place)."""
    store = _kept_dir(p)
    if not store.is_dir():
        return
    needed: dict[str, list[dict]] = {}
    for v in versions:
        man = _version_manifest(p, v)
        if man is None:                            # cannot tell what is still needed: keep it all
            log.warning("no list of models and tools for %s; kept files left as they are", v)
            return
        for a in _platform_assets(man):
            needed.setdefault(a["sha256"].lower(), []).append(a)
    for f in sorted(store.iterdir()):
        uses = needed.get(f.name, [])
        if any(not fetch.file_matches(_asset_dest(p, a), a["sha256"], a.get("size")) for a in uses):
            continue                               # a kept version needs it to roll back
        with contextlib.suppress(OSError):
            layout.remove_tree(f)
            log.info("removed the kept file %s (no kept version needs it)", f.name[:12])


def _shared_files(p: layout.Paths):
    for top in (p.models, p.ffmpeg):
        if not top.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
            for name in filenames + dirnames:
                yield Path(dirpath) / name


def _fetch_assets(p: layout.Paths, man: dict, *, tag: str | None, stash: list,
                  announce: str | None = None, local: Path | None = None) -> None:
    """Make the shared models / ffmpeg exactly what `man` lists for this platform: a file that is
    missing or different is taken from shared/kept (a copy filed for a kept version), else from
    `local` (--assets-from), else downloaded, and ffmpeg's programs are re-extracted from its zip
    when they differ. With `tag` (an update or a rollback), every existing shared file that gets
    replaced is stashed first. `announce` is printed once, before the first change."""
    for a in _platform_assets(man):
        dest = _asset_dest(p, a)
        members = a.get("extract") or []
        have = fetch.file_matches(dest, a["sha256"], a.get("size"))
        if have and (not members or _members_current(dest, members, dest.parent)):
            continue
        if announce:
            _say(announce)
            announce = None
        if not have:
            if tag and os.path.lexists(dest):
                _stash(dest, tag, stash, keep=True)
            if not _take_kept(p, a, dest) and not _take_local(local, a, dest):
                log.info("fetching %s", a["dest"])
                fetch.fetch(a["url"], dest, a["sha256"], a.get("size"), _progress(a.get("name") or dest.name))
        if members:
            if tag:
                for member in members:
                    name = member.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
                    _stash(dest.parent / name, tag, stash, keep=False)
            fetch.extract_members(dest, members, dest.parent)


def _progress(name: str):
    shown: set[int] = set()

    def report(done: int, total: int | None) -> None:
        if not total:
            return
        pct = min(100, done * 100 // total) // 25 * 25
        if pct and pct not in shown:
            shown.add(pct)
            _say(MSG.STEP_ASSET_ONE.format(name=name, pct=pct))
    return report


# ───────────────────────── recovery and housekeeping ─────────────────────────

def _recover(p: layout.Paths, state: dict) -> None:
    """Undo what an interrupted install / update left behind. Runs under the busy lock, before
    anything else; never touches data/ or the versions state.json names."""
    keep = {v for v in (state.get("current"), state.get("previous")) if v}
    _recover_manager(p)
    for probe in p.root.glob(".ease-probe-*"):       # a root probe whose copy of uv was still held
        with contextlib.suppress(OSError):
            layout.remove_tree(probe)
    if p.versions.is_dir():
        for child in sorted(p.versions.iterdir()):
            if child.name not in keep:
                log.info("removing the unfinished version folder %s", child.name)
                with contextlib.suppress(OSError):
                    layout.remove_tree(child)
    if p.envs.is_dir():
        for child in sorted(p.envs.iterdir()):
            if envs.is_complete_build(child):        # only its rename failed: renamed when needed
                log.info("keeping the finished environment %s (not renamed yet)", child.name)
            elif child.name.endswith((envs.BUILDING, envs.DELETING)):
                log.info("removing the unfinished environment %s", child.name)
                with contextlib.suppress(OSError):
                    layout.remove_tree(child)
    current = state.get("current")
    for path in list(_shared_files(p)):
        if REPLACED not in path.name:
            continue
        orig_name, _, tag = path.name.partition(REPLACED)
        orig = path.with_name(orig_name)
        try:
            if tag == current:                       # that switch did happen: the file belongs to
                _keep_file(p, path)                  # the version now kept for rolling back
            else:                                    # it did not: put the old file back
                layout.remove_tree(orig)
                layout.replace_path(path, orig)
                log.info("put back %s, replaced by an update to %s that did not finish", orig_name, tag)
        except OSError as e:
            log.error("could not tidy %s: %s", path.name, e)
    with contextlib.suppress(OSError):
        (p.state_file.with_name(p.state_file.name + ".tmp")).unlink()
    if current:
        _sync_current_report(p, current)


def _recover_manager(p: layout.Paths) -> None:
    new, old = p.root / "manager.new", p.root / "manager.old"
    try:
        if not p.manager.exists():
            if old.is_dir():
                layout.replace_path(old, p.manager)
            elif (new / "ease_manager" / "__main__.py").is_file():
                layout.replace_path(new, p.manager)
        if p.manager.exists():
            for leftover in (new, old):
                if os.path.lexists(leftover):
                    layout.remove_tree(leftover)
    except OSError as e:
        log.error("could not tidy the manager folders: %s", e)


def _sync_current_report(p: layout.Paths, version: str) -> None:
    src, dst = p.reports / f"{version}.json", p.reports / "current.json"
    try:
        data = src.read_bytes()
        if not dst.is_file() or dst.read_bytes() != data:
            _write_atomic(dst, data)
    except OSError:
        pass


def _version_links(vdir: Path) -> set[Path]:
    out = set()
    if vdir.is_dir():
        for child in vdir.iterdir():
            if child.name.startswith(".venv") and layout.is_link(child):
                out.add(child)
    return out


def _housekeeping(p: layout.Paths, state: dict) -> None:
    """After a successful switch: keep only current + previous, their environments, no stray
    downloads. Best effort: anything in use is tried again next time."""
    keep = {v for v in (state.get("current"), state.get("previous")) if v}
    for child in sorted(p.versions.iterdir()):
        if child.name not in keep:
            log.info("removing old version %s", child.name)
            with contextlib.suppress(OSError):
                layout.remove_tree(child)
    links: set[Path] = set()
    for v in keep:
        links |= _version_links(p.versions / v)
    if links:
        removed = envs.gc_envs(p, links)
        if removed:
            log.info("removed unused environments: %s", ", ".join(x.name for x in removed))
    for path in list(_shared_files(p)):
        if path.name.endswith(".part") and path.is_file():
            with contextlib.suppress(OSError):
                path.unlink()
    _gc_kept(p, keep)


# ───────────────────────── building a version ─────────────────────────

def _version_tuple(text) -> tuple[int, ...]:
    return tuple(int(x) for x in str(text).strip().split("."))


def _uv_need(man: dict) -> str:
    """The uv version a package needs: its uv_min, but never below EASE's own floor UV_MIN
    (a manifest can raise the floor, not lower it)."""
    floor = _version_tuple(UV_MIN)
    try:
        want = _version_tuple(man.get("uv_min") or UV_MIN)
    except ValueError:
        want = floor
    return ".".join(map(str, max(floor, want)))


def _check_uv(ctx: Ctx, uv: Path, need: str, too_old: str, broken: str) -> None:
    """Refuse (with `too_old` / `broken`) unless `uv --version` runs and is at least `need`."""
    try:
        r = ctx.runner.run([str(uv), "--version"], timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        log.error("uv --version failed: %r", e)
        raise Refused(broken) from None
    m = _UV_VERSION.search(r.stdout or "")
    if r.returncode != 0 or not m:
        log.error("uv --version: exit %s, %r", r.returncode, (r.stdout or "") + (r.stderr or ""))
        raise Refused(broken)
    found = tuple(int(x) for x in m.groups())
    if found < _version_tuple(need):
        log.info("refused: uv %s is older than %s", ".".join(map(str, found)), need)
        raise Refused(too_old.format(found=".".join(map(str, found)), need=need))
    log.info("uv %s (needs %s)", ".".join(map(str, found)), need)


def _find_uv() -> Path | None:
    """The uv the first-install block just installed ($UV, PATH, ~/.local/bin)."""
    for cand in (os.environ.get("UV"), shutil.which("uv"),
                 str(Path.home() / ".local" / "bin" / _uv_name())):
        if cand and Path(cand).is_file():
            return Path(cand)
    return None


def _setup_uv_python(ctx: Ctx, p: layout.Paths, man: dict) -> tuple[Path, Path]:
    """Copy uv into shared/uv, check its version, install Python into shared/python.
    Returns (uv, python)."""
    src = _find_uv()
    if src is None:
        raise Refused(MSG.UV_MISSING)
    p.uv_dir.mkdir(parents=True, exist_ok=True)
    uv = p.uv_dir / _uv_name()
    if not (uv.is_file() and os.path.samefile(src, uv)):
        tmp = uv.with_name(uv.name + ".tmp")
        shutil.copy2(src, tmp)
        layout.replace_path(tmp, uv)
        if os.name != "nt":
            os.chmod(uv, 0o755)
    _check_uv(ctx, uv, _uv_need(man), MSG.UV_TOO_OLD, MSG.UV_BROKEN.format(send=ctx.send()))

    py_version = str(man.get("python") or envs.PYTHON_VERSION)
    _say(MSG.STEP_PYTHON)
    env = envs.uv_env(p)
    fail = _Step(MSG.PYTHON_FAILED, where=p.python_dir)
    # --no-bin / --no-registry: nothing in the installing profile (~/.local/bin, HKCU) points at
    # the shared Python. find --system --no-project: never an activated or nearby virtualenv.
    try:
        r = ctx.runner.run([str(uv), "python", "install", "--no-config", "--no-bin", "--no-registry",
                            py_version], env=env, cwd=p.root, timeout=PYTHON_INSTALL_TIMEOUT_S)
        if r.returncode != 0:
            log.error("uv python install: exit %s\n%s\n%s", r.returncode, r.stdout, r.stderr)
            raise fail
        r = ctx.runner.run([str(uv), "python", "find", "--no-config", "--system", "--no-project", py_version],
                           env=env, cwd=p.root, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        log.error("uv python: %r", e)
        raise fail from None
    lines = [ln.strip() for ln in (r.stdout or "").splitlines() if ln.strip()]
    python = Path(lines[-1]) if r.returncode == 0 and lines else None
    if not _is_shared_python(p, python):
        log.warning("uv python find gave %r (exit %s); looking in %s instead", r.stdout, r.returncode,
                    p.python_dir)
        python = _scan_shared_python(p, py_version)
    if python is None:
        raise fail
    log.info("shared Python: %s", python)
    return uv, python


def _is_shared_python(p: layout.Paths, python: Path | None) -> bool:
    return (python is not None and python.is_file()
            and Path(os.path.abspath(p.python_dir)) in Path(os.path.abspath(python)).parents)


def _scan_shared_python(p: layout.Paths, py_version: str) -> Path | None:
    """The newest cpython-<py_version>.<patch>-… install uv put in shared/python."""
    pattern = re.compile(rf"cpython-{re.escape(py_version)}\.(\d+)-")
    found = []
    with contextlib.suppress(OSError):
        for d in p.python_dir.iterdir():
            m = pattern.match(d.name)
            exe = d / "python.exe" if sys.platform == "win32" else d / "bin" / f"python{py_version}"
            if m and exe.is_file():
                found.append((int(m.group(1)), exe))
    return max(found)[1] if found else None


def _link_envs(ctx: Ctx, p: layout.Paths, vdir: Path, man: dict, uv: Path) -> None:
    for name, lock in man["envs"].items():
        lockfile = vdir.joinpath(*lock.split("/"))
        if not envs.env_path(p, name, lockfile).is_dir():
            _say(MSG.STEP_ENV_ONE.format(name=name))
        env_dir = envs.ensure_env(p, uv, name, lockfile, ctx.runner)
        layout.link_dir(vdir / _env_link(name), env_dir, ctx.runner)


def _link_models(ctx: Ctx, p: layout.Paths, vdir: Path) -> None:
    for link, sub in MODEL_LINKS:
        if (p.models / sub).is_dir():
            layout.link_dir(vdir / link, p.models / sub, ctx.runner)


def _verify(ctx: Ctx, p: layout.Paths, vdir: Path, version: str) -> None:
    args = [str(_main_python(vdir)), "verify_install.py"]
    fail = _Step(MSG.VERIFY_FAILED, version=version)
    try:
        r = ctx.runner.run(args, env=launch_env(p, version), cwd=vdir, timeout=VERIFY_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as e:
        log.error("verify_install.py (%s) could not run: %r", version, e)
        raise fail from None
    tail = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()[-6000:]
    if r.returncode != 0:
        log.error("verify_install.py (%s) exit %s:\n%s", version, r.returncode, tail)
        raise fail
    log.info("verify_install.py (%s) passed", version)


def _install_manager(p: layout.Paths, vdir: Path) -> None:
    """Copy the version's ease_manager into manager/ (built in manager.new, then swapped)."""
    new, old = p.root / "manager.new", p.root / "manager.old"
    layout.remove_tree(new)
    shutil.copytree(vdir / "ease_manager", new / "ease_manager",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if os.path.lexists(p.manager):
        layout.remove_tree(old)
        layout.replace_path(p.manager, old)
    layout.replace_path(new, p.manager)
    with contextlib.suppress(OSError):
        layout.remove_tree(old)


def _launcher_python(p: layout.Paths, python: Path) -> str:
    try:
        rel = Path(os.path.abspath(python)).relative_to(p.root)
        return '"%~dp0' + "\\".join(rel.parts) + '"'
    except ValueError:
        return f'"{python}"'


def _write_launchers(p: layout.Paths, python: Path) -> None:
    """Write the four .cmd launchers. One whose bytes would not change is left alone: an update
    runs from "Update EASE.cmd" (see messages.LAUNCHER_TEMPLATE)."""
    py = _launcher_python(p, python)
    for title, command, _icon in MSG.LAUNCHERS:
        fields = {"title": title, "python": py, "command": command,
                  "tail": MSG.LAUNCHER_TAILS.get(title, "if errorlevel 1 pause")}
        try:
            data = MSG.LAUNCHER_TEMPLATE.format(codepage="", **fields).encode("ascii")
        except UnicodeEncodeError:
            data = MSG.LAUNCHER_TEMPLATE.format(codepage=MSG.LAUNCHER_UTF8, **fields).encode("utf-8")
        target = p.root / f"{title}.cmd"
        with contextlib.suppress(OSError):
            if target.read_bytes() == data:
                continue
        _write_atomic(target, data)


def _pin_key(p: layout.Paths, vdir: Path) -> None:
    target = p.shared / PUBKEY_NAME
    if target.is_file():
        return
    key = manifest.parse_public_key((vdir / manifest.PUBKEY_PATH).read_text(encoding="utf-8"))
    p.shared.mkdir(parents=True, exist_ok=True)
    _write_atomic(target, manifest.format_public_key(key).encode("ascii"))


def _show_release_notes(vdir: Path, man: dict, version: str) -> None:
    name = man.get("release_notes")
    if not _safe_rel(name):
        return
    try:
        lines = (vdir / name).read_text(encoding="utf-8").strip().splitlines()
    except (OSError, UnicodeDecodeError):
        return
    if lines:
        _say(MSG.RELEASE_NOTES.format(version=version))
        for line in lines[:20]:
            _say("  " + line.lstrip("#").strip() if line.startswith("#") else "  " + line)


# ───────────────────────── this profile: icons + summer copies ─────────────────────────

def _profile_setup(ctx: Ctx, p: layout.Paths, import_from: Path | None = None) -> bool:
    """Import this profile's summer-copy results (and `import_from`, a summer copy named by hand),
    retire its old summer icons, add the three EASE icons. Returns False if the icons could not be
    made (everything else is best effort). If Windows will not say where this profile's desktop
    is, no folder is guessed: the icons are reported as not made."""
    desktop: Path | None = None
    desktop_error = ""
    try:
        desktop = winsys.desktop_dir(ctx.runner)
    except winsys.WinSysError as e:
        log.warning("desktop folder lookup failed")
        desktop_error = str(e)
    copies: list[Path] = []
    try:
        copies = summer.find_summer_copies(Path.home(), exclude=p.root, extra_roots=winsys.search_folders())
    except OSError as e:
        log.warning("looking for summer copies failed: %s", type(e).__name__)
    if import_from is not None and all(os.path.normcase(os.path.realpath(c)) != os.path.normcase(
            os.path.realpath(import_from)) for c in copies):
        copies.append(import_from)
    copied = skipped = renamed = deferred = 0
    sources: list[Path] = []
    for copy in copies:
        try:
            rep = summer.import_results(copy, p)
        except OSError as e:
            log.warning("summer import failed: %s (errno %s)", type(e).__name__, getattr(e, "errno", None))
            _say(MSG.SUMMER_FAILED.format(folder=copy, send=ctx.send()))
            continue
        copied, skipped, renamed = copied + rep.copied, skipped + rep.identical_skipped, renamed + rep.renamed
        deferred += rep.deferred
        if rep.copied or rep.renamed:
            sources.append(copy)
    if copied or renamed:
        _say(MSG.SUMMER_IMPORTED.format(copied=copied + renamed, skipped=skipped, renamed=renamed))
        for copy in sources:
            _say(MSG.SUMMER_FROM.format(folder=copy))
    if deferred:
        _say(MSG.SUMMER_DEFERRED.format(count=deferred))
    if copies and desktop is not None:
        try:
            retired = summer.retire_shortcuts(desktop, copies, ctx.runner)
        except OSError as e:
            log.warning("retiring summer shortcuts failed: %s", type(e).__name__)
            retired = []
        if retired:
            _say(MSG.SUMMER_RETIRED.format(count=len(retired)))
    try:
        if desktop is None:
            raise winsys.WinSysError(desktop_error)
        desktop.mkdir(parents=True, exist_ok=True)
        for title, _command, icon in MSG.LAUNCHERS:
            if icon:
                winsys.create_shortcut(desktop / f"{title}.lnk", p.root / f"{title}.cmd", "", p.root,
                                       ctx.runner)
    except (winsys.WinSysError, OSError) as e:
        log.warning("creating desktop shortcuts failed: %s", type(e).__name__)
        reason = str(e) if isinstance(e, winsys.WinSysError) else (e.strerror or type(e).__name__)
        _say(MSG.SHORTCUTS_FAILED.format(reason=reason.rstrip("."), root=p.root))
        return False
    log.info("desktop shortcuts created")
    _say(MSG.SHORTCUTS_DONE)
    return True


# ───────────────────────── commands ─────────────────────────

def _assets_from(args, ctx: Ctx) -> None:
    """--assets-from FOLDER must be an existing folder (checked before anything changes)."""
    folder = getattr(args, "assets_from", None)
    if not folder:
        return
    path = Path(os.path.abspath(os.path.expanduser(folder)))
    if not path.is_dir():
        raise Refused(MSG.ASSETS_FROM_MISSING.format(folder=path))
    ctx.assets_from = path
    log.info("--assets-from given")


def cmd_install(args, ctx: Ctx) -> int:
    _assets_from(args, ctx)
    zip_path = Path(args.package)
    root = layout.choose_root(per_user=bool(args.per_user), exe=_find_uv())
    p = layout.paths(root)
    p.root.mkdir(parents=True, exist_ok=True)
    ctx.attach(p)
    log.info("install from %s%s", zip_path.name, " (per-user)" if args.per_user else "")
    if args.per_user and not str(p.root).isascii():
        # openSMILE passes its config file's path (inside envs\voice-<hash>, under the root) to
        # its C library as ASCII: the voice channel, and so the install check, would fail after
        # the whole download. (ProgramData and Public are always ASCII paths.)
        log.info("refused: --per-user root is not an ASCII path")
        raise Refused(MSG.ROOT_NOT_ASCII.format(root=p.root))
    if args.per_user and len(str(p.root)) > PER_USER_ROOT_MAX:
        # the deepest files (torch headers in envs\face-<hash>.building, the uv cache) are
        # ~190 characters below the root: past this, Windows' 260-character limit gets close
        log.warning("per-user root is %d characters long", len(str(p.root)))
        _say(MSG.LONG_ROOT.format(n=len(str(p.root))))
    with _exclusive(p):
        state = _read_state(p)
        _recover(p, state)
        _say(MSG.STEP_CHECK_PACKAGE)
        try:
            pkg = manifest.read_package(zip_path, _pinned_key(p, required=False))
        except manifest.PackageError as e:
            raise Refused(f"{e} {MSG.NOTHING_CHANGED}") from None
        current = state.get("current")
        if current == pkg.version:
            _say(MSG.ALREADY_INSTALLED_SAME.format(version=current, root=p.root))
            install_done = False
        elif current:
            raise Refused(MSG.ALREADY_INSTALLED_OTHER.format(root=p.root, current=current))
        else:
            if pkg.trust == "first-use":
                _say(MSG.PACKAGE_FINGERPRINT.format(fingerprint=package_fingerprint(zip_path)))
            _check_manifest(pkg)
            _need_space(p, FREE_FIRST_INSTALL, MSG.WHAT_INSTALL)
            if not winsys.vc_runtime_x64():          # before ~8 GB of downloads, not after them
                log.info("refused: no Visual C++ 2015-2022 x64 runtime")
                raise Refused(MSG.VCREDIST_MISSING)
            _first_install(ctx, p, pkg, shared=not args.per_user, accept_drift=args.accept_reference_drift)
            install_done = True
    # This profile's icons + summer-copy import. Windows only: on a development Mac the same step
    # would write stand-in files onto the real Desktop (run add-shortcuts explicitly for that).
    if sys.platform == "win32":
        _profile_setup(ctx, p)
    else:
        log.info("desktop shortcuts and summer import skipped (not Windows); run add-shortcuts")
    if install_done:
        _say(MSG.ADD_ICONS_HINT.format(root=p.root) if not args.per_user else MSG.PER_USER_NOTE)
    return 0


def _num(v) -> str:
    return format(v, ".6g") if isinstance(v, float) else str(v)


def _reference_gate(result: gate.GateResult, drift: dict, accept: bool) -> dict | None:
    """First install: stop unless this laptop matched Kerun's reference. Every value outside the
    band is logged and shown with both numbers; Kerun (on site) may accept such differences with
    --accept-reference-drift, and they are then recorded in the install report. A value the laptop
    does not produce at all is never accepted. Returns what to record (None: nothing drifted)."""
    if result.ok:
        return None
    log.error("first-install gate failed: changed=%s missing=%s", result.changed, result.missing)
    for key, d in drift.items():
        log.error("  %s: reference %r, this laptop %r, difference %r", key, d["reference"], d["measured"],
                  d["difference"])
    if drift:
        _say(MSG.DRIFT_HEAD.format(count=len(drift)))
        for key, d in list(drift.items())[:30]:
            _say(MSG.DRIFT_LINE.format(key=key, ref=_num(d["reference"]), new=_num(d["measured"]),
                                       diff=_num(d["difference"])))
        if len(drift) > 30:
            _say(MSG.DRIFT_MORE.format(count=len(drift) - 30))
    if result.missing:
        raise _Step(MSG.FIRST_INSTALL_MISSING, keys=_keys(result.missing))
    if not accept:
        raise _Step(MSG.FIRST_INSTALL_GATE, keys=_keys(result.changed))
    log.warning("Kerun accepted the reference drift of %d value(s) (--accept-reference-drift)", len(drift))
    _say(MSG.DRIFT_ACCEPTED.format(count=len(drift)))
    return drift


def _log_brow_drift(values: dict, ref_path: Path) -> None:
    """First install: this laptop's moving-brow-clip values vs Kerun's Mac reference, in the log
    only. It never stops the install: Windows decoding moves these small brow values by up to ~5 %.
    The laptop's own values are its baseline (brow_baseline in the install report), and every
    update compares them old-vs-new on this laptop."""
    try:
        reference = json.loads(ref_path.read_text(encoding="utf-8"))
        result = gate.compare_brow_reference(values, reference)
        drift = gate.drift(values, reference, result.changed)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        log.warning("first install: the moving-brow clip's Mac reference could not be read (%s); "
                    "not compared (logged only, never blocking)", type(e).__name__)
        return
    if result.ok:
        log.info("first install: moving-brow clip within %g abs / %g %% of Kerun's Mac reference "
                 "(%d values; logged only)", gate.BROW_DRIFT_ABS_TOL, 100 * gate.BROW_DRIFT_REL_TOL, len(values))
        return
    log.warning("first install: moving-brow clip vs Kerun's Mac reference (logged only, never blocking; "
                "this laptop's own values are its baseline): %d value(s) outside %g abs / %g %%, %d missing",
                len(result.changed), gate.BROW_DRIFT_ABS_TOL, 100 * gate.BROW_DRIFT_REL_TOL, len(result.missing))
    for key, d in drift.items():
        log.warning("  %s: reference %r, this laptop %r, difference %r", key, d["reference"], d["measured"],
                    d["difference"])
    for key in result.missing:
        log.warning("  %s: in the reference, not measured on this laptop", key)


def _first_install(ctx: Ctx, p: layout.Paths, pkg: manifest.Package, *, shared: bool = True,
                   accept_drift: bool = False) -> None:
    man, v = pkg.manifest, pkg.version
    inst, final = p.versions / (v + INSTALLING), p.versions / v
    outcome = MSG.NOT_INSTALLED_YET
    _say(MSG.INSTALL_BEGIN.format(version=v, root=p.root))
    try:
        uv, python = _setup_uv_python(ctx, p, man)
        if shared:                                 # a --per-user root lives inside one profile
            layout.grant_users_modify(p.root, ctx.runner)
        for d in (p.versions, p.envs, p.models, p.ffmpeg, p.runs, p.exports, p.reports):
            d.mkdir(parents=True, exist_ok=True)
        _say(MSG.STEP_UNPACK.format(version=v))
        layout.remove_tree(inst)
        layout.remove_tree(final)
        manifest.extract_package(pkg, inst)
        _save_version_manifest(pkg, inst)
        _say(MSG.STEP_ASSETS)
        _fetch_assets(p, man, tag=None, stash=[], local=ctx.assets_from)
        _link_models(ctx, p, inst)
        _say(MSG.STEP_ENVS)
        _link_envs(ctx, p, inst, man, uv)
        _say(MSG.STEP_VERIFY)
        _verify(ctx, p, inst, v)
        _say(MSG.STEP_MEASURE_FIRST)
        values = gate.measure(inst, _main_python(inst), launch_env(p, v), inst / man["fixture"], ctx.runner)
        reference = json.loads((inst / man["reference"]).read_text(encoding="utf-8"))
        result = gate.compare_reference(values, reference)
        drift = _reference_gate(result, gate.drift(values, reference, result.changed), accept_drift)
        brow, brow_values = _brow_files(man), None
        if brow:
            _say(MSG.STEP_MEASURE_BROW_FIRST)          # recorded as this laptop's baseline, not held to the reference
            brow_values = gate.measure(inst, _main_python(inst), launch_env(p, v), inst / brow[0], ctx.runner)
            _log_brow_drift(brow_values, inst / brow[1])
        else:
            log.info("gate: package %s ships no moving-brow clip; fixture.mp4 only", v)
        _say(MSG.STEP_SWITCH.format(version=v))
        layout.rename_dir(inst, final)
        gate.write_report(p, v, gate.combine(values, brow_values), result, "first-install",
                          reference_drift=drift, brow_baseline=brow_values)
        _install_manager(p, final)
        _pin_key(p, final)
        _write_launchers(p, python)
        state = {"current": v, "previous": None, "python": str(python), "uv": str(uv)}
        layout.write_state(p, state)
    except BaseException as e:
        log.warning("first install of %s stopped: %s", v, type(e).__name__)
        with contextlib.suppress(OSError):
            layout.remove_tree(inst)
        if not p.state_file.is_file():
            with contextlib.suppress(OSError):
                layout.remove_tree(final)
        if isinstance(e, (Exception, KeyboardInterrupt)):
            raise _as_refusal(ctx, e, outcome) from None
        raise
    log.info("installed %s", v)
    _housekeeping(p, state)
    report = json.loads((p.reports / "current.json").read_text(encoding="utf-8"))
    _say(MSG.INSTALLED.format(version=v, root=p.root))
    _say(MSG.INSTALL_FINGERPRINT.format(fingerprint=report.get("fingerprint", "?")))


def _downloads_dir(runner: Runner) -> Path:
    """This profile's Downloads folder. Windows: the shell's known folder, which follows a
    Downloads folder that was moved or redirected (Group Policy, OneDrive); ~/Downloads if that
    lookup fails, and elsewhere."""
    return winsys.downloads_dir()


def _rolled_back_from(state: dict) -> str | None:
    """The version this laptop was rolled back from (previous newer than current), if any."""
    current, previous = state.get("current"), state.get("previous")
    try:
        if previous and manifest.version_key(previous) > manifest.version_key(current):
            return previous
    except manifest.PackageError:
        pass
    return None


def _is_package(path: Path, key: bytes, version: str) -> bool:
    """Is `path` a package of `version` signed with the pinned key?"""
    try:
        return manifest.read_package(path, key).version == version
    except manifest.PackageError:
        return False


def _save_verified(src: Path, target: Path, key: bytes, version: str) -> None:
    """Put a copy of the verified package `src` at `target` (in Downloads), via <target>.part
    checked again before it is renamed, so a .zip there is never unverified or half-written. A
    copy, not a move: the profile's temp folder and a redirected Downloads can be on different
    drives. Replaces a file at `target` that is not a valid package of `version`."""
    part = target.with_name(target.name + ".part")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, part)
        if not _is_package(part, key, version):
            raise OSError(f"the copy of {version} in Downloads did not check out")
        if os.path.lexists(target):
            log.info("online: %s in Downloads is not a valid package of %s; replaced", target.name, version)
        layout.replace_path(part, target)
    finally:
        with contextlib.suppress(OSError):
            part.unlink()


def _check_online(args, key: bytes, state: dict, folder: Path) -> str:
    """Update EASE without --package, before Downloads is searched: download the newest release
    from the EASE GitHub page (feed.latest_zip_url) into this profile's EASE temp folder — never
    straight into Downloads — and check it with the pinned release key. A newer version that is not
    the one this laptop was rolled back from is saved in Downloads as ease-<version>.zip, where the
    Downloads search below then finds it; anything else is deleted. Never fails the update:
    whatever goes wrong (no internet, a proxy, GitHub down, a zip that does not verify) is logged,
    one plain line is shown, and Downloads is searched exactly as before. Returns ONLINE_*."""
    if args.offline or feed.offline_requested():
        log.info("online check skipped (%s)", "--offline" if args.offline else f"{feed.OFFLINE_ENV}=1")
        return ONLINE_SKIPPED
    url = feed.latest_zip_url()
    current = state["current"]
    _say(MSG.ONLINE_CHECKING)
    tmp = user_dir() / "tmp" / ONLINE_ZIP
    try:
        try:
            fetch.fetch_unpinned(url, tmp, feed.MAX_DOWNLOAD_BYTES,
                                 retries=feed.ONLINE_RETRIES, timeout=feed.ONLINE_TIMEOUT_S)
            pkg = manifest.read_package(tmp, key)
            if pkg.version == _rolled_back_from(state):
                # as if its zip were in Downloads: Update EASE does not quietly undo the rollback
                log.info("online: the newest release %s is the version this laptop was rolled back from; "
                         "not saved", pkg.version)
                return ONLINE_ROLLED_BACK
            if pkg.version_key <= manifest.version_key(current):
                log.info("online: the newest release is %s and this laptop has %s; nothing saved",
                         pkg.version, current)
                return ONLINE_UP_TO_DATE
            target = folder / f"ease-{pkg.version}.zip"
            if _is_package(target, key, pkg.version):
                log.info("online: %s (checked) is already in Downloads; kept it", target.name)
            else:
                _save_verified(tmp, target, key, pkg.version)
                log.info("online: saved %s in Downloads (signature checked)", target.name)
            _say(MSG.ONLINE_DOWNLOADED.format(version=pkg.version, name=target.name))
            return ONLINE_SAVED
        finally:
            with contextlib.suppress(OSError):         # saved (a checked copy) or not: the temp goes
                tmp.unlink()
    except manifest.PackageError as e:
        log.warning("online: the zip from %s was refused and deleted (nothing saved in Downloads): %s", url, e)
    except fetch.FetchError as e:
        log.warning("online: could not download %s: %s | %s", url, e, e.details)
    except OSError as e:                                # incl. timeouts, a Downloads folder it cannot write
        log.warning("online: check failed: %s: %s", type(e).__name__, e)
    except Exception as e:                              # noqa: BLE001 — never fail Update over the online look
        log.error("online: unexpected failure", exc_info=e)
    _say(MSG.ONLINE_FAILED)
    return ONLINE_FAILED


def _choose_update(ctx: Ctx, args, key: bytes, state: dict) -> manifest.Package:
    current = state["current"]
    cur_key = manifest.version_key(current)
    if args.package:                               # named explicitly: may re-apply a rolled-back version
        _say(MSG.STEP_CHECK_PACKAGE)
        return _explicit_update(Path(args.package), key, current, cur_key)
    folder = _downloads_dir(ctx.runner)
    online = _check_online(args, key, state, folder)
    _say(MSG.STEP_CHECK_PACKAGE)
    found: list[manifest.Package] = []
    try:
        candidates = sorted((f for f in folder.iterdir() if f.suffix.lower() == ".zip" and f.is_file()),
                            key=lambda f: f.name.casefold())
    except OSError:
        candidates = []
    for f in candidates:
        try:
            found.append(manifest.read_package(f, key))
        except manifest.PackageError as e:
            log.info("ignored %s: %s", f.name, e)
    # The version this laptop was rolled back from is usually still in Downloads (everyone saved the
    # same zip) and is still the newest on GitHub: Update EASE must not quietly undo the rollback.
    rolled_back = _rolled_back_from(state)
    skipped = [pk for pk in found if pk.version == rolled_back]
    found = [pk for pk in found if pk.version != rolled_back]
    best = max(found, key=lambda pk: pk.version_key) if found else None
    if best is not None and best.version_key > cur_key:
        return best
    if skipped or online == ONLINE_ROLLED_BACK:
        log.info("not re-applying %s: this laptop was rolled back from it", rolled_back)
        raise Refused(MSG.ROLLED_BACK_FROM.format(found=rolled_back, current=current))
    if online == ONLINE_UP_TO_DATE:
        # GitHub answered and has nothing newer: say so, rather than open a file picker every time
        # someone checks for updates (an emailed zip newer than GitHub's is found in Downloads above)
        raise Refused(MSG.UP_TO_DATE.format(current=current))
    refusal = (MSG.NO_UPDATE_FOUND.format(folder=folder) if best is None else
               MSG.NOT_NEWER_DOWNLOADS.format(found=best.version, current=current))
    if args.pick:
        picked, available = _pick_file(folder)
        if picked is not None:
            return _explicit_update(picked, key, current, cur_key)
        if available:
            raise Refused(MSG.NO_UPDATE_PICKED)
    raise Refused(refusal)


def _explicit_update(path: Path, key: bytes, current: str, cur_key) -> manifest.Package:
    try:
        pkg = manifest.read_package(path, key)
    except manifest.PackageError as e:
        raise Refused(f"{e} {MSG.NOTHING_CHANGED}") from None
    if pkg.version_key <= cur_key:
        raise Refused(MSG.NOT_NEWER_PACKAGE.format(name=path.name, found=pkg.version, current=current))
    return pkg


def _pick_file(folder: Path) -> tuple[Path | None, bool]:
    """Let the person choose the update zip. (path or None, whether a picker could be shown)."""
    try:
        import tkinter
        from tkinter import filedialog
    except Exception:                              # noqa: BLE001 — Python without Tk
        return None, False
    try:
        tk = tkinter.Tk()
        tk.withdraw()
        with contextlib.suppress(Exception):
            tk.attributes("-topmost", True)
        name = filedialog.askopenfilename(parent=tk, title=MSG.PICK_TITLE,
                                          initialdir=str(folder) if folder.is_dir() else None,
                                          filetypes=[(MSG.PICK_FILETYPE, "*.zip")])
        tk.destroy()
    except Exception as e:                         # noqa: BLE001 — no display etc.
        log.warning("file picker unavailable: %s", type(e).__name__)
        return None, False
    return (Path(name) if name else None), True


def cmd_update(args, ctx: Ctx) -> int:
    _assets_from(args, ctx)
    p = ctx.attach(layout.paths(_installed_root()))
    log.info("update%s", f" from {Path(args.package).name}" if args.package else "")
    with _exclusive(p):
        state = _read_state(p)
        current = state.get("current")
        if not current:
            raise Refused(MSG.NOT_INSTALLED)
        _recover(p, state)
        key = _pinned_key(p, required=True)
        pkg = _choose_update(ctx, args, key, state)
        log.info("chose %s (version %s) to replace %s", Path(pkg.zip_path).name, pkg.version, current)
        _say(MSG.UPDATE_FOUND.format(version=pkg.version, name=Path(pkg.zip_path).name))
        _refuse_if_open(ctx, p)
        _check_manifest(pkg)
        _refuse_weaker_gate(p, current, pkg)
        _check_uv(ctx, Path(state.get("uv") or (p.uv_dir / _uv_name())), _uv_need(pkg.manifest),
                  MSG.UV_TOO_OLD_UPDATE, MSG.UV_BROKEN_UPDATE.format(send=ctx.send()))
        build = _envs_to_build(p, pkg.manifest)
        _need_space(p, FREE_UPDATE_ENV if build else FREE_UPDATE_MIN, MSG.WHAT_UPDATE)
        new_state = _update(ctx, p, state, pkg)
    _show_release_notes(p.versions / pkg.version, pkg.manifest, pkg.version)
    declared = pkg.manifest.get("declared_changes") or []
    if declared:
        _say(MSG.DECLARED.format(items="; ".join(f"{d['key']} ({d.get('reason') or 'no reason given'})"
                                                 for d in declared)))
    _say(MSG.UPDATED.format(version=new_state["current"], previous=new_state["previous"]))
    return 0


def _update(ctx: Ctx, p: layout.Paths, state: dict, pkg: manifest.Package) -> dict:
    man, new_v, current = pkg.manifest, pkg.version, state["current"]
    inst, final = p.versions / (new_v + INSTALLING), p.versions / new_v
    old_dir = p.versions / current
    outcome = MSG.STAYS_ON.format(current=current)
    uv = Path(state.get("uv") or (p.uv_dir / _uv_name()))
    stash: list = []
    switched = False
    _say(MSG.UPDATE_BEGIN.format(current=current, version=new_v))
    try:
        _say(MSG.STEP_UNPACK.format(version=new_v))
        layout.remove_tree(inst)
        manifest.extract_package(pkg, inst)
        _save_version_manifest(pkg, inst)
        _say(MSG.STEP_ENVS)
        _link_envs(ctx, p, inst, man, uv)
        fixture = inst / man["fixture"]
        brow = _brow_files(man)
        brow_clip = inst / brow[0] if brow else None    # both versions measure the NEW package's clips
        if brow_clip is None:
            log.info("gate: package %s ships no moving-brow clip; fixture.mp4 only", new_v)
        # The current version is measured before any shared model / ffmpeg file is touched.
        _say(MSG.STEP_MEASURE_OLD.format(version=current))
        old_values = gate.measure(old_dir, _main_python(old_dir), launch_env(p, current), fixture, ctx.runner)
        old_brow = None
        if brow_clip is not None:
            _say(MSG.STEP_MEASURE_BROW)
            old_brow = gate.measure(old_dir, _main_python(old_dir), launch_env(p, current), brow_clip, ctx.runner)
        _say(MSG.STEP_ASSETS)
        _fetch_assets(p, man, tag=new_v, stash=stash, local=ctx.assets_from)
        _link_models(ctx, p, inst)
        _say(MSG.STEP_VERIFY)
        _verify(ctx, p, inst, new_v)
        _say(MSG.STEP_MEASURE_NEW.format(version=new_v))
        new_values = gate.measure(inst, _main_python(inst), launch_env(p, new_v), fixture, ctx.runner)
        new_brow = None
        if brow_clip is not None:
            _say(MSG.STEP_MEASURE_BROW)
            new_brow = gate.measure(inst, _main_python(inst), launch_env(p, new_v), brow_clip, ctx.runner)
        declared = {d["key"] for d in man.get("declared_changes") or []}
        result = gate.compare(gate.combine(old_values, old_brow), gate.combine(new_values, new_brow), declared)
        log.info("gate %s → %s: ok=%s changed=%s missing=%s new=%d declared_changed=%s", current, new_v,
                 result.ok, result.changed, result.missing, len(result.new), result.declared_changed)
        if result.changed:
            raise _Step(MSG.GATE_CHANGED, version=new_v, keys=_keys(result.changed))
        if result.missing:
            raise _Step(MSG.GATE_MISSING, version=new_v, keys=_keys(result.missing))
        _say(MSG.STEP_SWITCH.format(version=new_v))
        if os.path.lexists(final):                 # a fresh copy of the kept previous version
            layout.remove_tree(final)
        layout.rename_dir(inst, final)
        gate.write_report(p, new_v, gate.combine(new_values, new_brow), result, "update", brow_baseline=new_brow)
        _install_manager(p, final)
        if state.get("python"):
            _write_launchers(p, Path(state["python"]))
        new_state = dict(state)
        new_state.update(current=new_v, previous=current)
        layout.write_state(p, new_state)
        switched = True
    except BaseException as e:
        log.warning("update to %s stopped: %s", new_v, type(e).__name__)
        if not switched:
            _unstash(stash)
            for d in (inst, final):
                if d.name != current and d.name != state.get("previous"):
                    with contextlib.suppress(OSError):
                        layout.remove_tree(d)
            _sync_current_report(p, current)
        if isinstance(e, (Exception, KeyboardInterrupt)):
            raise _as_refusal(ctx, e, outcome) from None
        raise
    log.info("updated %s → %s", current, new_v)
    _keep_stash(p, stash)
    _housekeeping(p, new_state)
    return new_state


def cmd_rollback(args, ctx: Ctx) -> int:
    p = ctx.attach(layout.paths(_installed_root()))
    with _exclusive(p):
        state = _read_state(p)
        current, previous = state.get("current"), state.get("previous")
        if not current:
            raise Refused(MSG.NOT_INSTALLED)
        _recover(p, state)
        if not previous:
            raise Refused(MSG.NO_PREVIOUS)
        if not _main_python(p.versions / previous).is_file():
            raise Refused(MSG.PREVIOUS_MISSING.format(previous=previous))
        _refuse_if_open(ctx, p)
        _rollback(ctx, p, state)
    _say(MSG.ROLLED_BACK.format(current=previous, previous=current))
    return 0


def _rollback(ctx: Ctx, p: layout.Paths, state: dict) -> dict:
    """Switch to the kept previous version, after putting back the exact models / ffmpeg it was
    checked with (they live at shared paths a later update may have replaced). Files are replaced
    the way an update replaces them (stashed as .replaced-by-<previous> until the switch), so a
    failure or an interruption leaves the current version exactly as it was."""
    current, previous = state["current"], state["previous"]
    man = _version_manifest(p, previous)
    if man is None:
        log.error("rollback: versions/%s has no usable %s", previous, VERSION_MANIFEST)
        raise Refused(MSG.PREVIOUS_FILES_UNKNOWN.format(previous=previous, send=ctx.send()))
    outcome = MSG.STAYS_ON.format(current=current)
    stash: list = []
    switched = False
    try:
        _fetch_assets(p, man, tag=previous, stash=stash,
                      announce=MSG.STEP_ROLLBACK_FILES.format(version=previous))
        new_state = dict(state)
        new_state.update(current=previous, previous=current)
        layout.write_state(p, new_state)
        switched = True
    except BaseException as e:
        log.warning("rollback to %s stopped: %s", previous, type(e).__name__)
        if not switched:
            _unstash(stash)
        if isinstance(e, (Exception, KeyboardInterrupt)):
            raise _as_refusal(ctx, e, outcome) from None
        raise
    log.info("rolled back %s → %s", current, previous)
    _keep_stash(p, stash)
    _sync_current_report(p, previous)
    _housekeeping(p, new_state)
    return new_state


def _app_creationflags(windows: bool | None = None) -> int:
    """Windows: the app is NOT attached to this console. Closing a console ends every process
    attached to it at once, so an app attached to it would be killed mid-analysis (the result lost)
    however EASE was opened. It gets a console of its own with no window instead — ffmpeg and the
    face / voice helpers it starts share that one, so no window flashes up — and a process group of
    its own, so Ctrl+C here does not reach it either."""
    windows = (os.name == "nt") if windows is None else windows
    return (_CREATE_NO_WINDOW | _CREATE_NEW_PROCESS_GROUP) if windows else 0


def _spawn(args: list[str], env: dict, cwd: Path, log_path: Path) -> subprocess.Popen:
    """Start the app server; its own output goes to `log_path` (this profile's folder). Its stdin
    is a pipe only this process holds open: when this manager is gone (its console window closed,
    say) the pipe ends, and the app lets a running analysis finish, then exits (app.py,
    EASE_STOP_WITH_MANAGER) — it is not attached to that console (_app_creationflags)."""
    child_env = dict(os.environ)
    for k, v in {**env, STOP_WITH_MANAGER: "1"}.items():
        child_env[k.upper() if os.name == "nt" else k] = str(v)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        out = open(log_path, "wb")
    except OSError:                                # still held by a lingering earlier app (Windows)
        out = open(log_path.with_name(f"app-{os.getpid()}.log"), "wb")
    with out:
        return subprocess.Popen([str(a) for a in args], cwd=str(cwd), env=child_env,
                                stdin=subprocess.PIPE, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=_app_creationflags())


def _wait_ready(server, port: int) -> str:
    deadline = time.monotonic() + PORT_WAIT_S
    while True:
        if winsys.port_in_use(port):
            return "ok"
        if server.poll() is not None:
            return "exited"
        if time.monotonic() > deadline:
            return "timeout"
        time.sleep(0.5)


def _stop(server) -> None:
    if server.poll() is not None:
        return
    with contextlib.suppress(OSError):
        server.terminate()
    try:
        server.wait(timeout=STOP_WAIT_S)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError):
            server.kill()
        with contextlib.suppress(Exception):
            server.wait(timeout=STOP_WAIT_S)


def _raise_interrupt(signum, frame):
    raise KeyboardInterrupt


_sleep = time.sleep


def _analysing(tmp: Path, pid: int | None = None) -> bool:
    """Is an analysis running: any analysing-* marker, or (`pid` given) one of the app with that
    PID — app.py names its markers after its own process, the one listening on EASE's port."""
    try:
        return any(tmp.glob(ANALYSING_GLOB if pid is None else f"{ANALYSING_PREFIX}{int(pid)}-*"))
    except OSError:
        return False


def _clear_analysing(tmp: Path) -> None:
    """Before a start: markers left by an app that was killed mid-analysis mean nothing now. (An
    app of this account that IS analysing holds EASE's port, and the start was refused before
    this: see stop_stale_server's `analysing`.)"""
    with contextlib.suppress(OSError):
        for marker in tmp.glob(ANALYSING_GLOB):
            with contextlib.suppress(OSError):
                marker.unlink()


def _finish_analysis(server, tmp: Path) -> None:
    """EASE's window was closed. If the app is in the middle of an analysis, let it finish (the
    result is saved and the raw clip deleted) before EASE is stopped — while the app runs, at most
    ANALYSIS_WAIT_S."""
    if server.poll() is not None or not _analysing(tmp):
        return
    winsys.restore_console()
    _say(MSG.FINISHING)
    log.info("window closed during an analysis: waiting for it to finish")
    deadline = time.monotonic() + ANALYSIS_WAIT_S
    while server.poll() is None and _analysing(tmp) and time.monotonic() < deadline:
        _sleep(1.0)


def _default_browser(p: layout.Paths) -> bool:
    """Open EASE in the default browser instead of an Edge app window: EASE_BROWSER=default, or a
    file named use-default-browser (or use-default-browser.txt) in the root — for a laptop whose
    Edge policies keep the app window from working (a forced sign-in, say)."""
    if (os.environ.get("EASE_BROWSER") or "").strip().casefold() == "default":
        return True
    return any((p.root / name).exists() for name in (BROWSER_FLAG, BROWSER_FLAG + ".txt"))


def cmd_start(args, ctx: Ctx) -> int:
    p = ctx.attach(layout.paths(_installed_root()))
    if not _read_state(p).get("current"):
        raise Refused(MSG.NOT_INSTALLED)
    running = _hold_running(p)                   # before the busy check: see _hold_running
    try:
        if _busy(p):
            raise Refused(MSG.BUSY)
        current = _read_state(p).get("current")  # again: an update may have finished meanwhile
        if not current:
            raise Refused(MSG.NOT_INSTALLED)
        return _start(ctx, p, current)
    finally:
        _release_running(running)


def _start(ctx: Ctx, p: layout.Paths, current: str) -> int:
    vdir = p.versions / current
    python = _main_python(vdir)
    if not python.is_file() or not (vdir / "app.py").is_file():
        raise Refused(MSG.VERSION_MISSING.format(version=current))
    port = _port()
    udir = user_dir()
    app_log = udir / "app-last.log"
    env = launch_env(p, current)
    tmp = Path(env["EASE_TEMP_DIR"])
    # An EASE of this account still on the port is stopped first — unless it is analysing a clip
    # (its window was closed and it is finishing, or it was opened twice): stopping it would lose
    # the result, and this start would then delete the clip.
    stale = winsys.stop_stale_server(port, ctx.runner, analysing=lambda pid: _analysing(tmp, pid))
    if stale == "analysing":
        raise Refused(MSG.START_STILL_ANALYSING)
    if stale == "other_account":
        raise Refused(MSG.START_OTHER_ACCOUNT.format(port=port))
    if stale == "this_account":
        raise Refused(MSG.START_OLD_COPY.format(port=port))
    if stale == "stopped":
        _say(MSG.START_STOPPED_OLD)
    _clear_analysing(tmp)
    _say(MSG.STARTING.format(version=current))
    log.info("starting %s on port %d", current, port)
    server = _spawn([str(python), "app.py"], env, vdir, app_log)
    old_handler = None
    with contextlib.suppress(ValueError, OSError):        # only possible in the main thread
        old_handler = signal.signal(signal.SIGTERM, _raise_interrupt)
    try:
        ready = _wait_ready(server, port)
        if ready != "ok":
            log.error("app did not start (%s); see the app log in this profile's EASE folder", ready)
            template = MSG.START_FAILED if ready == "exited" else MSG.START_SLOW
            raise Refused(template.format(log=app_log, seconds=int(PORT_WAIT_S)))
        url = f"http://127.0.0.1:{port}"
        # The page forces its light theme by redirecting to ?__theme=light; opening that address
        # directly saves the second page load on every start (the redirect stays as a fallback).
        # Messages keep the plain address.
        open_url = f"{url}/?__theme=light"
        if os.environ.get("EASE_NO_BROWSER") == "1":
            _say(MSG.RUNNING_NO_BROWSER.format(url=url))
            server.wait()
        else:
            window = None if _default_browser(p) else winsys.open_app_window(open_url, udir / "edge", ctx.runner)
            if window is None:
                with contextlib.suppress(Exception):
                    webbrowser.open(open_url)
                _say(MSG.OPEN_IN_BROWSER.format(url=url))
                _say(MSG.KEEP_OPEN)
                _say(MSG.CLOSE_TO_STOP)
                server.wait()
            else:
                _say(MSG.WINDOW_OPEN)
                winsys.minimize_console()
                opened = time.monotonic()
                window.wait()
                if time.monotonic() - opened < EDGE_HANDOFF_S and server.poll() is None:
                    # Edge passed the window to an Edge already running with this profile: we
                    # cannot see when it closes, so keep EASE running until this window is closed.
                    winsys.restore_console()
                    _say(MSG.CLOSE_TO_STOP)
                    server.wait()
                else:
                    _finish_analysis(server, tmp)
    except KeyboardInterrupt:
        # Ctrl+C here (on Windows it does not reach the app) or this manager being stopped: an
        # analysis that is running finishes first, as when EASE's window is closed. Again: stop now.
        with contextlib.suppress(KeyboardInterrupt):
            _finish_analysis(server, tmp)
    finally:
        _stop(server)
        if old_handler is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(signal.SIGTERM, old_handler)
        log.info("stopped %s", current)
    _say(MSG.STOPPED)
    return 0


def cmd_add_shortcuts(args, ctx: Ctx) -> int:
    p = ctx.attach(layout.paths(_installed_root()))
    if not _read_state(p).get("current"):
        raise Refused(MSG.NOT_INSTALLED)
    import_from = None
    if args.import_from:
        import_from = Path(os.path.abspath(os.path.expanduser(args.import_from)))
        if not summer.has_results(import_from):
            raise Refused(MSG.IMPORT_FROM_INVALID.format(folder=import_from))
        log.info("--import-from given")
    return 0 if _profile_setup(ctx, p, import_from) else 1


def cmd_status(args, ctx: Ctx) -> int:
    p = ctx.attach(layout.paths(_installed_root()))
    state = _read_state(p)
    if not state.get("current"):
        raise Refused(MSG.NOT_INSTALLED)
    try:
        fp = json.loads((p.reports / "current.json").read_text(encoding="utf-8")).get("fingerprint")
    except (OSError, ValueError, AttributeError):
        fp = None
    _say(MSG.STATUS_VERSION.format(version=state["current"]))
    _say(MSG.STATUS_PREVIOUS.format(previous=state.get("previous") or MSG.STATUS_NONE))
    _say(MSG.STATUS_FINGERPRINT.format(fingerprint=fp or MSG.STATUS_NO_FINGERPRINT))
    _say(MSG.STATUS_ROOT.format(root=p.root))
    _say(MSG.STATUS_DATA.format(data=p.data))
    return 0


COMMANDS = {"install": cmd_install, "update": cmd_update, "rollback": cmd_rollback, "start": cmd_start,
            "add-shortcuts": cmd_add_shortcuts, "status": cmd_status}


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ease_manager", description=MSG.HELP_DESCRIPTION)
    sub = ap.add_subparsers(dest="command", required=True, metavar="command")
    p_install = sub.add_parser("install", help=MSG.HELP_INSTALL)
    p_install.add_argument("--package", required=True, metavar="ZIP", help=MSG.HELP_PACKAGE_INSTALL)
    p_install.add_argument("--per-user", action="store_true", help=MSG.HELP_PER_USER)
    p_install.add_argument("--accept-reference-drift", action="store_true", help=MSG.HELP_ACCEPT_DRIFT)
    p_install.add_argument("--assets-from", metavar="FOLDER", help=MSG.HELP_ASSETS_FROM)
    p_update = sub.add_parser("update", help=MSG.HELP_UPDATE)
    p_update.add_argument("--package", metavar="ZIP", help=MSG.HELP_PACKAGE_UPDATE)
    p_update.add_argument("--pick", action="store_true", help=MSG.HELP_PICK)
    p_update.add_argument("--offline", action="store_true", help=MSG.HELP_OFFLINE)
    p_update.add_argument("--assets-from", metavar="FOLDER", help=MSG.HELP_ASSETS_FROM)
    sub.add_parser("rollback", help=MSG.HELP_ROLLBACK)
    sub.add_parser("start", help=MSG.HELP_START)
    p_icons = sub.add_parser("add-shortcuts", help=MSG.HELP_ADD_SHORTCUTS)
    p_icons.add_argument("--import-from", metavar="FOLDER", help=MSG.HELP_IMPORT_FROM)
    sub.add_parser("status", help=MSG.HELP_STATUS)
    return ap


def main(argv: list[str] | None = None, *, runner: Runner | None = None) -> int:
    """Run one command. Exit code: 0 ok, 1 refused / failed, 2 usage."""
    try:
        args = _parser().parse_args(argv)
    except SystemExit as e:                         # --help (0) or a usage error (2)
        return e.code if isinstance(e.code, int) else 2
    ctx = Ctx(runner or Runner(), args.command)
    try:
        return int(COMMANDS[args.command](args, ctx) or 0)
    except Refused as e:
        log.info("refused: %s", e.message)
        _say(e.message)
        return 1
    except KNOWN_ERRORS as e:
        details = getattr(e, "details", "")
        log.warning("%s: %s%s", type(e).__name__, e, f" | {details}" if details else "")
        _say(f"{e} {ctx.send()}" if ctx.log_file else str(e))
        return 1
    except KeyboardInterrupt:
        log.warning("interrupted by the user")
        _say(MSG.INTERRUPTED.format(outcome=MSG.NOTHING_CHANGED))
        return 1
    except Exception as e:                          # noqa: BLE001 — never show a traceback
        log.error("unexpected failure", exc_info=e)
        _say(MSG.UNEXPECTED.format(outcome="", send=ctx.send()))
        return 1
    finally:
        ctx.close()
