"""EASE manager CLI: install / update / rollback / start / add-shortcuts / status (stdlib only).

Everything runs on a SIMULATED Windows laptop in a temp folder (sys.platform faked to "win32";
EASE_ROOT, HOME, LOCALAPPDATA and UV point into the temp folder; the root path has spaces and
non-ASCII). A RecordingRunner plays uv (version / python install / venv / pip sync / pip check),
icacls, mklink (as a symlink), PowerShell (.lnk creation: a plain one-line -Command whose values
come from EASE_PS_* environment variables), verify_install.py and `golden_check.py --measure`
(scripted values per version); the shell's known folders (Desktop, Downloads, Documents) and the
Visual C++ runtime check are faked — nothing real is installed, nothing touches the network and
nothing touches port 7860 (port checks are monkeypatched). Every update runs with EASE_OFFLINE=1
unless a check asks for the online look, which then reads a file:// stand-in for the EASE GitHub
page (EASE_UPDATE_URL); any other URL fails as an unreachable network would, and is recorded.
Packages are built in-test with Task 1's sign_manifest and a test key.

  • install: state.json current = package version, launchers with quoted paths (one ( … ) block
    ending in `exit /b`; Update / Roll back / Add icons always pause, Start only on failure), the
    colleague hint names File Explorer's address bar, install report with an 8-char fingerprint, the Users-group grant, links,
    assets, manager copy, pinned key, desktop shortcuts, summer-copy import + old shortcut
    retired; re-run is idempotent; refused (nothing installed) when verify_install fails or the
    reference clip is > 1% off Kerun's reference (both numbers shown and logged) unless Kerun adds
    --accept-reference-drift (then recorded in the install report; a missing value never passes);
    the moving-brow clip is measured too and recorded as this laptop's baseline (brow_baseline;
    the fingerprint covers both clips), and its difference from the Mac reference, however large,
    is only logged (the console says it records this laptop's own values on that clip, not that it
    checks them against Kerun's reference); the fingerprint line promises the same fingerprint only
    for laptops of the same model;
    uv below 0.13.4 refused even if uv_min is lower; no Visual C++ x64 runtime → refused before any
    download; a long --per-user root gets a note about Windows' path limit, a non-ASCII one is
    refused (openSMILE takes its config path as ASCII).
  • update: picks by the version INSIDE the signed manifest (not file name, not date), in the
    Downloads folder Windows reports; refuses equal/older and the version rolled back from;
    ignores unsigned / foreign-key zips ("No EASE update found in Downloads", no user names in the
    log); refuses while EASE is open or still starting in any account; verify_install failure,
    gate failure (changed or missing value, named) → state unchanged; both versions measure both
    clips of the NEW package; a move on the brow clip alone (fixture_brow:face.tension_au) is
    refused, and a declared key excuses it on both clips; the current version is
    measured before any shared file changes (the fake measurement records the ffmpeg it saw);
    a declared change switches and is recorded; only changed environments are rebuilt; a raised
    uv_min is checked against the shared uv; unchanged launchers are not rewritten; an
    interrupted update finishes cleanly on re-run with no leftovers (a finished environment whose
    rename was blocked is kept, not rebuilt); an older EASE copy of this account holding the port
    → "close its window".
  • update looks on the EASE GitHub page first (feed.py's stable ease-latest.zip URL): a newer
    release is downloaded into the profile's EASE temp folder, checked with the pinned key, saved
    in Downloads as ease-<version>.zip (a damaged file of that name replaced, a valid one kept)
    and applied; the same or an older release → "up to date", nothing saved, no file picker; a zip
    not signed with the release key, or not a zip → refused and deleted, never in Downloads, and
    Downloads is searched as before; GitHub unreachable (retried) or an http:// URL → one plain
    line, Downloads searched as before; --offline, EASE_OFFLINE=1 and --package → no attempt; the
    version this laptop was rolled back from, newest on the page → not saved, not re-applied.
  • rollback toggles current/previous AND puts back the exact shared ffmpeg / models the target
    version was checked with (kept under shared/kept, works offline); a failed rollback leaves
    everything as it was; refused without a previous version or its manifest.
  • free space below the threshold → refused before any download; with every download blocked,
    install --assets-from takes the models / ffmpeg zip from a folder (renamed, nested copies,
    matched by size + SHA-256; a same-named file with other bytes is not used).
  • start: the app's environment holds exactly the planned variables (incl. PYTHONIOENCODING);
    holds a running lock while it runs; refused while busy.lock is held by another process; another
    account → exit 1; an older copy of this account → "close its window"; the EASE window closed
    mid-analysis → waits until the analysis is done (stale markers of a killed app cleared first);
    Ctrl+C mid-analysis → the same wait; a second start while this account's EASE is analysing
    (a marker with the port owner's PID) → refused, nothing stopped or started, the marker kept,
    while a stale marker of another PID does not block it; the app is started with stdin a pipe
    that ends when the manager lets go of it, EASE_STOP_WITH_MANAGER=1 and (Windows) no console
    window / its own process group; use-default-browser.txt → the default browser instead of Edge.
  • backward compatibility: a package made before the brow clip shipped (no fixture_brow /
    reference_brow) installs and updates on fixture.mp4 alone with the fingerprint older managers
    wrote — but only onto a version without the brow clip: once the installed version came with
    it, an update without it is refused before anything is unpacked or measured (nothing changed;
    the before/after check can never quietly fall back to fixture.mp4, where tension_au is 0); a
    version installed from one is updated to a package with the brow clip (the current version
    measures the new package's brow clip); a package naming only one of the two brow files is
    refused; the manager installed by the release before this change (git 2651b6d) accepts a
    package with the brow clip, restores its payload and gates it on fixture.mp4.
  • add-shortcuts: a Desktop Windows will not name → no icons in a guessed folder;
    --import-from imports an old copy outside the searched folders (and names it).

Run:  .venv-outcomes/bin/python test_manager_cli.py     (exit 0 = PASS, 1 = FAIL)
"""

import ast
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ease_manager import ed25519                 # noqa: E402
from ease_manager import envs as E               # noqa: E402
from ease_manager import fetch as FETCH          # noqa: E402
from ease_manager import gate as GATE            # noqa: E402
from ease_manager import layout as L             # noqa: E402
from ease_manager import manifest as M           # noqa: E402
from ease_manager import runner as R             # noqa: E402
from ease_manager import winsys as W             # noqa: E402

try:
    from ease_manager import cli as C            # noqa: E402
    from ease_manager import messages as MSG     # noqa: E402
except ImportError as _e:                        # TDD: the module does not exist yet
    print("── EASE manager: install / update / rollback / start / shortcuts ──")
    print(f"  ✗ FAIL ease_manager.cli and ease_manager.messages import ({_e})")
    print("\n0/1 checks passed")
    print("RESULT: FAIL ❌")
    sys.exit(1)

GiB = 1024 ** 3
PORT = "7999"                                     # never 7860 (a researcher's app may be on it)
NEW_MODULES = ("cli", "messages", "feed", "__main__")
LAUNCHERS = {"Start EASE.cmd": "start", "Update EASE.cmd": "update",
             "Roll back EASE.cmd": "rollback", "Add EASE to my desktop.cmd": "add-shortcuts"}
SHORTCUTS = ("Start EASE.lnk", "Update EASE.lnk", "Roll back EASE.lnk")
ENV_LOCKS = {"main": "requirements-main.lock", "face": "requirements-face.lock",
             "voice": "requirements-outcomes.lock"}
ENV_LINKS = {"main": ".venv", "face": ".venv-face", "voice": ".venv-outcomes"}
START_VARS = {"EASE_DATA_DIR", "EASE_TEMP_DIR", "EASE_VERSION", "EASE_INSTALL_REPORT", "EASE_PORT",
              "GRADIO_ANALYTICS_ENABLED", "PYTHONIOENCODING", "PATH"}
FIXTURE_BYTES = bytes(range(256)) * 8 + b"\x00fixture\xff"
BROW_BYTES = bytes(range(255, -1, -1)) * 8 + b"\x00moving brow\xff"
BASE_VALUES = {"face.AU01": 0.0, "face.AU12_mean": 0.4321, "voice.F0_mean_semitone": 29.5,
               "voice.loudness_mean": float("nan")}
# the moving-brow clip (golden/fixture_brow.mp4): the brow AUs / tension_au are non-zero on it
BROW_VALUES = {"face.AU01": 0.0269, "face.AU04": 0.0050, "face.tension_au": 0.0114,
               "voice.F0_mean_semitone": 23.68}
CHANGED_KEY = "voice.F0_mean_semitone"
BROW_KEY = "face.tension_au"                      # moves only on the brow clip (0 on fixture.mp4)


class SimulatedKill(BaseException):
    """The laptop went to sleep / the window was closed mid-step: nothing after it runs."""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fake_windows():
    return mock.patch.object(sys, "platform", "win32")


def fetch_ok(path: Path, entry: dict) -> bool:
    """Is the asset `entry` (size + SHA-256) at `path`?"""
    return path.is_file() and path.stat().st_size == entry["size"] and sha(path.read_bytes()) == entry["sha256"]


# ───────────────────────── packages ─────────────────────────

class Assets:
    """A local 'download server' (file:// URLs) for the OpenFace / MediaPipe / ffmpeg assets."""

    def __init__(self, folder: Path):
        folder.mkdir(parents=True)
        self.folder = folder
        self.entries = []
        for dest, data in (("models/openface/MTL_backbone.pth", b"openface backbone" * 50),
                           ("models/openface/Landmark_68.pkl", b"landmarks 68" * 40),
                           ("models/mediapipe/face_landmarker.task", b"mediapipe task" * 30)):
            src = folder / Path(dest).name
            src.write_bytes(data)
            self.entries.append({"name": Path(dest).name, "dest": dest, "url": src.as_uri(),
                                 "sha256": sha(data), "size": len(data), "platform": "any"})
        self.ffmpeg_exe = b"MZ fake ffmpeg"
        zpath = folder / "ffmpeg-7.1-essentials_build.zip"
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr("ffmpeg-7.1-essentials_build/bin/ffmpeg.exe", self.ffmpeg_exe)
            zf.writestr("ffmpeg-7.1-essentials_build/bin/ffprobe.exe", b"MZ fake ffprobe")
            zf.writestr("ffmpeg-7.1-essentials_build/README.txt", b"readme")
        data = zpath.read_bytes()
        self.entries.append({"name": "ffmpeg", "dest": f"ffmpeg/{zpath.name}", "url": zpath.as_uri(),
                             "sha256": sha(data), "size": len(data), "platform": "windows",
                             "extract": ["bin/ffmpeg.exe", "bin/ffprobe.exe"]})
        # a later release that ships a newer ffmpeg (a shared file an update replaces)
        self.ffmpeg_exe_new = b"MZ fake ffmpeg 7.2"
        znew = folder / "ffmpeg-7.2-essentials_build.zip"
        with zipfile.ZipFile(znew, "w") as zf:
            zf.writestr("ffmpeg-7.2-essentials_build/bin/ffmpeg.exe", self.ffmpeg_exe_new)
            zf.writestr("ffmpeg-7.2-essentials_build/bin/ffprobe.exe", b"MZ fake ffprobe 7.2")
        data = znew.read_bytes()
        self.ffmpeg_new_entry = {"name": "ffmpeg", "dest": f"ffmpeg/{znew.name}", "url": znew.as_uri(),
                                 "sha256": sha(data), "size": len(data), "platform": "windows",
                                 "extract": ["bin/ffmpeg.exe", "bin/ffprobe.exe"]}
        self.entries_new_ffmpeg = self.entries[:-1] + [self.ffmpeg_new_entry]
        # a later release whose OpenFace backbone changed (same fixed path, new bytes)
        self.model_old = (folder / "MTL_backbone.pth").read_bytes()
        self.model_new = b"openface backbone v2" * 50
        mnew = folder / "MTL_backbone-v2.pth"
        mnew.write_bytes(self.model_new)
        self.model_new_entry = {"name": "MTL_backbone.pth", "dest": "models/openface/MTL_backbone.pth",
                                "url": mnew.as_uri(), "sha256": sha(self.model_new),
                                "size": len(self.model_new), "platform": "any"}

    def for_package(self, *, new_ffmpeg: bool = False, new_model: bool = False) -> list:
        out = list(self.entries_new_ffmpeg if new_ffmpeg else self.entries)
        if new_model:
            out = [self.model_new_entry if e["dest"] == self.model_new_entry["dest"] else e for e in out]
        return out


def make_package(dest: Path, version: str, seed: bytes, pub: bytes, assets: Assets, *,
                 locks: dict | None = None, declared=(), embedded_pub: bytes | None = None,
                 new_ffmpeg: bool = False, new_model: bool = False, uv_min: str = "0.13.4",
                 brow: bool | str = True) -> Path:
    """brow: True ships the moving-brow clip + its reference (as make_release does now); False
    builds a package from before the brow clip shipped; "fixture-only" names fixture_brow but
    not reference_brow (a damaged manifest)."""
    files: dict[str, bytes] = {}
    for py in sorted((HERE / "ease_manager").glob("*.py")):
        files[f"ease_manager/{py.name}"] = py.read_bytes()
    files["ease_manager/release_pubkey.txt"] = M.format_public_key(embedded_pub or pub).encode()
    files["app.py"] = b"# EASE app (test stand-in)\n"
    files["verify_install.py"] = b"# verify_install (test stand-in)\n"
    files["golden_check.py"] = b"# golden_check (test stand-in)\n"
    for name, lockfile in ENV_LOCKS.items():
        files[lockfile] = (locks or {}).get(name, f"# {name} lock v1\nnumpy==2.0.0\n").encode()
    files["golden/fixture.mp4.b64"] = base64.b64encode(FIXTURE_BYTES) + b"\n"
    files["golden/reference_fixture.json"] = json.dumps(
        {"values": BASE_VALUES, "provenance": {}, "jitter": {}}).encode()
    files["RELEASE_NOTES.md"] = f"# EASE {version}\n".encode()
    payloads = {"golden/fixture.mp4": "golden/fixture.mp4.b64"}
    brow_fields = {}
    if brow:
        files["golden/fixture_brow.mp4.b64"] = base64.b64encode(BROW_BYTES) + b"\n"
        files["golden/reference_fixture_brow.json"] = json.dumps(
            {"values": BROW_VALUES, "provenance": {}, "jitter": {}}).encode()
        payloads["golden/fixture_brow.mp4"] = "golden/fixture_brow.mp4.b64"
        brow_fields = {"fixture_brow": "golden/fixture_brow.mp4", "reference_brow": "golden/reference_fixture_brow.json"}
        if brow == "fixture-only":
            del brow_fields["reference_brow"]
    manifest = {
        "format": 1, "app": "EASE", "version": version, "commit": "abc1234", "pipeline_epoch": "2026-10",
        "declared_changes": [{"key": k, "reason": "deliberate (test)"} for k in declared],
        "files": {n: sha(d) for n, d in files.items()},
        "payloads": payloads,
        "envs": dict(ENV_LOCKS),
        "assets": assets.for_package(new_ffmpeg=new_ffmpeg, new_model=new_model),
        "python": "3.11", "uv_min": uv_min,
        "fixture": "golden/fixture.mp4", "reference": "golden/reference_fixture.json",
        "release_notes": "RELEASE_NOTES.md", **brow_fields,
    }
    mbytes, sig = M.sign_manifest(manifest, seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("manifest.json", mbytes)
        zf.writestr("manifest.sig", sig)
        for n, d in files.items():
            zf.writestr(n, d)
    return dest


def manifest_fingerprint(zip_path: Path) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        return sha(zf.read("manifest.json"))[:8].upper()


# ───────────────────────── the simulated laptop ─────────────────────────

class Laptop:
    """One Windows laptop + one signed-in profile, all inside `base`."""

    def __init__(self, base: Path, user: str = "José Ramírez"):
        self.base = base
        self.root = base / "ProgramData é" / "EASE"
        self.uv_src = base / "uv-download" / "uv.exe"
        self.uv_src.parent.mkdir(parents=True, exist_ok=True)
        self.uv_src.write_bytes(b"MZ fake uv")
        self.values_by_version: dict[str, dict] = {}          # fixture.mp4
        self.brow_values_by_version: dict[str, dict] = {}     # fixture_brow.mp4
        self.verify_rc = 0
        self.uv_version = "0.13.6"
        self.find_outside = False                 # `uv python find` answers with an activated venv
        self.kill_on_sync: BaseException | None = None
        self.synced: list[str] = []
        # every `golden_check --measure`: (version measured, bytes of the shared ffmpeg.exe it saw)
        self.measured: list[tuple[str, bytes | None]] = []
        self.clips: list[tuple[str, str]] = []               # … and (version, clip file name)
        self.downloads_known: Path | None = None   # what Windows reports as the Downloads folder
        self.desktop_known = True                  # False: Windows will not say where the Desktop is
        self.vc_runtime = True                     # the Visual C++ x64 runtime is installed
        self.runner = R.RecordingRunner(default=self._play)
        self.set_user(user)

    # ── profile ──
    def set_user(self, user: str) -> None:
        self.home = self.base / "Users" / user
        self.desktop = self.home / "OneDrive - MGB" / "Desktop"
        self.downloads = self.home / "Downloads"
        self.local = self.home / "AppData" / "Local"
        for d in (self.desktop, self.downloads, self.local):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def p(self):
        return L.paths(self.root)

    def env(self, **extra):
        # "Update EASE" looks on the EASE GitHub page first: never here, unless a test asks for it
        # (EASE_OFFLINE="" and EASE_UPDATE_URL = a file:// stand-in for the page). Even then the
        # default URL points at a file that does not exist, so nothing can reach the network.
        values = {"EASE_ROOT": str(self.root), "HOME": str(self.home), "USERPROFILE": str(self.home),
                  "LOCALAPPDATA": str(self.local), "UV": str(self.uv_src), "EASE_PORT": PORT,
                  "EASE_NO_BROWSER": "1", "EASE_OFFLINE": "1",
                  "EASE_UPDATE_URL": (self.base / "no-github-here" / "ease-latest.zip").as_uri()}
        values.update(extra)
        return mock.patch.dict(os.environ, values)

    def known_folder(self, folder_id: str) -> Path | None:
        """The shell's known folders (SHGetKnownFolderPath) for this profile."""
        if folder_id == W.FOLDERID_DESKTOP:
            return self.desktop if self.desktop_known else None
        if folder_id == W.FOLDERID_DOWNLOADS:
            return self.downloads_known
        if folder_id == W.FOLDERID_DOCUMENTS:
            return self.home / "OneDrive - MGB" / "Documents"
        return None

    def run(self, *argv, **env_extra) -> tuple[int, str]:
        buf = io.StringIO()
        with self.env(**env_extra), fake_windows(), \
                mock.patch.object(W, "_known_folder", self.known_folder), \
                mock.patch.object(W, "vc_runtime_x64", lambda: self.vc_runtime), \
                contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = C.main([str(a) for a in argv], runner=self.runner)
        return rc, buf.getvalue()

    def state(self) -> dict:
        return L.read_state(self.p)

    def calls_since(self, n: int) -> list:
        return self.runner.calls[n:]

    # ── the programs the manager runs ──
    def _python_exe(self) -> Path:
        return self.p.python_dir / "cpython-3.11.15-windows-x86_64-none" / "python.exe"

    def _play(self, args, *, env=None, cwd=None, timeout=None):
        a = list(args)
        ok = subprocess.CompletedProcess(a, 0, "", "")
        if a[0] == str(self.p.uv_dir / "uv.exe"):
            sub = a[1]
            if sub == "--version":
                return subprocess.CompletedProcess(a, 0, f"uv {self.uv_version} (0f3e2a1 2026-10-01)\n", "")
            if sub == "python" and a[2] == "install":
                py = self._python_exe()
                py.parent.mkdir(parents=True, exist_ok=True)
                py.write_bytes(b"MZ fake python")
                return ok
            if sub == "python" and a[2] == "find":
                if self.find_outside:
                    venv_py = self.base / "Users" / "kerun-venv" / "Scripts" / "python.exe"
                    venv_py.parent.mkdir(parents=True, exist_ok=True)
                    venv_py.write_bytes(b"MZ someone's venv")
                    return subprocess.CompletedProcess(a, 0, str(venv_py) + "\n", "")
                return subprocess.CompletedProcess(a, 0, str(self._python_exe()) + "\n", "")
            if sub == "venv":
                target = Path(a[-1])
                py = E.env_python(target)
                py.parent.mkdir(parents=True)
                py.write_bytes(b"MZ fake venv python")
                (target / "pyvenv.cfg").write_text("home = x\n")
                return ok
            if sub == "pip":
                self.synced.append(Path(a[-1]).name)
                if self.kill_on_sync is not None:
                    raise self.kill_on_sync
                return ok
            return subprocess.CompletedProcess(a, 2, "", f"unexpected uv call {a}")
        if a[:4] == ["cmd", "/c", "mklink", "/J"]:
            os.symlink(a[5], a[4], target_is_directory=True)
            return subprocess.CompletedProcess(a, 0, f"Junction created for {a[4]}", "")
        if a[0] == "icacls":
            return subprocess.CompletedProcess(a, 0, "Successfully processed 1 files", "")
        if a[0] == "powershell":
            script = a[-1]                                      # -Command: one plain ASCII line
            if a[-2] != "-Command" or not script.isascii() or '"' in script or "\n" in script:
                return subprocess.CompletedProcess(a, 2, "", f"not a plain -Command script: {a}")
            if "CreateShortcut($env:EASE_PS_LNK)" in script and "$s.Save()" in script:
                lnk = Path(env["EASE_PS_LNK"])
                lnk.parent.mkdir(parents=True, exist_ok=True)
                lnk.write_text(json.dumps({"script": script, "values": env}), encoding="utf-8")
                return ok
            return ok                                           # e.g. reading old .lnk targets
        if len(a) >= 2 and a[1] == "verify_install.py":
            return subprocess.CompletedProcess(a, self.verify_rc, "RESULT: PASS" if not self.verify_rc
                                               else "RESULT: FAIL", "")
        if len(a) >= 2 and a[1] == "golden_check.py":
            out = Path(a[a.index("--json") + 1])
            version = Path(cwd).name.removesuffix(".installing")
            ffmpeg = self.p.ffmpeg / "ffmpeg.exe"
            self.measured.append((version, ffmpeg.read_bytes() if ffmpeg.is_file() else None))
            clip = Path(a[a.index("--measure") + 1]).name
            self.clips.append((version, clip))
            if clip == "fixture_brow.mp4":
                values = self.brow_values_by_version.get(version, BROW_VALUES)
            else:
                values = self.values_by_version.get(version, BASE_VALUES)
            out.write_text(json.dumps({"values": values, "provenance": {}}), encoding="utf-8")
            return subprocess.CompletedProcess(a, 0, f"measured {len(values)} values", "")
        return subprocess.CompletedProcess(a, 2, "", f"unexpected command {a}")


def leftovers(root: Path) -> list[str]:
    bad = []
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            if name.endswith((".part", ".building", ".installing", ".deleting", ".tmp")) \
                    or ".replaced-by-" in name or name in ("manager.new", "manager.old"):
                bad.append(os.path.relpath(os.path.join(dirpath, name), root))
        dirnames[:] = [d for d in dirnames if not os.path.islink(os.path.join(dirpath, d))]
    return bad


def entries(folder: Path) -> list[str]:
    return sorted(os.listdir(folder)) if folder.is_dir() else []


# Another process (another window / another account) holding one of the manager's locks:
#   busy    — an install / update / rollback in progress (busy.lock in the root);
#   running — a "Start EASE" whose app is starting up or running.
_HOLD_SRC = (
    "import sys\n"
    "from pathlib import Path\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "from ease_manager import cli, layout\n"
    "what, root = sys.argv[2], Path(sys.argv[3])\n"
    "if what == 'busy':\n"
    "    lock = cli._BusyLock(root / 'busy.lock')\n"
    "    ok = lock.acquire()\n"
    "else:\n"
    "    lock = cli._hold_running(layout.paths(root))\n"
    "    ok = lock is not None\n"
    "print('held' if ok else 'not held', flush=True)\n"
    "sys.stdin.read()\n"
)


def hold_in_child(what: str, root: Path) -> tuple[subprocess.Popen, bool]:
    proc = subprocess.Popen([sys.executable, "-c", _HOLD_SRC, str(HERE), what, str(root)],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
    return proc, proc.stdout.readline().strip() == "held"


def release_child(proc: subprocess.Popen, *, kill: bool = False) -> None:
    if kill:
        proc.kill()
    else:
        with contextlib.suppress(OSError):
            proc.stdin.close()
    proc.wait(timeout=60)
    with contextlib.suppress(OSError):
        proc.stdout.close()
    with contextlib.suppress(OSError):
        proc.stdin.close()


class FakeProc:
    """Stand-in for a Popen: the server or the Edge window."""

    def __init__(self, alive_polls: int = 0):
        self.terminated = False
        self.killed = False
        self._alive = alive_polls

    def poll(self):
        if self.terminated or self.killed:
            return 0
        if self._alive > 0:
            self._alive -= 1
            return None
        return None

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True


# ───────────────────────── the manager from before the brow clip ─────────────────────────

PRE_BROW_COMMIT = "2651b6d"       # the release candidate verified before the brow clip shipped

# Runs in a child Python: the pre-brow ease_manager (from git) is imported FIRST, so this test
# file's Laptop / make_package, imported next, drive that old manager (its modules are cached).
_OLD_MANAGER_SRC = r"""
import json, sys
from pathlib import Path
from unittest import mock
old_dir, here, work, seed_hex, pub_hex = sys.argv[1:6]
sys.path.insert(0, old_dir)
from ease_manager import cli, winsys
sys.path.insert(0, here)
import test_manager_cli as T
assert T.C is cli and T.W is winsys and Path(cli.__file__).parent == Path(old_dir) / "ease_manager"
work, seed, pub = Path(work), bytes.fromhex(seed_hex), bytes.fromhex(pub_hex)
assets = T.Assets(work / "server")
lap = T.Laptop(work / "laptop")
A, B = "2026.10.28.1", "2026.10.29.1"
zip_a = T.make_package(work / "built" / f"ease-{A}.zip", A, seed, pub, assets, brow=False)
zip_b = T.make_package(work / "built" / f"ease-{B}.zip", B, seed, pub, assets)
with mock.patch.object(winsys, "port_in_use", lambda port: False):
    rc1, out1 = lap.run("install", "--package", zip_a)
    rc2, out2 = lap.run("update", "--package", zip_b)
p = lap.p
brow = p.versions / B / "golden" / "fixture_brow.mp4"
mgr = p.manager / "ease_manager" / "cli.py"
print(json.dumps({
    "install_rc": rc1, "update_rc": rc2, "current": lap.state().get("current"), "clips": lap.clips,
    "brow_restored": brow.is_file() and brow.read_bytes() == T.BROW_BYTES,
    "new_manager": mgr.is_file() and "fixture_brow" in mgr.read_text(encoding="utf-8"),
    "old_manager_knew_brow": "fixture_brow" in Path(cli.__file__).read_text(encoding="utf-8"),
    "out": (out1 + out2)[-1500:]}))
"""


def _old_manager_update(work: Path, seed: bytes, pub: bytes) -> tuple[int, str]:
    """Install a pre-brow package and update to one with the brow clip, both with the manager of
    PRE_BROW_COMMIT (from git) on a simulated laptop. (exit code, output: last line is JSON)."""
    old_dir = work / "old"
    pkg_dir = old_dir / "ease_manager"
    pkg_dir.mkdir(parents=True)
    names = subprocess.run(["git", "-C", str(HERE), "ls-tree", "--name-only", PRE_BROW_COMMIT, "ease_manager/"],
                           capture_output=True, text=True, timeout=120)
    if names.returncode != 0 or not names.stdout.split():
        return 1, f"git ls-tree {PRE_BROW_COMMIT} failed: {names.stderr.strip()}"
    for rel in names.stdout.split():
        blob = subprocess.run(["git", "-C", str(HERE), "show", f"{PRE_BROW_COMMIT}:{rel}"],
                              capture_output=True, timeout=120)
        if blob.returncode != 0:
            return 1, f"git show {PRE_BROW_COMMIT}:{rel} failed"
        (old_dir / rel).write_bytes(blob.stdout)
    r = subprocess.run([sys.executable, "-c", _OLD_MANAGER_SRC, str(old_dir), str(HERE), str(work),
                        seed.hex(), pub.hex()], cwd=work, capture_output=True, text=True, encoding="utf-8",
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"), timeout=600)
    return r.returncode, r.stdout + ("" if r.returncode == 0 else r.stderr[-2000:])


# ───────────────────────── the checks ─────────────────────────

def main() -> int:
    # imported here, not at the top: the pre-brow manager check imports this file over an older
    # ease_manager that has no feed.py
    from ease_manager import feed as FEED
    checks: list[tuple[str, bool]] = []

    def check(name, cond, detail=""):
        checks.append((name + (f"   [{detail}]" if detail and not cond else ""), bool(cond)))

    tmp_ctx = tempfile.TemporaryDirectory()
    tmp = Path(tmp_ctx.name)
    seed, pub = ed25519.generate_keypair()
    fseed, fpub = ed25519.generate_keypair()            # someone else's key
    assets = Assets(tmp / "server")
    pkgs = tmp / "built"

    def pkg(version, **kw):
        return make_package(pkgs / f"ease-{version}.zip", version, seed, pub, assets, **kw)

    def put(laptop: Laptop, src: Path, name: str, mtime: float | None = None) -> Path:
        dst = laptop.downloads / name
        dst.write_bytes(src.read_bytes())
        if mtime is not None:
            os.utime(dst, (mtime, mtime))
        return dst

    # No real socket is ever probed: "is EASE open?" is answered here (tests that need a busy
    # port patch it again on top of this).
    no_port = mock.patch.object(W, "port_in_use", lambda port: False)
    no_port.start()
    # No download ever leaves this computer: file:// URLs (the local stand-ins) are opened as usual,
    # anything else is recorded and fails as an unreachable network would; retries do not wait.
    net_attempts: list[str] = []
    real_urlopen = FETCH._urlopen

    def offline_urlopen(req, timeout):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if url.startswith("file:"):
            return real_urlopen(req, timeout)
        net_attempts.append(url)
        raise urllib.error.URLError(TimeoutError("no network in tests"))
    no_net = mock.patch.object(FETCH, "_urlopen", offline_urlopen)
    no_net.start()
    no_wait = mock.patch.object(FETCH, "_sleep", lambda s: None)
    no_wait.start()
    try:
        # ───────────────────────── stdlib only, no shell ─────────────────────────
        for mod in NEW_MODULES:
            src = (HERE / "ease_manager" / f"{mod}.py").read_text(encoding="utf-8")
            tops = set()
            for node in ast.walk(ast.parse(src)):
                if isinstance(node, ast.Import):
                    tops |= {a.name.split(".")[0] for a in node.names}
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    tops.add(node.module.split(".")[0])
            foreign = sorted(t for t in tops if t not in sys.stdlib_module_names and t != "ease_manager")
            check(f"ease_manager/{mod}.py imports only the standard library {foreign or ''}", not foreign)
            check(f"ease_manager/{mod}.py never uses shell=True", "shell=True" not in src)
        texts = [v for k, v in vars(MSG).items() if k.isupper() and isinstance(v, str)]
        check("messages.py holds the user-facing strings (and they are plain ASCII for any console)",
              len(texts) >= 20 and all(t.isascii() for t in texts))

        # ───────────────────────── usage ─────────────────────────
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            check("unknown command → exit 2 (usage)", C.main(["bogus"], runner=R.RecordingRunner()) == 2)
            check("no command → exit 2 (usage)", C.main([], runner=R.RecordingRunner()) == 2)
        r = subprocess.run([sys.executable, "-m", "ease_manager", "--help"], cwd=HERE,
                           capture_output=True, text=True, timeout=120)
        check("python -m ease_manager --help → exit 0 and lists the commands",
              r.returncode == 0 and all(c in r.stdout for c in
                                        ("install", "update", "rollback", "start", "add-shortcuts", "status")),
              r.stderr[-300:])
        bare = Laptop(tmp / "bare")
        rc, out = bare.run("status")
        check("status before any install → exit 1, plain 'not installed' message",
              rc == 1 and "not installed" in out and "Traceback" not in out, out)

        # ───────────────────────── install ─────────────────────────
        lap = Laptop(tmp / "laptop1")
        summer = lap.downloads / "ease-affect-test"
        (summer / "runs").mkdir(parents=True)
        (summer / "app.py").write_text("# summer app\n")
        (summer / "face_bridge.py").write_text("# summer face\n")
        (summer / "runs" / "result-1.json").write_text('{"summer": 1}\n')
        an_hour_ago = time.time() - 3600                        # the summer copy is not running
        os.utime(summer / "runs" / "result-1.json", (an_hour_ago, an_hour_ago))
        old_cmd = lap.desktop / "EASE.cmd"
        old_cmd.write_text(f'@echo off\r\ncd /d "{summer}"\r\n.venv\\Scripts\\python app.py\r\n')

        A, B = "2026.10.28.1", "2026.10.29.1"
        built_a = pkg(A)
        zip_a = put(lap, built_a, f"ease-{A}.zip")
        n0 = len(lap.runner.calls)
        rc, out = lap.run("install", "--package", zip_a)
        p = lap.p
        st = lap.state()
        check("install → exit 0", rc == 0, out[-1500:])
        check("install → state.json current = package version, no previous",
              st.get("current") == A and st.get("previous") is None, st)
        check("install → state records the shared Python and uv",
              Path(st.get("python", "")).is_file() and p.python_dir in Path(st.get("python", "")).parents
              and Path(st.get("uv", "")) == p.uv_dir / "uv.exe" and (p.uv_dir / "uv.exe").is_file(), st)
        check("install → prints the package fingerprint (first 8 hex of manifest.json's SHA-256)",
              manifest_fingerprint(zip_a) in out, out[-800:])
        grant = ["icacls", str(lap.root), "/grant", "*S-1-5-32-545:(OI)(CI)M", "/T", "/C", "/Q"]
        check("install → Users-group Modify grant issued on the root", grant in lap.calls_since(n0))
        check("install → Python 3.11 installed into shared/python with uv's env kept in the root",
              any(c[1:3] == ["python", "install"] and "3.11" in c and c.env
                  and c.env.get("UV_PYTHON_INSTALL_DIR") == str(p.python_dir) for c in lap.calls_since(n0)))
        vdir = p.versions / A
        check("install → version folder holds the package (payload restored, .b64 removed)",
              (vdir / "app.py").is_file() and (vdir / "golden" / "fixture.mp4").read_bytes() == FIXTURE_BYTES
              and not (vdir / "golden" / "fixture.mp4.b64").exists())
        links_ok = all(L.is_link(vdir / link) and
                       Path(os.path.realpath(vdir / link)).parent == Path(os.path.realpath(p.envs))
                       and os.path.basename(os.path.realpath(vdir / link)).startswith(name + "-")
                       for name, link in ENV_LINKS.items())
        check("install → .venv / .venv-face / .venv-outcomes link to envs/<name>-<lockhash>", links_ok)
        check("install → weights → shared/models/openface, weights_mp → shared/models/mediapipe",
              L.is_link(vdir / "weights") and os.path.realpath(vdir / "weights") == os.path.realpath(p.models / "openface")
              and L.is_link(vdir / "weights_mp")
              and os.path.realpath(vdir / "weights_mp") == os.path.realpath(p.models / "mediapipe"))
        check("install → assets downloaded and verified into shared/ (ffmpeg extracted from its zip)",
              (p.models / "openface" / "MTL_backbone.pth").is_file()
              and (p.models / "mediapipe" / "face_landmarker.task").is_file()
              and (p.ffmpeg / "ffmpeg.exe").read_bytes() == assets.ffmpeg_exe and (p.ffmpeg / "ffprobe.exe").is_file())
        ver_calls = [c for c in lap.calls_since(n0) if len(c) > 1 and c[1] == "verify_install.py"]
        gate_calls = [c for c in lap.calls_since(n0) if len(c) > 1 and c[1] == "golden_check.py"]
        check("install → verify_install.py run once with the launch environment",
              len(ver_calls) == 1 and ver_calls[0].env and set(ver_calls[0].env) == START_VARS
              and ver_calls[0].env["EASE_VERSION"] == A)
        inst_a = vdir.with_name(A + ".installing")
        check("install → golden_check --measure run once on each package fixture: fixture.mp4, then the "
              "moving-brow fixture_brow.mp4",
              [c[2:4] for c in gate_calls] == [["--measure", str(inst_a / "golden" / "fixture.mp4")],
                                               ["--measure", str(inst_a / "golden" / "fixture_brow.mp4")]]
              and all(Path(c.cwd) == inst_a for c in gate_calls), [c[2:4] for c in gate_calls])
        report = json.loads((p.reports / "current.json").read_text())
        check("install → data/install_reports/current.json has an 8-char upper-case hex fingerprint",
              re.fullmatch(r"[0-9A-F]{8}", report.get("fingerprint", "")) is not None
              and report.get("kind") == "first-install" and report.get("version") == A, report)
        check("install → <version>.json report written too", (p.reports / f"{A}.json").is_file())
        check("install → the brow clip's values are this laptop's baseline in the report (brow_baseline), "
              "and the fingerprint covers both clips",
              report.get("brow_baseline") == BROW_VALUES
              and report.get("fingerprint") == GATE.fingerprint(GATE.combine(BASE_VALUES, BROW_VALUES))
              != GATE.fingerprint(BASE_VALUES) and "reference_drift" not in report, report)
        check("install → says it records this laptop's own values on the second clip (a moving face) — "
              "not that it checks that clip against Kerun's reference",
              MSG.STEP_MEASURE_BROW_FIRST in out and MSG.STEP_MEASURE_BROW not in out
              and "Kerun's reference" not in MSG.STEP_MEASURE_BROW_FIRST, out[-800:])
        check("install → the fingerprint line promises the same fingerprint only for laptops of the same model",
              MSG.INSTALL_FINGERPRINT.format(fingerprint=report.get("fingerprint")) in out
              and "same model on the same version" in MSG.INSTALL_FINGERPRINT
              and "all EASE laptops" not in MSG.INSTALL_FINGERPRINT, out[-800:])
        check("install → manager/ holds a runnable copy of ease_manager",
              (p.manager / "ease_manager" / "cli.py").is_file() and (p.manager / "ease_manager" / "__main__.py").is_file())
        pinned = (p.shared / "release_pubkey.txt")
        check("install → the release key is pinned in shared/release_pubkey.txt",
              pinned.is_file() and M.parse_public_key(pinned.read_text()) == pub)
        lnch_ok, lnch_detail = True, ""
        for name, command in LAUNCHERS.items():
            f = lap.root / name
            if not f.is_file():
                lnch_ok, lnch_detail = False, f"{name} missing"
                break
            text = f.read_bytes().decode("utf-8")
            py_line = [ln for ln in text.splitlines() if "-m ease_manager" in ln]
            tail = "if errorlevel 1 pause" if command == "start" else "pause"
            if not (py_line and re.match(r'^"[^"]+python\.exe" -m ease_manager ' + re.escape(command), py_line[0])
                    and re.search(r'^set "PYTHONPATH=[^"]*manager[^"]*"\r?$', text, re.M)
                    and f"\r\n{tail}\r\nexit /b\r\n" in text and "\r\n" in text):
                lnch_ok, lnch_detail = False, f"{name}: {text!r}"
                break
        check("install → the four launchers exist, run the shared Python with quoted paths; Start EASE "
              "pauses only on failure, Update / Roll back / Add icons always (so the result can be read)",
              lnch_ok, lnch_detail)
        # cmd.exe re-reads a running .cmd from a saved byte offset after each command, and an update
        # rewrites "Update EASE.cmd" while it runs. A parenthesised block is read whole before it runs;
        # ending it with `exit /b` means cmd never reads the (rewritten) file again. Inside a block,
        # %NAME% is expanded when the block is read, so only %~dp0 may appear there.
        blk_ok, blk_detail = True, ""
        for name in LAUNCHERS:
            lines = (lap.root / name).read_bytes().decode("utf-8").split("\r\n")
            try:
                start_i = lines.index("(")
                end_i = lines.index(")", start_i)
            except ValueError:
                blk_ok, blk_detail = False, f"{name}: no ( … ) block: {lines!r}"
                break
            block = lines[start_i + 1:end_i]
            after = [ln for ln in lines[end_i + 1:] if ln.strip()]
            if not (any("-m ease_manager" in ln for ln in block) and block and block[-1] == "exit /b"
                    and not after and "%" not in "\n".join(block).replace("%~dp0", "")):
                blk_ok, blk_detail = False, f"{name}: {lines!r}"
                break
        check("launchers: the commands run from one ( … ) block that ends with 'exit /b', so rewriting "
              "the file while it runs cannot run a fragment of it", blk_ok, blk_detail)
        check("install → this profile's desktop has Start / Update / Roll back EASE",
              all((lap.desktop / s).is_file() for s in SHORTCUTS), sorted(os.listdir(lap.desktop)))
        check("install → summer results imported into the shared results folder",
              (p.runs / "result-1.json").read_text() == '{"summer": 1}\n')
        check("install → old summer shortcut renamed, summer folder left in place",
              not old_cmd.exists() and (lap.desktop / "EASE (old summer version - don't use).cmd").is_file()
              and (summer / "runs" / "result-1.json").is_file())
        logs = sorted(p.logs.glob("manager-*.log"))
        log_text = "".join(f.read_text(encoding="utf-8") for f in logs)
        check("install → logged to logs/manager-YYYYMMDD.log (no user names in it)",
              len(logs) == 1 and re.fullmatch(r"manager-\d{8}\.log", logs[0].name) and log_text
              and "José" not in log_text and "Ramírez" not in log_text, [f.name for f in logs])
        check("install → no leftovers (.installing / .building / .part / .tmp)", not leftovers(lap.root),
              leftovers(lap.root))
        check("install → plain output, no traceback", "Traceback" not in out)
        check("install → tells colleagues to type the (hidden) EASE folder into File Explorer's address bar",
              f"type {lap.root} into the File Explorer address bar" in out, out[-600:])

        rc, out = lap.run("install", "--package", zip_a)
        check("install again with the same package → exit 0, 'already installed', nothing changed",
              rc == 0 and "already installed" in out and lap.state() == st, out[-500:])
        zip_b = pkg(B)
        rc, out = lap.run("install", "--package", zip_b)
        check("install over an existing install with another version → refused (use Update)",
              rc == 1 and "Update EASE" in out and lap.state() == st, out[-500:])

        rc, out = lap.run("status")
        check("status → version, previous, fingerprint and root",
              rc == 0 and A in out and report["fingerprint"] in out and str(lap.root) in out, out)

        # ───────────────────────── update: which zip ─────────────────────────
        for f in lap.downloads.glob("*.zip"):
            f.unlink()
        put(lap, make_package(tmp / "foreign" / "x.zip", "2026.11.30.1", fseed, fpub, assets),
            "ease-2026.11.30.1.zip")
        put(lap, make_package(tmp / "foreign" / "y.zip", "2026.12.30.1", fseed, fpub, assets,
                              embedded_pub=pub), "ease-2026.12.30.1.zip")
        (lap.downloads / "photos.zip").write_bytes(b"PK\x05\x06" + b"\x00" * 18)
        with zipfile.ZipFile(lap.downloads / "unsigned.zip", "w") as zf:
            zf.writestr("app.py", "print('hi')\n")
        rc, out = lap.run("update")
        check("update with only foreign-key / unsigned / junk zips → 'No EASE update found in Downloads'",
              rc == 1 and "No EASE update found in Downloads" in out and lap.state() == st, out[-500:])
        log_text = "".join(f.read_text(encoding="utf-8") for f in sorted(p.logs.glob("manager-*.log")))
        check("a refused update logs no user names or profile paths (the message shown has them)",
              "refused" in log_text and "José" not in log_text and "Ramírez" not in log_text
              and str(lap.home) in out, [ln for ln in log_text.splitlines() if "Jos" in ln][:3])

        put(lap, built_a, f"ease-{A}.zip")
        rc, out = lap.run("update")
        check("update when Downloads only has the installed version → refused, nothing changed",
              rc == 1 and A in out and lap.state() == st and not list(p.versions.glob("*.installing")), out[-500:])

        now = time.time()
        put(lap, zip_b, f"ease-{B} (1).zip", mtime=now - 3600)          # the newer version, older file
        put(lap, built_a, f"ease-{A}.zip", mtime=now)                   # the older version, newest file
        put(lap, pkg("2026.10.28.2"), "ease-2026.12.01.1.zip", mtime=now)   # name lies about version
        n0 = len(lap.runner.calls)
        launcher_ids = {n: (lap.root / n).stat().st_ino for n in LAUNCHERS}
        rc, out = lap.run("update")
        st = lap.state()
        check("update picks the highest version INSIDE the signed manifests (not name, not date)",
              rc == 0 and st.get("current") == B and st.get("previous") == A, out[-1500:])
        check("update leaves launchers whose content is unchanged alone (Update EASE.cmd is running)",
              {n: (lap.root / n).stat().st_ino for n in LAUNCHERS} == launcher_ids)
        check("update with unchanged lockfiles → no 'uv venv' call",
              not [c for c in lap.calls_since(n0) if len(c) > 1 and c[1] == "venv"])
        gate_calls = [c for c in lap.calls_since(n0) if len(c) > 1 and c[1] == "golden_check.py"]
        inst_b = p.versions / (B + ".installing")
        check("update measured the current AND the new version on both of the NEW package's clips "
              "(fixture.mp4, fixture_brow.mp4)",
              [(Path(c.cwd).name, c[3]) for c in gate_calls]
              == [(A, str(inst_b / "golden" / "fixture.mp4")), (A, str(inst_b / "golden" / "fixture_brow.mp4")),
                  (B + ".installing", str(inst_b / "golden" / "fixture.mp4")),
                  (B + ".installing", str(inst_b / "golden" / "fixture_brow.mp4"))],
              [(Path(c.cwd).name, c[3]) for c in gate_calls])
        report = json.loads((p.reports / "current.json").read_text())
        check("update → install report kind 'update' for the new version",
              report.get("version") == B and report.get("kind") == "update" and (p.reports / f"{B}.json").is_file())
        check("update → versions/ holds exactly current + previous",
              sorted(x.name for x in p.versions.iterdir()) == sorted([A, B]))
        check("update → manager/ refreshed, no manager.new / .installing left", not leftovers(lap.root),
              leftovers(lap.root))
        rc, out = lap.run("update", "--package", lap.downloads / "ease-2026.11.30.1.zip")
        check("update --package with a foreign-key zip → refused (not made with the EASE release key)",
              rc == 1 and "release key" in out and lap.state() == st, out[-400:])
        rc, out = lap.run("update", "--package", lap.downloads / f"ease-{A}.zip")
        check("update --package with an older version → refused, nothing changed",
              rc == 1 and lap.state() == st, out[-400:])

        # ───────────────────────── rollback ─────────────────────────
        rc, out = lap.run("rollback")
        st2 = lap.state()
        check("rollback → current/previous swapped",
              rc == 0 and st2.get("current") == A and st2.get("previous") == B, out[-500:])
        check("rollback → current.json describes the version now in use",
              json.loads((p.reports / "current.json").read_text()).get("version") == A)
        # Everyone saved B's zip from the email, so it is still in Downloads: Update EASE must not
        # quietly undo the rollback (Roll back EASE again is the way back to B).
        (lap.downloads / "ease-2026.12.01.1.zip").unlink()          # (2026.10.28.2, older than B)
        rc, out = lap.run("update")
        check("after a rollback, Update EASE does not re-apply the version rolled back from "
              "(points to Roll back EASE), nothing changed",
              rc == 1 and B in out and "Roll back EASE" in out and lap.state() == st2
              and not list(p.versions.glob("*.installing")), out[-500:])
        rc, out = lap.run("rollback")
        st2 = lap.state()
        check("rollback again → back to the newer version (toggles between the two kept versions)",
              rc == 0 and st2.get("current") == B and st2.get("previous") == A, out[-500:])

        # ───────────────────────── update refused while EASE is open ─────────────────────────
        D = "2026.10.30.1"
        put(lap, pkg(D), f"ease-{D}.zip")
        st = lap.state()
        with mock.patch.object(W, "port_in_use", lambda port: True):
            rc, out = lap.run("update")
            check("update while EASE is open (port in use) → refused with the other-account message",
                  rc == 1 and "EASE is open in another account on this laptop" in out
                  and lap.state() == st and not list(p.versions.glob("*.installing")), out[-500:])
            rc, out = lap.run("rollback")
            check("rollback while EASE is open → refused, nothing changed",
                  rc == 1 and "EASE is open in another account on this laptop" in out and lap.state() == st,
                  out[-500:])
        with mock.patch.object(W, "port_in_use", lambda port: True), \
                mock.patch.object(W, "port_holder", lambda port, runner, analysing=None: "this_account"):
            rc, out = lap.run("update")
            rc2, out2 = lap.run("rollback")
        check("update / rollback while an older EASE copy of this account holds the port → refused with "
              "'close its window', nothing changed",
              rc == 1 and rc2 == 1 and "older EASE copy" in out and "older EASE copy" in out2
              and lap.state() == st and not list(p.versions.glob("*.installing")), (out[-400:], out2[-400:]))
        # "Start EASE" in another account, still starting up (port not open yet): its running lock
        # alone must stop an update / rollback.
        holder, held = hold_in_child("running", lap.root)
        try:
            rc, out = lap.run("update")
            check("update while EASE is starting in another account (port not open yet) → refused, "
                  "nothing changed",
                  held and rc == 1 and "EASE is open in another account on this laptop" in out
                  and lap.state() == st and not list(p.versions.glob("*.installing")), out[-500:])
            rc, out = lap.run("rollback")
            check("rollback while EASE is starting in another account → refused, nothing changed",
                  rc == 1 and "EASE is open in another account on this laptop" in out and lap.state() == st,
                  out[-500:])
        finally:
            release_child(holder, kill=True)                 # that start was killed: its lock file stays
        check("a start that was killed leaves a lock file, but no lasting block (the stale file is removed)",
              entries(lap.root / "running") and not C._running_elsewhere(lap.p)
              and not entries(lap.root / "running"), entries(lap.root / "running"))

        # ───────────────────────── gate failure / declared change ─────────────────────────
        changed = dict(BASE_VALUES)
        changed[CHANGED_KEY] = 30.25
        lap.values_by_version[D] = changed
        rc, out = lap.run("update")
        check("gate failure → exit 1, message names the changed marker",
              rc == 1 and CHANGED_KEY in out and "Traceback" not in out, out[-800:])
        check("gate failure → state unchanged, .installing removed, versions unchanged",
              lap.state() == st and not list(p.versions.glob("*.installing"))
              and sorted(x.name for x in p.versions.iterdir()) == sorted([A, B]))
        check("gate failure → the message points to the log", str(p.logs) in out, out[-400:])

        lap.values_by_version[D] = dict(BASE_VALUES)
        lap.verify_rc = 1
        rc, out = lap.run("update")
        lap.verify_rc = 0
        check("update whose install check (verify_install.py) fails → refused, state unchanged, "
              "no .installing left",
              rc == 1 and "install check found a problem" in out and lap.state() == st
              and not list(p.versions.glob("*.installing"))
              and sorted(x.name for x in p.versions.iterdir()) == sorted([A, B]), out[-600:])

        lap.values_by_version[D] = {k: v for k, v in BASE_VALUES.items() if k != "face.AU01"}
        rc, out = lap.run("update")
        check("update whose new version no longer produces an existing value → refused, the message "
              "names it, state unchanged",
              rc == 1 and "no longer produces" in out and "face.AU01" in out and lap.state() == st
              and not list(p.versions.glob("*.installing")), out[-600:])
        (lap.downloads / f"ease-{D}.zip").unlink()

        D2 = "2026.10.30.2"
        lap.values_by_version[D2] = changed
        # this profile's Downloads is redirected (OneDrive): the zip is only there, not in ~/Downloads
        lap.downloads_known = lap.home / "OneDrive - MGB" / "Downloads"
        lap.downloads_known.mkdir(parents=True, exist_ok=True)
        (lap.downloads_known / f"ease-{D2}.zip").write_bytes(pkg(D2, declared=[CHANGED_KEY]).read_bytes())
        rc, out = lap.run("update")
        lap.downloads_known = None
        st = lap.state()
        report = json.loads((p.reports / "current.json").read_text())
        check("update looks in the Downloads folder Windows reports (here redirected to OneDrive)",
              rc == 0 and st.get("current") == D2, out[-800:])
        check("declared change → update switches", rc == 0 and st.get("current") == D2 and st.get("previous") == B,
              out[-800:])
        check("declared change → recorded in the install report (gate.declared_changed)",
              report.get("gate", {}).get("declared_changed") == [CHANGED_KEY], report)
        check("declared change → shown to the person updating", CHANGED_KEY in out)
        check("update → the version before previous is deleted",
              sorted(x.name for x in p.versions.iterdir()) == sorted([B, D2]))

        # ───────────────────────── only the changed environment is rebuilt ─────────────────────────
        F_ = "2026.10.31.1"
        lap.values_by_version[F_] = changed
        put(lap, pkg(F_, locks={"face": "# face lock v2\ntorch==2.12.1\n"}), f"ease-{F_}.zip")
        n0 = len(lap.runner.calls)
        rc, out = lap.run("update")
        venvs = [c for c in lap.calls_since(n0) if len(c) > 1 and c[1] == "venv"]
        check("changed face lock only → exactly one environment built (face)",
              rc == 0 and len(venvs) == 1 and os.path.basename(venvs[0][-1]).startswith("face-"),
              [c[-1] for c in venvs] or out[-800:])
        face_envs = sorted(x.name for x in p.envs.iterdir() if x.name.startswith("face-"))
        check("old face environment kept for the rollback version, new one used by the new version",
              len(face_envs) == 2 and os.path.basename(os.path.realpath(p.versions / F_ / ".venv-face")) in face_envs
              and os.path.basename(os.path.realpath(p.versions / D2 / ".venv-face")) in face_envs)

        # ───────────────────────── a refused update that replaced a shared file ─────────────────────────
        F2 = "2026.10.31.2"                       # ships a newer ffmpeg AND moves a marker (undeclared)
        st = lap.state()
        old_ffmpeg = (p.ffmpeg / "ffmpeg.exe").read_bytes()
        put(lap, pkg(F2, new_ffmpeg=True), f"ease-{F2}.zip")
        m0 = len(lap.measured)
        rc, out = lap.run("update")
        olds = [seen for v, seen in lap.measured[m0:] if v == st["current"]]
        news = [seen for v, seen in lap.measured[m0:] if v == F2]
        check("refused update that ships a new ffmpeg → state unchanged",
              rc == 1 and CHANGED_KEY in out and lap.state() == st, out[-600:])
        check("refused update → the current version's shared ffmpeg is put back, no backups left",
              (p.ffmpeg / "ffmpeg.exe").read_bytes() == old_ffmpeg == assets.ffmpeg_exe
              and not leftovers(lap.root), leftovers(lap.root))
        check("update measured the current version (both clips) before any shared file was replaced (it "
              "saw the old ffmpeg; the new version saw the new one)",
              olds == [assets.ffmpeg_exe] * 2 and news == [assets.ffmpeg_exe_new] * 2, (olds, news))
        (lap.downloads / f"ease-{F2}.zip").unlink()

        # ───────────────────────── interrupted update ─────────────────────────
        G = "2026.11.01.1"
        lap.values_by_version[G] = changed
        put(lap, pkg(G, locks={"main": "# main lock v2\ngradio==6.30.1\n"}), f"ease-{G}.zip")
        st = lap.state()
        lap.kill_on_sync = SimulatedKill("laptop went to sleep")
        killed = False
        try:
            lap.run("update")
        except SimulatedKill:
            killed = True
        lap.kill_on_sync = None
        check("interrupted update: the run stopped mid-environment-build", killed)
        check("interrupted update: state.json still points at the old, complete version", lap.state() == st)
        # what a hard kill (power / closed window) leaves behind, that no cleanup code got to remove:
        main_lock_hash = sha(b"# main lock v2\ngradio==6.30.1\n")[:12]
        stale_build = p.envs / f"main-{main_lock_hash}.building"
        (stale_build / "Lib").mkdir(parents=True, exist_ok=True)
        (stale_build / "Lib" / "half.py").write_text("half")
        stale_inst = p.versions / f"{G}.installing"
        stale_inst.mkdir(exist_ok=True)
        (stale_inst / "half.py").write_text("half")
        (p.models / "openface" / "MTL_backbone.pth.part").write_bytes(b"half a download")
        ffmpeg_ok = (p.ffmpeg / "ffmpeg.exe").read_bytes()
        (p.ffmpeg / f"ffmpeg.exe.replaced-by-{G}").write_bytes(ffmpeg_ok)
        (p.ffmpeg / "ffmpeg.exe").write_bytes(b"half-replaced ffmpeg")
        (p.root / "manager.new").mkdir(exist_ok=True)
        # a finished environment whose rename was blocked (Defender still scanning): kept, not rebuilt
        done_build = p.envs / "voice-0123456789ab.building"
        with fake_windows():
            done_py = E.env_python(done_build)
        done_py.parent.mkdir(parents=True)
        done_py.write_bytes(b"MZ fake venv python")
        (done_build / E.COMPLETE).write_text("0123456789ab\n", encoding="ascii")
        # the next manager run (here an update that is then refused as not newer) cleans up first
        rc, out = lap.run("update", "--package", built_a)
        check("after an interrupted update, the next run removes the unfinished version and environment",
              rc == 1 and lap.state() == st and not stale_inst.exists() and not stale_build.exists()
              and not (p.root / "manager.new").exists(), out[-400:])
        check("… but keeps a finished environment whose rename was blocked (only the rename is left)",
              done_build.is_dir() and done_py.is_file())
        check("after an interrupted update, a half-replaced shared file is put back for the current version",
              (p.ffmpeg / "ffmpeg.exe").read_bytes() == ffmpeg_ok
              and not (p.ffmpeg / f"ffmpeg.exe.replaced-by-{G}").exists())
        rc, out = lap.run("update")
        st = lap.state()
        check("interrupted update: re-running finishes cleanly", rc == 0 and st.get("current") == G, out[-800:])
        check("interrupted update: no .building / .installing / .part / backups left", not leftovers(lap.root),
              leftovers(lap.root))

        # ───────────────────────── an update that replaces a shared file ─────────────────────────
        G2 = "2026.11.01.2"
        lap.values_by_version[G2] = changed
        put(lap, pkg(G2, new_ffmpeg=True), f"ease-{G2}.zip")
        rc, out = lap.run("update")
        check("update that ships a new ffmpeg → switches; the new ffmpeg is in place, no backups left",
              rc == 0 and lap.state().get("current") == G2
              and (p.ffmpeg / "ffmpeg.exe").read_bytes() == assets.ffmpeg_exe_new and not leftovers(lap.root),
              out[-600:])

        # ───────────────────────── rollback puts back the shared files ─────────────────────────
        ffprobe_old, ffprobe_new = b"MZ fake ffprobe", b"MZ fake ffprobe 7.2"
        rc, out = lap.run("rollback")
        check("rollback after an update that shipped a new ffmpeg → the older version gets back the "
              "exact ffmpeg / ffprobe it was checked with",
              rc == 0 and lap.state().get("current") == G
              and (p.ffmpeg / "ffmpeg.exe").read_bytes() == assets.ffmpeg_exe
              and (p.ffmpeg / "ffprobe.exe").read_bytes() == ffprobe_old and not leftovers(lap.root),
              ((p.ffmpeg / "ffmpeg.exe").read_bytes(), out[-600:]))
        rc, out = lap.run("rollback")
        check("rolling forward again → the newer ffmpeg / ffprobe are back",
              rc == 0 and lap.state().get("current") == G2
              and (p.ffmpeg / "ffmpeg.exe").read_bytes() == assets.ffmpeg_exe_new
              and (p.ffmpeg / "ffprobe.exe").read_bytes() == ffprobe_new and not leftovers(lap.root), out[-600:])

        G3 = "2026.11.01.3"                       # replaces a model at its fixed path
        lap.values_by_version[G3] = changed
        model = p.models / "openface" / "MTL_backbone.pth"
        kept = p.shared / "kept"
        put(lap, pkg(G3, new_ffmpeg=True, new_model=True), f"ease-{G3}.zip")
        rc, out = lap.run("update")
        check("update that ships a changed model → switches, the new model is in place, the old one is "
              "kept (by SHA-256) for the version it can roll back to",
              rc == 0 and lap.state().get("current") == G3 and model.read_bytes() == assets.model_new
              and entries(kept) == [sha(assets.model_old)] and not leftovers(lap.root),
              (entries(kept), out[-600:]))
        server_model = assets.folder / "MTL_backbone.pth"                        # the old model
        offline = server_model.with_name(server_model.name + ".offline")
        server_model.rename(offline)              # no internet: the rollback must use the kept copy
        try:
            rc, out = lap.run("rollback")
        finally:
            offline.rename(server_model)
        check("rollback after a model change → the older version gets its own model back (from the "
              "kept copy, no download needed)",
              rc == 0 and lap.state().get("current") == G2 and model.read_bytes() == assets.model_old
              and (p.ffmpeg / "ffmpeg.exe").read_bytes() == assets.ffmpeg_exe_new and not leftovers(lap.root),
              out[-600:])
        check("… and the newer model is kept for rolling forward (only what the other kept version "
              "needs is kept)", entries(kept) == [sha(assets.model_new)], entries(kept))
        rc, out = lap.run("rollback")
        check("rolling forward again → the newer model is back",
              rc == 0 and lap.state().get("current") == G3 and model.read_bytes() == assets.model_new
              and entries(kept) == [sha(assets.model_old)] and not leftovers(lap.root), out[-600:])

        st = lap.state()
        with mock.patch.object(L, "write_state", side_effect=OSError(5, "Input/output error")):
            rc, out = lap.run("rollback")
        check("a rollback that fails before switching → refused, the current version's shared files "
              "are put back, nothing lost",
              rc == 1 and lap.state() == st and model.read_bytes() == assets.model_new
              and entries(kept) == [sha(assets.model_old)] and not leftovers(lap.root)
              and "Traceback" not in out, (entries(kept), leftovers(lap.root), out[-600:]))

        record = p.versions / st["previous"] / C.VERSION_MANIFEST
        saved = record.read_bytes() if record.is_file() else None
        with contextlib.suppress(FileNotFoundError):
            record.unlink()
        rc, out = lap.run("rollback")
        if saved is not None:
            record.write_bytes(saved)
        check("each version keeps the signed manifest it was installed from (its list of models and tools)",
              saved is not None and json.loads(saved).get("version") == st["previous"])
        check("rollback when the earlier version's list of models and tools is missing → refused with "
              "a plain reason, nothing changed",
              rc == 1 and lap.state() == st and model.read_bytes() == assets.model_new
              and "cannot tell which models and tools" in out and "Traceback" not in out, out[-600:])

        # a switch that was cut off after state.json changed, before the replaced file was filed away:
        # that file belongs to the version kept for rollback, so recovery keeps it (it is not spare)
        cut = model.with_name(f"{model.name}.replaced-by-{st['current']}")
        cut.write_bytes(b"model left by a cut-off switch")
        rc, out = lap.run("update", "--package", built_a)               # refused (older) after recovery
        check("recovery files a replaced file from a finished switch under shared/kept, not deleted",
              rc == 1 and not cut.exists() and (kept / sha(b"model left by a cut-off switch")).is_file()
              and model.read_bytes() == assets.model_new, entries(kept))

        # ───────────────────────── interrupted first install ─────────────────────────
        lap3 = Laptop(tmp / "laptop3", user="Ana")
        zip3 = put(lap3, built_a, f"ease-{A}.zip")
        lap3.kill_on_sync = SimulatedKill("window closed")
        try:
            lap3.run("install", "--package", zip3)
        except SimulatedKill:
            pass
        lap3.kill_on_sync = None
        check("interrupted first install: no state.json (never points at a half-installed version)",
              lap3.state() == {})
        (lap3.p.versions / f"{A}.installing").mkdir(parents=True, exist_ok=True)
        lap3.find_outside = True
        rc, out = lap3.run("install", "--package", zip3)
        check("interrupted first install: re-running finishes cleanly",
              rc == 0 and lap3.state().get("current") == A and not leftovers(lap3.root), out[-800:])
        check("install never records a Python outside the shared folder (e.g. an activated venv)",
              Path(lap3.state().get("python", "")) == lap3._python_exe(), lap3.state().get("python"))
        find_calls = [c for c in lap3.runner.calls if c[1:3] == ["python", "find"]]
        check("uv python find skips virtualenvs (--system --no-project); install adds nothing to the "
              "profile (--no-bin --no-registry)",
              find_calls and all("--system" in c and "--no-project" in c for c in find_calls)
              and all("--no-bin" in c and "--no-registry" in c
                      for c in lap3.runner.calls if c[1:3] == ["python", "install"]))

        # ───────────────────────── rollback without a previous version ─────────────────────────
        rc, out = lap3.run("rollback")
        check("rollback with no previous version → refused, nothing changed",
              rc == 1 and lap3.state().get("current") == A and "Traceback" not in out, out[-400:])

        # ───────────────────────── first install refused by its checks ─────────────────────────
        lap5 = Laptop(tmp / "laptop5")
        zip5 = put(lap5, built_a, f"ease-{A}.zip")
        lap5.verify_rc = 1
        rc, out = lap5.run("install", "--package", zip5)
        lap5.verify_rc = 0
        check("first install whose install check (verify_install.py) fails → refused, no state.json, "
              "nothing in versions/",
              rc == 1 and "install check found a problem" in out and lap5.state() == {}
              and not entries(lap5.p.versions), (entries(lap5.p.versions), out[-600:]))
        off = dict(BASE_VALUES)
        off["face.AU12_mean"] = BASE_VALUES["face.AU12_mean"] * 1.02          # 2% off Kerun's reference
        lap5.values_by_version[A] = off
        rc, out = lap5.run("install", "--package", zip5)
        check("first install whose reference-clip values are > 1% off Kerun's reference → refused, "
              "names the value, no state.json, nothing in versions/",
              rc == 1 and "face.AU12_mean" in out and lap5.state() == {} and not entries(lap5.p.versions),
              (entries(lap5.p.versions), out[-600:]))
        log5 = "".join(f.read_text(encoding="utf-8") for f in sorted(lap5.p.logs.glob("manager-*.log")))
        check("… shows Kerun both numbers (reference, this laptop, difference), logs them, and names the "
              "on-site option --accept-reference-drift",
              "face.AU12_mean: reference 0.4321, this laptop 0.440742" in out and "--accept-reference-drift" in out
              and "face.AU12_mean: reference 0.4321, this laptop 0.44074" in log5, out[-900:])
        lap6 = Laptop(tmp / "laptop6")
        zip6 = put(lap6, built_a, f"ease-{A}.zip")
        lap6.values_by_version[A] = off
        rc, out = lap6.run("install", "--package", zip6, "--accept-reference-drift")
        rep6 = json.loads((lap6.p.reports / "current.json").read_text()) if rc == 0 else {}
        drift6 = rep6.get("reference_drift", {}).get("face.AU12_mean", {})
        check("first install with --accept-reference-drift (Kerun, on site) → installs, says so, and the "
              "install report records the value with both numbers",
              rc == 0 and lap6.state().get("current") == A and "accepted" in out
              and list(rep6.get("reference_drift", {})) == ["face.AU12_mean"]
              and drift6.get("reference") == 0.4321 and abs(drift6.get("measured", 0) - off["face.AU12_mean"]) < 1e-12,
              (rep6, out[-800:]))
        lap7 = Laptop(tmp / "laptop7")
        zip7 = put(lap7, built_a, f"ease-{A}.zip")
        lap7.values_by_version[A] = {k: v for k, v in off.items() if k != "face.AU01"}
        rc, out = lap7.run("install", "--package", zip7, "--accept-reference-drift")
        check("--accept-reference-drift never accepts a value the laptop does not produce → refused, "
              "nothing installed",
              rc == 1 and "face.AU01" in out and "did not produce" in out and lap7.state() == {}
              and not entries(lap7.p.versions), out[-800:])

        # ───────────────────────── downloads blocked: --assets-from ─────────────────────────
        lap8 = Laptop(tmp / "laptop8")
        zip8 = put(lap8, built_a, f"ease-{A}.zip")
        rc, out = lap8.run("install", "--package", zip8, "--assets-from", lap8.base / "no such folder")
        check("install --assets-from a folder that does not exist → refused before anything runs",
              rc == 1 and "does not exist" in out and not lap8.runner.calls and lap8.state() == {}, out[-400:])
        carried = lap8.base / "USB stick é" / "EASE files"
        (carried / "old copy" / "weights").mkdir(parents=True)
        for f in assets.folder.iterdir():                     # renamed and nested: matched by hash
            (carried / "old copy" / "weights" / f"copy of {f.name}").write_bytes(f.read_bytes())
        task = next(e for e in assets.entries if e["dest"].endswith("face_landmarker.task"))
        (carried / "face_landmarker.task").write_bytes(b"x" * task["size"])     # same name + size, wrong bytes
        offline = assets.folder.with_name(assets.folder.name + ".offline")
        assets.folder.rename(offline)                         # every download URL is blocked
        try:
            rc, out = lap8.run("install", "--package", zip8, "--assets-from", carried)
        finally:
            offline.rename(assets.folder)
        p8 = lap8.p
        check("install --assets-from with every download blocked → installs from the hash-checked copies "
              "(a same-named file with other bytes is not used)",
              rc == 0 and lap8.state().get("current") == A
              and all(fetch_ok(p8.shared.joinpath(*e["dest"].split("/")), e) for e in assets.entries)
              and (p8.ffmpeg / "ffmpeg.exe").read_bytes() == assets.ffmpeg_exe
              and out.count("copied from") == len(assets.entries) and not leftovers(lap8.root), out[-900:])
        near = dict(BASE_VALUES)
        near["face.AU12_mean"] = BASE_VALUES["face.AU12_mean"] * 1.005        # within the 1% band
        lap5.values_by_version[A] = near
        rc, out = lap5.run("install", "--package", zip5)
        check("first install within golden_check's cross-machine tolerance (0.5%) → installs",
              rc == 0 and lap5.state().get("current") == A, out[-600:])

        # ───────────────────────── the moving-brow clip ─────────────────────────
        # first install: however far this laptop's brow-clip values are from the Mac reference, the
        # install goes ahead (Windows decoding moves small brow values by up to ~5 %); the difference
        # is logged, and the laptop's own values become its baseline
        lap11 = Laptop(tmp / "laptop11")
        zip11 = put(lap11, built_a, f"ease-{A}.zip")
        far = {k: v * 1.5 for k, v in BROW_VALUES.items() if k != "face.AU04"}   # 50 % off, AU04 missing
        lap11.brow_values_by_version[A] = far
        rc, out = lap11.run("install", "--package", zip11)
        rep11 = json.loads((lap11.p.reports / "current.json").read_text()) if rc == 0 else {}
        log11 = "".join(f.read_text(encoding="utf-8") for f in sorted(lap11.p.logs.glob("manager-*.log")))
        check("first install whose brow-clip values are 50 % off the Mac reference (one missing) → installs "
              "anyway: never blocking, nothing to accept, nothing shown as drift",
              rc == 0 and lap11.state().get("current") == A and "--accept-reference-drift" not in out
              and "differ from Kerun's reference" not in out and "reference_drift" not in rep11, out[-800:])
        check("… the laptop's own brow values are its baseline (brow_baseline) and in its fingerprint",
              rep11.get("brow_baseline") == far
              and rep11.get("fingerprint") == GATE.fingerprint(GATE.combine(BASE_VALUES, far)), rep11)
        check("… and the difference from the Mac reference is logged, with both numbers, plus the missing value",
              "moving-brow clip vs Kerun's Mac reference (logged only, never blocking" in log11
              and f"{BROW_KEY}: reference 0.0114, this laptop {far[BROW_KEY]!r}" in log11
              and "face.AU04: in the reference, not measured on this laptop" in log11,
              [ln for ln in log11.splitlines() if "brow" in ln][:5])

        # update: the brow clip is compared old-vs-new on this laptop, like fixture.mp4
        lap12 = Laptop(tmp / "laptop12")
        zip12 = put(lap12, built_a, f"ease-{A}.zip")
        rc, out = lap12.run("install", "--package", zip12)
        check("(laptop 12) install A → exit 0", rc == 0, out[-600:])
        p12 = lap12.p
        st12 = lap12.state()
        moved = dict(BROW_VALUES, **{BROW_KEY: BROW_VALUES[BROW_KEY] * 1.0001})      # tension_au, brow clip only
        V1 = "2026.10.28.2"
        lap12.brow_values_by_version[V1] = moved
        rc, out = lap12.run("update", "--package", pkg(V1))
        log12 = "".join(f.read_text(encoding="utf-8") for f in sorted(p12.logs.glob("manager-*.log")))
        check("update that moves tension_au on the brow clip only (fixture.mp4 unchanged: 0 there) → refused, "
              "the message names fixture_brow:face.tension_au, nothing changed",
              rc == 1 and "fixture_brow:" + BROW_KEY in out and "before/after check" in out
              and lap12.state() == st12 and sorted(x.name for x in p12.versions.iterdir()) == [A]
              and not leftovers(lap12.root), out[-800:])
        check("… the gate found exactly that change (log: changed=['fixture_brow:face.tension_au'])",
              f"changed=['fixture_brow:{BROW_KEY}']" in log12)
        V2 = "2026.10.28.3"
        lap12.brow_values_by_version[V2] = moved
        rc, out = lap12.run("update", "--package", pkg(V2, declared=[BROW_KEY]))
        rep12 = json.loads((p12.reports / "current.json").read_text())
        check("the same move, declared as face.tension_au → the declaration covers the brow clip: switches, "
              "recorded as declared_changed fixture_brow:face.tension_au",
              rc == 0 and lap12.state().get("current") == V2
              and rep12.get("gate", {}).get("declared_changed") == ["fixture_brow:" + BROW_KEY], out[-800:])
        check("… the update report holds the new version's brow values and their fingerprint",
              rep12.get("kind") == "update" and rep12.get("brow_baseline") == moved
              and rep12.get("fingerprint") == GATE.fingerprint(GATE.combine(BASE_VALUES, moved)), rep12)

        # backward compatibility: packages made before the brow clip shipped
        # V2 came with the brow clip: a newer package without it would be gated on fixture.mp4 alone
        # (tension_au is exactly 0 there), so the update is refused before anything is unpacked
        V3 = "2026.10.28.4"
        lap12.brow_values_by_version[V3] = moved
        n0, calls0, st_v2 = len(lap12.clips), len(lap12.runner.calls), lap12.state()
        rc, out = lap12.run("update", "--package", pkg(V3, brow=False))
        log12 = "".join(f.read_text(encoding="utf-8") for f in sorted(p12.logs.glob("manager-*.log")))
        check("update to a package without the brow clip while the installed version came with it → refused "
              "(names the moving-face clip), nothing unpacked, measured or changed",
              rc == 1 and MSG.UPDATE_DROPS_BROW.format(version=V3, current=V2) in out
              and lap12.state() == st_v2 and lap12.clips[n0:] == [] and len(lap12.runner.calls) == calls0
              and sorted(x.name for x in p12.versions.iterdir()) == sorted([A, V2])
              and json.loads((p12.reports / "current.json").read_text()).get("version") == V2
              and not leftovers(lap12.root), (lap12.clips[n0:], out[-600:]))
        check("… logged: refused, it ships no moving-brow clip but the installed version did",
              f"refused {V3}: it ships no moving-brow clip, but the installed {V2} did" in log12)

        # a laptop whose version never had the brow clip: packages without it are gated as before
        lap14 = Laptop(tmp / "laptop14")
        L1, L2, L3, L4 = "2026.10.28.10", "2026.10.28.11", "2026.10.28.12", "2026.10.28.13"
        rc, out = lap14.run("install", "--package", put(lap14, pkg(L1, brow=False), f"ease-{L1}.zip"))
        check("(laptop 14) install a package without the brow clip → exit 0", rc == 0, out[-600:])
        p14 = lap14.p
        n0 = len(lap14.clips)
        rc, out = lap14.run("update", "--package", pkg(L2, brow=False))
        rep14 = json.loads((p14.reports / "current.json").read_text())
        check("update without the brow clip from a version that never had it (an older release) → gated on "
              "fixture.mp4 alone (current and new version), switches",
              rc == 0 and lap14.state().get("current") == L2
              and lap14.clips[n0:] == [(L1, "fixture.mp4"), (L2, "fixture.mp4")],
              (lap14.clips[n0:], out[-600:]))
        check("… its report has no brow_baseline and the fixture-only fingerprint older managers wrote",
              "brow_baseline" not in rep14 and rep14.get("fingerprint") == GATE.fingerprint(BASE_VALUES), rep14)
        n0 = len(lap14.clips)
        rc, out = lap14.run("update", "--package", pkg(L3))
        calls = [c for c in lap14.runner.calls if len(c) > 1 and c[1] == "golden_check.py"][-4:]
        check("update from a version installed without the brow clip to one with it → the current version "
              "measures the NEW package's brow clip too, switches",
              rc == 0 and lap14.state().get("current") == L3
              and lap14.clips[n0:] == [(L2, "fixture.mp4"), (L2, "fixture_brow.mp4"),
                                       (L3, "fixture.mp4"), (L3, "fixture_brow.mp4")]
              and Path(calls[1].cwd) == p14.versions / L2
              and calls[1][3] == str(p14.versions / (L3 + ".installing") / "golden" / "fixture_brow.mp4")
              and not (p14.versions / L2 / "golden" / "fixture_brow.mp4").exists(),
              (lap14.clips[n0:], out[-600:]))
        check("… an update says it measures the second reference clip (no first-install wording)",
              out.count(MSG.STEP_MEASURE_BROW) == 2 and MSG.STEP_MEASURE_BROW_FIRST not in out, out[-800:])
        n0, st_l3 = len(lap14.clips), lap14.state()
        rc, out = lap14.run("update", "--package", pkg(L4, brow=False))
        check("… and from then on, a package without the brow clip is refused there too, nothing changed",
              rc == 1 and MSG.UPDATE_DROPS_BROW.format(version=L4, current=L3) in out
              and lap14.state() == st_l3 and lap14.clips[n0:] == [] and not leftovers(lap14.root), out[-600:])
        # a kept manifest that cannot be read cannot tell: the package is gated as before (logged)
        if (p14.versions / L3).is_dir():
            (p14.versions / L3 / ".ease-manifest.json").write_text("{not json", encoding="utf-8")
        L5 = "2026.10.28.14"
        n0 = len(lap14.clips)
        rc, out = lap14.run("update", "--package", pkg(L5, brow=False))
        log14 = "".join(f.read_text(encoding="utf-8") for f in sorted(p14.logs.glob("manager-*.log")))
        check("… unless the installed version's kept manifest is unreadable: then gated on fixture.mp4 as "
              "before, switches, and the log says why",
              rc == 0 and lap14.state().get("current") == L5
              and lap14.clips[n0:] == [(L3, "fixture.mp4"), (L5, "fixture.mp4")]
              and f"cannot tell whether it shipped the moving-brow clip, so {L5} is gated on fixture.mp4 alone"
              in log14, (lap14.clips[n0:], out[-600:]))

        lap13 = Laptop(tmp / "laptop13")
        half = put(lap13, pkg("2026.10.28.6", brow="fixture-only"), "ease-2026.10.28.6.zip")
        rc, out = lap13.run("install", "--package", half)
        check("a package that names the brow clip but not its reference → refused before anything is "
              "installed (\"its reference_brow file is missing\")",
              rc == 1 and "reference_brow file is missing" in out and lap13.state() == {}
              and not [c for c in lap13.runner.calls if c[1:2] == ["python"]], out[-500:])
        legacy = put(lap13, pkg("2026.10.28.7", brow=False), "ease-2026.10.28.7.zip")
        rc, out = lap13.run("install", "--package", legacy)
        rep13 = json.loads((lap13.p.reports / "current.json").read_text()) if rc == 0 else {}
        log13 = "".join(f.read_text(encoding="utf-8") for f in sorted(lap13.p.logs.glob("manager-*.log")))
        check("first install of a package without the brow clip → fixture.mp4 only, the fixture-only "
              "fingerprint, no brow_baseline (logged: ships no moving-brow clip)",
              rc == 0 and lap13.clips == [("2026.10.28.7", "fixture.mp4")]
              and rep13.get("fingerprint") == GATE.fingerprint(BASE_VALUES) and "brow_baseline" not in rep13
              and MSG.STEP_MEASURE_BROW not in out and "ships no moving-brow clip" in log13, (lap13.clips, out[-600:]))

        # the manager a laptop installed before this change (release candidate 2651b6d) runs the first
        # update to a package with the brow clip: it must accept it and gate it on fixture.mp4
        rc_old, old_out = _old_manager_update(tmp / "old-manager", seed, pub)
        old = json.loads(old_out.strip().splitlines()[-1]) if rc_old == 0 and old_out.strip() else {}
        check(f"the pre-brow manager (git {PRE_BROW_COMMIT}) installs a pre-brow package, then updates to a "
              "package with the brow clip: accepted, gated on fixture.mp4 by both versions, brow clip restored, "
              "the new manager installed",
              old.get("install_rc") == 0 and old.get("update_rc") == 0 and old.get("current") == "2026.10.29.1"
              and old.get("clips") == [["2026.10.28.1", "fixture.mp4"], ["2026.10.28.1", "fixture.mp4"],
                                       ["2026.10.29.1", "fixture.mp4"]]
              and old.get("brow_restored") and old.get("new_manager") and old.get("old_manager_knew_brow") is False,
              (rc_old, old_out[-1500:]))

        # ───────────────────────── Update EASE looks on the EASE GitHub page first ─────────────────────────
        # a file:// stand-in for https://github.com/.../releases/latest/download/ease-latest.zip
        page = tmp / "github stand-in" / "latest"
        page.mkdir(parents=True)
        feed_zip = page / "ease-latest.zip"
        online = {"EASE_OFFLINE": "", "EASE_UPDATE_URL": feed_zip.as_uri()}
        lap15 = Laptop(tmp / "laptop15")
        p15 = lap15.p
        utmp15 = lap15.local / "EASE" / "tmp"
        O1, O2, O3, O4, O5 = ("2026.11.10.1", "2026.11.11.1", "2026.11.12.1", "2026.11.13.1",
                              "2026.11.14.1")

        def downloads15() -> list[str]:
            return entries(lap15.downloads)

        def temp_left() -> list[str]:
            return [n for n in entries(utmp15) if n.startswith("ease-latest")]

        def log15() -> str:
            return "".join(f.read_text(encoding="utf-8") for f in sorted(p15.logs.glob("manager-*.log")))

        def publish(version: str, **kw) -> bytes:
            data = make_package(tmp / "github builds" / f"ease-{version}.zip", version, seed, pub, assets,
                                **kw).read_bytes()
            feed_zip.write_bytes(data)
            return data

        rc, out = lap15.run("install", "--package", put(lap15, pkg(O1), f"ease-{O1}.zip"))
        check("(laptop 15) install O1 → exit 0", rc == 0, out[-600:])
        for f in lap15.downloads.iterdir():
            f.unlink()

        # a newer release on the page: downloaded into the profile's temp folder, checked, saved in
        # Downloads as ease-<version>.zip (replacing a damaged file of that name), then applied
        o2 = publish(O2)
        (lap15.downloads / f"ease-{O2}.zip").write_bytes(b"PK half a download from an email")
        picked: list = []
        with mock.patch.object(C, "_pick_file", lambda folder: picked.append(folder) or (None, True)):
            rc, out = lap15.run("update", "--pick", **online)
        check("update with a newer release on the EASE GitHub page → says it looks online, downloads it, "
              "saves it in Downloads as ease-<version>.zip (a damaged file of that name replaced) and applies it",
              rc == 0 and lap15.state().get("current") == O2 and lap15.state().get("previous") == O1
              and MSG.ONLINE_CHECKING in out
              and MSG.ONLINE_DOWNLOADED.format(version=O2, name=f"ease-{O2}.zip") in out
              and MSG.UPDATE_FOUND.format(version=O2, name=f"ease-{O2}.zip") in out
              and (lap15.downloads / f"ease-{O2}.zip").read_bytes() == o2 and not picked, out[-1200:])
        check("… the page's address is the one in feed.py (github.com/onbiggerthingsB/ease/releases), named "
              "in the line shown",
              FEED.RELEASES_PAGE == "https://github.com/onbiggerthingsB/ease/releases"
              and FEED.LATEST_ZIP_URL == FEED.RELEASES_PAGE + "/latest/download/ease-latest.zip"
              and "github.com/onbiggerthingsB/ease/releases" in MSG.ONLINE_CHECKING)
        check("… it looks online before it checks Downloads",
              0 <= out.find(MSG.ONLINE_CHECKING) < out.find(MSG.STEP_CHECK_PACKAGE), out[-1200:])
        check("… nothing else is left in Downloads (no .part) or in this profile's EASE temp folder",
              downloads15() == [f"ease-{O2}.zip"] and not temp_left(), (downloads15(), temp_left()))
        check("… the log says what happened online (and names no user)",
              f"online: saved ease-{O2}.zip in Downloads (signature checked)" in log15()
              and "José" not in log15() and "Ramírez" not in log15())

        # the same release again (its zip is still in Downloads): up to date, no file picker
        before = (lap15.downloads / f"ease-{O2}.zip").stat()
        st15 = lap15.state()
        with mock.patch.object(C, "_pick_file", lambda folder: picked.append(folder) or (None, True)):
            rc, out = lap15.run("update", "--pick", **online)
        after = (lap15.downloads / f"ease-{O2}.zip").stat()
        check("update when the page's newest release is the installed version → 'up to date', nothing saved "
              "or changed, and no file picker (Update EASE runs with --pick)",
              rc == 1 and MSG.UP_TO_DATE.format(current=O2) in out and lap15.state() == st15
              and downloads15() == [f"ease-{O2}.zip"] and (before.st_ino, before.st_mtime_ns)
              == (after.st_ino, after.st_mtime_ns) and not picked and not temp_left()
              and MSG.ONLINE_DOWNLOADED.split("{")[0] not in out, out[-800:])
        publish(O1)
        (lap15.downloads / f"ease-{O2}.zip").unlink()
        rc, out = lap15.run("update", **online)
        check("update when the page's newest release is OLDER than the installed version → 'up to date', "
              "nothing saved in Downloads, the download deleted",
              rc == 1 and MSG.UP_TO_DATE.format(current=O2) in out and lap15.state() == st15
              and downloads15() == [] and not temp_left()
              and f"online: the newest release is {O1} and this laptop has {O2}; nothing saved" in log15(),
              out[-800:])

        # a newer zip on the page that is NOT signed with the release key (someone else's key, or one
        # changed after it was made): refused and deleted, never put in Downloads; Downloads is then
        # searched as before and the emailed zip there is applied
        put(lap15, pkg(O3), f"ease-{O3}.zip")
        feed_zip.write_bytes(make_package(tmp / "github builds" / "foreign.zip", O4, fseed, fpub, assets,
                                          embedded_pub=pub).read_bytes())    # signed with another key
        rc, out = lap15.run("update", **online)
        check("update when the page's zip is not signed with the release key → one plain 'could not check' "
              "line, the zip deleted (never saved in Downloads), and the Downloads search still applies the "
              "emailed update",
              rc == 0 and MSG.ONLINE_FAILED in out and lap15.state().get("current") == O3
              and f"ease-{O4}.zip" not in downloads15() and downloads15() == [f"ease-{O3}.zip"]
              and not temp_left() and "Traceback" not in out, (downloads15(), out[-1000:]))
        check("… logged as a warning: refused and deleted, nothing saved in Downloads",
              "WARNING" in log15() and "was refused and deleted (nothing saved in Downloads)" in log15())
        feed_zip.write_bytes(b"<html>GitHub is having a moment</html>")
        rc, out = lap15.run("update", **online)
        check("… the same for something that is not a zip at all (an error page): 'could not check', Downloads "
              "searched as before (here: nothing newer)",
              rc == 1 and MSG.ONLINE_FAILED in out and MSG.NOT_NEWER_DOWNLOADS.format(found=O3, current=O3) in out
              and downloads15() == [f"ease-{O3}.zip"] and not temp_left(), out[-800:])

        # GitHub cannot be reached (the default URL; the test's network stand-in fails every attempt):
        # retried like every download, then one plain line, and Downloads is searched unchanged
        put(lap15, pkg(O4), f"ease-{O4}.zip")
        n_net = len(net_attempts)
        rc, out = lap15.run("update", EASE_OFFLINE="", EASE_UPDATE_URL="")
        tried = net_attempts[n_net:]
        check("update when GitHub cannot be reached → it tried the stable URL "
              ".../releases/latest/download/ease-latest.zip (one retry: a blocked GitHub must not keep anyone waiting), says it could not check online, "
              "and the Downloads search still applies the update there",
              tried == [FEED.LATEST_ZIP_URL] * (FEED.ONLINE_RETRIES + 1) and MSG.ONLINE_FAILED in out
              and rc == 0 and lap15.state().get("current") == O4 and not temp_left()
              and "Traceback" not in out, (tried, out[-800:]))
        rc, out = lap15.run("update", EASE_OFFLINE="", EASE_UPDATE_URL="http://github.com/x/ease-latest.zip")
        check("… an http:// (not https) address is never used: 'could not check', Downloads searched "
              "(nothing newer there), no download attempted",
              rc == 1 and MSG.ONLINE_FAILED in out and MSG.NOT_NEWER_DOWNLOADS.format(found=O4, current=O4) in out
              and len(net_attempts) == n_net + FEED.ONLINE_RETRIES + 1, out[-600:])

        # --offline / EASE_OFFLINE=1: no attempt at all (a newer release IS on the page)
        publish(O5)
        fetched: list = []
        real_unpinned = FETCH.fetch_unpinned
        with mock.patch.object(FETCH, "fetch_unpinned",
                               lambda *a, **k: fetched.append(a) or real_unpinned(*a, **k)):
            rc, out = lap15.run("update", "--offline", **online)
            rc2, out2 = lap15.run("update", EASE_OFFLINE="1", EASE_UPDATE_URL=feed_zip.as_uri())
        check("update --offline and EASE_OFFLINE=1 → no online attempt at all (nothing downloaded, nothing "
              "said about GitHub); Downloads searched as before",
              rc == 1 and rc2 == 1 and not fetched and MSG.ONLINE_CHECKING not in out + out2
              and MSG.ONLINE_FAILED not in out + out2 and f"ease-{O5}.zip" not in downloads15()
              and lap15.state().get("current") == O4 and not temp_left()
              and "online check skipped (--offline)" in log15() and "online check skipped (EASE_OFFLINE=1)" in log15(),
              (out[-400:], out2[-400:]))
        rc, out = lap15.run("update", "--package", lap15.downloads / f"ease-{O3}.zip", **online)
        check("update --package <zip> never looks online (only that zip is considered)",
              rc == 1 and MSG.ONLINE_CHECKING not in out and f"ease-{O5}.zip" not in downloads15(), out[-400:])

        # the version this laptop was rolled back from is still the newest on the page: not re-applied
        rc, out = lap15.run("rollback")
        check("(laptop 15) rollback O4 → O3", rc == 0 and lap15.state().get("current") == O3, out[-400:])
        st15 = lap15.state()
        publish(O4)
        for f in lap15.downloads.iterdir():
            f.unlink()
        with mock.patch.object(C, "_pick_file", lambda folder: picked.append(folder) or (None, True)):
            rc, out = lap15.run("update", "--pick", **online)
        check("after a rollback, the page's newest release being the version rolled back from → not saved and "
              "not re-applied: the 'rolled back from' refusal (points to Roll back EASE), nothing changed, no "
              "file picker",
              rc == 1 and MSG.ROLLED_BACK_FROM.format(found=O4, current=O3) in out and lap15.state() == st15
              and downloads15() == [] and not picked and not temp_left(), out[-800:])
        put(lap15, pkg(O2), f"ease-{O2}.zip")                          # an older zip in Downloads
        rc, out = lap15.run("update", **online)
        check("… the same with only an older zip in Downloads",
              rc == 1 and MSG.ROLLED_BACK_FROM.format(found=O4, current=O3) in out and lap15.state() == st15
              and downloads15() == [f"ease-{O2}.zip"], out[-600:])
        publish(O5)
        rc, out = lap15.run("update", **online)
        check("… while a release newer than the rolled-back one on the page is downloaded and applied",
              rc == 0 and lap15.state().get("current") == O5 and lap15.state().get("previous") == O3
              and f"ease-{O5}.zip" in downloads15() and not temp_left(), out[-600:])

        # the page's newer release is already in Downloads (saved from Kerun's email): that file is
        # checked and kept as it is (not rewritten), and applied
        O6 = "2026.11.15.1"
        kept = put(lap15, pkg(O6), f"ease-{O6}.zip", mtime=1_000_000_000)
        before = kept.stat()
        publish(O6)
        rc, out = lap15.run("update", **online)
        check("update when the page's newer release is already in Downloads as a valid ease-<version>.zip "
              "→ that file is kept (not rewritten) and applied",
              rc == 0 and lap15.state().get("current") == O6 and kept.stat().st_mtime == 1_000_000_000
              and kept.stat().st_ino == before.st_ino and f"ease-{O6}.zip (checked) is already in "
              "Downloads; kept it" in log15() and not temp_left() and not leftovers(lap15.downloads),
              out[-600:])
        check("no test touched the network (only the 'GitHub cannot be reached' check reached the stand-in)",
              net_attempts == [FEED.LATEST_ZIP_URL] * (FEED.ONLINE_RETRIES + 1), net_attempts)

        # ───────────────────────── free space ─────────────────────────
        lap4 = Laptop(tmp / "laptop4")
        zip4 = put(lap4, built_a, f"ease-{A}.zip")
        with mock.patch.object(L, "free_bytes", lambda path: 3 * GiB):
            rc, out = lap4.run("install", "--package", zip4)
        check("first install with < 8 GB free → refused with a plain message",
              rc == 1 and "free" in out.lower() and "8 GB" in out, out[-400:])
        check("first install with < 8 GB free → nothing downloaded or installed",
              not lap4.runner.calls and not lap4.p.models.exists() and not lap4.p.uv_dir.exists()
              and lap4.state() == {})
        lap9 = Laptop(tmp / "laptop9")
        zip9 = put(lap9, built_a, f"ease-{A}.zip")
        lap9.vc_runtime = False
        rc, out = lap9.run("install", "--package", zip9)
        check("first install without the Visual C++ x64 runtime → refused before any download, with the "
              "aka.ms link", rc == 1 and "aka.ms/vs/17/release/vc_redist.x64.exe" in out and not lap9.runner.calls
              and not lap9.p.models.exists() and lap9.state() == {}, out[-400:])
        lap9.vc_runtime = True
        rc, out = lap9.run("install", "--package", zip9, "--per-user")
        check("install --per-user into a folder with non-ASCII letters (José's AppData) → refused before "
              "anything runs (openSMILE takes its config path as ASCII)",
              rc == 1 and "letters outside A-Z" in out and not lap9.runner.calls and lap9.state() == {}, out[-400:])
        lap10 = Laptop(tmp / "laptop10")
        lap10.root = lap10.base / "Users" / "Kerun Li" / "AppData" / "Local" / "EASE"   # ASCII, long
        zip10 = put(lap10, built_a, f"ease-{A}.zip")
        rc, out = lap10.run("install", "--package", zip10, "--per-user")
        check("install --per-user into a long folder path → installs, with a note about Windows' path limit; "
              "no Users-group grant",
              rc == 0 and "path is long" in out and len(str(lap10.root)) > C.PER_USER_ROOT_MAX
              and lap10.state().get("current") == A and not lap10.runner.find("icacls"), out[-600:])
        lap4.uv_version = "0.13.3"
        rc, out = lap4.run("install", "--package", zip4)
        check("first install with uv older than 0.13.4 → refused before Python / downloads",
              rc == 1 and "0.13.4" in out and lap4.state() == {} and not lap4.p.models.exists()
              and not [c for c in lap4.runner.calls if c[1:2] == ["python"]], out[-400:])
        low = make_package(tmp / "low-uv" / f"ease-{A}.zip", A, seed, pub, assets, uv_min="0.13.0")
        rc, out = lap4.run("install", "--package", low)
        check("a package whose uv_min is below 0.13.4 cannot lower EASE's own floor (GHSA-hq85-5cpj-mr62)",
              rc == 1 and "0.13.4" in out and lap4.state() == {} and not lap4.p.models.exists(), out[-400:])
        H = "2026.11.02.1"
        put(lap, pkg(H, locks={"main": "# main lock v3\ngradio==6.31.0\n"}), f"ease-{H}.zip")
        st = lap.state()
        n0 = len(lap.runner.calls)
        with mock.patch.object(L, "free_bytes", lambda path: 2 * GiB):
            rc, out = lap.run("update")
        check("update that must build an environment with < 4 GB free → refused before anything",
              rc == 1 and "4 GB" in out and lap.state() == st and not list(p.versions.glob("*.installing"))
              and not [c for c in lap.calls_since(n0) if len(c) > 1 and c[1] in ("venv", "pip")], out[-400:])
        (lap.downloads / f"ease-{H}.zip").unlink()
        H2 = "2026.11.02.2"
        put(lap, pkg(H2, locks={"main": "# main lock v3\ngradio==6.31.0\n"}, uv_min="0.14.0"), f"ease-{H2}.zip")
        n0 = len(lap.runner.calls)
        rc, out = lap.run("update")
        check("update that needs a newer uv than the laptop's shared uv (0.13.6 < 0.14.0) → refused before "
              "anything is built or downloaded, nothing changed",
              rc == 1 and "0.14.0" in out and "0.13.6" in out and lap.state() == st
              and not list(p.versions.glob("*.installing"))
              and not [c for c in lap.calls_since(n0) if len(c) > 1 and c[1] in ("venv", "pip")], out[-400:])
        (lap.downloads / f"ease-{H2}.zip").unlink()

        # ───────────────────────── start ─────────────────────────
        spawned = []
        server = FakeProc()
        edge = FakeProc()
        windows = []
        lock_while_running = []

        def fake_spawn(args, env, cwd, log_path):
            spawned.append((list(args), dict(env), Path(cwd), Path(log_path)))
            lock_while_running.append(C._running_elsewhere(lap.p))
            return server

        def fake_window(url, profile_dir, runner):
            windows.append((url, Path(profile_dir)))
            return edge

        cur = lap.state()["current"]
        with mock.patch.object(C, "_spawn", fake_spawn), \
                mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "none"), \
                mock.patch.object(W, "port_in_use", lambda port: True), \
                mock.patch.object(W, "open_app_window", fake_window), \
                mock.patch.object(C, "EDGE_HANDOFF_S", 0.0):
            rc, out = lap.run("start", EASE_NO_BROWSER="0")
        check("start → exit 0", rc == 0, out[-800:])
        args, env, cwd, log_path = spawned[0] if spawned else ([], {}, Path(), Path())
        with fake_windows():
            want_py = str(E.env_python(p.versions / cur / ".venv"))       # …\Scripts\python.exe
        check("start → runs versions/<current>/.venv python app.py in the version folder",
              args == [want_py, "app.py"] and cwd == p.versions / cur, (args, cwd))
        check("start → the app's environment holds exactly the planned variables",
              set(env) == START_VARS, sorted(env))
        check("start → variable values (shared data, per-user temp, version, report, port, no analytics, "
              "UTF-8 output)",
              env.get("EASE_DATA_DIR") == str(p.data)
              and env.get("EASE_TEMP_DIR") == str(lap.local / "EASE" / "tmp")
              and env.get("EASE_VERSION") == cur
              and env.get("EASE_INSTALL_REPORT") == str(p.reports / "current.json")
              and env.get("EASE_PORT") == PORT and env.get("GRADIO_ANALYTICS_ENABLED") == "False"
              and env.get("PYTHONIOENCODING") == "utf-8"
              and env.get("PATH", "").startswith(str(p.ffmpeg) + os.pathsep), env)
        check("start → the app's own output goes to the per-user folder, not the shared logs",
              lap.local / "EASE" in log_path.parents, log_path)
        check("start → Edge app window opened on the app URL with the per-user Edge profile",
              windows == [(f"http://127.0.0.1:{PORT}/?__theme=light", lap.local / "EASE" / "edge")], windows)
        check("start → the server is stopped when the window closes", server.terminated or server.killed)
        check("start holds a 'running' lock while the app starts and runs (update / rollback see it), "
              "and gives it back when EASE stops",
              lock_while_running == [True] and not C._running_elsewhere(lap.p)
              and not entries(lap.root / "running"), (lock_while_running, entries(lap.root / "running")))

        spawned.clear()
        holder, held = hold_in_child("busy", lap.root)
        try:
            with mock.patch.object(C, "_spawn", fake_spawn), \
                    mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "none"):
                rc, out = lap.run("start")
        finally:
            release_child(holder)
        check("start while an install / update holds busy.lock (another process) → refused, nothing "
              "started, no running lock left behind",
              held and rc == 1 and "being installed or updated" in out and not spawned
              and not entries(lap.root / "running"), out[-400:])

        spawned.clear()
        with mock.patch.object(C, "_spawn", fake_spawn), \
                mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "other_account"):
            rc, out = lap.run("start")
        check("start while EASE is open in another account → exit 1, plain message, nothing started",
              rc == 1 and "EASE is open in another account on this laptop" in out and not spawned, out[-400:])

        # the EASE window is closed while an analysis runs: EASE waits for it to finish first
        utmp = lap.local / "EASE" / "tmp"
        utmp.mkdir(parents=True, exist_ok=True)
        stale_marker = utmp / "analysing-999-deadbeef"           # left by an app that was killed
        stale_marker.touch()
        order: list = []
        busy_server = FakeProc()

        def term():
            order.append(("stopped", sorted(m.name for m in utmp.glob("analysing-*"))))
            busy_server.terminated = True
        busy_server.terminate = term

        class ClosedMidAnalysis(FakeProc):
            def wait(self, timeout=None):
                order.append(("window closed; stale marker left", stale_marker.exists()))
                (utmp / "analysing-4242-0a1b2c3d").touch()      # app.py: an analysis is running
                return 0

        def analysis_ends(_seconds):
            order.append("waiting")
            for m in utmp.glob("analysing-*"):
                m.unlink()
        shown: list = []
        with mock.patch.object(C, "_spawn", lambda *a, **k: busy_server), \
                mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "none"), \
                mock.patch.object(W, "port_in_use", lambda port: True), \
                mock.patch.object(W, "open_app_window", lambda url, d, r: ClosedMidAnalysis()), \
                mock.patch.object(W, "minimize_console", lambda: shown.append("minimised")), \
                mock.patch.object(W, "restore_console", lambda: shown.append("restored")), \
                mock.patch.object(C, "_sleep", analysis_ends), mock.patch.object(C, "EDGE_HANDOFF_S", 0.0):
            rc, out = lap.run("start", EASE_NO_BROWSER="0")
        check("start → a stale 'analysing' marker (killed app) is cleared before the app starts",
              order[:1] == [("window closed; stale marker left", False)], order)
        check("start → EASE's window closed mid-analysis: 'finishing an analysis' shown, the console brought "
              "back, and the app is stopped only once the analysis is done",
              rc == 0 and order[1:] == ["waiting", ("stopped", [])] and MSG.FINISHING in out
              and shown == ["minimised", "restored"], (order, shown, out[-600:]))
        check("start → says to keep this window open, and the console is minimised once EASE's window is open",
              MSG.WINDOW_OPEN in out and "Keep this window open" in out, out[-600:])

        # EASE_BROWSER=default / use-default-browser.txt in the root: no Edge app window
        flag = lap.root / "use-default-browser.txt"
        flag.write_text("", encoding="utf-8")
        opened: list = []
        edge_used: list = []
        try:
            with mock.patch.object(C, "_spawn", lambda *a, **k: FakeProc()), \
                    mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "none"), \
                    mock.patch.object(W, "port_in_use", lambda port: True), \
                    mock.patch.object(W, "open_app_window", lambda *a: edge_used.append(a)), \
                    mock.patch.object(C.webbrowser, "open", opened.append):
                rc, out = lap.run("start", EASE_NO_BROWSER="0")
        finally:
            flag.unlink()
        check("start with use-default-browser.txt in the root → the default browser, no Edge app window; "
              "'keep this window open' + 'close this window to stop EASE'",
              rc == 0 and not edge_used and opened == [f"http://127.0.0.1:{PORT}/?__theme=light"] and MSG.KEEP_OPEN in out
              and MSG.CLOSE_TO_STOP in out, out[-600:])

        # a second "Start EASE" while this account's EASE is still analysing (its window was closed
        # and it is finishing, or EASE was opened twice): never stopped — the result would be lost
        asked: list = []

        def stale_server(port, runner, analysing=None):       # as winsys: the owner's PID is asked
            asked.append(4242)
            return "analysing" if analysing is not None and analysing(4242) else "stopped"
        live = utmp / "analysing-4242-0f0f0f0f"                # app.py (PID 4242) is analysing
        live.touch()
        spawned.clear()
        with mock.patch.object(C, "_spawn", fake_spawn), mock.patch.object(W, "stop_stale_server", stale_server):
            rc, out = lap.run("start")
        check("start while this account's EASE is analysing (a marker with the port owner's PID) → exit 1, "
              "'still finishing an analysis', nothing stopped or started, the marker kept",
              rc == 1 and MSG.START_STILL_ANALYSING in out and asked == [4242] and not spawned
              and live.exists() and MSG.START_STOPPED_OLD not in out, out[-400:])
        live.unlink(missing_ok=True)
        (utmp / "analysing-999-deadbeef").touch()               # a killed app's: another PID
        with mock.patch.object(C, "_spawn", fake_spawn), mock.patch.object(W, "stop_stale_server", stale_server), \
                mock.patch.object(W, "port_in_use", lambda port: True):
            rc, out = lap.run("start", EASE_NO_BROWSER="1")
        check("start: a stale marker of another PID does not block it → the old EASE is stopped, EASE starts, "
              "the stale marker is cleared",
              rc == 0 and len(spawned) == 1 and MSG.START_STOPPED_OLD in out
              and not list(utmp.glob("analysing-*")), out[-400:])

        # Ctrl+C in the manager's window mid-analysis (on Windows it no longer reaches the app):
        # the analysis finishes first, as when EASE's window is closed
        order.clear()
        ctrl_c_server = FakeProc()

        def ctrl_c_term():
            order.append(("stopped", sorted(m.name for m in utmp.glob("analysing-*"))))
            ctrl_c_server.terminated = True
        ctrl_c_server.terminate = ctrl_c_term

        def ctrl_c_wait(timeout=None):
            if ctrl_c_server.terminated:                        # _stop waiting for it to end
                return 0
            (utmp / "analysing-4242-1a2b3c4d").touch()
            raise KeyboardInterrupt
        ctrl_c_server.wait = ctrl_c_wait
        with mock.patch.object(C, "_spawn", lambda *a, **k: ctrl_c_server), \
                mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "none"), \
                mock.patch.object(W, "port_in_use", lambda port: True), \
                mock.patch.object(W, "restore_console", lambda: None), \
                mock.patch.object(C, "_sleep", analysis_ends):
            rc, out = lap.run("start", EASE_NO_BROWSER="1")
        check("start → Ctrl+C mid-analysis: 'finishing an analysis' shown, the app stopped only once the "
              "analysis is done", rc == 0 and order == ["waiting", ("stopped", [])] and MSG.FINISHING in out,
              (order, out[-400:]))

        # how the app is started: stdin a pipe only the manager holds, EASE_STOP_WITH_MANAGER=1, and
        # on Windows no console window of the manager's (closing it must not kill the app) + its own group
        child = ("import os, sys; print('stop-with-manager=' + os.environ.get('EASE_STOP_WITH_MANAGER', '')); "
                 "sys.stdout.flush(); data = sys.stdin.buffer.read(); print('stdin ended, %d bytes' % len(data))")
        spawn_log = tmp / "spawn" / "app-last.log"
        real = C._spawn([sys.executable, "-c", child], {"EASE_PORT": PORT}, tmp, spawn_log)
        try:
            alive = real.poll() is None
            if real.stdin is not None:
                real.stdin.close()                              # the manager is gone
            real.wait(timeout=30)
        finally:
            if real.poll() is None:
                real.kill()
        text = spawn_log.read_text(encoding="utf-8", errors="replace")
        check("_spawn → the app's stdin is a pipe that ends when the manager lets go of it, and "
              "EASE_STOP_WITH_MANAGER=1 is set",
              alive and real.returncode == 0 and "stop-with-manager=1" in text and "stdin ended, 0 bytes" in text,
              text)
        popen_kw: dict = {}
        with mock.patch.object(C.subprocess, "Popen", lambda *a, **k: popen_kw.update(k) or FakeProc()), \
                mock.patch.object(C, "_app_creationflags", lambda windows=None: 0x08000200):
            C._spawn(["python", "app.py"], {}, tmp, spawn_log)
        check("_spawn → Windows: no console window shared with the manager, a process group of its own "
              "(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP); elsewhere no flags",
              C._app_creationflags(windows=True) == 0x08000000 | 0x00000200
              and C._app_creationflags(windows=False) == 0
              and popen_kw.get("creationflags") == 0x08000200 and popen_kw.get("stdin") == subprocess.PIPE,
              (popen_kw, C._app_creationflags(windows=True)))

        spawned.clear()
        with mock.patch.object(C, "_spawn", fake_spawn), \
                mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "this_account"):
            rc, out = lap.run("start")
        check("start while an older EASE copy of this account holds the port → exit 1, 'close its window' "
              "(not 'another account'), nothing started",
              rc == 1 and "older EASE copy" in out and "another account" not in out and not spawned, out[-400:])

        dead = FakeProc()
        dead.poll = lambda: 1
        with mock.patch.object(C, "_spawn", lambda *a, **k: dead), \
                mock.patch.object(W, "stop_stale_server", lambda port, runner, analysing=None: "none"), \
                mock.patch.object(W, "port_in_use", lambda port: False):
            rc, out = lap.run("start")
        check("start when the app exits before it is ready → exit 1, plain message",
              rc == 1 and "Traceback" not in out and "did not start" in out, out[-400:])

        # ───────────────────────── a colleague adds the icons ─────────────────────────
        lap.set_user("Bea Núñez")
        lap.desktop_known = False                        # Windows will not say where the Desktop is
        rc, out = lap.run("add-shortcuts")
        lap.desktop_known = True
        made = [f for f in lap.home.rglob("*.lnk")]
        check("add-shortcuts when Windows will not name the Desktop → exit 1, 'could not add its icons', no "
              "icons put in a guessed folder",
              rc == 1 and "could not add its icons" in out and not made, (made, out[-400:]))
        old_c = lap.base / "C drive" / "ease-affect-test"     # outside the profile: not found by itself
        (old_c / "runs" / "P07_pre").mkdir(parents=True)
        (old_c / "runs" / "P07_pre" / "result-c.json").write_text('{"c": 1}\n')
        os.utime(old_c / "runs" / "P07_pre" / "result-c.json", (an_hour_ago, an_hour_ago))
        rc, out = lap.run("add-shortcuts", "--import-from", old_c)
        check("add-shortcuts --import-from <old copy> → its results imported, the source folder named",
              rc == 0 and (p.runs / "P07_pre" / "result-c.json").read_text() == '{"c": 1}\n'
              and f"from the old copy in {old_c}" in out, out[-600:])
        rc, out = lap.run("add-shortcuts", "--import-from", lap.base / "C drive")
        check("add-shortcuts --import-from a folder with no runs / _exports → refused, nothing changed",
              rc == 1 and "not an old EASE copy" in out, out[-400:])
        lap.set_user("Ana Lúcia")
        n0 = len(lap.runner.calls)
        rc, out = lap.run("add-shortcuts")
        check("add-shortcuts (another profile) → its desktop gets Start / Update / Roll back EASE",
              rc == 0 and all((lap.desktop / s).is_file() for s in SHORTCUTS), out[-500:])
        targets = [c.env.get("EASE_PS_TARGET") for c in lap.calls_since(n0) if c[0] == "powershell" and c.env]
        check("add-shortcuts → shortcuts point at the launchers in the EASE root",
              all(str(lap.root / n) in targets for n in ("Start EASE.cmd", "Update EASE.cmd", "Roll back EASE.cmd")))
    finally:
        no_wait.stop()
        no_net.stop()
        no_port.stop()
        tmp_ctx.cleanup()

    print("── EASE manager: install / update / rollback / start / shortcuts ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\n{sum(p for _, p in checks)}/{len(checks)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
