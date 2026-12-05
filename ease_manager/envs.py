"""Python environments, keyed by lockfile content (Python 3.11 standard library only).

Each environment lives at envs/<name>-<lock_hash> and is linked into every version folder that
uses it, so an update rebuilds only the environments whose lockfile changed. A build happens in
<target>.building and is renamed into place only when complete: a target folder that exists is
always a finished environment.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import subprocess
import sys
from pathlib import Path

from .layout import Paths, StillScanning, is_link, remove_tree, rename_dir, replace_path
from .runner import Runner

log = logging.getLogger(__name__)

PYTHON_VERSION = "3.11"
BUILDING = ".building"
DELETING = ".deleting"
COMPLETE = ".ease-complete"      # in <target>.building: uv finished; only the rename into place is left


class EnvError(Exception):
    """An environment could not be built. str(e) is plain language; `details` is for the log."""

    def __init__(self, message: str, details: str = ""):
        super().__init__(message)
        self.message = message
        self.details = details


def lock_hash(lockfile: Path) -> str:
    """First 12 hex characters of the SHA-256 of the lockfile's bytes."""
    return hashlib.sha256(Path(lockfile).read_bytes()).hexdigest()[:12]


def env_path(p: Paths, name: str, lockfile: Path) -> Path:
    return p.envs / f"{name}-{lock_hash(lockfile)}"


def uv_env(p: Paths) -> dict:
    """Variables that keep uv, its cache and its Pythons inside the shared EASE folder, so no
    profile depends on the installing user's profile. (Runner layers these over the current
    environment.) UV_SYSTEM_CERTS: uv trusts the certificates Windows trusts — behind a hospital
    network's TLS inspection its own bundled list would reject every download."""
    return {
        "UV_CACHE_DIR": str(p.uv_cache),
        "UV_PYTHON_INSTALL_DIR": str(p.python_dir),
        "UV_NO_MODIFY_PATH": "1",
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_SYSTEM_CERTS": "1",
    }


def env_python(env_dir: Path) -> Path:
    if sys.platform == "win32":
        return Path(env_dir) / "Scripts" / "python.exe"
    return Path(env_dir) / "bin" / "python"


def _output(r) -> str:
    return "\n".join(s.strip() for s in ((r.stdout or ""), (r.stderr or "")) if s and s.strip())


def is_complete_build(building: Path) -> bool:
    """A <name>-<hash>.building whose build finished (uv pip sync done, its marker names the same
    lock hash, its Python is there) and only the rename into place failed: keep it, rename later."""
    if not building.name.endswith(BUILDING):
        return False
    want = building.name[:-len(BUILDING)].rsplit("-", 1)[-1]
    try:
        return ((building / COMPLETE).read_text(encoding="ascii").strip() == want
                and env_python(building).is_file())
    except (OSError, UnicodeDecodeError):
        return False


def _finish(building: Path, target: Path, name: str) -> None:
    """Rename a finished build into place. If Windows security scanning still holds its files,
    the complete .building is KEPT (the next run only renames it) and EnvError says to wait."""
    try:
        rename_dir(building, target)
    except StillScanning as e:
        raise EnvError(f"EASE's '{name}' Python environment is ready, but Windows security scanning is "
                       "still checking its files, so EASE could not finish setting it up. Wait a few "
                       "minutes, then try again (the environment is kept, so this is quick).",
                       details=e.details) from e
    except OSError as e:
        with contextlib.suppress(OSError):
            remove_tree(building)
        raise EnvError(f"EASE could not finish setting up its '{name}' Python environment "
                       "(a file was in use). Restart the laptop and try again.", details=repr(e)) from e


def ensure_env(p: Paths, uv: Path, name: str, lockfile: Path, runner: Runner) -> Path:
    """The environment for `lockfile`, building it if missing:
        uv venv --no-config --python 3.11 --relocatable <target>.building
        uv pip sync --no-config --python <target>.building/<python> <lockfile>
        uv pip check --no-config --python <target>.building/<python>   (logged only)
    then mark .building complete and rename it → target. A leftover .building (an interrupted
    earlier build) is deleted first — unless it is complete (only its rename failed, e.g. while
    Windows Defender was still scanning it): then it is only renamed. A failed build deletes its
    .building. `--relocatable` keeps the environment's own scripts working after the rename.
    `--no-config` stops uv reading a uv.toml / pyproject.toml (e.g. one in the installing
    profile's %APPDATA%\\uv), so every profile builds the same environment. UV_* variables already
    set in the profile still reach uv (Runner layers env on top of the current environment).
    Raises EnvError (plain message) on a failed build."""
    target = env_path(p, name, lockfile)
    if target.is_dir():
        return target
    building = target.with_name(target.name + BUILDING)
    if is_complete_build(building):
        log.info("%s: an earlier build finished; renaming it into place", building.name)
        _finish(building, target, name)
        return target
    try:
        remove_tree(building)
        p.envs.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise EnvError(f"EASE could not clear an unfinished earlier setup of its '{name}' Python "
                       "environment. Restart the laptop and try again.", details=repr(e)) from e
    env = uv_env(p)
    py = env_python(building)
    steps = [
        ([str(uv), "venv", "--no-config", "--python", PYTHON_VERSION, "--relocatable", str(building)],
         "create"),
        ([str(uv), "pip", "sync", "--no-config", "--python", str(py), str(lockfile)],
         "install the packages for"),
    ]
    try:
        for args, what in steps:
            try:
                r = runner.run(args, env=env, cwd=p.envs)
            except OSError as e:
                raise EnvError(f"EASE could not {what} its '{name}' Python environment "
                               "(the uv tool could not be started).", details=repr(e)) from e
            if r.returncode != 0:
                raise EnvError(
                    f"EASE could not {what} its '{name}' Python environment. Check the internet "
                    "connection and try again; the details are in the log.",
                    details=f"{' '.join(args)}\nexit {r.returncode}\n{_output(r)}")
        if not py.is_file():
            raise EnvError(f"EASE's '{name}' Python environment was not set up correctly.",
                           details=f"{py} missing after uv venv / uv pip sync")
        _pip_check(uv, py, name, env, runner, p.envs)
        (building / COMPLETE).write_text(target.name.rsplit("-", 1)[-1] + "\n", encoding="ascii")
    except BaseException:
        with contextlib.suppress(OSError):
            remove_tree(building)
        raise
    _finish(building, target, name)
    return target


def _pip_check(uv: Path, py: Path, name: str, env: dict, runner: Runner, cwd: Path) -> None:
    """Log `uv pip check` for a fresh environment — e.g. a Windows-only dependency (colorama for
    tqdm / click) a lockfile compiled without platform markers leaves out. Never fails the build."""
    try:
        r = runner.run([str(uv), "pip", "check", "--no-config", "--python", str(py)], env=env, cwd=cwd,
                       timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("uv pip check (%s) could not run: %s", name, type(e).__name__)
        return
    level = logging.INFO if r.returncode == 0 else logging.WARNING
    log.log(level, "uv pip check (%s): exit %s\n%s", name, r.returncode, _output(r))


def _kept_env_names(p: Paths, keep: set[Path]) -> set[str] | None:
    """The envs/ folder names `keep` refers to, or None if any entry is not an environment.
    Each entry may be an environment folder (envs/<name>-<hash>) or a link to one (e.g. a
    version's .venv); links and junctions are resolved first (os.path.realpath follows both).
    Every entry must resolve to an existing folder directly inside envs/."""
    envs_real = os.path.normcase(os.path.realpath(p.envs))
    names = set()
    for k in keep:
        real = os.path.realpath(k)
        if os.path.normcase(os.path.dirname(real)) != envs_real or not os.path.isdir(real):
            return None
        names.add(os.path.basename(real))
    return names or None


def gc_envs(p: Paths, keep: set[Path]) -> list[Path]:
    """Delete every entry in envs/ that `keep` does not refer to — old environments and leftover
    .building / .deleting folders. `keep` holds environment folders or links to them (a kept
    version's .venv / .venv-face / .venv-outcomes); each is resolved first. If `keep` is empty or
    any entry does not resolve to an existing folder directly inside envs/, NOTHING is deleted
    (returns [] and logs a warning): a wrong argument must never cost the current or the
    rollback environment. An environment is first renamed to <name>.deleting so a half-finished
    delete can never pass for a complete environment. Links are removed without following them.
    Best effort: anything that cannot be removed now (e.g. a file still open) is skipped and
    tried again next time. Returns what was removed."""
    if not p.envs.is_dir():
        return []
    keep_names = _kept_env_names(p, keep)
    if keep_names is None:
        log.warning("gc_envs deleted nothing: keep %r is empty or names something other than "
                    "environments in %s", sorted(map(str, keep)), p.envs)
        return []
    removed = []
    for child in sorted(p.envs.iterdir()):
        if child.name in keep_names:
            continue
        try:
            victim = child
            if (not is_link(child) and child.is_dir() and not child.name.endswith((BUILDING, DELETING))):
                victim = child.with_name(child.name + DELETING)
                remove_tree(victim)
                replace_path(child, victim)
            remove_tree(victim)
        except OSError:
            continue
        removed.append(child)
    return removed
