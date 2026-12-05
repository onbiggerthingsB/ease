"""End-to-end acceptance of the EASE manager on this Mac (plan Task 8 Step 1) — slow, so it is NOT
part of run_smoke_test.sh; run it by hand before a release build and after manager changes.

Everything is real except Windows itself: real uv, real Python environments built from the
lockfiles, real verify_install.py and golden-check measurements, the real app on a real port.
(icacls, junctions, .lnk shortcuts, Edge and the Windows ffmpeg download are checked with a faked
Windows in test_manager_cli.py / test_manager_winsys.py, and for real by the laptop-1 install.)

  1. Three releases are built with `make_release.py --allow-dirty-for-test` in a throwaway clone of
     this checkout (HEAD plus any uncommitted changes to tracked files), signed with a throwaway
     test key (EASE_RELEASE_KEY and HOME in a temp folder; the real ~/.ease key is never touched):
       A  as is;  B  A + one comment line in app.py (harmless);
       C  B + two deliberate, UNDECLARED measurement changes: voice_features.py's vocal-arousal
          reference mean for F0 goes 30 → 31 semitones (moves voice.vocal_arousal_index, on both
          fixture clips), and face_bridge.py reweights AU04 in tension_au by 1.1 — invisible on
          golden/fixture.mp4 (AU04 = 0 there), so only the moving-brow clip catches it
          (fixture_brow:face.tension_au and face_score).
  2. install A the way the guide's PowerShell block does it: unzip it, then
     `uv run --python 3.11 --no-project --directory <unzipped> -- python -m ease_manager install
     --package <zip>`, into EASE_ROOT = a temp folder whose path has spaces but only ASCII letters
     (openSMILE hands its config path, under the root, to its C library as ASCII, so the manager
     refuses a non-ASCII --per-user root; the laptops' C:\\ProgramData\\EASE and
     C:\\Users\\Public\\EASE are ASCII), as the profile "José Ramírez" (HOME, LOCALAPPDATA and Downloads are temp folders too,
     so the per-user folder for temp files and the Edge profile, %LOCALAPPDATA%\\EASE, is non-ASCII).
     Later commands run the way the desktop launchers do: <shared python> -m ease_manager <command>
     with PYTHONPATH = <root>/manager, from the root.
     The install report holds this laptop's own values on the moving-brow clip (brow_baseline:
     tension_au / AU01 / AU04 clearly non-zero), its first-install difference from the Mac
     reference only in the log.
  3. start with EASE_NO_BROWSER=1 on a free port (never 7860) → GET / is 200 and /config shows
     "Version A"; the app opens no browser tab of its own (BROWSER is a recorder script); stopping
     the manager (SIGTERM, as closing its window does) stops the app → exit 0, port free.
  4. update with no --package (EASE_OFFLINE=1 throughout: the EASE GitHub page is never asked, see
     test_manager_cli.py) picks B from Downloads by the version inside its signed manifest
     (saved as "ease-B (1).zip" beside A's zip, which is newer on disk) → passes the gate on both
     clips, no environment is rebuilt, state.previous == A, the install fingerprint (both clips)
     and the brow baseline equal A's.
  5. update --package C → refused by the gate, naming voice.vocal_arousal_index and
     fixture_brow:face.tension_au; the log lists exactly the four values C moves; state.json,
     versions/, envs/, manager/ and the install reports are unchanged and no C folder is left.
  6. rollback → current A, previous B; `status` by the launcher route (no EASE_ROOT: the manager
     finds the root from its own manager/ copy) names the same root; A starts again, and this time
     the manager is killed outright (SIGKILL: no handler, no finally — what closing its console
     window does on Windows): the app sees its stdin pipe end and stops by itself, port free.
  Throughout: the shared data folder (seeded with synthetic files, no participant data) survives
  the update, the refused update and the rollback byte for byte; at the end no .installing /
  .building / .part / .tmp leftovers anywhere in the root.

Nothing large is downloaded: <root>/shared/uv-cache is a link to this Mac's own uv cache
(`uv cache dir`), so torch & co. are linked from it into the real environments in <root>/envs, and
the models are copied (APFS clones) from this checkout's weights/ and weights_mp/ into
shared/models (fetch itself is covered by test_manager_layout.py). uv installs Python 3.11 into
shared/python (about 20 MB, unless uv has it cached). Takes about 5-15 minutes.

Run:  .venv-outcomes/bin/python test_manager_e2e.py     (exit 0 = PASS, 1 = FAIL)
      EASE_E2E_KEEP=1 keeps the temp folder (its path is printed) for inspection.
"""

import hashlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ease_manager import cli as C                                      # noqa: E402
from ease_manager import envs as E                                     # noqa: E402
from ease_manager import layout as L                                   # noqa: E402
from ease_manager import messages as MSG                               # noqa: E402
from ease_manager.manifest import parse_public_key, read_package       # noqa: E402

LIVE_PORT = 7860                                  # the researcher's running app: never touched
TEST_PORTS = range(7881, 7900)                    # the test app's ports, well away from LIVE_PORT
ENV_LINKS = (".venv", ".venv-face", ".venv-outcomes")
B_COMMENT = "\n# release B (end-to-end check): a harmless comment, no behaviour change\n"
C_FILE, C_OLD, C_NEW = ("voice_features.py", '"F0_mean_semitone": (30.0, 6.0, +1),',
                        '"F0_mean_semitone": (31.0, 6.0, +1),')
C_KEY = "voice.vocal_arousal_index"               # the only value C_NEW moves (on both clips)
# … and a tension_au reweighting that moves nothing on the static golden/fixture.mp4 (AU04 = 0 there)
C_FACE_FILE, C_FACE_OLD, C_FACE_NEW = ("face_bridge.py",
                                       'out["tension_au"] = (out["AU01"] + out["AU04"] + out["AU09"]) / 3',
                                       'out["tension_au"] = (out["AU01"] + 1.1 * out["AU04"] + out["AU09"]) / 3')
C_BROW_KEY = "fixture_brow:face.tension_au"
C_CHANGED = ["fixture_brow:face.face_score", C_BROW_KEY, "fixture_brow:" + C_KEY, C_KEY]   # sorted
BROW_KEYS = ("face.tension_au", "face.AU01", "face.AU04")
LEFTOVER_SUFFIXES = (C.INSTALLING, E.BUILDING, E.DELETING, ".part", ".tmp")
SYNTHETIC = {                                     # the shared data folder's stand-in content
    "runs/E2E-SYNTHETIC_pre/e2e_marker.json":
        '{"note": "synthetic end-to-end test file; no participant data", "value": 0.25}\n',
    "exports/e2e_synthetic.csv": "participant,marker,value\nE2E-SYNTHETIC,test,0.25\n",
}

CHECKS: list[tuple[str, bool]] = []


class Stop(Exception):
    """A step the rest of the flow depends on failed."""


def check(name: str, cond, detail: str = "") -> bool:
    ok = bool(cond)
    CHECKS.append((name, ok))
    print(f"  {'✓' if ok else '✗ FAIL'} {name}", flush=True)
    if detail and not ok:
        print("      " + detail.strip().replace("\n", "\n      "), flush=True)
    return ok


def need(name: str, cond, detail: str = "") -> None:
    if not check(name, cond, detail):
        raise Stop(name)


def banner(text: str) -> None:
    print(f"\n── {text} ──", flush=True)


def tail(text: str, n: int = 2500) -> str:
    return text[-n:]


# ───────────────────────── processes ─────────────────────────

def run_streamed(args: list, env: dict, cwd: Path, timeout: float) -> tuple[int, str]:
    """Run a command, echoing its output as it comes (installs take minutes); (exit code, output).
    Killed after `timeout` seconds."""
    proc = subprocess.Popen([str(a) for a in args], cwd=str(cwd), env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    lines = []
    try:
        for line in proc.stdout:
            lines.append(line)
            print("      │ " + line.rstrip(), flush=True)
        rc = proc.wait()
    finally:
        timer.cancel()
    return rc, "".join(lines)


class Background:
    """A long-running command (Start EASE) whose output is collected on a thread."""

    def __init__(self, args: list, env: dict, cwd: Path):
        self.proc = subprocess.Popen([str(a) for a in args], cwd=str(cwd), env=env,
                                     stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace")
        self.lines: list[str] = []
        self._t = threading.Thread(target=self._read, daemon=True)
        self._t.start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.append(line)
            print("      │ " + line.rstrip(), flush=True)

    @property
    def output(self) -> str:
        return "".join(self.lines)

    def stop(self, timeout: float = 60) -> int | None:
        """SIGTERM (what closing the console window amounts to), then wait; SIGKILL if stuck."""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
        try:
            rc = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=30)
            rc = None
        self._t.join(timeout=10)
        return rc


def free_port() -> int:
    """The first free port of TEST_PORTS; any free port (never the live app's) if all are taken."""
    for port in TEST_PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        if not port_open(port):
            return port
    while True:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        if port != LIVE_PORT:
            return port


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def http_get(url: str) -> tuple[int, str]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # never via a proxy
    try:
        with opener.open(url, timeout=15) as r:
            return r.status, r.read().decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001 — "not up yet" in any form
        return getattr(e, "code", 0) or 0, str(e)


def kill_strays(port: int, root: Path) -> None:
    """After a failure: end any app server still listening on our test port, but only if its
    command line is one of ours (python app.py under the temp root)."""
    try:
        pids = subprocess.run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                              capture_output=True, text=True, timeout=30).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return
    for pid in pids:
        try:
            cmd = subprocess.run(["ps", "-o", "command=", "-p", pid], capture_output=True, text=True,
                                 timeout=30).stdout
            cwd = subprocess.run(["lsof", "-a", "-p", pid, "-d", "cwd", "-Fn"], capture_output=True,
                                 text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if "app.py" in cmd and str(root) in cwd:
            print(f"  (cleanup: stopping the test app server, PID {pid})")
            os.kill(int(pid), signal.SIGKILL)


# ───────────────────────── files ─────────────────────────

def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree_hashes(top: Path, skip=lambda rel: False) -> dict[str, str]:
    """{relative posix path: sha256} of every file under `top` (links not followed)."""
    out = {}
    for dirpath, dirnames, filenames in os.walk(top, followlinks=False):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for name in filenames:
            path = Path(dirpath) / name
            rel = path.relative_to(top).as_posix()
            if not skip(rel) and not path.is_symlink():
                out[rel] = sha_file(path)
    return out


def listing(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir()) if folder.is_dir() else []


def clone_file(src: Path, dst: Path) -> None:
    """An APFS clone (copy-on-write: no extra space, and the shared original is never written);
    a plain copy where cloning is not possible."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["cp", "-c", str(src), str(dst)], capture_output=True).returncode != 0:
        shutil.copyfile(src, dst)


def leftovers(root: Path) -> list[str]:
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames + filenames:
            if name.endswith(LEFTOVER_SUFFIXES) or C.REPLACED in name:
                found.append(str((Path(dirpath) / name).relative_to(root)))
    return found


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise Stop(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


# ───────────────────────── the flow ─────────────────────────

def main() -> int:
    if os.name == "nt":
        print("test_manager_e2e.py runs on macOS (the laptop-1 install is the Windows acceptance test).")
        print("RESULT: FAIL ❌")
        return 1
    uv = shutil.which("uv")
    keep = os.environ.get("EASE_E2E_KEEP") == "1"
    tmp = Path(tempfile.mkdtemp(prefix="ease_e2e_")).resolve()
    print(f"temp folder: {tmp}" + ("  (kept: EASE_E2E_KEEP=1)" if keep else ""))
    home = tmp / "José Ramírez"                                   # this profile
    root = tmp / "Shared data" / "EASE root"                       # EASE_ROOT: spaces, ASCII only
    local = home / "AppData" / "Local"
    downloads = home / "Downloads"
    build = tmp / "build"
    port = free_port()
    started: list[Background] = []
    try:
        flow(tmp, home, root, local, downloads, build, port, uv, started)
    except Stop as e:
        print(f"\n  stopped: the rest of the flow depends on “{e}”.")
        check("end-to-end flow ran to the end", False)
    finally:
        for bg in started:
            if bg.proc.poll() is None:
                bg.stop(timeout=30)
        kill_strays(port, root)
        cache_link = root / "shared" / "uv-cache"
        if cache_link.is_symlink():
            cache_link.unlink()                                    # the Mac's uv cache stays as it is
        if not keep:
            shutil.rmtree(tmp, ignore_errors=True)

    print("\n── EASE manager end-to-end (macOS, real uv / environments / app) ──")
    ok = all(p for _, p in CHECKS) and bool(CHECKS)
    failed = [n for n, p in CHECKS if not p]
    for name in failed:
        print(f"  ✗ FAIL {name}")
    print(f"\n{sum(p for _, p in CHECKS)}/{len(CHECKS)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


def flow(tmp: Path, home: Path, root: Path, local: Path, downloads: Path, build: Path, port: int,
         uv: str | None, started: list) -> None:
    banner("prerequisites")
    need("uv is on PATH", uv)
    uv_version = subprocess.run([uv, "--version"], capture_output=True, text=True).stdout.strip()
    m = re.search(r"uv (\d+)\.(\d+)\.(\d+)", uv_version)
    need(f"uv is at least 0.13.4 ({uv_version})", m and tuple(map(int, m.groups())) >= (0, 13, 4))
    need("ffmpeg and ffprobe are on PATH (the voice channel; Windows gets them from the package)",
         shutil.which("ffmpeg") and shutil.which("ffprobe"))
    need(f"test port {port} is free and is not the live app's {LIVE_PORT}", port != LIVE_PORT and not port_open(port))
    real_cache = subprocess.run([uv, "cache", "dir"], capture_output=True, text=True).stdout.strip()
    real_pydir = subprocess.run([uv, "python", "dir"], capture_output=True, text=True).stdout.strip()

    # Environment for everything the "laptop" runs: this profile's folders in temp, nothing from the
    # developer's shell that could redirect Python / uv / Gradio / caches.
    base = {k: v for k, v in os.environ.items()
            if not k.startswith(("EASE_", "UV_", "PYTHON", "GRADIO_", "XDG_", "VIRTUAL_ENV", "CONDA"))
            and k not in ("UV", "MPLCONFIGDIR", "BROWSER")}
    recorder = tmp / "bin" / "record-browser"
    opened = tmp / "browser-opened.txt"
    recorder.parent.mkdir(parents=True)
    recorder.write_text(f'#!/bin/sh\necho "$@" >> "{opened}"\n', encoding="utf-8")
    recorder.chmod(0o755)
    # EASE_OFFLINE=1: "Update EASE" never looks on the EASE GitHub page here (no network in tests;
    # the online look is covered with a file:// stand-in in test_manager_cli.py)
    base.update(HOME=str(home), LOCALAPPDATA=str(local), EASE_PORT=str(port), BROWSER=str(recorder),
                EASE_OFFLINE="1")
    for d in (home, local, downloads):
        d.mkdir(parents=True, exist_ok=True)
    probe = subprocess.run([sys.executable, "-c", "import webbrowser; webbrowser.open('http://probe.invalid/')"],
                           env=base, capture_output=True, timeout=60)
    need("(setup) the BROWSER recorder catches webbrowser.open, so a tab the app opens would show",
         probe.returncode == 0 and opened.is_file())
    opened.unlink()

    # ── 1. three releases from a throwaway clone ──
    banner("build releases A, B, C (make_release.py --allow-dirty-for-test, test key)")
    src, dist, key = build / "src", build / "dist", build / "keys" / "test_release_ed25519.key"
    head = git(HERE, "rev-parse", "HEAD").strip()
    subprocess.run(["git", "clone", "-q", str(HERE), str(src)], check=True, capture_output=True, timeout=300)
    git(src, "checkout", "-q", "--detach", head)
    overlaid = [p for p in git(HERE, "diff", "--name-only", "HEAD").splitlines() if (HERE / p).is_file()]
    for rel in overlaid:                                          # uncommitted changes are tested too
        shutil.copyfile(HERE / rel, src / rel)
    for tag in git(src, "tag", "-l", "release-*").split():
        git(src, "tag", "-d", tag)
    if overlaid:
        print(f"  (uncommitted changes copied into the clone: {', '.join(overlaid)})")
    build_home = build / "home"
    build_home.mkdir(parents=True)
    rel_env = {k: v for k, v in os.environ.items() if not k.startswith("EASE_")}
    rel_env.update(HOME=str(build_home), EASE_RELEASE_KEY=str(key), EASE_RELEASE_SKIP_TESTS="1",
                   PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, "make_release.py", "--init-key"], cwd=src, env=rel_env,
                       capture_output=True, text=True, timeout=120)
    need("throwaway test key created in a temp folder (make_release.py --init-key)",
         r.returncode == 0 and key.is_file(), r.stdout + r.stderr)
    pub = parse_public_key((src / "ease_manager" / "release_pubkey.txt").read_text(encoding="utf-8"))

    def make(label: str) -> tuple[Path, str]:
        before = set(dist.glob("ease-*.zip")) if dist.is_dir() else set()
        r = subprocess.run([sys.executable, "make_release.py", "--allow-dirty-for-test", "--out", str(dist)],
                           cwd=src, env=rel_env, capture_output=True, text=True, timeout=900)
        new = sorted(set(dist.glob("ease-*.zip")) - before) if dist.is_dir() else []
        need(f"release {label} built", r.returncode == 0 and len(new) == 1, tail(r.stdout + r.stderr))
        pkg = read_package(new[0], pub)
        print(f"  release {label}: {new[0].name} (version {pkg.version}, {new[0].stat().st_size / 1e6:.1f} MB)")
        return new[0], pkg.version

    zip_a, va = make("A")
    app_py = src / "app.py"
    app_py.write_text(app_py.read_text(encoding="utf-8") + B_COMMENT, encoding="utf-8")
    zip_b, vb = make("B (one comment line in app.py)")
    vf = src / C_FILE
    text = vf.read_text(encoding="utf-8")
    need(f"(setup) {C_FILE} holds the line release C changes, exactly once", text.count(C_OLD) == 1)
    vf.write_text(text.replace(C_OLD, C_NEW), encoding="utf-8")
    ff = src / C_FACE_FILE
    face_text = ff.read_text(encoding="utf-8")
    need(f"(setup) {C_FACE_FILE} holds the tension_au line release C changes, exactly once",
         face_text.count(C_FACE_OLD) == 1)
    ff.write_text(face_text.replace(C_FACE_OLD, C_FACE_NEW), encoding="utf-8")
    zip_c, vc = make(f"C (undeclared measurement changes in {C_FILE} and {C_FACE_FILE})")
    need("versions increase A < B < C", read_package(zip_a, pub).version_key
         < read_package(zip_b, pub).version_key < read_package(zip_c, pub).version_key)
    check("release C declares no measurement change", read_package(zip_c, pub).manifest.get("declared_changes") == [])

    # ── 2. first install ──
    banner(f"install A ({va}) the way the guide's PowerShell block does")
    shared = root / "shared"
    shared.mkdir(parents=True)
    if real_cache and Path(real_cache).is_dir():
        os.symlink(real_cache, shared / "uv-cache", target_is_directory=True)
        print(f"  shared/uv-cache → this Mac's uv cache ({real_cache}): packages are linked, not downloaded")
    for a in read_package(zip_a, pub).manifest["assets"]:
        if a.get("platform", "any") != "any":
            continue
        folder = {"models/openface": "weights", "models/mediapipe": "weights_mp"}.get(a["dest"].rsplit("/", 1)[0])
        local_copy = HERE / folder / Path(a["dest"]).name if folder else None
        if local_copy and local_copy.is_file() and local_copy.stat().st_size == a["size"]:
            clone_file(local_copy, shared.joinpath(*a["dest"].split("/")))
        else:
            print(f"  (no local copy of {a['dest']}: the install downloads it)")
    unzipped = local / "Temp" / "ease-install"
    with zipfile.ZipFile(zip_a) as zf:                            # Expand-Archive
        zf.extractall(unzipped)
    boot = dict(base, EASE_ROOT=str(root))
    if real_cache:
        boot["UV_CACHE_DIR"] = real_cache                         # uv run's own bootstrap Python only
    if real_pydir:
        boot["UV_PYTHON_INSTALL_DIR"] = real_pydir
    t0 = time.monotonic()
    rc, out = run_streamed([uv, "run", "--python", "3.11", "--no-project", "--directory", unzipped, "--",
                            "python", "-m", "ease_manager", "install", "--package", zip_a],
                           boot, cwd=home, timeout=3600)
    print(f"  (install took {time.monotonic() - t0:.0f} s)")
    p = L.paths(root)
    need("install A → exit 0", rc == 0, tail(out))
    check("install printed no traceback", "Traceback" not in out)
    state = L.read_state(p)
    need(f"state.json: current = {va}, no previous", state.get("current") == va and state.get("previous") is None,
         json.dumps(state))
    with zipfile.ZipFile(zip_a) as zf:
        fp = hashlib.sha256(zf.read("manifest.json")).hexdigest()[:8].upper()
    check(f"first install printed the package fingerprint ({fp}) for Kerun to compare", fp in out)
    py = Path(state.get("python", ""))
    need("state.python is the shared Python under shared/python, and it runs",
         py.is_file() and p.python_dir in py.parents
         and subprocess.run([py, "-c", "import sys; assert sys.version_info[:2] == (3, 11)"]).returncode == 0,
         str(py))
    check("state.uv is the shared copy of uv", Path(state.get("uv", "")) == p.uv_dir / "uv"
          and (p.uv_dir / "uv").is_file())
    vdir = p.versions / va
    links_ok = all(L.is_link(vdir / n) and Path(os.path.realpath(vdir / n)).parent == Path(os.path.realpath(p.envs))
                   for n in ENV_LINKS)
    check("versions/A/.venv, .venv-face, .venv-outcomes are links into envs/", links_ok)
    envs_a = listing(p.envs)
    check(f"three real environments were built in envs/ ({', '.join(envs_a)})",
          len(envs_a) == 3 and {e.split("-")[0] for e in envs_a} == {"main", "face", "voice"}
          and all(E.env_python(p.envs / e).is_file() for e in envs_a))
    check("weights/ and weights_mp/ are links to shared/models",
          all(L.is_link(vdir / n) for n in ("weights", "weights_mp")))
    rep_a = json.loads((p.reports / f"{va}.json").read_text(encoding="utf-8"))
    check("install report: kind first-install, 8-character upper-case hex fingerprint",
          rep_a.get("kind") == "first-install" and re.fullmatch(r"[0-9A-F]{8}", rep_a.get("fingerprint", "")))
    brow_a = rep_a.get("brow_baseline") or {}
    brow_ref = json.loads((src / "golden" / "reference_fixture_brow.json").read_text(encoding="utf-8"))["values"]
    check("install report: this laptop's moving-brow-clip values as its baseline (brow_baseline, every "
          "reference key), tension_au / AU01 / AU04 clearly non-zero",
          set(brow_a) == set(brow_ref) and all(isinstance(brow_a.get(k), float) and brow_a[k] >= 1e-3
                                               for k in BROW_KEYS), {k: brow_a.get(k) for k in BROW_KEYS})
    first_logs = "".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(p.logs.glob("*.log")))
    check("first install: the brow clip's difference from the Mac reference is logged, never shown as a "
          "refusal (logged only)", "first install: moving-brow clip" in first_logs
          and "--accept-reference-drift" not in out)
    check("install report current.json = the A report",
          (p.reports / "current.json").read_bytes() == (p.reports / f"{va}.json").read_bytes())
    check("manager/ holds the installed manager", (p.manager / "ease_manager" / "__main__.py").is_file())
    check("the test key is pinned in shared/release_pubkey.txt",
          parse_public_key((p.shared / "release_pubkey.txt").read_text(encoding="utf-8")) == pub)
    check("the four launchers were written into the root",
          all((root / f"{t}.cmd").is_file() for t, _c, _i in MSG.LAUNCHERS))

    # the shared data folder: synthetic stand-ins for results and exports (no participant data)
    for rel, content in SYNTHETIC.items():
        f = p.data / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(content, encoding="utf-8")
    not_current = lambda rel: rel == "install_reports/current.json"      # noqa: E731
    data_before = tree_hashes(p.data, skip=not_current)

    def data_intact(when: str) -> None:
        now = tree_hashes(p.data, skip=not_current)
        lost = sorted(k for k in data_before if now.get(k) != data_before[k])
        check(f"shared data folder survives {when} byte for byte ({len(data_before)} files)", not lost,
              f"changed or missing: {lost}")

    # the manager as the desktop launchers run it (Start / Update / Roll back EASE.cmd)
    def mgr_env(with_root: bool = True, **extra) -> dict:
        env = dict(base, PYTHONPATH=os.pathsep.join([str(p.manager), str(root / "manager.old")]), **extra)
        if with_root:
            env["EASE_ROOT"] = str(root)
        return env

    def manager(*args: str, timeout: float = 1800, with_root: bool = True) -> tuple[int, str]:
        return run_streamed([py, "-m", "ease_manager", *args], mgr_env(with_root), cwd=root, timeout=timeout)

    def start_and_stop(version: str, label: str, killed: bool = False) -> None:
        bg = Background([py, "-m", "ease_manager", "start"], mgr_env(EASE_NO_BROWSER="1"), cwd=root)
        started.append(bg)
        deadline, status = time.monotonic() + 240, 0
        while time.monotonic() < deadline and bg.proc.poll() is None:
            status, _ = http_get(f"http://127.0.0.1:{port}/")
            if status == 200:
                break
            time.sleep(1)
        app_log = local / "EASE" / "app-last.log"
        app_tail = tail(app_log.read_text(encoding="utf-8", errors="replace")) if app_log.is_file() else ""
        need(f"{label}: GET http://127.0.0.1:{port}/ → 200", status == 200, bg.output + "\n" + app_tail)
        cstatus, config = http_get(f"http://127.0.0.1:{port}/config")
        check(f"{label}: the page header shows “Version {version}”", cstatus == 200 and f"Version {version}" in config)
        running = MSG.RUNNING_NO_BROWSER.format(url=f"http://127.0.0.1:{port}")
        t_end = time.monotonic() + 10              # the manager polls the port every 0.5 s, so it
        while running not in bg.output and time.monotonic() < t_end:   # can print after GET / is 200
            time.sleep(0.1)
        check(f"{label}: the manager says EASE is running at the test port", running in bg.output,
              tail(bg.output))
        check(f"{label}: a running lock is held in <root>/running while EASE runs",
              any(f.suffix == ".lock" for f in (root / "running").glob("start-*")))
        if killed:
            bg.proc.kill()                         # the manager ends at once; its finally never runs
            bg.proc.wait(timeout=30)
            bg._t.join(timeout=10)
            t_end = time.monotonic() + 60
            while port_open(port) and time.monotonic() < t_end:
                time.sleep(0.5)
            check(f"{label}: the manager killed outright (as closing its window on Windows) → the app sees "
                  f"its stdin pipe end and stops by itself, the port is free again", not port_open(port))
            check(f"{label}: …and the killed manager's running lock is no longer held",
                  not C._running_elsewhere(p))
            check(f"{label}: the app opened no browser tab of its own (EASE_VERSION set → inbrowser off)",
                  not opened.exists(), opened.read_text(encoding="utf-8") if opened.exists() else "")
            return
        rc = bg.stop()
        check(f"{label}: stopping the manager stops EASE (exit 0, “{MSG.STOPPED}”)",
              rc == 0 and MSG.STOPPED in bg.output, tail(bg.output))
        t_end = time.monotonic() + 30
        while port_open(port) and time.monotonic() < t_end:
            time.sleep(0.5)
        check(f"{label}: the port is free again and the running lock is gone",
              not port_open(port) and not list((root / "running").glob("start-*")))
        check(f"{label}: the app opened no browser tab of its own (EASE_VERSION set → inbrowser off)",
              not opened.exists(), opened.read_text(encoding="utf-8") if opened.exists() else "")

    # ── 3. start / stop ──
    banner(f"start A ({va}) with EASE_NO_BROWSER=1 on port {port}")
    start_and_stop(va, "start A")

    # ── 4. update to B, picked from Downloads ──
    banner(f"update to B ({vb}) from Downloads")
    shutil.copyfile(zip_b, downloads / f"ease-{vb} (1).zip")      # the browser renamed it
    shutil.copyfile(zip_a, downloads / zip_a.name)
    newer = time.time() + 60
    os.utime(downloads / zip_a.name, (newer, newer))               # the OLDER release is newer on disk
    rc, out = manager("update")
    state = L.read_state(p)
    need("update (no --package) → exit 0", rc == 0, tail(out))
    check("update picked B by its signed version, not by file name or date",
          MSG.UPDATE_FOUND.format(version=vb, name=f"ease-{vb} (1).zip") in out)
    check("… without looking online (EASE_OFFLINE=1)", MSG.ONLINE_CHECKING not in out, tail(out))
    need(f"state.json: current = B ({vb}), previous = A ({va})",
         state.get("current") == vb and state.get("previous") == va, json.dumps(state))
    check("no environment was rebuilt (same lockfiles): envs/ unchanged",
          listing(p.envs) == envs_a and "building the '" not in out)
    rep_b = json.loads((p.reports / f"{vb}.json").read_text(encoding="utf-8"))
    check("B's install report: kind update, gate passed with nothing changed or missing",
          rep_b.get("kind") == "update" and not rep_b.get("gate", {}).get("changed")
          and not rep_b.get("gate", {}).get("missing"), json.dumps(rep_b.get("gate")))
    check("B's install fingerprint equals A's (same measurements of the same two clips)",
          rep_b.get("fingerprint") == rep_a.get("fingerprint"))
    check("B's brow baseline equals A's (the update measured the brow clip with both versions)",
          rep_b.get("brow_baseline") == rep_a.get("brow_baseline") and out.count(MSG.STEP_MEASURE_BROW) == 2,
          tail(out))
    check("versions/ holds exactly A and B", listing(p.versions) == sorted([va, vb]))
    data_intact("the update to B")

    # ── 5. C: an undeclared measurement change is refused ──
    banner(f"update to C ({vc}) — undeclared measurement change")
    state_bytes = p.state_file.read_bytes()
    versions_before, envs_before = listing(p.versions), listing(p.envs)
    manager_before = tree_hashes(p.manager)
    reports_before = tree_hashes(p.reports)
    rc, out = manager("update", "--package", str(zip_c))
    logs = "".join(f.read_text(encoding="utf-8", errors="replace") for f in sorted(p.logs.glob("*.log")))
    check("update to C → refused (exit 1), plain message, no traceback",
          rc == 1 and "Traceback" not in out, tail(out))
    check(f"the refusal names the changed markers {C_KEY} and {C_BROW_KEY} (the tension_au "
          f"reweighting only the moving-brow clip can see)",
          C_KEY in out and C_BROW_KEY in out and "before/after check" in out, tail(out))
    check(f"the gate found exactly C's changes, on both clips (log: changed={C_CHANGED})",
          f"changed={C_CHANGED}" in logs)
    check("state.json is byte-for-byte unchanged", p.state_file.read_bytes() == state_bytes)
    check("versions/ unchanged: no C folder, no C.installing", listing(p.versions) == versions_before,
          str(listing(p.versions)))
    check("envs/ unchanged", listing(p.envs) == envs_before)
    check("manager/ unchanged (still B's manager)", tree_hashes(p.manager) == manager_before)
    check("install reports unchanged (no C report; current.json is still B's)",
          tree_hashes(p.reports) == reports_before)
    data_intact("the refused update to C")

    # ── 6. rollback ──
    banner(f"roll back to A ({va})")
    rc, out = manager("rollback")
    state = L.read_state(p)
    need("rollback → exit 0", rc == 0, tail(out))
    need(f"state.json: current = A ({va}), previous = B ({vb})",
         state.get("current") == va and state.get("previous") == vb, json.dumps(state))
    check("install report current.json is A's again",
          (p.reports / "current.json").read_bytes() == (p.reports / f"{va}.json").read_bytes())
    check("versions/ still holds A and B (B kept for rolling forward again)",
          listing(p.versions) == sorted([va, vb]))
    data_intact("the rollback to A")
    rc, out = manager("status", timeout=120, with_root=False)
    check("status by the launcher route (no EASE_ROOT) finds the root from manager/ and shows A",
          rc == 0 and MSG.STATUS_VERSION.format(version=va) in out
          and MSG.STATUS_ROOT.format(root=root) in out, tail(out))

    banner(f"start A ({va}) again after the rollback")
    start_and_stop(va, "start after rollback", killed=True)
    data_intact("starting EASE twice")
    check("no .installing / .building / .part / .tmp leftovers anywhere in the root",
          not leftovers(root), str(leftovers(root)[:10]))


if __name__ == "__main__":
    sys.exit(main())
