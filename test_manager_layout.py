"""EASE manager: install layout, Python environments and verified downloads (stdlib only).

  • runner: real commands run without a shell (UTF-8 text, captured output, env layered over the
    current environment); RecordingRunner records calls and replays scripted results.
  • layout: Paths fields exactly as the plan names them; state.json round-trips and an interrupted
    write leaves the old state intact; Users-group grant and directory junctions issue exactly the
    planned Windows commands (fake win32); links refuse to replace a real folder, and on Windows
    refuse paths with cmd.exe special characters (`R&D`, `%NAME%`) before changing anything; root
    choice (EASE_ROOT override, ProgramData → Public, an existing install wins, explicit per-user;
    a folder from which a copy of uv may not run is skipped).
  • envs: lock_hash / env_path / uv_env (incl. UV_SYSTEM_CERTS); ensure_env skips a built env,
    removes a stale `.building` before rebuilding (uv venv, uv pip sync, uv pip check — logged
    only — all --no-config), cleans up after a failure and finishes cleanly when re-run after an
    interruption; on Windows a rename blocked by security scanning is retried for about a minute,
    then the complete `.building` is kept and only renamed by the next run; gc_envs keeps only what it is
    told to — given as env folders or as version links — and deletes NOTHING when a keep entry is
    not an existing environment in envs/ (or keep is empty).
  • fetch: file:// downloads verified by SHA-256 + size; mismatch → FetchError with no file and
    no `.part`; an already-correct file (or a complete, correct `.part`) is not downloaded again;
    retries for network errors only — a read-only folder fails at once with a permission message;
    resume; zip extraction. fetch_unpinned (the GitHub release zip, no hash known in advance):
    file:// and https only; more than max_bytes (announced or received) refused with nothing
    left; network errors retried, a 404 not; never resumes or leaves a `.part`, and a failed
    download leaves an existing file as it was.
  • paths with spaces and non-ASCII (`José Ramírez/OneDrive - MGB/Desktop`) work throughout.
  • ease_manager modules import only the Python standard library.

Run:  .venv-outcomes/bin/python test_manager_layout.py     (exit 0 = PASS, 1 = FAIL)
"""

import ast
import contextlib
import dataclasses
import email.message
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ease_manager import envs as E      # noqa: E402
from ease_manager import fetch as F     # noqa: E402
from ease_manager import layout as L    # noqa: E402
from ease_manager import runner as R    # noqa: E402

MODULES = ("runner", "layout", "envs", "fetch")
PATH_FIELDS = ["root", "versions", "envs", "shared", "uv_dir", "python_dir", "uv_cache", "models",
               "ffmpeg", "manager", "data", "runs", "exports", "reports", "logs", "state_file"]
NON_ASCII = Path("José Ramírez") / "OneDrive - MGB" / "Desktop"


def fake_windows():
    return mock.patch.object(sys, "platform", "win32")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def raises(exc_type, fn, *a, **kw):
    """(raised as expected?, the exception)"""
    try:
        fn(*a, **kw)
    except exc_type as e:      # noqa: PERF203
        return True, e
    except Exception as e:     # wrong type
        return False, e
    return False, None


def no_leftovers(folder: Path) -> bool:
    return not any(n.endswith((".part", ".building", ".deleting", ".tmp")) for n in os.listdir(folder))


def fake_uv(log: list, *, sync_rc: int = 0, sync_raises: BaseException | None = None, check_rc: int = 0):
    """RecordingRunner script for `uv venv` / `uv pip sync` that behaves like uv on disk."""
    def venv(args, **kw):
        target = Path(args[-1])
        log.append(("venv", target.exists()))           # was the stale dir gone before uv ran?
        py = E.env_python(target)
        py.parent.mkdir(parents=True)
        py.write_text("#!fake python\n")
        (target / "pyvenv.cfg").write_text("home = x\n")
        return subprocess.CompletedProcess(args, 0, "", "")

    def sync(args, **kw):
        if args[2] == "check":                          # uv pip check: logged only
            log.append(("check", args[args.index("--python") + 1]))
            return subprocess.CompletedProcess(args, check_rc, "tqdm requires colorama" if check_rc else "", "")
        log.append(("sync", args[args.index("--python") + 1]))
        if sync_raises is not None:
            raise sync_raises
        return subprocess.CompletedProcess(args, sync_rc, "", "network went away" if sync_rc else "")
    return venv, sync


def uv_runner(uv: Path, log: list, **kw) -> R.RecordingRunner:
    venv, sync = fake_uv(log, **kw)
    return R.RecordingRunner({(str(uv), "venv"): venv, (str(uv), "pip"): sync})


class FakeResponse:
    """Minimal urlopen() result: .status, .headers, .read(n), context manager."""

    def __init__(self, body: bytes, status=200, headers=None):
        self._buf = io.BytesIO(body)
        self.status = status
        self.headers = email.message.Message()
        for k, v in (headers or {}).items():
            self.headers[k] = v

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def close(self):
        pass


def main() -> int:
    checks: list[tuple[str, bool]] = []

    def check(name, cond):
        checks.append((name, bool(cond)))

    tmp_ctx = tempfile.TemporaryDirectory()
    tmp = Path(tmp_ctx.name)
    nofail_sleep = mock.patch.object(F, "_sleep", lambda s: None)
    nofail_sleep.start()
    try:
        # ───────────────────────── stdlib-only imports ─────────────────────────
        for mod in MODULES:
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

        # ───────────────────────── runner ─────────────────────────
        cwd = tmp / "run dir é"
        cwd.mkdir()
        child = ("import os, sys; print(os.getcwd()); print(sys.argv[1]); "
                 "print(os.environ.get('EASE_T')); print('PATH' in os.environ); "
                 "print('erré', file=sys.stderr); sys.exit(3)")
        hostile = "$HOME; echo pwned && exit 9"
        r = R.Runner().run([Path(sys.executable), "-c", child, hostile],
                           env={"EASE_T": "valüe", "PYTHONIOENCODING": "utf-8"}, cwd=cwd, timeout=60)
        out = r.stdout.splitlines()
        check("Runner returns the exit code", r.returncode == 3)
        check("Runner honours cwd (spaces + non-ASCII)", os.path.realpath(out[0]) == os.path.realpath(cwd))
        check("Runner passes arguments literally (no shell)", out[1] == hostile)
        check("Runner sets env vars (UTF-8 text)", out[2] == "valüe")
        check("Runner layers env over the current environment (PATH kept)", out[3] == "True")
        check("Runner captures stderr as text", r.stderr.strip() == "erré")

        rr = R.RecordingRunner({
            ("icacls", "C:\\x"): subprocess.CompletedProcess(["icacls"], 5, "", "Access is denied."),
            ("boom", "now"): RuntimeError("power cut"),
            ("seq", "x"): [subprocess.CompletedProcess(["seq"], 1, "", ""),
                           subprocess.CompletedProcess(["seq"], 0, "second", "")],
            ("fn", "x"): lambda args, **kw: subprocess.CompletedProcess(args, 0, kw["cwd"].name, ""),
        })
        a = rr.run(["git", "status"])
        b = rr.run(["icacls", Path("C:\\x"), "/Q"], env={"A": "1"}, cwd=tmp, timeout=5)
        ok_raise, _ = raises(RuntimeError, rr.run, ["boom", "now"])
        s1, s2, s3 = rr.run(["seq", "x"]), rr.run(["seq", "x"]), rr.run(["seq", "x"])
        f1 = rr.run(["fn", "x"], cwd=cwd)
        check("RecordingRunner: unscripted call → success, empty output", a.returncode == 0 and a.stdout == "")
        check("RecordingRunner: scripted by tuple(args[:2])", b.returncode == 5 and "denied" in b.stderr)
        check("RecordingRunner: a scripted exception is raised", ok_raise)
        check("RecordingRunner: a scripted list is replayed in order (last repeats)",
              (s1.returncode, s2.stdout, s3.stdout) == (1, "second", "second"))
        check("RecordingRunner: a scripted callable gets args and cwd", f1.stdout == cwd.name)
        check("RecordingRunner: calls compare equal to their argument lists (as str)",
              rr.calls[1] == ["icacls", "C:\\x", "/Q"] and rr.calls[0] == ["git", "status"])
        check("RecordingRunner: env / cwd / timeout recorded",
              rr.calls[1].env == {"A": "1"} and rr.calls[1].cwd == tmp and rr.calls[1].timeout == 5)
        check("RecordingRunner: every call recorded (even the one that raised)", len(rr.calls) == 7)

        # ───────────────────────── layout.paths ─────────────────────────
        root = tmp / "root"
        p = L.paths(root)
        check("Paths fields exactly as planned (names + order)",
              [f.name for f in dataclasses.fields(L.Paths)] == PATH_FIELDS)
        expect = {
            "root": root, "versions": root / "versions", "envs": root / "envs", "shared": root / "shared",
            "uv_dir": root / "shared" / "uv", "python_dir": root / "shared" / "python",
            "uv_cache": root / "shared" / "uv-cache", "models": root / "shared" / "models",
            "ffmpeg": root / "shared" / "ffmpeg", "manager": root / "manager", "data": root / "data",
            "runs": root / "data" / "runs", "exports": root / "data" / "exports",
            "reports": root / "data" / "install_reports", "logs": root / "logs",
            "state_file": root / "state.json",
        }
        check("Paths values match the planned layout", all(getattr(p, k) == v for k, v in expect.items()))

        # ───────────────────────── state.json ─────────────────────────
        check("read_state: missing state.json → {}", L.read_state(p) == {})
        st1 = {"current": "2026.10.28.1", "previous": None, "python": "C:\\x\\python.exe", "uv": "C:\\x\\uv.exe"}
        L.write_state(p, st1)
        check("write_state → read_state round-trips", L.read_state(p) == st1)
        check("write_state leaves no state.json.tmp", not (root / "state.json.tmp").exists())
        st2 = dict(st1, current="2026.10.29.1", previous="2026.10.28.1")
        with mock.patch("os.replace", side_effect=OSError("simulated crash before replace")):
            crashed, _ = raises(OSError, L.write_state, p, st2)
        check("crash between temp write and replace → write_state raises", crashed)
        check("… and the old state.json is intact", L.read_state(p) == st1)
        (root / "state.json.tmp").write_text("{half a fil", encoding="utf-8")   # a real crash's leftover
        check("a leftover state.json.tmp is ignored by read_state", L.read_state(p) == st1)
        L.write_state(p, st2)
        check("next write_state succeeds over a leftover tmp", L.read_state(p) == st2
              and not (root / "state.json.tmp").exists())

        # ───────────────────────── Users grant ─────────────────────────
        rr = R.RecordingRunner()
        with fake_windows():
            L.grant_users_modify(root, rr)
        check("grant_users_modify (Windows) issues exactly the planned icacls command",
              rr.calls == [["icacls", str(root), "/grant", "*S-1-5-32-545:(OI)(CI)M", "/T", "/C", "/Q"]])
        rr = R.RecordingRunner()
        L.grant_users_modify(root, rr)
        check("grant_users_modify is a no-op off Windows", rr.calls == [])
        rr = R.RecordingRunner({("icacls", str(root)): subprocess.CompletedProcess([], 5, "", "Access is denied.")})
        with fake_windows():
            ok, e = raises(L.LayoutError, L.grant_users_modify, root, rr)
        check("grant_users_modify failure → LayoutError with a plain message", ok and "Traceback" not in str(e))

        # ───────────────────────── link_dir ─────────────────────────
        target_a, target_b = tmp / "envs" / "main-aaa", tmp / "envs" / "main-bbb"
        target_a.mkdir(parents=True)
        target_b.mkdir(parents=True)
        (target_a / "marker").write_text("A")
        vdir = tmp / "versions" / "2026.10.28.1"
        vdir.mkdir(parents=True)
        link = vdir / ".venv"
        rr = R.RecordingRunner()
        with fake_windows():
            L.link_dir(link, target_a, rr)
        check("link_dir (Windows) issues exactly cmd /c mklink /J <link> <target>",
              rr.calls == [["cmd", "/c", "mklink", "/J", str(link), str(target_a)]])
        rr = R.RecordingRunner({("cmd", "/c"): subprocess.CompletedProcess([], 1, "", "Cannot create a file")})
        with fake_windows():
            ok, _ = raises(L.LinkError, L.link_dir, link, target_a, rr)
        check("link_dir (Windows) mklink failure → LinkError", ok)

        L.link_dir(link, target_a, R.RecordingRunner())
        check("link_dir (macOS) creates a symlink to the target",
              link.is_symlink() and (link / "marker").read_text() == "A")
        L.link_dir(link, target_b, R.RecordingRunner())
        check("link_dir replaces an existing link", link.is_symlink() and Path(os.readlink(link)) == target_b)
        check("… without touching the old link's target", (target_a / "marker").read_text() == "A")
        check("is_link sees the symlink", L.is_link(link) and not L.is_link(target_a))

        real = vdir / "weights"
        real.mkdir()
        (real / "keep.pth").write_text("real data")
        ok, _ = raises(L.LinkError, L.link_dir, real, target_a, R.RecordingRunner())
        check("link_dir refuses to replace a real directory", ok)
        check("… and leaves its contents alone", (real / "keep.pth").read_text() == "real data")
        rr = R.RecordingRunner()
        with fake_windows():
            ok, _ = raises(L.LinkError, L.link_dir, real, target_a, rr)
        check("link_dir (Windows) refuses a real directory before running mklink", ok and rr.calls == [])
        ok, _ = raises(L.LinkError, L.link_dir, vdir / "x", tmp / "no-such-target", R.RecordingRunner())
        check("link_dir refuses a missing target (no dangling links)", ok and not os.path.lexists(vdir / "x"))

        # cmd.exe would split `R&D` at '&' (no spaces → no quotes) and expand %NAME% even in quotes
        rnd = tmp / "Users" / "R&D" / "EASE"
        rnd_env = rnd / "envs" / "main-aaa"
        rnd_env.mkdir(parents=True)
        rnd_link = rnd / "versions" / "2026.10.28.1" / ".venv"
        rnd_link.parent.mkdir(parents=True)
        os.symlink(target_a, rnd_link)                          # an older link that must survive a refusal
        rr = R.RecordingRunner()
        with fake_windows():
            ok, e = raises(L.LinkError, L.link_dir, rnd_link, rnd_env, rr)
        check("link_dir (Windows) refuses a path with '&' before running cmd (plain LinkError)",
              ok and rr.calls == [] and "&" in str(e) and "Traceback" not in str(e))
        check("… and leaves the existing link alone", rnd_link.is_symlink()
              and Path(os.readlink(rnd_link)) == target_a)
        pct = tmp / "pct %USERNAME% x"
        pct.mkdir()
        rr = R.RecordingRunner()
        with fake_windows():
            ok, _ = raises(L.LinkError, L.link_dir, vdir / "pct-link", pct, rr)
        check("link_dir (Windows) refuses a target with '%' (cmd expands it even in quotes)",
              ok and rr.calls == [] and not os.path.lexists(vdir / "pct-link"))
        L.link_dir(vdir / "pct-link", pct, R.RecordingRunner())
        check("… while a symlink (macOS) to the same folder is fine", (vdir / "pct-link").is_symlink())
        os.unlink(vdir / "pct-link")

        # ───────────────────────── choose_root ─────────────────────────
        with mock.patch.dict(os.environ, {"EASE_ROOT": str(tmp / "forced root")}):
            check("choose_root: EASE_ROOT wins", L.choose_root() == tmp / "forced root"
                  and L.choose_root(per_user=True) == tmp / "forced root")

        cand = tmp / "cand"
        pdata, public, local = cand / "ProgramData", cand / "Public", cand / "Local é"
        for d in (pdata, public, local):
            d.mkdir(parents=True)
        with mock.patch.dict(os.environ, {"ProgramData": str(pdata), "PUBLIC": str(public),
                                          "LOCALAPPDATA": str(local)}):
            for k in ("EASE_ROOT", "PROGRAMDATA", "LocalAppData"):
                os.environ.pop(k, None)
            check("choose_root: %ProgramData%\\EASE is the first choice", L.choose_root() == pdata / "EASE")
            check("… and the probe leaves no test folder behind",
                  [n for n in os.listdir(pdata / "EASE")] == [])

            os.rmdir(pdata / "EASE")
            os.chmod(pdata, 0o555)                               # ProgramData not writable
            try:
                check("choose_root: blocked ProgramData → %PUBLIC%\\EASE", L.choose_root() == public / "EASE")
                if (public / "EASE").exists():
                    os.rmdir(public / "EASE")
                os.chmod(public, 0o555)
                ok, e = raises(L.RootUnavailable, L.choose_root)
                check("choose_root: both blocked → RootUnavailable (plain message)",
                      ok and "Traceback" not in str(e) and len(str(e)) > 20)
                check("RootUnavailable is an Exception", issubclass(L.RootUnavailable, Exception))
                check("choose_root(per_user=True) → %LOCALAPPDATA%\\EASE", L.choose_root(per_user=True) == local / "EASE")
            finally:
                os.chmod(pdata, 0o755)
                os.chmod(public, 0o755)

            (public / "EASE").mkdir(exist_ok=True)
            (public / "EASE" / "state.json").write_text('{"current": "2026.10.28.1"}', encoding="utf-8")
            check("choose_root: an existing install wins over an empty writable ProgramData",
                  L.choose_root() == public / "EASE")
            os.chmod(public / "EASE", 0o555)
            try:
                ok, e = raises(L.RootUnavailable, L.choose_root)
                check("choose_root: existing install not writable → RootUnavailable (no silent switch)", ok)
            finally:
                os.chmod(public / "EASE", 0o755)
            ok, e = raises(L.RootUnavailable, L.choose_root, python=tmp / "no-python-here")
            check("choose_root: a folder where Python cannot run a script is not usable", ok)

            # A rule that blocks PROGRAMS under ProgramData (AppLocker / software restriction) lets
            # the script probe through, but would later block shared/uv/uv.exe and shared/python.
            (public / "EASE" / "state.json").unlink()
            gated = tmp / "uv-probe" / "uv"
            gated.parent.mkdir()
            gated.write_text('#!/bin/sh\ncase "$0" in *ProgramData*) exit 126;; esac\necho "uv 0.13.6"\n')
            os.chmod(gated, 0o755)
            check("choose_root(exe=uv): a copy of uv that may not run from ProgramData → %PUBLIC%\\EASE",
                  L.choose_root(exe=gated) == public / "EASE")
            free = tmp / "uv-probe" / "uv-free"
            free.write_text('#!/bin/sh\necho "uv 0.13.6"\n')
            os.chmod(free, 0o755)
            check("choose_root(exe=uv): uv runs from ProgramData → %ProgramData%\\EASE, no probe copy left",
                  L.choose_root(exe=free) == pdata / "EASE"
                  and not [n for d in (pdata / "EASE", public / "EASE") if d.is_dir()
                           for n in os.listdir(d) if n.startswith(".ease-probe")])

        check("free_bytes > 0", L.free_bytes(tmp) > 0)
        check("free_bytes works for a folder that does not exist yet",
              L.free_bytes(tmp / "not" / "yet") == L.free_bytes(tmp) or L.free_bytes(tmp / "not" / "yet") > 0)

        # ───────────────────────── envs ─────────────────────────
        eroot = tmp / "eroot"
        ep = L.paths(eroot)
        lock = tmp / "requirements-face.lock"
        lock.write_bytes(b"six==1.17.0\n")
        h1 = E.lock_hash(lock)
        lock2 = tmp / "requirements-face-2.lock"
        lock2.write_bytes(b"six==1.17.1\n")
        check("lock_hash is 12 lowercase hex chars", len(h1) == 12 and all(c in "0123456789abcdef" for c in h1))
        check("lock_hash = first 12 hex of SHA-256 of the bytes", h1 == sha(b"six==1.17.0\n")[:12])
        check("lock_hash changes when one byte changes", E.lock_hash(lock2) != h1)
        check("env_path = envs/<name>-<lock_hash>", E.env_path(ep, "face", lock) == ep.envs / f"face-{h1}")
        check("uv_env has exactly the planned variables (incl. the Windows certificate store)", E.uv_env(ep) == {
            "UV_CACHE_DIR": str(ep.uv_cache), "UV_PYTHON_INSTALL_DIR": str(ep.python_dir),
            "UV_NO_MODIFY_PATH": "1", "UV_PYTHON_PREFERENCE": "only-managed", "UV_SYSTEM_CERTS": "1"})
        with fake_windows():
            check("env_python (Windows) = Scripts/python.exe",
                  E.env_python(tmp / "e") == tmp / "e" / "Scripts" / "python.exe")
        check("env_python (macOS) = bin/python", E.env_python(tmp / "e") == tmp / "e" / "bin" / "python")

        uv = ep.uv_dir / "uv"
        target = E.env_path(ep, "face", lock)
        building = target.with_name(target.name + ".building")
        building.mkdir(parents=True)
        (building / "stale-half-built").write_text("x")          # leftover from an interrupted build
        log: list = []
        rr = uv_runner(uv, log)
        got = E.ensure_env(ep, uv, "face", lock, rr)
        check("ensure_env returns envs/<name>-<hash>", got == target and E.env_python(target).exists())
        check("ensure_env removed the stale .building before uv venv ran", log[0] == ("venv", False))
        check("ensure_env: uv venv, uv pip sync, then uv pip check (three calls)",
              [c[1:3] for c in rr.calls] == [["venv", "--no-config"], ["pip", "sync"], ["pip", "check"]])
        venv_call, sync_call, check_call = rr.calls
        check("uv pip check: --python <building python>, with uv_env (its result is only logged)",
              check_call[check_call.index("--python") + 1] == str(E.env_python(building))
              and check_call.env == E.uv_env(ep) and "--no-config" in check_call)
        check("the finished environment carries the build-complete marker (its lock hash)",
              (target / E.COMPLETE).read_text(encoding="ascii").strip() == h1)
        check("uv venv: --python 3.11 into <target>.building",
              venv_call[0] == str(uv) and venv_call[-1] == str(building)
              and venv_call[venv_call.index("--python") + 1] == "3.11")
        check("uv pip sync: --python <building python> <lockfile>",
              sync_call[sync_call.index("--python") + 1] == str(E.env_python(building))
              and sync_call[-1] == str(lock))
        check("uv commands run with uv_env", venv_call.env == E.uv_env(ep) and sync_call.env == E.uv_env(ep))
        check("uv commands ignore uv.toml / pyproject config files (--no-config)",
              "--no-config" in venv_call and "--no-config" in sync_call)
        check("no .building left after a build", no_leftovers(ep.envs) and not building.exists())

        rr = uv_runner(uv, [])
        E.ensure_env(ep, uv, "face", lock, rr)
        check("ensure_env is skipped when the target exists (no uv calls)", rr.calls == [])

        rr = uv_runner(uv, [], sync_rc=1)
        ok, e = raises(E.EnvError, E.ensure_env, ep, uv, "face", lock2, rr)
        target2 = E.env_path(ep, "face", lock2)
        check("uv pip sync failure → EnvError with a plain message",
              ok and "Traceback" not in str(e) and "network went away" in e.details)
        check("… no .building and no half-built env left", no_leftovers(ep.envs) and not target2.exists())

        rr = uv_runner(uv, [], sync_raises=KeyboardInterrupt())
        ok, _ = raises(KeyboardInterrupt, E.ensure_env, ep, uv, "face", lock2, rr)
        check("an interrupted build propagates the interruption", ok and not target2.exists())
        rr = uv_runner(uv, [])
        check("re-running after the interruption finishes cleanly",
              E.ensure_env(ep, uv, "face", lock2, rr) == target2 and no_leftovers(ep.envs))

        rr = R.RecordingRunner({(str(uv), "venv"): lambda args, **kw: None})   # "succeeds" but makes nothing
        lock3 = tmp / "requirements-main.lock"
        lock3.write_bytes(b"x==1\n")
        ok, _ = raises(E.EnvError, E.ensure_env, ep, uv, "main", lock3, rr)
        check("a build that produces no Python → EnvError, nothing renamed",
              ok and not E.env_path(ep, "main", lock3).exists())

        with mock.patch.object(E, "remove_tree", side_effect=PermissionError("python.exe in use")):
            ok, e = raises(E.EnvError, E.ensure_env, ep, uv, "main", lock3, uv_runner(uv, []))
        check("a stale .building that cannot be cleared → EnvError (plain), no uv calls",
              ok and "in use" in e.details)
        with mock.patch.object(E, "rename_dir", side_effect=OSError(5, "some other rename failure")):
            ok, e = raises(E.EnvError, E.ensure_env, ep, uv, "main", lock3, uv_runner(uv, []))
        check("the final rename failing (not antivirus) → EnvError (plain), .building cleaned up",
              ok and "rename failure" in e.details and no_leftovers(ep.envs)
              and not E.env_path(ep, "main", lock3).exists())

        epw = L.paths(tmp / "eroot-2")                # its own envs/: the gc_envs checks below count ep's
        rr = uv_runner(uv, [], check_rc=1)
        lock_c = tmp / "requirements-outcomes.lock"
        lock_c.write_bytes(b"tqdm==4.67.1\n")
        check("uv pip check reporting a problem is only logged: the environment is still built",
              E.ensure_env(epw, uv, "voice", lock_c, rr) == E.env_path(epw, "voice", lock_c)
              and no_leftovers(epw.envs))

        # Windows: Defender scans a fresh environment's files and the rename keeps failing (WinError 5)
        slept: list = []
        denied = PermissionError(13, "Access is denied")
        denied.winerror = 5
        lock4 = tmp / "requirements-face-4.lock"
        lock4.write_bytes(b"torch==2.12.0\n")
        target4 = E.env_path(epw, "face", lock4)
        building4 = target4.with_name(target4.name + E.BUILDING)
        with fake_windows():
            with mock.patch.object(L, "_replace", side_effect=[denied] * 6 + [None]) as rep, \
                    mock.patch.object(L, "_sleep", slept.append):
                L.rename_dir(tmp / "a", tmp / "b")
            check("rename_dir (Windows): access denied 6 times, then OK → renamed after growing pauses "
                  "(well under a minute)", rep.call_count == 7 and slept == [0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
            slept.clear()
            with mock.patch.object(L, "_replace", side_effect=denied), \
                    mock.patch.object(L, "_sleep", slept.append):
                ok, e = raises(L.StillScanning, L.rename_dir, tmp / "a", tmp / "b")
            check("rename_dir (Windows): still denied after about a minute → StillScanning (plain "
                  "message about security scanning)",
                  ok and 60 <= sum(slept) <= 70 and "security scanning" in str(e)
                  and isinstance(e, L.LayoutError))
            with mock.patch.object(L, "_replace", side_effect=denied), \
                    mock.patch.object(L, "_sleep", lambda s: None):
                rr = uv_runner(uv, [])
                ok, e = raises(E.EnvError, E.ensure_env, epw, uv, "face", lock4, rr)
            check("a finished environment whose rename stays blocked → EnvError ('wait a few minutes'), "
                  "the complete .building is KEPT (marker + Python)",
                  ok and "Wait a few minutes" in str(e) and building4.is_dir()
                  and E.is_complete_build(building4) and not target4.exists())
            rr = uv_runner(uv, [])
            got4 = E.ensure_env(epw, uv, "face", lock4, rr)
            check("the next run only renames the kept build (no uv calls, no rebuild)",
                  got4 == target4 and rr.calls == [] and E.env_python(target4).is_file()
                  and not building4.exists())
        half = epw.envs / "face-0123456789ab.building"
        (half / "Lib").mkdir(parents=True)
        check("is_complete_build: an interrupted build (no marker) is not complete; one whose marker "
              "names another lock hash is not either",
              not E.is_complete_build(half)
              and (half.joinpath(E.COMPLETE).write_text("ffffffffffff\n") or True)
              and not E.is_complete_build(half))
        L.remove_tree(half)

        outside = tmp / "outside-dir"
        outside.mkdir()
        (outside / "precious").write_text("keep me")
        os.symlink(outside, ep.envs / "weird-link")
        (ep.envs / "main-dead.building").mkdir()
        (ep.envs / "voice-old.deleting").mkdir()
        old = ep.envs / "voice-0123456789ab"
        (old / "bin").mkdir(parents=True)
        removed = E.gc_envs(ep, {target, Path(str(target2))})
        left = sorted(os.listdir(ep.envs))
        check("gc_envs keeps exactly the envs it is told to keep", left == sorted([target.name, target2.name]))
        check("gc_envs returns what it removed",
              sorted(x.name for x in removed) == sorted(["weird-link", "main-dead.building",
                                                          "voice-old.deleting", "voice-0123456789ab"]))
        check("gc_envs never follows a link out of envs/", (outside / "precious").read_text() == "keep me")
        check("gc_envs on a missing envs/ folder → []", E.gc_envs(L.paths(tmp / "empty-root"), set()) == [])

        # keep given as each kept version's links (versions/<v>/.venv → envs/main-…)
        gp = L.paths(tmp / "gc root")
        cur_env, prev_env, old_env = (gp.envs / f"main-{c * 12}" for c in "abc")
        for d in (cur_env, prev_env, old_env):
            (d / "bin").mkdir(parents=True)
        cur_v, prev_v = gp.versions / "2026.10.29.1", gp.versions / "2026.10.28.1"
        L.link_dir(cur_v / ".venv", cur_env, R.RecordingRunner())
        L.link_dir(prev_v / ".venv", prev_env, R.RecordingRunner())
        removed = E.gc_envs(gp, {cur_v / ".venv", prev_v / ".venv"})
        check("gc_envs: keep given as version links → the linked environments are kept",
              sorted(os.listdir(gp.envs)) == sorted([cur_env.name, prev_env.name])
              and [x.name for x in removed] == [old_env.name])
        check("… and both version links still resolve",
              (cur_v / ".venv" / "bin").is_dir() and (prev_v / ".venv" / "bin").is_dir())
        (old_env / "bin").mkdir(parents=True)
        elsewhere = tmp / "not-an-env"
        elsewhere.mkdir()
        for label, bad_keep in [
                ("a keep entry outside envs/", {cur_v / ".venv", elsewhere}),
                ("a keep entry that is a version folder, not an environment", {cur_v / ".venv", cur_v}),
                ("a keep entry that does not exist", {cur_v / ".venv", gp.envs / "main-dddddddddddd"}),
                ("a keep entry that is a dangling link", {cur_v / ".venv", gp.versions / "gone" / ".venv"}),
                ("an empty keep set", set())]:
            if "dangling" in label:
                (gp.versions / "gone").mkdir(exist_ok=True)
                with contextlib.suppress(FileExistsError):
                    os.symlink(gp.envs / "main-eeeeeeeeeeee", gp.versions / "gone" / ".venv")
            warned = []
            with mock.patch.object(E.log, "warning", lambda *a, **k: warned.append(a)):
                removed = E.gc_envs(gp, bad_keep)
            check(f"gc_envs: {label} → nothing deleted (and a warning logged)",
                  removed == [] and len(warned) == 1
                  and sorted(os.listdir(gp.envs)) == sorted([cur_env.name, prev_env.name, old_env.name]))

        # ───────────────────────── fetch ─────────────────────────
        src_dir = tmp / "srv"
        src_dir.mkdir()
        payload = os.urandom(300_000)
        src = src_dir / "face_landmarker.task"
        src.write_bytes(payload)
        url = src.as_uri()
        models = tmp / "models"
        dest = models / "mediapipe" / "face_landmarker.task"
        seen = []
        got = F.fetch(url, dest, sha(payload), len(payload), progress=lambda d, t: seen.append((d, t)))
        check("fetch file:// with the right hash → file present", got == dest and dest.read_bytes() == payload)
        check("fetch leaves no .part", no_leftovers(dest.parent))
        check("fetch reports progress ending at (size, size)", seen and seen[-1] == (len(payload), len(payload)))

        opens = []
        real_open = F._urlopen
        with mock.patch.object(F, "_urlopen", lambda *a, **k: opens.append(a) or real_open(*a, **k)):
            F.fetch(url, dest, sha(payload), len(payload))
        check("an already-correct file is not downloaded again (0 URL opens)", opens == [])

        bad = models / "openface" / "MTL_backbone.pth"
        ok, e = raises(F.FetchError, F.fetch, url, bad, sha(b"something else"), len(payload))
        check("wrong hash → FetchError", ok and "Traceback" not in str(e))
        check("… no file and no .part left", not bad.exists() and no_leftovers(bad.parent))
        ok, _ = raises(F.FetchError, F.fetch, url, bad, sha(payload), len(payload) + 1)
        check("wrong size → FetchError, no file, no .part", ok and not bad.exists() and no_leftovers(bad.parent))
        ok, _ = raises(F.FetchError, F.fetch, "http://example.invalid/x", bad, sha(payload), None)
        check("plain http:// URLs are refused", ok)

        dest.write_bytes(b"corrupted old copy")
        F.fetch(url, dest, sha(payload), len(payload))
        check("a mismatched existing file is re-downloaded and replaced", dest.read_bytes() == payload)

        stale = models / "x" / "file.bin"
        stale.parent.mkdir(parents=True)
        (stale.parent / "file.bin.part").write_bytes(b"\0" * 1000)        # garbage from an older run
        F.fetch(url, stale, sha(payload), len(payload))
        check("a stale .part is not trusted (server ignored Range → restart)",
              stale.read_bytes() == payload and no_leftovers(stale.parent))

        done_dest = models / "done" / "d.bin"
        done_dest.parent.mkdir(parents=True)
        (done_dest.parent / "d.bin.part").write_bytes(payload)       # crash between fsync and replace
        opens = []
        with mock.patch.object(F, "_urlopen", lambda *a, **k: opens.append(a) or real_open(*a, **k)):
            F.fetch(url, done_dest, sha(payload), len(payload))
        check("a complete, correct .part is moved into place without downloading again (0 URL opens)",
              opens == [] and done_dest.read_bytes() == payload and no_leftovers(done_dest.parent))
        same_size = models / "samesize" / "s.bin"
        same_size.parent.mkdir(parents=True)
        (same_size.parent / "s.bin.part").write_bytes(b"\0" * len(payload))   # full-size but wrong
        F.fetch(url, same_size, sha(payload), len(payload))
        check("a full-size .part with the wrong bytes is downloaded again",
              same_size.read_bytes() == payload and no_leftovers(same_size.parent))

        ro_dir = models / "read only"
        ro_dir.mkdir()
        os.chmod(ro_dir, 0o555)                                      # this account cannot write here
        sleeps, opens = [], []
        try:
            with mock.patch.object(F, "_sleep", sleeps.append), \
                 mock.patch.object(F, "_urlopen", lambda *a, **k: opens.append(a) or real_open(*a, **k)):
                ok, e = raises(F.FetchError, F.fetch, url, ro_dir / "y.bin", sha(payload), len(payload))
                ok2, e2 = raises(F.FetchError, F.fetch, url, ro_dir / "sub" / "y.bin", sha(payload), len(payload))
        finally:
            os.chmod(ro_dir, 0o755)
        check("read-only destination → FetchError about saving / permission, not the internet",
              ok and "permission" in str(e) and "internet" not in str(e) and str(ro_dir) in str(e))
        check("… without retrying or waiting (local errors are not network errors)",
              sleeps == [] and len(opens) <= 1)
        check("a destination folder that cannot be created → FetchError (plain), not a raw OSError",
              ok2 and "permission" in str(e2) and "internet" not in str(e2))
        check("… nothing left in the read-only folder", os.listdir(ro_dir) == [])

        in_use = {"n": 0}

        def held_once(path, mode="r", *a, **k):          # Windows: antivirus holds the new .part
            if str(path).endswith(".part") and "b" in mode and in_use["n"] == 0:
                in_use["n"] += 1
                e = PermissionError(13, "The process cannot access the file", str(path))
                e.winerror = 32
                raise e
            return open(path, mode, *a, **k)
        av_dest = models / "av" / "a.bin"
        sleeps = []
        with mock.patch.object(F, "_sleep", sleeps.append), mock.patch.object(F, "open", held_once, create=True):
            failed, _ = raises(F.FetchError, F.fetch, url, av_dest, sha(payload), len(payload))
        check("a .part briefly held by another program (Windows sharing violation) is retried",
              not failed and in_use["n"] == 1 and len(sleeps) == 1 and av_dest.read_bytes() == payload)

        calls = {"n": 0}

        def flaky(req, timeout):
            calls["n"] += 1
            if calls["n"] < 3:
                raise urllib.error.URLError("Wi-Fi dropped")
            return real_open(req, timeout)
        flaky_dest = models / "flaky" / "f.bin"
        with mock.patch.object(F, "_urlopen", flaky):
            F.fetch(url, flaky_dest, sha(payload), len(payload))
        check("network errors are retried (2 failures, then success)",
              calls["n"] == 3 and flaky_dest.read_bytes() == payload)
        with mock.patch.object(F, "_urlopen", lambda req, timeout: (_ for _ in ()).throw(
                urllib.error.URLError("offline"))):
            ok, e = raises(F.FetchError, F.fetch, "https://example.invalid/f.bin",
                           models / "off" / "f.bin", sha(payload), len(payload))
        check("offline after all retries → FetchError (plain message)", ok and "offline" in e.details)

        half = len(payload) // 2
        resume_dest = models / "resume" / "r.bin"
        resume_dest.parent.mkdir(parents=True)
        (resume_dest.parent / "r.bin.part").write_bytes(payload[:half])
        ranges = []

        def ranged(req, timeout):
            rng = req.get_header("Range")
            ranges.append(rng)
            start = int(rng.split("=")[1].rstrip("-"))
            body = payload[start:]
            return FakeResponse(body, 206, {"Content-Range": f"bytes {start}-{len(payload) - 1}/{len(payload)}",
                                            "Content-Length": str(len(body))})
        with mock.patch.object(F, "_urlopen", ranged):
            F.fetch("https://example.invalid/r.bin", resume_dest, sha(payload), len(payload))
        check("an interrupted download resumes from its .part (HTTP Range)",
              ranges == [f"bytes={half}-"] and resume_dest.read_bytes() == payload
              and no_leftovers(resume_dest.parent))

        def short(req, timeout):
            return FakeResponse(payload[:1000], 200, {"Content-Length": str(len(payload))})
        short_dest = models / "short" / "s.bin"
        with mock.patch.object(F, "_urlopen", short):
            ok, _ = raises(F.FetchError, F.fetch, "https://example.invalid/s.bin", short_dest,
                           sha(payload), len(payload))
        check("a connection that keeps closing early → FetchError, no file", ok and not short_dest.exists())

        def http_404(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", email.message.Message(), None)
        n404 = {"n": 0}

        def counting_404(req, timeout):
            n404["n"] += 1
            return http_404(req, timeout)
        with mock.patch.object(F, "_urlopen", counting_404):
            ok, _ = raises(F.FetchError, F.fetch, "https://example.invalid/gone", models / "g" / "g.bin",
                           sha(payload), None)
        check("HTTP 404 → FetchError without pointless retries", ok and n404["n"] == 1)

        # fetch_unpinned: the newest release zip from GitHub (checked by its signature afterwards)
        rel = models / "release" / "ease-latest-download.zip"
        got = F.fetch_unpinned(url, rel, len(payload))
        check("fetch_unpinned file:// → the file, no .part", got == rel and rel.read_bytes() == payload
              and no_leftovers(rel.parent))
        ok, e = raises(F.FetchError, F.fetch_unpinned, "http://github.com/x/ease-latest.zip",
                       models / "plain" / "z.zip", 10 ** 6)
        check("fetch_unpinned: plain http:// refused (nothing created)", ok and "https" in str(e)
              and not (models / "plain").exists())
        opens = []
        with mock.patch.object(F, "_urlopen", lambda *a, **k: opens.append(a) or real_open(*a, **k)):
            ok, e = raises(F.FetchError, F.fetch_unpinned, url, rel, len(payload) - 1)
        check("fetch_unpinned: more bytes than max_bytes → FetchError at once (no retry); the existing "
              "file is left as it was and no .part is left",
              ok and len(opens) == 1 and "larger than expected" in str(e) and rel.read_bytes() == payload
              and no_leftovers(rel.parent))

        def announced_big(req, timeout):
            opens.append(req)
            return FakeResponse(b"PK", 200, {"Content-Length": str(10 ** 9)})
        opens = []
        big = models / "big" / "b.zip"
        with mock.patch.object(F, "_urlopen", announced_big):
            ok, e = raises(F.FetchError, F.fetch_unpinned, "https://example.invalid/b.zip", big, 10 ** 6)
        check("fetch_unpinned: a Content-Length above max_bytes → refused before reading, nothing left",
              ok and len(opens) == 1 and not big.exists() and no_leftovers(big.parent))
        n404["n"] = 0
        with mock.patch.object(F, "_urlopen", counting_404):
            ok, _ = raises(F.FetchError, F.fetch_unpinned, "https://example.invalid/gone", big, 10 ** 6)
        check("fetch_unpinned: HTTP 404 → FetchError without retries", ok and n404["n"] == 1)
        calls["n"] = 0
        flaky_rel = models / "release" / "flaky.zip"
        sleeps = []
        with mock.patch.object(F, "_urlopen", flaky), mock.patch.object(F, "_sleep", sleeps.append):
            F.fetch_unpinned(url, flaky_rel, len(payload))
        check("fetch_unpinned: network errors are retried (2 failures, then success), with the same waits",
              calls["n"] == 3 and flaky_rel.read_bytes() == payload and sleeps == list(F.RETRY_DELAYS[:2]))
        cut = models / "release" / "cut.zip"
        cut.write_bytes(b"older download")

        def cut_short(req, timeout):
            return FakeResponse(payload[:1000], 200, {"Content-Length": str(len(payload))})
        with mock.patch.object(F, "_urlopen", cut_short):
            ok, e = raises(F.FetchError, F.fetch_unpinned, "https://example.invalid/c.zip", cut, len(payload))
        check("fetch_unpinned: a connection that keeps closing early → FetchError after the retries "
              "(plain), the file already there unchanged, no .part left",
              ok and "internet" in str(e) and cut.read_bytes() == b"older download" and no_leftovers(cut.parent))
        # "Update EASE"'s online look: a blocked GitHub must not keep someone waiting minutes
        timeouts, sleeps = [], []

        def blocked(req, timeout):
            timeouts.append(timeout)
            raise urllib.error.URLError("blocked by the hospital network")
        with mock.patch.object(F, "_urlopen", blocked), mock.patch.object(F, "_sleep", sleeps.append):
            ok, _ = raises(F.FetchError, F.fetch_unpinned, "https://example.invalid/l.zip", big, 10 ** 6,
                           retries=1, timeout=20)
        check("fetch_unpinned(retries=1, timeout=20): 2 attempts, 20 s socket timeout, one 3 s wait",
              ok and timeouts == [20, 20] and sleeps == [F.RETRY_DELAYS[0]] and no_leftovers(big.parent))

        # extract_members (ffmpeg zip layout: one top-level folder)
        zpath = tmp / "ffmpeg-7.1-essentials_build.zip"
        exe, probe = b"MZ ffmpeg" * 100, b"MZ ffprobe" * 100
        with zipfile.ZipFile(zpath, "w") as z:
            z.writestr("ffmpeg-7.1-essentials_build/bin/ffmpeg.exe", exe)
            z.writestr("ffmpeg-7.1-essentials_build/bin/ffprobe.exe", probe)
            z.writestr("ffmpeg-7.1-essentials_build/doc/readme.txt", "doc")
        ff = tmp / "shared" / "ffmpeg"
        outs = F.extract_members(zpath, ["bin/ffmpeg.exe", "bin/ffprobe.exe"], ff)
        check("extract_members flattens to basenames",
              outs == [ff / "ffmpeg.exe", ff / "ffprobe.exe"]
              and (ff / "ffmpeg.exe").read_bytes() == exe and (ff / "ffprobe.exe").read_bytes() == probe)
        check("extract_members writes nothing else", sorted(os.listdir(ff)) == ["ffmpeg.exe", "ffprobe.exe"])
        ok, _ = raises(F.FetchError, F.extract_members, zpath, ["bin/ffplay.exe"], ff)
        check("extract_members: a missing member → FetchError", ok and no_leftovers(ff))

        # ───────────────────────── spaces + non-ASCII paths ─────────────────────────
        uroot = tmp / NON_ASCII / "EASE"
        up = L.paths(uroot)
        check("paths() keeps a spaced, non-ASCII root verbatim",
              str(up.runs) == str(tmp / NON_ASCII / "EASE" / "data" / "runs"))
        L.write_state(up, {"current": "v", "python": str(up.python_dir / "python.exe")})
        check("state.json under a non-ASCII root round-trips", L.read_state(up)["python"].count("José") == 1)
        usrc = tmp / NON_ASCII / "srv é" / "Landmark 68.pkl"
        usrc.parent.mkdir(parents=True)
        usrc.write_bytes(payload)
        udest = up.models / "openface" / "Landmark 68.pkl"
        F.fetch(usrc.as_uri(), udest, sha(payload), len(payload))
        check("fetch works with spaced, non-ASCII URL and destination",
              udest.read_bytes() == payload and no_leftovers(udest.parent))
        utarget = up.envs / "main-abc"
        utarget.mkdir(parents=True)
        ulink = up.versions / "2026.10.28.1" / ".venv"
        L.link_dir(ulink, utarget, R.RecordingRunner())
        check("link_dir works with a spaced, non-ASCII path", ulink.is_symlink() and ulink.resolve() == utarget.resolve())
        rr = R.RecordingRunner()
        with fake_windows():
            L.link_dir(ulink, utarget, rr)
        check("link_dir (Windows) passes spaced, non-ASCII paths verbatim (no shell quoting games)",
              rr.calls == [["cmd", "/c", "mklink", "/J", str(ulink), str(utarget)]])
    finally:
        nofail_sleep.stop()
        for dirpath, dirnames, _ in os.walk(tmp):        # undo chmods so cleanup works
            for d in dirnames:
                with contextlib.suppress(OSError):
                    os.chmod(os.path.join(dirpath, d), 0o755)
        tmp_ctx.cleanup()

    print("── EASE manager: layout, environments, downloads ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\n{sum(p for _, p in checks)}/{len(checks)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
