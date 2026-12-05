"""Run external programs for the EASE manager (Python 3.11 standard library only).

Every step that needs another program — icacls, mklink, uv, PowerShell, the app's own Python —
goes through a Runner, so tests can swap in RecordingRunner and exercise the Windows code paths
on any OS without running anything.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


def _arg(a) -> str:
    return os.fspath(a) if isinstance(a, os.PathLike) else str(a)


class Runner:
    """Runs one program and waits for it. Never uses a shell.

    `args` is the program and its arguments (str or Path); `env` holds variables to set for the
    child ON TOP OF the current environment (None = inherit unchanged), so callers can pass only
    the variables they care about without losing SystemRoot/PATH on Windows. There is no way to
    unset an inherited variable, so a profile's own settings (e.g. UV_* variables) reach the
    child; pass explicit flags where that matters. Output is captured as text: UTF-8, with
    undecodable bytes replaced (Windows tools print in the OEM code page), so text from icacls /
    mklink is fit for the log only. ANY CHILD WHOSE OUTPUT IS PARSED MUST WRITE UTF-8 — e.g. a
    Windows PowerShell 5.1 script must start with
    `[Console]::OutputEncoding = [System.Text.Encoding]::UTF8`, otherwise a path such as
    C:\\Users\\José Ramírez\\… comes back silently corrupted (é → U+FFFD), with no error.
    A non-zero exit is NOT an exception — check `returncode`. A missing program raises
    FileNotFoundError and a timeout raises subprocess.TimeoutExpired, exactly as subprocess.run.
    """

    def run(self, args: list[str], *, env: dict | None = None, cwd: Path | None = None,
            timeout: float | None = None) -> subprocess.CompletedProcess:
        argv = [_arg(a) for a in args]
        child_env = None
        if env is not None:
            child_env = dict(os.environ)
            for key, value in env.items():
                # Windows variable names are case-insensitive and os.environ upper-cases them;
                # keep one spelling so the child never sees PATH and Path side by side.
                child_env[key.upper() if os.name == "nt" else key] = _arg(value)
        return subprocess.run(
            argv,
            env=child_env,
            cwd=_arg(cwd) if cwd is not None else None,
            timeout=timeout,
            stdin=subprocess.DEVNULL,      # nothing may sit waiting for keyboard input
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )


class Call(list):
    """One recorded command. Compares equal to its argument list (all str); the keyword
    arguments it was run with are on .env / .cwd / .timeout (and the list again on .args)."""

    def __init__(self, args: list[str], env: dict | None = None, cwd: Path | None = None,
                 timeout: float | None = None):
        super().__init__(args)
        self.args = list(args)
        self.env = None if env is None else dict(env)
        self.cwd = None if cwd is None else Path(cwd)
        self.timeout = timeout

    def __repr__(self) -> str:
        extra = f", cwd={str(self.cwd)!r}" if self.cwd is not None else ""
        return f"Call({list(self)!r}{extra})"


class RecordingRunner(Runner):
    """Test double: records every call in `.calls` and runs nothing.

    `results` maps tuple(args[:2]) (as str) to what that command should do:
      • subprocess.CompletedProcess — returned as is;
      • an exception instance or class — raised (simulates a crash / interruption);
      • a callable fn(args, *, env, cwd, timeout) — called; it may create files the way the real
        program would and returns a CompletedProcess (None → success with empty output);
      • a list of any of the above — consumed in order; the last one repeats.
    Anything not in `results` gets `default` (None → returncode 0, empty stdout/stderr).
    The call is recorded before its scripted result runs, so a raising call is still in `.calls`.
    """

    def __init__(self, results: dict | None = None, *, default=None):
        self.results = dict(results or {})
        self.default = default
        self.calls: list[Call] = []

    def run(self, args: list[str], *, env: dict | None = None, cwd: Path | None = None,
            timeout: float | None = None) -> subprocess.CompletedProcess:
        argv = [_arg(a) for a in args]
        self.calls.append(Call(argv, env, cwd, timeout))
        key = tuple(argv[:2])
        script = self.results.get(key, self.default)
        if isinstance(script, list):
            script = script.pop(0) if len(script) > 1 else (script[0] if script else None)
        return self._play(script, argv, env=env, cwd=cwd, timeout=timeout)

    @staticmethod
    def _play(script, argv: list[str], **kw) -> subprocess.CompletedProcess:
        if script is None:
            return subprocess.CompletedProcess(argv, 0, "", "")
        if isinstance(script, BaseException):
            raise script
        if isinstance(script, type) and issubclass(script, BaseException):
            raise script("scripted failure: " + " ".join(argv))
        if isinstance(script, subprocess.CompletedProcess):
            return script
        if callable(script):
            out = script(list(argv), **kw)
            return out if out is not None else subprocess.CompletedProcess(argv, 0, "", "")
        raise TypeError(f"RecordingRunner: cannot play scripted result {script!r}")

    def find(self, *prefix) -> list[Call]:
        """Recorded calls whose arguments start with `prefix` (compared as str)."""
        want = [_arg(a) for a in prefix]
        return [c for c in self.calls if c[:len(want)] == want]
