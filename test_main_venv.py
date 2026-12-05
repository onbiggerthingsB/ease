#!/usr/bin/env python3
"""Slim main venv (run in .venv): the legacy Py-Feat stack is gone and Gradio stays quiet.

  • `import app` pulls in no torch / Py-Feat / transformers (torch is imported lazily, only on
    the legacy EASE_FACE_BACKEND=pyfeat path), and when torch / Py-Feat is absent that path
    returns the {"_backend_error": …} sentinel (face status "backend error") instead of raising
    — never None, which would log a face-containing clip as "no face".
  • Gradio analytics are OFF: app forces GRADIO_ANALYTICS_ENABLED=False before importing gradio
    (even if the shell says True), and the built UI has analytics_enabled False. build_ui() is
    built here without launching a server.
  • requirements-main.lock: no legacy package; every entry an exact == pin with SHA-256 hashes;
    colorama only behind a Windows marker; the direct pins agree with requirements-main.in.
  • this venv matches the lock: every pin for this platform is installed at the locked version,
    and none of the legacy packages is installed.

Run:  .venv/bin/python test_main_venv.py     (exit 0 = PASS, 1 = FAIL)
"""
import importlib.metadata as md
import os
import re
import subprocess
import sys
from pathlib import Path

import app

HERE = Path(__file__).resolve().parent
LOCK = HERE / "requirements-main.lock"
LOCK_IN = HERE / "requirements-main.in"
# The legacy in-process Py-Feat / wav2vec2 stack removed from the main venv on 2026-10-27.
LEGACY = ("py-feat", "torch", "torchvision", "transformers", "tokenizers", "numexpr", "nltools",
          "kornia", "xgboost", "av", "librosa", "numba", "sounddevice")
LEGACY_MODULES = ("torch", "feat", "transformers", "torchvision")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _lock_entries(text: str):
    """[(name, version, marker-or-'', n_hashes)] from a uv/pip-compile lock (hashed or not)."""
    out = []
    for block in re.split(r"\n(?=\S)", text):
        first = block.splitlines()[0] if block.strip() else ""
        if not first or first.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)==([^\s;\\]+)\s*(?:;\s*([^\\]+?))?\s*\\?\s*$", first)
        out.append((_norm(m.group(1)), m.group(2), (m.group(3) or "").strip(), block.count("--hash=sha256:"))
                   if m else (first, None, "", 0))
    return out


def main() -> int:
    checks = []

    # ── lazy torch: importing the app loads none of the legacy stack ──
    loaded = [m for m in LEGACY_MODULES if m in sys.modules]
    checks.append(("import app loads no torch / feat / transformers / torchvision", loaded == []))
    src = Path(app.__file__).read_text(encoding="utf-8")
    checks.append(("app.py has no module-level 'import torch'",
                   re.search(r"^import torch\b", src, re.M) is None))

    saved_torch = sys.modules.get("torch", "absent")
    sys.modules["torch"] = None              # makes `import torch` raise ImportError
    try:
        r = app._analyze_face_pyfeat(str(HERE / "samples" / "sample_face.jpg"))
        checks.append(("pyfeat path without torch → backend-error sentinel, not None (no exception)",
                       isinstance(r, dict) and "not installed" in str(r.get("_backend_error", ""))))
        # end to end: EASE_FACE_BACKEND=pyfeat without Py-Feat → do_analyze records "backend error"
        stubs = {"_save_run": lambda *a, **k: None, "_purge_clip": lambda p: None,
                 "extract_audio_16k": lambda p: None, "run_outcomes": lambda w: {"voice": None},
                 "mean_volume_db": lambda p: None, "FACE_BACKEND": "pyfeat"}
        saved = {k: getattr(app, k) for k in stubs}
        try:
            for k, v in stubs.items():
                setattr(app, k, v)
            st, msg, _ = app.do_analyze("sil.mp4", None, "P1", "baseline", {})
        finally:
            for k, v in saved.items():
                setattr(app, k, v)
        checks.append(("do_analyze with pyfeat + no Py-Feat → face_status 'backend error' (not 'no face')",
                       st.get("baseline", {}).get("face_status") == "backend error"
                       and st["baseline"]["face"] is None))
        checks.append(("…and the message names Py-Feat, not a clip problem",
                       "Py-Feat could not run" in msg and "No face detected" not in msg))
    except Exception as e:  # noqa: BLE001
        checks.append((f"pyfeat path without torch → sentinel (raised {type(e).__name__})", False))
    finally:
        if saved_torch == "absent":
            del sys.modules["torch"]
        else:
            sys.modules["torch"] = saved_torch
    checks.append(("…and builds no Py-Feat detector", app._PYFEAT_DETECTOR is None))

    # ── Gradio analytics off ──
    import gradio.analytics as ga
    checks.append(("GRADIO_ANALYTICS_ENABLED=False after import app",
                   os.environ.get("GRADIO_ANALYTICS_ENABLED") == "False" and ga.analytics_enabled() is False))
    env = dict(os.environ, GRADIO_ANALYTICS_ENABLED="True")
    r = subprocess.run([sys.executable, "-c", "import app, gradio.analytics as a; print(a.analytics_enabled())"],
                       cwd=HERE, env=env, capture_output=True, text=True, timeout=180)
    checks.append(("shell GRADIO_ANALYTICS_ENABLED=True is overridden to False by app",
                   r.returncode == 0 and r.stdout.strip().splitlines()[-1:] == ["False"]))
    demo = app.build_ui()                    # built, never launched (no port bound)
    checks.append(("build_ui() builds without launching; analytics_enabled False",
                   demo is not None and demo.analytics_enabled is False))

    # ── the lockfile ──
    entries = _lock_entries(LOCK.read_text(encoding="utf-8"))
    bad = [e[0] for e in entries if e[1] is None]
    checks.append((f"lock: every entry is an exact == pin ({len(entries)} entries)", entries and not bad))
    pins = {n: (v, mk, h) for n, v, mk, h in entries if v}
    checks.append(("lock: no legacy Py-Feat / wav2vec2 package pinned",
                   not [p for p in LEGACY if _norm(p) in pins]))
    checks.append(("lock: every pin carries SHA-256 hashes", all(h > 0 for _, _, h in pins.values())))
    checks.append(("lock: colorama only behind a Windows marker",
                   "colorama" in pins and "win32" in pins["colorama"][1]))
    direct = dict(re.findall(r"^([A-Za-z0-9][A-Za-z0-9_.\-]*)==(\S+)", LOCK_IN.read_text(encoding="utf-8"), re.M))
    checks.append(("lock: the direct pins in requirements-main.in match the lock",
                   direct and all(pins.get(_norm(n), (None,))[0] == v for n, v in direct.items())))
    gv = pins.get("gradio", ("0",))[0]
    checks.append((f"lock: gradio {gv} is 6.x ≥ 6.30.0, with its gradio-client",
                   gv.split(".")[0] == "6" and tuple(int(x) for x in gv.split(".")[:2]) >= (6, 30)
                   and "gradio-client" in pins))

    # ── this venv == the lock ──
    from packaging.markers import Marker
    wrong = []
    for n, (v, mk, _) in pins.items():
        if mk and not Marker(mk).evaluate():
            continue                          # e.g. colorama on macOS / Linux
        try:
            have = md.version(n)
        except md.PackageNotFoundError:
            have = "not installed"
        if have != v:
            wrong.append(f"{n} {have} (lock {v})")
    checks.append(("this venv has every lock pin at the locked version", wrong == []))
    if wrong:
        print("  mismatched:", ", ".join(wrong[:8]))
    present = []
    for p in LEGACY:
        try:
            md.version(p)
            present.append(p)
        except md.PackageNotFoundError:
            pass
    checks.append(("no legacy package installed in this venv", present == []))
    if present:
        print("  still installed:", ", ".join(present))

    print("── slim main venv (lazy torch · analytics off · lock) ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and bool(p)
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
