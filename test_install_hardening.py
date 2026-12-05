"""Install-hardening checks for the reinstall (runs in .venv; stdlib only — no models, no network).

  • weights.sha256 lists all 5 OpenFace weight files AND the pinned MediaPipe model in
    weights_mp/ (same SHA-256 as face_geometry.MODEL_SHA256); the real files (when present) match;
    verify_install's hash check FAILS clearly on a corrupt / missing / symlinked / unlisted file
    and rejects a malformed, duplicate or path-escaping manifest line.
  • macOS < 14 is rejected (verify_install.platform_guard + setup.sh's version_ge).
  • setup.sh helpers: numeric uv version compare (0.9.30 < 0.13.4 < 0.13.10), `uv --version`
    parsing, package-manager upgrade hints, and the lib-only test hook installs nothing.
  • setup.sh / setup.ps1 require the same uv floor (0.13.4, GHSA-hq85-5cpj-mr62); setup.ps1 checks
    the VC++ runtime before any download and stays Windows-PowerShell-5.1-safe (ASCII-only code,
    no '&&' / '||' / '??', balanced brackets — a static check, since PowerShell isn't run here).
  • the three lockfiles pin certifi >= 2026.10.23.
  • make_migration_bundle.sh (full and --code-only) succeeds and ships no venv when a rollback
    copy (.venv-old-*) sits beside the venvs (run on a mock tree; bash + rsync + tar only).

Run:  .venv/bin/python test_install_hardening.py     (exit 0 = PASS, 1 = FAIL)
"""

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

import verify_install as V

HERE = Path(__file__).resolve().parent
SETUP_SH = HERE / "setup.sh"
SETUP_PS1 = HERE / "setup.ps1"
LOCKS = ("requirements-main.lock", "requirements-face.lock", "requirements-outcomes.lock")
CERTIFI_FLOOR = (2026, 10, 23)


def _fake_weights(root: Path) -> tuple[Path, Path]:
    """weights/ with the 5 expected names (tiny distinct contents) + a matching manifest."""
    wdir = root / "weights"
    wdir.mkdir()
    lines = []
    for i, name in enumerate(V.EXPECTED_WEIGHTS):
        data = f"fake weight {i} {name}".encode("utf-8") * 1000
        (wdir / name).write_bytes(data)
        lines.append(f"{hashlib.sha256(data).hexdigest()}  weights/{name}")
    man = root / "weights.sha256"
    man.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return wdir, man


def _failed(results):
    return [(n, d) for n, ok, d in results if not ok]


def _code_lines(text: str):
    """setup.ps1 lines that are not pure comments."""
    return [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def _ps_brackets_balanced(text: str) -> bool:
    """Bracket balance of PowerShell code, skipping comments and '...' / "..." string bodies."""
    pairs, stack = {")": "(", "]": "[", "}": "{"}, []
    i, n, state = 0, len(text), None          # state: None (code) | "'" | '"' | "#"
    while i < n:
        c = text[i]
        if state == "#":
            if c == "\n":
                state = None
        elif state == "'":
            if c == "'":
                if i + 1 < n and text[i + 1] == "'":
                    i += 1                    # '' = escaped quote
                else:
                    state = None
        elif state == '"':
            if c == "`":
                i += 1                        # backtick escapes the next char
            elif c == '"':
                if i + 1 < n and text[i + 1] == '"':
                    i += 1
                else:
                    state = None
        elif c == "#":
            state = "#"
        elif c in ("'", '"'):
            state = c
        elif c in "([{":
            stack.append(c)
        elif c in ")]}":
            if not stack or stack.pop() != pairs[c]:
                return False
        i += 1
    return not stack and state in (None, "#")


def _bash_lines(script: str, args=()):
    """Run `script` in bash after sourcing setup.sh in lib-only mode ("$@" = args);
    return (rc, stdout lines)."""
    env = dict(os.environ, EASE_SETUP_LIB_ONLY="1")
    r = subprocess.run(["bash", "-c", 'source "$0"\n' + script, str(SETUP_SH), *map(str, args)],
                       capture_output=True, text=True, env=env, timeout=60)
    return r.returncode, r.stdout.splitlines()


def main() -> int:
    checks = []
    checks.append(("importing verify_install runs no checks (main() guard)", V.checks == []))

    # ── committed manifest ──
    entries, problems = V.read_manifest(V.WEIGHTS_MANIFEST)
    checks.append(("weights.sha256 parses cleanly", problems == []))
    checks.append(("weights.sha256 lists exactly the 5 weight files",
                   sorted(entries) == sorted(V.EXPECTED_WEIGHTS)))
    checks.append(("every manifest hash is 64 lowercase hex",
                   all(re.fullmatch(r"[0-9a-f]{64}", h) for h in entries.values())))
    wdir = HERE / "weights"
    if all((wdir / n).is_file() for n in V.EXPECTED_WEIGHTS):
        real = V.weight_checks(wdir, V.WEIGHTS_MANIFEST)
        checks.append(("real weights/ match weights.sha256 (all 5 hashes)",
                       len(real) == 5 and not _failed(real)))
    else:
        print("  (real weights/ not present here — skipped the on-disk hash check)")

    # ── MediaPipe model in weights_mp/ (exploratory brow geometry) ──
    mp_entries, mp_problems = V.read_manifest(V.WEIGHTS_MANIFEST, "weights_mp")
    fg_src = (HERE / "face_geometry.py").read_text(encoding="utf-8")
    pinned = re.search(r'^MODEL_SHA256 = "([0-9a-f]{64})"', fg_src, re.M)
    checks.append(("weights.sha256 lists weights_mp/face_landmarker.task (and only it there)",
                   sorted(mp_entries) == list(V.EXPECTED_MP_WEIGHTS) and mp_problems == []))
    checks.append(("its hash == face_geometry.MODEL_SHA256 (the pinned float16 v1)",
                   bool(pinned) and mp_entries.get("face_landmarker.task") == pinned.group(1)))
    mp_file = HERE / "weights_mp" / "face_landmarker.task"
    if mp_file.is_file():
        real_mp = V.weight_checks(HERE / "weights_mp", V.WEIGHTS_MANIFEST, "weights_mp",
                                  V.EXPECTED_MP_WEIGHTS, report_problems=False)
        checks.append(("real weights_mp/face_landmarker.task matches weights.sha256",
                       len(real_mp) == 1 and not _failed(real_mp)))
    else:
        print("  (weights_mp/ not present here — skipped the on-disk MediaPipe hash check)")
    with tempfile.TemporaryDirectory() as td:
        mdir = Path(td) / "weights_mp"
        mdir.mkdir()
        man = Path(td) / "weights.sha256"
        (mdir / "face_landmarker.task").write_bytes(b"not the model")
        man.write_text("0" * 64 + "  weights_mp/face_landmarker.task\n", encoding="utf-8")
        bad = _failed(V.weight_checks(mdir, man, "weights_mp", V.EXPECTED_MP_WEIGHTS))
        checks.append(("weights_mp: a wrong file → FAIL 'SHA-256 MISMATCH'",
                       len(bad) == 1 and "weights_mp/face_landmarker.task" in bad[0][0] and "MISMATCH" in bad[0][1]))
        (mdir / "face_landmarker.task").unlink()
        bad = _failed(V.weight_checks(mdir, man, "weights_mp", V.EXPECTED_MP_WEIGHTS))
        checks.append(("weights_mp: missing model → FAIL 'MISSING'", len(bad) == 1 and "MISSING" in bad[0][1]))
        man.write_text("", encoding="utf-8")
        bad = _failed(V.weight_checks(mdir, man, "weights_mp", V.EXPECTED_MP_WEIGHTS))
        checks.append(("weights_mp: manifest without the model → FAIL 'listed in'",
                       any("listed in" in n for n, _ in bad)))
    try:
        V.read_manifest(V.WEIGHTS_MANIFEST, "other")
        refused = False
    except ValueError:
        refused = True
    checks.append(("read_manifest refuses a folder outside weights/ + weights_mp/", refused))

    # ── hash check on a synthetic weights/ ──
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fw, man = _fake_weights(root)
        res = V.weight_checks(fw, man)
        checks.append(("synthetic: intact files → 5 PASS", len(res) == 5 and not _failed(res)))

        victim = fw / V.EXPECTED_WEIGHTS[1]
        b = bytearray(victim.read_bytes())
        b[len(b) // 2] ^= 0xFF                                     # flip one byte
        victim.write_bytes(bytes(b))
        bad = _failed(V.weight_checks(fw, man))
        checks.append(("one flipped byte → exactly that file FAILs with 'SHA-256 MISMATCH'",
                       len(bad) == 1 and V.EXPECTED_WEIGHTS[1] in bad[0][0]
                       and "MISMATCH" in bad[0][1]))

        (fw / V.EXPECTED_WEIGHTS[2]).unlink()
        bad = _failed(V.weight_checks(fw, man))
        checks.append(("deleted file → FAIL 'MISSING'",
                       any(V.EXPECTED_WEIGHTS[2] in n and "MISSING" in d for n, d in bad)))

        try:
            (fw / V.EXPECTED_WEIGHTS[2]).symlink_to(fw / V.EXPECTED_WEIGHTS[0])
            bad = _failed(V.weight_checks(fw, man))
            checks.append(("symlink instead of a real file → FAIL",
                           any(V.EXPECTED_WEIGHTS[2] in n and "symlink" in d for n, d in bad)))
        except OSError:
            print("  (symlinks not permitted here — skipped the symlink case)")

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        fw, man = _fake_weights(root)
        res = V.weight_checks(fw, root / "nope.sha256")
        checks.append(("manifest missing → single clear FAIL",
                       len(res) == 1 and not res[0][1] and "missing" in res[0][2]))

        lines = man.read_text(encoding="utf-8").splitlines()
        man.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")   # drop one entry
        bad = _failed(V.weight_checks(fw, man))
        checks.append(("manifest missing an expected file → FAIL 'listed in'",
                       any(V.EXPECTED_WEIGHTS[0] in n and "listed in" in n for n, _ in bad)))

        man.write_text("\n".join(lines + [
            "0" * 64 + "  weights/../app.py",                    # escapes weights/
            "0" * 64 + "  other/x.pth",                          # not under weights/ or weights_mp/
            "not-a-hash  weights/x.pth",
            lines[0],                                            # duplicate entry
        ]) + "\n", encoding="utf-8")
        ent, probs = V.read_manifest(man)
        checks.append(("malformed / escaping / duplicate lines rejected (4 problems)",
                       len(probs) == 4 and "app.py" not in ent and len(ent) == 5))
        checks.append(("…and they make weight_checks FAIL",
                       len(_failed(V.weight_checks(fw, man))) == 4))

        # a Windows checkout: CRLF line endings + backslash paths + '*' binary marker
        man.write_text("\r\n".join(ln.replace("  weights/", " *weights\\") for ln in lines) + "\r\n",
                       encoding="utf-8")
        res = V.weight_checks(fw, man)
        checks.append(("CRLF + backslash + '*' manifest still verifies (Windows)",
                       len(res) == 5 and not _failed(res)))

    # ── macOS floor (verify_install) ──
    checks.append(("macos_too_old: 13.6.7 / 10.15.7 / 11.7 → too old",
                   all(V.macos_too_old(v) for v in ("13.6.7", "10.15.7", "11.7"))))
    checks.append(("macos_too_old: 14 / 14.0 / 15.1 / 27.0.1 / '' → ok",
                   not any(V.macos_too_old(v) for v in ("14", "14.0", "15.1", "27.0.1", ""))))
    saved = (V.platform.system, V.platform.machine, V.platform.mac_ver)
    try:
        V.platform.system, V.platform.machine = (lambda: "Darwin"), (lambda: "arm64")
        for ver, want_ok in (("13.6.7", False), ("14.0", True)):
            V.checks.clear()
            V.platform.mac_ver = lambda v=ver: (v, ("", "", ""), "arm64")
            V.platform_guard()
            got_ok = len(V.checks) == 1 and V.checks[0][1]
            detail_ok = want_ok or ("13.6.7" in V.checks[0][2] and "14" in V.checks[0][2])
            checks.append((f"platform_guard on macOS {ver} arm64 → {'PASS' if want_ok else 'FAIL'}",
                           got_ok == want_ok and detail_ok))
    finally:
        V.platform.system, V.platform.machine, V.platform.mac_ver = saved
        V.checks.clear()

    # ── setup.sh helpers (bash; the setup scripts' own shells are bash / PowerShell) ──
    if os.name == "nt" or not shutil.which("bash"):
        print("  (bash not available — skipped the setup.sh helper checks)")
    else:
        vcases = [("0.13.4", "0.13.4", True), ("0.13.6", "0.13.4", True), ("0.14.0", "0.13.4", True),
                  ("1.0", "0.13.4", True), ("0.13.10", "0.13.4", True), ("0.13.3", "0.13.4", False),
                  ("0.9.30", "0.13.4", False), ("0.11.8", "0.13.4", False), ("", "0.13.4", False),
                  ("27.0.1", "14.0", True), ("14", "14.0", True), ("13.6.7", "14.0", False),
                  ("10.15.7", "14.0", False)]
        script = "".join(f'if version_ge "{a}" "{b}"; then echo ge; else echo lt; fi\n' for a, b, _ in vcases)
        rc, out = _bash_lines(script + 'echo "SOURCED_OK"\n')
        checks.append(("lib-only source of setup.sh installs nothing",
                       rc == 0 and out[-1:] == ["SOURCED_OK"] and not any("== 1/5" in ln for ln in out)))
        want = ["ge" if w else "lt" for _, _, w in vcases]
        checks.append(("version_ge is numeric (0.9.30 < 0.13.4 < 0.13.10; macOS 13.6.7 < 14.0)",
                       out[:len(want)] == want))

        rc, out = _bash_lines(
            "echo 'uv 0.13.6 (329bf9448 2026-10-26 aarch64-apple-darwin)' | parse_uv_version\n"
            "echo 'uv 0.11.8 (Homebrew 2026-04-28)' | parse_uv_version\n"
            "echo 'uv 0.13.4+12' | parse_uv_version\n"
            'echo "UV_MIN=$UV_MIN MACOS_MIN=$MACOS_MIN"\n')
        checks.append(("parse_uv_version: 0.13.6 / 0.11.8 / 0.13.4", out[:3] == ["0.13.6", "0.11.8", "0.13.4"]))
        sh_min = out[3] if len(out) > 3 else ""
        checks.append(("setup.sh: UV_MIN=0.13.4, MACOS_MIN=14.0 (= verify_install.MIN_MACOS)",
                       sh_min == "UV_MIN=0.13.4 MACOS_MIN=14.0" and V.MIN_MACOS == (14, 0)))

        with tempfile.TemporaryDirectory() as td:
            t = Path(td)
            (t / "standalone").mkdir()
            (t / "venv" / "bin").mkdir(parents=True)
            py = t / "venv" / "bin" / "python"
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            py.chmod(0o755)
            (t / "conda" / "bin").mkdir(parents=True)
            (t / "conda" / "conda-meta").mkdir()
            (t / "conda" / "conda-meta" / "uv-0.11.8-h0.json").write_text("{}", encoding="utf-8")
            rc, out = _bash_lines('for p in "$@"; do echo "[$(uv_upgrade_hint "$p")]"; done\n',
                                  ("/opt/homebrew/bin/uv", "/home/u/.local/share/pipx/venvs/uv/bin/uv",
                                   t / "standalone" / "uv", t / "venv" / "bin" / "uv", t / "conda" / "bin" / "uv",
                                   "/usr/bin/uv"))
            checks.append(("hint: Homebrew uv → 'brew upgrade uv'", out[0:1] == ["[brew upgrade uv]"]))
            checks.append(("hint: pipx uv → 'pipx upgrade uv'", out[1:2] == ["[pipx upgrade uv]"]))
            checks.append(("hint: standalone uv → '' (so setup runs `uv self update`)", out[2:3] == ["[]"]))
            checks.append(("hint: pip-in-venv uv → that python -m pip install --upgrade 'uv>=0.13.4'",
                           len(out) > 3 and str(py) in out[3] and "pip install --upgrade" in out[3]
                           and "uv>=0.13.4" in out[3]))
            checks.append(("hint: conda uv → 'conda update -p <env> uv'",
                           len(out) > 4 and out[4].startswith("[conda update -p") and out[4].endswith(" uv]")))
            checks.append(("hint: distro /usr/bin/uv → '' (never a pip command for the system python)",
                           out[5:6] == ["[]"]))

    # ── make_migration_bundle.sh skips EVERY venv, incl. a .venv-old-* rollback copy ──
    if os.name == "nt" or not (shutil.which("bash") and shutil.which("rsync") and shutil.which("tar")):
        print("  (bash / rsync / tar not available — skipped the migration-bundle checks)")
    else:
        with tempfile.TemporaryDirectory() as td:
            proj = Path(td) / "proj"
            for rel in ("app.py", ".venv/bin/python", ".venv-face/bin/python", ".venv-text/x.py",
                        ".venv-old-2026-10-27/bin/python", ".venv-old-x/lib/x.py", "weights/w.pth",
                        "weights_mp/face_landmarker.task"):
                (proj / rel).parent.mkdir(parents=True, exist_ok=True)
                (proj / rel).write_text("x\n", encoding="utf-8")
            shutil.copy2(HERE / "make_migration_bundle.sh", proj / "make_migration_bundle.sh")
            for mode in ("--code-only", "full"):
                out = Path(td) / f"bundle-{mode.strip('-')}.tar.gz"
                args = [mode] if mode != "full" else []
                r = subprocess.run(["bash", str(proj / "make_migration_bundle.sh"), *args, str(out)],
                                   capture_output=True, text=True, timeout=120)
                names = []
                if r.returncode == 0 and out.exists():
                    with tarfile.open(out) as tf:
                        names = tf.getnames()
                checks.append((f"bundle ({mode}) succeeds with a .venv-old-* rollback venv present",
                               r.returncode == 0 and "ease-affect-test/app.py" in names))
                checks.append((f"bundle ({mode}) ships no .venv* folder (rollback copy included)",
                               bool(names) and not any("/.venv" in n for n in names)))
                has_mp = "ease-affect-test/weights_mp/face_landmarker.task" in names
                checks.append((f"bundle ({mode}) " + ("ships weights_mp/ (the MediaPipe model)" if mode == "full"
                                                      else "leaves weights_mp/ out (code only)"),
                               bool(names) and has_mp == (mode == "full")))
                if r.returncode != 0:
                    print("  bundle output:", (r.stdout + r.stderr).strip()[-300:])

    # ── setup.sh / setup.ps1 ordering + consistency (static) ──
    sh = SETUP_SH.read_text(encoding="utf-8")
    ps = SETUP_PS1.read_text(encoding="utf-8")
    ps_min = re.search(r'^\$UvMin\s*=\s*\[version\]"([0-9.]+)"', ps, re.M)
    checks.append(("setup.ps1: $UvMin = 0.13.4 (same floor as setup.sh)",
                   bool(ps_min) and ps_min.group(1) == "0.13.4" and 'UV_MIN="0.13.4"' in sh))
    checks.append(("setup.sh: macOS + uv checks run before any venv build",
                   sh.index("sw_vers") < sh.index('if ! version_ge "${UV_HAVE:-0}"') < sh.index("build .venv ")))
    checks.append(("setup.sh: still runs verify_install.py", ".venv/bin/python verify_install.py" in sh))
    checks.append(("setup.ps1: VC++ runtime check (registry Runtimes\\x64 + both DLLs)",
                   "VC\\Runtimes\\x64" in ps and "vcruntime140.dll" in ps and "msvcp140.dll" in ps))
    checks.append(("setup.ps1: VC++ + uv checks run before the ~2 GB download",
                   ps.index("if (-not (Test-VCRedistX64))") < ps.index("$uvHave = Get-UvVersion")
                   < ps.index("uv python install") < ps.index('Build ".venv"')))
    checks.append(("setup.ps1: warns on Windows ARM64", '-eq "ARM64"' in ps and "UNTESTED" in ps))
    checks.append(("setup.ps1: still runs verify_install.py", '".venv\\Scripts\\python.exe" verify_install.py' in ps))
    code = _code_lines(ps)
    checks.append(("setup.ps1: ASCII-only outside comments (PS 5.1 reads it as ANSI)",
                   all(ln.isascii() for ln in code)))
    checks.append(("setup.ps1: no '&&' / '||' / '??' (PowerShell 7-only syntax)",
                   not any(op in ln for ln in code for op in ("&&", "||", "??"))))
    checks.append(("setup.ps1: brackets balanced (strings/comments skipped)", _ps_brackets_balanced(ps)))

    # ── verify_install's report through a cp1252 pipe ──
    # The EASE manager reads verify_install's output through a pipe, which Windows Python encodes
    # in cp1252 (no box-drawing characters) unless PYTHONIOENCODING is set. The manager sets it to
    # utf-8, but the report must not crash without it either (it used to, after every check ran).
    r = subprocess.run([sys.executable, str(HERE / "verify_install.py")], cwd=str(HERE),
                       capture_output=True, timeout=900, env={**os.environ, "PYTHONIOENCODING": "cp1252"})
    out = (r.stdout + r.stderr).decode("cp1252", errors="replace")
    checks.append(("verify_install.py with a cp1252 stdout: report printed to the end, no UnicodeEncodeError",
                   "UnicodeEncodeError" not in out and "EASE install verification" in out
                   and "\nRESULT: " in out))

    # ── lockfiles: certifi floor ──
    for lock in LOCKS:
        # a hashed lock (requirements-main.lock) continues the pin line: "certifi==X.Y.Z \"
        pins = re.findall(r"^certifi==(\d+)\.(\d+)\.(\d+)\s*(?:\\\s*)?$",
                          (HERE / lock).read_text(encoding="utf-8"), re.M)
        checks.append((f"{lock}: certifi pinned once, >= 2026.10.23",
                       len(pins) == 1 and tuple(int(x) for x in pins[0]) >= CERTIFI_FLOOR))

    print(f"── install hardening (uv floor · weights SHA-256 · platform guards) — {platform.system()} ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and p
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
