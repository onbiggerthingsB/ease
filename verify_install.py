#!/usr/bin/env python3
"""Post-migration verification for the EASE affect-analysis tool — CROSS-PLATFORM.

Run with the MAIN venv's interpreter after setup:
    macOS / Linux :  .venv/bin/python verify_install.py
    Windows       :  .venv\\Scripts\\python.exe verify_install.py

Confirms the platform is supported, the three isolated venvs import their key packages,
ffmpeg/ffprobe are on PATH, and every model file — the OpenFace weights in weights/ and the
MediaPipe face landmarker in weights_mp/ — is a real file whose SHA-256 matches the committed
manifest (weights.sha256). Exits non-zero if anything is missing or altered, so it can gate a
setup script. Does NOT need a webcam, a clip, or the network.

weights/ and weights_mp/ themselves may be directory links (a symlink, or a Windows `mklink /J`
junction): the EASE manager links each installed version's folders to the one shared copy under
shared/models/. The files inside are still checked one by one — each must be a real file (not a
symlink) with the manifest's SHA-256 — and a link whose folder is gone is reported as such.

weights.sha256 is in standard `sha256sum` format, so it can also be checked by hand from
this folder:  shasum -a 256 -c weights.sha256  (macOS)  ·  sha256sum -c weights.sha256  (Linux).
Its weights/ hashes equal the Hugging Face LFS ids of nutPace/openface_weights @ rev
3844412b54706ed0…; the weights_mp/ hash is the pinned MediaPipe face_landmarker float16 v1
(face_geometry.MODEL_SHA256)."""
import hashlib
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
WEIGHTS_MANIFEST = HERE / "weights.sha256"
# The five files the bundle ships in weights/ — the manifest must cover every one of them.
EXPECTED_WEIGHTS = ("Alignment_RetinaFace.pth", "Landmark_68.pkl", "Landmark_98.pkl",
                    "MTL_backbone.pth", "mobilenetV1X0.25_pretrain.tar")
# The MediaPipe model the bundle ships in weights_mp/ (exploratory brow geometry).
EXPECTED_MP_WEIGHTS = ("face_landmarker.task",)
# Folders a manifest line may point into: one level deep, plain file names only.
WEIGHT_FOLDERS = ("weights", "weights_mp")
# Oldest macOS with a wheel for every pin: torch 2.12.0 + torchvision 0.27.0 (face venv) ship only
# macosx_14_0_arm64 wheels (the main venv no longer pins av / torch). Keep in sync with setup.sh.
MIN_MACOS = (14, 0)
checks = []


def chk(name, ok, detail=""):
    checks.append((name, bool(ok), detail))


def venv_python(name: str) -> Path:
    d = HERE / name
    return d / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def venv_imports(venv: str, code: str, label: str):
    py = venv_python(venv)
    if not py.exists():
        chk(f"{venv} interpreter present", False, str(py))
        return
    chk(f"{venv} interpreter present", True)
    try:
        # cwd = this folder, so the project modules import whichever folder setup was run from.
        # The child writes UTF-8 and is read as UTF-8 (a cp1252 pipe on Windows would otherwise
        # mangle — or fail to decode — a non-ASCII path in an error line).
        r = subprocess.run([str(py), "-c", code], capture_output=True, text=True, timeout=180,
                           encoding="utf-8", errors="replace", cwd=str(HERE),
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        err = (r.stderr or "").strip().splitlines()
        detail = ((err[-1] if err else f"exit code {r.returncode}") if r.returncode else "")
        chk(f"{venv}: {label}", r.returncode == 0, detail)
    except Exception as e:  # noqa: BLE001
        chk(f"{venv}: {label}", False, str(e)[:120])


def macos_too_old(ver: str) -> bool:
    """True if a macOS product version ('13.6.7') is older than MIN_MACOS. Unknown ('') → False."""
    try:
        parts = tuple(int(x) for x in ver.split(".")[:2])
    except ValueError:
        return False
    if not parts:
        return False
    return (parts + (0,))[:2] < MIN_MACOS


# 0) Platform support — the pinned torch has wheels for Apple-Silicon mac / Windows /
#    Linux, but NOT macOS-x86_64 (Intel Mac) nor macOS < 14; and the face venv's torch 2.12
#    needs glibc >= 2.28 on Linux. Flag an unsupported target up front with a clear reason.
def platform_guard():
    sysname, mach = platform.system(), platform.machine().lower()
    if sysname == "Darwin" and mach in ("x86_64", "amd64", "i386"):
        chk("platform supported", False,
            "Intel Mac (x86_64) — the pinned torch has no macOS-x86_64 wheel. "
            "Use an Apple-Silicon Mac, Windows, or Linux.")
        return
    if sysname == "Darwin":
        mac = platform.mac_ver()[0]
        if macos_too_old(mac):
            chk("platform supported", False,
                f"macOS {mac} < {MIN_MACOS[0]} — torch 2.12.0 / torchvision 0.27.0 (face venv) "
                "ship only macOS 14+ wheels. Update to macOS 14 Sonoma or "
                "later, or use Windows / Linux.")
            return
    if sysname == "Linux":
        libc = (platform.libc_ver()[1] or "")
        try:
            ver = tuple(int(x) for x in libc.split(".")[:2])
            if ver and ver < (2, 28):
                chk("platform supported", False,
                    f"Linux glibc {libc} < 2.28 — the face venv's torch 2.12 needs glibc >= 2.28 "
                    "(use Ubuntu 20.04+ / RHEL 8+).")
                return
        except Exception:  # noqa: BLE001
            pass
    chk(f"platform supported ({sysname} {mach})", True)


# Windows reparse tag of a directory junction (`stat` defines it only on Windows builds).
_IO_REPARSE_TAG_MOUNT_POINT = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003)


def face_frame_check(frame_dir, windows: bool | None = None, managed: bool | None = None):
    """(name, ok, detail) for the folder the face bridge writes each sampled frame to
    (app.face_frame_dir()), or None off Windows. On Windows OpenCV's file I/O takes narrow (ANSI)
    paths, so that folder must be ASCII-only, or no frame can be written and every face analysis
    fails (as a backend error). The detail names no path (it would show the user name). Under the
    EASE manager (`managed`: EASE_VERSION is set) EASE_TEMP_DIR is the manager's to set, so the
    detail does not suggest it."""
    windows = (os.name == "nt") if windows is None else windows
    if not windows:
        return None
    managed = bool((os.environ.get("EASE_VERSION") or "").strip()) if managed is None else managed
    fix = ("install EASE in C:\\ProgramData (the shared install)" if managed else
           "install EASE under C:\\ProgramData, or set EASE_TEMP_DIR to a folder whose path has only "
           "ASCII letters")
    return ("face frames go to an ASCII-only folder (OpenCV file I/O on Windows)",
            str(frame_dir).isascii(), "no ASCII-only folder for them — " + fix)


def is_dir_link(path: Path) -> bool:
    """True if `path` itself is a symlink or a Windows directory junction (whether or not its
    target still exists); False for a real folder, a plain file or nothing at all."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    return getattr(st, "st_reparse_tag", 0) == _IO_REPARSE_TAG_MOUNT_POINT


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_manifest(path: Path, folder: str = "weights"):
    """Parse a `sha256sum`-format manifest ('<64 hex>  <folder>/<name>', '*' = binary mode).

    Returns ({name: sha256_hex} for the lines under `folder`/, [problems]). A line may point
    only at a plain file directly under one of WEIGHT_FOLDERS (weights/, weights_mp/), so it can
    never send the check anywhere else; anything else — and a malformed or repeated line in ANY
    folder — is reported as a problem whichever folder is asked for."""
    if folder not in WEIGHT_FOLDERS:
        raise ValueError(f"unknown weights folder {folder!r}")
    entries, problems, seen = {}, [], set()
    for n, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        m = re.fullmatch(r"([0-9a-fA-F]{64}) [ *](.+)", line)
        parts = PurePosixPath(m.group(2).replace("\\", "/")).parts if m else ()
        if (not m or len(parts) != 2 or parts[0] not in WEIGHT_FOLDERS
                or parts[1] in (".", "..")):
            problems.append(f"line {n} not '<sha256>  weights/<file>' "
                            f"(or weights_mp/<file>): {line[:80]}")
            continue
        if parts in seen:
            problems.append(f"line {n} lists {parts[0]}/{parts[1]} a second time")
            continue
        seen.add(parts)
        if parts[0] == folder:
            entries[parts[1]] = m.group(1).lower()
    return entries, problems


def weight_checks(weights_dir: Path, manifest: Path, folder: str = "weights",
                  expected=EXPECTED_WEIGHTS, report_problems: bool = True):
    """[(check name, ok, detail)] — every manifest entry under `folder`/ is a real file in
    `weights_dir` with a matching SHA-256, and the manifest covers every `expected` file.
    `weights_dir` may itself be a directory link (symlink / junction) to the shared models.
    (Called once per folder; report_problems=False on the second call so a malformed manifest
    line is reported once.)"""
    out = []
    rel = manifest.name
    if not manifest.is_file():
        return [(f"weights manifest {rel} present", False,
                 f"{rel} missing — it ships with the code; re-copy it from the bundle")]
    entries, problems = read_manifest(manifest, folder)
    for p in problems if report_problems else ():
        out.append((f"weights manifest {rel} well-formed", False, p))
    for name in expected:
        if name not in entries:
            out.append((f"{folder}/{name} listed in {rel}", False, "no SHA-256 entry for it"))
    if is_dir_link(weights_dir) and not weights_dir.is_dir():
        missing = (f"MISSING — {folder}/ is a link to a folder that is not there; re-run the EASE "
                   f"install or update (or re-copy {folder}/ from the bundle)")
    else:
        missing = f"MISSING — re-copy {folder}/ from the bundle"
    for name, want in sorted(entries.items()):
        label = f"{folder}/{name} present + SHA-256 matches {rel}"
        p = weights_dir / name
        if not p.exists() and not p.is_symlink():
            out.append((label, False, missing))
        elif p.is_symlink() or not p.is_file():
            out.append((label, False, f"not a real file (symlink?) — copy the actual file into {folder}/"))
        else:
            got = sha256_file(p)
            out.append((label, got == want, "" if got == want else
                        f"SHA-256 MISMATCH — expected {want[:16]}…, got {got[:16]}… "
                        f"(corrupt / partial copy, or a different model version: re-copy {folder}/ "
                        "from the bundle; do NOT analyze participants until this passes)"))
    return out


def main() -> int:
    # The EASE manager reads this report through a pipe: on Windows that is cp1252 unless it sets
    # PYTHONIOENCODING, and the heading's box-drawing characters are not in cp1252. Never let the
    # report itself crash the check after every check has run.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    platform_guard()

    # 1) MAIN venv — this interpreter. Importing `app` exercises gradio + cv2 + matplotlib +
    #    pandas and computes FACE_AVAILABLE / OUTCOMES_AVAILABLE / AUDIO_OK. (No torch: the
    #    main venv dropped the legacy Py-Feat stack; torch lives only in .venv-face.)
    try:
        import app  # noqa: E402
        chk("main venv: import app (gradio/cv2/matplotlib/pandas)", True)
        chk("app sees the FACE sub-venv (.venv-face)", app.FACE_AVAILABLE, "FACE_AVAILABLE is False")
        chk("app sees the VOICE sub-venv (.venv-outcomes)", app.OUTCOMES_AVAILABLE, "OUTCOMES_AVAILABLE is False")
        chk("ffmpeg + ffprobe on PATH (voice channel)", app.AUDIO_OK, "ffmpeg/ffprobe not found")
        frame_check = face_frame_check(app.face_frame_dir())
        if frame_check:
            chk(*frame_check)
    except Exception as e:  # noqa: BLE001
        chk("main venv: import app", False, str(e)[:200])

    # 2) FACE venv — OpenFace 3.0 stack
    venv_imports(".venv-face",
                 "import torch, cv2; from openface.face_detection import FaceDetector; "
                 "from openface.multitask_model import MultitaskPredictor; print('ok')",
                 "import torch + OpenFace (FaceDetector / MultitaskPredictor)")
    venv_imports(".venv-face",
                 "import mediapipe; from face_geometry import load_landmarker; "
                 "load_landmarker().close(); print('ok')",
                 "import mediapipe + load the pinned face landmarker (exploratory brow geometry)")

    # 3) OUTCOMES venv — openSMILE / eGeMAPS stack
    venv_imports(".venv-outcomes",
                 "import opensmile, numpy, soundfile; from voice_features import analyze_audio; print('ok')",
                 "import opensmile + soundfile + voice_features")

    # 4) ffmpeg / ffprobe directly (independent of app import)
    chk("ffmpeg binary on PATH", shutil.which("ffmpeg") is not None)
    chk("ffprobe binary on PATH", shutil.which("ffprobe") is not None)

    # 5) OpenFace weights: REAL files (not broken HF-cache symlinks) whose SHA-256 matches the
    #    committed manifest — a truncated copy or a different model version would silently move
    #    every face marker, and past participants can't be re-run to compare.
    for name, ok, detail in weight_checks(HERE / "weights", WEIGHTS_MANIFEST):
        chk(name, ok, detail)
    for name, ok, detail in weight_checks(HERE / "weights_mp", WEIGHTS_MANIFEST, "weights_mp",
                                          EXPECTED_MP_WEIGHTS, report_problems=False):
        chk(name, ok, detail)

    print("\n── EASE install verification ──")
    ok_all = True
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"   — {detail}" if detail and not ok else ""))
        ok_all = ok_all and ok
    print(f"\nRESULT: {'PASS — environment is ready' if ok_all else 'FAIL — see the lines marked FAIL above (and MIGRATION.md)'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
