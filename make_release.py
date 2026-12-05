"""make_release.py — build the signed, text-only EASE release zip (Kerun's Mac only).

    python make_release.py --init-key       once: create the release key ~/.ease/release_ed25519.key
                                            (mode 0600, never in the repo) and write its public half
                                            to ease_manager/release_pubkey.txt (commit only that)
    python make_release.py [--out DIR]      build DIR/ease-<version>.zip (default DIR: ~/Downloads)
    python make_release.py --publish [--out DIR]
                                            build it, then publish it on GitHub (see Delivery)

A release is built only from a clean tree (no uncommitted changes to tracked files, and no
untracked files git does not ignore, other than never-packaged ones such as .claude/) whose smoke
suite (bash run_smoke_test.sh) and golden check (.venv/bin/python golden_check.py) pass; the commit
is then tagged release-<version>. Version = today's date plus a counter: YYYY.MM.DD.N, N = 1 + the
highest N among today's release tags and today's zips already in DIR.

The zip is text-only (MGH email blocks scripts and binaries): it holds the tracked files minus the
never-packaged ones, binary files as base64 text (<path>.b64, restored on the laptop), and
manifest.json (every file's SHA-256, the environments' lockfiles, the pinned model / ffmpeg
downloads, and the two fixture clips the laptops' before/after check measures: golden/fixture.mp4
and the moving-brow golden/fixture_brow.mp4, each with its Mac reference) signed with the release key
(manifest.sig). The laptop pins the public key at first install and refuses anything not signed
with this key.

Delivery. The public GitHub repository named in ease_manager/feed.py
(https://github.com/onbiggerthingsB/ease) is the main channel. With --publish, and only after a
successful build and tag, make_release pushes main and the one new tag release-<version> to origin
(never --tags), then creates the GitHub release with exactly two identical assets, ease-<version>.zip
and a copy named ease-latest.zip (`gh release create … --verify-tag`), so the stable URL
https://github.com/onbiggerthingsB/ease/releases/latest/download/ease-latest.zip always serves the
newest release. --publish needs the build on main, an origin remote naming that repository and gh
signed in (gh auth login); it is checked before anything slow runs. On the laptops:
  • first install (Kerun, once per laptop): paste FIRST_INSTALL_PS (printed by every build) into
    Windows PowerShell; it downloads ease-latest.zip, or uses the newest ease-20*.zip in Downloads;
  • updates: colleagues just double-click "Update EASE", which downloads ease-latest.zip, checks its
    signature against the pinned key, then runs the usual before/after check;
  • email still works as a fallback: a zip saved into Downloads is found there by "Update EASE".
Nothing secret is published: the release key never leaves ~/.ease, and the two uploads are checked
not to be it, hold it or name it.

Measurement changes: release_changes.json lists the existing golden-check values this release
changes on purpose, as [{"key": "voice.F0_mean_semitone", "reason": "…"}] (default []; a key
covers that value on both fixture clips). Laptops refuse an update that moves any other existing
value. A declaration also needs a new PIPELINE_EPOCH in app.py (checked against the last release
tag), so a stale list cannot slip into the next release.

Tests and the end-to-end check only (never for a release you send):
    EASE_RELEASE_KEY=<temp key file>   use that key file instead of ~/.ease/release_ed25519.key
    --allow-dirty-for-test             build from a tree with uncommitted changes; no tag is made;
                                       a release_pubkey.txt that does not match the key is replaced
                                       inside the zip by the key's own. It must be signed with a
                                       separate TEST key: EASE_RELEASE_KEY is required, and a key
                                       that is the release key (~/.ease/release_ed25519.key itself,
                                       or the public half committed in release_pubkey.txt) is
                                       refused — laptops pin the release key and would install a
                                       test zip signed with it like a real release. Default output
                                       folder: <repo>/dist (never ~/Downloads, where real releases
                                       are picked up for emailing)
    EASE_RELEASE_SKIP_TESTS=1          skip the smoke suite + golden check (honoured only together
                                       with --allow-dirty-for-test)

Standard library only (any Python 3.11 runs it; the checks it runs use .venv).
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ease_manager import ed25519                                       # noqa: E402
from ease_manager.feed import LATEST_ZIP_NAME, LATEST_ZIP_URL, RELEASES_PAGE  # noqa: E402
from ease_manager.manifest import (                                    # noqa: E402
    MAX_MEMBER_BYTES, MAX_ZIP_BYTES, PUBKEY_PATH, PackageError, format_public_key, parse_public_key,
    read_package, sign_manifest, version_key,
)

KEY_ENV = "EASE_RELEASE_KEY"
SKIP_ENV = "EASE_RELEASE_SKIP_TESTS"
DEFAULT_KEY = "~/.ease/release_ed25519.key"
DEFAULT_OUT = "~/Downloads"
TEST_OUT = "dist"                     # test builds (--allow-dirty-for-test): <repo>/dist, git-ignored

# ── what goes into the package ─────────────────────────────────────────────────────────────────
ALLOWED_EXTENSIONS = (".py", ".md", ".txt", ".lock", ".json", ".css", ".html", ".b64", ".sig", ".toml")
# binary files that must ship travel as <path>.b64 (Global Constraints payload allowlist) …
BINARY_PAYLOADS = ("golden/fixture.mp4", "golden/fixture_brow.mp4", "samples/sample_face.jpg",
                   "samples/pre_speech.wav", "samples/post_speech.wav")
# … and so do the two tracked TEXT files whose extension is not on the allowed list:
# weights.sha256 (read by app.py provenance and verify_install.py on the laptop) and
# requirements-main.in (the main lock's input; keeps the package a faithful copy of the repo)
TEXT_PAYLOADS = ("weights.sha256", "requirements-main.in")
PAYLOADS = BINARY_PAYLOADS + TEXT_PAYLOADS
EXCLUDED_TOP = ("runs", "_exports", "_webapp_tmp", "_gradio_tmp", "weights", "weights_mp", ".claude", "dist",
                "figures")                    # make_figures.py's output: participant-level figures
EXCLUDED_FILES = ("golden/reference_local.json", "docs/oasis_selection.csv",
                  ".gitignore", ".gitattributes")                     # git metadata: not needed on a laptop
EXCLUDED_SUFFIXES = (".sh", ".ps1")
OASIS_DIR, OASIS_KEEP = "assets/oasis/", "assets/oasis/README.md"

ENVS = {"main": "requirements-main.lock", "face": "requirements-face.lock",
        "voice": "requirements-outcomes.lock"}
FIXTURE = "golden/fixture.mp4"
REFERENCE = "golden/reference_fixture.json"
# the moving-brow clip (golden_check.py --build-brow-fixture): the laptops' gate compares it
# old-vs-new at every update; its Mac reference is only logged at first install
FIXTURE_BROW = "golden/fixture_brow.mp4"
REFERENCE_BROW = "golden/reference_fixture_brow.json"
RELEASE_NOTES = "RELEASE_NOTES.md"
CHANGES_FILE = "release_changes.json"
WEIGHTS_MANIFEST = "weights.sha256"
PYTHON = "3.11"
UV_MIN = "0.13.4"
REQUIRED = (FIXTURE, REFERENCE, FIXTURE_BROW, REFERENCE_BROW, RELEASE_NOTES, PUBKEY_PATH, WEIGHTS_MANIFEST,
            "app.py", "golden_check.py", "verify_install.py", *ENVS.values())
REQUIRED_FOR_RELEASE = ("ease_manager/__main__.py",)                 # the laptop-side CLI

# ── downloaded on the laptop (SHA-256 verified there) ──────────────────────────────────────────
OPENFACE_URL = ("https://huggingface.co/nutPace/openface_weights/resolve/"
                "3844412b54706ed0a930b99589508ed3c101f39e/{name}")
# sizes at that pinned revision (Hugging Face x-linked-size == local weights/, 2026-10-27), keyed by
# the SHA-256 in weights.sha256; a new hash falls back to measuring the local weights/ file
OPENFACE_SIZES = {
    "2979b33ffafda5d74b6948cd7a5b9a7a62f62b949cef24e95fd15d2883a65220": 1789735,     # Alignment_RetinaFace.pth
    "5df84c820c9f8155ec1174252b4361bb9991271e4ffe6d0a203344eaaf95f16e": 176735623,   # Landmark_68.pkl
    "b49eb62de453fbc3ef278c52b8f85630b536d0a43b82a92d6ff7a11485f12c2a": 178030153,   # Landmark_98.pkl
    "72f45843c7a3ed9500835c507467f32e864a23971160f733aeb23797a05a5bcd": 101710914,   # MTL_backbone.pth
    "75c37f8d438b7c6aed2e6b310fd0540c40dabf0dd820770bd7082668dfd7c1c1": 3827150,     # mobilenetV1X0.25_pretrain.tar
}
MEDIAPIPE = {
    "name": "face_landmarker.task",
    "dest": "models/mediapipe/face_landmarker.task",
    "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
           "face_landmarker.task",
    "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "size": 3758596,
    "platform": "any",
}
# gyan.dev "release essentials" Windows x64 build 9.0.2 (a pinned version, never the moving
# ffmpeg-release-essentials.zip alias). SHA-256 = gyan's published <gyan.dev url>.sha256, confirmed
# by downloading the zip on 2026-10-27; it holds exactly one */bin/ffmpeg.exe and one
# */bin/ffprobe.exe. The manifest URL is gyan's own GitHub release of that build: gyan.dev deletes
# a versioned package once the next ffmpeg ships (7.1.1 and 7.0 are already 404 there), so its
# URL would die in every package already emailed, while the GitHub release keeps old versions
# (7.1.1 and 7.0 still 200). Checked 2026-10-27: same size, and GitHub's own SHA-256 digest of the
# asset equals the pin below, so the hash pin is unchanged. FFMPEG_GYAN_URL is the original source.
FFMPEG = {
    "name": "ffmpeg-9.0.2-essentials_build.zip",
    "dest": "ffmpeg/ffmpeg-9.0.2-essentials_build.zip",
    "url": "https://github.com/GyanD/codexffmpeg/releases/download/9.0.2/ffmpeg-9.0.2-essentials_build.zip",
    "sha256": "60f467265b1e312373dbcd92200c2618a74850f98d3d078e94296bb3fa2047ba",
    "size": 114768076,
    "platform": "windows",
    "extract": ["bin/ffmpeg.exe", "bin/ffprobe.exe"],
}
FFMPEG_GYAN_URL = "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.0.2-essentials_build.zip"

# The block Kerun pastes into Windows PowerShell 5.1 on a new laptop (printed by every build and
# quoted in the colleague guide). Pasted as ONE script block, `& { ... }`, so PowerShell reads it
# whole and $ErrorActionPreference = 'Stop' ends it at the first failing step (pasted line by
# line, a failed unzip would still run the install); PowerShell 5.1 syntax only (no '??', no
# ternary). Its first step enables TLS 1.2 for this session (3072; PowerShell 5.1 on .NET 4 may
# otherwise offer only TLS 1.0, which GitHub refuses); it also turns off the progress bar (5.1
# redraws it per packet, which makes a download crawl). It downloads the newest release,
# ease-latest.zip, from the EASE GitHub page with the system's proxy settings; if that fails (no
# internet, a blocked site) it falls back to the newest ease-20*.zip in Downloads, which matches
# release zips only (ease-2026.10.28.1.zip, "ease-2026.10.28.1 (1).zip"), never the interim
# ease-affect-migration-*.zip; with neither, it stops with a plain message. Nothing is trusted for
# coming from GitHub: the install checks the zip's signature (the key inside it, trusted on first
# use) and prints its fingerprint for Kerun to compare. Each run uses a new folder under %TEMP%
# (a reused one would mix in files of an earlier attempt): the download goes into its download\
# subfolder and the zip is unpacked into app\ with .NET's ZipFile (Expand-Archive is a script
# module a Group Policy execution policy can block), so the unpacked copy never sits beside the
# zip; the zip's full path is what install --package gets. The child PowerShell that installs uv
# enables TLS 1.2 itself, and UV_SYSTEM_CERTS makes uv trust the Windows certificate store
# (hospital TLS inspection).
FIRST_INSTALL_PS = r'''& {
$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072
$ProgressPreference = 'SilentlyContinue'
$t = Join-Path $env:TEMP ('ease-install-' + (Get-Date -Format yyyyMMddHHmmss))
$z = Join-Path (New-Item -ItemType Directory "$t\download").FullName 'ease-latest.zip'
try { Invoke-WebRequest '@LATEST_ZIP_URL@' -UseBasicParsing -OutFile $z } catch { Write-Host 'Could not download EASE from GitHub; using the newest ease-20*.zip in Downloads.'; $z = Get-ChildItem "$env:USERPROFILE\Downloads\ease-20*.zip" -ErrorAction SilentlyContinue | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { $_.FullName } }
if (-not $z) { throw 'No EASE zip found. Download the newest ease-<version>.zip from @RELEASES_PAGE@ into Downloads, then paste this block again.' }
$d = "$t\app"
Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::ExtractToDirectory($z, $d)
powershell -ExecutionPolicy ByPass -c "[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072; irm https://astral.sh/uv/install.ps1 | iex"
$env:UV_SYSTEM_CERTS = '1'
& "$env:USERPROFILE\.local\bin\uv.exe" run --python 3.11 --no-project --directory $d -- python -m ease_manager install --package $z
}'''.replace("@LATEST_ZIP_URL@", LATEST_ZIP_URL).replace("@RELEASES_PAGE@", RELEASES_PAGE)

# --publish: the branch the release must be built from (pushed with the tag), and the GitHub
# repository origin must name — the one the laptops download from (owner/repo of RELEASES_PAGE)
PUBLISH_BRANCH = "main"
PUBLISH_REPO = "/".join(RELEASES_PAGE.split("/")[3:5])                 # onbiggerthingsB/ease
PUBLISH_TIMEOUT = 1800                                                 # seconds per push / upload

KEY_HEADER = ("# EASE release signing key: the Ed25519 private seed (hex). KEEP SECRET.\n"
              "# Never email, share, sync unencrypted or commit this file. Back it up offline.\n")
PUBKEY_HEADER = ("# EASE release public key (Ed25519, hex). Laptops pin it at first install and accept\n"
                 "# only packages signed with the matching private key, which stays on Kerun's Mac.\n")

_HEX64 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
_EPOCH_RE = re.compile(r'^PIPELINE_EPOCH\s*=\s*"([^"]+)"', re.M)


class ReleaseError(Exception):
    """The release (or key) was not made; ``str(error)`` says why in plain words."""


# ── keys ───────────────────────────────────────────────────────────────────────────────────────

def key_path(environ=None) -> Path:
    environ = os.environ if environ is None else environ
    return Path(environ.get(KEY_ENV) or DEFAULT_KEY).expanduser()


def refuse_release_key_for_test(path: Path, pub: bytes) -> None:
    """A test build (--allow-dirty-for-test: uncommitted code, checks maybe skipped) must not be
    signed with the release key — laptops pin it and would install the test zip like a release.
    The release key is ~/.ease/release_ed25519.key, or any key whose public half is the committed
    ease_manager/release_pubkey.txt (a backup copy elsewhere, say)."""
    default = Path(DEFAULT_KEY).expanduser()
    try:
        same_file = default.exists() and os.path.samefile(path, default)
    except OSError:
        same_file = False
    try:
        committed = parse_public_key(_git("show", f"HEAD:{PUBKEY_PATH}"))
    except (ReleaseError, PackageError):
        committed = None
    if same_file or pub == committed:
        raise ReleaseError(f"Test builds must use a test key, but {path} is the release key"
                           + (f" (its public half is the committed {PUBKEY_PATH})" if pub == committed else "")
                           + ". Laptops would install a test zip signed with it like a real release. "
                           f"Point {KEY_ENV} at a separate test key file.")


def load_key(path: Path) -> tuple[bytes, bytes]:
    """(32-byte seed, 32-byte public key) from a key file made by --init-key."""
    path = Path(path)
    if not path.is_file():
        raise ReleaseError(f"There is no release key at {path}. Create it once with "
                           f"`python make_release.py --init-key` (and back it up).")
    if os.stat(path).st_mode & 0o077:
        raise ReleaseError(f"The release key {path} can be read by other users of this Mac. "
                           f"Fix it with: chmod 600 '{path}'")
    try:
        text = path.read_text(encoding="ascii")
    except (OSError, UnicodeDecodeError) as e:
        raise ReleaseError(f"The release key {path} could not be read ({type(e).__name__}).") from None
    body = "\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("#"))
    found = _HEX64.findall(body)
    if len(found) != 1:
        raise ReleaseError(f"The release key {path} is damaged (it should hold one 64-hex-digit seed).")
    seed = bytes.fromhex(found[0])
    return seed, ed25519.public_key(seed)


def init_key(environ=None) -> int:
    """Create the release key (refuses to overwrite one) and write ease_manager/release_pubkey.txt."""
    path = key_path(environ)
    if path.exists() or path.is_symlink():
        raise ReleaseError(f"A release key already exists at {path}; it was not changed. "
                           f"(To use it, just build: python make_release.py.)")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    seed, pub = ed25519.generate_keypair()
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        raise ReleaseError(f"A release key already exists at {path}; it was not changed.") from None
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(KEY_HEADER + seed.hex() + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(path, 0o600)
        if load_key(path)[1] != pub:
            raise ReleaseError("The new release key could not be read back.")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    del seed

    pub_file = HERE / PUBKEY_PATH
    previous = None
    if pub_file.is_file():
        try:
            previous = parse_public_key(pub_file.read_text(encoding="utf-8"))
        except (OSError, PackageError):
            previous = b""
    tmp = pub_file.with_name(pub_file.name + ".tmp")
    tmp.write_text(PUBKEY_HEADER + format_public_key(pub), encoding="ascii")
    os.replace(tmp, pub_file)

    print(f"Created the EASE release key: {path}  (mode 0600; the private key is not shown)")
    print(f"Wrote its public half to {PUBKEY_PATH}:  {pub.hex()}")
    if previous is not None and previous != pub:
        print(f"\nWARNING: {PUBKEY_PATH} held a DIFFERENT key before. Laptops installed with the old key "
              f"will refuse packages signed with this one; each needs a fresh first install.")
    print(f"\nBack up the key now (it exists only on this Mac):\n"
          f"  • copy {path} to an encrypted USB drive, or into your password manager as a secure file;\n"
          f"  • never email it, put it in an unencrypted cloud folder, or commit it to the repo.\n"
          f"If it is lost, the laptops cannot accept updates any more: every laptop then needs a fresh\n"
          f"first install with a new key.\n\n"
          f"Next: commit ONLY the public key ({PUBKEY_PATH}).")
    return 0


# ── git ────────────────────────────────────────────────────────────────────────────────────────

def _git(*args: str) -> str:
    try:
        r = subprocess.run(["git", "-C", str(HERE), *args], capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ReleaseError(f"git could not be run ({type(e).__name__}).") from None
    if r.returncode != 0:
        msg = r.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ReleaseError(f"git {args[0]} failed: {msg[-1] if msg else 'no message'}")
    return r.stdout.decode("utf-8")


def tracked_changes() -> list[str]:
    """Tracked files with uncommitted (staged or unstaged) changes."""
    out = _git("status", "--porcelain=v1", "-z", "--untracked-files=no")
    return [e[3:] for e in out.split("\0") if len(e) > 3]


def tracked_files() -> list[str]:
    return sorted(p for p in _git("ls-files", "-z").split("\0") if p)


def stray_untracked() -> list[str]:
    """Untracked files git does not ignore, minus never-packaged ones (.claude/, runs/, *.sh, …).
    The checks run on the working tree but only tracked files ship, so such a file (say a new module
    app.py imports, never git-added) would pass the checks here and be missing on the laptops."""
    out = _git("ls-files", "--others", "--exclude-standard", "-z")
    return sorted(p for p in out.split("\0") if p and not is_excluded(p))


def release_tags() -> list[str]:
    return [t for t in _git("tag", "-l", "release-*").split() if t]


def _tag_version(tag: str) -> tuple[int, ...] | None:
    try:
        return version_key(tag[len("release-"):])
    except PackageError:
        return None


# ── checks ─────────────────────────────────────────────────────────────────────────────────────

def skip_tests_requested(test_mode: bool, environ=None) -> bool:
    """EASE_RELEASE_SKIP_TESTS=1 counts only for a --allow-dirty-for-test build."""
    environ = os.environ if environ is None else environ
    return bool(test_mode) and environ.get(SKIP_ENV) == "1"


def read_epoch(text: str, where: str) -> str:
    m = _EPOCH_RE.search(text)
    if not m:
        raise ReleaseError(f"PIPELINE_EPOCH = \"…\" was not found in {where}.")
    return m.group(1)


def read_declared_changes() -> list[dict]:
    path = HERE / CHANGES_FILE
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise ReleaseError(f"{CHANGES_FILE} is not valid JSON ({e}).") from None
    if not isinstance(data, list):
        raise ReleaseError(f'{CHANGES_FILE} must be a list: [] or [{{"key": "…", "reason": "…"}}].')
    seen = set()
    for item in data:
        if (not isinstance(item, dict) or set(item) != {"key", "reason"}
                or not all(isinstance(item[k], str) and item[k].strip() for k in ("key", "reason"))):
            raise ReleaseError(f'Every entry in {CHANGES_FILE} must be {{"key": "…", "reason": "…"}} '
                               f"(both non-empty text); found {json.dumps(item)[:120]}.")
        if item["key"] in seen:
            raise ReleaseError(f"{CHANGES_FILE} lists {item['key']} more than once.")
        seen.add(item["key"])
    return data


def check_declared_changes(declared: list[dict], epoch: str) -> None:
    """Declared keys must be values the golden check measures, and need a fresh PIPELINE_EPOCH."""
    if not declared:
        return
    try:
        known = set(json.loads((HERE / REFERENCE).read_text(encoding="utf-8"))["values"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ReleaseError(f"{REFERENCE} could not be read ({type(e).__name__}).") from None
    unknown = [d["key"] for d in declared if d["key"] not in known]
    if unknown:
        raise ReleaseError(f"{CHANGES_FILE} declares {', '.join(unknown)}, which the golden check does not "
                           f"measure (see {REFERENCE} \"values\"). Fix the key name.")
    tags = [(v, t) for t in release_tags() if (v := _tag_version(t)) is not None]
    if not tags:
        return
    last = max(tags)[1]
    try:
        last_epoch = read_epoch(_git("show", f"{last}:app.py"), f"app.py at {last}")
    except ReleaseError:
        return
    if last_epoch == epoch:
        raise ReleaseError(f"{CHANGES_FILE} declares measurement changes, but PIPELINE_EPOCH in app.py is "
                           f"still \"{epoch}\", the same as the last release ({last}). A deliberate "
                           f"change needs a new PIPELINE_EPOCH; if these changes already shipped in "
                           f"{last}, empty {CHANGES_FILE} (back to []).")


def is_excluded(path: str) -> bool:
    """Never packaged (Global Constraints), checked before the extension allowlist."""
    top = path.split("/", 1)[0]
    return (top in EXCLUDED_TOP or top.startswith(".venv") or path in EXCLUDED_FILES
            or path.endswith(EXCLUDED_SUFFIXES)
            or (path.startswith(OASIS_DIR) and path != OASIS_KEEP))


def select_files(tracked: list[str]) -> tuple[list[str], list[str], list[str]]:
    """(shipped as-is, shipped base64, left out). Anything else with a non-allowed extension —
    media, images, archives, notes — aborts the build, listing every such file."""
    plain, payload, excluded, refused = [], [], [], []
    for path in tracked:
        if is_excluded(path):
            excluded.append(path)
        elif path in PAYLOADS:
            payload.append(path)
        elif path.endswith(ALLOWED_EXTENSIONS):
            plain.append(path)
        else:
            refused.append(path)
    if refused:
        shown = "\n  ".join(refused[:20]) + ("\n  …" if len(refused) > 20 else "")
        raise ReleaseError(f"These tracked files cannot go into a text-only package:\n  {shown}\n"
                           f"Remove them from git (git rm --cached …), or, if laptops really need one, "
                           f"add it to PAYLOADS in make_release.py.")
    clash = sorted(set(plain) & {p + ".b64" for p in payload})
    if clash:
        raise ReleaseError(f"{clash[0]} is tracked, but that name is reserved for a base64 copy.")
    return plain, payload, excluded


def openface_assets() -> list[dict]:
    """The OpenFace downloads: one per weights/ line of weights.sha256. Its weights_mp/ line is the
    MediaPipe model, which ships as the separately pinned MEDIAPIPE asset; verify_install.py checks
    the laptop's copy against that line, so it must name MEDIAPIPE's file and SHA-256 (laptops
    would otherwise download one model and expect another). A line in any other folder stops the
    build too (verify_install.py accepts only weights/ and weights_mp/)."""
    assets, mediapipe = [], []
    for line in (HERE / WEIGHTS_MANIFEST).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            raise ReleaseError(f"{WEIGHTS_MANIFEST} has a malformed line: {line[:80]}")
        sha, (folder, _, name) = parts[0], parts[1].strip().lstrip("*").rpartition("/")
        if folder == "weights_mp":
            mediapipe.append((name, sha))
            continue
        if folder != "weights" or not name:
            raise ReleaseError(f"{WEIGHTS_MANIFEST} lists {parts[1].strip()[:80]}, which is outside "
                               f"weights/ and weights_mp/.")
        size = OPENFACE_SIZES.get(sha)
        if size is None:
            local = HERE / "weights" / name
            if local.is_file() and _sha256_file(local) == sha:
                size = local.stat().st_size
            else:
                raise ReleaseError(f"The size of {name} (SHA-256 {sha[:12]}…) is unknown: put the file in "
                                   f"weights/ or add it to OPENFACE_SIZES in make_release.py.")
        assets.append({"name": name, "dest": f"models/openface/{name}", "url": OPENFACE_URL.format(name=name),
                       "sha256": sha, "size": size, "platform": "any"})
    if not assets:
        raise ReleaseError(f"{WEIGHTS_MANIFEST} lists no weight files.")
    if mediapipe != [(MEDIAPIPE["name"], MEDIAPIPE["sha256"])]:
        found = ", ".join(f"weights_mp/{n} {s[:12]}…" for n, s in mediapipe) or "no weights_mp/ line"
        raise ReleaseError(f"{WEIGHTS_MANIFEST} must list the pinned MediaPipe model exactly once, as "
                           f"weights_mp/{MEDIAPIPE['name']} with SHA-256 {MEDIAPIPE['sha256'][:12]}… (found: "
                           f"{found}). Change MEDIAPIPE in make_release.py (url, sha256, size) and "
                           f"weights.sha256 together.")
    return assets


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def next_version(today: datetime.date, out_dir: Path) -> str:
    prefix = today.strftime("%Y.%m.%d")
    ns = [int(m.group(1)) for t in release_tags()
          if (m := re.fullmatch(rf"release-{re.escape(prefix)}\.([0-9]+)", t))]
    if out_dir.is_dir():
        ns += [int(m.group(1)) for p in out_dir.iterdir()
               if (m := re.fullmatch(rf"ease-{re.escape(prefix)}\.([0-9]+)(?: \([0-9]+\))?\.zip", p.name))]
    version = f"{prefix}.{max(ns, default=0) + 1}"
    try:
        version_key(version)
    except PackageError as e:
        raise ReleaseError(str(e)) from None
    return version


def run_checks() -> None:
    """The smoke suite and the golden check, streamed to the console."""
    py = HERE / ".venv" / "bin" / "python"
    if not py.is_file():
        raise ReleaseError("The main environment .venv is missing, so the smoke suite and golden check "
                           "cannot run. Build .venv from requirements-main.lock first.")
    print("\n── smoke suite: bash run_smoke_test.sh (several minutes) ──", flush=True)
    if subprocess.run(["bash", "run_smoke_test.sh"], cwd=HERE).returncode != 0:
        raise ReleaseError("The smoke suite failed (see its output above). Fix it before releasing.")
    print("\n── golden check: .venv/bin/python golden_check.py ──", flush=True)
    if subprocess.run([str(py), "golden_check.py"], cwd=HERE).returncode != 0:
        raise ReleaseError("The golden check failed: an existing measurement moved (see above).")


# ── build ──────────────────────────────────────────────────────────────────────────────────────

def package_fingerprint(manifest_bytes: bytes) -> str:
    """First 8 hex (upper-case) of SHA-256(manifest.json) — Kerun compares it with the laptop's."""
    return hashlib.sha256(manifest_bytes).hexdigest()[:8].upper()


def _read_tracked(path: str, test_mode: bool) -> bytes | None:
    p = HERE / path
    if p.is_symlink():
        raise ReleaseError(f"{path} is a symbolic link; packages hold only regular files.")
    if not p.is_file():
        if test_mode:
            return None                              # deleted in a test tree: left out
        raise ReleaseError(f"{path} is tracked but missing from the working tree.")
    return p.read_bytes()


def _pubkey_member(pub: bytes, tracked: set[str], test_mode: bool) -> tuple[bytes, str]:
    """(release_pubkey.txt bytes for the zip, note). Real builds ship the committed file and
    require it to match the signing key; test builds substitute the key's own if it does not."""
    path = HERE / PUBKEY_PATH
    committed = None
    if PUBKEY_PATH in tracked and path.is_file():
        try:
            if parse_public_key(path.read_text(encoding="utf-8")) == pub:
                committed = path.read_bytes()
        except (OSError, PackageError):
            pass
    if committed is not None:
        return committed, ""
    if not test_mode:
        raise ReleaseError(f"{PUBKEY_PATH} is not committed or does not match the release key "
                           f"({key_path()}). Laptops would refuse this package. Commit the public key "
                           f"that `--init-key` wrote for this key.")
    return (PUBKEY_HEADER + format_public_key(pub)).encode("ascii"), \
        f"test build: {PUBKEY_PATH} is not committed for this key, so the zip carries the signing key's own"


def build(out_dir: Path, test_mode: bool, environ=None, today: datetime.date | None = None,
          publishing: bool = False) -> Path:
    environ = os.environ if environ is None else environ
    if environ.get(SKIP_ENV) and not test_mode:
        print(f"Note: {SKIP_ENV} is ignored for a real release; the smoke suite and golden check run.")
    skip = skip_tests_requested(test_mode, environ)

    # 1. cheap checks first (nothing slow runs if any of these fail)
    if test_mode and not (environ.get(KEY_ENV) or "").strip():
        raise ReleaseError(f"Test builds must use a test key: a --allow-dirty-for-test build is never "
                           f"signed with the release key ({DEFAULT_KEY}). Set {KEY_ENV} to a separate "
                           f"test key file.")
    path = key_path(environ)
    seed, pub = load_key(path)
    if test_mode:
        refuse_release_key_for_test(path, pub)
    head = _git("rev-parse", "HEAD").strip()
    dirty = tracked_changes()
    if dirty and not test_mode:
        shown = ", ".join(dirty[:8]) + (" …" if len(dirty) > 8 else "")
        raise ReleaseError(f"The repo has uncommitted changes ({shown}). A release is built only from a "
                           f"clean, committed tree: commit or stash them first.")
    stray = [] if test_mode else stray_untracked()
    if stray:
        shown = "\n  ".join(stray[:20]) + ("\n  …" if len(stray) > 20 else "")
        raise ReleaseError(f"These files are not tracked by git:\n  {shown}\nThe smoke suite and golden "
                           f"check would use them, but the package would not carry them. Commit (git add) "
                           f"only code the app needs; anything else - figures, exports, notes, anything "
                           f"from participants - add to .gitignore or move out of the repo.")
    tracked = tracked_files()
    pub_bytes, pub_note = _pubkey_member(pub, set(tracked), test_mode)
    required = REQUIRED + (() if test_mode else REQUIRED_FOR_RELEASE)
    missing = [p for p in required if p not in tracked and not (p == PUBKEY_PATH and test_mode)]
    if missing:
        raise ReleaseError(f"Required file(s) not tracked by git: {', '.join(missing)}.")
    epoch = read_epoch((HERE / "app.py").read_text(encoding="utf-8"), "app.py")
    declared = read_declared_changes()
    check_declared_changes(declared, epoch)
    plain, payload, excluded = select_files(tracked)
    assets = openface_assets() + [dict(MEDIAPIPE), json.loads(json.dumps(FFMPEG))]
    _warn_release_notes()

    # 2. the slow checks, then make sure they changed nothing
    if skip:
        print(f"Test build: {SKIP_ENV}=1 — the smoke suite and golden check are skipped.")
    else:
        run_checks()
        if _git("rev-parse", "HEAD").strip() != head or (tracked_changes() and not test_mode):
            raise ReleaseError("The repo changed while the checks ran; run make_release.py again.")

    # 3. members + signed manifest
    members: dict[str, bytes] = {}
    for path in plain:
        data = _read_tracked(path, test_mode)
        if data is not None:
            members[path] = data
    payloads: dict[str, str] = {}
    for path in payload:
        data = _read_tracked(path, test_mode)
        if data is not None:
            members[path + ".b64"] = base64.encodebytes(data)
            payloads[path] = path + ".b64"
    members[PUBKEY_PATH] = pub_bytes
    for name in (FIXTURE, FIXTURE_BROW):
        if name not in payloads:
            raise ReleaseError(f"{name} is missing; the laptops' before/after check needs it.")
    for name in (*ENVS.values(), REFERENCE, REFERENCE_BROW, RELEASE_NOTES):
        if name not in members:
            raise ReleaseError(f"{name} is missing from the working tree.")
    big = [n for n, d in members.items() if len(d) > MAX_MEMBER_BYTES]
    if big:
        raise ReleaseError(f"Too large for a package (over 5 MB): {', '.join(sorted(big))}.")
    bad = [n for n in members if not n.endswith(ALLOWED_EXTENSIONS)]
    if bad:                                                   # cannot happen; belt and braces
        raise ReleaseError(f"Not allowed in a text-only package: {', '.join(sorted(bad))}.")

    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    version = next_version(today or datetime.date.today(), out_dir)
    final = out_dir / f"ease-{version}.zip"
    if final.exists():
        raise ReleaseError(f"{final} already exists.")
    commit = _git("rev-parse", "--short=7", "HEAD").strip() + ("-dirty" if dirty else "")
    manifest = {
        "format": 1, "app": "EASE", "version": version, "commit": commit,
        "pipeline_epoch": epoch, "declared_changes": declared,
        "files": {n: hashlib.sha256(d).hexdigest() for n, d in sorted(members.items())},
        "payloads": dict(sorted(payloads.items())),
        "envs": dict(ENVS), "assets": assets, "python": PYTHON, "uv_min": UV_MIN,
        "fixture": FIXTURE, "reference": REFERENCE, "release_notes": RELEASE_NOTES,
        "fixture_brow": FIXTURE_BROW, "reference_brow": REFERENCE_BROW,
    }
    manifest_bytes, sig = sign_manifest(manifest, seed)
    del seed

    # 4. write to a .part file, check it like a laptop would, then tag and move into place
    part = out_dir / f".ease-{version}.zip.part"
    part.unlink(missing_ok=True)
    try:
        _write_zip(part, manifest_bytes, sig, members)
        size = part.stat().st_size
        if size >= MAX_ZIP_BYTES:
            raise ReleaseError(f"The package is {size / 1048576:.1f} MB; it must stay under 20 MB.")
        try:
            pinned = read_package(part, pub)
            first = read_package(part, None)
        except PackageError as e:
            raise ReleaseError(f"The built zip failed the laptop-side check: {e}") from None
        if pinned.version != version or first.trust != "first-use":
            raise ReleaseError("The built zip failed the laptop-side check (version / embedded key).")
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)
    tag = f"release-{version}"
    if not test_mode:
        try:
            _git("tag", tag, head)
        except ReleaseError:
            final.unlink(missing_ok=True)
            raise

    _report(final, version, commit, manifest_bytes, declared, epoch, excluded, pub_note,
            tag if not test_mode else None, publishing)
    return final


def _write_zip(path: Path, manifest_bytes: bytes, sig: bytes, members: dict[str, bytes]) -> None:
    stamp = time.localtime()[:6]
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for name, data in [("manifest.json", manifest_bytes), ("manifest.sig", sig),
                           *sorted(members.items())]:
            info = zipfile.ZipInfo(name, date_time=stamp)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)


def _warn_release_notes() -> None:
    notes = HERE / RELEASE_NOTES
    try:
        text = notes.read_text(encoding="utf-8")
    except OSError:
        return
    if "(Describe the change" in text:
        print(f"Note: {RELEASE_NOTES} is still the template; write this release's notes before sending it.")
    tags = [(v, t) for t in release_tags() if (v := _tag_version(t)) is not None]
    if tags:
        last = max(tags)[1]
        try:
            if not _git("diff", "--name-only", last, "--", RELEASE_NOTES).strip():
                print(f"Note: {RELEASE_NOTES} is unchanged since {last}.")
        except ReleaseError:
            pass


def _report(final: Path, version: str, commit: str, manifest_bytes: bytes, declared: list[dict],
            epoch: str, excluded: list[str], pub_note: str, tag: str | None, publishing: bool = False) -> None:
    size = final.stat().st_size
    print(f"\nBuilt EASE {version}" + ("  (TEST BUILD — do not send)" if tag is None else ""))
    print(f"  zip:          {final}")
    print(f"  size:         {size / 1048576:.2f} MB ({size:,} bytes)")
    print(f"  fingerprint:  {package_fingerprint(manifest_bytes)}   (first 8 hex of SHA-256 of manifest.json;"
          f" the laptop prints the same at first install)")
    print(f"  commit:       {commit}   pipeline epoch: {epoch}")
    print(f"  tag:          {tag or 'none (test build)'}")
    if declared:
        print("  declared measurement changes (laptops will accept these values moving):")
        for d in declared:
            print(f"    • {d['key']}: {d['reason']}")
    else:
        print("  declared measurement changes: none (every existing value must stay identical)")
    if excluded:
        print(f"  left out ({len(excluded)} tracked file(s) never packaged): "
              + ", ".join(excluded[:6]) + (" …" if len(excluded) > 6 else ""))
    if pub_note:
        print(f"  {pub_note}")
    if tag is None:
        print("\nTest build: never publish it or send it to the laptops. The first-install block, for "
              "reference:\n")
        print(FIRST_INSTALL_PS)
        print()
        return
    if publishing:
        print(f"\nNext: publishing it on GitHub ({RELEASES_PAGE}), below.")
    else:
        print(f"\nNot published (no --publish). To put it on GitHub ({RELEASES_PAGE}), run in {HERE}:")
        for step in _publish_commands(version, final):
            print(f"  {step}")
    print(f"\nHow the laptops get {version}:")
    print(f"  • Updates: once it is published, colleagues just double-click \"Update EASE\". It downloads\n"
          f"    {LATEST_ZIP_URL},\n"
          f"    checks its signature against the laptop's pinned key, then runs the before/after check.")
    print(f"  • Email still works as a fallback (and when GitHub cannot be reached): send {final.name};\n"
          f"    saved into Downloads, \"Update EASE\" finds it there.")
    print("  • First install on a new laptop (Kerun only): paste this into Windows PowerShell. It downloads\n"
          "    the newest release from GitHub, or else uses the newest ease-20*.zip in Downloads:\n")
    print(FIRST_INSTALL_PS)
    print()


# ── publish (--publish) ────────────────────────────────────────────────────────────────────────

def _publish_run(args: list[str]) -> str:
    """Run one publishing command (git push / gh release create) in the repo and return what it
    printed on stdout (shown too); its messages and prompts go straight to the console. Every
    publishing command goes through here, so tests can replace it."""
    print("  $ " + " ".join(shlex.quote(a) for a in args), flush=True)
    try:
        r = subprocess.run(args, cwd=HERE, stdout=subprocess.PIPE, text=True, timeout=PUBLISH_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ReleaseError(f"`{' '.join(args[:3])}` could not be run ({type(e).__name__}"
                           + (": is the GitHub CLI installed? brew install gh" if args[0] == "gh" else "")
                           + ").") from None
    if r.stdout:
        print(r.stdout.rstrip(), flush=True)
    if r.returncode != 0:
        raise ReleaseError(f"`{' '.join(args[:3])}` failed (exit {r.returncode}; its message is above).")
    return r.stdout or ""


def _publish_commands(version: str, final: Path) -> list[str]:
    """What --publish does, as shell commands to run by hand in the repo (zsh / bash)."""
    tag, zip_arg = f"release-{version}", shlex.quote(str(final))
    return [f'd=$(mktemp -d) && cp {zip_arg} "$d/{LATEST_ZIP_NAME}"',
            f"git push origin {PUBLISH_BRANCH}",
            f"git push origin {tag}",
            f'gh release create {tag} {zip_arg} "$d/{LATEST_ZIP_NAME}" --title {shlex.quote("EASE " + version)} '
            f"--notes-file {RELEASE_NOTES} --verify-tag --latest"]


def _origin_repo(url: str) -> str:
    """owner/repo of a GitHub remote URL (https://github.com/o/r(.git), git@github.com:o/r.git)."""
    path = re.sub(r"^(?:[a-z+]+://)?(?:[^@/]+@)?github\.com[:/]", "", url.strip(), flags=re.I)
    return path.removesuffix("/").removesuffix(".git")


def publish_preflight() -> None:
    """--publish, before anything slow runs: the release must be built from main, and origin must
    be the GitHub repository the laptops download from."""
    try:
        origin = _git("remote", "get-url", "origin").strip()
    except ReleaseError:
        raise ReleaseError(f"--publish needs a git remote named origin (the GitHub repository the laptops "
                           f"download from). Add it once: git remote add origin "
                           f"https://github.com/{PUBLISH_REPO}.git") from None
    if _origin_repo(origin).casefold() != PUBLISH_REPO.casefold():
        raise ReleaseError(f"origin is {origin}, but the laptops download from {RELEASES_PAGE} "
                           f"(ease_manager/feed.py). Point origin there: git remote set-url origin "
                           f"https://github.com/{PUBLISH_REPO}.git")
    try:
        branch = _git("symbolic-ref", "--short", "-q", "HEAD").strip()
    except ReleaseError:
        branch = ""
    if branch != PUBLISH_BRANCH:
        raise ReleaseError(f"--publish pushes {PUBLISH_BRANCH} with the release tag, so build the release "
                           f"from {PUBLISH_BRANCH} (this checkout is on {branch or 'a detached HEAD'}).")


def _check_uploads(uploads: list[Path], key_file: Path) -> None:
    """The release assets are public: each must be one of the two zips — a regular file named like
    a release zip — and must not be the signing key, hold it in its folder tree, or carry a file
    named like it."""
    key_res = Path(os.path.abspath(key_file.expanduser())).resolve()
    names = [p.name for p in uploads]
    if len(uploads) != 2 or names[1] != LATEST_ZIP_NAME or not re.fullmatch(r"ease-[0-9.]+\.zip", names[0]):
        raise ReleaseError(f"Refusing to publish {names}: a release uploads exactly ease-<version>.zip and "
                           f"{LATEST_ZIP_NAME}.")
    for p in uploads:
        res = Path(os.path.abspath(p)).resolve()
        same = res == key_res
        if not same and key_file.exists() and p.exists():
            same = os.path.samefile(p, key_file)
        if (same or res in key_res.parents or key_res.name in str(p) or p.is_symlink()
                or not p.is_file() or not zipfile.is_zipfile(p)):
            raise ReleaseError(f"Refusing to publish {p}: it is not a plain release zip, or it is (or "
                               f"names) the signing key {key_file}.")
        with zipfile.ZipFile(p) as zf:
            bad = [n for n in zf.namelist() if Path(n).name == key_res.name or n.startswith(".ease/")]
        if bad:
            raise ReleaseError(f"Refusing to publish {p}: it contains {bad[0]}, named like the signing key.")
    if _sha256_file(uploads[0]) != _sha256_file(uploads[1]):
        raise ReleaseError(f"Refusing to publish: {names[1]} is not an identical copy of {names[0]}.")


def publish(final: Path, environ=None) -> str:
    """After a successful build and tag: push main and the one new tag, then create the GitHub
    release with exactly ease-<version>.zip and an identical ease-latest.zip. Returns the
    release's URL."""
    environ = os.environ if environ is None else environ
    version = final.name.removeprefix("ease-").removesuffix(".zip")
    tag = f"release-{version}"
    publish_preflight()                              # again: origin and branch, just before pushing
    staging = Path(tempfile.mkdtemp(prefix="ease-publish-"))
    try:
        latest = staging / LATEST_ZIP_NAME
        shutil.copyfile(final, latest)
        _check_uploads([final, latest], key_path(environ))
        print(f"\n── publishing EASE {version} on GitHub ──", flush=True)
        _publish_run(["git", "push", "origin", PUBLISH_BRANCH])
        _publish_run(["git", "push", "origin", tag])                  # this one tag only, never --tags
        out = _publish_run(["gh", "release", "create", tag, str(final), str(latest),
                            "--title", f"EASE {version}", "--notes-file", RELEASE_NOTES, "--verify-tag",
                            "--latest"])          # /releases/latest/ must serve THIS release
    except ReleaseError as e:
        steps = "\n  ".join(_publish_commands(version, final))
        raise ReleaseError(f"{e}\nThe zip and the tag {tag} are made; finish publishing by hand in {HERE} "
                           f"(skip the steps that already worked):\n  {steps}") from None
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    urls = [w for w in out.split() if w.startswith("https://")]
    url = urls[-1] if urls else f"{RELEASES_PAGE}/tag/{tag}"
    print(f"\nPublished EASE {version}: {url}")
    print(f"Laptops get it from {LATEST_ZIP_URL} (\"Update EASE\").")
    return url


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build the signed, text-only EASE release zip.")
    ap.add_argument("--init-key", action="store_true",
                    help="create the release key (once) and write ease_manager/release_pubkey.txt")
    ap.add_argument("--out", metavar="DIR",
                    help=f"output folder (default {DEFAULT_OUT}; for a test build <repo>/{TEST_OUT})")
    ap.add_argument("--publish", action="store_true",
                    help=f"after a successful build and tag: push {PUBLISH_BRANCH} and the tag to origin and "
                         f"create the GitHub release ({RELEASES_PAGE}) with ease-<version>.zip and "
                         f"{LATEST_ZIP_NAME}")
    ap.add_argument("--allow-dirty-for-test", action="store_true",
                    help=f"tests only: build from uncommitted changes, no tag, signed with the test key "
                         f"in {KEY_ENV} (never the release key)")
    args = ap.parse_args(argv)
    if args.init_key:
        if args.out or args.allow_dirty_for_test or args.publish:
            ap.error("--init-key takes no other options")
        try:
            return init_key()
        except ReleaseError as e:
            print(f"Release key NOT created: {e}")
            return 1
    if args.publish and args.allow_dirty_for_test:
        ap.error("--publish is for real releases only (a test build is never published)")
    try:
        if args.publish:
            publish_preflight()                      # before the slow checks, not after them
        default_out = HERE / TEST_OUT if args.allow_dirty_for_test else Path(DEFAULT_OUT)
        final = build(Path(args.out) if args.out else default_out, args.allow_dirty_for_test,
                      publishing=args.publish)
    except ReleaseError as e:
        print(f"\nRelease NOT built: {e}")
        return 1
    if not args.publish:
        return 0
    try:
        publish(final)
        return 0
    except ReleaseError as e:
        print(f"\nRelease built and tagged, but NOT published: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
