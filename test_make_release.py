"""Release builder (make_release.py) — the signed, text-only EASE release zip built on Kerun's Mac.

Everything runs in temporary clones of this repo with a temporary release key (EASE_RELEASE_KEY,
HOME pointed at a temp folder too, so the real ~/.ease key is never touched) and --out to a temp
folder (never ~/Downloads):

  • --init-key creates the key file (mode 0600) and ease_manager/release_pubkey.txt, never prints
    the private seed; a second --init-key refuses and changes nothing; load_key refuses a key file
    other users can read.
  • A test build (--allow-dirty-for-test + EASE_RELEASE_SKIP_TESTS=1) passes read_package with the
    test public key ("pinned") and with the key embedded in the zip ("first-use"); every member has
    an allowed extension; tracked files under runs/ .venv* weights/ .claude/, golden/reference_local
    .json, assets/oasis/* and *.sh/*.ps1 are left out; golden/fixture.mp4.b64 and the moving-brow
    golden/fixture_brow.mp4.b64 (< 5 MB, the per-file limit) decode to the repo files
    byte-identically (weights.sha256 travels as base64 text too); the manifest names fixture /
    reference and fixture_brow / reference_brow (both references shipped); the manifest has 5 OpenFace
    (weights.sha256's weights/ lines), 1 MediaPipe (equal to its weights_mp/ line, which
    verify_install checks on the laptop) and 1 pinned (versioned, not "latest") ffmpeg asset, each
    with a 64-hex sha256 and a positive size; the ffmpeg URL is the versioned build on gyan's
    GitHub releases (persistent; gyan.dev deletes superseded packages); zip < 20 MB; version =
    today.N; a test build creates no tag; a second build into the same folder gets N+1; existing
    tags release-<today>.1/.2 → the next build is .3. The printed first-install PowerShell block is
    one `& { … }` block of at most 15 lines that stops at the first error (PS 5.1 syntax), enables
    TLS 1.2 as its first step, downloads feed.LATEST_ZIP_URL (…/releases/latest/download/
    ease-latest.zip) with Invoke-WebRequest inside try/catch into a new %TEMP% folder, falls back to
    the newest ease-20*.zip in Downloads (never the interim ease-affect-migration-*.zip), stops with
    a plain message naming the GitHub page when there is neither, unzips into a separate new folder
    with .NET ZipFile, passes the zip's full path to install --package, enables TLS 1.2 for the uv
    installer and sets UV_SYSTEM_CERTS before uv runs.
  • A clone without golden/fixture_brow.mp4 or golden/reference_fixture_brow.json tracked is refused
    (both are REQUIRED), naming the file, no zip.
  • A stray tracked notes.wav aborts the build, naming it. So does a weights.sha256 whose
    weights_mp/ line disagrees with the pinned MediaPipe model, or that has a line outside
    weights/ and weights_mp/.
  • release_changes.json: a declared change is signed into the manifest; an unknown key is refused;
    the same declaration with PIPELINE_EPOCH unchanged since the last release tag is refused
    (stale), and accepted once the epoch is bumped.
  • A real build (no --allow-dirty-for-test) refuses a dirty tree, refuses a committed
    release_pubkey.txt that does not match the key, and ignores EASE_RELEASE_SKIP_TESTS (a clean
    clone without .venv is refused at the smoke-test stage) — no zip and no tag in each case. With
    stand-ins for the smoke suite and .venv/bin/python (golden check): a failing smoke suite, a
    failing golden check, a check that changes a tracked file and an untracked, not-ignored file
    are each refused (no zip, no tag); passing checks → the zip and the tag release-<today>.1, and
    (no --publish) the printed GitHub steps.
  • --publish (git push and gh replaced by a recorder in a child Python: nothing is pushed, gh is
    never run): refused before building without an origin remote, with origin naming another
    repository, or off main; with --allow-dirty-for-test a usage error. On main with origin =
    github.com/onbiggerthingsB/ease, after the build and tag it runs exactly `git push origin main`,
    `git push origin release-<v>` (never --tags) and `gh release create release-<v> <zip>
    <tmp>/ease-latest.zip --title "EASE <v>" --notes-file RELEASE_NOTES.md --verify-tag --latest`, uploading
    exactly the two byte-identical zips (neither the key, nor holding a file named like it), removes
    the staging copy and prints the release URL; a failing gh step → exit 1 with the steps to finish
    by hand. _check_uploads refuses the key, a third file, a symlink, a different zip and a zip
    holding a file named like the key.
  • A test build is never signed with the release key: without EASE_RELEASE_KEY (it would use
    ~/.ease/release_ed25519.key), with EASE_RELEASE_KEY naming that file, or with a key whose public
    half is the committed release_pubkey.txt → refused, no zip; a test build without --out goes to
    <repo>/dist/, never ~/Downloads.

Standard library only, no network:
    .venv/bin/python test_make_release.py        (any Python 3.11 works; exit 0 = PASS, 1 = FAIL)
"""

import base64
import datetime
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ease_manager import ed25519                                       # noqa: E402
from ease_manager.manifest import (                                    # noqa: E402
    PackageError, extract_package, format_public_key, parse_public_key, read_package,
)

ALLOWED = {".py", ".md", ".txt", ".lock", ".json", ".css", ".html", ".b64", ".sig", ".toml"}
# files this task creates or changes: copied over each clone's HEAD so the test also runs before
# they are committed (after the commit the overlay is a no-op)
OVERLAY = ["make_release.py", "RELEASE_NOTES.md", "release_changes.json", ".gitignore",
           "ease_manager/release_pubkey.txt", "ease_manager/feed.py",
           "test_make_release.py"]
# --publish runs make_release.main() in a child Python whose _publish_run (the one door to git push
# and gh) only records what it was asked to run: nothing is pushed and gh is never called. The
# uploads are fingerprinted while they exist (the staging folder is removed afterwards).
_PUBLISH_DRIVER = r"""
import hashlib, json, sys, zipfile
from pathlib import Path
repo, log, fail_on = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, str(repo))
import make_release as m
assert Path(m.__file__).resolve().parent == repo.resolve()
calls = []
def fake_run(args):
    rec = {"args": list(args)}
    if list(args[:3]) == ["gh", "release", "create"]:
        rec["uploads"] = [{"path": a, "name": Path(a).name, "is_file": Path(a).is_file(),
                           "symlink": Path(a).is_symlink(),
                           "sha256": hashlib.sha256(Path(a).read_bytes()).hexdigest(),
                           "members": zipfile.ZipFile(a).namelist()}
                          for a in args[4:] if not a.startswith("--") and a.endswith(".zip")]
    calls.append(rec)
    log.write_text(json.dumps(calls), encoding="utf-8")
    if fail_on and args[0] == fail_on:
        raise m.ReleaseError(f"`{' '.join(args[:3])}` failed (exit 1; its message is above).")
    if args[0] == "gh":
        return f"https://github.com/onbiggerthingsB/ease/releases/tag/{args[3]}\n"
    return ""
m._publish_run = fake_run
sys.exit(m.main(sys.argv[4:]))
"""
HF = "https://huggingface.co/nutPace/openface_weights/resolve/3844412b54706ed0a930b99589508ed3c101f39e/"
MEDIAPIPE_SHA = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
SHA_RE = re.compile(r"[0-9a-f]{64}")
TODAY = datetime.date.today().strftime("%Y.%m.%d")


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r


def _clone(tmp: Path, name: str) -> Path:
    """A throwaway clone of this repo's HEAD with this task's files overlaid and no release tags."""
    repo = tmp / name
    subprocess.run(["git", "clone", "-q", str(HERE), str(repo)], check=True, capture_output=True)
    for rel in OVERLAY:
        src = HERE / rel
        if src.is_file():
            shutil.copyfile(src, repo / rel)
            _git(repo, "add", "--", rel)
    for tag in _git(repo, "tag", "-l", "release-*").stdout.split():
        _git(repo, "tag", "-d", tag)
    return repo


def _commit_all(repo: Path, msg: str = "test") -> None:
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=EASE test", "-c", "user.email=test@example.invalid",
         "commit", "-q", "--no-verify", "-m", msg)


def _run(repo: Path, env_base: dict, *args: str, skip_tests: bool = True,
         extra: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(env_base, **(extra or {}))
    if skip_tests:
        env["EASE_RELEASE_SKIP_TESTS"] = "1"
    return subprocess.run([sys.executable, str(repo / "make_release.py"), *args],
                          cwd=repo, env=env, capture_output=True, text=True, timeout=600)


def _publish(repo: Path, env_base: dict, tmp: Path, *args: str,
             fail_on: str = "") -> tuple[subprocess.CompletedProcess, list[dict]]:
    """make_release.py <args> in `repo` with publishing recorded, never run (see _PUBLISH_DRIVER)."""
    log = tmp / f"publish-calls-{len(list(tmp.glob('publish-calls-*')))}.json"
    r = subprocess.run([sys.executable, "-c", _PUBLISH_DRIVER, str(repo), str(log), fail_on, *args],
                       cwd=repo, env=env_base, capture_output=True, text=True, timeout=600)
    return r, (json.loads(log.read_text(encoding="utf-8")) if log.is_file() else [])


def _zips(out: Path) -> list[Path]:
    return sorted(out.glob("*.zip")) if out.is_dir() else []


def _tags(repo: Path) -> list[str]:
    return _git(repo, "tag", "-l", "release-*").stdout.split()


def main() -> int:
    checks: list[tuple[str, bool]] = []

    def check(name: str, cond) -> bool:
        checks.append((name, bool(cond)))
        return bool(cond)

    with tempfile.TemporaryDirectory(prefix="ease_release_test_") as td:
        tmp = Path(td)
        home = tmp / "home"
        home.mkdir()
        key = tmp / "keys" / "release_ed25519.key"
        env_base = {k: v for k, v in os.environ.items() if not k.startswith("EASE_RELEASE")}
        env_base.update(HOME=str(home), EASE_RELEASE_KEY=str(key), PYTHONDONTWRITEBYTECODE="1")

        # ── 1. --init-key ──────────────────────────────────────────────────────────────────────
        ka = _clone(tmp, "repo_key")
        r = _run(ka, env_base, "--init-key", skip_tests=False)
        out1 = r.stdout + r.stderr
        check("--init-key exits 0", r.returncode == 0) or print(out1)
        check("--init-key creates the key file", key.is_file())
        mode = stat.S_IMODE(key.stat().st_mode) if key.exists() else None
        check(f"key file mode is 0600 (got {oct(mode) if mode is not None else None})", mode == 0o600)
        pub_file = ka / "ease_manager" / "release_pubkey.txt"
        test_pub = None
        try:
            test_pub = parse_public_key(pub_file.read_text(encoding="utf-8"))
        except (OSError, PackageError):
            pass
        check("--init-key writes ease_manager/release_pubkey.txt (one parseable key)", test_pub is not None)
        import make_release                                             # noqa: E402 (after env set)
        seed = None
        try:
            seed, pub = make_release.load_key(key)
            check("release_pubkey.txt is the public half of the new key", pub == test_pub
                  and ed25519.public_key(seed) == pub)
        except Exception as e:                                          # noqa: BLE001
            check(f"load_key reads the new key ({type(e).__name__}: {e})", False)
        check("--init-key never prints the private seed",
              seed is not None and seed.hex() not in out1 and seed.hex().upper() not in out1
              and base64.b64encode(seed).decode() not in out1)
        check("--init-key prints backup instructions", "back up" in out1.lower())
        key_bytes, pub_bytes = key.read_bytes() if key.exists() else b"", pub_file.read_bytes() if pub_file.exists() else b""
        r2 = _run(ka, env_base, "--init-key", skip_tests=False)
        check("second --init-key refuses (exit 1)", r2.returncode == 1)
        check("…saying a key already exists", "already exists" in (r2.stdout + r2.stderr))
        check("…and changes neither the key nor release_pubkey.txt",
              key.read_bytes() == key_bytes and pub_file.read_bytes() == pub_bytes)
        loose = tmp / "keys" / "loose.key"
        shutil.copyfile(key, loose)
        os.chmod(loose, 0o644)
        try:
            make_release.load_key(loose)
            check("load_key refuses a key file other users can read", False)
        except make_release.ReleaseError as e:
            check("load_key refuses a key file other users can read (plain message)", "chmod 600" in str(e))
        check("EASE_RELEASE_SKIP_TESTS is honoured only with --allow-dirty-for-test",
              make_release.skip_tests_requested(True, {"EASE_RELEASE_SKIP_TESTS": "1"})
              and not make_release.skip_tests_requested(False, {"EASE_RELEASE_SKIP_TESTS": "1"})
              and not make_release.skip_tests_requested(True, {}))
        if test_pub is None:
            test_pub = b"\x00" * 32

        # ── 2. test build: contents, exclusions, payloads, assets, version ─────────────────────
        rb = _clone(tmp, "repo_build")
        planted = {                                     # tracked by mistake → must never ship
            "runs/P01_pre/result.json": b'{"participant": "P01"}\n',
            "_exports/ease_results.json": b"[]\n",
            ".claude/settings.json": b"{}\n",
            ".venv-extra/lib/site.py": b"x = 1\n",
            "weights/extra.pth": b"\x00\x01",
            "golden/reference_local.json": b"{}\n",
            "assets/oasis/I001.json": b"{}\n",
            "tools/helper.sh": b"echo hi\n",
            "tools/helper.ps1": b"Write-Host hi\n",
        }
        for rel, data in planted.items():
            p = rb / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            _git(rb, "add", "-f", "--", rel)
        out_a = tmp / "out_a"
        r = _run(rb, env_base, "--out", str(out_a), "--allow-dirty-for-test")
        check("test build exits 0", r.returncode == 0) or print(r.stdout + r.stderr)
        zips = _zips(out_a)
        check("exactly one zip written to --out", len(zips) == 1)
        zpath = zips[0] if zips else out_a / "missing.zip"
        m = re.fullmatch(rf"ease-({re.escape(TODAY)}\.([0-9]+))\.zip", zpath.name)
        check(f"zip is named ease-<today YYYY.MM.DD.N>.zip ({zpath.name})", m is not None)
        version, n = (m.group(1), int(m.group(2))) if m else ("?", 0)
        pkg = None
        try:
            pkg = read_package(zpath, test_pub)
            check("read_package with the test public key → trust 'pinned'", pkg.trust == "pinned")
        except PackageError as e:
            check(f"read_package with the test public key ({e})", False)
        try:
            fu = read_package(zpath, None)
            check("read_package with the key embedded in the zip → 'first-use'", fu.trust == "first-use")
        except PackageError as e:
            check(f"read_package with the embedded key ({e})", False)
        check("manifest version matches the zip name", pkg is not None and pkg.version == version)
        names = []
        if zpath.is_file():
            with zipfile.ZipFile(zpath) as zf:
                names = zf.namelist()
        bad_ext = [x for x in names if Path(x).suffix not in ALLOWED]
        check(f"every member has an allowed extension {bad_ext[:5]}", names and not bad_ext)
        leaked = [x for x in names if x.split("/")[0] in ("runs", "_exports", "weights", ".claude")
                  or x.split("/")[0].startswith(".venv") or x.startswith("assets/oasis/I001")
                  or x.startswith("golden/reference_local") or x.endswith((".sh", ".ps1", ".sh.b64",
                                                                         ".ps1.b64"))]
        check(f"nothing under runs/ _exports/ .venv* weights/ .claude/, no .sh/.ps1 {leaked[:5]}", not leaked)
        check("no stray dotfiles (.gitignore) in the zip", not any(x.split("/")[-1].startswith(".")
                                                                    for x in names))
        man = pkg.manifest if pkg else {}
        files = man.get("files", {})
        b64_ok = False
        if "golden/fixture.mp4.b64" in names:
            with zipfile.ZipFile(zpath) as zf:
                raw = zf.read("golden/fixture.mp4.b64")
            b64_ok = base64.b64decode(b"".join(raw.split())) == (HERE / "golden" / "fixture.mp4").read_bytes()
        check("golden/fixture.mp4.b64 present and decodes to the repo fixture byte-identically", b64_ok)
        brow_raw = b""
        if "golden/fixture_brow.mp4.b64" in names:
            with zipfile.ZipFile(zpath) as zf:
                brow_info = zf.getinfo("golden/fixture_brow.mp4.b64")
                brow_raw = zf.read(brow_info)
        check(f"golden/fixture_brow.mp4.b64 ({len(brow_raw) / 1e6:.2f} MB, under the 5 MB per-file limit) "
              f"decodes to the repo's moving-brow clip byte-identically",
              brow_raw and len(brow_raw) < 5 * 1024 * 1024
              and base64.b64decode(b"".join(brow_raw.split())) == (HERE / "golden" / "fixture_brow.mp4").read_bytes())
        check("golden/reference_fixture_brow.json shipped as is",
              "golden/reference_fixture_brow.json" in names and files.get("golden/reference_fixture_brow.json")
              == hashlib.sha256((HERE / "golden" / "reference_fixture_brow.json").read_bytes()).hexdigest())
        check("payloads map the five binaries (+ text files with other extensions) to .b64",
              man.get("payloads", {}).get("golden/fixture.mp4") == "golden/fixture.mp4.b64"
              and man.get("payloads", {}).get("golden/fixture_brow.mp4") == "golden/fixture_brow.mp4.b64"
              and man.get("payloads", {}).get("samples/sample_face.jpg") == "samples/sample_face.jpg.b64"
              and man.get("payloads", {}).get("weights.sha256") == "weights.sha256.b64")
        assets = man.get("assets", [])
        of = [a for a in assets if str(a.get("dest", "")).startswith("models/openface/")]
        mp = [a for a in assets if str(a.get("dest", "")).startswith("models/mediapipe/")]
        ff = [a for a in assets if str(a.get("dest", "")).startswith("ffmpeg/")]
        check(f"assets: 5 OpenFace, 1 MediaPipe, 1 ffmpeg (got {len(of)}/{len(mp)}/{len(ff)}, total {len(assets)})",
              len(of) == 5 and len(mp) == 1 and len(ff) == 1 and len(assets) == 7)
        check("every asset has a 64-hex sha256 and a positive integer size",
              assets and all(isinstance(a.get("sha256"), str) and SHA_RE.fullmatch(a["sha256"])
                             and type(a.get("size")) is int and a["size"] > 0 for a in assets))
        wsha = {"weights": {}, "weights_mp": {}}
        for ln in (HERE / "weights.sha256").read_text().splitlines():
            if ln.strip():
                h, f = ln.split(None, 1)
                folder, _, name = f.strip().lstrip("*").rpartition("/")
                wsha.setdefault(folder, {})[name] = h
        check("OpenFace assets = weights.sha256's weights/ hashes at the pinned Hugging Face revision",
              {a["dest"].split("/")[-1]: a["sha256"] for a in of} == wsha["weights"]
              and all(a["url"] == HF + a["dest"].split("/")[-1] and a["platform"] == "any" for a in of))
        check("MediaPipe asset is the pinned float16 v1 face_landmarker.task",
              mp and mp[0]["sha256"] == MEDIAPIPE_SHA and mp[0]["size"] == 3758596
              and mp[0]["dest"] == "models/mediapipe/face_landmarker.task")
        # verify_install.py checks the laptop's weights_mp/ copy against weights.sha256, so the
        # downloaded MediaPipe model and that line must agree (and the line is no OpenFace asset)
        check("weights.sha256's weights_mp/face_landmarker.task line = the MediaPipe asset's SHA-256",
              mp and wsha["weights_mp"] == {"face_landmarker.task": mp[0]["sha256"]})
        f0 = ff[0] if ff else {}
        # gyan.dev deletes a versioned package once the next ffmpeg ships (7.1.1 is already 404);
        # gyan's GitHub release of the same build (same SHA-256) stays, so laptops can still fetch it
        check("ffmpeg asset: versioned gyan essentials build at its persistent GitHub release "
              f"(not gyan.dev/packages, not a 'latest' alias), windows only ({f0.get('url')})",
              re.fullmatch(r"https://github\.com/GyanD/codexffmpeg/releases/download/([0-9]+(?:\.[0-9]+)*)/"
                           r"ffmpeg-\1-essentials_build\.zip", str(f0.get("url", "")))
              and f0.get("platform") == "windows" and f0.get("dest") == "ffmpeg/" + f0.get("url", "").rsplit("/", 1)[-1])
        check("ffmpeg asset extracts bin/ffmpeg.exe and bin/ffprobe.exe",
              f0.get("extract") == ["bin/ffmpeg.exe", "bin/ffprobe.exe"])
        check(f"zip < 20 MB ({zpath.stat().st_size / 1e6 if zpath.is_file() else 0:.1f} MB with the brow clip)",
              zpath.is_file() and zpath.stat().st_size < 20 * 1024 * 1024)
        app_text = (rb / "app.py").read_text(encoding="utf-8")
        epoch = re.search(r'^PIPELINE_EPOCH\s*=\s*"([^"]+)"', app_text, re.M).group(1)
        check("manifest fields: format 1, EASE, envs, python 3.11, uv_min 0.13.4, fixture/reference, "
              "fixture_brow/reference_brow, notes, epoch",
              man.get("format") == 1 and man.get("app") == "EASE"
              and man.get("envs") == {"main": "requirements-main.lock", "face": "requirements-face.lock",
                                      "voice": "requirements-outcomes.lock"}
              and man.get("python") == "3.11" and man.get("uv_min") == "0.13.4"
              and man.get("fixture") == "golden/fixture.mp4"
              and man.get("reference") == "golden/reference_fixture.json"
              and man.get("fixture_brow") == "golden/fixture_brow.mp4"
              and man.get("reference_brow") == "golden/reference_fixture_brow.json"
              and man.get("release_notes") == "RELEASE_NOTES.md" and "RELEASE_NOTES.md" in files
              and man.get("pipeline_epoch") == epoch and man.get("declared_changes") == [])
        head = _git(rb, "rev-parse", "--short=7", "HEAD").stdout.strip()
        check("manifest commit is the clone's HEAD", str(man.get("commit", "")).startswith(head))
        fp = hashlib.sha256(json.dumps(man, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=True).encode()).hexdigest()[:8].upper()
        check("prints zip path, size, manifest fingerprint and the first-install PowerShell block",
              str(zpath) in r.stdout and fp in r.stdout and make_release.FIRST_INSTALL_PS in r.stdout
              and "python -m ease_manager install --package" in r.stdout)
        ps = make_release.FIRST_INSTALL_PS
        lines = ps.splitlines()
        check("first-install block: one '& { ... }' script block that stops at the first error, "
              "Windows PowerShell 5.1 syntax (ASCII, no '&&' / '||' / '??', balanced brackets)",
              lines[0] == "& {" and lines[-1] == "}" and lines[1] == "$ErrorActionPreference = 'Stop'"
              and ps.isascii() and not any(op in ps for op in ("&&", "||", "??"))
              and all(ps.count(a) == ps.count(b) for a, b in ("{}", "()", "[]")) and ps.count('"') % 2 == 0)
        from fnmatch import fnmatch
        pattern = re.search(r"Downloads\\(ease-[^\"]+)\"", ps)
        pattern = pattern.group(1) if pattern else ""
        check("first-install block: picks release zips only (ease-2026.10.28.1.zip, '… (1).zip'), "
              "never the interim ease-affect-migration-*.zip",
              pattern == "ease-20*.zip" and fnmatch("ease-2026.10.28.1.zip", pattern)
              and fnmatch("ease-2026.10.28.1 (1).zip", pattern)
              and not fnmatch("ease-affect-migration-2026-10-27.zip", pattern))
        check("first-install block: unzips into a new folder each run with .NET ZipFile (no Expand-Archive "
              "into a reused folder), enables TLS 1.2 for the uv installer, uv trusts the Windows "
              "certificate store",
              "Expand-Archive" not in ps and "[IO.Compression.ZipFile]::ExtractToDirectory($z, $d)" in ps
              and "('ease-install-' + (Get-Date -Format yyyyMMddHHmmss))" in ps
              and "SecurityProtocol -bor 3072; irm https://astral.sh/uv/install.ps1 | iex" in ps
              and "$env:UV_SYSTEM_CERTS = '1'" in ps
              and ps.index("UV_SYSTEM_CERTS") < ps.index("uv.exe\" run"))
        from ease_manager import feed
        tls = "[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072"
        download = (f"try {{ Invoke-WebRequest '{feed.LATEST_ZIP_URL}' -UseBasicParsing -OutFile $z }} "
                    "catch { ")
        check("first-install block: downloads the stable GitHub URL (feed.LATEST_ZIP_URL = .../releases/latest/"
              "download/ease-latest.zip) with Invoke-WebRequest -UseBasicParsing inside try/catch, TLS 1.2 "
              "enabled as the first step (right after the stop-at-first-error line), at most 15 lines",
              feed.LATEST_ZIP_URL == "https://github.com/onbiggerthingsB/ease/releases/latest/download/ease-latest.zip"
              and make_release.LATEST_ZIP_URL == feed.LATEST_ZIP_URL and feed.LATEST_ZIP_URL in ps
              and lines[2] == tls and download in ps and ps.index(tls) < ps.index("Invoke-WebRequest")
              and len(lines) <= 15) or print(ps)
        check("first-install block: the download goes into the new %TEMP%\\ease-install-<timestamp>\\download "
              "folder as ease-latest.zip (never into Downloads) and is unpacked into a separate app folder",
              "$t = Join-Path $env:TEMP ('ease-install-" in ps
              and "$z = Join-Path (New-Item -ItemType Directory \"$t\\download\").FullName 'ease-latest.zip'" in ps
              and "$d = \"$t\\app\"" in ps and ps.index("$t\\download") < ps.index("Invoke-WebRequest")) or print(ps)
        catch = ps[ps.index(download) + len(download):].split("\n", 1)[0]
        check("first-install block: if the download fails, it says so and falls back to the newest ease-20*.zip "
              "in Downloads (by date); with neither, it stops with a plain message naming the GitHub page",
              "Write-Host 'Could not download EASE from GitHub" in catch
              and "Get-ChildItem \"$env:USERPROFILE\\Downloads\\ease-20*.zip\"" in catch
              and "Sort-Object LastWriteTime | Select-Object -Last 1" in catch and "$_.FullName" in catch
              and f"if (-not $z) {{ throw 'No EASE zip found. Download the newest ease-<version>.zip from "
                  f"{feed.RELEASES_PAGE} into Downloads, then paste this block again.' }}" in ps
              and ps.index("if (-not $z)") < ps.index("ExtractToDirectory")) or print(ps)
        check("first-install block: install --package gets the zip's full path ($z, from GitHub or Downloads)",
              "--directory $d -- python -m ease_manager install --package $z\n}" in ps) or print(ps)
        check("a test build creates no release tag", _tags(rb) == [])
        if pkg is not None:
            dest = tmp / "unpacked"
            try:
                extract_package(pkg, dest)
                check("extract_package restores golden/fixture.mp4, golden/fixture_brow.mp4 + weights.sha256 "
                      "byte-identically",
                      (dest / "golden/fixture.mp4").read_bytes() == (HERE / "golden/fixture.mp4").read_bytes()
                      and (dest / "golden/fixture_brow.mp4").read_bytes()
                      == (HERE / "golden/fixture_brow.mp4").read_bytes()
                      and not (dest / "golden/fixture_brow.mp4.b64").exists()
                      and (dest / "weights.sha256").read_bytes() == (HERE / "weights.sha256").read_bytes()
                      and not (dest / "golden/fixture.mp4.b64").exists())
                check("unpacked app.py is the clone's app.py", (dest / "app.py").read_bytes()
                      == (rb / "app.py").read_bytes())
            except PackageError as e:
                check(f"extract_package ({e})", False)
        r = _run(rb, env_base, "--out", str(out_a), "--allow-dirty-for-test")
        z2 = [z for z in _zips(out_a) if z != zpath]
        check(f"second test build into the same folder gets N+1 ({[z.name for z in z2]})",
              r.returncode == 0 and len(z2) == 1 and z2[0].name == f"ease-{TODAY}.{n + 1}.zip")
        for i in (1, 2):
            _git(rb, "tag", f"release-{TODAY}.{i}")
        out_b = tmp / "out_b"
        r = _run(rb, env_base, "--out", str(out_b), "--allow-dirty-for-test")
        check("tags release-<today>.1 and .2 exist → next build is <today>.3",
              r.returncode == 0 and [z.name for z in _zips(out_b)] == [f"ease-{TODAY}.3.zip"])

        # ── 3. a stray media file tracked by git aborts the build, naming it ───────────────────
        rs = _clone(tmp, "repo_stray")
        (rs / "notes.wav").write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
        _git(rs, "add", "--", "notes.wav")
        out_s = tmp / "out_s"
        r = _run(rs, env_base, "--out", str(out_s), "--allow-dirty-for-test")
        check("tracked notes.wav → build aborts (exit 1)", r.returncode == 1)
        check("…naming notes.wav", "notes.wav" in (r.stdout + r.stderr))
        check("…and writes no zip", _zips(out_s) == [] and not list(out_s.glob("*.part")))

        # ── 3a. the moving-brow clip and its reference are REQUIRED ────────────────────────────
        for rel in ("golden/fixture_brow.mp4", "golden/reference_fixture_brow.json"):
            rm_ = _clone(tmp, "repo_no_" + Path(rel).stem)
            _git(rm_, "rm", "-q", "--cached", "--", rel)
            out_m = tmp / ("out_no_" + Path(rel).stem)
            r = _run(rm_, env_base, "--out", str(out_m), "--allow-dirty-for-test")
            check(f"{rel} not tracked → build refused, naming it, no zip",
                  r.returncode == 1 and rel in (r.stdout + r.stderr) and _zips(out_m) == []) \
                or print(r.stdout[-600:] + r.stderr[-600:])

        # ── 3b. weights.sha256 must agree with the pinned MediaPipe download ───────────────────
        rw = _clone(tmp, "repo_weights")
        wfile = rw / "weights.sha256"
        wtext = wfile.read_text(encoding="utf-8")
        check("(setup) weights.sha256 lists the MediaPipe model under weights_mp/",
              f"{MEDIAPIPE_SHA}  weights_mp/face_landmarker.task" in wtext)
        wfile.write_text(wtext.replace(MEDIAPIPE_SHA, "0" * 64), encoding="utf-8")
        out_w = tmp / "out_w"
        r = _run(rw, env_base, "--out", str(out_w), "--allow-dirty-for-test")
        check("weights_mp/ line with another hash than the pinned MediaPipe model → build aborts, "
              "naming face_landmarker.task, no zip",
              r.returncode == 1 and "face_landmarker.task" in (r.stdout + r.stderr)
              and _zips(out_w) == []) or print(r.stdout[-800:] + r.stderr[-800:])
        wfile.write_text(wtext + f"{'1' * 64}  models/extra.pth\n", encoding="utf-8")
        r = _run(rw, env_base, "--out", str(out_w), "--allow-dirty-for-test")
        check("a weights.sha256 line outside weights/ and weights_mp/ → build aborts, no zip",
              r.returncode == 1 and "models/extra.pth" in (r.stdout + r.stderr) and _zips(out_w) == [])

        # ── 4. declared measurement changes (release_changes.json) ─────────────────────────────
        rd = _clone(tmp, "repo_declared")
        ref_keys = sorted(json.loads((rd / "golden/reference_fixture.json").read_text())["values"])
        decl = [{"key": ref_keys[0], "reason": "test: deliberate change"}]
        (rd / "release_changes.json").write_text(json.dumps(decl), encoding="utf-8")
        out_d = tmp / "out_d"
        r = _run(rd, env_base, "--out", str(out_d), "--allow-dirty-for-test")
        dz = _zips(out_d)
        got = read_package(dz[0], test_pub).manifest.get("declared_changes") if dz else None
        check("declared change in release_changes.json is signed into the manifest",
              r.returncode == 0 and got == decl)
        (rd / "release_changes.json").write_text(json.dumps([{"key": "voice.not_a_marker", "reason": "x"}]),
                                                 encoding="utf-8")
        r = _run(rd, env_base, "--out", str(tmp / "out_d2"), "--allow-dirty-for-test")
        check("unknown declared key → refused, naming it",
              r.returncode == 1 and "voice.not_a_marker" in (r.stdout + r.stderr) and not _zips(tmp / "out_d2"))
        (rd / "release_changes.json").write_text(json.dumps(decl), encoding="utf-8")
        _git(rd, "tag", f"release-{TODAY}.7")                  # a previous release with the same epoch
        r = _run(rd, env_base, "--out", str(tmp / "out_d3"), "--allow-dirty-for-test")
        check("declared change with PIPELINE_EPOCH unchanged since the last release → refused (stale)",
              r.returncode == 1 and "PIPELINE_EPOCH" in (r.stdout + r.stderr) and not _zips(tmp / "out_d3"))
        app_d = rd / "app.py"
        app_d.write_text(re.sub(r'^PIPELINE_EPOCH\s*=\s*"[^"]+"', 'PIPELINE_EPOCH = "2099-01"',
                                app_d.read_text(encoding="utf-8"), count=1, flags=re.M), encoding="utf-8")
        r = _run(rd, env_base, "--out", str(tmp / "out_d4"), "--allow-dirty-for-test")
        dz = _zips(tmp / "out_d4")
        man4 = read_package(dz[0], test_pub).manifest if dz else {}
        check("…accepted once PIPELINE_EPOCH is bumped (manifest carries the new epoch, version .8)",
              r.returncode == 0 and man4.get("pipeline_epoch") == "2099-01"
              and man4.get("declared_changes") == decl and dz[0].name == f"ease-{TODAY}.8.zip")

        # ── 5. a real build (no --allow-dirty-for-test) ────────────────────────────────────────
        rr = _clone(tmp, "repo_real")
        (rr / "README.md").write_text((rr / "README.md").read_text(encoding="utf-8") + "\n<!-- edit -->\n",
                                      encoding="utf-8")
        out_r = tmp / "out_r"
        r = _run(rr, env_base, "--out", str(out_r))
        check("real build refuses a tree with uncommitted changes (exit 1, says so)",
              r.returncode == 1 and "uncommitted" in (r.stdout + r.stderr).lower())
        check("…no zip and no tag", _zips(out_r) == [] and _tags(rr) == [])
        _git(rr, "checkout", "--", "README.md")
        (rr / "ease_manager" / "release_pubkey.txt").write_text(
            format_public_key(ed25519.public_key(hashlib.sha256(b"someone else").digest())), encoding="utf-8")
        _commit_all(rr, "clean tree, foreign public key")
        r = _run(rr, env_base, "--out", str(out_r))
        check("real build refuses a committed release_pubkey.txt that does not match the key",
              r.returncode == 1 and "release_pubkey.txt" in (r.stdout + r.stderr) and _zips(out_r) == [])
        (rr / "ease_manager" / "release_pubkey.txt").write_text(format_public_key(test_pub), encoding="utf-8")
        main_py = rr / "ease_manager" / "__main__.py"
        main_py.unlink(missing_ok=True)
        _commit_all(rr, "clean tree, matching public key, no laptop CLI")
        r = _run(rr, env_base, "--out", str(out_r))
        check("real build refuses a package without the laptop CLI (ease_manager/__main__.py)",
              r.returncode == 1 and "ease_manager/__main__.py" in (r.stdout + r.stderr) and _zips(out_r) == [])
        main_py.write_text("# stand-in for the laptop CLI (Task 5)\n", encoding="utf-8")
        _commit_all(rr, "clean tree, matching public key, CLI present")
        r = _run(rr, env_base, "--out", str(out_r), skip_tests=True)
        both = r.stdout + r.stderr
        check("real build ignores EASE_RELEASE_SKIP_TESTS: refused at the test stage (.venv missing)",
              r.returncode == 1 and ".venv" in both and "smoke" in both.lower())
        check("…no zip and no tag", _zips(out_r) == [] and _tags(rr) == [])

        # the checks really gate a real release: stand-ins for the smoke suite (committed) and for
        # .venv/bin/python running golden_check.py (untracked, git-ignored), steered by env vars
        (rr / "run_smoke_test.sh").write_text(
            '#!/usr/bin/env bash\n# test stand-in for the smoke suite\necho "stand-in smoke suite ran"\n'
            'exit "${EASE_TEST_SMOKE_RC:-0}"\n', encoding="utf-8")
        _commit_all(rr, "stand-in smoke suite")
        venv_py = rr / ".venv" / "bin" / "python"
        venv_py.parent.mkdir(parents=True, exist_ok=True)
        venv_py.write_text(
            '#!/bin/sh\n# test stand-in for .venv/bin/python golden_check.py\necho "stand-in golden check ran"\n'
            'if [ -n "$EASE_TEST_GOLDEN_TOUCH" ]; then echo "<!-- touched -->" >> README.md; fi\n'
            'exit "${EASE_TEST_GOLDEN_RC:-0}"\n', encoding="utf-8")
        os.chmod(venv_py, 0o755)
        check("(setup) the .venv stand-in is git-ignored: the clone is clean",
              _git(rr, "status", "--porcelain").stdout.strip() == "")
        for label, extra, says in (
                ("a failing smoke suite", {"EASE_TEST_SMOKE_RC": "1"}, "smoke suite failed"),
                ("a failing golden check", {"EASE_TEST_GOLDEN_RC": "1"}, "golden check failed"),
                ("a check that changes a tracked file", {"EASE_TEST_GOLDEN_TOUCH": "1"},
                 "changed while the checks ran")):
            r = _run(rr, env_base, "--out", str(out_r), skip_tests=False, extra=extra)
            both = r.stdout + r.stderr
            check(f"real build with {label} → refused (exit 1, says so), no zip, no tag",
                  r.returncode == 1 and says in both and "stand-in smoke suite ran" in both
                  and _zips(out_r) == [] and not list(out_r.glob(".*.part")) and _tags(rr) == []) \
                or print(both)
            _git(rr, "checkout", "--", "README.md")
        (rr / "new_module.py").write_text("X = 1  # imported by app.py, never git-added\n", encoding="utf-8")
        (rr / ".claude").mkdir(exist_ok=True)                  # never packaged: does not block a release
        (rr / ".claude" / "settings.local.json").write_text("{}\n", encoding="utf-8")
        (rr / "figures").mkdir(exist_ok=True)                  # make_figures.py's default output
        (rr / "figures" / "slopegraph.png").write_bytes(b"\x89PNG stand-in")
        (rr / "figures" / "SUMMARY.txt").write_text("participant-level readout\n", encoding="utf-8")
        r = _run(rr, env_base, "--out", str(out_r), skip_tests=False)
        both = r.stdout + r.stderr
        check("real build refuses an untracked, not-ignored file (the checks would see it, the package "
              "would not), naming it, before the checks run; never-packaged .claude/ is not named",
              r.returncode == 1 and "new_module.py" in both and "settings.local.json" not in both
              and "stand-in smoke suite ran" not in both and _zips(out_r) == [] and _tags(rr) == []) \
            or print(both)
        check("…make_figures.py's figures/ (participant-level figures) is git-ignored and never packaged, not "
              "named; the message offers 'commit' only for code the app needs",
              "figures/" not in both and "slopegraph" not in both
              and _git(rr, "check-ignore", "-q", "figures/slopegraph.png").returncode == 0
              and make_release.is_excluded("figures/slopegraph.png") and "only code the app needs" in both
              and "Commit them (git add)" not in both) or print(both)
        (rr / "new_module.py").unlink()
        r = _run(rr, env_base, "--out", str(out_r), skip_tests=False)
        both = r.stdout + r.stderr
        zr = _zips(out_r)
        check(f"real build with passing checks → exit 0, one zip ease-{TODAY}.1.zip",
              r.returncode == 0 and [z.name for z in zr] == [f"ease-{TODAY}.1.zip"]) or print(both)
        check("…after running the smoke suite and the golden check",
              "stand-in smoke suite ran" in both and "stand-in golden check ran" in both)
        head_r = _git(rr, "rev-parse", "HEAD").stdout.strip()
        check(f"…and tags release-{TODAY}.1 at HEAD",
              _tags(rr) == [f"release-{TODAY}.1"]
              and _git(rr, "rev-list", "-n", "1", f"release-{TODAY}.1").stdout.strip() == head_r)
        try:
            man_r = read_package(zr[0], test_pub).manifest if zr else {}
        except PackageError:
            man_r = {}
        check("…the zip passes read_package with the release key; manifest commit = HEAD, not -dirty",
              man_r.get("version") == f"{TODAY}.1" and man_r.get("commit") == head_r[:7])
        check("…without --publish: says it is not published and prints the GitHub steps (push main, push "
              "this one tag, gh release create with the zip and ease-latest.zip), and how laptops get it",
              "Not published (no --publish)" in both and "git push origin main" in both
              and f"git push origin release-{TODAY}.1" in both and "--tags" not in both
              and f"gh release create release-{TODAY}.1 " in both and "ease-latest.zip\" --title 'EASE " in both
              and "--notes-file RELEASE_NOTES.md --verify-tag" in both
              and "releases/latest/download/ease-latest.zip" in both and "Update EASE" in both) or print(both)

        # ── 5a. --publish (git push / gh recorded by the driver, never run) ────────────────────
        # rr is a clean clone with passing stand-in checks; make it look like Kerun's checkout: on
        # main, origin = the GitHub repository (its push URL a folder that does not exist, in case
        # anything ever did push)
        _git(rr, "checkout", "-q", "-B", "main")
        _git(rr, "remote", "remove", "origin")
        out_p = tmp / "out_p"
        r, calls = _publish(rr, env_base, tmp, "--publish", "--out", str(out_p))
        both = r.stdout + r.stderr
        check("--publish without an origin remote → refused before building (exit 1, says to add origin), "
              "no zip, no new tag, nothing run",
              r.returncode == 1 and "git remote add origin https://github.com/onbiggerthingsB/ease.git" in both
              and "stand-in smoke suite ran" not in both and _zips(out_p) == [] and calls == []
              and _tags(rr) == [f"release-{TODAY}.1"]) or print(both)
        _git(rr, "remote", "add", "origin", "https://github.com/someone-else/ease.git")
        _git(rr, "config", "remote.origin.pushurl", str(tmp / "never-pushed-here.git"))
        r, calls = _publish(rr, env_base, tmp, "--publish", "--out", str(out_p))
        both = r.stdout + r.stderr
        check("--publish with origin naming another repository → refused before building, nothing run",
              r.returncode == 1 and "onbiggerthingsB/ease" in both and _zips(out_p) == [] and calls == []
              and _tags(rr) == [f"release-{TODAY}.1"]) or print(both)
        _git(rr, "remote", "set-url", "origin", "https://github.com/onbiggerthingsB/ease.git")
        _git(rr, "checkout", "-q", "-B", "work")
        r, calls = _publish(rr, env_base, tmp, "--publish", "--out", str(out_p))
        both = r.stdout + r.stderr
        check("--publish from a branch other than main → refused before building, nothing run",
              r.returncode == 1 and "main" in both and "work" in both and _zips(out_p) == [] and calls == []
              and _tags(rr) == [f"release-{TODAY}.1"]) or print(both)
        _git(rr, "checkout", "-q", "main")
        r = _run(rr, env_base, "--publish", "--allow-dirty-for-test", "--out", str(out_p))
        check("--publish with --allow-dirty-for-test → usage error (exit 2): a test build is never published",
              r.returncode == 2 and "--publish" in r.stderr and _zips(out_p) == []) or print(r.stderr)

        r, calls = _publish(rr, env_base, tmp, "--publish", "--out", str(out_p))
        both = r.stdout + r.stderr
        v2 = f"{TODAY}.2"
        zp = out_p / f"ease-{v2}.zip"
        check(f"--publish → builds and tags {v2} first (checks run), exit 0",
              r.returncode == 0 and [z.name for z in _zips(out_p)] == [zp.name]
              and _tags(rr) == [f"release-{TODAY}.1", f"release-{v2}"]
              and "stand-in smoke suite ran" in both) or print(both)
        args = [c["args"] for c in calls]
        gh = args[2] if len(args) == 3 else []
        check("--publish runs exactly: git push origin main, git push origin release-<v> (never --tags), "
              "gh release create release-<v> <zip> <tmp>/ease-latest.zip --title 'EASE <v>' --notes-file "
              "RELEASE_NOTES.md --verify-tag --latest",
              len(args) == 3 and args[0] == ["git", "push", "origin", "main"]
              and args[1] == ["git", "push", "origin", f"release-{v2}"]
              and gh[:4] == ["gh", "release", "create", f"release-{v2}"]
              and Path(gh[4]).resolve() == zp.resolve() and Path(gh[5]).name == "ease-latest.zip"
              and Path(gh[5]).parent != out_p and gh[6:] == ["--title", f"EASE {v2}", "--notes-file",
                                                              "RELEASE_NOTES.md", "--verify-tag", "--latest"]
              and not any("--tags" in a for c in args for a in c)) or print(json.dumps(args, indent=1))
        ups = calls[2].get("uploads", []) if len(calls) == 3 else []
        zp_sha = hashlib.sha256(zp.read_bytes()).hexdigest() if zp.is_file() else None
        check("…uploads exactly two files, ease-<v>.zip and ease-latest.zip, byte-identical to the built zip, "
              "plain files (no symlink), neither the signing key nor holding a file named like it",
              [u["name"] for u in ups] == [zp.name, "ease-latest.zip"]
              and all(u["is_file"] and not u["symlink"] and u["sha256"] == zp_sha for u in ups)
              and all(Path(u["path"]).resolve() != key.resolve() and key.name not in u["path"]
                      and not any(Path(n).name == key.name for n in u["members"]) for u in ups)
              and key.name not in json.dumps(args)) or print(json.dumps(ups, indent=1)[:2000])
        check("…the staging copy of ease-latest.zip is removed afterwards; the printed URL is the release's",
              len(gh) > 5 and not Path(gh[5]).exists() and not Path(gh[5]).parent.exists()
              and f"Published EASE {v2}: https://github.com/onbiggerthingsB/ease/releases/tag/release-{v2}" in both
              and "Next: publishing it on GitHub" in both and "Not published" not in both) or print(both)
        r, calls = _publish(rr, env_base, tmp, "--publish", "--out", str(out_p), fail_on="gh")
        both = r.stdout + r.stderr
        v3 = f"{TODAY}.3"
        check("--publish whose gh step fails → exit 1, 'built and tagged, but NOT published', with the steps "
              "to finish by hand; the zip and tag stay, the staging copy is removed",
              r.returncode == 1 and "Release built and tagged, but NOT published" in both
              and f"gh release create release-{v3} " in both and (out_p / f"ease-{v3}.zip").is_file()
              and f"release-{v3}" in _tags(rr) and len(calls) == 3
              and not Path(calls[-1]["args"][5]).parent.exists()) or print(both)

        # _check_uploads: the last guard before anything public (the key file is only stat'ed)
        def refused(uploads) -> bool:
            try:
                make_release._check_uploads(uploads, key)
            except make_release.ReleaseError:
                return True
            return False
        good = out_p / f"ease-{v3}.zip"
        stage = tmp / "stage"
        stage.mkdir()
        latest = stage / "ease-latest.zip"
        shutil.copyfile(good, latest)
        sneaky = stage / "sneaky"
        sneaky.mkdir()
        with zipfile.ZipFile(good) as zin, zipfile.ZipFile(sneaky / "ease-latest.zip", "w") as zout:
            for n in zin.namelist():
                zout.writestr(n, zin.read(n))
            zout.writestr("notes/release_ed25519.key", "not a real key")
        (stage / "linked").mkdir()
        (stage / "linked" / "ease-latest.zip").symlink_to(good)
        other = stage / "other"
        other.mkdir()
        shutil.copyfile(next(z for z in _zips(out_p) if z != good), other / "ease-latest.zip")
        check("_check_uploads accepts the zip + its identical ease-latest.zip copy, and refuses: the key file "
              "itself, a third file, a copy holding a file named like the key, a symlink, a different zip",
              not refused([good, latest]) and refused([good, key]) and refused([key, latest])
              and refused([good, latest, latest]) and refused([good, sneaky / "ease-latest.zip"])
              and refused([good, stage / "linked" / "ease-latest.zip"])
              and refused([good, other / "ease-latest.zip"]))

        # ── 6. a test build is never signed with the release key ───────────────────────────────
        # (laptops pin the release key: a test zip signed with it — uncommitted code, checks
        # skipped — would install like a real release)
        rk = _clone(tmp, "repo_testkey")
        home_k = tmp / "home_k"
        default_key = home_k / ".ease" / "release_ed25519.key"     # "the release key" for this test
        default_key.parent.mkdir(parents=True)
        shutil.copyfile(key, default_key)
        os.chmod(default_key, 0o600)
        downloads = home_k / "Downloads"
        env_default = {k: v for k, v in env_base.items() if k != "EASE_RELEASE_KEY"}
        env_default["HOME"] = str(home_k)
        r = _run(rk, env_default, "--allow-dirty-for-test")
        both = r.stdout + r.stderr
        check("test build without EASE_RELEASE_KEY (would sign with ~/.ease/release_ed25519.key) → refused",
              r.returncode == 1 and "test key" in both.lower()) or print(both)
        check("…no zip in ~/Downloads or dist/", _zips(downloads) == [] and _zips(rk / "dist") == [])
        out_k = tmp / "out_k"
        r = _run(rk, dict(env_default, EASE_RELEASE_KEY=str(default_key)), "--allow-dirty-for-test",
                 "--out", str(out_k))
        both = r.stdout + r.stderr
        check("test build with EASE_RELEASE_KEY naming ~/.ease/release_ed25519.key itself → refused, no zip",
              r.returncode == 1 and "test key" in both.lower() and _zips(out_k) == []) or print(both)
        env_k = dict(env_base, HOME=str(home_k))           # a separate test key; the release key exists too
        r = _run(rk, env_k, "--allow-dirty-for-test")
        both = r.stdout + r.stderr
        check("test build with a test key and no --out → its zip goes to <repo>/dist/, not ~/Downloads",
              r.returncode == 0 and len(_zips(rk / "dist")) == 1 and _zips(downloads) == []) or print(both)
        (rk / "ease_manager" / "release_pubkey.txt").write_text(format_public_key(test_pub), encoding="utf-8")
        _commit_all(rk, "this key's public half is the committed release key")
        r = _run(rk, env_k, "--allow-dirty-for-test", "--out", str(out_k))
        both = r.stdout + r.stderr
        check("test build signed with the key whose public half is the committed release_pubkey.txt → "
              "refused ('test builds must use a test key'), no zip",
              r.returncode == 1 and "test builds must use a test key" in both.lower()
              and _zips(out_k) == []) or print(both)

    print("── make_release.py: signed text-only release builder ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and p
    print(f"\n{sum(p for _, p in checks)}/{len(checks)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
