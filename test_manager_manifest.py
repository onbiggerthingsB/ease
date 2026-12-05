"""Release signing + text-only package format (ease_manager.ed25519 / ease_manager.manifest).

  • Ed25519 matches RFC 8032 §7.1 TEST 1-3 (sign, verify, public key from seed); a flipped
    message or signature bit fails; bad input (short key, wrong types) returns False, never raises.
  • canonical_bytes is sorted, compact, ASCII-escaped JSON; sign_manifest signs those exact bytes.
  • A signed zip (manifest + files + one base64 payload) reads back ("pinned" with the release key,
    "first-use" with the key embedded in the zip) and extracts with the payload restored
    byte-identical and its .b64 removed; extraction refuses a non-empty destination.
  • Refused with PackageError (plain message): tampered file, tampered manifest, wrong key,
    path escapes (../, C:/, absolute, backslash), unlisted / missing / duplicate members,
    oversized zip or member, a non-zip file, and malformed versions.

Stdlib only (no models, no network) — run with any Python 3.11:
    .venv-outcomes/bin/python test_manager_manifest.py     (exit 0 = PASS, 1 = FAIL)
"""

import base64
import hashlib
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ease_manager import ed25519                                   # noqa: E402
from ease_manager.manifest import (                                # noqa: E402
    Package, PackageError, canonical_bytes, extract_package, read_package, sign_manifest,
    version_key,
)

# RFC 8032 §7.1 — Ed25519 test vectors TEST 1, TEST 2, TEST 3 (seed, public key, message, signature)
RFC8032 = [
    ("TEST 1",
     "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
     "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
     "",
     "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
    ("TEST 2",
     "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
     "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
     "72",
     "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
    ("TEST 3",
     "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
     "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
     "af82",
     "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
]

# release key used to sign the test packages (deterministic so failures are reproducible)
SEED = hashlib.sha256(b"EASE test release key - not a real key").digest()
PUB = ed25519.public_key(SEED)
OTHER_SEED = hashlib.sha256(b"someone else's key").digest()
OTHER_PUB = ed25519.public_key(OTHER_SEED)

VERSION = "2026.10.28.1"
APP_PY = b"print('EASE app')\n"
README = "# EASE\n\nRésultats — plain text with non-ASCII.\n".encode("utf-8")
FIXTURE = bytes(range(256)) * 37 + b"\x00\xff\x10binary tail"     # binary payload (non-UTF-8)
FIXTURE_B64 = base64.b64encode(FIXTURE) + b"\n"


def _flip(data: bytes, byte_index: int, bit: int = 0) -> bytes:
    b = bytearray(data)
    b[byte_index] ^= 1 << bit
    return bytes(b)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _base_members(pub: bytes = PUB) -> dict:
    return {
        "app.py": APP_PY,
        "README.md": README,
        "golden/fixture.mp4.b64": FIXTURE_B64,
        "ease_manager/release_pubkey.txt": (pub.hex() + "\n").encode("ascii"),
    }


def _manifest(files: dict, version: str = VERSION) -> dict:
    return {
        "format": 1, "app": "EASE", "version": version, "commit": "abc1234",
        "pipeline_epoch": "2026-10", "declared_changes": [],
        "files": {name: _sha(data) for name, data in files.items()},
        "payloads": {"golden/fixture.mp4": "golden/fixture.mp4.b64"},
        "envs": {"main": "requirements-main.lock", "face": "requirements-face.lock",
                 "voice": "requirements-outcomes.lock"},
        "assets": [], "python": "3.11", "uv_min": "0.13.4",
        "fixture": "golden/fixture.mp4", "reference": "golden/reference_fixture.json",
        "release_notes": "RELEASE_NOTES.md",
    }


def _write_zip(path: Path, entries: list) -> Path:
    """entries: [(member name, bytes)] written in order (duplicates allowed)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                    # zipfile warns on duplicate names
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, data in entries:
                zf.writestr(name, data)
    return path


def _package(path: Path, *, members: dict | None = None, listed: dict | None = None,
             extra: list | None = None, seed: bytes = SEED, manifest_bytes: bytes | None = None,
             mutate_manifest=None) -> Path:
    """Build a signed package. `listed` = files whose hashes go into the manifest (default:
    `members`); `extra` = additional raw (name, bytes) members written after them."""
    members = _base_members() if members is None else members
    listed = members if listed is None else listed
    man = _manifest(listed)
    if mutate_manifest:
        mutate_manifest(man)
    man_bytes, sig = sign_manifest(man, seed)
    if manifest_bytes is not None:                         # tamper after signing
        man_bytes = manifest_bytes(man_bytes)
    entries = [("manifest.json", man_bytes), ("manifest.sig", sig)]
    entries += list(members.items()) + list(extra or [])
    return _write_zip(path, entries)


def _raises_package_error(fn) -> tuple[bool, str]:
    """(True, message) when fn raises PackageError with a non-empty plain message."""
    try:
        fn()
    except PackageError as e:
        msg = str(e)
        return bool(msg) and "Traceback" not in msg, msg
    except Exception as e:                                 # wrong exception type = FAIL
        return False, f"{type(e).__name__}: {e}"
    return False, "no error raised"


def main() -> int:
    checks: list[tuple[str, bool]] = []

    # ── Ed25519 (RFC 8032 §7.1) ──
    for name, seed_hex, pk_hex, msg_hex, sig_hex in RFC8032:
        seed, pk, msg, sig = (bytes.fromhex(x) for x in (seed_hex, pk_hex, msg_hex, sig_hex))
        checks.append((f"ed25519 {name}: public key from seed", ed25519.public_key(seed) == pk))
        checks.append((f"ed25519 {name}: sign(seed, msg) == RFC signature", ed25519.sign(seed, msg) == sig))
        checks.append((f"ed25519 {name}: verify(pk, msg, sig) is True", ed25519.verify(pk, msg, sig) is True))
        if msg:
            checks.append((f"ed25519 {name}: one flipped message bit → False",
                           ed25519.verify(pk, _flip(msg, 0), sig) is False))
        else:
            checks.append((f"ed25519 {name}: one extra message byte → False",
                           ed25519.verify(pk, b"\x00", sig) is False))
        checks.append((f"ed25519 {name}: one flipped bit in R → False",
                       ed25519.verify(pk, msg, _flip(sig, 5, 3)) is False))
        checks.append((f"ed25519 {name}: one flipped bit in S → False",
                       ed25519.verify(pk, msg, _flip(sig, 40, 1)) is False))
        checks.append((f"ed25519 {name}: one flipped public-key bit → False",
                       ed25519.verify(_flip(pk, 7, 2), msg, sig) is False))

    pk1, sig1 = bytes.fromhex(RFC8032[0][2]), bytes.fromhex(RFC8032[0][4])
    bad_inputs = [
        ("short public key", (b"short", b"", sig1)),
        ("short signature", (pk1, b"", sig1[:63])),
        ("long signature", (pk1, b"", sig1 + b"\x00")),
        ("None public key", (None, b"", sig1)),
        ("str signature", (pk1, b"", sig1.hex())),
        ("str message", (pk1, "text", sig1)),
        ("S >= group order", (pk1, b"", sig1[:32] + b"\xff" * 32)),
        ("all-zero key + signature", (b"\x00" * 32, b"", b"\x00" * 64)),
    ]
    for label, args in bad_inputs:
        try:
            out = ed25519.verify(*args)
            checks.append((f"ed25519 verify({label}) → False, no exception", out is False))
        except Exception as e:                             # noqa: BLE001
            checks.append((f"ed25519 verify({label}) → False, no exception (raised {type(e).__name__})", False))

    seed_r, pub_r = ed25519.generate_keypair()
    sig_r = ed25519.sign(seed_r, b"release manifest")
    checks.append(("generate_keypair → 32-byte seed + 32-byte public key",
                   isinstance(seed_r, bytes) and isinstance(pub_r, bytes)
                   and len(seed_r) == 32 and len(pub_r) == 32))
    checks.append(("generate_keypair: public key matches seed; sign → 64 bytes; verify True",
                   ed25519.public_key(seed_r) == pub_r and len(sig_r) == 64
                   and ed25519.verify(pub_r, b"release manifest", sig_r) is True))
    checks.append(("generate_keypair: two calls give different keys",
                   ed25519.generate_keypair()[0] != seed_r))

    # ── canonical JSON + manifest signing ──
    checks.append(("canonical_bytes({'b':1,'a':'é'}) == b'{\"a\":\"\\u00e9\",\"b\":1}'",
                   canonical_bytes({"b": 1, "a": "é"}) == b'{"a":"\\u00e9","b":1}'))
    man = _manifest(_base_members())
    man_bytes, sig_bytes = sign_manifest(man, SEED)
    checks.append(("sign_manifest: manifest.json bytes == canonical_bytes(manifest)",
                   man_bytes == canonical_bytes(man)))
    checks.append(("sign_manifest: manifest.sig = base64(64-byte signature) + newline",
                   sig_bytes.endswith(b"\n") and sig_bytes.count(b"\n") == 1
                   and len(base64.b64decode(sig_bytes.strip(), validate=True)) == 64))
    checks.append(("sign_manifest: signature verifies over the exact manifest.json bytes",
                   ed25519.verify(PUB, man_bytes, base64.b64decode(sig_bytes.strip()))))

    # ── version_key ──
    checks.append(("version_key('2026.10.28.1') == (2026, 10, 28, 1)",
                   version_key("2026.10.28.1") == (2026, 10, 28, 1)))
    checks.append(("version_key orders 2026.10.29.1 > 2026.10.28.12 > 2026.10.28.2",
                   version_key("2026.10.29.1") > version_key("2026.10.28.12") > version_key("2026.10.28.2")))
    for bad in ("2026.10.28", "2026.10.28.1.5", "v2026.10.28.1", "2026.10.28.x", "2026.13.01.1",
                "2026.02.30.1", "2026.10.28.0", "2026.10.28.-1", " 2026.10.28.1", "2026.1.28.1",
                "２０２６.10.28.1", "", None, 20261028):
        ok, msg = _raises_package_error(lambda b=bad: version_key(b))
        checks.append((f"version_key({bad!r}) → PackageError", ok))

    with tempfile.TemporaryDirectory(prefix="ease manifest José ") as td:
        tmp = Path(td)

        # ── good package: read (pinned + first-use) and extract ──
        good = _package(tmp / "ease-2026.10.28.1 (1).zip")
        try:
            pkg = read_package(good, PUB)
            read_ok = True
        except Exception as e:                             # noqa: BLE001
            print(f"  (read_package raised {type(e).__name__}: {e})")
            pkg, read_ok = None, False
        checks.append(("read_package(good zip, release key) succeeds", read_ok))
        if pkg is not None:
            checks.append(("Package: version, version_key, trust 'pinned', zip_path, manifest",
                           isinstance(pkg, Package) and pkg.version == VERSION
                           and pkg.version_key == (2026, 10, 28, 1) and pkg.trust == "pinned"
                           and Path(pkg.zip_path) == good
                           and pkg.manifest["files"] == man["files"]))
        try:
            pkg_fu = read_package(good, None)
            checks.append(("read_package(good zip, None) uses the embedded key → trust 'first-use'",
                           pkg_fu.trust == "first-use" and pkg_fu.version == VERSION))
        except Exception as e:                             # noqa: BLE001
            checks.append((f"read_package(good zip, None) → first-use (raised {type(e).__name__}: {e})", False))

        if pkg is not None:
            dest = tmp / "versions" / VERSION
            try:
                extract_package(pkg, dest)
                ext_ok = True
            except Exception as e:                         # noqa: BLE001
                print(f"  (extract_package raised {type(e).__name__}: {e})")
                ext_ok = False
            checks.append(("extract_package into a new folder succeeds", ext_ok))
            fx = dest / "golden" / "fixture.mp4"
            checks.append(("extract: binary payload restored byte-identical",
                           fx.is_file() and fx.read_bytes() == FIXTURE))
            checks.append(("extract: payload .b64 removed",
                           not (dest / "golden" / "fixture.mp4.b64").exists()))
            checks.append(("extract: listed files written byte-identical",
                           (dest / "app.py").read_bytes() == APP_PY
                           and (dest / "README.md").read_bytes() == README
                           and (dest / "ease_manager" / "release_pubkey.txt").is_file()))
            checks.append(("extract: manifest.json / manifest.sig not written as program files",
                           not (dest / "manifest.sig").exists() and not (dest / "manifest.json").exists()))
            ok, _ = _raises_package_error(lambda: extract_package(pkg, dest))
            checks.append(("extract_package refuses a non-empty destination", ok))
            checks.append(("…and leaves the existing files untouched",
                           (dest / "app.py").read_bytes() == APP_PY and fx.read_bytes() == FIXTURE))
            empty = tmp / "empty-dest"
            empty.mkdir()
            try:
                extract_package(pkg, empty)
                checks.append(("extract_package accepts an existing empty folder",
                               (empty / "golden" / "fixture.mp4").read_bytes() == FIXTURE))
            except Exception as e:                         # noqa: BLE001
                checks.append((f"extract_package accepts an existing empty folder ({type(e).__name__})", False))

        # ── refusals: each must raise PackageError ──
        base = _base_members()
        refusals = []

        tampered_file = dict(base, **{"app.py": APP_PY.replace(b"EASE", b"EVIL")})
        refusals.append(("tampered file byte",
                         _package(tmp / "t-file.zip", members=tampered_file, listed=base), PUB))
        refusals.append(("tampered payload (.b64) byte",
                         _package(tmp / "t-payload.zip",
                                  members=dict(base, **{"golden/fixture.mp4.b64": b"B" + FIXTURE_B64[1:]}),
                                  listed=base), PUB))
        refusals.append(("tampered manifest (signature mismatch)",
                         _package(tmp / "t-man.zip",
                                  manifest_bytes=lambda b: b.replace(VERSION.encode(), b"2026.10.29.1")), PUB))
        refusals.append(("tampered manifest field (commit)",
                         _package(tmp / "t-sig.zip",
                                  manifest_bytes=lambda b: b.replace(b'"commit":"abc1234"', b'"commit":"abc1235"')),
                         PUB))
        evil = dict(base, **{"../evil.py": b"x=1\n"})
        refusals.append(("member '../evil.py' (signed and listed)", _package(tmp / "t-dotdot.zip", members=evil), PUB))
        refusals.append(("member 'golden/../../evil.py'",
                         _package(tmp / "t-dotdot2.zip", members=dict(base, **{"golden/../../evil.py": b"x\n"})), PUB))
        refusals.append(("member 'C:/x.py' (signed and listed)",
                         _package(tmp / "t-drive.zip", members=dict(base, **{"C:/x.py": b"x\n"})), PUB))
        refusals.append(("member '/etc/x.py' (absolute)",
                         _package(tmp / "t-abs.zip", members=dict(base, **{"/etc/x.py": b"x\n"})), PUB))
        refusals.append(("member 'ease_manager\\x.py' (backslash)",
                         _package(tmp / "t-bslash.zip", members=dict(base, **{"ease_manager\\x.py": b"x\n"})), PUB))
        refusals.append(("member not listed in files",
                         _package(tmp / "t-unlisted.zip", extra=[("extra.py", b"x = 1\n")]), PUB))
        refusals.append(("listed file missing from the zip",
                         _package(tmp / "t-missing.zip", members=base,
                                  listed=dict(base, **{"missing.py": b"y = 2\n"})), PUB))
        refusals.append(("duplicate member name",
                         _package(tmp / "t-dup.zip", extra=[("app.py", APP_PY)]), PUB))
        refusals.append(("names differing only in case (collide on Windows)",
                         _package(tmp / "t-case.zip", members=dict(base, **{"App.py": APP_PY})), PUB))
        refusals.append(("wrong public key", good, OTHER_PUB))
        refusals.append(("signed by another key, checked against the release key",
                         _package(tmp / "t-otherkey.zip", seed=OTHER_SEED), PUB))
        refusals.append(("first-use: embedded key does not match the signer",
                         _package(tmp / "t-fu.zip", members=_base_members(OTHER_PUB)), None))
        refusals.append(("payload target collides with a listed file",
                         _package(tmp / "t-paycol.zip",
                                  mutate_manifest=lambda m: m["payloads"].update({"app.py": "golden/fixture.mp4.b64"})),
                         PUB))
        refusals.append(("payload target escapes the folder",
                         _package(tmp / "t-payesc.zip",
                                  mutate_manifest=lambda m: m.update(payloads={"../fixture.mp4": "golden/fixture.mp4.b64"})),
                         PUB))
        refusals.append(("malformed manifest version",
                         _package(tmp / "t-ver.zip", mutate_manifest=lambda m: m.update(version="2026.10.28")), PUB))
        refusals.append(("manifest for another app",
                         _package(tmp / "t-app.zip", mutate_manifest=lambda m: m.update(app="OTHER")), PUB))
        big = dict(base, **{"big.txt": b"0" * (5 * 1024 * 1024 + 1)})
        refusals.append(("member > 5 MB (listed)", _package(tmp / "t-big.zip", members=big), PUB))
        refusals.append(("manifest.sig missing",
                         _write_zip(tmp / "t-nosig.zip",
                                    [("manifest.json", sign_manifest(_manifest(base), SEED)[0])]
                                    + list(base.items())), PUB))
        not_zip = tmp / "ease-2026.10.28.1.zip"
        not_zip.write_bytes(b"this is not a zip file\n" * 10)
        refusals.append(("not a zip file", not_zip, PUB))
        huge = tmp / "huge.zip"
        with open(huge, "wb") as f:
            f.truncate(20 * 1024 * 1024 + 1)                # sparse: no real 20 MB written
        refusals.append(("zip > 20 MB", huge, PUB))
        refusals.append(("zip file does not exist", tmp / "nope.zip", PUB))

        for label, zpath, key in refusals:
            ok, msg = _raises_package_error(lambda z=zpath, k=key: read_package(z, k))
            checks.append((f"read_package refuses: {label}" + ("" if ok else f"  [{msg}]"), ok))

        # tampered payload extraction is also checked at extract time (zip swapped after reading)
        if pkg is not None:
            swapped = tmp / "swap.zip"
            _package(swapped)
            pkg_s = read_package(swapped, PUB)
            _package(swapped, members=tampered_file, listed=base)       # replace bytes on disk
            dest2 = tmp / "versions" / "swapped"
            ok, _ = _raises_package_error(lambda: extract_package(pkg_s, dest2))
            checks.append(("extract_package re-checks hashes (zip swapped after read) → PackageError", ok))
            checks.append(("…and leaves no half-written folder behind", not dest2.exists()))

        # the error text a colleague sees is plain language
        ok, msg = _raises_package_error(lambda: read_package(good, OTHER_PUB))
        checks.append(("error message is one plain sentence (no traceback / repr)",
                       ok and "\n" not in msg and "Error(" not in msg))
        print(f"  (example message: {msg})")

    print("── ease_manager: Ed25519 signing + text-only package format ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and p
    print(f"\n{sum(p for _, p in checks)}/{len(checks)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
