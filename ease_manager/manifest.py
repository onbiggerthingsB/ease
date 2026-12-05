"""Signed, text-only EASE release packages (manifest format 1).

A package is a zip holding ``manifest.json`` (canonical JSON listing every file's SHA-256),
``manifest.sig`` (base64 Ed25519 signature over the exact ``manifest.json`` bytes) and the listed
files. Binary files travel as ``<path>.b64`` text and are decoded by ``extract_package``.

    pkg = read_package(zip_path, release_key)     # or None on first install: trust on first use
    extract_package(pkg, versions_dir / pkg.version)

Every refusal raises ``PackageError`` whose text is one plain-language sentence for whoever is
installing; the technical cause, if any, is chained on the exception for the log.
"""

import base64
import binascii
import datetime
import hashlib
import json
import re
import shutil
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import ed25519

__all__ = [
    "Package", "PackageError", "canonical_bytes", "extract_package", "format_public_key",
    "parse_public_key", "read_package", "sign_manifest", "version_key",
]

FORMAT = 1
APP = "EASE"
MANIFEST_NAME = "manifest.json"
SIGNATURE_NAME = "manifest.sig"
PUBKEY_PATH = "ease_manager/release_pubkey.txt"
MAX_ZIP_BYTES = 20 * 1024 * 1024
MAX_MEMBER_BYTES = 5 * 1024 * 1024
MAX_TOTAL_BYTES = 200 * 1024 * 1024        # all members unpacked (bounds a zip bomb)

_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(10)), *(f"lpt{i}" for i in range(10))}
_WINDOWS_BAD_CHARS = set('<>:"|?*\\')
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_VERSION_RE = re.compile(r"([0-9]{4})\.([0-9]{2})\.([0-9]{2})\.([1-9][0-9]{0,3})")
_SSH_ED25519_PREFIX = b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20"


class PackageError(Exception):
    """The package was refused; ``str(error)`` is a plain-language sentence."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


@dataclass
class Package:
    manifest: dict
    version: str
    version_key: tuple[int, ...]
    trust: str                 # "pinned" (checked against the laptop's key) | "first-use"
    zip_path: Path


# ── canonical manifest + signing (release side) ────────────────────────────────────────────────

def canonical_bytes(manifest: dict) -> bytes:
    """The exact bytes that are signed and shipped as manifest.json."""
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def sign_manifest(manifest: dict, seed: bytes) -> tuple[bytes, bytes]:
    """(manifest.json bytes, manifest.sig bytes = base64 of the Ed25519 signature + newline)."""
    data = canonical_bytes(manifest)
    return data, base64.b64encode(ed25519.sign(seed, data)) + b"\n"


def format_public_key(public_key: bytes) -> str:
    """Suggested release_pubkey.txt content: the 32-byte key as 64 hex characters."""
    if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != 32:
        raise ValueError("an Ed25519 public key is exactly 32 bytes")
    return bytes(public_key).hex() + "\n"


def parse_public_key(text: str) -> bytes:
    """32-byte key from release_pubkey.txt text. Lines starting with '#' are comments; the key may
    be 64 hex characters, standard/url-safe base64 of the 32 bytes, or an OpenSSH 'ssh-ed25519'
    public key. Exactly one distinct key must be present."""
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", "replace")
    body = "\n".join(ln for ln in str(text).splitlines() if not ln.lstrip().startswith("#"))
    keys: set[bytes] = set()
    for tok in re.findall(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])", body):
        keys.add(bytes.fromhex(tok))
    for tok in re.findall(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{43}=?(?![A-Za-z0-9+/=_-])", body):
        raw = _b64_any(tok)
        if raw is not None and len(raw) == 32:
            keys.add(raw)
    for tok in re.findall(r"AAAAC3NzaC1lZDI1NTE5AAAAI[A-Za-z0-9+/]{43}=?", body):
        raw = _b64_any(tok)
        if raw is not None and len(raw) == 51 and raw.startswith(_SSH_ED25519_PREFIX):
            keys.add(raw[-32:])
    if len(keys) != 1:
        raise PackageError("The EASE release key file is damaged (it should hold exactly one key).")
    return keys.pop()


def _b64_any(token: str) -> bytes | None:
    padded = token + "=" * (-len(token) % 4)
    try:
        if "-" in token or "_" in token:
            return base64.urlsafe_b64decode(padded)
        return base64.b64decode(padded, validate=True)
    except (binascii.Error, ValueError):
        return None


# ── versions ───────────────────────────────────────────────────────────────────────────────────

def version_key(version: str) -> tuple[int, ...]:
    """'2026.10.28.1' → (2026, 10, 28, 1). Anything else (incl. impossible dates) → PackageError."""
    m = _VERSION_RE.fullmatch(version) if isinstance(version, str) else None
    if m is not None:
        key = tuple(int(g) for g in m.groups())
        try:
            datetime.date(key[0], key[1], key[2])
            return key
        except ValueError:
            pass
    shown = _show(version) if isinstance(version, str) else type(version).__name__
    raise PackageError(f"'{shown}' is not a valid EASE version (expected YYYY.MM.DD.N, "
                       f"for example 2026.10.28.1).")


# ── reading + checking a package ───────────────────────────────────────────────────────────────

def read_package(zip_path: Path, public_key: bytes | None) -> Package:
    """Open and fully check a package without unpacking it. ``public_key`` is the laptop's pinned
    release key; ``None`` (first install only) uses the key inside the zip (trust on first use)."""
    zip_path = Path(zip_path)
    label = zip_path.name or "the package"
    try:
        if not zip_path.is_file():
            raise PackageError(f"The file {label} could not be found.")
        size = zip_path.stat().st_size
        if size > MAX_ZIP_BYTES:
            raise PackageError(f"{label} is too large to be an EASE package "
                               f"({size / 1048576:.1f} MB; the limit is 20 MB).")
        try:
            zf = zipfile.ZipFile(zip_path)
        except (zipfile.BadZipFile, OSError, EOFError, ValueError) as e:
            raise PackageError(f"{label} is not an EASE package, or it is damaged "
                               f"(it could not be opened as a zip file).") from e
        with zf:
            return _read(zf, zip_path, label, public_key)
    except PackageError:
        raise
    except Exception as e:                       # noqa: BLE001 — never leak a raw traceback upward
        raise PackageError(f"{label} could not be read as an EASE package (it may be damaged).") from e


def _read(zf: zipfile.ZipFile, zip_path: Path, label: str, public_key: bytes | None) -> Package:
    # 1. structure only (nothing decompressed yet): names, sizes, duplicates
    members: dict[str, zipfile.ZipInfo] = {}
    folded: set[str] = set()
    total = 0
    for info in zf.infolist():
        raw_name = getattr(info, "orig_filename", info.filename)
        if raw_name != info.filename:            # zipfile rewrote it (NUL byte / Windows separator)
            raise PackageError(f"{label} contains a file with an unsafe name ({_show(raw_name)}), "
                               f"so it was not used.")
        name = info.filename
        if info.flag_bits & 0x1:
            raise PackageError(f"{label} contains a password-protected file, so it was not used.")
        if name.endswith("/"):                   # folder entry: allowed if safe and empty
            _check_name(name[:-1], label)
            if info.file_size:
                raise PackageError(f"{label} is damaged (a folder entry holds data), so it was not used.")
            continue
        _check_name(name, label)
        key = _fold(name)
        if key in folded:
            raise PackageError(f"{label} contains the file {_show(name)} more than once, "
                               f"so it was not used.")
        folded.add(key)
        if info.file_size > MAX_MEMBER_BYTES:
            raise PackageError(f"{label} contains a file that is too large ({_show(name)}, over 5 MB), "
                               f"so it was not used.")
        total += info.file_size
        if total > MAX_TOTAL_BYTES:
            raise PackageError(f"{label} is too large to unpack, so it was not used.")
        members[name] = info

    # 2. signature over the exact manifest.json bytes
    if MANIFEST_NAME not in members:
        raise PackageError(f"{label} is not an EASE package (it has no signed list of files).")
    if SIGNATURE_NAME not in members:
        raise PackageError(f"{label} is not signed, so it was not used.")
    manifest_bytes = _read_member(zf, members[MANIFEST_NAME], label)
    sig_text = _read_member(zf, members[SIGNATURE_NAME], label)
    if public_key is None:
        if PUBKEY_PATH not in members:
            raise PackageError(f"{label} does not contain the EASE release key, so it was not used.")
        key_bytes = parse_public_key(_read_member(zf, members[PUBKEY_PATH], label).decode("utf-8", "replace"))
        trust = "first-use"
    else:
        if not isinstance(public_key, (bytes, bytearray)) or len(public_key) != 32:
            raise PackageError("The EASE release key saved on this laptop is damaged.")
        key_bytes = bytes(public_key)
        trust = "pinned"
    try:
        signature = base64.b64decode(b"".join(sig_text.split()), validate=True)
    except (binascii.Error, ValueError):
        signature = b""
    if len(signature) != 64 or not ed25519.verify(key_bytes, manifest_bytes, signature):
        raise PackageError(f"{label} was not made with the EASE release key, or it was changed after "
                           f"it was made, so it was not used.")

    # 3. manifest content (signed, but still checked: it decides what is written where)
    manifest = _parse_manifest(manifest_bytes, label)
    files: dict[str, str] = manifest["files"]

    # 4. the zip holds exactly the listed files
    present = set(members) - {MANIFEST_NAME, SIGNATURE_NAME}
    unlisted = sorted(present - set(files))
    if unlisted:
        raise PackageError(f"{label} contains a file that is not on its signed list "
                           f"({_show(unlisted[0])}), so it was not used.")
    missing = sorted(set(files) - present)
    if missing:
        raise PackageError(f"{label} is incomplete ({_show(missing[0])} is missing), so it was not used.")

    # 5. every file matches its signed SHA-256
    for name in sorted(files):
        if hashlib.sha256(_read_member(zf, members[name], label)).hexdigest() != files[name]:
            raise PackageError(f"{label} was changed after it was made ({_show(name)} does not match "
                               f"its signature), so it was not used.")

    version = manifest["version"]
    return Package(manifest=manifest, version=version, version_key=version_key(version),
                   trust=trust, zip_path=zip_path)


def _parse_manifest(data: bytes, label: str) -> dict:
    def bad(detail: str) -> PackageError:
        return PackageError(f"{label} is not a valid EASE package ({detail}), so it was not used.")

    try:
        manifest = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise bad("its list of files cannot be read") from e
    if not isinstance(manifest, dict):
        raise bad("its list of files cannot be read")
    if type(manifest.get("format")) is not int or manifest["format"] != FORMAT:
        raise bad("it was made for a different version of the EASE updater")
    if manifest.get("app") != APP:
        raise bad("it is not an EASE package")
    version_key(manifest.get("version"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise bad("its list of files is empty")
    payloads = manifest.setdefault("payloads", {})
    if not isinstance(payloads, dict):
        raise bad("its list of restored files cannot be read")

    all_paths: set[str] = set()
    for name, digest in files.items():
        _check_name(name, label)
        if name in (MANIFEST_NAME, SIGNATURE_NAME):
            raise bad(f"it lists {name} as a program file")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise bad(f"the checksum for {_show(name)} is malformed")
        all_paths.add(_fold(name))
    sources: set[str] = set()
    for target, source in payloads.items():
        _check_name(target, label)
        if not isinstance(source, str) or source not in files or not source.endswith(".b64"):
            raise bad(f"the restored file {_show(target)} has no matching .b64 file")
        if source in sources:
            raise bad(f"{_show(source)} is used for more than one restored file")
        sources.add(source)
        if _fold(target) in all_paths:
            raise bad(f"the restored file {_show(target)} would overwrite another file")
        all_paths.add(_fold(target))
    for path in all_paths:                                   # "a" and "a/b" cannot both be files
        parts = path.split("/")
        for i in range(1, len(parts)):
            if "/".join(parts[:i]) in all_paths:
                raise bad(f"{_show(path)} is inside a path that is also a file")
    return manifest


def _check_name(name: str, label: str) -> None:
    """Relative POSIX path that stays inside the destination and is valid on Windows."""
    def unsafe() -> PackageError:
        shown = _show(name) if isinstance(name, str) else "?"
        return PackageError(f"{label} contains a file with an unsafe name ({shown}), so it was not used.")

    if not isinstance(name, str) or not name or len(name) > 240:
        raise unsafe()
    if "\\" in name or name.startswith("/") or ":" in name:          # backslash, absolute, drive / stream
        raise unsafe()
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise unsafe()
    for part in name.split("/"):
        if part in ("", ".", ".."):
            raise unsafe()
        if part[-1] in " ." or any(c in _WINDOWS_BAD_CHARS for c in part):
            raise unsafe()
        if part.split(".")[0].strip().lower() in _RESERVED:            # CON, NUL, COM1, …
            raise unsafe()


def _read_member(zf: zipfile.ZipFile, info: zipfile.ZipInfo, label: str) -> bytes:
    with zf.open(info) as f:
        data = f.read(MAX_MEMBER_BYTES + 1)
    if len(data) > MAX_MEMBER_BYTES:
        raise PackageError(f"{label} contains a file that is too large ({_show(info.filename)}, "
                           f"over 5 MB), so it was not used.")
    return data


def _fold(name: str) -> str:
    """Comparison key for names that would collide on Windows / macOS file systems."""
    return unicodedata.normalize("NFC", name).casefold()


def _show(text: str) -> str:
    """A name safe to print in a one-line message."""
    clean = "".join("?" if (ord(c) < 32 or ord(c) == 127) else c for c in text)
    return clean if len(clean) <= 120 else clean[:117] + "..."


# ── unpacking ──────────────────────────────────────────────────────────────────────────────────

def extract_package(pkg: Package, dest: Path) -> None:
    """Write every listed file into the new folder ``dest``, then decode each payload
    (``<path>.b64`` → ``<path>``) and delete the .b64. Files are re-checked against the signed
    hashes while writing (the zip may have changed since ``read_package``). Refuses a ``dest`` that
    exists and is not an empty folder; on failure nothing is left behind."""
    dest = Path(dest)
    label = Path(pkg.zip_path).name or "the package"
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise PackageError(f"EASE could not unpack {label}: the destination is not a folder.")
    created = not dest.exists()
    if not created and any(dest.iterdir()):
        raise PackageError(f"EASE could not unpack {label}: the destination folder is not empty.")

    files: dict[str, str] = pkg.manifest["files"]
    payloads: dict[str, str] = pkg.manifest.get("payloads") or {}
    try:
        dest.mkdir(parents=True, exist_ok=True)
        root = dest.resolve()
        with zipfile.ZipFile(pkg.zip_path) as zf:
            for name in sorted(files):
                _check_name(name, label)
                try:
                    info = zf.getinfo(name)
                except KeyError:
                    info = None
                data = _read_member(zf, info, label) if info is not None else None
                if data is None or hashlib.sha256(data).hexdigest() != files[name]:
                    raise PackageError(f"{label} changed while it was being installed "
                                       f"({_show(name)}), so it was not used.")
                _write_new(root, name, data)
        for target, source in sorted(payloads.items()):
            _check_name(target, label)
            src = _inside(root, source)
            try:
                data = base64.b64decode(b"".join(src.read_bytes().split()), validate=True)
            except (binascii.Error, ValueError) as e:
                raise PackageError(f"{label} is damaged ({_show(source)} is not valid base64 text), "
                                   f"so it was not used.") from e
            _write_new(root, target, data)
            src.unlink()
    except BaseException as e:
        _discard(dest, created)
        if isinstance(e, PackageError) or not isinstance(e, Exception):
            raise
        reason = getattr(e, "strerror", None) or "the folder could not be written"
        raise PackageError(f"EASE could not unpack {label} ({reason}).") from e


def _inside(root: Path, name: str) -> Path:
    path = root.joinpath(*name.split("/"))
    parent = path.parent.resolve()
    if parent != root and root not in parent.parents:
        raise PackageError(f"EASE could not unpack the package safely ({_show(name)}).")
    return path


def _write_new(root: Path, name: str, data: bytes) -> None:
    _inside(root, name)                                      # before creating any folder
    path = root.joinpath(*name.split("/"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path = _inside(root, name)
    with open(path, "xb") as f:                              # never overwrite / follow a link
        f.write(data)


def _discard(dest: Path, created: bool) -> None:
    """Remove what extract_package wrote (the whole folder if it created it)."""
    try:
        if created:
            shutil.rmtree(dest, ignore_errors=True)
        elif dest.is_dir():
            for child in dest.iterdir():
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
    except OSError:
        pass
