"""Verified downloads of models and ffmpeg (Python 3.11 standard library only).

Every file is downloaded to <dest>.part, checked against the size and SHA-256 pinned in the signed
manifest, and only then moved into place, so fetch never puts unverified bytes at <dest>. It does
not guarantee <dest> is absent on failure: if a file with a different hash is already there (an
older asset) and the new download fails, the old file stays. When it succeeds it REPLACES that
file in place — so callers that keep two versions side by side must not let a changed asset hash
share one <dest> path between them (the rollback version would silently use the new file). A
.part left by an interrupted download is resumed (HTTP Range) when the server allows it, and a
.part that is already complete and correct is moved into place without downloading again; the
final hash check makes both safe. Only network failures are retried: a folder this account cannot
write to fails at once with a plain message.

fetch_unpinned is the one download whose hash is not known in advance — the newest release zip
from GitHub, which "Update EASE" then checks against the release key pinned on the laptop (the
signature replaces the hash pin). It is capped in size, never resumed, and leaves no .part.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import http.client
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .layout import replace_path

CHUNK = 1 << 20
RETRIES = 3                                   # after the first attempt
RETRY_DELAYS = (3, 10, 30)                    # seconds before retry 1, 2, 3
TIMEOUT = 60                                  # seconds without data before giving up on a socket
USER_AGENT = "EASE-manager/1 (research install)"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_WIN_FILE_IN_USE = (32, 33)                   # ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION: transient


class FetchError(Exception):
    """A download or extraction failed. str(e) is plain language; `details` is for the log."""

    def __init__(self, message: str, details: str = ""):
        super().__init__(message)
        self.message = message
        self.details = details


class _Retry(Exception):
    """A transient failure worth another attempt (network drop, server busy, short read)."""


def _urlopen(req: urllib.request.Request, timeout: float):
    return urllib.request.urlopen(req, timeout=timeout)


_sleep = time.sleep


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def file_matches(path: Path, sha256: str, size: int | None) -> bool:
    try:
        st = os.stat(path)
    except OSError:
        return False
    if size is not None and st.st_size != size:
        return False
    return sha256_file(path) == sha256.strip().lower()


def _remove(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)


def _save_error(e: OSError, label: str, folder: Path, url: str) -> FetchError:
    """A failure of the LOCAL file (create / write / move), which retrying the network won't fix."""
    if e.errno == errno.ENOSPC:
        return FetchError(f"The disk is full, so EASE could not download {label}.", details=f"{url}: {e!r}")
    if e.errno == errno.ENAMETOOLONG:
        why = "the folder path is too long"
    elif isinstance(e, PermissionError) or e.errno in (errno.EACCES, errno.EPERM, errno.EROFS):
        why = "this account may not have permission to change files there"
    else:
        why = "the file could not be written"
    return FetchError(f"EASE could not save {label} in {folder} ({why}).", details=f"{url}: {e!r}")


def fetch(url: str, dest: Path, sha256: str, size: int | None,
          progress: Callable[[int, int | None], None] | None = None) -> Path:
    """Download `url` to `dest` and verify it. Skipped (no network) when `dest` already matches.
    Only https:// (and file://, for tests) URLs are accepted. Network failures are retried
    RETRIES times; a size or SHA-256 mismatch deletes the download and raises FetchError (plain
    message). `progress(done_bytes, total_bytes_or_None)` is called as data arrives."""
    dest = Path(dest)
    want = (sha256 or "").strip().lower()
    label = dest.name
    if not _SHA256.fullmatch(want):
        raise FetchError(f"The update package has no valid checksum for {label}.", details=repr(sha256))
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in ("https", "file"):
        raise FetchError(f"EASE will only download {label} over a secure (https) connection.", details=url)
    if dest.is_file() and file_matches(dest, want, size):
        return dest

    part = dest.with_name(dest.name + ".part")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if part.is_file() and file_matches(part, want, size):    # crashed between fsync and replace
            replace_path(part, dest)
            return dest
    except OSError as e:
        raise _save_error(e, label, dest.parent, url) from e
    allow_resume = True
    last = ""
    for attempt in range(RETRIES + 1):
        if attempt:
            _sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS)) - 1])
        try:
            resumed, complete = _download(url, part, size, progress, allow_resume, label)
        except _Retry as e:
            last = str(e)
            continue
        except FetchError:
            _remove(part)
            raise
        got = os.path.getsize(part)
        if size is not None and got < size and not complete:
            last = f"{got} of {size} bytes received"
            continue                                 # keep the .part: the next attempt resumes it
        if (size is not None and got != size) or sha256_file(part) != want:
            _remove(part)
            if resumed:                              # maybe the old .part was bad: one clean try
                allow_resume = False
                last = "resumed download did not match its checksum"
                continue
            raise FetchError(
                f"The downloaded {label} is not the expected file, so EASE did not use it. "
                "Please try again later; if it keeps happening, tell Kerun.",
                details=f"{url}: got {got} bytes, expected {size}; sha256 mismatch")
        try:
            replace_path(part, dest)
        except OSError as e:
            raise _save_error(e, label, dest.parent, url) from e
        return dest
    raise FetchError(f"EASE could not download {label}. Check the internet connection and try "
                     "again; whatever was already downloaded is kept.", details=f"{url}: {last}")


def fetch_unpinned(url: str, dest: Path, max_bytes: int, *, retries: int = RETRIES,
                   timeout: float = TIMEOUT) -> Path:
    """Download `url` to `dest` when no checksum is known in advance: the newest EASE release zip
    on GitHub. Its Ed25519 signature, checked by the caller before the file is used or kept,
    replaces the SHA-256 pin of fetch(), so the caller must delete `dest` if that check fails.
    Only https:// (and file://, for tests) URLs; the system's proxy settings are used as urllib
    uses them by default. More than `max_bytes` (announced or received) is refused at once. The
    bytes go to <dest>.part, moved onto `dest` only once the transfer is complete (replacing an
    older file there); a .part is never resumed (nothing could check the joined file before the
    signature) and never left behind. Network failures are retried `retries` times (fetch()'s
    policy by default); `timeout` is the seconds without data before a socket is given up."""
    dest = Path(dest)
    label = dest.name
    scheme = urllib.parse.urlsplit(url).scheme.lower()
    if scheme not in ("https", "file"):
        raise FetchError(f"EASE will only download {label} over a secure (https) connection.", details=url)
    part = dest.with_name(dest.name + ".part")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise _save_error(e, label, dest.parent, url) from e
    last = ""
    try:
        for attempt in range(retries + 1):
            if attempt:
                _sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS)) - 1])
            try:
                _download(url, part, max_bytes, None, False, label, timeout=timeout)
            except _Retry as e:
                last = str(e)
                continue
            try:
                replace_path(part, dest)
            except OSError as e:
                raise _save_error(e, label, dest.parent, url) from e
            return dest
    finally:
        with contextlib.suppress(OSError):              # an unchecked partial file is never kept
            _remove(part)
    raise FetchError(f"EASE could not download {label}. Check the internet connection and try again.",
                     details=f"{url}: {last}")


def _download(url: str, part: Path, size: int | None, progress, allow_resume: bool,
              label: str, *, timeout: float = TIMEOUT) -> tuple[bool, bool]:
    """One attempt. Returns (resumed, complete): resumed = it appended to an existing .part;
    complete = the server declared a length and sent all of it (so a short file is a mismatch,
    not a dropped connection)."""
    offset = 0
    if allow_resume and size is not None and part.is_file():
        offset = os.path.getsize(part)
        if not 0 < offset < size:
            offset = 0
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = _urlopen(req, timeout)
    except urllib.error.HTTPError as e:
        if e.code in (408, 425, 429) or e.code >= 500 or (e.code == 416 and offset):
            if e.code == 416:
                _remove(part)
            raise _Retry(f"HTTP {e.code}") from e
        raise FetchError(f"The download server refused {label} (error {e.code}). Please tell Kerun.",
                         details=f"{url}: HTTP {e.code}") from e
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        raise _Retry(f"{type(e).__name__}: {e}") from e

    with resp:
        hdrs = getattr(resp, "headers", None)
        status = getattr(resp, "status", None)
        mode = "wb"
        if offset:
            content_range = (hdrs.get("Content-Range", "") if hdrs is not None else "").strip().lower()
            if status == 206 and content_range.startswith(f"bytes {offset}-"):
                mode = "ab"
            else:
                offset = 0                         # the server sent the whole file: start over
        length = hdrs.get("Content-Length") if hdrs is not None else None
        body_expected = int(length) if length and str(length).strip().isdigit() else None
        if size is not None and body_expected is not None and offset + body_expected > size:
            raise FetchError(f"The downloaded {label} is larger than expected, so EASE did not use it. "
                             "Please tell Kerun.",
                             details=f"{url}: the server announced {offset + body_expected} bytes, "
                                     f"more than {size}")
        done, body = offset, 0
        if progress:
            progress(done, size)
        # Only errors reading the response (the network) are worth another attempt; an OSError
        # from the local .part (open / write / flush / close: no permission, path too long,
        # disk full) is a FetchError at once.
        try:
            with open(part, mode) as f:
                while True:
                    try:
                        chunk = resp.read(CHUNK)
                    except (OSError, http.client.HTTPException) as e:
                        raise _Retry(f"{type(e).__name__}: {e}") from e
                    if not chunk:
                        break
                    f.write(chunk)
                    body += len(chunk)
                    done += len(chunk)
                    if size is not None and done > size:
                        raise FetchError(f"The downloaded {label} is larger than expected, so EASE "
                                         "did not use it. Please tell Kerun.",
                                         details=f"{url}: more than {size} bytes")
                    if progress:
                        progress(done, size)
                f.flush()
                os.fsync(f.fileno())
        except OSError as e:
            if getattr(e, "winerror", None) in _WIN_FILE_IN_USE:  # antivirus / indexer holds it
                raise _Retry(f"{type(e).__name__}: {e}") from e
            raise _save_error(e, label, part.parent, url) from e
    if body_expected is not None and body < body_expected:
        raise _Retry(f"connection closed after {body} of {body_expected} bytes")
    return mode == "ab", body_expected is not None and body == body_expected


def extract_members(zip_path: Path, members: list[str], dest_dir: Path) -> list[Path]:
    """Copy the listed members out of a (hash-verified) zip into `dest_dir`, flattened to their
    base names. A member may sit under one top-level folder of the zip (ffmpeg builds do:
    'ffmpeg-<ver>-essentials_build/bin/ffmpeg.exe' matches 'bin/ffmpeg.exe'). Each file is
    written to <name>.part and moved into place. Raises FetchError (plain message)."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    zname = Path(zip_path).name
    out: list[Path] = []
    try:
        zf = zipfile.ZipFile(zip_path)
    except (OSError, zipfile.BadZipFile) as e:
        raise FetchError(f"EASE could not open {zname}.", details=repr(e)) from e
    with zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        seen = set()
        for member in members:
            want = member.replace("\\", "/").strip("/")
            base = want.rsplit("/", 1)[-1]
            if not want or base in ("", ".", "..") or base in seen:
                raise FetchError(f"The update package lists a bad file inside {zname}.", details=member)
            seen.add(base)
            hits = [n for n in names if n == want or n.endswith("/" + want)]
            if len(hits) != 1:
                raise FetchError(f"{base} was not found in {zname}. Please tell Kerun.",
                                 details=f"{member}: {len(hits)} matches")
            target = dest_dir / base
            tmp = target.with_name(target.name + ".part")
            try:
                with zf.open(hits[0]) as src, open(tmp, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
                replace_path(tmp, target)
            except (OSError, zipfile.BadZipFile, EOFError) as e:
                _remove(tmp)
                raise FetchError(f"EASE could not unpack {base} from {zname}.", details=repr(e)) from e
            out.append(target)
    return out
