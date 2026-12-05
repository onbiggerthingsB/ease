"""Where EASE releases are published (Python 3.11 standard library only).

The public GitHub repository's Releases page is the main delivery channel. Every release carries
two identical, signed assets, ease-<version>.zip and a copy named ease-latest.zip, so the stable
URL LATEST_ZIP_URL (GitHub's /releases/latest/download/<asset> redirect) always serves the newest
release. Nothing downloaded from it is trusted for being there: "Update EASE" checks the zip's
Ed25519 signature against the key pinned on the laptop before it keeps it, exactly as for a zip
saved from an email (which still works as a fallback).

    EASE_UPDATE_URL=<url>   use this https:// (or file://, for tests) URL instead of LATEST_ZIP_URL
    EASE_OFFLINE=1          "Update EASE" does not look online at all (as `update --offline`)

make_release.py (the first-install PowerShell block, --publish) and messages.py read these too,
so the repository's address is written down only here.
"""

from __future__ import annotations

import os

RELEASES_PAGE = "https://github.com/onbiggerthingsB/ease/releases"
RELEASES_PAGE_SHOWN = RELEASES_PAGE.removeprefix("https://")   # how messages name it
LATEST_ZIP_NAME = "ease-latest.zip"
LATEST_ZIP_URL = RELEASES_PAGE + "/latest/download/" + LATEST_ZIP_NAME
URL_ENV = "EASE_UPDATE_URL"
OFFLINE_ENV = "EASE_OFFLINE"
# A package is at most 20 MB (manifest.MAX_ZIP_BYTES, checked again before anything is read);
# a download that keeps going past this is cut off and deleted instead of filling the disk.
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
# The online look must not keep someone waiting when the hospital network blocks GitHub: one retry
# and 20 s without data per attempt (worst case ~45 s, then Downloads is searched as before),
# instead of the model downloads' 3 retries and 60 s (up to ~5 minutes).
ONLINE_RETRIES = 1
ONLINE_TIMEOUT_S = 20


def latest_zip_url() -> str:
    """The URL "Update EASE" downloads the newest release from."""
    return (os.environ.get(URL_ENV) or "").strip() or LATEST_ZIP_URL


def offline_requested() -> bool:
    """EASE_OFFLINE=1: never look online (a laptop without internet, or a test)."""
    return (os.environ.get(OFFLINE_ENV) or "").strip() == "1"
