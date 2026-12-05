"""EASE Framework — Affect Detection Webapp.

Gradio webapp that runs FULLY ON-DEVICE (localhost only). Participants record
locally (the laptop's built-in camera app, supervised on Zoom); the researcher uploads those
clips here for analysis. Uploaded clips are purged after analysis — only de-identified results persist.

Workflow:
  1. Upload baseline clips (silent clip → face; description clip → voice acoustics)
  2. Click Analyze baseline
  3. Upload the post-massage clips and click Analyze post
  4. View the Δ report (face + voice pre→post change)

Active channels (exploratory affect markers — face & voice only):
  - Face — OpenFace 3.0 AU occurrence scores (0–1); the marker is the exploratory brow/forehead
    composite tension_au = (AU1+AU4+AU9)/3, which at silent rest mostly reflects AU1
  - Voice acoustics — openSMILE / eGeMAPS (named pitch/prosody features: F0, loudness, HNR, shimmer)

Launch:  python app.py
Then open: http://127.0.0.1:7860

Launcher environment (set by the EASE manager's `start`; all optional — unset, every folder is
the project-local one and the header says "dev"):
  EASE_DATA_DIR        shared results folder → runs/ and exports/ under it (else runs/, _exports/)
  EASE_TEMP_DIR        this profile's temp folder → _gradio_tmp/, _stage_tmp/, _webapp_tmp/ under it
  EASE_VERSION         installed version, shown in the page header; set → no browser tab of its own
  EASE_INSTALL_REPORT  install report → version, pipeline epoch, fingerprint in "About this install"
  EASE_PORT            port (default 7860)
  EASE_STOP_WITH_MANAGER=1  stdin is the manager's pipe: when it ends, exit once no analysis runs
"""

import copy
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path


def _env_path(name: str, environ=None) -> Path | None:
    """An absolute Path from environment variable `name`, or None when it is unset or blank."""
    raw = ((os.environ if environ is None else environ).get(name) or "").strip()
    return Path(raw).expanduser().absolute() if raw else None


# Locations from the EASE manager's launcher (`ease_manager start`): EASE_TEMP_DIR is this
# Windows profile's own temp folder (%LOCALAPPDATA%\EASE\tmp), EASE_DATA_DIR the laptop's
# shared results folder (runs/ + exports/, outside the version folder, so updates and roll-backs
# never move results). Unset — a development checkout, the smoke suite, golden_check.py — every
# folder is the project-local one it always was.
EASE_TEMP_DIR = _env_path("EASE_TEMP_DIR")
EASE_DATA_DIR = _env_path("EASE_DATA_DIR")
_TEMP_BASE = EASE_TEMP_DIR or Path(__file__).parent

# Pin Gradio's temp dir to a known location (project-local, or under EASE_TEMP_DIR) so recorded
# clips never scatter into /var/folders and can be swept. Must be set before gradio is imported.
# Under the launcher it is forced, so a stray GRADIO_TEMP_DIR in a profile can't send raw clips
# outside that profile's temp folder; otherwise an explicit GRADIO_TEMP_DIR still wins.
GRADIO_TMP = _TEMP_BASE / "_gradio_tmp"
if EASE_TEMP_DIR is not None:
    os.environ["GRADIO_TEMP_DIR"] = str(GRADIO_TMP)
else:
    os.environ.setdefault("GRADIO_TEMP_DIR", str(GRADIO_TMP))
# No Gradio telemetry / version-check calls home from a clinical-study machine. Forced (not
# setdefault) so a stray GRADIO_ANALYTICS_ENABLED=True in the shell can't turn it back on.
# gradio checks it as each Blocks is built; set before the import so no gradio code sees "True".
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
# Pin the OS temp dir to a project-local, same-volume staging dir BEFORE importing gradio.
# Gradio < 6.30 staged each multipart upload in a NamedTemporaryFile in the OS temp dir, then
# os.rename()d it into GRADIO_TEMP_DIR; across filesystems the rename silently fell back to a
# copy, leaving the raw clip behind in OS temp. Gradio 6.30 stages the upload directly in the
# GRADIO_TEMP_DIR root instead (an extension-less tmpXXXX file, renamed into a hashed subdir
# when the upload completes; an ABORTED upload leaves it there). The pin is kept: anything
# else this process (or a child that inherits it) puts in OS temp stays project-local, and
# sweep_gradio_temp(at_launch=True) empties this dir and removes those tmpXXXX leftovers.
# Under EASE_TEMP_DIR it moves with the Gradio temp dir (same volume; and the launch sweep then
# only ever empties this profile's own folder, never a shared version folder).
STAGE_TMP = _TEMP_BASE / "_stage_tmp"
STAGE_TMP.mkdir(parents=True, exist_ok=True)
for _tmp_var in ("TMPDIR", "TEMP", "TMP"):
    os.environ[_tmp_var] = str(STAGE_TMP)

import cv2
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
# torch is NOT imported here: only the legacy Py-Feat fallback (_analyze_face_pyfeat) needs it,
# and it imports it lazily — the main venv no longer ships torch (OpenFace runs in .venv-face).

import report_chart  # the honest before → after change chart (scoring v2)
import scoring  # v2 scoring: one directional vote per channel, QC-aware (verdicts + headline)
import ui_shell as UI  # page-shell copy + per-card status line + EASE_PORT override
# MediaPipe brow geometry: only its key lists are used here (cv2/numpy at import, mediapipe is
# never imported in this venv); the analysis itself runs in its own .venv-face subprocess.
from face_geometry import FRAME_RECORD_KEYS as MP_FRAME_KEYS, SUMMARY_KEYS as MP_SUMMARY_KEYS
from face_geometry import failure_summary as _mp_failure


HERE = Path(__file__).parent
TMP_DIR = _TEMP_BASE / "_webapp_tmp"  # extracted WAVs, bridge JSON, face-bridge frame dirs
TMP_DIR.mkdir(parents=True, exist_ok=True)
# The installed version (from the launcher) shown in the page header; "dev" in a checkout.
APP_VERSION = UI.app_version()
INSTALL_REPORT = _env_path("EASE_INSTALL_REPORT")  # → the "About this install" panel
SR = 16000

def _venv_python(venv_dir: Path) -> Path:
    """Path to a venv's interpreter, cross-platform: POSIX puts it at bin/python,
    Windows at Scripts/python.exe. Lets the app find the face/outcomes sub-venvs on
    whatever OS the trial runs on (e.g. an MGH-managed Mac or Windows machine)."""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


# Cross-venv bridge to the openSMILE voice-acoustics module (eGeMAPS). It lives in a
# separate, deliberately incompatible venv, so we shell out via outcomes_bridge.py
# rather than importing. rPPG HR/HRV has been fully removed.
OUTCOMES_PY = _venv_python(HERE / ".venv-outcomes")
OUTCOMES_BRIDGE = HERE / "outcomes_bridge.py"
OUTCOMES_AVAILABLE = OUTCOMES_PY.exists() and OUTCOMES_BRIDGE.exists()

# Face backend: OpenFace 3.0 runs in .venv-face via face_bridge.py (torch 2.12 /
# numpy 1.26). Swap with EASE_FACE_BACKEND ("openface" default, or "pyfeat" for the
# legacy in-process Py-Feat path / agreement check).
FACE_BACKEND = os.environ.get("EASE_FACE_BACKEND", "openface")
FACE_PY = _venv_python(HERE / ".venv-face")
FACE_BRIDGE = HERE / "face_bridge.py"
FACE_AVAILABLE = FACE_PY.exists() and FACE_BRIDGE.exists()
# MediaPipe brow geometry (EXPLORATORY, never tallied) — face_geometry.py, also in .venv-face but
# in its OWN subprocess, run only after the OpenFace bridge has returned its values.
FACE_GEOMETRY = HERE / "face_geometry.py"
FACE_GEOMETRY_TIMEOUT_S = 180

# OASIS image-description task: the READING/voice clip is recorded while the participant
# describes these images aloud. Drop the standardized images (2 positive / 2 negative /
# 2 neutral) into assets/oasis/ — the app loads whatever image files are present, in
# sorted-filename order (control the order via filenames, e.g. 1_pos…6_neu), and shows
# the SAME images in the SAME order at pre and post.
OASIS_DIR = HERE / "assets" / "oasis"
_OASIS_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def load_oasis_images() -> list[str]:
    """Return the OASIS image paths in a fixed, defined order (sorted by filename).
    Returns [] if the folder is missing or empty — the UI shows a 'no images' message
    rather than crashing. (Randomization could later be added here, e.g. a seeded
    shuffle keyed on participant ID — kept fixed for now so pre and post match.)"""
    if not OASIS_DIR.exists():
        return []
    return [str(p) for p in sorted(OASIS_DIR.iterdir())
            if p.is_file() and p.suffix.lower() in _OASIS_EXTS]


# Silent-rest duration (seconds). Confirm against the IRB protocol; spec default = 20.
SILENT_REST_SECONDS = 20


# ─────────────────────── Capture quality (getUserMedia) ───────────────────────
# Passed to gr.Video(webcam_options=…). Gradio merges this dict into the browser's
# getUserMedia({video, audio}) request. Two reasons this is explicit rather than left
# to Gradio's defaults:
#   • VIDEO — when a participant picks a specific camera from the device dropdown,
#     Gradio sends only {deviceId} with no size, so the webcam falls back to its low
#     default (often 640×480). Stating width/height/frameRate keeps every recording at
#     full resolution regardless of how the camera was selected. `ideal` (not `min`) so
#     a camera that can't hit 1080p degrades gracefully instead of failing to open.
#   • AUDIO — the browser's default (`audio: true`) turns ON echo-cancellation, noise-
#     suppression and auto-gain. Those are nonlinear, time-varying DSP that distort the
#     exact eGeMAPS features we measure (loudness, HNR, shimmer, jitter). Disabling them
#     captures the true voice signal; the supervised, quiet recording setting makes the
#     loss of noise-suppression a non-issue. 48 kHz mono is captured, then ffmpeg
#     downsamples to lossless 16-bit PCM at 16 kHz for eGeMAPS (it uses nothing above
#     ~8 kHz); the fixed 16 kHz keeps every pre/post pair on the same footing.
WEBCAM_CONSTRAINTS = {
    "video": {
        "width": {"ideal": 1920},
        "height": {"ideal": 1080},
        "frameRate": {"ideal": 30},
    },
    "audio": {
        "sampleRate": {"ideal": 48000},
        "channelCount": {"ideal": 1},
        "echoCancellation": False,
        "noiseSuppression": False,
        "autoGainControl": False,
    },
}


# ─────────────────────────── "Calm sage" theme ───────────────────────────
EASE_SAGE = gr.themes.Color(
    c50="#E1F5EE", c100="#9FE1CB", c200="#5DCAA5", c300="#38B591", c400="#1D9E75",
    c500="#178A66", c600="#0F6E56", c700="#0C5A48", c800="#085041", c900="#04342C",
    c950="#022018", name="sage",
)
EASE_THEME = gr.themes.Soft(
    primary_hue=EASE_SAGE,
    neutral_hue="stone",
    font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#F1EFE8",
    block_background_fill="#FFFFFF",
    button_primary_text_color="#FFFFFF",
    # contrast (WCAG AA, 4.5:1 for text): white on sage-600 is 6.2:1 (sage-500 was 4.3:1); the
    # field labels on their pale-sage chip take sage-700; the "- or -" and placeholder greys
    # darken from stone-400 (2.5:1) to 5.5:1 on white
    button_primary_background_fill="#0F6E56",
    button_primary_background_fill_hover="#0C5A48",
    button_primary_border_color="#0F6E56",
    button_primary_border_color_hover="#0C5A48",
    block_title_text_color="#0C5A48",
    body_text_color_subdued="#6B6862",
    input_placeholder_color="#6B6862",
    # the participant-ID field's focus edge: sage, 3:1+ against white (Gradio's default is a
    # pale indigo, 1.9:1 and off-palette)
    input_border_color_focus="#0F6E56",
    input_shadow_focus="0 0 0 2px rgba(15, 110, 86, 0.25)",
    # the named properties only (Gradio's default animates `all`); transform for the press below
    button_transition=("background-color 160ms ease, border-color 160ms ease, color 160ms ease, "
                       "transform 160ms cubic-bezier(0.23, 1, 0.32, 1)"),
)
_EASE_CSS = (HERE / "static" / "ease.css").read_text(encoding="utf-8")
# The Calm-sage palette is designed for light mode (warm page + matplotlib facecolor).
# Force light so every participant sees the intended look regardless of their OS theme.
# A <head> script redirects to ?__theme=light before Gradio boots (runs earlier and more
# reliably than the Blocks js= load hook).
_FORCE_LIGHT_HEAD = (
    "<script>(function(){var u=new URL(window.location.href);"
    "if(u.searchParams.get('__theme')!=='light'){u.searchParams.set('__theme','light');"
    "window.location.replace(u.href);}})();</script>"
)


# ─────────────────────────── inference helpers ───────────────────────────


def _face_subscore(face):
    # face_score is computed in the face backend (duchenne - tension_au); fall back to
    # recomputing from the AU-derived terms if an older/partial dict is passed.
    if "face_score" in face:
        return face["face_score"]
    return face.get("duchenne", 0.0) - face.get("tension_au", 0.0)


# ─────────────────── face channel: smile-vs-tension AUs (OpenFace 3.0) ───────────────────
# The face dict is now AU-only (no emotion classifier):
#   duchenne   = (AU06+AU12)/2          tension_au = (AU01+AU04+AU09)/3
#   face_score = duchenne - tension_au  (+ n_frames, duchenne_std)
# Backends: "openface" (default, OpenFace 3.0 via face_bridge.py subprocess) or
# "pyfeat" (legacy in-process Py-Feat, lazy-loaded; for rollback / agreement checks).

FACE_TARGET_FRAMES = 20  # sample ~this many frames for the per-clip mean (speed vs stability)
FACE_BRIDGE_TIMEOUT_S = 300  # a bridge run longer than this is killed → backend error
# Per-run OS temp dir handed to the face bridge (prefix + random suffix, under face_frame_dir(),
# normally TMP_DIR). The bridge writes each sampled frame of the participant's face there as a
# jpg; app.py owns the dir and deletes it after the run, so a bridge KILLED on timeout (it can't
# clean up after itself) leaves no frame behind. sweep_gradio_temp(at_launch=True) catches any a
# crash orphaned.
FACE_RUN_TMP_PREFIX = "face_run_"


def _windows_short_path(path: Path) -> str | None:
    """The Windows 8.3 short form of an existing folder (ASCII where the volume keeps 8.3 names,
    e.g. C:\\Users\\JOSRAM~1\\…), or None when there is none to be had (or not on Windows)."""
    try:
        import ctypes
        from ctypes import wintypes
        get_short = ctypes.windll.kernel32.GetShortPathNameW
        get_short.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        get_short.restype = wintypes.DWORD
        size = get_short(str(path), None, 0)
        if not size:
            return None
        buf = ctypes.create_unicode_buffer(size)
        return buf.value if get_short(str(path), buf, size) else None
    except Exception:  # noqa: BLE001 — not Windows, folder missing, API refused: no short form
        return None


def face_frame_dir(tmp_dir: Path | None = None, app_dir: Path | None = None,
                   windows: bool | None = None, short_path=_windows_short_path) -> Path:
    """The folder the face bridge's per-run temp folders go in: each sampled frame of the
    participant's face is written there as a JPEG and read back by OpenFace (cv2.imwrite /
    cv2.imread).

    Normally TMP_DIR. On Windows, OpenCV's own file I/O takes narrow (ANSI) paths and cannot open
    a folder whose path has letters outside them — and under the EASE manager TMP_DIR sits in the
    profile's own temp folder, whose path holds the Windows user name ("José Ramírez"). Every
    frame would fail. So on Windows the first ASCII-only one of these wins:
      1. TMP_DIR itself;
      2. the 8.3 short form of TMP_DIR (on a volume that keeps 8.3 names): the same private
         folder of this profile, under a name OpenCV can take;
      3. the app folder's _webapp_tmp (under the manager C:\\ProgramData\\EASE\\versions\\<v>\\,
         where these frames went before EASE_TEMP_DIR existed) — every account can read it, so
         only when there is no private choice; each run's folder is deleted when the run ends,
         and the launch sweep clears what a crash left there.
    None of them ASCII → TMP_DIR: the bridge then reports a backend error (never "no face"), and
    verify_install.py fails that install with a plain message."""
    tmp_dir = TMP_DIR if tmp_dir is None else Path(tmp_dir)
    app_dir = HERE if app_dir is None else Path(app_dir)
    windows = (os.name == "nt") if windows is None else windows
    if not windows or str(tmp_dir).isascii():
        return tmp_dir
    short = short_path(tmp_dir)
    if short and short.isascii():
        return Path(short)
    shared = app_dir / "_webapp_tmp"
    if str(shared).isascii():
        return shared
    return tmp_dir


def run_face_bridge(video_path):
    """Shell out to .venv-face: OpenFace 3.0 AU analysis of the clip. Returns the AU face
    dict (face found), None (clip ran fine but NO face was detected), or a sentinel
    {"_backend_error": msg} (the backend was unavailable, timed out, crashed, or emitted an
    error) so the caller can tell a TECHNICAL failure apart from a genuine no-face clip —
    a broken OpenFace env must not be silently logged as 'no face'. Never raises."""
    if not FACE_AVAILABLE:
        return {"_backend_error": "face backend unavailable (.venv-face / OpenFace not installed)"}
    if not video_path:
        return None
    stamp = f"{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}"
    out_json = TMP_DIR / f"face_{stamp}.json"
    run_tmp = face_frame_dir() / f"{FACE_RUN_TMP_PREFIX}{stamp}"  # ASCII-only on Windows
    cmd = [str(FACE_PY), str(FACE_BRIDGE), "--video", str(video_path), "--out", str(out_json)]
    try:
        run_tmp.mkdir(parents=True, exist_ok=True)
        # The bridge's tempfile.TemporaryDirectory (the per-frame jpgs) lands in run_tmp:
        # tempfile reads TMPDIR, TEMP, TMP on every OS.
        env = dict(os.environ, TMPDIR=str(run_tmp), TEMP=str(run_tmp), TMP=str(run_tmp))
        subprocess.run(cmd, check=True, capture_output=True, timeout=FACE_BRIDGE_TIMEOUT_S, env=env)
        face = json.loads(out_json.read_text(encoding="utf-8")).get("face")
        if isinstance(face, dict) and "error" in face:
            # OpenFace ran but raised internally — a BACKEND error, not a clean no-face clip.
            return {"_backend_error": str(face.get("error"))[:200]}
        return face  # a real AU dict, or None for a genuine no-face clip
    except Exception as e:  # noqa: BLE001 — subprocess timeout/crash/parse error = backend error
        return {"_backend_error": f"{type(e).__name__}: {str(e)[:160]}"}
    finally:
        out_json.unlink(missing_ok=True)
        shutil.rmtree(run_tmp, ignore_errors=True)  # frame jpgs a killed bridge left behind


def _face_skip_frames(video_path) -> int:
    """Adaptive stride → ~FACE_TARGET_FRAMES frames regardless of clip length (used by
    the legacy py-feat backend; the OpenFace bridge does its own sampling)."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    except Exception:
        n = 0
    if n <= 0:
        return 15
    return max(1, round(n / FACE_TARGET_FRAMES))


_PYFEAT_DETECTOR = None  # lazy — only built if EASE_FACE_BACKEND=pyfeat


def _analyze_face_pyfeat(video_path) -> dict | None:
    """Legacy Py-Feat backend, emitting the SAME AU-only dict as OpenFace (no emotion).
    Lazy-loads torch + Py-Feat so the default OpenFace path never imports them. Neither is in
    requirements-main.lock any more: on a standard install the backend is NOT INSTALLED, which
    returns the {"_backend_error": msg} sentinel (face_status "backend error", like a broken
    OpenFace env) — never None, which means a genuine no-face clip."""
    global _PYFEAT_DETECTOR
    try:
        import torch  # lazy: absent from the main venv unless py-feat is installed by hand
        if _PYFEAT_DETECTOR is None:
            from feat import Detector
            _PYFEAT_DETECTOR = Detector(device="cpu")
    except ImportError:
        return {"_backend_error": "Py-Feat backend not installed in .venv"}
    except Exception as e:  # noqa: BLE001 — detector could not be built = backend error, not no-face
        return {"_backend_error": f"Py-Feat backend unavailable: {type(e).__name__}: {str(e)[:120]}"}
    try:
        with torch.no_grad():
            fex = _PYFEAT_DETECTOR.detect_video(str(video_path), skip_frames=_face_skip_frames(video_path))
        fex = fex[fex["FaceScore"].notna()]
    except Exception:
        return None
    if len(fex) == 0:
        return None
    out = {au: (float(fex[au].mean()) if au in fex.columns else 0.0)
           for au in ["AU01", "AU04", "AU06", "AU09", "AU12"]}
    out["duchenne"] = (out["AU06"] + out["AU12"]) / 2
    out["tension_au"] = (out["AU01"] + out["AU04"] + out["AU09"]) / 3
    out["face_score"] = out["duchenne"] - out["tension_au"]
    out["n_frames"] = int(len(fex))
    if "AU06" in fex.columns and "AU12" in fex.columns:
        out["duchenne_std"] = float(((fex["AU06"] + fex["AU12"]) / 2).std(ddof=0))
    return out


def run_face_geometry(video_path) -> tuple[dict, list]:
    """MediaPipe brow geometry in its OWN .venv-face subprocess (face_geometry.py --video), on
    exactly the frames face_bridge samples. Returns (summary, per-frame records): summary has
    the FIXED MP_SUMMARY_KEYS (+ "mp_error" when it failed; + "mp_frame_errors", the number of
    frames it could not read, next to the other frames' values), records are [{"i", mp_*…}].

    Never raises. Any failure — no .venv-face, a native crash (non-zero exit / signal), a
    timeout, unreadable output — gives every mp_* key None plus mp_error, a short reason with
    no path. It runs AFTER the OpenFace bridge has returned, so it can never cost those values."""
    if not (FACE_PY.exists() and FACE_GEOMETRY.exists()):
        return _mp_failure("unavailable"), []
    stamp = f"{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}"
    out_json = TMP_DIR / f"mp_{stamp}.json"
    run_tmp = TMP_DIR / f"{FACE_RUN_TMP_PREFIX}{stamp}"
    cmd = [str(FACE_PY), str(FACE_GEOMETRY), "--video", str(video_path), "--out", str(out_json)]
    try:
        run_tmp.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, TMPDIR=str(run_tmp), TEMP=str(run_tmp), TMP=str(run_tmp))
        r = subprocess.run(cmd, capture_output=True, timeout=FACE_GEOMETRY_TIMEOUT_S, env=env)
        if r.returncode != 0:
            return _mp_failure(f"exit {r.returncode}"), []
        res = json.loads(out_json.read_text(encoding="utf-8"))
        summary = res.get("mp") if isinstance(res, dict) else None
        if not isinstance(summary, dict):
            return _mp_failure("no result"), []
        clean = {k: _mp_value(summary.get(k)) for k in MP_SUMMARY_KEYS}
        if summary.get("mp_error"):
            clean["mp_error"] = str(summary["mp_error"])[:80]
        n_unread = _mp_value(summary.get("mp_frame_errors"))
        if isinstance(n_unread, (int, float)) and n_unread > 0:
            clean["mp_frame_errors"] = int(n_unread)
        frames = [{"i": int(f["i"]), **{k: _mp_value(f.get(k)) for k in MP_FRAME_KEYS}}
                  for f in (res.get("mp_frames") or []) if isinstance(f, dict) and "i" in f]
        return clean, frames
    except subprocess.TimeoutExpired:
        return _mp_failure("TimeoutExpired"), []
    except Exception as e:  # noqa: BLE001 — unreadable / malformed output
        return _mp_failure(type(e).__name__), []
    finally:
        out_json.unlink(missing_ok=True)
        shutil.rmtree(run_tmp, ignore_errors=True)


def _mp_value(v):
    """A JSON-safe mp_* value: finite number, short string (model / version label) or None."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v if math.isfinite(v) else None
    return str(v)[:80] if isinstance(v, str) else None


def _add_face_geometry(face: dict, video_path) -> dict:
    """Merge the MediaPipe pass into an OpenFace face dict: the mp_* summary keys at top level
    and, per OpenFace frame record (matched on the frame index i), the MP_FRAME_KEYS (None
    where MediaPipe found no face in that frame or failed). Existing keys are never changed."""
    summary, frames = run_face_geometry(video_path)
    face.update(summary)
    by_i = {f["i"]: f for f in frames}
    for rec in face.get("frames") or []:
        if isinstance(rec, dict):
            mp = by_i.get(rec.get("i"), {})
            rec.update({k: mp.get(k) for k in MP_FRAME_KEYS})
    return face


def analyze_face_video(video_path) -> dict | None:
    """Face channel: dispatch to the configured backend. Returns the AU-only face dict
    (duchenne, tension_au, face_score, AU01/04/06/09/12, n_frames, duchenne_std, + the additive
    QC keys and, on the OpenFace path, the exploratory mp_* MediaPipe keys), None (no face), or
    the {"_backend_error": msg} sentinel (backend missing / failed)."""
    if FACE_BACKEND == "pyfeat":
        return _analyze_face_pyfeat(video_path)
    face = run_face_bridge(video_path)  # default: OpenFace 3.0
    if isinstance(face, dict) and "_backend_error" not in face:
        face = _add_face_geometry(face, video_path)  # separate subprocess, after OpenFace returned
    return face


# ─────────────────── audio extraction from the AV clip (ffmpeg) ───────────────────

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
AUDIO_OK = bool(FFMPEG and FFPROBE)
# Every subprocess in this file whose output is read as text decodes it as UTF-8 with
# errors="replace", never text=True: that decodes with the Windows ANSI code page (cp1252), and
# ffmpeg echoes the clip path back in UTF-8, so a clip under a profile folder with letters such as
# Á, Í or Ł raised UnicodeDecodeError inside subprocess.run. extract_audio_16k's except swallowed
# it and the voice channel was silently lost. (Calls whose output is not read keep it as bytes.)


def has_audio_stream(video_path) -> bool:
    """True iff the container has at least one audio stream (works for .mp4/.webm)."""
    if not FFPROBE:
        return False
    try:
        r = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "a",
             "-show_entries", "stream=index", "-of", "csv=p=0", str(video_path)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=30,
        )
    except Exception:  # timeout / probe failure → treat as no audio
        return False
    return r.stdout.strip() != ""


def extract_audio_16k(video_path):
    """Extract a 16 kHz mono PCM WAV from the clip. Returns a Path, or None if the
    clip has no audio track (e.g. mic permission denied) so the caller can degrade
    gracefully to face + heart-rate only."""
    if not AUDIO_OK or not has_audio_stream(video_path):
        return None
    wav = TMP_DIR / f"clip_audio_{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}.wav"
    try:
        r = subprocess.run(
            [FFMPEG, "-y", "-i", str(video_path), "-vn", "-ar", "16000", "-ac", "1",
             "-c:a", "pcm_s16le", "-f", "wav", str(wav)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=120,
        )
    except Exception:  # timeout / ffmpeg failure → degrade to no-audio
        wav.unlink(missing_ok=True)
        return None
    if r.returncode != 0 or not wav.exists():
        wav.unlink(missing_ok=True)
        return None
    return wav


# QC thresholds for the upload workflow (heuristic, single-researcher tool).
SILENT_MAX_MEAN_DB = -28.0  # a "silent" clip louder than this likely contains speech
MIN_VOICE_S = 20.0          # description clip below this is too short to compare (task ≈ 2 min, ~20 s per image)
VOICE_DUR_RATIO = 2.0       # pre/post duration may differ by at most this factor


def mean_volume_db(video_path):
    """Mean audio loudness (dBFS) of a clip via ffmpeg `volumedetect`, or None if there is
    no audio / the probe fails. QC heuristic to catch a 'silent' clip that actually carries
    speech: a quiet-rest clip sits low (ambient, well below SILENT_MAX_MEAN_DB); sustained
    talking is much louder. Not a VAD — just a coarse energy gate."""
    if not FFMPEG or not has_audio_stream(video_path):
        return None
    try:
        r = subprocess.run(
            [FFMPEG, "-i", str(video_path), "-af", "volumedetect", "-vn", "-f", "null", "-"],
            capture_output=True, encoding="utf-8", errors="replace", timeout=60,
        )
    except Exception:
        return None
    m = re.search(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB", r.stderr or "")
    return float(m.group(1)) if m else None


def probe_sample_rate(video_path):
    """Original audio sample rate (Hz) of the clip via ffprobe, or None. Recorded for QC
    provenance: the voice pipeline resamples to 16 kHz before feature extraction, so the
    analyzed WAV's rate is always 16 kHz and cannot reveal a source-rate mismatch pre↔post."""
    if not FFPROBE:
        return None
    try:
        r = subprocess.run(
            [FFPROBE, "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(video_path)],
            capture_output=True, encoding="utf-8", errors="replace", timeout=30,
        )
        s = (r.stdout or "").strip()
        return int(s) if s.isdigit() else None
    except Exception:
        return None


# Containers a browser's <video> can preview. A laptop camera app (e.g. on a Mac) records .mov (H.264/AAC), which
# Chrome refuses to PREVIEW even though OpenCV/ffmpeg read it fine — the upload then shows a
# scary "Video not playable" error and can drop the value before Analyze. We losslessly remux
# such clips to .mp4 (-c copy: identical streams, NO re-encode) so the preview works and a
# clean file reaches do_analyze. Analysis fidelity is unchanged — the encoded bytes are copied.
_PREVIEWABLE_EXT = {".mp4", ".webm", ".ogg", ".ogv"}


def _ensure_previewable(path):
    """gr.Video .upload() hook: remux a non-browser-previewable upload (e.g. a camera-app
    .mov) to .mp4 with stream-copy. Returns the new path, or the original on any failure
    (analysis still works; only the in-app preview would be missing). No-op for files already
    in a previewable container."""
    if not path:
        return path
    p = Path(path)
    if p.suffix.lower() in _PREVIEWABLE_EXT or not FFMPEG:
        return path
    out = p.with_name(p.stem + "_preview.mp4")   # same Gradio temp subdir → purge/sweep still catch it
    try:
        r = subprocess.run(
            [FFMPEG, "-y", "-i", str(p), "-c", "copy", "-movflags", "+faststart", str(out)],
            capture_output=True, timeout=120,
        )
        if r.returncode == 0 and out.exists() and out.stat().st_size > 0:
            p.unlink(missing_ok=True)            # drop the original; the .mp4 has identical streams
            return str(out)
        out.unlink(missing_ok=True)
    except Exception:
        out.unlink(missing_ok=True)
    return path


# ─────────────────────────── visualization ───────────────────────────


def _fig_to_array(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return np.array(plt.imread(buf, format="png"))


def empty_plot():
    """Slim neutral placeholder for the report chart until a report is generated."""
    fig, ax = plt.subplots(figsize=(9.0, 0.8), facecolor="#F1EFE8")
    ax.axis("off")
    ax.text(0.5, 0.5, UI.CHART_PLACEHOLDER, ha="center", va="center", fontsize=11, color="#5F5E5A")
    return _fig_to_array(fig)


def _channel_missing_note(channel: str, b: dict, p: dict) -> str:
    """Why a channel is n/a, per timepoint, from the recorded *_status (or a generic
    'missing' for legacy entries). Lets the Δ report show a dropped channel explicitly
    (e.g. 'post: no audio') instead of silently omitting it."""
    key = "face_status" if channel == "face" else "voice_status"
    sb = (b.get(key) or "missing")
    sp = (p.get(key) or "missing")
    parts = []
    if sb != "ok":
        parts.append(f"baseline: {sb}")
    if sp != "ok":
        parts.append(f"post: {sp}")
    return "; ".join(parts) or f"{channel} unavailable"


# ─────────────────────────── QC notes ───────────────────────────
# Advisory notes for the reader. They are NOTES ONLY: no status, noise band, direction or the
# tally depends on them (_convergence_signals never reads them). Every rule needs only the keys
# it names and stays silent when one is missing, so older runs (before n_sampled / det_rate /
# source_sample_rate_hz were recorded) never raise a false note.
QC_MIN_FACE_FRAMES = 10     # fewer usable face frames than this at a timepoint
QC_MIN_DET_RATE = 0.6       # face found in fewer than 60 % of the sampled frames
QC_FACE_FRAME_RATIO = 2.0   # pre/post usable-frame counts differ by more than this factor
QC_BROW_FLOOR = 0.005       # AU04 and AU09 both below this at pre AND post
QC_F0_JUMP_ST = 3.0         # |Δ F0 mean| above this many semitones within one session
# pre-vs-post rules (the few-frames rule is per timepoint); also the export's qc_<code> columns
QC_PAIR_CODES = ("face_frame_mismatch", "face_brow_floor", "voice_sr_mismatch", "voice_f0_jump")


def _qc_face(entry):
    f = (entry or {}).get("face")
    return f if isinstance(f, dict) and "_backend_error" not in f else None


def _qc_voice(entry):
    v = (entry or {}).get("voice_stress")
    return v if isinstance(v, dict) and "error" not in v else None


def _few_face_frames(face):
    """'n of m' (or 'n') when this timepoint had too few usable face frames, else None.
    n = n_frames (frames used); m = n_sampled and det_rate come from the newer face bridge
    and are optional."""
    n, m = _num(face.get("n_frames")), _num(face.get("n_sampled"))
    rate = _num(face.get("det_rate"))
    if rate is None and n is not None and m:
        rate = n / m
    if (n is not None and n < QC_MIN_FACE_FRAMES) or (rate is not None and rate < QC_MIN_DET_RATE):
        n_txt = "?" if n is None else str(int(n))
        return f"{n_txt} of {int(m)}" if m else n_txt
    return None


def qc_notes(b, p) -> list:
    """QC notes for a capture pair → [{"code", "channel", "timepoint", "text"}]; [] if none.

    b / p are state entries (or result-JSON payloads); either may be None. Face: few usable
    frames (per timepoint), a pre/post frame-count mismatch, brow AUs at the floor at both
    timepoints. Voice: different source sample rates, an implausibly large pitch change."""
    notes = []

    def add(code, channel, timepoint, text):
        notes.append({"code": code, "channel": channel, "timepoint": timepoint, "text": text})

    fb, fp = _qc_face(b), _qc_face(p)
    for tp, f in (("pre", fb), ("post", fp)):
        few = _few_face_frames(f) if f else None
        if few:
            add("face_few_frames", "face", tp, f"few usable face frames: {few} ({tp})")
    if fb and fp:
        nb, np_ = _num(fb.get("n_frames")), _num(fp.get("n_frames"))
        if nb and np_ and nb > 0 and np_ > 0 and max(nb, np_) / min(nb, np_) > QC_FACE_FRAME_RATIO:
            add("face_frame_mismatch", "face", "pre/post",
                f"face frame-count mismatch pre/post ({int(nb)} vs {int(np_)} frames)")
        brow = [_num(f.get(k)) for f in (fb, fp) for k in ("AU04", "AU09")]
        if all(v is not None and v < QC_BROW_FLOOR for v in brow):
            add("face_brow_floor", "face", "pre/post", "brow AUs at floor, so the composite reflects AU01 only")

    vb, vp = _qc_voice(b), _qc_voice(p)
    if vb and vp:
        rb, rp = _num(vb.get("source_sample_rate_hz")), _num(vp.get("source_sample_rate_hz"))
        if rb and rp and rb != rp:
            add("voice_sr_mismatch", "voice", "pre/post",
                f"different recording settings pre vs post: {rb / 1000:g} vs {rp / 1000:g} kHz")
        f0b, f0p = _num(vb.get("F0_mean_semitone")), _num(vp.get("F0_mean_semitone"))
        # a clip with no voiced speech has no pitch (older runs stored it as 0.0): that is the
        # "no voiced speech" check's job, not an implausible pitch change
        voiced = not (vb.get("no_voiced_speech") or vp.get("no_voiced_speech"))
        if (voiced and f0b is not None and f0p is not None and f0b > 0 and f0p > 0
                and abs(f0p - f0b) > QC_F0_JUMP_ST):
            add("voice_f0_jump", "voice", "pre/post",
                f"implausibly large pitch change ({f0p - f0b:+.1f} st); check the recording")
    return notes


def _convergence_signals(b, p):
    """Build the normalized cross-channel convergence signals (objective channels only).

    Returns a list of dicts, one per measure, each with: label, tier, kind, direction
    (+1 → higher=relaxed, -1 → lower=relaxed), b/p/delta (native), unit, fmt, noise
    (native half-width of the rule-of-thumb band), status
    (green/gray/amber/na), and an optional note. These are the exploratory face/voice
    convergence signals (the only channels in this tool).
    """
    sigs = []

    def add(label, tier, kind, direction, bval, pval, unit, fmt, noise, available=True, note=""):
        bv, pv = _num(bval), _num(pval)
        if not available or bv is None or pv is None:
            sigs.append({"label": label, "tier": tier, "kind": kind, "direction": direction,
                         "b": bv, "p": pv, "delta": None, "unit": unit, "fmt": fmt,
                         "noise": noise, "status": "na", "note": note})
            return
        delta = pv - bv
        toward = delta * direction
        if abs(delta) <= noise:
            status = "gray"
        elif toward > 0:
            status = "green"
        else:
            status = "amber"
        sigs.append({"label": label, "tier": tier, "kind": kind, "direction": direction,
                     "b": bv, "p": pv, "delta": delta, "unit": unit, "fmt": fmt,
                     "noise": noise, "status": status, "note": note})

    # ── EXPLORATORY — voice eGeMAPS named features (no established MDC; heuristic
    #    noise bands pending the validation sub-study). Pitch surfaced by name, not
    #    folded into a z-blended composite (spec §5.2/§8/§11).
    # Always EMIT the expected rows so a missing channel shows as n/a (with the reason),
    # never silently vanishes. add() renders n/a whenever available=False or a value is None.
    rbs, rps = b.get("voice_stress"), p.get("voice_stress")
    bs = rbs if (rbs and "error" not in rbs) else {}
    ps = rps if (rps and "error" not in rps) else {}
    voice_ok = bool(bs) and bool(ps)
    vmiss = "" if voice_ok else _channel_missing_note("voice", b, p)
    # Voice QC: eGeMAPS functionals are sensitive to how much speech there is and to
    # pre↔post elicitation comparability, so gate ALL voice features (not just F0var/shimmer)
    # on a minimum duration AND a pre/post duration ratio — a truncated or lopsided clip
    # otherwise yields normal-looking deltas with no flag.
    bdur, pdur = _num(bs.get("duration_s")), _num(ps.get("duration_s"))
    qc = []
    if voice_ok and bdur is not None and pdur is not None:
        if min(bdur, pdur) < MIN_VOICE_S:
            qc.append(f"short clip (<{int(MIN_VOICE_S)} s)")
        lo, hi = min(bdur, pdur), max(bdur, pdur)
        if lo > 0 and hi / lo > VOICE_DUR_RATIO:
            qc.append("pre/post duration mismatch")
    vqc = "; ".join(qc)
    vnote = vqc or vmiss  # QC issue takes precedence; else the channel-missing reason
    add("F0 mean", "EXPLORATORY", "f0_mean", -1,
        bs.get("F0_mean_semitone"), ps.get("F0_mean_semitone"), " st", "{:+.2f}", 0.5,
        available=voice_ok, note=vnote)
    add("F0 variability", "EXPLORATORY", "f0_var", -1,
        bs.get("F0_variability"), ps.get("F0_variability"), "", "{:+.3f}", 0.05,
        available=voice_ok, note=vnote)
    add("Loudness", "EXPLORATORY", "loudness", -1,
        bs.get("loudness_mean"), ps.get("loudness_mean"), "", "{:+.3f}", 0.10,
        available=voice_ok, note=vnote)
    add("Shimmer", "EXPLORATORY", "shimmer", -1,
        bs.get("shimmer_dB"), ps.get("shimmer_dB"), " dB", "{:+.3f}", 0.20,
        available=voice_ok, note=vnote)
    add("HNR", "EXPLORATORY", "hnr", +1,
        bs.get("HNR_dB"), ps.get("HNR_dB"), " dB", "{:+.2f}", 1.0,
        available=voice_ok, note=(vqc or ("direction soft" if voice_ok else vmiss)))

    # ── EXPLORATORY — FACE: the brow/forehead composite tension_au = (AU1+AU4+AU9)/3 only. The
    #    smile composite ("smile − tension") is dropped: at silent rest there is no smile so it
    #    floors near 0 and only adds noise. tension_au is NOT a validated relaxation marker: the
    #    AU values are uncalibrated 0–1 occurrence scores, and at rest AU04/AU09 sit at the floor,
    #    so the composite mostly reflects AU01 (inner-brow raise). Lower is read as calmer.
    rbf, rpf = b.get("face"), p.get("face")
    bf = rbf if rbf else {}
    pf = rpf if rpf else {}
    face_ok = bool(bf) and bool(pf)
    fmiss = "" if face_ok else _channel_missing_note("face", b, p)
    add("Brow/forehead composite", "EXPLORATORY", "tension", -1,
        bf.get("tension_au"), pf.get("tension_au"), "", "{:+.3f}", 0.05,
        available=face_ok, note=fmiss)

    return sigs


# ─────────────────────────── outcome-module bridge ───────────────────────────
# The whole voice bridge (openSMILE, then SwiftF0 in its own subprocess with its own, much shorter
# timeout: voice_features.SWIFTF0_TIMEOUT_S) is killed after this many seconds.
OUTCOMES_BRIDGE_TIMEOUT_S = 300


def run_outcomes(audio_wav) -> dict:
    """Shell out to the outcomes venv for openSMILE/eGeMAPS voice acoustics from the
    extracted WAV. audio_wav is a path (or None); the caller owns the WAV's lifetime.

    Returns {"available": bool, "voice": {...}|None, "error": str?}. Never raises.
    """
    if not OUTCOMES_AVAILABLE or audio_wav is None:
        return {"available": OUTCOMES_AVAILABLE, "voice": None}
    out = {"available": True, "voice": None}
    out_json = TMP_DIR / f"outcomes_{int(time.time()*1000)}_{uuid.uuid4().hex[:8]}.json"
    cmd = [str(OUTCOMES_PY), str(OUTCOMES_BRIDGE), "--audio", str(audio_wav), "--out", str(out_json)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=OUTCOMES_BRIDGE_TIMEOUT_S)
        out["voice"] = json.loads(out_json.read_text(encoding="utf-8")).get("voice")
    except subprocess.TimeoutExpired:
        out["error"] = "voice-acoustics analysis timed out"
    except subprocess.CalledProcessError as e:
        out["error"] = (e.stderr or b"").decode(errors="ignore")[-300:] or "bridge subprocess failed"
    except Exception as e:  # noqa: BLE001
        out["error"] = str(e)
    finally:
        out_json.unlink(missing_ok=True)
    return out


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fmt_voice_stress(v) -> str:
    """One-line voice summary for a card (plain names; the report has the full detail)."""
    if not v:
        return ""
    if "error" in v:
        return f"\n**Voice:** not available ({str(v['error'])[:90]})"

    def f(k, spec, unit=""):
        x = _num(v.get(k))
        return "n/a" if x is None else format(x, spec) + unit
    return (f"\n**Voice:** pitch {f('F0_mean_semitone', '.2f', ' st')} · loudness {f('loudness_mean', '.2f')} · "
            f"voice clarity (HNR) {f('HNR_dB', '.1f', ' dB')} · shimmer {f('shimmer_dB', '.2f', ' dB')}")


# ─────────────────────────── handlers ───────────────────────────


def _mp_failed(face) -> bool:
    """MediaPipe could not run: an mp_error and no values (no frame with a face). Older runs also
    set mp_error for ONE frame that raised, next to real values — that is not a failure."""
    return bool(face.get("mp_error")) and not (_num(face.get("mp_n_frames")) or 0) > 0


def _mp_unread(face):
    """Frames MediaPipe could not read in a pass that did run: the count (mp_frame_errors), "some"
    for an older run with mp_error next to real values (no count was kept), else None."""
    n = _num(face.get("mp_frame_errors"))
    if n:
        return int(n)
    return "some" if face.get("mp_error") and not _mp_failed(face) else None


def fmt_face_row(face):
    """One-line face summary for a card: the brow/forehead composite and its three AUs
    (uncalibrated 0–1 occurrence scores, not intensities), plus whether the exploratory
    MediaPipe brow geometry ran (and how many frames it could not read, if any)."""
    if face is None:
        return "—"

    def f(k, spec):
        v = _num(face.get(k))
        return "n/a" if v is None else format(v, spec)

    line = (f"brow/forehead composite {f('tension_au', '.3f')} "
            f"(AU01 {f('AU01', '.3f')} · AU04 {f('AU04', '.3f')} · AU09 {f('AU09', '.3f')}; "
            f"uncalibrated 0–1 occurrence scores)")
    if _mp_failed(face):
        line += f" · brow geometry (MediaPipe) could not run ({face['mp_error']}); face values unaffected"
    elif _num(face.get("mp_n_frames")) is not None:
        line += f" · brow geometry: face found in {int(face['mp_n_frames'])} of {int(face.get('mp_n_sampled') or 0)} frames"
        unread = _mp_unread(face)
        if unread is not None:
            line += f" ({unread} frame{'' if unread == 1 else 's'} could not be read)"
    return line


# Saved results: <EASE_DATA_DIR>/runs under the launcher (the laptop's shared results folder),
# else the project-local runs/ as always.
RUNS_DIR = (EASE_DATA_DIR / "runs") if EASE_DATA_DIR is not None else HERE / "runs"
RESULT_SCHEMA_VERSION = 4  # v4: face (OpenFace AUs) + voice (eGeMAPS) markers only.
#                            Removed wav2vec2 voice-emotion + linguistic + rPPG HR/HRV.
#                            Still v4 after the 2026-10 round: it only ADDED keys (the
#                            "provenance" block below; extra face/voice fields), so every
#                            existing key keeps its value and meaning.


# ─────────────────────────── provenance ───────────────────────────
# Raw clips are deleted after analysis, so a saved result can never be re-run: each one has to
# say which code, models and platform produced it. Collected ONCE per process (run_provenance
# caches it; the launcher warms it before serving), never per analysis. Strings only — no
# usernames, no absolute paths (anything under the home folder is rewritten to "~").
PIPELINE_EPOCH = "2026-10"  # bump when a deliberate measurement change starts a new data epoch
WEIGHTS_MANIFEST = HERE / "weights.sha256"
# Package versions that define the measurement, per venv (the face/voice venvs are probed by
# subprocess because they cannot be imported here).
PROVENANCE_PACKAGES = {
    "main": ("gradio",),
    "face": ("openface-test", "torch", "opencv-python", "mediapipe"),
    "outcomes": ("opensmile", "swift-f0", "onnxruntime"),   # swift-f0 + onnxruntime: 2nd pitch tracker
}
# Measurement code fingerprinted by content: the migration bundle ships without .git, so on the
# study machine git_commit is "unknown" and these hashes are what identify the code version.
PROVENANCE_CODE_FILES = ("app.py", "face_bridge.py", "outcomes_bridge.py", "voice_features.py",
                         "face_geometry.py", "swiftf0_pitch.py")
_PKG_PROBE = (
    "import importlib.metadata as m, json, platform, sys\n"
    "out = {'python': platform.python_version()}\n"
    "for d in sys.argv[1:]:\n"
    "    try:\n"
    "        out[d] = m.version(d)\n"
    "    except m.PackageNotFoundError:\n"
    "        out[d] = 'not installed'\n"
    "print(json.dumps(out))\n"
)
_PROVENANCE = None


def _scrub_home(o):
    """Rewrite the home folder to '~' in every string (recursively) — provenance must never
    carry a username or an absolute home path, on macOS or Windows."""
    if isinstance(o, str):
        home = Path.home()
        for h in {str(home), home.as_posix()}:
            if len(h) > 1:
                o = o.replace(h, "~")
        return o
    if isinstance(o, dict):
        return {k: _scrub_home(v) for k, v in o.items()}
    return o


def _git(*args):
    """stdout of a git command in this checkout, or None (no git / not a checkout)."""
    try:
        r = subprocess.run(["git", "--no-optional-locks", *args], cwd=HERE,
                           capture_output=True, encoding="utf-8", errors="replace", timeout=10)
    except Exception:  # git not installed / timeout
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def _venv_versions(py: Path, dists) -> dict:
    """{'python': ver, dist: ver, …} from another venv's interpreter, without importing anything
    heavy there (importlib.metadata only). 'unavailable' if that venv can't be run."""
    try:
        r = subprocess.run([str(py), "-I", "-c", _PKG_PROBE, *dists],
                           capture_output=True, encoding="utf-8", errors="replace", timeout=60)
        return json.loads(r.stdout)
    except Exception:
        return {"python": "unavailable", **{d: "unavailable" for d in dists}}


def _main_versions(dists) -> dict:
    out = {"python": platform.python_version()}
    for d in dists:
        try:
            out[d] = importlib.metadata.version(d)
        except importlib.metadata.PackageNotFoundError:
            out[d] = "not installed"
    return out


def _ffmpeg_version() -> str:
    """First line of `ffmpeg -version` (same string golden_check records)."""
    if not FFMPEG:
        return "unavailable"
    try:
        r = subprocess.run([FFMPEG, "-version"], capture_output=True, encoding="utf-8", errors="replace", timeout=30)
        return (r.stdout.splitlines() or ["unknown"])[0].strip()
    except Exception:
        return "unavailable"


def _weights_sha256(folder: str = "weights") -> dict:
    """{weight file name: SHA-256} for one weights folder as listed in the committed manifest
    (verify_install.py checks the installed files against it). The files are not re-hashed here."""
    try:
        from verify_install import read_manifest  # one parser for the manifest format
        entries, _problems = read_manifest(WEIGHTS_MANIFEST, folder)
        return dict(sorted(entries.items()))
    except Exception:
        return {}


def _code_sha256() -> dict:
    """{file: SHA-256} of the measurement code, with CRLF normalized to LF so the same commit
    hashes the same on Windows and macOS."""
    out = {}
    for name in PROVENANCE_CODE_FILES:
        try:
            out[name] = hashlib.sha256((HERE / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        except OSError:
            out[name] = "unavailable"
    return out


def _collect_provenance() -> dict:
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    prov = {
        "pipeline_epoch": PIPELINE_EPOCH,
        # the installed EASE release (EASE_VERSION from the manager; "dev" in a checkout): on the
        # laptops git_commit is "unknown", so this is what ties a result to an update / rollback
        "ease_version": APP_VERSION,
        "git_commit": _git("rev-parse", "--short", "HEAD") or "unknown",
        "git_dirty": None if dirty is None else bool(dirty),  # tracked files edited since the commit
        "code_sha256": _code_sha256(),
        "os": platform.system(),
        "os_version": platform.platform(),
        "arch": platform.machine(),
        "python": platform.python_version(),
        "packages": {
            "main": _main_versions(PROVENANCE_PACKAGES["main"]),
            "face": _venv_versions(FACE_PY, PROVENANCE_PACKAGES["face"]),
            "outcomes": _venv_versions(OUTCOMES_PY, PROVENANCE_PACKAGES["outcomes"]),
        },
        "ffmpeg": _ffmpeg_version(),
        "weights_sha256": _weights_sha256(),
        "weights_mp_sha256": _weights_sha256("weights_mp"),  # MediaPipe model (exploratory brow geometry)
        "face_device": "cpu",  # face_bridge.py runs OpenFace on CPU (app never passes --device)
    }
    return _scrub_home(prov)


def run_provenance() -> dict:
    """The provenance block written into every result JSON: pipeline epoch, git commit, code
    hashes, OS/arch, Python and measurement-package versions per venv, the ffmpeg version line,
    the weights' SHA-256 (from the manifest) and the face device. Collected once per process and
    cached; returns a copy. Never raises."""
    global _PROVENANCE
    if _PROVENANCE is None:
        try:
            _PROVENANCE = _collect_provenance()
        except Exception as e:  # noqa: BLE001 — provenance must never block an analysis
            _PROVENANCE = {"pipeline_epoch": PIPELINE_EPOCH, "error": type(e).__name__}
    return copy.deepcopy(_PROVENANCE)


def _purge_clip(path) -> None:
    """Delete a recorded source clip after analysis so raw biometric video/audio is
    NOT retained (honoring the 'only the numbers are stored' privacy claim). With the
    passthrough capture (format=None), Gradio stores ONE native recording per clip in its
    own hashed temp subdir (the browser's .webm, or .mp4 on Safari) — no re-encoded copy —
    so we remove the whole subdir to be safe; otherwise just unlink the file."""
    if not path:
        return
    p = Path(path)
    try:
        parent = p.parent
        gtmp = Path(os.environ.get("GRADIO_TEMP_DIR", GRADIO_TMP)).resolve()
        # Only rmtree the per-upload hashed subdir when it is genuinely INSIDE the Gradio temp
        # root (resolved-path containment, not a substring match), and never the root itself —
        # so a non-Gradio path can never trigger a directory wipe.
        try:
            in_gradio_tmp = parent.resolve().is_relative_to(gtmp) and parent.resolve() != gtmp
        except Exception:
            in_gradio_tmp = False
        if in_gradio_tmp:
            shutil.rmtree(parent, ignore_errors=True)
        else:
            p.unlink(missing_ok=True)
    except Exception:
        pass
    # The PHI-deletion invariant is load-bearing: if the raw clip is somehow still on disk,
    # say so (stderr → launch log) instead of failing silently.
    try:
        if p.exists():
            print(f"WARNING PHI: could not delete raw clip {p}; remove it manually.", file=sys.stderr)
    except Exception:
        pass


def sweep_gradio_temp(at_launch: bool = False) -> None:
    """Remove leftover recorded media at launch — raw clips in the Gradio temp dir AND the
    extracted 16 kHz voice WAVs in TMP_DIR (_webapp_tmp). do_analyze's finally deletes these
    on every normal/Python-level exit, but a hard crash (kill -9 / OOM / power loss) between
    write and delete would orphan raw biometric audio; this makes the 'never retained' claim
    hold across crashes too.

    at_launch=True (only from __main__, before any session exists) also removes leftovers that
    carry no media extension: everything in STAGE_TMP, the extension-less top-level tmpXXXX
    files an aborted upload leaves in the Gradio temp root (a partial raw clip), any *.jpg
    under the Gradio temp dir, and the per-run face-bridge temp dirs (frame jpgs of the
    participant's face) under TMP_DIR — and, when face_frame_dir() is another folder (Windows),
    those there that are older than the bridge's timeout: that folder can be the app folder's,
    shared by every Windows profile, so a run another profile's EASE may still be doing is left
    to it. Reset session does NOT do this: mid-session a tmpXXXX file may be an upload still in
    flight."""
    gtmp = Path(os.environ.get("GRADIO_TEMP_DIR", GRADIO_TMP))
    media = ("*.webm", "*.mp4", "*.mov", "*.wav", "*.m4a")
    for base in (gtmp, TMP_DIR, STAGE_TMP):
        try:
            if base.exists():
                for ext in media:
                    for f in base.rglob(ext):
                        f.unlink(missing_ok=True)
        except Exception:
            pass
    if not at_launch:
        return
    leftovers = []
    try:
        if STAGE_TMP.exists():
            leftovers += list(STAGE_TMP.iterdir())
        if gtmp.exists():
            leftovers += [p for p in gtmp.glob("tmp*") if p.is_file() and not p.suffix]
            leftovers += list(gtmp.rglob("*.jpg"))
        if TMP_DIR.exists():
            leftovers += list(TMP_DIR.glob(f"{FACE_RUN_TMP_PREFIX}*"))
        frames = face_frame_dir()
        if frames != TMP_DIR:
            leftovers += _old_face_runs(frames, FACE_BRIDGE_TIMEOUT_S + 60)
    except Exception:
        pass
    for p in leftovers:
        try:
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
            else:
                p.unlink(missing_ok=True)
        except Exception:
            pass


def _old_face_runs(base: Path, min_age_s: float) -> list:
    """The face_run_* folders under `base` last changed more than `min_age_s` seconds ago (a run
    still going is younger: the bridge is killed, and its folder deleted, at its timeout)."""
    out, cutoff = [], time.time() - min_age_s
    for p in base.glob(f"{FACE_RUN_TMP_PREFIX}*"):
        try:
            if p.stat().st_mtime < cutoff:
                out.append(p)
        except OSError:
            pass
    return out


def _json_default(o):
    if isinstance(o, np.floating):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    return str(o)


def _sanitize(o):
    """Recursively convert non-finite floats (NaN/Inf) to None so the JSON is valid
    (bare NaN tokens break strict parsers)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_sanitize(v) for v in o]
    return o


def _scrub_error_text(o, key=""):
    """Error text to persist (any key ending in 'error': a voice {"error": …}, mp_error, …) with
    the home folder rewritten to '~' (_scrub_home), so a saved reason never carries a username
    or an absolute home path. Numbers and every other string are left exactly as they are."""
    if isinstance(o, dict):
        return {k: _scrub_error_text(v, str(k)) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_scrub_error_text(v, key) for v in o]
    if isinstance(o, str) and key.lower().endswith("error"):
        return _scrub_home(o)
    return o


from participant_ids import normalize_participant as _normalize_participant  # noqa: E402 (stdlib only)


def _norm_participant(s) -> str:
    """Normalize a Participant ID to ONE canonical identity used everywhere — the in-app
    report guard, the runs/ folder name, and the join key. Keeps only the path-safe
    characters _save_run would, so in-app identity == on-disk identity == join key (two IDs
    that collapse to the same runs/ folder also compare equal in the guard, and vice versa).
    The rule lives in participant_ids (shared with join_outcomes / selfreport_scores, which
    match on its case-insensitive join_key); unchanged, so existing runs/ folder names stay."""
    return _normalize_participant(s)


def _save_run(participant: str, timepoint: str, entry: dict) -> Path:
    """Persist one capture APPEND-ONLY to runs/{participant}_{timepoint}/result-<ts>.json.

    Each capture writes a NEW timestamped file and never truncates a prior one, so a
    re-recorded session can never silently destroy an earlier baseline. join_outcomes.py
    selects the newest file per participant×timepoint. Returns the written path."""
    safe = _norm_participant(participant) or "anon"
    out_dir = RUNS_DIR / f"{safe}_{timepoint}"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "participant": safe,
        "timepoint": timepoint,
        "time": entry.get("time"),
        "audio_missing": bool(entry.get("audio_missing")),
        "face": entry.get("face"),
        "scores": {"face": entry.get("face_score")},
        "voice_stress": entry.get("voice_stress"),
        # Channel QC provenance — so a backend error vs a true no-face clip, and a
        # speech-contaminated "silent" clip, are auditable from the persisted record.
        "face_status": entry.get("face_status"),
        "voice_status": entry.get("voice_status"),
        "silent_speech_flag": bool(entry.get("silent_speech_flag")),
        # Which code / models / platform produced these numbers (added 2026-10; strings only).
        "provenance": entry.get("provenance") or run_provenance(),
    }
    stamp = (entry.get("time") or datetime.now().isoformat()).replace(":", "-").replace(".", "-")
    out_path = out_dir / f"result-{stamp}.json"
    out_path.write_text(json.dumps(_sanitize(_scrub_error_text(payload)), indent=2, default=_json_default),
                        encoding="utf-8")
    return out_path


# ─────────────────────────── data export ───────────────────────────
# De-identified, analysis-ready columns. EXPLICIT whitelist (we never dump raw dicts), so
# no stray keys — file names, temp paths, timestamps — can leak into the exported CSV.
EXPORT_FACE_COLS = ["face_score", "duchenne", "tension_au",
                    "AU01", "AU04", "AU06", "AU09", "AU12", "n_frames", "duchenne_std"]
EXPORT_VOICE_COLS = ["F0_mean_semitone", "F0_variability", "loudness_mean", "shimmer_dB",
                     "HNR_dB", "jitter", "vocal_arousal_index", "duration_s", "source_sample_rate_hz"]
EXPORT_META_COLS = ["participant", "timepoint",
                    "face_status", "voice_status", "silent_speech_flag"]
# Added 2026-10 — APPENDED after every pre-existing column (never reordered), so a script that
# reads the old columns by position still works. Face QC + voice median pitch get a Δ like the
# other numeric columns; pipeline_epoch tags which pipeline produced the row; the qc_* columns
# are True when that QC note was raised (see qc_notes — notes only, they change no status).
EXPORT_FACE_COLS_ADDED = ["n_sampled", "det_rate", "au04_zero_frac"]
EXPORT_VOICE_COLS_ADDED = ["F0_median_semitone"]
EXPORT_QC_COLS = ["qc_face_few_frames", "qc_face_frame_mismatch", "qc_face_brow_floor",
                  "qc_voice_sr_mismatch", "qc_voice_f0_jump"]
# MediaPipe brow geometry (exploratory, never tallied) — appended after the 2026-10 columns.
# mp_model / mp_version are provenance strings and stay in runs/; mp_error is a short reason.
EXPORT_MP_COLS = [k for k in MP_SUMMARY_KEYS if k not in ("mp_model", "mp_version")] + ["mp_error"]
EXPORT_MP_NUMERIC = [k for k in EXPORT_MP_COLS if k != "mp_error"]
EXPORT_ADDED_COLS = (EXPORT_FACE_COLS_ADDED + EXPORT_VOICE_COLS_ADDED + ["pipeline_epoch"]
                     + EXPORT_QC_COLS + EXPORT_MP_COLS)
# The in-app report's scoring-v2 decisions for a same-participant pair — scoring_version, each
# channel's verdict, the QC messages that block a channel / ask to read it with care — on the Δ row
# only (blank on pre / post), appended after every earlier column. v2_export runs scoring.score_v2
# exactly as report_view does, so a group analysis can leave out a pair the report did not score.
import v2_export  # noqa: E402 (stdlib only; shared with join_outcomes)
EXPORT_V2_COLS = list(v2_export.V2_COLS)
# Added 2026-12 (audit fixes) — the recording-quality values the new checks read, appended after the
# v2 columns: silent-clip length and the share of face frames at (or past) the picture's edge from
# the face bridge, MediaPipe frames that could not be read, and the seconds of voiced speech in the
# description clip (read the way scoring reads it, so older runs get it too) plus the no-voicing
# flag. Blank when a run predates the value.
EXPORT_QC_VALUE_COLS = {   # column → (block, key)
    "face_duration_s": ("face", "duration_s"),
    "face_box_edge_frac": ("face", "face_box_edge_frac"),
    "face_box_off_frame_frac": ("face", "face_box_off_frame_frac"),
    "mp_frame_errors": ("face", "mp_frame_errors"),
    "voiced_s": ("voice", "voiced_s"),
    "no_voiced_speech": ("voice", "no_voiced_speech"),
}
EXPORT_QC_VALUE_NUMERIC = [c for c in EXPORT_QC_VALUE_COLS if c != "no_voiced_speech"]
# Added 2026-12 — the second pitch tracker (SwiftF0, exploratory, never scored; voice_features),
# appended after every earlier column. A change (post - pre) for its median / mean / range / voiced
# time; none for the tracker gap (a per-timepoint check, not a measure) or the error text. Blank when
# a run predates it or SwiftF0 could not run (swiftf0_error then says why).
EXPORT_SWIFTF0_NUMERIC = ["swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
                          "swiftf0_voiced_s"]
EXPORT_SWIFTF0_COLS = EXPORT_SWIFTF0_NUMERIC + ["swiftf0_opensmile_median_gap_st", "swiftf0_error"]
EXPORT_COLS = (EXPORT_META_COLS + EXPORT_FACE_COLS + EXPORT_VOICE_COLS + EXPORT_ADDED_COLS + EXPORT_V2_COLS
               + list(EXPORT_QC_VALUE_COLS) + EXPORT_SWIFTF0_COLS)
# CSV exports: <EASE_DATA_DIR>/exports under the launcher, else the project-local _exports/.
# Gradio serves a file a handler returns (the Download CSV button) only from its upload folder,
# the working directory, the system temp folder (here STAGE_TMP) or launch(allowed_paths=…). Under
# the launcher the exports folder is none of the first three (C:\ProgramData\EASE\data vs an
# app folder under versions\), so __main__ passes allowed_paths=[str(EXPORTS_DIR)]. Gradio then
# serves any file in it to this 127.0.0.1-only page — de-identified CSVs that every local user can
# already read in that folder.
EXPORTS_DIR = (EASE_DATA_DIR / "exports") if EASE_DATA_DIR is not None else HERE / "_exports"


def _export_row(entry: dict, timepoint: str) -> dict:
    """One de-identified row for a timepoint: meta + face AUs + voice eGeMAPS (whitelisted)."""
    face = entry.get("face") or {}
    voice = entry.get("voice_stress") or {}
    if not isinstance(voice, dict) or "error" in voice:
        voice = {}
    # an older muted run stored pitch / jitter / shimmer / HNR / arousal as 0.0: export them blank,
    # as the current analyzer stores them, so no Δ is computed from them (the run is not changed)
    voice = scoring.blank_unvoiced(voice)
    row = {
        "participant": _norm_participant(entry.get("participant")),
        "timepoint": timepoint,
        "face_status": entry.get("face_status") or "",
        "voice_status": entry.get("voice_status") or "",
        "silent_speech_flag": bool(entry.get("silent_speech_flag")),
    }
    for c in EXPORT_FACE_COLS:
        row[c] = face.get(c)
    for c in EXPORT_VOICE_COLS:
        row[c] = voice.get(c)
    # appended columns (2026-10); absent on an older/partial entry → blank cell
    for c in EXPORT_FACE_COLS_ADDED:
        row[c] = face.get(c)
    for c in EXPORT_VOICE_COLS_ADDED:
        row[c] = voice.get(c)
    for c in EXPORT_MP_COLS:
        row[c] = face.get(c)
    prov = entry.get("provenance")
    row["pipeline_epoch"] = prov.get("pipeline_epoch") if isinstance(prov, dict) else None
    for c, (blk, key) in EXPORT_QC_VALUE_COLS.items():
        row[c] = (face if blk == "face" else voice).get(key)
    if voice:   # voiced time as scoring reads it; the flag is blank when that can't be told
        vs = scoring._voiced_s(voice)
        row["voiced_s"] = vs
        row["no_voiced_speech"] = None if vs is None else vs == 0
    for c in EXPORT_SWIFTF0_COLS:   # 2026-12; pitch values already blank without voiced speech
        row[c] = voice.get(c)
    return row


def _qc_export_cols(findings, timepoints, paired) -> dict:
    """qc_* cells for one export row. The few-frames flag is per timepoint (the Δ row takes
    either side); the pre-vs-post flags exist only for a same-participant pair, else blank."""
    raised = {(n["code"], n["timepoint"]) for n in findings}
    cols = {"qc_face_few_frames": any(("face_few_frames", tp) in raised for tp in timepoints)}
    for code in QC_PAIR_CODES:
        cols[f"qc_{code}"] = ((code, "pre/post") in raised) if paired else None
    return cols


def export_csv(state):
    """Write a de-identified results CSV for the current participant and return its path
    (for the download button). Long format: a `pre` row, a `post` row, and — when both exist
    for the SAME participant — a `delta` row (post − pre) for every numeric channel, plus the
    report's v2 decisions (EXPORT_V2_COLS); the arousal-index Δ is blank when its components differ
    pre vs post. Missing / non-finite values are blank cells. Contains only study ID / numeric face &
    voice markers / QC statuses; NO raw clips, file names, or paths."""
    b, p = state.get("baseline"), state.get("post")
    pre_row = _export_row(b, "pre") if b else None
    post_row = _export_row(p, "post") if p else None
    rows = [r for r in (pre_row, post_row) if r]
    paired = False

    if pre_row and post_row:
        pid_b, pid_p = _norm_participant(b.get("participant")), _norm_participant(p.get("participant"))
        if pid_b and pid_b == pid_p:  # only a meaningful Δ for the SAME participant
            paired = True
            drow = {c: "" for c in EXPORT_COLS}
            drow["participant"], drow["timepoint"] = pid_b, "delta"
            for c in EXPORT_FACE_COLS + EXPORT_VOICE_COLS:
                bv, pv = _num(pre_row.get(c)), _num(post_row.get(c))
                drow[c] = round(pv - bv, 4) if (bv is not None and pv is not None) else ""
            for c in (EXPORT_FACE_COLS_ADDED + EXPORT_VOICE_COLS_ADDED + EXPORT_MP_NUMERIC + EXPORT_QC_VALUE_NUMERIC
                      + EXPORT_SWIFTF0_NUMERIC):
                bv, pv = _num(pre_row.get(c)), _num(post_row.get(c))
                drow[c] = round(pv - bv, 4) if (bv is not None and pv is not None) else ""
            if pre_row["pipeline_epoch"] == post_row["pipeline_epoch"]:
                drow["pipeline_epoch"] = pre_row["pipeline_epoch"]
            # vocal_arousal_index averages whichever of its components are finite: one finite on
            # one side only moves the index with no real change, so that Δ is left blank.
            if not v2_export.arousal_delta_ok(b.get("voice_stress"), p.get("voice_stress")):
                drow["vocal_arousal_index"] = ""
            drow.update(v2_export.v2_columns(b, p))
            rows.append(drow)

    # QC note flags (notes only — they never change a status). Same-participant pair → the
    # pre-vs-post flags go on all three rows; otherwise each row gets only its own few-frames flag.
    findings = qc_notes(b, p)
    for r in rows:
        tps = ("pre", "post") if r["timepoint"] == "delta" else (r["timepoint"],)
        r.update(_qc_export_cols(findings, tps, paired))

    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pid = (rows[0]["participant"] if rows else "") or "participant"
    out = EXPORTS_DIR / f"ease_{pid}_results.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=EXPORT_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: _export_cell(c, r.get(c)) for c in EXPORT_COLS})
    return str(out)


def _export_cell(col, v):
    """One CSV cell: blank for a missing or non-finite number — never the text 'nan' / 'inf',
    which R's read.csv does not read as missing — and error text (mp_error) with the home folder
    shown as '~'. Every other value is written as it is."""
    if v is None or (isinstance(v, (float, np.floating)) and not math.isfinite(v)):
        return ""
    if isinstance(v, str) and col.endswith("error"):
        return _scrub_home(v)
    return v


# While do_analyze runs, EASE_TEMP_DIR holds an empty analysing-<pid>-<id> file (only under the
# EASE manager). When the EASE window is closed the manager waits for it to go before it stops the
# app: stopping mid-analysis would lose the result and leave the raw clip in this profile's temp
# folder until the next start. A second "Start EASE" refuses to stop an app whose PID has one. The
# manager removes stale ones (a killed app) before each start.
ANALYSING_PREFIX = "analysing-"
# Under the manager (EASE_STOP_WITH_MANAGER=1) stdin is a pipe only the manager holds open, and on
# Windows the app is not attached to the manager's console window. When the manager is gone (that
# window closed, say) the pipe ends: the app lets an analysis that is running finish — result
# saved, clips deleted — and then exits, rather than being killed with the window or running on.
STOP_WITH_MANAGER = os.environ.get("EASE_STOP_WITH_MANAGER") == "1"
_ANALYSIS_LOCK = threading.Lock()
_analyses_running = 0


def _mark_analysing() -> Path | None:
    if EASE_TEMP_DIR is None:
        return None
    marker = EASE_TEMP_DIR / f"{ANALYSING_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}"
    try:
        marker.touch()
    except OSError:
        return None
    return marker


def _begin_analysis() -> Path | None:
    """do_analyze starts: counted (for _exit_when_manager_gone) and marked (for the manager)."""
    global _analyses_running
    with _ANALYSIS_LOCK:
        _analyses_running += 1
    return _mark_analysing()


def _end_analysis(marker: Path | None) -> None:
    """do_analyze ends (last thing in its finally): the manager may stop the app once this is done."""
    global _analyses_running
    if marker is not None:
        try:
            marker.unlink(missing_ok=True)
        except OSError:
            pass
    with _ANALYSIS_LOCK:
        _analyses_running -= 1


def _exit_now(code: int) -> None:
    for stream in (sys.stdout, sys.stderr):   # the app log: os._exit does not flush it
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)


def _exit_when_manager_gone(fd: int, exit_fn=_exit_now, poll_s: float = 1.0) -> None:
    """EASE_STOP_WITH_MANAGER: block until stdin (`fd`, the manager's pipe) ends, then exit as soon
    as no analysis is running. The check and the exit happen under the lock _begin_analysis takes,
    so no analysis can start in between. Stdin unreadable → never exit (the manager still stops the
    app itself)."""
    try:
        while os.read(fd, 4096):
            pass
    except OSError:
        return
    while True:
        with _ANALYSIS_LOCK:
            if _analyses_running <= 0:
                exit_fn(0)
                return
        time.sleep(poll_s)


def _stage(on_stage, i, desc):
    """Report which step of the analysis is running ("Step i of 3 · …") to on_stage, when the
    page passed one (analyze_card_live); a no-op for direct calls (tests, headless runs).
    Display only: nothing measured depends on it."""
    if on_stage is not None:
        on_stage(f"Step {i} of 3 · {desc}")


def do_analyze(silent_clip, reading_clip, participant, label, state, on_stage=None):
    """Analyze one timepoint with STRICT clip→channel routing (each channel reads only
    the clip the study design makes valid; a missing clip gates its channels to None and
    NEVER falls back to the wrong clip — talking moves the brow and mouth AUs, so face must
    come from a still, silent clip, and voice must come from a dedicated image-description clip):

      • silent_clip   — still, SILENT (sit still, breathe normally, look at the lens).
        Drives the FACE channel (OpenFace 3.0, AU-only). No speech → clean brow AUs.
      • reading_clip  — the image-description clip: describe the 6 OASIS images aloud.
        Drives VOICE ACOUSTICS (openSMILE / eGeMAPS). The SAME images in the SAME order
        pre↔post keep the elicited speech (and its acoustics) comparable across timepoints.

    If a clip is absent, only its channels are gated to None (recorded honestly); we do
    not substitute the other clip. Result is persisted to runs/ for join_outcomes.py.

    `on_stage` (optional, from the page) is told which step is running — face, voice, saving —
    so the card's status line shows honest steps instead of a bare spinner. Display only.

    Both clips are deleted once this has run on them, whatever the outcome (also when it fails
    partway), so a message that asks for another Analyze also says to upload both clips again
    (UI.REANALYZE_NOTE). The page's Analyze buttons call analyze_card(), which refuses a slot whose
    clip is already gone before this runs.
    """
    if not silent_clip and not reading_clip:
        return state, "Upload the **silent** and **description** clips first.", empty_plot()

    # Require a real Participant ID before anything is analyzed or saved: it is the runs/
    # folder + join key, so a blank (or sticky-default) ID would silently collapse two
    # subjects onto one pre/post record. Both guards above create nothing on disk, so
    # returning here is safe — keep ALL temp-file creation BELOW, inside the try/finally.
    if not _norm_participant(participant):
        return state, ("Enter a **Participant ID** before analyzing. It is the key that links "
                       "this clip to the right participant’s pre/post record."), empty_plot()

    # Initialized before the try so the finally can purge even if face decode or audio
    # extraction below raises — a recorded clip is NEVER left on disk.
    face = None
    reading_wav = None
    analysing = _begin_analysis()
    try:
        # FACE ← SILENT clip (talking would corrupt AU12). A backend error (broken OpenFace
        # env / timeout) is kept distinct from a genuine no-face clip; both gate face to None.
        _stage(on_stage, 1, "reading the face in the silent clip")
        face_raw = analyze_face_video(silent_clip) if silent_clip else None
        face_backend_err = isinstance(face_raw, dict) and "_backend_error" in face_raw
        face = None if face_backend_err else face_raw  # state holds a real AU dict or None
        face_no_detect = bool(silent_clip) and not face_backend_err and face is None

        # QC: the "silent" clip should be (near-)silent. Flag if it carries speech-level audio,
        # because talking corrupts the AU12 smile this channel measures (a swapped-slot upload).
        silent_speech_flag = False
        if silent_clip and face is not None:
            mv = mean_volume_db(silent_clip)
            silent_speech_flag = mv is not None and mv > SILENT_MAX_MEAN_DB

        # VOICE ACOUSTICS (openSMILE / eGeMAPS) ← READING clip audio only.
        _stage(on_stage, 2, "measuring the voice in the description clip")
        reading_wav = extract_audio_16k(reading_clip) if reading_clip else None
        reading_audio_missing = bool(reading_clip) and reading_wav is None

        face_score = _face_subscore(face) if face is not None else None

        # openSMILE eGeMAPS voice acoustics from the reading clip's audio.
        outcomes = run_outcomes(reading_wav)
        voice_stress = outcomes.get("voice")
        # Source-audio provenance: the analyzed WAV is always 16 kHz, so record the ORIGINAL
        # clip's sample rate here for pre↔post capture-rate QC (auditable from the saved JSON).
        if isinstance(voice_stress, dict) and "error" not in voice_stress and reading_clip:
            voice_stress["source_sample_rate_hz"] = probe_sample_rate(reading_clip)

        # Channel STATUS — kept separate from a true None so the Δ report can tell a missing
        # clip / no audio / backend failure apart from a genuinely absent measurement.
        if not silent_clip:
            face_status = "no clip"
        elif face_backend_err:
            face_status = "backend error"
        elif face is None:
            face_status = "no face"
        elif silent_speech_flag:
            face_status = "ok (speech detected)"
        else:
            face_status = "ok"
        if not reading_clip:
            voice_status = "no clip"
        elif reading_audio_missing:
            voice_status = "no audio"
        elif not voice_stress or (isinstance(voice_stress, dict) and "error" in voice_stress):
            voice_status = "backend error"
        elif voice_stress.get("no_voiced_speech") is True:   # muted mic / silence: pitch etc. blank
            voice_status = "no voiced speech"
        else:
            voice_status = "ok"

        state[label] = {"face": face, "face_score": face_score,
                        "voice_stress": voice_stress,
                        "face_status": face_status, "voice_status": voice_status,
                        "silent_speech_flag": silent_speech_flag,
                        "audio_missing": reading_audio_missing,
                        "participant": _norm_participant(participant),
                        "time": datetime.now().isoformat(),
                        "provenance": run_provenance()}

        _stage(on_stage, 3, "saving the result")
        timepoint = "pre" if label == "baseline" else "post"
        save_warning = ""
        try:
            _save_run(participant, timepoint, state[label])
            state[label]["saved"] = True
        except Exception as e:
            # the card's status line reads this flag: an unsaved result never shows "Analyzed ✓"
            state[label]["saved"] = False
            save_warning = (f"\n\n**Could NOT save this result to this computer** ({str(e)[:120]}). "
                            f"It is shown but **not kept**. Fix write access to the `runs/` folder, "
                            f"then analyze again.")

        nframes = face.get("n_frames", "?") if face else "—"
        header = (f"**{UI.CARD_TITLES.get(label, label.title())}: analyzed.** Face from the silent clip "
                  f"({nframes} frames) · voice from the picture description.")
        header += save_warning
        if not silent_clip:
            header += "\n\n**No silent clip.** Face **gated to None** (not read from the description clip). Upload the silent clip and re-analyze."
        elif face_backend_err:
            backend, install = (("Py-Feat", "Py-Feat (EASE_FACE_BACKEND=pyfeat)") if FACE_BACKEND == "pyfeat"
                                else ("OpenFace", "`.venv-face` / OpenFace"))
            header += (f"\n\n**Face backend error:** {backend} could not run on the silent clip "
                       f"(`{str(face_raw.get('_backend_error'))[:120]}`). This is a **technical** failure, not a "
                       f"bad clip: check the {install} install, then re-analyze. Face is gated to None.")
        elif face_no_detect:
            header += "\n\n**No face detected in the silent clip.** Face channel gated to None. Upload a silent clip where the face is centered, well-lit, and in frame, then re-analyze."
        elif silent_speech_flag:
            header += ("\n\n**The “silent” clip appears to contain speech.** Talking moves the brow and mouth "
                       "AUs, so this face measurement may be contaminated. Confirm you uploaded the **silent** clip "
                       "(not the description clip) into the silent slot.")
        if not reading_clip:
            header += "\n\n**No description clip.** Voice acoustics **gated to None** (not read from the silent clip). Upload the description clip and re-analyze."
        elif reading_audio_missing:
            header += "\n\n**No audio in the description clip.** Voice acoustics skipped. Upload a description clip that has audio, then re-analyze."
        # v2 checks this capture already fails on its own (the report would not score it): say
        # so now, while the participant can still re-record — not only at Generate report.
        blocking = scoring.timepoint_qc(state[label], "before" if label == "baseline" else "after")
        if blocking:
            header += ("\n\n**This capture will not be scored as it is:** "
                       + "; ".join(m["message"][:1].lower() + m["message"][1:] for m in blocking)
                       + ". Re-record now, while the participant is here, and analyze again.")
        # Every line above that asks for another Analyze: the clips are gone (finally, below), and
        # a new Analyze replaces this card's whole result, so both clips must be uploaded again.
        if (save_warning or not silent_clip or face_backend_err or face_no_detect or silent_speech_flag
                or not reading_clip or reading_audio_missing or blocking):
            header += "\n\n" + UI.REANALYZE_NOTE
        face_line = f"**Face:** {fmt_face_row(face)}\n" if face is not None else ""
        msg = (
            f"{header}\n\n"
            f"{face_line}"
            f"{fmt_voice_stress(voice_stress)}"
        )
        return state, msg, empty_plot()
    except Exception as e:  # never crash the Gradio handler — show a usable message
        # the finally below deletes the clips all the same (raw video is never kept)
        return state, f"Analysis error: {str(e)[:200]}\n\n{UI.REANALYZE_NOTE}", empty_plot()
    finally:
        # Delete the extracted WAV AND the raw source clips — raw biometric video/audio is
        # never retained; only the numeric results in runs/ persist.
        if reading_wav is not None:
            Path(reading_wav).unlink(missing_ok=True)
        for clip in (silent_clip, reading_clip):
            _purge_clip(clip)
        _end_analysis(analysing)       # last: the manager may stop the app once this is done


def analyze_card(silent_clip, reading_clip, participant, label, state, on_stage=None):
    """The Analyze buttons' handler: do_analyze() on the card's two upload slots — unless a slot
    still names a clip that is no longer on disk. do_analyze deletes the clips it ran on, and the
    page empties their slots only in the last step after Analyze, so a click in between sends the
    deleted paths: do_analyze would record "backend error" / "no audio", save that as the newest
    result and replace the card's good one. Refused instead (UI.CLIPS_GONE_MD): nothing analyzed,
    saved or deleted, the session and the chart left as they are."""
    if any(UI.clip_deleted(c) for c in (silent_clip, reading_clip)):
        return state, UI.CLIPS_GONE_MD, gr.skip()
    return do_analyze(silent_clip, reading_clip, participant, label, state, on_stage)


def analyze_card_live(silent_clip, reading_clip, participant, label, state):
    """The Analyze buttons' handler, as a generator the page streams: analyze_card() runs in a
    worker thread while the card's status line shows the step it is on (do_analyze's on_stage:
    face, voice, saving) and the seconds so far. Honest progress: named steps and elapsed time,
    no bar or percentage, because the face step takes much longer than the others.

    Yields (session, card message, chart, status line). Every yield but the last changes only
    the status line; the last is analyze_card's own result and leaves the status line to the
    step after it (UI.status_after_analyze). The worker is not a daemon: if the page goes away
    mid-analysis it still finishes, so do_analyze still deletes the clips and saves the result."""
    now = {"stage": None}
    box = {}

    def work():
        try:
            box["out"] = analyze_card(silent_clip, reading_clip, participant, label, state,
                                      on_stage=lambda text: now.__setitem__("stage", text))
        except Exception as e:    # analyze_card catches its own errors; this is a last guard
            box["err"] = e

    t0 = time.monotonic()
    worker = threading.Thread(target=work, name=f"ease-analyze-{label}")
    worker.start()
    shown = None
    while worker.is_alive():
        line = UI.card_running_html(now["stage"], time.monotonic() - t0)
        if line != shown:                 # one update per new step or new second, not per poll
            shown = line
            yield gr.skip(), gr.skip(), gr.skip(), line
        worker.join(0.25)
    if "err" in box:
        yield (state, f"Analysis error: {str(box['err'])[:200]}\n\n{UI.REANALYZE_NOTE}",
               empty_plot(), gr.skip())
        return
    st, msg, chart = box["out"]
    yield st, msg, chart, gr.skip()


def analyze_card_page(silent_clip, reading_clip, participant, label, state):
    """analyze_card_live plus the page's lock. Its first update also disables both Analyze
    buttons and Start over: a second Analyze or a reset in the middle of a run would be
    overwritten when this run returns its result (Gradio already ignores a repeat click on the
    SAME busy button). The chain's last step (unlock_buttons) enables them again, after the
    used clips are cleared, so a click can no longer send clips that are already deleted.
    Yields (session, message, chart, status line, before button, after button, Start over)."""
    lock = (gr.update(interactive=False),) * 3
    first = True
    for out in analyze_card_live(silent_clip, reading_clip, participant, label, state):
        yield (*out, *(lock if first else (gr.skip(),) * 3))
        first = False


def unlock_buttons():
    """Both Analyze buttons and Start over enabled again (the last step after an Analyze)."""
    return (gr.update(interactive=True),) * 3


# ── resume a participant from the results saved on this computer ──
# The page keeps results in memory only. A page refresh, or EASE closed between the before and
# after recordings, loses them from the page, and the clips are deleted after analysis. Every
# result is also saved (_save_run), so typing the ID offers to load the saved ones. Read only.
_SAVED_TIMEPOINTS = (("baseline", "pre"), ("post", "post"))


def _saved_order(path: Path):
    """Newest last: the capture stamp in the file name (result-<ISO>.json sorts with capture
    time), as join_outcomes picks it; a bare legacy result.json is the oldest."""
    return (0, "") if path.name == "result.json" else (1, path.name)


def _entry_from_saved(payload: dict) -> dict:
    """A saved result (_save_run's payload) back in the session's shape (do_analyze's state[label])."""
    return {"face": payload.get("face"),
            "face_score": (payload.get("scores") or {}).get("face"),
            "voice_stress": payload.get("voice_stress"),
            "face_status": payload.get("face_status"),
            "voice_status": payload.get("voice_status"),
            "silent_speech_flag": bool(payload.get("silent_speech_flag")),
            "audio_missing": bool(payload.get("audio_missing")),
            "participant": payload.get("participant"),
            "time": payload.get("time"),
            "provenance": payload.get("provenance"),
            "saved": True, "loaded": True}


def find_saved_results(participant):
    """({label: entry}, skipped) — the newest saved result of this participant at each timepoint
    (runs/<ID>_pre, runs/<ID>_post; the ID exactly as the app saves it, leading zeros kept).
    `skipped` counts newer files that could not be used: unreadable, another result schema, or
    naming another participant or timepoint. Read only: nothing is written or deleted."""
    pid = _norm_participant(participant)
    found, skipped = {}, 0
    if not pid:
        return found, skipped
    for label, tp in _SAVED_TIMEPOINTS:
        folder = RUNS_DIR / f"{pid}_{tp}"
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("result*.json"), key=_saved_order, reverse=True):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                ok = (isinstance(payload, dict)
                      and payload.get("schema_version") == RESULT_SCHEMA_VERSION
                      and payload.get("participant") == pid and payload.get("timepoint") == tp)
            except (OSError, ValueError):
                ok = False
            if ok:
                found[label] = _entry_from_saved(payload)
                break
            skipped += 1
    return found, skipped


def _same_capture(entry, saved) -> bool:
    return (isinstance(entry, dict) and entry.get("participant") == saved.get("participant")
            and entry.get("time") == saved.get("time"))


def _saved_offer(participant, state):
    found, skipped = find_saved_results(participant)
    offer = {label: e for label, e in found.items() if not _same_capture((state or {}).get(label), e)}
    return offer, skipped


def saved_results_offer(participant, state):
    """(notice html, Load button update) for the ID typed: the saved results this session does
    not already hold, with their analysis times. Nothing (and the button hidden) when there are
    none, or the ID is blank."""
    offer, skipped = _saved_offer(participant, state)
    if not offer and not skipped:
        return "", gr.update(visible=False)
    note = UI.saved_notice_html(_norm_participant(participant),
                                {label: e.get("time") for label, e in offer.items()}, skipped)
    return note, gr.update(visible=bool(offer))


def load_saved_results(participant, state):
    """The Load button: the offered saved results into the session. Returns (session, before
    message, after message, before status, after status, notice, Load button, before pending,
    after pending); a card with nothing loaded is left as it is (gr.skip())."""
    offer, skipped = _saved_offer(participant, state)
    state = state if isinstance(state, dict) else {}
    msgs, stats, pend = {}, {}, {}
    for label in ("baseline", "post"):
        if label in offer:
            state[label] = offer[label]
            msgs[label] = UI.loaded_card_md(label, offer[label].get("time"))
            stats[label] = UI.card_status_html(state, label)
            pend[label] = None
        else:
            msgs[label] = stats[label] = pend[label] = gr.skip()
    pid = _norm_participant(participant)
    note = (UI.saved_loaded_html(pid, [lb for lb in ("baseline", "post") if lb in offer], state)
            if offer else saved_results_offer(participant, state)[0])
    return (state, msgs["baseline"], msgs["post"], stats["baseline"], stats["post"],
            note, gr.update(visible=False), pend["baseline"], pend["post"])


_STATUS_DOT = {"green": "toward", "gray": "within", "amber": "away", "na": "n/a"}

# ─────────────────────────── the report (scoring v2) ───────────────────────────
# Layout (docs/superpowers/specs/2026-10-27-ui-cleanup-design.md): quality banner (only when
# there is something to say) → one plain headline line per channel → the honest chart →
# ONE table → a closed details section → one caveat line. Verdicts, headline and tally come from
# scoring.score_v2; the v1 scoring is kept at the end of the details, titled superseded, for
# comparison during the transition (_v1_md).

_V2_VERDICT_WORDS = {"toward": "toward calmer", "within_noise": "within noise",
                     "away": "away from calmer", "at_floor": "at floor (heuristic)",
                     "not_evaluable": "not evaluable", "missing": "no data"}
REPORT_TABLE_DESCRIPTORS = ("F0_variability", "loudness_mean")  # descriptive rows in the main table
REPORT_CAVEAT = ("Operationalised signals, not emotions: exploratory, within-subject and single-session; "
                 "a research readout, not a clinical instrument.")
_DETAILS_SUMMARY = "Details: every number, quality checks, provenance, previous scoring"
# MediaPipe brow geometry rows in the details (key, plain name, number format)
_MP_ROWS = (("mp_brow_down", "Brow lowering (blendshape, 0–1)", "{:.3f}"),
            ("mp_brow_inner_up", "Inner-brow raise (blendshape, 0–1)", "{:.3f}"),
            ("mp_inner_brow_dist_iod", "Inner-brow distance (÷ eye distance)", "{:.3f}"),
            ("mp_brow_eye_dist_iod", "Brow-to-upper-lid distance (÷ eye distance)", "{:.3f}"),
            ("mp_eye_open", "Eye openness (0–1)", "{:.3f}"),
            ("mp_head_yaw", "Head turn (yaw, °)", "{:.1f}"),
            ("mp_head_pitch", "Head nod (pitch, °)", "{:.1f}"),
            ("mp_head_roll", "Head tilt (roll, °)", "{:.1f}"))


def report(state, show_details=False):
    """The before → after report as ONE markdown string + the change chart.

    Returns (markdown, chart image). The page shows the same content split around the chart —
    see report_view(). Empty state / participant mismatch return a message + the placeholder."""
    head, chart, body = report_view(state, show_details)
    return (head + "\n" + body if body else head), chart


def report_view(state, show_details=False):
    """(top markdown, chart, bottom markdown) for the page: banner + headline above the chart;
    table, details and caveat below it. The page's Generate report leaves the details closed
    (the reader opens them with their own ▶); show_details=True renders them open."""
    b, p = state.get("baseline"), state.get("post")
    if not b or not p:
        return UI.REPORT_PLACEHOLDER_MD, empty_plot(), ""

    # Identity guard: a within-subject Δ is only valid for the SAME participant at both
    # timepoints. If the operator changed the Participant ID between captures, refuse to
    # render rather than silently comparing two different people.
    pid_b = _norm_participant(b.get("participant"))
    pid_p = _norm_participant(p.get("participant"))
    if (pid_b or pid_p) and pid_b != pid_p:
        b_disp = pid_b or "(none entered)"
        p_disp = pid_p or "(none entered)"
        return (
            "## Participant mismatch: report blocked\n\n"
            f"Before Participant ID **`{b_disp}`** but after **`{p_disp}`**. A within-subject "
            "change requires the **same** Participant ID at **both** timepoints (a blank on one side "
            "cannot be confirmed as the same person). Enter one matching Participant ID, then "
            "re-analyze / regenerate before reading any before → after change.",
            empty_plot(), "")

    s2 = scoring.score_v2(b, p)
    head = "## Before → after\n\n" + _qc_banner(b, p, s2) + _headline_md(s2)
    body = (_main_table_md(s2) + _details_md(b, p, s2, show_details)
            + f"\n---\n\n{REPORT_CAVEAT}\n")
    return head, report_chart.render_change_chart(s2), body


def _channel_name(ch):
    return "Face" if ch == "face" else "Voice"


def _qc_banner(b, p, s2) -> str:
    """Plain-language quality banner — only when there is a QC message. Blocking checks say the
    channel is not scored; warnings say read with care. The v1 brow-floor note is kept too (it
    explains what the face composite reflects)."""
    lines = []
    for q in s2["qc"]:
        lead = "not scored" if q["severity"] == "blocks" else "read with care"
        lines.append(f"> - **{_channel_name(q['channel'])}, {lead}:** {q['message'].rstrip('.')}.")
    if any(n["code"] == "face_brow_floor" for n in qc_notes(b, p)):
        lines.append("> - **Face, read with care:** AU04 and AU09 are at their floor before and after, "
                     "so the brow/forehead composite reflects AU01 only.")
    if not lines:
        return ""
    return "> **Quality check: read this first**\n>\n" + "\n".join(lines) + "\n\n"


def _headline_md(s2) -> str:
    """One plain line per channel (scoring's own sentences), the channel name in bold."""
    out = []
    for line in s2["headline"]:
        name, _, rest = line.partition(": ")
        out.append(f"**{name}:** {rest}")
    return "  \n".join(out) + "\n\n"


def _fmt_value(v, fmt, unit=""):
    """A before/after value with the marker's precision (unsigned format), or '—'."""
    v = _num(v)
    if v is None:
        return "—"
    return fmt.replace("+", "").format(v) + unit


def _fmt_change(d, fmt, unit=""):
    d = _num(d)
    return "—" if d is None else fmt.format(d) + unit


def _fmt_headline_change(c):
    """A scored channel's change. Past the band it gets the extra digits scoring._past adds, so
    a −0.503 st change never prints as "−0.50" beside a ±0.5 st band and an "away/toward" verdict."""
    d = _num(c.get("delta"))
    band = _num(c.get("band"))
    if d is None or not band or c.get("verdict") not in ("toward", "away"):
        return _fmt_change(d, c["fmt"], c["unit"])
    decimals = len(c["fmt"].replace("+", "").format(0.0).partition(".")[2])
    return ("+" if d > 0 else "-") + scoring._past(abs(d), band, decimals) + c["unit"]


def _main_table_md(s2) -> str:
    """ONE table: the two scored headline markers, then descriptive-only rows. No Tier column —
    'exploratory' is said once, under the table."""
    out = "| Marker | Before | After | Change | Verdict |\n|---|---|---|---|---|\n"
    for ch in ("face", "voice"):
        c = s2["channels"][ch]
        out += (f"| {c['label']} | {_fmt_value(c['pre'], c['fmt'], c['unit'])} | "
                f"{_fmt_value(c['post'], c['fmt'], c['unit'])} | {_fmt_headline_change(c)} | "
                f"{_V2_VERDICT_WORDS.get(c['verdict'], c['verdict'])} |\n")
    for d in s2["descriptors"]:
        if d["key"] in REPORT_TABLE_DESCRIPTORS:
            out += (f"| {d['label']} | {_fmt_value(d['pre'], d['fmt'], d['unit'])} | "
                    f"{_fmt_value(d['post'], d['fmt'], d['unit'])} | {_fmt_change(d['delta'], d['fmt'], d['unit'])} | "
                    f"descriptive only |\n")
    out += ("\nAll of these markers are exploratory. Only the first two rows are scored: one per channel, "
            "against a rule-of-thumb band (lower = calmer); the others are descriptive only.\n\n")
    return out


def _details_md(b, p, s2, open_=False) -> str:
    """The closed details section: two-sided voice descriptors, the second pitch tracker (SwiftF0),
    AU01/AU04/AU09 reference rows, MediaPipe brow geometry, QC numbers, provenance, and the previous
    (v1) scoring."""
    body = (_voice_descriptors_md(s2) + _swiftf0_md(b, p) + _face_reference_md(s2) + _mp_md(b, p)
            + _qc_numbers_md(b, p, s2) + _provenance_md(b, p, s2) + _v1_md(b, p, s2))
    return (f"<details{' open' if open_ else ''}><summary>{_DETAILS_SUMMARY}</summary>\n\n"
            f"{body}\n</details>\n")


def _voice_descriptors_md(s2) -> str:
    """Values only — before, after, change. No yes/no "beyond noise" column: a descriptor is
    described, never judged (scoring v2 gives it no noise verdict)."""
    out = ("#### Voice descriptors (two-sided, not counted)\n\n"
           "| Feature | Before | After | Change |\n|---|---|---|---|\n")
    for d in s2["descriptors"]:
        if d["channel"] != "voice":
            continue
        out += (f"| {d['label']} | {_fmt_value(d['pre'], d['fmt'], d['unit'])} | "
                f"{_fmt_value(d['post'], d['fmt'], d['unit'])} | {_fmt_change(d['delta'], d['fmt'], d['unit'])} |\n")
    return out + "\nTwo-sided: a change in either direction is only described, never read as calmer or not.\n\n"


SWIFTF0_KEYS = ("swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st",
                "swiftf0_voiced_s", "swiftf0_opensmile_median_gap_st", "swiftf0_error")


def _swiftf0_md(b, p) -> str:
    """The second pitch tracker (SwiftF0, added 2026-12; exploratory, never scored): its median pitch
    before / after / change and its gap to openSMILE's median pitch at each timepoint. Read through
    scoring.blank_unvoiced, as the descriptors are, so a clip with no voiced speech shows no pitch."""
    def voice(e):
        v = e.get("voice_stress")
        return scoring.blank_unvoiced(v) if isinstance(v, dict) and "error" not in v else {}
    vb, vp = voice(b), voice(p)
    head = ("#### Second pitch tracker (SwiftF0, exploratory)\n\n"
            "A second opinion on pitch: SwiftF0, a separate pitch tracker, run on the same recording as "
            "openSMILE. It is exploratory and not part of any verdict; the scored pitch above is openSMILE's. "
            f"A tracker gap of more than {scoring.SWIFTF0_GAP_WARN_ST:g} semitone at a timepoint can mean an "
            "octave error in one of the two trackers, so that pitch is marked read with care.\n\n")
    if not any(k in v for v in (vb, vp) for k in SWIFTF0_KEYS):
        return head + "Not recorded for these captures (they predate the second pitch tracker).\n\n"
    out = head
    for when, v in (("before", vb), ("after", vp)):
        if v.get("swiftf0_error"):
            out += (f"SwiftF0 could not run {when} ({_scrub_home(str(v['swiftf0_error']))}); "
                    f"the openSMILE values are unaffected.\n\n")
    a, c = _num(vb.get("swiftf0_median_semitone")), _num(vp.get("swiftf0_median_semitone"))
    ga, gc = _num(vb.get("swiftf0_opensmile_median_gap_st")), _num(vp.get("swiftf0_opensmile_median_gap_st"))
    chg = "—" if a is None or c is None else f"{c - a:+.2f} st"
    out += ("| Measure | Before | After | Change |\n|---|---|---|---|\n"
            f"| SwiftF0 median pitch | {_fmt_value(a, '{:.2f}', ' st')} | {_fmt_value(c, '{:.2f}', ' st')} | {chg} |\n"
            f"| Tracker gap (SwiftF0 minus openSMILE median) | {_fmt_change(ga, '{:+.2f}', ' st')} | "
            f"{_fmt_change(gc, '{:+.2f}', ' st')} | |\n\n")
    return out


def _plain_fmt(fmt):
    return fmt.replace("+", "")


def _face_reference_md(s2) -> str:
    out = ("#### Face reference values (AU01 / AU04 / AU09)\n\n"
           "Uncalibrated 0–1 occurrence scores from OpenFace 3.0 (not intensities); the brow/forehead "
           "composite is their mean.\n\n"
           "| Action unit | Before | After | Change | |\n|---|---|---|---|---|\n")
    for d in s2["descriptors"]:
        if d["channel"] == "face":
            out += (f"| {d['label']} | {_fmt_value(d['pre'], d['fmt'])} | {_fmt_value(d['post'], d['fmt'])} | "
                    f"{_fmt_change(d['delta'], d['fmt'])} | reference only, not counted |\n")
    return out + "\n"


def _mp_md(b, p) -> str:
    """MediaPipe brow geometry (exploratory, never counted): before / after / change."""
    fb, fp = (b.get("face") or {}), (p.get("face") or {})
    head = "#### Brow geometry from MediaPipe (exploratory, not counted)\n\n"
    if not any(k in f for f in (fb, fp) for k in MP_SUMMARY_KEYS):
        return head + "Not recorded for these captures (they predate the brow-geometry update).\n\n"
    out = head
    for when, f in (("before", fb), ("after", fp)):
        unread, of = _mp_unread(f), _num(f.get("mp_n_sampled"))
        if _mp_failed(f):
            out += f"MediaPipe could not run {when} ({f['mp_error']}); the OpenFace values are unaffected.\n\n"
        elif unread == "some":
            out += (f"MediaPipe could not read some frames {when} ({f['mp_error']}); the values below come "
                    f"from the frames it could read.\n\n")
        elif unread is not None:
            frames = (f"{unread} of the {int(of)} sampled frames" if of
                      else f"{unread} sampled frame{'' if unread == 1 else 's'}")
            out += (f"MediaPipe could not read {frames} {when}; the values below come from the frames "
                    f"it could read.\n\n")
    out += "| Measure | Before | After | Change |\n|---|---|---|---|\n"
    for key, name, fmt in _MP_ROWS:
        a, c = _num(fb.get(key)), _num(fp.get(key))
        chg = "—" if a is None or c is None else fmt.replace("{:", "{:+").format(c - a)
        out += f"| {name} | {_fmt_value(a, fmt)} | {_fmt_value(c, fmt)} | {chg} |\n"

    def found(f):
        n, m = _num(f.get("mp_n_frames")), _num(f.get("mp_n_sampled"))
        return "—" if n is None else (f"{int(n)} of {int(m)} frames" if m else f"{int(n)} frames")
    out += f"| Face found by MediaPipe | {found(fb)} | {found(fp)} | |\n\n"
    return out


def _qc_numbers_md(b, p, s2) -> str:
    """The numbers behind the quality checks, plus the full reasons for any channel that was not
    scored (the chart only shows a short note)."""
    fb, fp = (b.get("face") or {}), (p.get("face") or {})
    vb = b.get("voice_stress") if isinstance(b.get("voice_stress"), dict) and "error" not in b["voice_stress"] else {}
    vp = p.get("voice_stress") if isinstance(p.get("voice_stress"), dict) and "error" not in p["voice_stress"] else {}

    def frames(f):
        n, m = _num(f.get("n_frames")), _num(f.get("n_sampled"))
        return "—" if n is None else (f"{int(n)} of {int(m)}" if m else f"{int(n)}")

    def pct(v):
        v = _num(v)
        return "—" if v is None else f"{v:.0%}"

    def khz(v):
        v = _num(v)
        return "—" if v is None else f"{v / 1000:g} kHz"

    def secs(v):
        v = _num(v)
        return "—" if v is None else f"{v:.1f} s"

    out = ("#### Quality checks\n\n| Check | Before | After |\n|---|---|---|\n"
           f"| Face frames used (of sampled) | {frames(fb)} | {frames(fp)} |\n"
           f"| Face found in | {pct(fb.get('det_rate'))} | {pct(fp.get('det_rate'))} |\n"
           f"| Speech heard in the silent clip | {'yes' if b.get('silent_speech_flag') else 'no'} | "
           f"{'yes' if p.get('silent_speech_flag') else 'no'} |\n"
           f"| Silent clip length | {secs(fb.get('duration_s'))} | {secs(fp.get('duration_s'))} |\n"
           f"| Face at the picture's edge | {pct(fb.get('face_box_edge_frac'))} | {pct(fp.get('face_box_edge_frac'))} |\n"
           f"| Description clip length | {secs(vb.get('duration_s'))} | {secs(vp.get('duration_s'))} |\n"
           f"| Voiced speech in it | {secs(scoring._voiced_s(vb) if vb else None)} | "
           f"{secs(scoring._voiced_s(vp) if vp else None)} |\n"
           f"| Recording sample rate | {khz(vb.get('source_sample_rate_hz'))} | {khz(vp.get('source_sample_rate_hz'))} |\n"
           f"| Channel status | face {b.get('face_status') or '—'} · voice {b.get('voice_status') or '—'} | "
           f"face {p.get('face_status') or '—'} · voice {p.get('voice_status') or '—'} |\n\n")
    out += (f"Scored against: brow/forehead composite ±{scoring.CHANNELS['face']['band']:g} and pitch "
            f"±{scoring.CHANNELS['voice']['band']:g} semitones (rule-of-thumb bands, not established measurement-noise limits); the face "
            f"is \"at floor\" when the composite is below {scoring.FACE_FLOOR:g} before and after (heuristic). "
            f"A channel is not scored when its pair fails a quality check (fewer than {scoring.FACE_MIN_FRAMES} "
            f"face frames or a face in under {scoring.FACE_MIN_DET_RATE:.0%} of frames; different recording "
            f"settings; a pitch jump over {scoring.VOICE_MAX_F0_JUMP:g} semitones; a description clip under "
            f"{scoring.MIN_VOICE_S:g} s or lengths differing more than {scoring.VOICE_DUR_RATIO:g}×).\n\n")
    for ch in ("face", "voice"):
        c = s2["channels"][ch]
        if c["verdict"] in ("not_evaluable", "missing", "at_floor") and c["reasons"]:
            out += (f"- **{_channel_name(ch)}, {_V2_VERDICT_WORDS[c['verdict']]}:** "
                    + "; ".join(c["reasons"]) + ".\n")
    return out + "\n"


def _provenance_md(b, p, s2) -> str:
    """Which code, models and scoring produced these numbers (strings from the saved provenance
    block; no paths, no usernames)."""
    def row(name, fn):
        return f"| {name} | {fn(b)} | {fn(p)} |\n"

    def prov(e):
        return e.get("provenance") if isinstance(e.get("provenance"), dict) else {}

    def pkg(venv, dist):
        return lambda e: str((prov(e).get("packages") or {}).get(venv, {}).get(dist) or "not recorded")

    def code(e):
        pv = prov(e)
        if not pv:
            return "not recorded"
        return f"{pv.get('git_commit', 'unknown')}{' (edited)' if pv.get('git_dirty') else ''}"

    def mp(e):
        f = e.get("face") or {}
        return f"{f.get('mp_model')} · mediapipe {f.get('mp_version')}" if f.get("mp_model") else "not recorded"

    def swift(e):
        v = pkg("outcomes", "swift-f0")(e)
        return v if v == "not recorded" else f"{v} · onnxruntime {pkg('outcomes', 'onnxruntime')(e)}"

    out = ("#### Provenance\n\n| | Before | After |\n|---|---|---|\n"
           + row("Pipeline epoch", lambda e: str(prov(e).get("pipeline_epoch") or "not recorded"))
           + row("Code version", code)
           + row("OpenFace (face AUs)", pkg("face", "openface-test"))
           + row("MediaPipe (brow geometry)", mp)
           + row("openSMILE (voice)", pkg("outcomes", "opensmile"))
           + row("SwiftF0 (second pitch tracker)", swift)
           + row("Computer", lambda e: (f"{prov(e).get('os')} {prov(e).get('arch')}" if prov(e) else "not recorded")))
    return out + f"\nScoring: {s2['scoring_version']} (one vote per channel; computed now, from the saved numbers).\n\n"


V1_TITLE = "Previous scoring (v1): superseded by the verdicts above, not a result"
_V1_TWO_SIDED = {"f0_var", "loudness", "shimmer", "hnr"}  # v1 kinds v2 reads as two-sided descriptors
_V1_TO_V2 = {"f0_mean": "voice", "tension": "face"}         # v1 kinds that are v2's scored markers


def _v1_in_v2(sig, s2) -> str:
    """How scoring v2 reads the row a v1 signal stands for (the last column of the v1 table)."""
    if sig["kind"] in _V1_TWO_SIDED:
        return "two-sided descriptor, not read as calmer or not"
    c = s2["channels"].get(_V1_TO_V2.get(sig["kind"], ""))
    return f"{c['label']}: {_V2_VERDICT_WORDS.get(c['verdict'], c['verdict'])}" if c else "not scored"


def _v1_md(b, p, s2) -> str:
    """The previous (v1) scoring — five voice features + face tension as six votes — kept, at the
    researcher's request, for comparison while the study moves to v2. It is NOT a result: titled
    superseded, no bold tally, and each row's v1 label ("toward" / "within" / "away") is shown as
    v1's OLD label next to how v2 reads that row. v2 reads four of the six (pitch variability,
    loudness, shimmer, HNR) as two-sided descriptors with no calmer direction, so their v1
    "toward" is never presented as a verdict. Not used for anything above."""
    signals = _convergence_signals(b, p)
    objective = [s for s in signals if s["status"] != "na"]
    toward = sum(s["status"] == "green" for s in objective)
    away = sum(s["status"] == "amber" for s in objective)
    within = sum(s["status"] == "gray" for s in objective)
    out = (f"#### {V1_TITLE}\n\n"
           "Kept only to compare the two scorings during the transition. v1 counted six rows as votes "
           "for \"calmer\"; v2 scores one marker per channel (brow/forehead composite, pitch) and reads "
           "pitch variability, loudness, shimmer and HNR as two-sided descriptors, so v1's labels for "
           "those four are not verdicts.\n\n")
    if objective:
        out += (f"v1's old tally: {toward} of {len(objective)} rows labelled \"toward\" "
                f"({away} \"away\", {within} \"within\").\n\n")
    else:
        out += "No v1 rows were measurable this session.\n\n"
    qc = qc_notes(b, p)
    qc_channels = {n["channel"] for n in qc}
    out += "| v1 row | Change | v1's old label | Read in v2 as |\n|---|---|---|---|\n"
    for s in signals:
        if s["status"] == "na":
            out += f"| {s['label']} | {s['note'] or 'n/a'} | n/a | {_v1_in_v2(s, s2)} |\n"
        else:
            flag = (" *" if s["note"] else "") + (" ⚠" if _signal_channel(s) in qc_channels else "")
            out += (f"| {s['label']} | {s['fmt'].format(s['delta'])}{s['unit']}{flag} | "
                    f"{_STATUS_DOT[s['status']]} | {_v1_in_v2(s, s2)} |\n")
    if qc:
        out += "\nv1 QC notes (context for the rows marked ⚠; they change no status or count):\n\n"
        out += "".join(f"- {n['channel'].title()}: {n['text']}\n" for n in qc)
    return out + "\n"


_FACE_SIGNAL_KINDS = {"tension", "face_score"}


def _signal_channel(sig) -> str:
    """'face' or 'voice' for a convergence signal (matches qc_notes' channel names)."""
    return "face" if sig["kind"] in _FACE_SIGNAL_KINDS else "voice"


def reset_session(bl_sil=None, bl_rdg=None, po_sil=None, po_rdg=None):
    # Purge any recorded-but-unanalyzed clips so raw biometric video/audio is not left on
    # disk when the operator resets between participants (PHI: only the numbers persist).
    for clip in (bl_sil, bl_rdg, po_sil, po_rdg):
        _purge_clip(clip)
    # Also sweep orphaned temp media (e.g. an extracted WAV stranded by a killed/interrupted
    # analysis): "Reset session" is the operator's between-participant cleanup, so it should
    # give the same crash-safety guarantee as launch — not wait until the next relaunch.
    sweep_gradio_temp()
    # session, bl_out, po_out, chart, bl_silent, bl_reading, po_silent, po_reading,
    # report_md (below the chart), report_head (above it: the placeholder)
    return ({}, "", "", empty_plot(), None, None, None, None, "", UI.REPORT_PLACEHOLDER_MD)


# ─────────────────────────── UI ───────────────────────────


def build_ui():
    """Page shell (top → bottom): header (with the version) · Step 1 participant · Step 2
    before/after cards · Step 3 results · closed "How this works" · closed "About this install".
    Copy lives in ui_shell.py; layout hooks are the ease-* elem_id / elem_classes styled in
    static/ease.css.

    Behaviour is unchanged: the four upload-only, pass-through gr.Video slots, the participant
    gate (inside do_analyze), and the same fn / inputs / outputs on every .click / .upload
    (Generate report now reads only the session: the details checkbox is gone). The only
    additions are chained, private .then() calls that refresh each card's status line.
    Each card keeps a small `pending` State: an upload records which result entry was current,
    and the Analyze refresher only drops "new clip not analyzed yet" once do_analyze has really
    replaced that entry (a refused or failed Analyze leaves it; after a failed one it reads the
    card's slots too, and says the clips were deleted and must be uploaded again). The Analyze
    buttons go through analyze_card(), which refuses a slot whose clip is already gone (a click
    before the slots were emptied) and otherwise calls do_analyze. Likewise Generate report records
    which results the report was built from (`report_basis`), and after each Analyze a stale
    report's headline, table and details give way to one line. Last in each Analyze chain, the
    card's upload slots are emptied of every clip do_analyze deleted (UI.clip_deleted), so the
    page shows what is on disk; a refused Analyze deletes nothing and keeps its uploads.

    The report's details section opens with its own ▶ toggle (closed when generated); there is
    no separate checkbox that re-renders the report open.
    """
    with gr.Blocks(title=UI.PAGE_TITLE) as demo:
        gr.HTML(UI.header_html(APP_VERSION), elem_id="ease-header")

        session = gr.State({})

        # ── Step 1 · Participant ──
        with gr.Column(elem_id="ease-step-participant", elem_classes=["ease-step"]):
            gr.Markdown(f"## {UI.STEP_TITLES['participant']}", elem_classes=["ease-step-title"])
            # No sticky default, so one participant's ID can't silently carry over to the next.
            participant_box = gr.Textbox(
                value="", label=UI.PARTICIPANT_LABEL, placeholder=UI.PARTICIPANT_PLACEHOLDER,
                info=UI.PARTICIPANT_INFO, elem_id="ease-participant",
            )
            # saved results for this ID (a refresh or a restart between before and after)
            saved_notice = gr.HTML("", visible=False, elem_id="ease-saved-notice",
                                   elem_classes=["ease-saved-notice"])
            load_btn = gr.Button(UI.LOAD_SAVED_LABEL, variant="secondary", size="sm", visible=False,
                                 elem_id="ease-load-saved")

        def _clip(kind, elem_id):
            # sources=["upload"] + format=None => Gradio returns the uploaded file untouched (no
            # server-side ffmpeg re-encode). Participants record in the laptop's built-in camera
            # app; we only ingest and analyze. cv2 (face) + ffmpeg (voice->16 kHz PCM) read
            # .mov/.mp4/.webm directly. `height` only keeps the drop zone compact.
            return gr.Video(sources=["upload"], include_audio=True, format=None,
                            label=UI.CLIP_LABELS[kind], height=UI.CLIP_SLOT_HEIGHT,
                            elem_id=elem_id, elem_classes=["ease-clip"])

        def _card(label, side):
            """One timepoint card: title, two upload slots, Analyze, status line, details."""
            with gr.Column(min_width=320, elem_id=f"ease-card-{side}", elem_classes=["ease-card"]):
                gr.Markdown(f"### {UI.CARD_TITLES[label]}", elem_classes=["ease-card-title"])
                silent = _clip("silent", f"ease-{side}-silent")
                reading = _clip("reading", f"ease-{side}-reading")
                btn = gr.Button(UI.ANALYZE_LABELS[label], variant="primary",
                                elem_id=f"ease-{side}-analyze", elem_classes=["ease-analyze"])
                status = gr.HTML(UI.card_status_html({}, label),
                                 elem_id=f"ease-{side}-status", elem_classes=["ease-card-status"])
                # do_analyze's message (warnings, per-channel numbers) lands here.
                out = gr.Markdown("", elem_id=f"ease-{side}-detail",
                                  elem_classes=["ease-report", "ease-card-detail"])
            return silent, reading, btn, status, out

        # ── Step 2 · Recordings ──
        with gr.Column(elem_id="ease-step-recordings", elem_classes=["ease-step"]):
            gr.Markdown(f"## {UI.STEP_TITLES['recordings']}", elem_classes=["ease-step-title"])
            with gr.Row(elem_id="ease-cards"):
                bl_silent, bl_reading, bl_btn, bl_status, bl_out = _card("baseline", "before")
                po_silent, po_reading, po_btn, po_status, po_out = _card("post", "after")

        # ── Step 3 · Results ──
        with gr.Column(elem_id="ease-step-results", elem_classes=["ease-step"]):
            gr.Markdown(f"## {UI.STEP_TITLES['results']}", elem_classes=["ease-step-title"])
            with gr.Row(elem_id="ease-results-actions"):
                report_btn = gr.Button(UI.REPORT_BUTTON, variant="primary", scale=0, min_width=200,
                                       elem_id="ease-generate")
                download_btn = gr.DownloadButton(UI.DOWNLOAD_BUTTON, variant="secondary", scale=0,
                                                 min_width=160, elem_id="ease-download")
            gr.Markdown(UI.CSV_NOTE, elem_classes=["ease-note"])
            # Report area, in the spec's reading order: quality banner + one headline line per
            # channel (report_head) → the change chart → one table, the closed details section
            # (its own ▶ toggle opens it) and the caveat (report_md).
            with gr.Column(elem_id="ease-report-area", elem_classes=["ease-report-area"]):
                report_head = gr.Markdown(UI.REPORT_PLACEHOLDER_MD, elem_id="ease-report-head",
                                          elem_classes=["ease-report"])
                # No visible label: Gradio draws it as a badge over the image's top-left corner,
                # on top of the chart's own first title. alt_text keeps the accessible name.
                # download + fullscreen only: "share" posts to Hugging Face, meaningless (and
                # unwanted) for a local research tool
                circumplex_img = gr.Image(label=UI.CHART_LABEL, show_label=False,
                                          alt_text=UI.CHART_LABEL, value=empty_plot(),
                                          buttons=["download", "fullscreen"],
                                          elem_id="ease-report-chart",
                                          elem_classes=["ease-report-chart"])
                report_md = gr.Markdown("", elem_id="ease-report-md", elem_classes=["ease-report"])
            with gr.Row(elem_id="ease-reset-row"):
                gr.Markdown(UI.RESET_NOTE, elem_classes=["ease-note"])
                reset_btn = gr.Button(UI.RESET_BUTTON, variant="secondary", size="sm", scale=0,
                                      min_width=140, elem_id="ease-reset")

        with gr.Accordion(UI.HOW_IT_WORKS_TITLE, open=False, elem_id="ease-how",
                          elem_classes=["ease-accordion"]):
            gr.Markdown(UI.HOW_IT_WORKS_MD, elem_classes=["ease-how-body"])

        # Version, pipeline epoch and install fingerprint (read once, here: an update is refused
        # while EASE is open, so the install report cannot change under a running page).
        with gr.Accordion(UI.ABOUT_TITLE, open=False, elem_id="ease-about",
                          elem_classes=["ease-accordion"]):
            gr.HTML(UI.about_html(APP_VERSION, PIPELINE_EPOCH, INSTALL_REPORT),
                    elem_id="ease-about-body", elem_classes=["ease-about-body"])

        # Status-line refreshers (UI only: read the session state, never analyze or save).
        bl_pending, po_pending = gr.State(None), gr.State(None)
        # Which results the report on screen was built from (UI.report_basis). An Analyze that
        # replaces either one blanks the report's headline, table and details with one line (its
        # chart is already reset by do_analyze), so stale verdicts never sit next to fresh cards.
        report_basis = gr.State(None)

        def _report_after_analyze(s, basis):
            if UI.report_is_stale(s, basis):
                return UI.REPORT_STALE_MD, "", None
            return gr.skip(), gr.skip(), gr.skip()

        def _after_upload(label):
            return lambda s: UI.status_after_upload(s, label)

        def _after_analyze(label):
            # also reads the card's two slots (before they are emptied): a clip gone from disk after
            # a failed Analyze means "upload the clips again", not "new clip not analyzed yet"
            return lambda s, pending, sil, rdg: UI.status_after_analyze(s, label, pending, (sil, rdg))

        def _clear_deleted_clips(silent, reading):
            # do_analyze deletes the clips it analyzed (also when it fails partway); a refused
            # Analyze (no Participant ID) deletes nothing. Empty exactly the slots whose clip is
            # gone from disk, so the page matches "clips are deleted after analysis" and a
            # refused Analyze can be retried with the same uploads.
            return tuple(None if UI.clip_deleted(c) else gr.skip() for c in (silent, reading))

        _quiet = {"show_progress": "hidden", "api_visibility": "private"}

        # On upload, losslessly remux non-previewable containers (e.g. camera-app .mov) to
        # .mp4 so the in-app preview works and a clean file reaches Analyze (no re-encode).
        for _vid, _status, _pending, _label in ((bl_silent, bl_status, bl_pending, "baseline"),
                                                (bl_reading, bl_status, bl_pending, "baseline"),
                                                (po_silent, po_status, po_pending, "post"),
                                                (po_reading, po_status, po_pending, "post")):
            _vid.upload(_ensure_previewable, inputs=[_vid], outputs=[_vid]).then(
                _after_upload(_label), inputs=[session], outputs=[_status, _pending], **_quiet)

        # --- wire callbacks (unchanged routing: silent->face, description->voice) ---
        def _analyze_live(label):
            # a real generator function, so Gradio streams it (the card's status line is the
            # progress: show_progress hidden, no spinner over the message or the chart)
            def run(sil, rdg, pid, s):
                yield from analyze_card_page(sil, rdg, pid, label, s)
            return run

        def _offer(pid, s):
            note, btn = saved_results_offer(pid, s)
            return gr.update(value=note, visible=bool(note)), btn

        def _load(pid, s):
            out = list(load_saved_results(pid, s))
            out[5] = gr.update(value=out[5], visible=bool(out[5]))
            return tuple(out)

        _lockable = [bl_btn, po_btn, reset_btn]
        for _btn, _label, _sil, _rdg, _out, _status, _pend in (
                (bl_btn, "baseline", bl_silent, bl_reading, bl_out, bl_status, bl_pending),
                (po_btn, "post", po_silent, po_reading, po_out, po_status, po_pending)):
            _btn.click(
                _analyze_live(_label),
                inputs=[_sil, _rdg, participant_box, session],
                outputs=[session, _out, circumplex_img, _status, *_lockable],
                show_progress="hidden",
            ).then(_after_analyze(_label), inputs=[session, _pend, _sil, _rdg],
                   outputs=[_status, _pend],
                   **_quiet).then(_report_after_analyze, inputs=[session, report_basis],
                                  outputs=[report_head, report_md, report_basis], **_quiet).then(
                _clear_deleted_clips, inputs=[_sil, _rdg], outputs=[_sil, _rdg], **_quiet).then(
                _offer, inputs=[participant_box, session], outputs=[saved_notice, load_btn], **_quiet).then(
                unlock_buttons, outputs=_lockable, **_quiet)   # last: after the used clips are cleared

        # the ID typed → saved results for it on this computer; Load → into the session
        participant_box.change(_offer, inputs=[participant_box, session],
                               outputs=[saved_notice, load_btn], **_quiet)
        load_btn.click(_load, inputs=[participant_box, session],
                       outputs=[session, bl_out, po_out, bl_status, po_status, saved_notice, load_btn,
                                bl_pending, po_pending], **_quiet).then(
            _report_after_analyze, inputs=[session, report_basis],
            outputs=[report_head, report_md, report_basis], **_quiet)
        # report_view's details start closed (show_details=False); the report's own ▶ opens them
        report_btn.click(report_view, inputs=[session],
                         outputs=[report_head, circumplex_img, report_md]).then(
            UI.report_basis, inputs=[session], outputs=[report_basis], **_quiet)
        download_btn.click(export_csv, inputs=[session], outputs=[download_btn])
        reset_btn.click(
            reset_session,
            inputs=[bl_silent, bl_reading, po_silent, po_reading],
            outputs=[session, bl_out, po_out, circumplex_img,
                     bl_silent, bl_reading, po_silent, po_reading, report_md, report_head],
        ).then(lambda s: (UI.card_status_html(s, "baseline"), UI.card_status_html(s, "post"), None, None, None),
               inputs=[session], outputs=[bl_status, po_status, bl_pending, po_pending, report_basis], **_quiet)
    return demo


if __name__ == "__main__":
    try:
        port = UI.launch_port()  # EASE_PORT overrides the default 7860 (e.g. for a preview copy)
    except ValueError as e:
        sys.exit(str(e))
    if STOP_WITH_MANAGER and sys.stdin is not None:
        try:
            threading.Thread(target=_exit_when_manager_gone, args=(sys.stdin.fileno(),),
                             name="ease-stop-with-manager", daemon=True).start()
        except (OSError, ValueError):  # no usable stdin: the manager still stops the app itself
            pass
    sweep_gradio_temp(at_launch=True)  # clear any clips / frames left from a previous run before starting
    run_provenance()     # collect + cache provenance once at startup (never per analysis)
    demo = build_ui()
    # no browser tab of its own when the EASE manager started it: `start` opens the app window
    demo.launch(server_name="127.0.0.1", server_port=port, theme=EASE_THEME, css=_EASE_CSS,
                allowed_paths=[str(EXPORTS_DIR)],  # Download CSV: the file is in the results folder
                head=_FORCE_LIGHT_HEAD, show_error=True, inbrowser=UI.launch_inbrowser(),
                i18n=gr.I18n(en=UI.UPLOAD_TEXT_EN))  # sentence-case upload box text
