"""Pure analysis + comparison logic for the local-vs-Zoom capture-quality validation.

Reuses the clinical EASE channels (app.analyze_face_video / extract_audio_16k /
run_outcomes) so the test measures the SAME pipeline the study uses. No UI; importable
and testable. This is a removable test scaffold — see
docs/superpowers/specs/2026-06-17-ease-local-vs-zoom-capture-validation-design.md.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

import app

# Face AUs + derived scores shown in the comparison (order = table row order).
FACE_FIELDS = ["AU01", "AU04", "AU06", "AU09", "AU12", "duchenne", "tension_au", "face_score"]
# eGeMAPS named features shown in the comparison.
VOICE_FIELDS = ["F0_mean_semitone", "F0_variability", "loudness_mean",
                "shimmer_dB", "HNR_dB", "jitter", "vocal_arousal_index"]


def _kbps(v):
    """A bit_rate string (bits/sec) → kbps int, or None if missing / non-numeric."""
    try:
        return round(int(v) / 1000)
    except (TypeError, ValueError):
        return None


def probe_video(path) -> dict:
    """Actual captured VIDEO stats via ffprobe — the ground truth for "is this high
    quality": resolution, frame rate, bitrate, codec. Values are None when ffprobe is
    unavailable or the file has no video stream (never raises).

    Bitrate degrades gracefully through three sources: the video STREAM's own bitrate
    (present for mp4/h264), else the file's OVERALL bitrate (format), else a size÷duration
    estimate — because many webm/VP8·VP9 recordings (the local passthrough clips) carry no
    per-stream bitrate, which otherwise left the local column blank."""
    out = {"width": None, "height": None, "fps": None, "vbitrate_kbps": None, "vcodec": None}
    if not path or not app.FFPROBE:
        return out
    try:
        r = subprocess.run(
            [app.FFPROBE, "-v", "error", "-select_streams", "v:0", "-of", "json",
             "-show_entries",
             "stream=width,height,avg_frame_rate,bit_rate,codec_name:format=bit_rate,duration",
             str(path)], capture_output=True, timeout=30)
        data = json.loads(r.stdout or b"{}")
        streams = data.get("streams") or []
        fmt = data.get("format") or {}
        if streams:
            s = streams[0]
            out["width"], out["height"] = s.get("width"), s.get("height")
            out["vcodec"] = s.get("codec_name")
            num, _, den = (s.get("avg_frame_rate") or "0/0").partition("/")
            try:
                out["fps"] = round(float(num) / float(den), 1) if float(den) else None
            except (ValueError, ZeroDivisionError):
                out["fps"] = None
            br = _kbps(s.get("bit_rate")) or _kbps(fmt.get("bit_rate"))
            if br is None:  # last resort: file size ÷ duration (overall bitrate estimate)
                try:
                    dur = float(fmt.get("duration"))
                    br = round(os.path.getsize(path) * 8 / dur / 1000) if dur > 0 else None
                except (TypeError, ValueError, ZeroDivisionError, OSError):
                    br = None
            out["vbitrate_kbps"] = br
    except Exception:  # noqa: BLE001 — degrade to None
        pass
    return out


def analyze_video(path: str | None) -> dict:
    """Run ONE video through the EASE face + voice channels (identical to the clinical
    capture). The extracted 16 kHz WAV is deleted after analysis; the SOURCE video is left
    in place (test recordings are retained so the comparison can be re-run)."""
    absent = {"face_detected": False, "n_frames": 0, "audio_present": False,
              "duration_s": None, "sample_rate_hz": None,
              "width": None, "height": None, "fps": None,
              "vbitrate_kbps": None, "vcodec": None}
    if not path:
        return {"video": None, "face": None, "voice": None,
                "voice_error": "no video", "meta": dict(absent)}

    face = app.analyze_face_video(path)
    audio_present = bool(app.has_audio_stream(path))
    voice, voice_error = None, None
    if audio_present:
        wav = app.extract_audio_16k(path)
        try:
            outcomes = app.run_outcomes(wav)
            voice = outcomes.get("voice")
            voice_error = outcomes.get("error")
        finally:
            if wav is not None:
                Path(wav).unlink(missing_ok=True)
    else:
        voice_error = "no audio track"

    meta = {
        "face_detected": face is not None,
        "n_frames": int(face.get("n_frames", 0)) if face else 0,
        "audio_present": audio_present,
        "duration_s": (voice or {}).get("duration_s"),
        "sample_rate_hz": (voice or {}).get("sample_rate_hz"),
        **probe_video(path),
    }
    return {"video": path, "face": face, "voice": voice,
            "voice_error": voice_error, "meta": meta}


def _fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "n/a"


def _row(label: str, lv, zv) -> tuple:
    """One comparison row: (label, local, zoom, Δ, %Δ). n/a where a value is missing;
    %Δ is n/a when the local value is 0 (no meaningful percentage)."""
    num = (isinstance(lv, (int, float)) and not isinstance(lv, bool)
           and isinstance(zv, (int, float)) and not isinstance(zv, bool))
    if num:
        d = zv - lv
        pct = (d / abs(lv) * 100.0) if lv != 0 else None
        return (label, _fmt(lv), _fmt(zv), f"{d:+.3f}",
                f"{pct:+.1f}%" if pct is not None else "n/a")
    return (label, _fmt(lv), _fmt(zv), "n/a", "n/a")


def build_comparison(local: dict, zoom: dict) -> tuple[str, list]:
    """Neutral Local-vs-Zoom table (markdown) + raw rows. Measures how much Zoom CHANGES
    each value vs local capture — not whether a value is good or bad."""
    lf, zf = local.get("face") or {}, zoom.get("face") or {}
    lv, zv = local.get("voice") or {}, zoom.get("voice") or {}
    lm, zm = local["meta"], zoom["meta"]

    face_rows = [_row(f, lf.get(f), zf.get(f)) for f in FACE_FIELDS]
    voice_rows = [_row(f, lv.get(f), zv.get(f)) for f in VOICE_FIELDS]
    rows = face_rows + voice_rows

    # headline: biggest movers (by |%Δ|)
    movers = []
    for (label, _l, _z, _d, pct) in rows:
        if pct.endswith("%"):
            try:
                movers.append((abs(float(pct.rstrip("%"))), label, pct))
            except ValueError:
                pass
    movers.sort(reverse=True)
    top = ", ".join(f"{lbl} {p}" for _a, lbl, p in movers[:3]) or "none measurable"

    # dramatic failure modes
    flags = []
    if lm["face_detected"] and not zm["face_detected"]:
        flags.append("🚩 **Zoom BROKE face detection** — local found a face, Zoom did not.")
    elif lm["n_frames"] and zm["n_frames"] and zm["n_frames"] < 0.5 * lm["n_frames"]:
        flags.append(f"🚩 Zoom usable frames dropped {lm['n_frames']}→{zm['n_frames']}.")
    if lm["audio_present"] and not zm["audio_present"]:
        flags.append("🚩 **Zoom dropped the audio track.**")

    md = ["## Local vs Zoom — capture-method comparison\n",
          f"**Biggest changes:** {top}\n"]
    md += [f"{f}\n" for f in flags]
    def _res(m):
        return f"{m.get('width')}×{m.get('height')}" if m.get("width") and m.get("height") else "n/a"

    md += ["\n### Meta\n| | Local | Zoom |\n|---|---|---|",
           f"| **resolution** | **{_res(lm)}** | **{_res(zm)}** |",
           f"| frame rate (fps) | {_fmt(lm.get('fps'))} | {_fmt(zm.get('fps'))} |",
           f"| bitrate (kbps) | {lm.get('vbitrate_kbps') or 'n/a'} | {zm.get('vbitrate_kbps') or 'n/a'} |",
           f"| video codec | {lm.get('vcodec') or 'n/a'} | {zm.get('vcodec') or 'n/a'} |",
           f"| face detected | {lm['face_detected']} | {zm['face_detected']} |",
           f"| usable frames | {lm['n_frames']} | {zm['n_frames']} |",
           f"| audio present | {lm['audio_present']} | {zm['audio_present']} |",
           f"| duration (s) | {_fmt(lm['duration_s'])} | {_fmt(zm['duration_s'])} |",
           f"| audio sample rate (Hz) | {lm['sample_rate_hz'] or 'n/a'} | {zm['sample_rate_hz'] or 'n/a'} |"]

    def _section(title, rs):
        out = [f"\n### {title}\n| feature | Local | Zoom | Δ | %Δ |", "|---|---|---|---|---|"]
        out += [f"| {label} | {l} | {z} | {d} | {pct} |" for (label, l, z, d, pct) in rs]
        return out

    md += _section("Face (OpenFace AUs)", face_rows)
    md += _section("Voice (eGeMAPS)", voice_rows)
    md.append("\n*Neutral readout — a large %Δ means Zoom materially changes that "
              "measurement vs local capture. Repeat takes (e.g. 3 local + 3 Zoom) to "
              "separate the Zoom effect from take-to-take variation.*")
    return "\n".join(md), rows


# ── CSV persistence (one row per Local-vs-Zoom comparison; spreadsheet-ready) ──

# Meta columns logged per side, then per feature we log local/zoom/delta/pct.
_META_FIELDS = ["width", "height", "fps", "vbitrate_kbps", "vcodec",
                "face_detected", "n_frames", "audio_present", "duration_s", "sample_rate_hz"]


def _raw(lv, zv):
    """Raw (not display-formatted) local, zoom, Δ, %Δ. Δ/%Δ are None when either value is
    non-numeric; %Δ is None when local==0. None → empty cell in the CSV."""
    num = (isinstance(lv, (int, float)) and not isinstance(lv, bool)
           and isinstance(zv, (int, float)) and not isinstance(zv, bool))
    if num:
        d = zv - lv
        pct = (d / abs(lv) * 100.0) if lv != 0 else None
        return lv, zv, d, pct
    return lv, zv, None, None


def comparison_row(local: dict, zoom: dict, note: str = "", timestamp: str = "") -> dict:
    """Flatten one comparison into a single CSV row of RAW values (numbers, not the
    display strings): timestamp, note, per-side meta, then local/zoom/delta/pct for every
    face AU and eGeMAPS feature. Pure — the timestamp is passed in by the caller."""
    lf, zf = local.get("face") or {}, zoom.get("face") or {}
    lv, zv = local.get("voice") or {}, zoom.get("voice") or {}
    lm, zm = local["meta"], zoom["meta"]
    row: dict = {"timestamp": timestamp, "note": note}
    for k in _META_FIELDS:
        row[f"local_{k}"] = lm.get(k)
        row[f"zoom_{k}"] = zm.get(k)
    for f in FACE_FIELDS:
        l, z, d, p = _raw(lf.get(f), zf.get(f))
        row[f"local_{f}"], row[f"zoom_{f}"], row[f"delta_{f}"], row[f"pct_{f}"] = l, z, d, p
    for f in VOICE_FIELDS:
        l, z, d, p = _raw(lv.get(f), zv.get(f))
        row[f"local_{f}"], row[f"zoom_{f}"], row[f"delta_{f}"], row[f"pct_{f}"] = l, z, d, p
    return row


def append_csv_row(row: dict, path) -> int:
    """Append one row to the comparison CSV (append-only; writes the header if the file is
    new). Returns the total number of DATA rows after the append."""
    path = Path(path)
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    with path.open(newline="", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)  # minus the header line
