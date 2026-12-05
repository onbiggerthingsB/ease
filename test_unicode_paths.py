#!/usr/bin/env python3
"""Clips under a folder whose name has letters such as Á, Í or Ł (a Windows profile folder).

  • Decoding: text=True decodes a subprocess's output with the locale's code page — on Windows the
    ANSI one (cp1252). ffmpeg echoes the clip path back in UTF-8, so for such a folder
    extract_audio_16k raised UnicodeDecodeError inside subprocess.run, its except swallowed it,
    and the voice channel was silently lost. Every subprocess call in app.py and in the bridges it
    runs (face_bridge, face_geometry, outcomes_bridge, voice_features) whose output is read as
    text must decode as encoding="utf-8", errors="replace" — never text=True / universal_newlines
    (checked on the source). Then the real thing, simulated here: the app runs in a child Python
    whose locale is ASCII (LC_ALL=C, no UTF-8 mode, no locale coercion), which fails on every byte
    outside it just as cp1252 fails on the bytes 0x81 / 0x8D in Á / Í / Ł. In that child a plain
    text=True ffmpeg call on the clip raises UnicodeDecodeError (the simulation reproduces the bug), and
    has_audio_stream / extract_audio_16k / mean_volume_db / probe_sample_rate all work; the WAV is
    byte-identical to the one extracted from an ASCII-named copy of the clip in this process.
  • Unopenable clip: the real face bridge on a clip OpenCV cannot open (junk bytes, in that same
    folder) → run_face_bridge and analyze_face_video return the backend-error sentinel
    (ClipOpenError, no path in it), never None ("no face"). test_face.py simulates the Windows
    case (cv2.VideoCapture that never opens) inside .venv-face.

Every file here is in a throwaway temp dir (the clip is built from samples/); app.TMP_DIR is
patched to one too, and the child gets its own EASE_TEMP_DIR.

Run:  .venv/bin/python test_unicode_paths.py     (exit 0 = PASS, 1 = FAIL)
"""
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import app

HERE = Path(__file__).resolve().parent
SOURCES = ("app.py", "face_bridge.py", "face_geometry.py", "outcomes_bridge.py", "voice_features.py")
SUBPROCESS_FNS = {"run", "Popen", "call", "check_call", "check_output"}
FOLDER = "Profil Á Í Ł"  # each has a UTF-8 byte cp1252 cannot decode (0x81 / 0x8D)

# Runs in the ASCII-locale child (cwd = this folder, so `import app` works). Prints one JSON line.
CHILD = r'''
import hashlib, json, locale, subprocess, sys
import app
clip = sys.argv[1]
out = {"encoding": locale.getpreferredencoding(False), "utf8_mode": sys.flags.utf8_mode}
try:
    subprocess.run([app.FFMPEG, "-i", clip, "-f", "null", "-"], capture_output=True, text=True, timeout=60)
    out["old_text_true"] = "ok"
except UnicodeDecodeError:
    out["old_text_true"] = "UnicodeDecodeError"
out["has_audio"] = app.has_audio_stream(clip)
wav = app.extract_audio_16k(clip)
out["wav_sha256"] = hashlib.sha256(wav.read_bytes()).hexdigest() if wav else None
if wav:
    wav.unlink()
out["mean_volume_db"] = app.mean_volume_db(clip)
out["sample_rate"] = app.probe_sample_rate(clip)
print(json.dumps(out))
'''


def _decoding_calls(path: Path) -> list:
    """[(line, problem)] for each subprocess call that decodes its output any other way than
    encoding="utf-8", errors="replace"."""
    bad = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in SUBPROCESS_FNS and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "subprocess"):
            continue
        kw = {k.arg: k.value for k in node.keywords if k.arg}
        for flag in ("text", "universal_newlines"):
            if flag in kw and not (isinstance(kw[flag], ast.Constant) and not kw[flag].value):
                bad.append((node.lineno, f"{flag}= (decodes with the locale code page)"))
        if "encoding" in kw or "errors" in kw:
            enc, err = kw.get("encoding"), kw.get("errors")
            if not (isinstance(enc, ast.Constant) and enc.value == "utf-8"
                    and isinstance(err, ast.Constant) and err.value == "replace"):
                bad.append((node.lineno, "encoding/errors other than utf-8 / replace"))
    return bad


def source_checks() -> list:
    checks = []
    for name in SOURCES:
        bad = _decoding_calls(HERE / name)
        checks.append((f"{name}: every subprocess call that reads text decodes as utf-8 / replace {bad or ''}",
                       not bad))
    return checks


def _mkclip(out: Path) -> bool:
    r = subprocess.run([app.FFMPEG, "-y", "-loglevel", "error", "-loop", "1", "-i", str(HERE / "samples" / "sample_face.jpg"),
                        "-i", str(HERE / "samples" / "pre_speech.wav"), "-map", "0:v", "-map", "1:a",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30", "-t", "4",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:a", "aac", str(out)],
                       capture_output=True, timeout=120)
    return r.returncode == 0 and out.is_file()


def audio_checks(root: Path) -> list:
    if not app.AUDIO_OK:
        return [("ffmpeg / ffprobe on PATH", False)]
    folder = root / FOLDER
    folder.mkdir()
    clip, ascii_clip = folder / "clip.mp4", root / "ascii" / "clip.mp4"
    ascii_clip.parent.mkdir()
    if not _mkclip(clip):
        return [("AV fixture built under the non-ASCII folder", False)]
    ascii_clip.write_bytes(clip.read_bytes())

    saved = app.TMP_DIR
    try:
        app.TMP_DIR = root / "webapp"
        app.TMP_DIR.mkdir()
        wav = app.extract_audio_16k(str(ascii_clip))
        want = hashlib.sha256(wav.read_bytes()).hexdigest() if wav else None
        if wav:
            wav.unlink()
    finally:
        app.TMP_DIR = saved

    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHONUTF8", "PYTHONIOENCODING"))}
    env.update(LC_ALL="C", LANG="C", PYTHONCOERCECLOCALE="0", PYTHONUTF8="0",
               EASE_TEMP_DIR=str(root / "child temp"))
    (root / "child temp").mkdir()
    r = subprocess.run([sys.executable, "-X", "utf8=0", "-c", CHILD, str(clip)], cwd=HERE, env=env,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    try:
        got = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        print(r.stdout[-1500:], r.stderr[-1500:])
        return [("ASCII-locale child ran and reported", False)]
    print(f"\n  ASCII-locale child: {got}")
    return [
        ("child decodes with an ASCII locale (fails on bytes outside it, as cp1252 does on Á / Í / Ł; "
         "on Windows it is the ANSI code page itself)",
         (got["encoding"].replace("-", "").upper() in ("USASCII", "ASCII", "ANSI_X3.41968")
          or (os.name == "nt" and got["encoding"].lower().startswith("cp125"))) and got["utf8_mode"] == 0),
        ("…where a plain text=True ffmpeg call on the clip raises UnicodeDecodeError (the bug reproduces)",
         got["old_text_true"] == "UnicodeDecodeError"),
        ("has_audio_stream: True for the clip under 'Profil Á Í Ł'", got["has_audio"] is True),
        ("extract_audio_16k: a WAV (the voice channel is not lost)", got["wav_sha256"] is not None),
        ("…byte-identical to the WAV from an ASCII-named copy of the clip (normal path unchanged)",
         want is not None and got["wav_sha256"] == want),
        ("mean_volume_db: a number", isinstance(got["mean_volume_db"], float)),
        ("probe_sample_rate: the clip's rate (16000 from pre_speech.wav)", got["sample_rate"] == 16000),
    ]


def face_checks(root: Path) -> list:
    if not app.FACE_AVAILABLE:
        return [("face backend (.venv-face / OpenFace) available for the real bridge run", False)]
    folder = root / FOLDER
    folder.mkdir(exist_ok=True)
    junk = folder / "unopenable.mp4"
    junk.write_bytes(b"not a video at all " * 64)
    saved = app.TMP_DIR
    try:
        app.TMP_DIR = root / "face webapp"
        app.TMP_DIR.mkdir()
        alone = app.run_face_bridge(str(junk))
        full = app.analyze_face_video(str(junk))
        left = list(app.TMP_DIR.iterdir())
    finally:
        app.TMP_DIR = saved
    print(f"  real bridge on an unopenable clip: {alone}")
    err = str((alone or {}).get("_backend_error", "")) if isinstance(alone, dict) else ""
    return [
        ("run_face_bridge(unopenable clip) → backend-error sentinel, never None ('no face')",
         isinstance(alone, dict) and err.startswith("ClipOpenError:")),
        ("…no path, folder or file name in the message",
         str(root) not in err and FOLDER not in err and "unopenable" not in err),
        ("analyze_face_video(unopenable clip) → the same sentinel (MediaPipe not run on it)",
         isinstance(full, dict) and set(full) == {"_backend_error"}
         and str(full["_backend_error"]).startswith("ClipOpenError:")),
        ("…bridge JSON and frame folder cleaned up", left == []),
    ]


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        checks = source_checks() + audio_checks(Path(td)) + face_checks(Path(td))

    print("── clips under a non-ASCII folder (UTF-8 decoding · unopenable clip = backend error) ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and bool(passed)
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
