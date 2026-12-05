"""Golden before/after check — guards measurement COMPARABILITY across code changes.

Raw participant clips are deleted right after analysis, so a participant who has already
been run can never be re-processed. A change that silently moves an EXISTING marker
therefore breaks comparability with data already collected. This check pins the current
measurement outputs on a fixed reference input and fails if any existing value moves.

    record once, on the known-good baseline:   .venv/bin/python golden_check.py --record
    check after every change (smoke suite):    .venv/bin/python golden_check.py

Reference inputs (default run = the three synthetic fixtures; portable, committed, no real video):
  • synthetic — samples/sample_face.jpg looped over samples/pre_speech.wav, the same AV fixture
    the smoke suite builds. Every frame is identical and the brow AUs are exactly 0 on it.
  • synthetic · varied — the same face ROTATING ±30° (period 5.3 s, so no two sampled frames
    match) over samples/post_speech.wav, encoded LOSSLESS. Every frame differs and AU01 / AU04 /
    AU09 / tension_au are non-zero, so a tension_au reweighting, a wrong brow
    AU index or a shift in which frames are sampled moves a pinned value. Its reference was
    recorded on the baseline code. Lossless, because a re-encode by another x264 build moves
    these small brow values far more than the code ever should; even so, a ±1-2 LSB decode
    difference (as between platforms) was measured to move its AU means by up to ~1e-3 / ~5 %, so
    a cross-platform run compares it against a wider band (ABS/REL_CROSS_VARIED), still well
    inside the brow-tension noise band (±0.05). On the reference machine it is held to float
    precision like every other reference, which is where code changes are checked.
  • synthetic · mixed — the rotating face on the left half of a double-width canvas over
    samples/pre_speech.wav (lossless), with two grey stretches where no face is visible and one
    stretch where a smaller, mirrored, upright copy of the face sits on the right half. The two
    fixtures above find a face in every sampled frame (det_rate 1); here 7 of the 20 sampled
    frames are grey and 6 hold two faces, so n_frames is 13 (det_rate 0.65) and the AU means mix
    the rotated face with the face the detector ranks first in a two-face frame. It pins the part
    of the sampling loop that runs when a sampled
    frame has no usable face — what is counted, what is skipped — and which detection is
    cropped. Every segment edge sits halfway between two sampled frames. Recorded on the baseline
    code, like the varied fixture, and compared with the same cross-platform band.
  • --clip PATH (optional) — a staff test recording, analyzed IN PLACE (never copied, never
    deleted). Its reference goes to golden/reference_local.json, which is git-ignored.
  • golden/fixture.mp4 — the synthetic fixture built ONCE by _build_fixture and committed, so
    every machine (and every release package) analyses the exact same bytes instead of
    re-encoding with its own ffmpeg. Its reference is golden/reference_fixture.json.
  • golden/fixture_brow.mp4 — the second shipped clip, for the brow markers the static fixture
    cannot see (AU01 / AU04 / AU09 / tension_au are exactly 0 on it): the varied fixture's rotating
    face, but 6 s, 320 px wide and near-lossless (x264 CRF 8, the same High profile as
    fixture.mp4, ~1.5 MB), over samples/post_speech.wav. tension_au, AU01 and AU04 are clearly
    non-zero on it. Built ONCE by _build_brow_fixture and committed, like fixture.mp4; its
    reference is golden/reference_fixture_brow.json (recorded on the Mac). The laptops' gate
    compares it old-vs-new version on the same laptop at every update; the Mac reference is only
    logged at first install (Windows decoding moves these small values by up to ~5 %, see the
    varied fixture above):
        .venv/bin/python golden_check.py --build-brow-fixture   (rebuild the clip + record its reference)
        .venv/bin/python golden_check.py --record-fixture       (re-record BOTH shipped references)

Installer mode (used by ease_manager.gate; measures only, compares nothing):
    python golden_check.py --measure CLIP --json OUT
  writes {"values": {flat key: float}, "provenance": {...}} to OUT, exit 0; the clip is analyzed
  in place and never deleted. Console output in this mode is ASCII-only (Windows pipes are cp1252).

Second pitch tracker (voice.swiftf0_*, SwiftF0 on ONNX Runtime, added 2026-12, exploratory): ONNX
Runtime picks its CPU kernels by processor, so on another machine these values can move in the last
digits and, rarely, one 16 ms frame's voicing can flip (0.016 s of voiced time, a median by a
fraction of that). Across machines (a different platform/ffmpeg here, and ease_manager.gate's
first-install comparisons) they therefore get an absolute floor of ABS_SWIFTF0 on top of the band;
on the same machine they are held to float precision like every other value. No other key's
tolerance changes (_tolerance).

Verdict per value: unchanged ✓ · CHANGED ✗ (breaks comparability) · MISSING ✗ (marker
removed) · NEW + (computed alongside — allowed). Exit 0 = no existing value moved in any
reference. (--record without --clip rewrites ALL THREE synthetic references.)
Calls analyze_face_video / extract_audio_16k / run_outcomes directly — never do_analyze,
which purges its input clip.
"""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import app

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
SAMPLES = HERE / "samples"
REF_SYNTHETIC = GOLDEN / "reference_synthetic.json"
REF_VARIED = GOLDEN / "reference_synthetic_varied.json"
REF_LOCAL = GOLDEN / "reference_local.json"
FIXTURE = GOLDEN / "fixture.mp4"                  # committed copy of _build_fixture's output
REF_FIXTURE = GOLDEN / "reference_fixture.json"   # recorded on the Mac from that exact file
FIXTURE_BROW = GOLDEN / "fixture_brow.mp4"        # committed copy of _build_brow_fixture's output
REF_FIXTURE_BROW = GOLDEN / "reference_fixture_brow.json"  # recorded on the Mac from that exact file

# Same machine + same ffmpeg: outputs are deterministic, so allow only float noise (or 3×
# the run-to-run jitter seen at record time). Different platform/ffmpeg build: video/audio
# decoding can differ slightly, so fall back to a loose band — still far inside every
# marker's noise band (e.g. brow tension ±0.05, F0 ±0.5 st).
ABS_FLOOR, REL_SAME = 1e-9, 1e-7
ABS_CROSS, REL_CROSS = 1e-4, 0.01
ABS_CROSS_VARIED, REL_CROSS_VARIED = 2e-3, 0.05  # varied fixture only (see module docstring)
# Float-representation slack on top of every tolerance (as in ease_manager.gate): 0.0032 - 0.0031
# is 1.0000000000000026e-4 in binary floats, so a value one last digit off at 4 decimals would
# otherwise fail the 1e-4 band it sits exactly on. Relative, and far below every tolerance above.
FLOAT_EPS = 1e-12
# The second pitch tracker's values (see the module docstring): an absolute floor across machines only.
# The same constant is ease_manager.gate.SWIFTF0_ABS_TOL (test_manager_gate checks they agree).
SWIFTF0_KEY_PREFIX = "voice.swiftf0_"
ABS_SWIFTF0 = 0.05
# the varied fixture's motion: angle (radians) = ROT_AMP_RAD * sin(2·pi·t / ROT_PERIOD_S)
ROT_AMP_RAD, ROT_PERIOD_S = 0.52, 5.3
# The mixed fixture: 12 s at 30 fps = 360 frames, so the face bridge samples every 18th frame,
# at t = 0, 0.6, …, 11.4 s; every edge below sits 0.3 s from the nearest sampled frame.
REF_MIXED = GOLDEN / "reference_synthetic_mixed.json"
MIXED_GREY_S = ((2.7, 5.1), (8.7, 10.5))  # all grey, no face: 4 + 3 sampled frames
MIXED_TWO_FACES_S = (5.1, 8.7)            # a second face on the right half: 6 sampled frames
MIXED_SECOND_FACE_SCALE = 0.6             # the second face: mirrored, upright, 60 % size
# The shipped moving-brow fixture: the varied fixture's motion, but 6 s at 30 fps (180 frames, so
# the face bridge samples every 9th frame: 20 frames, all different), 320 px wide, near-lossless
# x264 (CRF 8, standard High profile) so its base64 copy fits a release package easily.
BROW_WIDTH_PX, BROW_SECONDS, BROW_CRF = 320, 6, 8


def _build_fixture(workdir: Path) -> Path:
    """Looped face image + the synthetic speech → the smoke suite's AV fixture (12 s, 30 fps)."""
    out = workdir / "golden_fixture.mp4"
    subprocess.run([app.FFMPEG, "-y", "-loglevel", "error",
                    "-loop", "1", "-i", str(SAMPLES / "sample_face.jpg"),
                    "-i", str(SAMPLES / "pre_speech.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-r", "30", "-t", "12", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                    "-c:a", "aac", str(out)], check=True)
    return out


def _build_varied_fixture(workdir: Path) -> Path:
    """The sample face rotating ±30° over the post-speech audio (12 s, 30 fps, lossless H.264)."""
    out = workdir / "golden_fixture_varied.mp4"
    subprocess.run([app.FFMPEG, "-y", "-loglevel", "error",
                    "-loop", "1", "-i", str(SAMPLES / "sample_face.jpg"),
                    "-i", str(SAMPLES / "post_speech.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p",
                    "-r", "30", "-t", "12",
                    "-vf", (f"scale=trunc(iw/2)*2:trunc(ih/2)*2,"
                            f"rotate={ROT_AMP_RAD}*sin(2*PI*t/{ROT_PERIOD_S}):fillcolor=gray"),
                    "-c:a", "aac", str(out)], check=True)
    return out


def _build_mixed_fixture(workdir: Path) -> Path:
    """The rotating face (left half) with grey no-face stretches and a two-face stretch (a smaller
    mirrored upright face on the right half), over the pre-speech audio (12 s, 30 fps, lossless)."""
    out = workdir / "golden_fixture_mixed.mp4"
    grey = "+".join(f"between(t,{a},{b})" for a, b in MIXED_GREY_S)
    two_a, two_b = MIXED_TWO_FACES_S
    k = MIXED_SECOND_FACE_SCALE
    graph = (f"[0:v]scale=trunc(iw/2)*2:trunc(ih/2)*2,split=2[a][b];"
             f"[a]rotate={ROT_AMP_RAD}*sin(2*PI*t/{ROT_PERIOD_S}):fillcolor=gray,"
             f"pad=2*iw:ih:0:0:gray[base];"
             f"[b]hflip,scale=trunc(iw*{k}/2)*2:trunc(ih*{k}/2)*2[small];"
             f"[base][small]overlay=x=W*3/4-w/2:y=(H-h)/2:enable='between(t,{two_a},{two_b})',"
             f"drawbox=x=0:y=0:w=iw:h=ih:color=gray:t=fill:enable='{grey}'[v]")
    subprocess.run([app.FFMPEG, "-y", "-loglevel", "error",
                    "-framerate", "30", "-loop", "1", "-i", str(SAMPLES / "sample_face.jpg"),
                    "-i", str(SAMPLES / "pre_speech.wav"),
                    "-filter_complex", graph, "-map", "[v]", "-map", "1:a",
                    "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-r", "30", "-t", "12",
                    "-c:a", "aac", str(out)], check=True)
    return out


def _build_brow_fixture(workdir: Path) -> Path:
    """The varied fixture's rotating face, short and small, over the post-speech audio (6 s, 30 fps,
    320 px wide, near-lossless High-profile H.264) → golden/fixture_brow.mp4 once committed. Same
    ffmpeg build → the same bytes; the committed clip, not a rebuild, is what every machine measures."""
    out = workdir / "golden_fixture_brow.mp4"
    subprocess.run([app.FFMPEG, "-y", "-loglevel", "error",
                    "-framerate", "30", "-loop", "1", "-i", str(SAMPLES / "sample_face.jpg"),
                    "-i", str(SAMPLES / "post_speech.wav"),
                    "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryslow",
                    "-crf", str(BROW_CRF), "-pix_fmt", "yuv420p", "-r", "30", "-t", str(BROW_SECONDS),
                    "-vf", (f"scale={BROW_WIDTH_PX}:-2,"
                            f"rotate={ROT_AMP_RAD}*sin(2*PI*t/{ROT_PERIOD_S}):fillcolor=gray"),
                    "-c:a", "aac", str(out)], check=True)
    return out


def _flatten(prefix: str, d: dict, out: dict) -> None:
    for k, v in d.items():
        key = f"{prefix}.{k}"
        if isinstance(v, dict):
            _flatten(key, v, out)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[key] = float(v)


def _measure(clip: Path) -> dict:
    """One full measurement pass → flat {"face.X": v, "voice.Y": v} of numeric outputs."""
    face = app.analyze_face_video(str(clip))
    if not isinstance(face, dict) or "_backend_error" in face:
        raise SystemExit(f"face channel failed on the reference input: {face!r}")
    wav = app.extract_audio_16k(str(clip))
    if not wav:
        raise SystemExit("audio extraction failed (ffmpeg missing or no audio stream)")
    try:
        res = app.run_outcomes(wav)
    finally:
        Path(wav).unlink(missing_ok=True)
    voice = res.get("voice")
    if not isinstance(voice, dict) or "error" in voice:
        raise SystemExit(f"voice channel failed on the reference input: {res!r}")
    flat = {}
    _flatten("face", face, flat)
    _flatten("voice", voice, flat)
    return flat


def _pkg_version(py: Path, dist: str) -> str:
    r = subprocess.run([str(py), "-c", f"import importlib.metadata as m; print(m.version({dist!r}))"],
                       capture_output=True, text=True)
    return r.stdout.strip() or "unknown"


def _git_commit() -> str:
    try:
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, capture_output=True, text=True)
    except OSError:  # no git on the machine (installed laptops run from a package, not a checkout)
        return "unknown"
    return git.stdout.strip() or "unknown"


def _provenance() -> dict:
    ff = subprocess.run([app.FFMPEG, "-version"], capture_output=True, text=True)
    return {
        "git_commit": _git_commit(),
        "platform": f"{platform.system()}-{platform.machine()}",
        "ffmpeg": (ff.stdout.splitlines() or ["unknown"])[0],
        # measurement models: a change here is a model SWAP, not a code tweak
        "openface-test": _pkg_version(app.FACE_PY, "openface-test"),
        "torch (face)": _pkg_version(app.FACE_PY, "torch"),
        "opensmile": _pkg_version(app.OUTCOMES_PY, "opensmile"),
    }


def _same(a: float, b: float, tol: float) -> bool:
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):  # inf == inf; never "close" to a number
        return a == b
    return abs(a - b) <= tol + FLOAT_EPS * max(1.0, abs(a), abs(b))


def _tolerance(key: str, rv: float, jit: float, same_env: bool, cross) -> float:
    """The allowed difference for one reference value: float noise (or 3x the recorded jitter) on the
    same machine, else the cross-machine band; SwiftF0's values (SWIFTF0_KEY_PREFIX) get at least
    ABS_SWIFTF0 across machines. Every other key's tolerance is exactly as before."""
    tol = (max(ABS_FLOOR, 3 * jit, REL_SAME * abs(rv)) if same_env
           else max(cross[0], cross[1] * abs(rv)))
    if not same_env and key.startswith(SWIFTF0_KEY_PREFIX):
        tol = max(tol, ABS_SWIFTF0)
    return tol


def record(clip: Path, ref_path: Path) -> int:
    a, b = _measure(clip), _measure(clip)
    jitter = {k: (0.0 if _same(a[k], b.get(k, a[k]), 0.0) else abs(a[k] - b.get(k, a[k]))) for k in a}
    ref_path.parent.mkdir(exist_ok=True)
    ref_path.write_text(json.dumps({"provenance": _provenance(), "values": a, "jitter": jitter},
                                   indent=2, sort_keys=True), encoding="utf-8")
    print(f"recorded {len(a)} values → {ref_path.relative_to(HERE)}  "
          f"(max run-to-run jitter {max(jitter.values(), default=0.0):.2e})")
    return 0


def check(clip: Path, ref_path: Path, label: str, cross=(ABS_CROSS, REL_CROSS)) -> int:
    """Compare one reference input against its pinned values → the number of problems
    (existing values moved / removed, or 1 for a missing reference). Prints one line per value."""
    if not ref_path.exists():
        print(f"no reference at {ref_path.relative_to(HERE)} — run with --record on the baseline first")
        return 1
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    now, prov = _measure(clip), _provenance()
    same_env = all(ref["provenance"].get(k) == prov[k] for k in ("platform", "ffmpeg"))

    print(f"── golden before/after check ({label}) ──")
    if not same_env:
        print("  ! different platform/ffmpeg than the reference → loose cross-platform tolerance")
    for k in ("openface-test", "torch (face)", "opensmile"):
        if ref["provenance"].get(k) != prov[k]:
            print(f"  ! measurement model changed: {k} {ref['provenance'].get(k)} → {prov[k]}")

    bad = 0
    for k, rv in sorted(ref["values"].items()):
        if k not in now:
            print(f"  ✗ MISSING  {k}  (existing marker removed)")
            bad += 1
            continue
        tol = _tolerance(k, rv, ref.get("jitter", {}).get(k, 0.0), same_env, cross)
        if _same(now[k], rv, tol):
            print(f"  ✓ {k}")
        else:
            print(f"  ✗ CHANGED  {k}: {rv:.6g} → {now[k]:.6g}  (breaks comparability)")
            bad += 1
    for k in sorted(set(now) - set(ref["values"])):
        print(f"  + NEW      {k} = {now[k]:.6g}  (computed alongside)")
    print(f"  ({label}: {len(ref['values']) - bad} of {len(ref['values'])} existing values unchanged)")
    return bad


def _result(bad: int) -> int:
    print(f"\nRESULT: {'PASS ✅' if not bad else f'FAIL ❌ ({bad} existing value(s) moved or reference missing)'}")
    return 0 if not bad else 1


def measure_to_json(clip: Path, out: Path) -> int:
    """--measure: ONE measurement pass on `clip` → {"values", "provenance"} at `out` (written via a
    temp file + replace, so a half-written file is never left behind). Compares nothing — the
    installer's gate does that. The clip is analyzed in place and never deleted (_measure calls the
    analysis functions directly, never do_analyze). Prints ASCII only."""
    if not clip.is_file():
        print(f"clip not found: {clip.name}", file=sys.stderr)
        return 1
    values = _measure(clip)
    doc = {"values": values, "provenance": _provenance()}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, out)
    print(f"measured {len(values)} values")
    return 0


def build_brow_fixture() -> int:
    """--build-brow-fixture: (re)build golden/fixture_brow.mp4 from samples/ (written via a temp file
    + replace) and record its reference, golden/reference_fixture_brow.json, from that exact file."""
    with tempfile.TemporaryDirectory() as td:
        built = _build_brow_fixture(Path(td))
        tmp = FIXTURE_BROW.with_name(FIXTURE_BROW.name + ".tmp")
        tmp.write_bytes(built.read_bytes())
        os.replace(tmp, FIXTURE_BROW)
    print(f"built {FIXTURE_BROW.relative_to(HERE)} ({FIXTURE_BROW.stat().st_size / 1e6:.2f} MB)")
    rc = record(FIXTURE_BROW, REF_FIXTURE_BROW)
    print(f"commit both: git add -f {FIXTURE_BROW.relative_to(HERE)} {REF_FIXTURE_BROW.relative_to(HERE)}")
    return rc


def main() -> int:
    ap = argparse.ArgumentParser(description="Golden before/after check for measurement comparability.")
    ap.add_argument("--record", action="store_true", help="(re)write the reference from the current code")
    ap.add_argument("--clip", help="optional staff test clip (analyzed in place; reference kept local)")
    ap.add_argument("--record-fixture", action="store_true",
                    help="(re)write golden/reference_fixture.json and golden/reference_fixture_brow.json "
                         "from the committed golden/fixture.mp4 and golden/fixture_brow.mp4")
    ap.add_argument("--build-brow-fixture", action="store_true",
                    help="(re)build golden/fixture_brow.mp4 from samples/ and record its reference")
    ap.add_argument("--measure", metavar="CLIP",
                    help="installer mode: measure CLIP once (in place, never deleted) and write "
                         "{values, provenance} to --json OUT; compares nothing")
    ap.add_argument("--json", metavar="OUT", help="output file for --measure")
    args = ap.parse_args()
    if args.measure is not None or args.json is not None:
        if args.measure is None or args.json is None:
            ap.error("--measure CLIP and --json OUT must be given together")
        if args.record or args.clip or args.record_fixture or args.build_brow_fixture:
            ap.error("--measure cannot be combined with --record, --clip, --record-fixture or "
                     "--build-brow-fixture")
        return measure_to_json(Path(args.measure).expanduser().resolve(), Path(args.json).expanduser().resolve())
    if args.build_brow_fixture:
        if args.record or args.clip or args.record_fixture:
            ap.error("--build-brow-fixture cannot be combined with --record, --clip or --record-fixture")
        return build_brow_fixture()
    if args.record_fixture:
        if args.record or args.clip:
            ap.error("--record-fixture cannot be combined with --record or --clip")
        for clip, builder in ((FIXTURE, "_build_fixture"), (FIXTURE_BROW, "--build-brow-fixture")):
            if not clip.is_file():
                print(f"no fixture at {clip.relative_to(HERE)} - build it once with {builder} and commit it")
                return 1
        return record(FIXTURE, REF_FIXTURE) or record(FIXTURE_BROW, REF_FIXTURE_BROW)
    if args.clip:
        clip, ref_path, label = Path(args.clip).expanduser().resolve(), REF_LOCAL, "local clip"
        if not clip.exists():
            print(f"clip not found: {clip}")
            return 1
        return record(clip, ref_path) if args.record else _result(check(clip, ref_path, label))
    fixtures = ((_build_fixture, REF_SYNTHETIC, "synthetic", (ABS_CROSS, REL_CROSS)),
                (_build_varied_fixture, REF_VARIED, "synthetic · varied", (ABS_CROSS_VARIED, REL_CROSS_VARIED)),
                (_build_mixed_fixture, REF_MIXED, "synthetic · mixed", (ABS_CROSS_VARIED, REL_CROSS_VARIED)))
    bad = 0
    with tempfile.TemporaryDirectory() as td:
        for n, (build, ref_path, label, cross) in enumerate(fixtures):
            clip = build(Path(td))
            if args.record:
                record(clip, ref_path)
            else:
                if n:
                    print()  # blank line between the fixtures' sections
                bad += check(clip, ref_path, label, cross)
    return 0 if args.record else _result(bad)


if __name__ == "__main__":
    # The EASE manager's gate reads this script's output through a pipe (`--measure` on the
    # installer branch). On Windows a pipe is cp1252 unless PYTHONIOENCODING says otherwise, and
    # cp1252 has no ✓ / ✗ / ── / → / ✅: printing must never crash the check (as verify_install.py).
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
