"""MediaPipe brow geometry, as the app runs it (run in .venv).

face_geometry.py runs in its OWN .venv-face subprocess, after the OpenFace bridge has returned,
on exactly the frames the bridge sampled. This checks the wiring in app.py end to end:
  • a real clip (the sample face, looped — no participant media): the face dict keeps every
    OpenFace value bit-identical to the bridge alone, gains the FIXED mp_* key set with
    mp_n_sampled == the bridge's n_sampled, and each OpenFace per-frame record gains the mp_*
    per-frame values (numbers only, strict JSON, no paths);
  • failure isolation with stand-in scripts: a NATIVE crash (os.abort), a hang (timeout),
    garbage output, NaN in the payload and a missing .venv-face each leave the OpenFace values
    untouched and give the fixed key set with None values + a short mp_error — never a raise;
    a pass where some frames could not be read keeps its values and passes the count
    (mp_frame_errors) through, with no mp_error;
  • no temp file or dir is left behind in _webapp_tmp.

Run:  .venv/bin/python test_mp_integration.py     (exit 0 = PASS, 1 = FAIL)
"""
import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import app

HERE = Path(__file__).resolve().parent
SCRIPTS = {
    "crash": "import os\nos.abort()\n",
    "hang": "import time\ntime.sleep(60)\n",
    "garbage": ("import sys\nout = sys.argv[sys.argv.index('--out') + 1]\n"
                "open(out, 'w').write('not json {')\n"),
    # Python's json writes a bare NaN token unless allow_nan=False — the app must still cope
    "nan": ("import json, sys\nout = sys.argv[sys.argv.index('--out') + 1]\n"
            "json.dump({'mp': {'mp_brow_down': float('nan'), 'mp_n_frames': 3, 'mp_head_yaw': float('inf')},\n"
            "           'mp_frames': [{'i': 0, 'mp_brow_down': float('nan')}]}, open(out, 'w'))\n"),
    # a pass where 2 of 20 frames raised: values stand, the count rides along, no mp_error
    "partial": ("import json, sys\nout = sys.argv[sys.argv.index('--out') + 1]\n"
                "json.dump({'mp': {'mp_brow_down': 0.1, 'mp_n_frames': 18, 'mp_n_sampled': 20,\n"
                "                  'mp_frame_errors': 2},\n"
                "           'mp_frames': [{'i': 0, 'mp_brow_down': 0.1}]}, open(out, 'w'))\n"),
}


def _clip(td: Path) -> Path:
    out = td / "mp_fixture.mp4"
    subprocess.run([app.FFMPEG, "-y", "-loglevel", "error", "-loop", "1",
                    "-i", str(HERE / "samples" / "sample_face.jpg"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-r", "30", "-t", "4",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", str(out)], check=True)
    return out


def _openface_part(face: dict) -> dict:
    """The face dict as the OpenFace bridge alone produces it (mp_* keys taken out)."""
    out = {k: v for k, v in face.items() if not k.startswith("mp_")}
    out["frames"] = [{k: v for k, v in r.items() if not k.startswith("mp_")} for r in face.get("frames") or []]
    return out


def _leftovers() -> list:
    return [p.name for p in app.TMP_DIR.glob("mp_*.json")] + \
           [p.name for p in app.TMP_DIR.glob(f"{app.FACE_RUN_TMP_PREFIX}*")]


def main() -> int:
    checks = []
    before = set(_leftovers())
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        clip = _clip(td)

        # ── real run: OpenFace + MediaPipe ──
        face = app.analyze_face_video(str(clip))
        alone = app.run_face_bridge(str(clip))
        real_ok = isinstance(face, dict) and "_backend_error" not in face and isinstance(alone, dict)
        checks.append(("real clip: face dict produced", real_ok))
        if not real_ok:
            print(f"  face={face!r:.200}")
        else:
            checks.append(("every OpenFace value identical to the bridge alone (MediaPipe adds keys only)",
                           _openface_part(face) == alone))
            checks.append(("the fixed mp_* key set is present, no mp_error",
                           all(k in face for k in app.MP_SUMMARY_KEYS) and "mp_error" not in face))
            checks.append((f"MediaPipe saw exactly the bridge's sampled frames "
                           f"(mp_n_sampled {face.get('mp_n_sampled')} == n_sampled {face.get('n_sampled')})",
                           face.get("mp_n_sampled") == face.get("n_sampled") and face.get("n_sampled", 0) > 0))
            checks.append(("MediaPipe found the face (mp_n_frames > 0, metrics are numbers)",
                           (face.get("mp_n_frames") or 0) > 0
                           and all(isinstance(face.get(k), float) for k in ("mp_brow_down", "mp_inner_brow_dist_iod",
                                                                             "mp_brow_eye_dist_iod", "mp_head_yaw"))))
            recs = face.get("frames") or []
            checks.append(("each OpenFace per-frame record gains the mp_* per-frame values",
                           bool(recs) and all(all(k in r for k in app.MP_FRAME_KEYS) for r in recs)
                           and all(isinstance(r["mp_brow_down"], float) for r in recs)))
            dump = json.dumps(app._sanitize(face), allow_nan=False)
            checks.append(("strict JSON (no NaN/Infinity) and no path in the face dict",
                           str(td) not in dump and str(HERE) not in dump and str(Path.home()) not in dump))

        # ── failure isolation (the OpenFace values are fixed; only the MediaPipe step fails) ──
        base = copy.deepcopy(alone) if isinstance(alone, dict) else {"tension_au": 0.1, "n_sampled": 20,
                                                                     "frames": [{"i": 0}]}
        saved = (app.run_face_bridge, app.FACE_GEOMETRY, app.FACE_GEOMETRY_TIMEOUT_S, app.FACE_PY)
        app.run_face_bridge = lambda p: copy.deepcopy(base)
        try:
            for name, src in SCRIPTS.items():
                script = td / f"fake_{name}.py"
                script.write_text(src, encoding="utf-8")
                app.FACE_GEOMETRY = script
                app.FACE_GEOMETRY_TIMEOUT_S = 3 if name == "hang" else 60
                try:
                    got = app.analyze_face_video(str(clip))
                    raised = None
                except Exception as e:  # noqa: BLE001
                    got, raised = None, e
                if raised is not None:
                    checks.append((f"{name}: never raises", False))
                    continue
                kept = _openface_part(got) == base
                if name == "nan":
                    checks.append(("nan: NaN/Inf in the payload → None, finite values kept",
                                   kept and got["mp_brow_down"] is None and got["mp_head_yaw"] is None
                                   and got["mp_n_frames"] == 3 and got["frames"][0].get("mp_brow_down") is None))
                    continue
                if name == "partial":
                    checks.append(("partial: 2 frames MediaPipe could not read → mp_frame_errors 2 passed through, "
                                   "no mp_error, the values kept",
                                   kept and got.get("mp_frame_errors") == 2 and "mp_error" not in got
                                   and got["mp_brow_down"] == 0.1 and got["mp_n_frames"] == 18))
                    continue
                want_err = {"crash": "exit", "hang": "TimeoutExpired", "garbage": "JSONDecodeError"}[name]
                checks.append((f"{name}: OpenFace values untouched; fixed mp_* keys all None; "
                               f"mp_error = {got.get('mp_error')!r}",
                               kept and all(k in got and got[k] is None for k in app.MP_SUMMARY_KEYS)
                               and str(got.get("mp_error", "")).startswith(want_err)
                               and all(r.get(k) is None for r in got["frames"] for k in app.MP_FRAME_KEYS)))
                checks.append((f"{name}: mp_error carries no path", str(td) not in str(got.get("mp_error"))))
            app.FACE_PY = td / "no-venv" / "python"
            app.FACE_GEOMETRY = saved[1]
            summary, frames = app.run_face_geometry(str(clip))
            checks.append(("no .venv-face → fixed keys None + mp_error 'unavailable'",
                           list(summary) == [*app.MP_SUMMARY_KEYS, "mp_error"]
                           and summary["mp_error"] == "unavailable" and frames == []))
        finally:
            app.run_face_bridge, app.FACE_GEOMETRY, app.FACE_GEOMETRY_TIMEOUT_S, app.FACE_PY = saved

    checks.append(("no mp_*.json / face_run_* temp left in _webapp_tmp", set(_leftovers()) <= before))

    print("── MediaPipe brow geometry: app wiring (own subprocess) ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
