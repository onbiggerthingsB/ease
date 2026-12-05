"""Headless end-to-end driver for the EASE capture path — no browser, no Gradio UI.

Runs the REAL app.do_analyze() over a pre and a post AV clip (the same function the
"Analyze" buttons call), for participant "SMOKE", then asserts (reduced channel set):
  • both ACTIVE channels populate at both timepoints (face + voice acoustics / eGeMAPS)
    with no per-channel error,
  • do_analyze completes without raising,
  • runs/SMOKE_<tp>/result-*.json is written with schema_version == 4 and the AU-only
    face schema present (face_score, tension_au, duchenne),
  • the result JSON carries NONE of the removed channels (voice/rppg/text_emotion),
  • the result JSON carries the provenance block (pipeline_epoch, git commit, weights SHA-256),
  • the face dict carries the exploratory MediaPipe brow-geometry keys (fixed mp_* set, no
    mp_error, mp_n_sampled == n_sampled — the same frames OpenFace sampled), merged per frame.

do_analyze DELETES its input clips in a finally block (the PHI-no-retain fix), so this
driver hands it disposable COPIES and leaves the caller's fixtures intact. Re-runnable:
it wipes only runs/SMOKE_pre and runs/SMOKE_post first.

Usage:  .venv/bin/python headless_e2e.py <pre.mp4> <post.mp4> [work_dir]
Exit 0 = PASS, 1 = FAIL.
"""

import shutil
import sys
from pathlib import Path

import app

HERE = Path(__file__).parent
PARTICIPANT = "SMOKE"
CHANNELS = ["face", "voice_stress"]
REMOVED_JSON_KEYS = ["voice", "rppg", "rppg_source", "text_emotion"]


def latest_result(participant: str, tp: str):
    d = HERE / "runs" / f"{participant}_{tp}"
    if not d.exists():
        return None
    files = sorted(d.glob("result-*.json")) + sorted(d.glob("result.json"))
    return files[-1] if files else None


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: headless_e2e.py <pre.mp4> <post.mp4> [work_dir]")
        return 1
    pre_mp4, post_mp4 = sys.argv[1], sys.argv[2]
    work = Path(sys.argv[3]) if len(sys.argv) > 3 else Path("/tmp/ease_smoke")
    work.mkdir(parents=True, exist_ok=True)

    # fresh runs for the reserved smoke participant only
    for tp in ("pre", "post"):
        d = HERE / "runs" / f"{PARTICIPANT}_{tp}"
        if d.exists():
            shutil.rmtree(d)

    def run_tp(label: str, src: str, state: dict) -> dict:
        tp = "pre" if label == "baseline" else "post"
        # disposable copies: do_analyze deletes the silent + reading clips in its finally
        # block. The AV fixture carries BOTH a face (→ silent clip) and speech (→ reading
        # clip), so using it for both populates all five channels in one e2e pass.
        silent = work / f"{tp}_silent.mp4"
        reading = work / f"{tp}_reading.mp4"
        for dst in (silent, reading):
            shutil.copy(src, dst)
        state, _msg, _plot = app.do_analyze(
            str(silent), str(reading), PARTICIPANT, label, state)
        return state

    errs = []
    state = {}
    try:
        state = run_tp("baseline", pre_mp4, state)
        state = run_tp("post", post_mp4, state)
    except Exception as e:  # do_analyze should never raise — it traps internally
        print(f"  ✗ do_analyze RAISED: {type(e).__name__}: {str(e)[:160]}")
        return 1

    for tp, label in [("pre", "baseline"), ("post", "post")]:
        entry = state.get(label)
        print(f"\n── {label} ({tp}) ──")
        if not entry:
            errs.append(f"{label}: no state entry (face likely not detected)")
            print("  ✗ no state entry")
            continue
        for ch in CHANNELS:
            v = entry.get(ch)
            if v is None:
                errs.append(f"{label}: channel '{ch}' not populated (None)")
                print(f"  ✗ {ch}: None")
            elif isinstance(v, dict) and "error" in v:
                errs.append(f"{label}: channel '{ch}' errored: {str(v['error'])[:80]}")
                print(f"  ✗ {ch}: error {str(v['error'])[:80]}")
            else:
                detail = ""
                if ch == "face" and isinstance(v, dict):
                    detail = f"face_score={v.get('face_score'):+.3f} tension_au={v.get('tension_au'):.3f} duchenne={v.get('duchenne'):.3f}"
                elif ch == "voice_stress" and isinstance(v, dict):
                    detail = f"F0={v.get('F0_mean_semitone')} loudness={v.get('loudness_mean')} HNR={v.get('HNR_dB')}"
                print(f"  ✓ {ch}: {detail}")
        # removed channels must NOT be in the state entry
        present_removed = [k for k in REMOVED_JSON_KEYS if entry.get(k) is not None]
        if present_removed:
            errs.append(f"{label}: removed channel(s) present in state: {present_removed}")
            print(f"  ✗ removed channel(s) present: {present_removed}")
        else:
            print("  ✓ no removed channels in state (voice/rppg/text)")

        rf = latest_result(PARTICIPANT, tp)
        if not rf:
            errs.append(f"{label}: no runs/{PARTICIPANT}_{tp}/result-*.json written")
            print(f"  ✗ no result json under runs/{PARTICIPANT}_{tp}/")
            continue
        import json
        d = json.loads(rf.read_text())
        sv = d.get("schema_version")
        if sv != 4:
            errs.append(f"{label}: schema_version {sv} != 4")
            print(f"  ✗ {rf.name}: schema_version={sv} (want 4)")
        else:
            print(f"  ✓ {rf.name}: schema_version=4")
        face = d.get("face") or {}
        missing = [k for k in ("face_score", "tension_au", "duchenne") if k not in face]
        if missing:
            errs.append(f"{label}: result face missing {missing}")
            print(f"  ✗ result face missing {missing}")
        else:
            print(f"  ✓ result face has face_score/tension_au/duchenne")
        prov = d.get("provenance") or {}
        if prov.get("pipeline_epoch") != app.PIPELINE_EPOCH or not prov.get("weights_sha256") \
                or "git_commit" not in prov:
            errs.append(f"{label}: result JSON provenance block missing/incomplete")
            print(f"  ✗ provenance block missing/incomplete: {sorted(prov)}")
        else:
            print(f"  ✓ provenance: epoch {prov['pipeline_epoch']} · commit {prov['git_commit']}")
        mp_missing = [k for k in app.MP_SUMMARY_KEYS if k not in face]
        frames = face.get("frames") or []
        if mp_missing or face.get("mp_error") or face.get("mp_n_sampled") != face.get("n_sampled") \
                or not frames or not all(k in r for r in frames for k in app.MP_FRAME_KEYS):
            errs.append(f"{label}: MediaPipe keys missing/failed ({mp_missing[:3]} "
                        f"mp_error={face.get('mp_error')!r} mp_n_sampled={face.get('mp_n_sampled')} "
                        f"n_sampled={face.get('n_sampled')})")
            print(f"  ✗ MediaPipe brow geometry missing or failed (mp_error={face.get('mp_error')!r})")
        else:
            print(f"  ✓ MediaPipe brow geometry: {face['mp_n_frames']} of {face['mp_n_sampled']} sampled frames "
                  f"(same frames as OpenFace) · mp_brow_down={face['mp_brow_down']}")
        json_removed = [k for k in REMOVED_JSON_KEYS if k in d]
        if json_removed:
            errs.append(f"{label}: removed key(s) in result JSON: {json_removed}")
            print(f"  ✗ removed key(s) in JSON: {json_removed}")
        else:
            print("  ✓ result JSON has no removed-channel keys")

    print()
    if errs:
        print("HEADLESS E2E: FAIL ❌")
        for e in errs:
            print(f"   - {e}")
        return 1
    print("HEADLESS E2E: PASS ✅  (face + voice-eGeMAPS both timepoints, schema v4, no removed channels)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
