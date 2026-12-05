"""Verify app.py is in UPLOAD mode after the record→upload redesign (run in .venv).
The 4 capture slots must accept file uploads (not webcam) and pass clips through
un-re-encoded (format=None). Also confirms compare_app still imports the preserved symbols.

After Analyze, the page must show what is on disk: do_analyze deletes the clips it ran on, so
the card's Analyze chain ends by emptying those slots. Run through the wired handlers on real
throwaway files (engines stubbed, the real _purge_clip): a completed analysis and one that failed
partway both delete the clips and empty both slots; a refused one (no Participant ID) deletes
nothing and keeps both uploads for the retry. The card's status line and message stay.
Once the clips are gone, nothing on the card may still ask for a plain re-analyze: after a failed
Analyze (an engine raised) or a save failure, the message and the status line say the clips were
deleted and to upload them again — and the status line keeps saying so after a further click on
the emptied slots, until the next upload. A second Analyze click that still sends the deleted
paths (before the slots were emptied) is refused: nothing analyzed or saved, the card's result
and status kept, and the message says to upload the clips again.
Run:  .venv/bin/python test_upload_ui.py     (exit 0 = PASS, 1 = FAIL)
"""
import inspect
import sys
import tempfile
from pathlib import Path

import gradio as gr

import app
import ui_shell as UI


def _final(out):
    """The Analyze buttons' handler streams (status-line updates while it runs, then the
    result): its last yield's (session, message, chart). Any other handler's value as it is."""
    if inspect.isgenerator(out):
        last = None
        for last in out:
            pass
        return tuple(last[:3])
    return out


def _slots_after_analyze_checks(demo, checks):
    """Upload → Analyze → status refresher → clip-slot follower, for the before card, through
    the handlers build_ui() wired (fake engines; the files are throwaway copies in a temp dir)."""
    by_id = {b.elem_id: b for b in demo.blocks.values() if getattr(b, "elem_id", None)}
    sil, rdg = by_id["ease-before-silent"], by_id["ease-before-reading"]
    fns = list(demo.fns.values())
    click = next(f for f in fns if f.targets == [(by_id["ease-before-analyze"]._id, "click")])
    upload_ref = next(f for f in fns if f.trigger_after is not None
                      and [t[0] for t in next(g for g in fns if g._id == f.trigger_after).targets] == [sil._id])
    status_ref = next(f for f in fns if f.trigger_after == click._id)
    clear = next(f for f in fns if [o._id for o in f.outputs] == [sil._id, rdg._id])
    skip = gr.skip()

    face = {"tension_au": 0.12, "AU01": 0.3, "AU04": 0.05, "AU09": 0.01, "n_frames": 18,
            "n_sampled": 20, "det_rate": 0.9}
    voice = {"F0_mean_semitone": 28.0, "loudness_mean": 0.8, "HNR_dB": 10.0, "shimmer_dB": 1.2,
             "jitter": 0.02, "duration_s": 60.0}
    names = ("analyze_face_video", "extract_audio_16k", "run_outcomes", "_save_run",
             "mean_volume_db", "probe_sample_rate")
    saved = {n: getattr(app, n) for n in names}
    saves = []                                   # every _save_run call (a result kept on disk)
    try:
        app.run_outcomes = lambda w: {"available": True, "voice": dict(voice)}
        app._save_run = lambda *a, **k: saves.append(a) or Path("unused")
        app.mean_volume_db = lambda p: None
        app.probe_sample_rate = lambda p: 48000
        with tempfile.TemporaryDirectory(prefix="ease_slots_") as td:
            app.extract_audio_16k = lambda p: Path(td) / "audio.wav"   # never read: run_outcomes is stubbed
            def upload(tag):
                pair = []
                for kind in ("silent", "reading"):
                    f = Path(td) / f"{tag}_{kind}.mp4"
                    f.write_bytes(b"not a real clip")
                    pair.append(str(f))
                return pair

            def run(tag, pid, state, face_fn):
                app.analyze_face_video = face_fn
                s_clip, r_clip = upload(tag)
                _h, pending = upload_ref.fn(state)
                state, msg, _img = _final(click.fn(s_clip, r_clip, pid, state))
                status, last["pending"] = status_ref.fn(state, pending, s_clip, r_clip)
                return state, msg, status, clear.fn(s_clip, r_clip), (Path(s_clip), Path(r_clip))
            last = {}
            upload_again = "upload **both** clips again"

            # refused: no Participant ID → nothing deleted, both uploads kept for the retry
            st, msg, status, slots, files = run("refused", "", {}, lambda p: dict(face))
            checks.append(("refused Analyze (no Participant ID): clips still on disk, both slots kept",
                           all(f.exists() for f in files) and slots == (skip, skip)))
            checks.append(("…its message and status line stay (asks for the ID; not analyzed)",
                           "Participant ID" in msg and "Not analyzed" in status and "baseline" not in st))

            # completed and saved → do_analyze deleted both clips → both slots emptied
            st, msg, status, slots, files = run("done", "P-1", {}, lambda p: dict(face))
            checks.append(("completed Analyze: both clips deleted from disk, both slots emptied",
                           not any(f.exists() for f in files) and slots == (None, None)))
            checks.append(("…its message and status line stay (analyzed, saved, ✓)",
                           "analyzed" in msg and st["baseline"].get("saved") is True and "Analyzed ✓" in status))
            checks.append(("…a clean analysis does not ask to upload the clips again", upload_again not in msg))

            # a second click that still sends the deleted paths (before the slots were emptied):
            # refused — nothing analyzed or saved, the card's result and status kept
            n_saves, gone = len(saves), [str(f) for f in files]
            st_s, msg_s, img_s = _final(click.fn(*gone, "P-1", st))
            status_s, pend_s = status_ref.fn(st_s, last["pending"], *gone)
            checks.append(("second click with the already-deleted clips → refused: nothing saved, "
                           "the card's result untouched, the chart left alone",
                           len(saves) == n_saves and st_s is st and st_s["baseline"] is st["baseline"]
                           and img_s == skip))
            checks.append(("…its message says nothing was analyzed and to upload both clips again",
                           msg_s == UI.CLIPS_GONE_MD and "Nothing was analyzed" in msg_s and upload_again in msg_s))
            checks.append(("…the status line still shows the card's result (Analyzed ✓)",
                           "Analyzed ✓" in status_s and pend_s is None))
            reached = []
            app.analyze_face_video = lambda p: reached.append(p) or dict(face)
            half = upload("half")[0]
            one_gone = _final(click.fn(half, gone[1], "P-1", st))
            checks.append(("…one slot's clip gone (the other still on disk) → refused too: the engines never "
                           "run, nothing saved, the remaining clip kept",
                           one_gone[1] == UI.CLIPS_GONE_MD and not reached and len(saves) == n_saves
                           and one_gone[0] is st and Path(half).exists()))

            # failed partway (an engine raised) → do_analyze still deleted both clips → emptied
            def _boom(p):
                raise RuntimeError("engine crashed")
            st2, msg, status, slots, files = run("failed", "P-1", st, _boom)
            checks.append(("failed Analyze: clips deleted all the same, so both slots emptied",
                           not any(f.exists() for f in files) and slots == (None, None)))
            checks.append(("…its message: the analysis error, and to upload both clips again (they were deleted)",
                           "Analysis error" in msg and upload_again in msg and "Try re-uploading" not in msg))
            checks.append(("…its status line: the clips were deleted, upload them again; the earlier result kept",
                           "clips were deleted, so upload them again" in status and "earlier result" in status
                           and "✓" not in status and st2["baseline"] is st["baseline"]
                           and last["pending"].get("deleted") is True))
            # a further click on the now-empty slots: refused by do_analyze, and the line keeps saying so
            st3, msg3, _ = _final(click.fn(None, None, "P-1", st2))
            status3, pend3 = status_ref.fn(st3, last["pending"], None, None)
            checks.append(("…then Analyze on the emptied slots → 'upload the clips first', and the status "
                           "line still says the clips were deleted (until the next upload)",
                           "clips first" in msg3 and "clips were deleted, so upload them again" in status3
                           and pend3.get("deleted") is True))
            h_up, pend_up = upload_ref.fn(st3)
            checks.append(("…a new upload clears that: the usual 'new clip not analyzed yet' line",
                           "deleted" not in h_up and "earlier result" in h_up and "deleted" not in pend_up))

            # failed partway with no earlier result → the same, without the earlier-result note
            st4, msg4, status4, slots4, _f = run("failed-first", "P-1", {}, _boom)
            checks.append(("failed Analyze, nothing analyzed before → 'Not analyzed — the clips were deleted; "
                           "upload them again'", status4.count("Not analyzed: the clips were deleted, so upload them again") == 1
                           and "earlier result" not in status4 and slots4 == (None, None)))

            # analyzed but the save failed → the clips are gone too: say to upload them again
            def _no_save(*a, **k):
                raise PermissionError("read-only folder")
            app._save_run = _no_save
            st5, msg5, status5, slots5, _f = run("unsaved", "P-1", {}, lambda p: dict(face))
            checks.append(("save failure: message says NOT saved, and to upload both clips again",
                           "could not save" in msg5.lower() and upload_again in msg5 and slots5 == (None, None)))
            checks.append(("…its status line: NOT saved, fix it, then upload the clips again",
                           "NOT saved" in status5 and "upload the clips again" in status5 and "✓" not in status5))
    finally:
        for n, f in saved.items():
            setattr(app, n, f)


def main() -> int:
    checks = []
    demo = app.build_ui()
    vids = [b for b in demo.blocks.values() if isinstance(b, gr.Video)]
    checks.append(("four capture slots present", len(vids) == 4))
    checks.append(("every slot accepts upload",
                   all("upload" in (v.get_config().get("sources") or []) for v in vids)))
    checks.append(("no slot is webcam-only",
                   all(v.get_config().get("sources") != ["webcam"] for v in vids)))
    checks.append(("slots pass through (format None)",
                   all(v.get_config().get("format") is None for v in vids)))
    # symbols compare_app.py imports from app — must survive the UI removal
    for sym in ("load_oasis_images", "WEBCAM_CONSTRAINTS", "EASE_THEME",
                "analyze_face_video", "extract_audio_16k", "run_outcomes"):
        checks.append((f"app.{sym} preserved", hasattr(app, sym)))
    import compare_app  # must still import (depends on the preserved symbols)
    checks.append(("compare_app still imports", compare_app is not None))

    _slots_after_analyze_checks(demo, checks)

    # stale copy removed: the unreferenced protocol/script cards ("relax your face", old timing)
    checks.append(("dead SCRIPT_CARD_MD / PROTOCOL_MD removed",
                   not hasattr(app, "SCRIPT_CARD_MD") and not hasattr(app, "PROTOCOL_MD")))
    src = open(app.__file__, encoding="utf-8").read()
    checks.append(("no 'relax your/the face' cue left in app.py",
                   "relax your face" not in src and "relax the face" not in src))
    # the page copy now lives in ui_shell (the intro became the "How this works" panel)
    import ui_shell as UI
    intro = UI.HOW_IT_WORKS_MD
    checks.append(("intro retired from app.py (copy lives in ui_shell)", not hasattr(app, "INTRO_MD")))
    checks.append(("how-it-works: built-in camera app, not Photo Booth",
                   "Photo Booth" not in intro and "built-in camera app" in intro))
    checks.append(("how-it-works: face marker = brow composite only (no AU6+AU12 smile marker)",
                   "AU6+AU12" not in intro and "brow/forehead composite" in intro))
    checks.append(("how-it-works: uncalibrated AU occurrence scores, not intensities",
                   "uncalibrated occurrence score" in intro and "intensities" not in intro))
    checks.append(("how-it-works + slot label: description task ~2 min",
                   "~2 min" in intro and "~2 min" in UI.CLIP_LABELS["reading"]))

    print("── upload-mode UI ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and p
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
