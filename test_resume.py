#!/usr/bin/env python3
"""Resume a participant from the results saved on this computer (no measurement change).

The page keeps results in memory only; every Analyze also saves them to runs/<ID>_pre or
runs/<ID>_post. A page refresh, or EASE closed between the before and after recordings, used to
lose the before result from the page, with its clips already deleted. Now typing the ID offers
the saved results, and one click loads them. Checks:
  • find_saved_results: the newest file per timepoint by the capture stamp in its name (the same
    rule join_outcomes uses), IDs exactly as typed (leading zeros kept), unreadable files and
    other result schemas skipped and counted, other participants never matched
  • a loaded result makes the same report as the result in memory did
  • the offer: nothing for a blank ID or an ID with nothing saved; nothing for what the session
    already holds; the analysis times in plain words; the button only when there is something
  • loading: the session, both cards' message and status lines, the pending markers cleared
  • the page wiring: ID change → notice + button; button → session, cards, notice, then the
    shown report refreshes like after Analyze

Run in .venv:  .venv/bin/python test_resume.py
"""
import json
import tempfile
from pathlib import Path

import gradio as gr

import app
import ui_shell as UI
import test_report


def _entry(pid, time_iso, f0=30.0):
    """A result as do_analyze keeps it in the session (test_report's fixture shape)."""
    st = test_report._state(f0_b=f0, f0_p=f0 - 1.0, dur=60.0)
    e = dict(st["baseline"])
    e.update(participant=pid, time=time_iso, saved=True, face_status="ok", voice_status="ok",
             silent_speech_flag=False, provenance=app.run_provenance())
    return e


def _is_skip(v):
    return isinstance(v, dict) and v.get("__type__") == "update" and len(v) == 1


def main() -> int:
    checks = []
    real_runs = app.RUNS_DIR
    try:
        with tempfile.TemporaryDirectory(prefix="ease_resume_") as td:
            app.RUNS_DIR = Path(td) / "runs"

            # nothing saved yet
            found, skipped = app.find_saved_results("007")
            checks.append(("nothing saved → nothing found", found == {} and skipped == 0))
            note, btn = app.saved_results_offer("007", {})
            checks.append(("nothing saved → no notice, no button",
                           note == "" and btn.get("visible") is False))
            note, btn = app.saved_results_offer("   ", {})
            checks.append(("blank ID → no notice, no button", note == "" and btn.get("visible") is False))

            # two captures before (older, newer) and one after, for 007; one for 7 (another person)
            old_b = _entry("007", "2026-12-05T10:01:02.000001", f0=31.0)
            new_b = _entry("007", "2026-12-05T14:02:03.123456", f0=30.0)
            post = _entry("007", "2026-12-05T14:41:00.000002", f0=29.0)
            other = _entry("7", "2026-12-05T15:00:00.000003", f0=20.0)
            app._save_run("007", "pre", old_b)
            p_new = app._save_run("007", "pre", new_b)
            app._save_run("007", "post", post)
            app._save_run("7", "pre", other)
            # the OLDER file gets the NEWER modification time: the name decides, not mtime
            import os
            os.utime(p_new, (10**9, 10**9))

            found, skipped = app.find_saved_results("007")
            checks.append(("finds both timepoints for 007", set(found) == {"baseline", "post"}))
            checks.append(("before: the NEWEST capture by its file-name stamp (not mtime)",
                           found["baseline"]["time"] == new_b["time"]))
            checks.append(("leading zeros kept: 007 never matches participant 7",
                           found["baseline"]["participant"] == "007"
                           and app.find_saved_results("7")[0]["baseline"]["time"] == other["time"]
                           and "post" not in app.find_saved_results("7")[0]))
            e = found["baseline"]
            checks.append(("a loaded result is marked saved and loaded",
                           e.get("saved") is True and e.get("loaded") is True))
            keys_same = all(e.get(k) == new_b.get(k) for k in
                            ("face", "face_score", "voice_stress", "face_status", "voice_status",
                             "silent_speech_flag", "audio_missing", "participant", "time"))
            checks.append(("a loaded result has the session's fields and values", keys_same))

            # the same report as from memory
            mem = {"baseline": new_b, "post": post}
            disk = {"baseline": found["baseline"], "post": found["post"]}
            r_mem, r_disk = app.report(mem)[0], app.report(disk)[0]
            checks.append(("loaded results make the same report as in memory", r_mem == r_disk))

            # unreadable file and another schema: skipped and counted, never crash
            d = app.RUNS_DIR / "007_post"
            (d / "result-2026-12-05T23-59-59-000000.json").write_text("{not json", encoding="utf-8")
            old_schema = json.loads(next(d.glob("result-2026-12-05T14-41*")).read_text())
            old_schema["schema_version"] = app.RESULT_SCHEMA_VERSION - 1
            (d / "result-2026-12-05T23-59-58-000000.json").write_text(json.dumps(old_schema))
            found2, skipped2 = app.find_saved_results("007")
            checks.append(("unreadable and other-schema files skipped and counted; the good one still loads",
                           skipped2 == 2 and found2["post"]["time"] == post["time"]))

            # the offer
            note, btn = app.saved_results_offer("007", {})
            checks.append(("offer: notice names the ID and both analysis times in plain words",
                           "007" in note and "5 Dec 2026, 14:02" in note and "5 Dec 2026, 14:41" in note
                           and "before" in note.lower() and "after" in note.lower()))
            checks.append(("offer: says some saved files could not be loaded", "2 saved files" in note))
            checks.append(("offer: the button shows", btn.get("visible") is True))
            checks.append(("offer copy has no em dashes", "—" not in note))
            held = {"baseline": dict(found["baseline"]), "post": dict(found["post"])}
            note, btn = app.saved_results_offer("007", held)
            checks.append(("offer: nothing for what the session already holds (button hidden)",
                           btn.get("visible") is False and "14:02" not in note))

            # loading
            out = app.load_saved_results("007", {"post": {"participant": "X", "time": "t"}})
            st, bl_msg, po_msg, bl_stat, po_stat, note, btn, bl_pend, po_pend = out
            checks.append(("load: the session holds both saved results",
                           st["baseline"]["time"] == new_b["time"] and st["post"]["time"] == post["time"]))
            checks.append(("load: each card says what was loaded and when",
                           "loaded" in bl_msg.lower() and "5 Dec 2026" in bl_msg and "14:41" in po_msg))
            checks.append(("load: each card's status line shows the result",
                           "Analyzed" in bl_stat and "Analyzed" in po_stat))
            checks.append(("load: pending markers cleared, button hidden, notice confirms",
                           bl_pend is None and po_pend is None and btn.get("visible") is False
                           and "Generate report" in note))
            # only one timepoint saved → the other card is left alone
            app._save_run("P-9", "pre", _entry("P-9", "2026-12-05T09:00:00.000004"))
            out = app.load_saved_results("P-9", {})
            st, bl_msg, po_msg, bl_stat, po_stat, note, btn, bl_pend, po_pend = out
            checks.append(("load with only a before result: the after card is left as it is",
                           "baseline" in st and "post" not in st and _is_skip(po_msg)
                           and _is_skip(po_stat) and _is_skip(po_pend)))
            checks.append(("…and the notice says to analyze the after recording",
                           "after" in note.lower() and "Analyze" in note))
    finally:
        app.RUNS_DIR = real_runs

    # the page wiring
    demo = app.build_ui()
    by_id = {b.elem_id: b for b in demo.blocks.values() if getattr(b, "elem_id", None)}
    fns = list(demo.fns.values())
    pid, notice, btn = by_id.get("ease-participant"), by_id.get("ease-saved-notice"), by_id.get("ease-load-saved")
    checks.append(("page has the saved-results notice and a hidden secondary Load button",
                   notice is not None and isinstance(btn, gr.Button) and btn.visible is False
                   and btn.variant == "secondary" and btn.value == UI.LOAD_SAVED_LABEL))
    ch = [f for f in fns if pid is not None and (pid._id, "change") in f.targets]
    checks.append(("typing the ID → the offer (notice + button)",
                   len(ch) == 1 and [o._id for o in ch[0].outputs] == [notice._id, btn._id]))
    ld = [f for f in fns if btn is not None and (btn._id, "click") in f.targets]
    want = ["ease-before-detail", "ease-after-detail", "ease-before-status", "ease-after-status",
            "ease-saved-notice", "ease-load-saved"]
    ok = (len(ld) == 1 and ld[0].inputs[0]._id == pid._id and isinstance(ld[0].outputs[0], gr.State)
          and [o.elem_id for o in ld[0].outputs[1:7]] == want)
    checks.append(("Load button → session, both cards' message and status, notice, button, pending", ok))
    after = [f for f in fns if ld and f.trigger_after == ld[0]._id]
    checks.append(("…then the shown report refreshes, as after Analyze",
                   len(after) == 1 and after[0].outputs[0].elem_id == "ease-report-head"))

    print("── Resume a participant from saved results ──")
    good = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        good = good and passed
    print(f"\nRESULT: {'PASS ✅' if good else 'FAIL ❌'}")
    return 0 if good else 1


if __name__ == "__main__":
    raise SystemExit(main())
