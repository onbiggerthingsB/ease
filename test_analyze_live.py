#!/usr/bin/env python3
"""The Analyze buttons' live status line (display only: no measurement changes).

While one card is analyzed, its status line names the step the analysis is on (face, voice,
saving) and the seconds so far. There is no bar or percentage, because the steps take very
different times. Checks:
  • do_analyze reports steps 1, 2 and 3 in order through on_stage, and its result is the same
    with or without on_stage
  • the page handler (app.analyze_card_live) is a generator function, which Gradio needs
    to stream it
  • while the analysis runs it yields only a new status line (session, message and chart are
    gr.skip()); the last yield is analyze_card's own result and leaves the status line alone
  • an exception from the analysis still ends with a usable message, never a crash
  • the status line: the step's words, whole seconds, its own CSS kind, the text escaped

Run in .venv:  .venv/bin/python test_analyze_live.py
"""
import inspect
import time
from pathlib import Path

import gradio as gr

import app
import ui_shell as UI


def _is_skip(v):
    return isinstance(v, dict) and v.get("__type__") == "update" and len(v) == 1


def main() -> int:
    checks = []

    # ── do_analyze: the three steps, in order; same result with or without on_stage ──
    saved = (app._save_run, app._purge_clip, app.analyze_face_video, app.extract_audio_16k,
             app.run_outcomes, app.mean_volume_db)
    try:
        app._save_run = lambda *a, **k: Path("/tmp/_none")
        app._purge_clip = lambda p: None
        app.analyze_face_video = lambda p: None
        app.extract_audio_16k = lambda p: None
        app.run_outcomes = lambda w: {"available": True, "voice": None}
        app.mean_volume_db = lambda p: None
        seen = []
        st, msg, _ = app.do_analyze("sil.mp4", "rdg.mp4", "P1", "baseline", {}, on_stage=seen.append)
        checks.append(("do_analyze reports steps 1, 2, 3 in order",
                       [s.split(" · ")[0] for s in seen] == ["Step 1 of 3", "Step 2 of 3", "Step 3 of 3"]))
        checks.append(("each step names what it reads",
                       "face" in seen[0] and "voice" in seen[1] and "saving" in seen[2]))
        st0, msg0, _ = app.do_analyze("sil.mp4", "rdg.mp4", "P1", "baseline", {})
        same = ({k: v for k, v in st["baseline"].items() if k != "time"}
                == {k: v for k, v in st0["baseline"].items() if k != "time"})
        checks.append(("on_stage changes nothing in the result", same and msg == msg0))
        # a refused Analyze (no Participant ID) reports no step
        refused = []
        app.do_analyze("sil.mp4", "rdg.mp4", "  ", "baseline", {}, on_stage=refused.append)
        checks.append(("a refused Analyze reports no step", refused == []))
    finally:
        (app._save_run, app._purge_clip, app.analyze_face_video, app.extract_audio_16k,
         app.run_outcomes, app.mean_volume_db) = saved

    # ── the page handler: a generator that streams the status line ──
    checks.append(("analyze_card_live is a generator function (Gradio streams it)",
                   inspect.isgeneratorfunction(app.analyze_card_live)))

    real_card = app.analyze_card
    try:
        def fake_card(sil, rdg, pid, label, state, on_stage=None):
            on_stage("Step 1 of 3 · reading the face in the silent clip")
            time.sleep(0.7)
            on_stage("Step 2 of 3 · measuring the voice in the description clip")
            time.sleep(0.7)
            return {"baseline": {"ok": 1}}, "MSG", "CHART"
        app.analyze_card = fake_card
        outs = list(app.analyze_card_live("s.mp4", "r.mp4", "P1", "baseline", {}))
        mid, last = outs[:-1], outs[-1]
        checks.append(("yields at least one status line before the result", len(mid) >= 2))
        checks.append(("while running, only the status line changes",
                       all(_is_skip(o[0]) and _is_skip(o[1]) and _is_skip(o[2]) for o in mid)))
        lines = [o[3] for o in mid]
        checks.append(("the status line shows step 1, then step 2",
                       any("Step 1 of 3" in l for l in lines) and any("Step 2 of 3" in l for l in lines)
                       and max(i for i, l in enumerate(lines) if "Step 1 of 3" in l)
                       < min(i for i, l in enumerate(lines) if "Step 2 of 3" in l)))
        checks.append(("the last yield is the analysis result, status line left alone",
                       last[:3] == ({"baseline": {"ok": 1}}, "MSG", "CHART") and _is_skip(last[3])))

        def boom(*a, **k):
            raise RuntimeError("worker exploded")
        app.analyze_card = boom
        outs = list(app.analyze_card_live("s.mp4", "r.mp4", "P1", "baseline", {"keep": 1}))
        st, msg, chart, status = outs[-1]
        checks.append(("an exception ends with a usable message (no crash)",
                       st == {"keep": 1} and "Analysis error" in msg and "worker exploded" in msg))
        # ── the page's lock: while one card is analyzed, both Analyze buttons and Start over are
        # disabled (another Analyze or a reset mid-run would be overwritten by this run's result)
        app.analyze_card = fake_card
        outs = list(app.analyze_card_page("s.mp4", "r.mp4", "P1", "baseline", {}))
        locked = {"__type__": "update", "interactive": False}
        checks.append(("lock: the first update disables both Analyze buttons and Start over",
                       len(outs[0]) == 7 and all(o == locked for o in outs[0][4:])))
        checks.append(("lock: later updates leave the buttons alone",
                       all(_is_skip(o) for out in outs[1:] for o in out[4:])))
        checks.append(("lock: the result is analyze_card_live's",
                       outs[-1][:4] == ({"baseline": {"ok": 1}}, "MSG", "CHART", outs[-1][3])
                       and _is_skip(outs[-1][3])))
        checks.append(("unlock: all three buttons enabled again",
                       app.unlock_buttons() == ({"__type__": "update", "interactive": True},) * 3))
    finally:
        app.analyze_card = real_card

    # ── the page wiring: lock on click, unlock as the chain's LAST step (after the used clips
    # are cleared, so a click can no longer send the deleted clips) ──
    demo = app.build_ui()
    by_id = {b.elem_id: b for b in demo.blocks.values() if getattr(b, "elem_id", None)}
    fns = list(demo.fns.values())
    buttons = [by_id["ease-before-analyze"]._id, by_id["ease-after-analyze"]._id, by_id["ease-reset"]._id]
    for side in ("before", "after"):
        click = [f for f in fns if (by_id[f"ease-{side}-analyze"]._id, "click") in f.targets]
        ok = len(click) == 1 and [o._id for o in click[0].outputs[4:]] == buttons
        checks.append((f"{side}: Analyze outputs include both Analyze buttons and Start over", ok))
        chain, cur = [], click[0] if click else None
        while cur is not None:
            nxt = [f for f in fns if f.trigger_after == cur._id]
            cur = nxt[0] if len(nxt) == 1 else None
            if cur is not None:
                chain.append(cur)
        checks.append((f"{side}: the chain's last step unlocks the three buttons",
                       bool(chain) and chain[-1].fn is app.unlock_buttons
                       and [o._id for o in chain[-1].outputs] == buttons))

    # ── the status line itself ──
    line = UI.card_running_html("Step 2 of 3 · measuring the voice", 12.7)
    checks.append(("running line: step words + whole seconds",
                   "Step 2 of 3 · measuring the voice" in line and "12 s" in line))
    checks.append(("running line has its own kind (CSS: no fade on every tick)",
                   "ease-status--running" in line and 'role="status"' in line))
    checks.append(("running line before the first step says it is starting",
                   "Starting" in UI.card_running_html(None, 0)))
    checks.append(("running line escapes its text",
                   "<b>" not in UI.card_running_html("<b>x</b>", 1)))
    css = (Path(__file__).parent / "static" / "ease.css").read_text()
    checks.append(("CSS: the running line does not re-fade on every update",
                   ".ease-status--running" in css))

    print("── Analyze live status line ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
