"""Page-shell test for the cleaned-up UI (run in .venv).

Checks the parts of the new page shell that must not drift:
  • ui_shell copy — the "How this works" facts (built-in camera app, OpenFace 3.0 AU
    occurrence scores 0–1, brow/forehead composite mostly AU01, openSMILE eGeMAPS,
    non-commercial licences, clips deleted after analysis) and no smile / Photo Booth /
    venv / runs-path wording anywhere in the page copy.
  • card_status_html() — idle / analyzed ✓ / analyzed with warnings / stale / NOT saved (which
    says to upload the clips again: they are deleted all the same), HTML-escaped;
    status_after_upload / status_after_analyze keep "new clip not analyzed yet" until do_analyze
    really replaces the result (a refused or failed Analyze never shows ✓). When the card's clips
    are gone from disk after an Analyze that did not replace the result (it failed partway), the
    line says the clips were deleted and to upload them again — kept in the pending marker
    ("deleted") through a further click on the emptied slots, until the next upload.
    A capture that already fails a v2 blocking check on its own (too few face frames, a face in
    too few frames, a description clip too short) is a warning naming each reason and saying to
    re-record now — never "Analyzed ✓" — and do_analyze's card message says the same.
  • the report on screen: report_basis / report_is_stale — once an Analyze replaces the before
    or after result, the old headline, table and details give way to one "Results changed —
    press Generate report" line (a refused Analyze, or no report on screen, changes nothing).
  • launch_port() — EASE_PORT override, default 7860, malformed values refused; __main__
    really launches on it. launch_inbrowser() — a developer run opens a browser tab, a start by
    the EASE manager (EASE_VERSION set) does not (the manager opens its own window).
  • app.build_ui() — the layout hooks exist, "How this works" starts closed, button
    hierarchy, and every handler keeps the same fn, inputs and outputs order as before the
    redesign; the added status refreshers only run after them, are private, write only their
    OWN card's status line (+ its pending marker), and the upload ones mark the card stale; the
    Analyze ones also read their own card's two slots (nothing else). The Analyze buttons go
    through app.analyze_card: a slot whose clip is already gone from disk (a click before the
    slots were emptied) is refused with UI.CLIPS_GONE_MD and do_analyze never runs.
    The report followers: Generate report records the report's basis; after each Analyze (and
    its status refresher) one private check swaps a stale report for the one-line note; Reset
    clears the basis.
  • the report area — the chart draws no label badge over its own first title (show_label off)
    but keeps its accessible name (alt text); no "open the details" checkbox under the report:
    Generate report renders the details CLOSED and their own ▶ opens them.
  • the clip slots after Analyze — last in each Analyze chain, one private follower empties
    exactly that card's slots whose clip is gone from disk (UI.clip_deleted: do_analyze deleted
    it); a clip still on disk (a refused Analyze) or an empty slot is left alone.
    (test_upload_ui.py runs it on real files after a completed, a failed and a refused Analyze.)
  • the card / report wording: no smile / Duchenne / AU06 / AU12, the AU score described as an
    uncalibrated occurrence score, reset + empty report show the new placeholder; a card message
    that asks for another Analyze (a capture v2 will not score, a save failure) also says to
    upload both clips again (UI.REANALYZE_NOTE), a clean one does not.
  • "About this install": the fingerprint is promised to match only on laptops of the same model
    (the measurements move in the 6th digit with the processor), not on every laptop.

No media, no models; the only files written are two throwaway clip stand-ins in a temp folder.
Run:  .venv/bin/python test_ui_shell.py     (exit 0 = PASS, 1 = FAIL)
"""
import inspect
import re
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


def _copy_checks(checks):
    how = UI.HOW_IT_WORKS_MD
    for needle in ("built-in camera app", "OpenFace 3.0", "uncalibrated occurrence score", "0 to 1",
                   "brow/forehead composite", "AU01", "openSMILE", "eGeMAPS", "~2 min",
                   "MediaPipe", "never counted",
                   "non-commercial research use only", "deleted right after", "only the resulting numbers"):
        checks.append((f"How this works says {needle!r}", needle in how))
    checks.append(("AU score is not described as a probability ('how likely')", "how likely" not in how))
    all_copy = " ".join(str(v) for k, v in vars(UI).items()
                        if k.isupper() and isinstance(v, (str, dict)))
    low = all_copy.lower()
    # "smile" as a word, not inside "openSMILE"
    checks.append(("page copy has no smile marker", not re.search(r"(?<![a-z])smil", low)))
    for banned in ("photo booth", ".venv", "runs/", "duchenne"):
        checks.append((f"page copy has no {banned!r}", banned not in low))
    checks.append(("clip labels are the plain ones",
                   UI.CLIP_LABELS == {"silent": "Silent clip · face · ~20 s",
                                      "reading": "Picture description · voice · ~2 min"}))
    checks.append(("page title", UI.PAGE_TITLE == "EASE · Face & Voice Markers"))
    checks.append(("About note: the same fingerprint is promised only for laptops of the same model",
                   "same model on the same version" in UI.ABOUT_NOTE and "processor" in UI.ABOUT_NOTE
                   and "Laptops on the same version should show the same fingerprint" not in UI.ABOUT_NOTE))
    checks.append(("re-analyze note: both clips, uploaded again from the camera app's folder",
                   "upload **both** clips again" in UI.REANALYZE_NOTE and "camera app" in UI.REANALYZE_NOTE
                   and UI.REANALYZE_NOTE in UI.CLIPS_GONE_MD and "Nothing was analyzed" in UI.CLIPS_GONE_MD))


def _status_checks(checks):
    ok_entry = {"face_status": "ok", "voice_status": "ok"}
    idle = UI.card_status_html({}, "baseline")
    checks.append(("status: nothing analyzed → Not analyzed yet",
                   "Not analyzed yet" in idle and "ease-status--idle" in idle))
    checks.append(("status: None state → Not analyzed yet",
                   "Not analyzed yet" in UI.card_status_html(None, "post")))
    ok = UI.card_status_html({"baseline": ok_entry}, "baseline")
    checks.append(("status: both channels ok → Analyzed ✓",
                   "Analyzed ✓" in ok and "ease-status--ok" in ok))
    checks.append(("status: reads only its own timepoint",
                   "Not analyzed yet" in UI.card_status_html({"baseline": ok_entry}, "post")))
    speech = UI.card_status_html(
        {"post": {"face_status": "ok (speech detected)", "voice_status": "ok"}}, "post")
    checks.append(("status: speech in silent clip → warning",
                   "Analyzed with warnings" in speech and "speech" in speech
                   and "ease-status--warn" in speech))
    two = UI.card_status_html(
        {"post": {"face_status": "no face", "voice_status": "no audio"}}, "post")
    checks.append(("status: lists every channel warning",
                   "no face found" in two and "no audio" in two))
    odd = UI.card_status_html({"post": {"face_status": "<b>new</b>", "voice_status": "ok"}}, "post")
    checks.append(("status: unknown status shown, HTML-escaped",
                   "&lt;b&gt;new&lt;/b&gt;" in odd and "<b>" not in odd))
    stale = UI.card_status_html({"baseline": ok_entry}, "baseline", stale=True)
    checks.append(("status: new upload after analysis → stale note",
                   "ease-status--stale" in stale and "earlier result" in stale))
    checks.append(("status: new upload before any analysis → still Not analyzed yet",
                   "Not analyzed yet" in UI.card_status_html({}, "baseline", stale=True)))
    unsaved = UI.card_status_html({"baseline": dict(ok_entry, saved=False)}, "baseline")
    checks.append(("status: result NOT saved → error line, never 'Analyzed ✓'",
                   "NOT saved" in unsaved and "ease-status--error" in unsaved and "✓" not in unsaved))
    checks.append(("status: result NOT saved → says to upload the clips again (they were deleted all the same)",
                   "upload the clips again and analyze again" in unsaved))
    checks.append(("status: saved=True → Analyzed ✓",
                   "Analyzed ✓" in UI.card_status_html({"baseline": dict(ok_entry, saved=True)}, "baseline")))

    # a capture scoring v2 will not score whatever the other timepoint is: say so while the
    # participant is still there (the report would only say so at Generate report)
    weak = dict(ok_entry, saved=True, face={"tension_au": 0.1, "n_frames": 6, "det_rate": 0.3},
                voice_stress={"F0_mean_semitone": 28.0, "duration_s": 8.0})
    h = UI.card_status_html({"baseline": weak}, "baseline")
    checks.append(("status: a capture failing a v2 blocking check → warning colour, never 'Analyzed ✓'",
                   "ease-status--warn" in h and "✓" not in h))
    checks.append(("…names each reason plainly (frames, face found, clip length) and says re-record now",
                   all(w in h for w in ("too few face frames analysed before (6, need at least 10)",
                                        "face found in only 30% of sampled frames before (need at least 60%)",
                                        "description clip too short before (8 s, need at least 20 s)",
                                        "will not be scored", "re-record now"))))
    checks.append(("…on the after card in 'after' words",
                   "analysed after (6" in UI.card_status_html({"post": weak}, "post")))
    no_audio = dict(weak, voice_stress=None, voice_status="no audio")
    h2 = UI.card_status_html({"post": no_audio}, "post")
    checks.append(("…together with the channel warnings (no audio + face reasons)",
                   "no audio" in h2 and "too few face frames" in h2 and "clip too short" not in h2))
    fine = dict(ok_entry, face={"tension_au": 0.1, "n_frames": 20, "det_rate": 1.0},
                voice_stress={"F0_mean_semitone": 28.0, "duration_s": 60.0})
    checks.append(("status: enough frames, face found, long enough clip → Analyzed ✓",
                   "Analyzed ✓" in UI.card_status_html({"baseline": fine}, "baseline")))
    old_fmt = dict(ok_entry, face={"tension_au": 0.1}, voice_stress={"F0_mean_semitone": 28.0})
    checks.append(("status: an older capture without frame counts / clip length → Analyzed ✓ (no false alarm)",
                   "Analyzed ✓" in UI.card_status_html({"baseline": old_fmt}, "baseline")))

    # the report on screen vs the results it was built from
    s1 = {"baseline": dict(ok_entry, time="T1"), "post": dict(ok_entry, time="T2")}
    basis = UI.report_basis(s1)
    checks.append(("report basis = the before / after entries' time stamps",
                   basis == ("T1", "T2") and UI.report_basis({}) == (None, None)))
    checks.append(("report not stale while neither result was replaced (e.g. a refused Analyze)",
                   not UI.report_is_stale(s1, basis) and not UI.report_is_stale(s1, list(basis))))
    checks.append(("report stale once an Analyze replaced the before or the after result",
                   UI.report_is_stale(dict(s1, baseline=dict(ok_entry, time="T3")), basis)
                   and UI.report_is_stale(dict(s1, post=dict(ok_entry, time="T4")), basis)))
    checks.append(("no report on screen (basis None, e.g. after Reset) → never stale",
                   not UI.report_is_stale(dict(s1, baseline=dict(ok_entry, time="T3")), None)))
    checks.append(("stale note: one line, says the results changed and to press Generate report",
                   "\n" not in UI.REPORT_STALE_MD and "Results changed" in UI.REPORT_STALE_MD
                   and "Generate report" in UI.REPORT_STALE_MD))

    # upload → (refused / failed) Analyze → the stale note must survive
    old = {"baseline": dict(ok_entry, time="T1", saved=True)}
    html_u, pending = UI.status_after_upload(old, "baseline")
    checks.append(("after upload: stale note + pending remembers the entry seen",
                   "earlier result" in html_u and pending == {"seen": "T1"}))
    html_a, keep = UI.status_after_analyze(old, "baseline", pending)      # state unchanged = refused
    checks.append(("refused/failed Analyze (entry unchanged) → stale note kept, not ✓",
                   "earlier result" in html_a and "✓" not in html_a and keep == pending))
    new = {"baseline": dict(ok_entry, time="T2", saved=True)}
    html_b, cleared = UI.status_after_analyze(new, "baseline", keep)      # entry replaced
    checks.append(("Analyze that replaced the entry → Analyzed ✓, pending cleared",
                   "Analyzed ✓" in html_b and cleared is None))
    html_c, keep2 = UI.status_after_analyze({}, "post", UI.status_after_upload({}, "post")[1])
    checks.append(("refused Analyze with no earlier result → 'Not analyzed. See the message below'",
                   "Not analyzed" in html_c and "✓" not in html_c and keep2 == {"seen": None}))
    html_d, _ = UI.status_after_analyze(dict(new, baseline=dict(new["baseline"], saved=False)),
                                         "baseline", keep)
    checks.append(("replaced but NOT saved → error line, not ✓", "NOT saved" in html_d and "✓" not in html_d))

    # an Analyze that did not replace the entry, with the card's clips gone from disk (do_analyze
    # failed partway and deleted them all the same) → "the clips were deleted; upload them again"
    on_disk = app.__file__                                   # exists; never handed to do_analyze
    gone = str(Path(app.__file__).with_name("no-such-clip-ease-test.mp4"))
    deleted_line = "Not analyzed: the clips were deleted, so upload them again"
    html_e, keep_e = UI.status_after_analyze(old, "baseline", pending, (gone, gone))
    checks.append(("failed Analyze, clips gone → 'the clips were deleted; upload them again' (+ the earlier "
                   "result), not ✓, marker kept and marked deleted",
                   deleted_line in html_e and "earlier result" in html_e and "✓" not in html_e
                   and keep_e == dict(pending, deleted=True)))
    html_f, keep_f = UI.status_after_analyze(old, "baseline", keep_e, (None, None))
    checks.append(("…a further click on the emptied slots (refused) → the line keeps saying so",
                   deleted_line in html_f and keep_f == keep_e))
    checks.append(("…a new upload starts a fresh marker (no 'deleted')",
                   UI.status_after_upload(old, "baseline")[1] == {"seen": "T1"}))
    html_g, keep_g = UI.status_after_analyze({}, "post", {"seen": None}, (gone, None))
    checks.append(("failed Analyze with no earlier result, one clip gone → the same line, no earlier-result note",
                   deleted_line in html_g and "earlier result" not in html_g and keep_g == {"seen": None, "deleted": True}))
    html_h, keep_h = UI.status_after_analyze(old, "baseline", pending, (on_disk, on_disk))
    checks.append(("refused Analyze, clips still on disk → the usual 'new clip not analyzed yet' line",
                   "deleted" not in html_h and "earlier result" in html_h and keep_h == pending))
    html_i, cleared_i = UI.status_after_analyze(new, "baseline", keep, (gone, gone))
    checks.append(("entry replaced (clips deleted after a completed Analyze) → Analyzed ✓, marker cleared",
                   "Analyzed ✓" in html_i and cleared_i is None))

    # an upload slot's clip after Analyze: empty the slot only when the clip is gone from disk
    checks.append(("clip_deleted: a clip no longer on disk → True (the slot is emptied)",
                   not Path(gone).exists() and UI.clip_deleted(gone) is True))
    checks.append(("clip_deleted: a clip still on disk (refused Analyze) → False (kept for the retry)",
                   UI.clip_deleted(on_disk) is False and UI.clip_deleted(Path(on_disk)) is False))
    checks.append(("clip_deleted: an empty slot (None / '') → False", UI.clip_deleted(None) is False
                   and UI.clip_deleted("") is False))
    checks.append(("clip_deleted: never raises on an odd value", UI.clip_deleted(123) is False))


def _port_checks(checks):
    checks.append(("port: default 7860", UI.launch_port({}) == 7860))
    checks.append(("port: blank EASE_PORT → 7860", UI.launch_port({"EASE_PORT": "  "}) == 7860))
    checks.append(("port: EASE_PORT=7871 → 7871", UI.launch_port({"EASE_PORT": "7871"}) == 7871))
    checks.append(("port: whitespace trimmed", UI.launch_port({"EASE_PORT": " 7871\n"}) == 7871))
    for bad in ("abc", "78.5", "0", "70000", "-1"):
        try:
            UI.launch_port({"EASE_PORT": bad})
            refused = False
        except ValueError:
            refused = True
        checks.append((f"port: EASE_PORT={bad!r} refused (no silent fallback to 7860)", refused))
    main_src = open(app.__file__, encoding="utf-8").read().split('if __name__ == "__main__":')[-1]
    checks.append(("__main__ launches on UI.launch_port() (EASE_PORT path really used)",
                   "port = UI.launch_port()" in main_src and "server_port=port" in main_src
                   and "server_port=7860" not in main_src))
    # the manager's `start` sets EASE_VERSION and opens its own app window: no second browser tab
    checks.append(("inbrowser: a developer run (no EASE_VERSION) opens a browser tab",
                   UI.launch_inbrowser({}) is True))
    checks.append(("inbrowser: blank EASE_VERSION counts as unset → tab",
                   UI.launch_inbrowser({"EASE_VERSION": " \n"}) is True))
    checks.append(("inbrowser: started by the manager (EASE_VERSION set) → no tab",
                   UI.launch_inbrowser({"EASE_VERSION": "2026.10.28.1"}) is False))
    checks.append(("inbrowser: other launcher variables alone (EASE_PORT, EASE_DATA_DIR) → tab",
                   UI.launch_inbrowser({"EASE_PORT": "7871", "EASE_DATA_DIR": "/tmp/x"}) is True))
    checks.append(("__main__ passes inbrowser=UI.launch_inbrowser() (never a hard-coded inbrowser=True)",
                   "inbrowser=UI.launch_inbrowser()" in main_src and "inbrowser=True" not in main_src))


def _ui_checks(checks):
    demo = app.build_ui()
    by_id = {b.elem_id: b for b in demo.blocks.values() if getattr(b, "elem_id", None)}
    for hook in ("ease-header", "ease-step-participant", "ease-step-recordings",
                 "ease-step-results", "ease-card-before", "ease-card-after",
                 "ease-report-area", "ease-report-head", "ease-report-md", "ease-report-chart", "ease-how"):
        checks.append((f"layout hook #{hook} present", hook in by_id))

    how = by_id.get("ease-how")
    checks.append(('"How this works" starts closed',
                   isinstance(how, gr.Accordion) and how.open is False))
    gen, dl, rst = by_id.get("ease-generate"), by_id.get("ease-download"), by_id.get("ease-reset")
    checks.append(("Generate report is the primary button",
                   isinstance(gen, gr.Button) and gen.variant == "primary"))
    checks.append(("Download CSV is a secondary DownloadButton",
                   isinstance(dl, gr.DownloadButton) and dl.variant == "secondary"))
    checks.append(("Reset session is secondary and small",
                   isinstance(rst, gr.Button) and rst.variant == "secondary" and rst.size == "sm"))
    pid = by_id.get("ease-participant")
    checks.append(("Participant ID has no sticky default",
                   isinstance(pid, gr.Textbox) and pid.value == ""))

    vids = {side: (by_id[f"ease-{side}-silent"], by_id[f"ease-{side}-reading"])
            for side in ("before", "after")}
    checks.append(("clip slots carry the plain labels",
                   all(s.label == UI.CLIP_LABELS["silent"] and r.label == UI.CLIP_LABELS["reading"]
                       for s, r in vids.values())))
    checks.append(("clip slots are compact",
                   all(v.height == UI.CLIP_SLOT_HEIGHT for pair in vids.values() for v in pair)))

    states = [b for b in demo.blocks.values() if isinstance(b, gr.State)]
    fns0 = list(demo.fns.values())
    bl_click = [f for f in fns0 if (by_id["ease-before-analyze"]._id, "click") in f.targets]
    session = bl_click[0].inputs[3] if bl_click else None
    checks.append(("session State + one pending State per card + the report's basis",
                   isinstance(session, gr.State) and len(states) == 4))
    chart, report_md, report_head = by_id["ease-report-chart"], by_id["ease-report-md"], by_id["ease-report-head"]
    # The chart: Gradio draws a visible label as a badge over the image's top-left corner — on
    # the chart's own first title. No badge; the name stays for screen readers (alt text).
    cfg = chart.get_config()
    checks.append(("chart: no label badge drawn over the chart (show_label off)",
                   isinstance(chart, gr.Image) and chart.show_label is False and cfg.get("show_label") is False))
    checks.append(("chart: keeps an accessible name (alt text = the chart's label)",
                   bool(UI.CHART_LABEL) and chart.alt_text == UI.CHART_LABEL
                   and cfg.get("alt_text") == UI.CHART_LABEL and chart.label == UI.CHART_LABEL))
    # No checkbox re-rendering the report with the details open (the details have their own ▶)
    checks.append(("no 'open the details' checkbox on the page",
                   not any(isinstance(b, gr.Checkbox) for b in demo.blocks.values())
                   and "ease-report-voice-detail" not in by_id and not hasattr(UI, "VOICE_DETAIL_LABEL")))

    fns = list(demo.fns.values())

    def deps_on(block, event):
        return [f for f in fns if (block._id, event) in f.targets]

    def same(blocks_a, blocks_b):
        return [b._id for b in blocks_a] == [b._id for b in blocks_b]

    # .upload → _ensure_previewable(video) → video, for all four slots
    for side, pair in vids.items():
        for v in pair:
            d = deps_on(v, "upload")
            checks.append((f"{v.elem_id}: upload → _ensure_previewable(same slot)",
                           len(d) == 1 and d[0].fn is app._ensure_previewable
                           and same(d[0].inputs, [v]) and same(d[0].outputs, [v])))

    # Analyze → do_analyze(silent, reading, participant, <label>, session) → session, detail, chart,
    # streamed with this card's status line (named steps + seconds) as the progress
    spy = {}
    real = app.do_analyze
    def _spy_analyze(sil, rdg, p, label, s, on_stage=None):
        spy.setdefault("labels", []).append(label)
        return s, "", None                     # do_analyze's shape: session, message, chart
    app.do_analyze = _spy_analyze
    try:
        for side, label in (("before", "baseline"), ("after", "post")):
            sil, rdg = vids[side]
            d = deps_on(by_id[f"ease-{side}-analyze"], "click")
            wired = (len(d) == 1
                     and same(d[0].inputs, [sil, rdg, pid, session])
                     and same(d[0].outputs, [session, by_id[f"ease-{side}-detail"], chart,
                                             by_id[f"ease-{side}-status"], by_id["ease-before-analyze"],
                                             by_id["ease-after-analyze"], by_id["ease-reset"]]))
            if wired:
                _final(d[0].fn(None, None, "P-1", {}))
            checks.append((f"Analyze {side}: same inputs; outputs + this card's status line + the "
                           "two Analyze buttons and Start over (locked while it runs)", wired))
            checks.append((f"Analyze {side}: streams (its status line is the progress, no spinner)",
                           wired and inspect.isgeneratorfunction(d[0].fn)
                           and d[0].show_progress == "hidden"))
            checks.append((f"Analyze {side}: calls do_analyze with label {label!r}",
                           wired and spy.get("labels", [None])[-1] == label))
            # a slot still naming a clip that is gone (a click before the slots were emptied)
            gone = str(Path(app.__file__).with_name("no-such-clip-ease-test.mp4"))
            n_calls, st0 = len(spy.get("labels", [])), {"baseline": {"time": "T1"}}
            out = _final(d[0].fn(gone, gone, "P-1", st0)) if wired else None
            checks.append((f"Analyze {side}: a slot whose clip is gone → refused (UI.CLIPS_GONE_MD), do_analyze "
                           "never called, the session and the chart left as they are",
                           wired and len(spy.get("labels", [])) == n_calls
                           and out == (st0, UI.CLIPS_GONE_MD, gr.skip()) and out[0] is st0))
    finally:
        app.do_analyze = real

    d = deps_on(gen, "click")
    checks.append(("Generate report click → report_view(session) → head, chart, body",
                   len(d) == 1 and d[0].fn is app.report_view
                   and same(d[0].inputs, [session])
                   and same(d[0].outputs, [report_head, chart, report_md])))
    if len(d) == 1:
        import test_report  # its minimal before/after state (no media)
        _h, _c, body = d[0].fn(test_report._state(f0_b=30.0, f0_p=29.0, dur=60.0))
        checks.append(("Generate report renders the details CLOSED (their own ▶ opens them)",
                       "<details>" in body and "<details open>" not in body))
    def _flat(block):  # gradio may wrap form inputs in an unnamed gr.Form
        for c in block.children:
            yield from (_flat(c) if c.elem_id is None and getattr(c, "children", None) else [c])
    checks.append(("report area reads top → bottom: headline, chart, table/details (nothing under it)",
                   [c.elem_id for c in _flat(by_id["ease-report-area"])]
                   == ["ease-report-head", "ease-report-chart", "ease-report-md"]))
    d = deps_on(dl, "click")
    checks.append(("Download CSV → export_csv(session) → download button",
                   len(d) == 1 and d[0].fn is app.export_csv
                   and same(d[0].inputs, [session]) and same(d[0].outputs, [dl])))
    d = deps_on(rst, "click")
    all_vids = [vids["before"][0], vids["before"][1], vids["after"][0], vids["after"][1]]
    checks.append(("Reset → reset_session(4 clips) → the 9 outputs in order + the report head",
                   len(d) == 1 and d[0].fn is app.reset_session
                   and same(d[0].inputs, all_vids)
                   and same(d[0].outputs, [session, by_id["ease-before-detail"],
                                           by_id["ease-after-detail"], chart, *all_vids, report_md,
                                           report_head])))

    # Added followers: chained after a handler, private. Status refreshers write only their own
    # card's status line (+ pending); the report followers keep the report honest.
    st = {"before": by_id["ease-before-status"], "after": by_id["ease-after-status"]}
    status_ids = {b._id for b in st.values()}
    vid_ids = {v._id for pair in vids.values() for v in pair}
    primary_ids = {f._id for f in fns if f.trigger_after is None}
    by_fid = {f._id: f for f in fns}
    all_followers = [f for f in fns if f.trigger_after is not None]
    followers = [f for f in all_followers if any(o._id in status_ids for o in f.outputs)]
    clip_f = [f for f in all_followers if any(o._id in vid_ids for o in f.outputs)]
    report_f = [f for f in all_followers if f not in followers and f not in clip_f]
    gen_f = [f for f in report_f if by_fid[f.trigger_after].targets == [(gen._id, "click")]]
    basis = gen_f[0].outputs[0] if len(gen_f) == 1 and len(gen_f[0].outputs) == 1 else None
    pend = [b for b in states if b is not session and b is not basis]
    pend_ids = {b._id for b in pend}
    checks.append(("7 status refreshers (4 uploads + 2 analyze + reset)", len(followers) == 7))
    checks.append(("refreshers only run after an existing handler",
                   all(f.trigger_after in primary_ids for f in followers)))
    an_clicks = {by_id[f"ease-{s}-analyze"]._id: s for s in ("before", "after")}

    def _reads_ok(f):
        side = an_clicks.get(by_fid[f.trigger_after].targets[0][0])
        own = {v._id for v in vids[side]} if side else set()       # the Analyze ones: their card's slots
        return (f.inputs and f.inputs[0]._id == session._id
                and {i._id for i in f.inputs[1:]} <= pend_ids | own
                and (not side or [i._id for i in f.inputs[2:]] == [v._id for v in vids[side]]))
    checks.append(("refreshers read only the session (+ a pending marker; the Analyze ones also their own "
                   "card's two slots), write only status lines (+ pending; Reset's also clears the report's basis)",
                   isinstance(basis, gr.State) and len(pend) == 2
                   and all(_reads_ok(f)
                           and {o._id for o in f.outputs} <= status_ids | pend_ids | {basis._id}
                           for f in followers)))
    checks.append(("all added followers are not public API endpoints",
                   all(f.api_visibility == "private" for f in all_followers)
                   and len(all_followers) == len(followers) + len(report_f) + len(clip_f)))

    # report followers: Generate report records the basis; after each Analyze's status
    # refresher one check replaces a stale report with the one-line note
    checks.append(("Generate report records the report's basis (session → basis)",
                   len(gen_f) == 1
                   and all(f.fn is UI.report_basis and same(f.inputs, [session]) and same(f.outputs, [basis])
                           for f in gen_f)))
    # the other followers: the stale-report checks, the saved-results offer refreshed after each
    # Analyze, and the unlock that ends each Analyze chain (nothing else may hide among them)
    other_f = [f for f in report_f if f not in gen_f]
    load_click = [(by_id["ease-load-saved"]._id, "click")]
    stale_all = [f for f in other_f if same(f.outputs, [report_head, report_md, basis])]
    stale_f = [f for f in stale_all if by_fid[f.trigger_after].targets != load_click]
    stale_load = [f for f in stale_all if by_fid[f.trigger_after].targets == load_click]
    offer_f = [f for f in other_f if same(f.outputs, [by_id["ease-saved-notice"], by_id["ease-load-saved"]])]
    unlock_f = [f for f in other_f if f.fn is app.unlock_buttons]
    an_ref = {by_fid[f.trigger_after].targets[0][0]: f._id for f in followers
              if by_fid[f.trigger_after].targets[0][1] == "click"}
    checks.append(("one stale-report check after each Analyze's status refresher (session, basis → head, body, basis)",
                   len(stale_f) == 2
                   and {f.trigger_after for f in stale_f}
                   == {an_ref.get(by_id[f"ease-{s}-analyze"]._id) for s in ("before", "after")}
                   and all(same(f.inputs, [session, basis]) and same(f.outputs, [report_head, report_md, basis])
                           for f in stale_all)))
    checks.append(("…and one after Load saved results; after each Analyze one offer refresh and one unlock; "
                   "no other report followers",
                   len(stale_load) == 1 and len(offer_f) == 2 and len(unlock_f) == 2
                   and len(other_f) == len(stale_all) + len(offer_f) + len(unlock_f)))
    if stale_f:
        s_old = {"baseline": {"face_status": "ok", "voice_status": "ok", "time": "T1"},
                 "post": {"face_status": "ok", "voice_status": "ok", "time": "T2"}}
        s_new = dict(s_old, baseline=dict(s_old["baseline"], time="T3"))
        out_new = stale_f[0].fn(s_new, ("T1", "T2"))
        out_same = stale_f[0].fn(s_old, ("T1", "T2"))
        out_none = stale_f[0].fn(s_new, None)
        skip = gr.skip()
        checks.append(("…re-analyzed after the report → the one-line note, the body emptied, the basis cleared",
                       out_new == (UI.REPORT_STALE_MD, "", None)))
        checks.append(("…nothing replaced (refused Analyze) or no report on screen → the report is left alone",
                       out_same == (skip, skip, skip) and out_none == (skip, skip, skip)))

    # clip slots: last in each Analyze chain (after its stale-report check), one private follower
    # reads and writes ONLY that card's two slots and empties those whose clip is gone from disk
    stale_after = {by_fid[f.trigger_after].trigger_after: f._id for f in stale_f}  # analyze click → its check
    checks.append(("2 clip-slot followers (one per card), none on any other event", len(clip_f) == 2))
    for side in ("before", "after"):
        sil, rdg = vids[side]
        click_id = next((f._id for f in fns if f.targets == [(by_id[f"ease-{side}-analyze"]._id, "click")]), None)
        mine = [f for f in clip_f if same(f.outputs, [sil, rdg])]
        wired = (len(mine) == 1 and same(mine[0].inputs, [sil, rdg])
                 and mine[0].trigger_after == stale_after.get(click_id))
        checks.append((f"{side}: the clip-slot follower runs last in its Analyze chain, reads + writes only this card's slots",
                       wired))
        if wired:
            fn, skip = mine[0].fn, gr.skip()
            on_disk, gone = app.__file__, str(Path(app.__file__).with_name("no-such-clip-ease-test.mp4"))
            checks.append((f"{side}: …both clips deleted by do_analyze → both slots emptied",
                           fn(gone, gone) == (None, None)))
            checks.append((f"{side}: …clips still on disk (refused Analyze) → both slots kept",
                           fn(on_disk, on_disk) == (skip, skip)))
            checks.append((f"{side}: …one slot empty, the other's clip deleted → only that one emptied",
                           fn(None, gone) == (skip, None) and fn(gone, None) == (None, skip)))
    ok_entry = {"face_status": "ok", "voice_status": "ok", "time": "T1", "saved": True}
    for side, label in (("before", "baseline"), ("after", "post")):
        mine, other = st[side], st["after" if side == "before" else "before"]
        ups = [f for f in followers for v in vids[side] if by_fid[f.trigger_after].targets == [(v._id, "upload")]]
        checks.append((f"{side}: 2 upload refreshers, each writing ONLY this card's status + pending",
                       len(ups) == 2 and all(f.outputs[0]._id == mine._id and len(f.outputs) == 2
                                             and f.outputs[1]._id in pend_ids for f in ups)))
        outs = [f.fn({label: ok_entry}) for f in ups]
        checks.append((f"{side}: upload refresher reads THIS card's label and marks it stale",
                       all("earlier result" in h and p_ == {"seen": "T1"} for h, p_ in outs)))
        an = [f for f in followers if by_fid[f.trigger_after].targets == [(by_id[f"ease-{side}-analyze"]._id, "click")]]
        wired = len(an) == 1 and an[0].outputs[0]._id == mine._id and an[0].outputs[0]._id != other._id
        checks.append((f"{side}: analyze refresher writes ONLY this card's status", wired))
        if wired:
            h_ok, _ = an[0].fn({label: ok_entry}, None, None, None)
            h_other, _ = an[0].fn({("post" if label == "baseline" else "baseline"): ok_entry}, None, None, None)
            checks.append((f"{side}: analyze refresher reads THIS card's label",
                           "Analyzed ✓" in h_ok and "Not analyzed yet" in h_other))
            # upload → Analyze refused by the participant gate (real do_analyze; the clips are
            # throwaway stand-ins, which the gate leaves on disk) → refresher
            click = deps_on(by_id[f"ease-{side}-analyze"], "click")[0]
            s0 = {label: dict(ok_entry)}
            _h, pending = ups[0].fn(s0)
            with tempfile.TemporaryDirectory(prefix="ease_shell_") as td:
                sil_f, rdg_f = Path(td) / "SIL.mp4", Path(td) / "RDG.mp4"
                for f in (sil_f, rdg_f):
                    f.write_bytes(b"not a real clip")
                s1, gate_msg, _img = _final(click.fn(str(sil_f), str(rdg_f), "", s0))
                h_after, keep = an[0].fn(s1, pending, str(sil_f), str(rdg_f))
                kept = sil_f.exists() and rdg_f.exists()
            checks.append((f"{side}: upload → gated Analyze → still 'new clip not analyzed', not ✓, clips kept",
                           "Participant ID" in gate_msg and "earlier result" in h_after and kept
                           and "✓" not in h_after and keep == pending))
    rs = [f for f in followers if by_fid[f.trigger_after].targets == [(rst._id, "click")]]
    if rs:
        r_out = rs[0].fn({})
        checks.append(("reset refresher: both cards 'Not analyzed yet', both pending markers and the report's basis cleared",
                       "Not analyzed yet" in r_out[0] and "Not analyzed yet" in r_out[1]
                       and r_out[2] is None and r_out[3] is None and r_out[4] is None
                       and basis is not None and rs[0].outputs[4]._id == basis._id))
    else:
        checks.append(("reset refresher present", False))


def _wording_checks(checks):
    """Card messages + report placeholders: the new copy, no smile / Duchenne anywhere."""
    from pathlib import Path
    face = {"tension_au": 0.12, "AU01": 0.3, "AU04": 0.05, "AU09": 0.01, "AU06": 0.4, "AU12": 0.5,
            "duchenne": 0.45, "face_score": 0.33, "n_frames": 18, "n_sampled": 20,
            "mp_n_frames": 20, "mp_n_sampled": 20}
    voice = {"F0_mean_semitone": 28.0, "loudness_mean": 0.8, "HNR_dB": 10.0, "shimmer_dB": 1.2, "jitter": 0.02}
    saved = (app.analyze_face_video, app.extract_audio_16k, app.run_outcomes, app._save_run,
             app._purge_clip, app.mean_volume_db, app.probe_sample_rate)
    try:
        app.analyze_face_video = lambda p: dict(face)
        app.extract_audio_16k = lambda p: "R.wav"
        app.run_outcomes = lambda w: {"available": True, "voice": dict(voice)}
        app._save_run = lambda *a, **k: Path("unused")
        app._purge_clip = lambda p: None
        app.mean_volume_db = lambda p: None
        app.probe_sample_rate = lambda p: 48000
        st, msg, _ = app.do_analyze("S.mp4", "R.mp4", "P01", "baseline", {})
        low = msg.lower()
        checks.append(("card message: no smile / Duchenne / AU06 / AU12 / face_score",
                       not any(w in low for w in ("smile", "duchenne", "au06", "au12", "au6", "face_score"))))
        checks.append(("card message: brow composite as uncalibrated occurrence scores + plain voice names",
                       "brow/forehead composite" in msg and "uncalibrated" in msg and "pitch 28.00 st" in msg))
        checks.append(("saved result → entry saved=True → Analyzed ✓",
                       st["baseline"].get("saved") is True and "Analyzed ✓" in UI.card_status_html(st, "baseline")))

        app.analyze_face_video = lambda p: dict(face, n_frames=6, n_sampled=20, det_rate=0.3)
        st_w, msg_w, _ = app.do_analyze("S.mp4", "R.mp4", "P01", "baseline", {})
        checks.append(("card message: a capture v2 will not score → says so, why, and re-record now",
                       "will not be scored" in msg_w and "too few face frames analysed before (6, need at least 10)"
                       in msg_w and "Re-record now" in msg_w
                       and "ease-status--warn" in UI.card_status_html(st_w, "baseline")))
        checks.append(("card message: a capture v2 will score → no such line", "will not be scored" not in msg))
        checks.append(("card message: a capture v2 will not score → also says to upload both clips again; "
                       "a clean one does not", UI.REANALYZE_NOTE in msg_w and UI.REANALYZE_NOTE not in msg))
        app.analyze_face_video = lambda p: dict(face)

        def _boom(*a, **k):
            raise PermissionError("read-only folder")
        app._save_run = _boom
        st2, msg2, _ = app.do_analyze("S.mp4", "R.mp4", "P01", "post", {})
        checks.append(("save failure → message says NOT saved, status line is the error (no ✓)",
                       "could not save" in msg2.lower() and st2["post"].get("saved") is False
                       and "✓" not in UI.card_status_html(st2, "post")))
        checks.append(("save failure → the message also says to upload both clips again (they are deleted)",
                       UI.REANALYZE_NOTE in msg2))
    finally:
        (app.analyze_face_video, app.extract_audio_16k, app.run_outcomes, app._save_run,
         app._purge_clip, app.mean_volume_db, app.probe_sample_rate) = saved
    # stub the media sweep: the real one empties this checkout's shared temp dirs, which a
    # running app instance (e.g. the researcher's) also uses
    real_sweep = app.sweep_gradio_temp
    app.sweep_gradio_temp = lambda at_launch=False: None
    try:
        out = app.reset_session()
    finally:
        app.sweep_gradio_temp = real_sweep
    checks.append(("reset puts back the new report placeholder (head) and empties the body",
                   out[-1] == UI.REPORT_PLACEHOLDER_MD and out[-2] == ""))
    checks.append(("empty report state shows the new placeholder", app.report({})[0] == UI.REPORT_PLACEHOLDER_MD))
    checks.append(("INTRO_MD retired (its facts live in ui_shell.HOW_IT_WORKS_MD)", not hasattr(app, "INTRO_MD")))


def main() -> int:
    checks = []
    _copy_checks(checks)
    _status_checks(checks)
    _port_checks(checks)
    _ui_checks(checks)
    _wording_checks(checks)

    print("── page shell ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and p
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
