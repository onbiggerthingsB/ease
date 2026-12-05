# EASE Upload-and-Analyze Redesign — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Note:** this directory is NOT a git repo — skip all commit steps; each task ends with a verification checkpoint instead.

**Goal:** Repurpose `app.py` from in-browser webcam recording into an upload-and-analyze tool: a researcher uploads a participant's 4 clips (baseline silent + description, post silent + description) and the app produces the existing pre→post Δ report.

**Architecture:** Flip the four `gr.Video` recorders to file-upload inputs and strip the now-irrelevant record-only UI; everything downstream (`do_analyze` routing silent→face / description→voice, the Δ report, the participant-identity guard, the PHI purge) is reused unchanged. `compare_app.py` (port 7861) is untouched and must keep importing the preserved symbols.

**Tech Stack:** Python 3.11, Gradio 6.15.2, the existing `.venv`; script-style tests run with `.venv/bin/python` (no pytest).

**Spec:** `docs/superpowers/specs/2026-06-19-ease-upload-analyze-redesign-design.md`

## File map
- Modify: `app.py` — rewrite `INTRO_MD` and the entire `build_ui()` function. Everything else (functions, constants, `do_analyze`, `report`, `reset_session`, `_clip` is inside `build_ui`) stays.
- Create: `test_upload_ui.py` — asserts upload-mode + preserved symbols.
- Create: `docs/make_ra_script.py` — durable two-clips-per-timepoint RA-card generator.
- Regenerate: `~/Downloads/RA_Script_Card_EASE_PrePost.docx`.
- Untouched: `compare_app.py`, `compare_capture.py`, `join_outcomes.py`, schema (v4), all bridges.

---

### Task 1: Failing test — assert upload mode + preserved symbols

**Files:** Create `test_upload_ui.py`

- [ ] **Step 1: Write the test**

```python
"""Verify app.py is in UPLOAD mode after the record→upload redesign (run in .venv).
The 4 capture slots must accept file uploads (not webcam) and pass clips through
un-re-encoded (format=None). Also confirms compare_app still imports the preserved symbols.
Run:  .venv/bin/python test_upload_ui.py     (exit 0 = PASS, 1 = FAIL)
"""
import sys

import gradio as gr

import app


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

    print("── upload-mode UI ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and p
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run it — expect FAIL**

Run: `.venv/bin/python test_upload_ui.py 2>&1 | grep -E "RESULT|FAIL"`
Expected: FAIL — the slots are currently `sources=["webcam"]`, so "every slot accepts upload" and "no slot is webcam-only" fail.

- [ ] **Step 3: Checkpoint** — confirmed failing for the right reason; continue.

---

### Task 2: Rewrite `INTRO_MD` (researcher upload tool)

**Files:** Modify `app.py` (the `INTRO_MD = """ … """` block, currently ~lines 977–1000)

- [ ] **Step 1: Replace the whole `INTRO_MD` string** with:

```python
INTRO_MD = """
# EASE — Affect-Marker Analysis (upload)

Upload a participant's **pre** and **post** recordings (captured locally via Photo Booth, supervised on
Zoom) and this tool runs the two on-device objective channels and builds the pre→post Δ report. The
**primary endpoint is self-report** (PSS-10 / PANAS / DASS-21, scored offline in REDCap); these channels
are secondary, convergent evidence.

**Per timepoint, upload two clips:**
1. **🤫 Silent clip (~20 s, no talking)** → the **FACE** channel ([OpenFace 3.0](https://github.com/CMU-MultiComp-Lab/OpenFace-3.0) AU intensities; AU6+AU12 = Duchenne smile, AU1+AU4+AU9 = tension).
2. **🖼 Description clip (describing the 6 OASIS images)** → the **VOICE** channel (openSMILE / eGeMAPS named features: F0, loudness, HNR, shimmer).

Talking corrupts the face's AU12 smile, so the face is read **only** from the silent clip; the voice
acoustics come from the description clip.

🔒 **Runs on-device.** Uploaded clips are **deleted immediately after analysis** — only the resulting
numbers are stored in `runs/` as JSON. Keep your master copies per the IRB plan. (Voice acoustics in
`.venv-outcomes`; face in `.venv-face` — local subprocesses.)

⏳ *Each “Analyze” reads video frames + voice acoustics (~10–30 s per timepoint).*
"""
```

- [ ] **Step 2: Verify it still imports**

Run: `.venv/bin/python -c "import app; print('import OK')"`
Expected: `import OK` (no syntax error). The `INTRO_MD` is still referenced by `build_ui`.

- [ ] **Step 3: Checkpoint.**

---

### Task 3: Replace `build_ui()` with the upload-mode version

**Files:** Modify `app.py` — replace the **entire** `build_ui()` function (from `def build_ui():` through its `return demo`, currently ~lines 1022–1188).

This removes, by simply not including them: the session-script accordion, the protocol accordion, the "record BOTH clips" markdown, the silent-rest countdown `gr.HTML`, the OASIS image panel + `_oasis_show` + stepper wiring, the `_cam_tips`, and the "Perform EASE Massage" block. It keeps participant/REDCap/self-report inputs, the four slots (now upload), both Analyze buttons, the report, the detail toggle, and Reset — all wired exactly as before.

- [ ] **Step 1: Replace the function** with:

```python
def build_ui():
    with gr.Blocks(title="EASE Affect Analysis (upload)", head=_FORCE_LIGHT_HEAD) as demo:
        gr.Markdown(INTRO_MD, elem_classes="ease-intro")

        session = gr.State({})

        with gr.Row():
            participant_box = gr.Textbox(
                value="P001", label="Participant ID",
                info="Saved with each capture so join_outcomes.py can merge channels. Use the SAME ID for baseline and post.",
            )
            redcap_box = gr.Textbox(
                value="", label="REDCap record ID",
                info="Links this session to the self-report (PRIMARY endpoint) record in REDCap.",
            )
        selfreport_done = gr.Checkbox(
            value=False,
            label="✅ Self-report questionnaires (PSS-10 / PANAS / DASS-21) completed in REDCap for THIS participant",
            info="The self-report is the study's PRIMARY endpoint. If unchecked, the Δ report shows a 🛑 banner.",
        )

        gr.Markdown(
            "📤 **Upload the participant's clips below.** Each channel reads **only** its own clip — a "
            "missing clip gates that channel (shown as n/a), never read from the other. Use the **same "
            "Participant ID** for baseline and post."
        )

        def _clip(kind):
            labels = {
                "silent": "🤫 Silent clip (→ FACE) — upload the ~20 s still/quiet recording",
                "reading": "🖼 Description clip (→ VOICE) — upload the OASIS-description recording",
            }
            # sources=["upload"] + format=None ⇒ Gradio returns the uploaded file untouched (no
            # server-side ffmpeg re-encode). Participants recorded locally (Photo Booth); we only
            # ingest and analyze. cv2 (face) + ffmpeg (voice→16 kHz PCM) read .mov/.mp4/.webm directly.
            return gr.Video(sources=["upload"], include_audio=True, format=None, label=labels[kind])

        with gr.Row():
            with gr.Column():
                gr.Markdown("## 1️⃣  Baseline (pre-massage) — upload both clips")
                bl_silent = _clip("silent")
                bl_reading = _clip("reading")
                bl_btn = gr.Button("Analyze baseline →", variant="primary")
                bl_out = gr.Markdown("Upload the baseline **silent** + **description** clips, then click *Analyze baseline*.", elem_classes="ease-report")

            with gr.Column():
                gr.Markdown("## 2️⃣  Post-massage — upload both clips")
                po_silent = _clip("silent")
                po_reading = _clip("reading")
                po_btn = gr.Button("Analyze post →", variant="primary")
                po_out = gr.Markdown("Upload the post **silent** + **description** clips, then click *Analyze post*.", elem_classes="ease-report")

        gr.Markdown("## 3️⃣  Δ Report")
        with gr.Row():
            with gr.Column(scale=1):
                report_md = gr.Markdown("Analyze both **baseline** and **post-massage** to see the Δ report.", elem_classes="ease-report")
            with gr.Column(scale=1):
                circumplex_img = gr.Image(label="Convergence across channels (face + voice acoustics)", value=empty_plot())

        voice_detail_toggle = gr.Checkbox(
            value=False,
            label="Show per-feature voice breakdown (jitter / shimmer / loudness / HNR / F0)",
        )
        with gr.Row():
            report_btn = gr.Button("Generate Δ report", variant="primary")
            reset_btn = gr.Button("🔄 Reset session", variant="secondary")

        # ─── wire callbacks (unchanged routing: silent→face, description→voice) ───
        bl_btn.click(
            lambda sil, rdg, pid, rc, sr, s: do_analyze(sil, rdg, pid, rc, sr, "baseline", s),
            inputs=[bl_silent, bl_reading, participant_box, redcap_box, selfreport_done, session],
            outputs=[session, bl_out, circumplex_img],
        )
        po_btn.click(
            lambda sil, rdg, pid, rc, sr, s: do_analyze(sil, rdg, pid, rc, sr, "post", s),
            inputs=[po_silent, po_reading, participant_box, redcap_box, selfreport_done, session],
            outputs=[session, po_out, circumplex_img],
        )
        report_btn.click(report, inputs=[session, voice_detail_toggle], outputs=[report_md, circumplex_img])
        voice_detail_toggle.change(report, inputs=[session, voice_detail_toggle], outputs=[report_md, circumplex_img])
        reset_btn.click(
            reset_session,
            inputs=[bl_silent, bl_reading, po_silent, po_reading],
            outputs=[session, bl_out, po_out, circumplex_img,
                     bl_silent, bl_reading, po_silent, po_reading, report_md,
                     redcap_box, selfreport_done],
        )
    return demo
```

NOTE: `SCRIPT_CARD_MD` and `PROTOCOL_MD` are no longer referenced after this change. Leave them defined (harmless, documents the protocol) — do NOT delete other module-level symbols. `SILENT_REST_SECONDS` likewise becomes unused; leave it.

- [ ] **Step 2: Confirm it builds + the upload test passes**

Run: `.venv/bin/python test_upload_ui.py 2>&1 | grep -E "✗|RESULT"`
Expected: `RESULT: PASS ✅` (4 upload slots, format None, preserved symbols, compare_app imports).

- [ ] **Step 3: Checkpoint.**

---

### Task 4: Full regression — routing, report, compare, smoke

**Files:** none (verification); only touch `headless_e2e.py` if it references removed UI.

- [ ] **Step 1: Existing unit tests stay green**

Run:
```bash
for t in test_routing test_report test_review_fixes test_offline_fixes test_upload_ui; do
  echo "$t → $(.venv/bin/python $t.py 2>&1 | grep RESULT)"
done
.venv/bin/python test_compare.py 2>&1 | grep RESULT
.venv-outcomes/bin/python test_voice_sr.py 2>&1 | grep RESULT
```
Expected: every line `RESULT: PASS ✅`. (Routing and report are unchanged; `compare_app` uses the preserved symbols.)

- [ ] **Step 2: Confirm the harness doesn't reference removed UI**

Run: `grep -nE "oasis|countdown|_cam_tips|sources=\[.webcam|SCRIPT_CARD|PROTOCOL_MD" headless_e2e.py smoke_join_check.py guardrail_checks.py 2>/dev/null || echo "no references"`
Expected: `no references` (these drive `do_analyze`/`report` directly, not `build_ui`). If any reference appears, it is to a now-removed widget — remove that line; the harness must not construct the old UI.

- [ ] **Step 3: Run the smoke harness**

Run: `./run_smoke_test.sh 2>&1 | grep -E "SMOKE TEST:|checks passed:"`
Expected: `checks passed: 13 · failed: 0` and `SMOKE TEST: PASS ✅`.

- [ ] **Step 4: Checkpoint.**

---

### Task 5: Update the RA Script Card to two clips per timepoint

**Files:** Create `docs/make_ra_script.py`; regenerate `~/Downloads/RA_Script_Card_EASE_PrePost.docx`.

- [ ] **Step 1: Write `docs/make_ra_script.py`** (durable repo copy; Part 1/3 now record a SILENT clip then a SEPARATE DESCRIPTION clip, and Export handles four clips):

```python
#!/usr/bin/env python3
"""EASE RA verbatim script card -> RTF (Times New Roman, 13pt body).
Two SEPARATE clips per timepoint: a ~20-s SILENT clip (face) then a DESCRIPTION clip
(describe the 6 OASIS images, voice). Four clips per session. Pre -> massage video -> post."""

BLOCKS = [
    ("title", "RA Verbatim Script Card — EASE-PPD Affect-Marker Session"),
    ("subtitle", "Pre / massage / post  ·  Photo Booth recording, Zoom supervision  ·  Weeks 0 / 4 / 8"),

    ("instr", "Read the bold lines aloud as written. Italic lines are instructions to you, not spoken. "
              "Stay neutral throughout — no “good,” “nice,” or reactions while she describes. Recording happens "
              "in Photo Booth on her Mac; Zoom is only for supervising and for showing the images and the massage "
              "video. EACH timepoint has TWO separate clips: a ~20-s SILENT clip (face) then a DESCRIPTION clip "
              "(voice). Show the SAME six OASIS images in the SAME order at pre and post."),
    ("instr", "Session at a glance — FOUR clips: (1) setup, (2) PRE: silent clip then description clip, "
              "(3) ~5-min ear-massage video (she follows along), (4) POST: silent clip then description clip, "
              "(5) upload all four, (6) acceptability + close."),

    ("heading", "Opening / opt-in"),
    ("spoken", "Hi [name], thanks for being here. Today is the optional recording part of the study. With your "
               "permission, you’ll record a few short videos of yourself on your own Mac using Photo Booth — "
               "before and after a short guided ear massage — and then upload them securely. Your face and voice "
               "will be in them. This part is completely optional: you can say no and still stay fully in the "
               "study. Would you like to take part today?"),
    ("instr", "If she declines: log the decline in REDCap, then —"),
    ("spoken", "That’s completely fine, thank you. It doesn’t affect anything else in the study."),
    ("instr", "End session. If she agrees, continue."),

    ("heading", "Setup  (verify each on your Zoom screen before recording)"),
    ("spoken", "Great. Let’s get you set up. Can you prop your Mac at about eye level, so I can see your head "
               "and shoulders? … Is your main light in front of you rather than behind? If there’s a bright "
               "window behind you, let’s turn so it’s facing you instead."),
    ("spoken", "Now an important step — let’s make sure no camera effects are on, because they smooth out "
               "the very expressions we measure. Click the Control Center icon at the top-right of your menu bar. "
               "If you see ‘Video Effects,’ open it and switch off Center Stage, Portrait, Studio Light, and "
               "Reactions — they should all be off. Can you check that for me? … Perfect."),
    ("spoken", "Last check — can you say a sentence so I can hear your audio? … That sounds clear, thank you."),
    ("spoken", "Now open Photo Booth — Spotlight (magnifying glass, top-right) and type Photo Booth. When it "
               "opens, click the movie-camera icon at the bottom-left so it records video, not photos. You’ll "
               "know it’s right when the center button is a red record button. Let me know when you’re there."),
    ("instr", "Confirm: Photo Booth open, video mode, effect “Normal.” Do not rely on Zoom to record. Have the 6 "
              "OASIS images ready to screen-share in the fixed order — the SAME set/order you’ll use again at post."),

    ("heading", "Task brief"),
    ("spoken", "Here’s how this works, about eleven minutes total. Before the massage you’ll make TWO short "
               "recordings: first a silent one where you just sit quietly for about twenty seconds, then a second "
               "one where you describe six pictures — what you see and how each makes you feel, about fifteen "
               "seconds each. Then you’ll follow a short ear-massage video for about five minutes. Then you’ll "
               "make the same two recordings again. There are no right or wrong answers — just speak naturally. "
               "I’ll guide each step. Ready?"),

    ("heading", "Part 1A — PRE silent clip  (→ face)"),
    ("spoken", "Okay — first the silent clip. In Photo Booth, click the red record button now. … You should "
               "see a timer counting up — can you confirm it’s recording? … Great. For the next twenty "
               "seconds, just look at the camera and sit comfortably — no talking."),
    ("instr", "Time ~20 seconds silently. Watch her face: lit, centered, steady."),
    ("spoken", "And click the stop button. That’s your silent clip — it’ll appear in the strip along the bottom."),
    ("instr", "Confirm the ~20-s silent clip saved to the filmstrip. If the face wasn’t visible/steady, redo it now."),

    ("heading", "Part 1B — PRE description clip  (→ voice)"),
    ("spoken", "Now the description clip — click the red record button again to start a NEW clip. … Can you "
               "confirm it’s recording? … Now I’ll show you six pictures. For each one, describe what you see "
               "and how it makes you feel — keep going until I move to the next one. Here’s the first."),
    ("instr", "Screen-share image 1. After ~15 sec, advance. For each remaining one say:"),
    ("spoken", "And this one?"),
    ("instr", "If she stops early (use once, neutrally):"),
    ("spoken", "Anything else you notice, or how it makes you feel?"),
    ("instr", "Keep your own talking to a minimum so your voice isn’t in her audio. After image 6, stop sharing."),
    ("spoken", "And click stop. That’s both baseline clips done."),
    ("instr", "Confirm TWO baseline clips in the filmstrip (a ~20-s silent and a ~90-s description). Redo a "
              "segment if needed."),

    ("heading", "Part 2 — Guided ear massage  (~5 min, she follows along)"),
    ("spoken", "Now for the massage. I’m going to play a short video that shows the ear massage step by step. "
               "Please follow along on both ears, at the same pace as the video, and do your best to match what "
               "you see. It’s about five minutes. Ready to start?"),
    ("instr", "Share / play [the EASE ear-massage video] over Zoom with sound (or have her open [the video link] "
              "and share her screen back). Watch that she follows along on both ears and keeps up. Stay neutral; "
              "do not coach technique beyond the video."),
    ("spoken", "(only if she pauses or looks unsure) Just keep following the video — whatever you can manage is fine."),
    ("instr", "When the video ends, go STRAIGHT to Part 3 — do not chat in between, so the after-massage state "
              "is captured right away."),

    ("heading", "Part 3A — POST silent clip  (→ face)"),
    ("spoken", "Now the same two recordings again. First the silent clip — click the red record button to start "
               "a new clip. … Recording? … Great. For the next twenty seconds, just look at the camera and "
               "sit comfortably — no talking."),
    ("instr", "Time ~20 seconds. Watch her face. Then:"),
    ("spoken", "And click stop."),

    ("heading", "Part 3B — POST description clip  (→ voice)"),
    ("spoken", "Now the description clip again — click the red record button for a new clip. … Recording? … "
               "Same as before, describe each picture — what you see and how it makes you feel. Here’s the first."),
    ("instr", "Screen-share the SAME six images in the SAME order (~15 sec each; “And this one?” for each). After "
              "image 6, stop sharing."),
    ("spoken", "And click stop. That’s all four recordings done."),
    ("instr", "Confirm FOUR clips total in the filmstrip (pre silent, pre description, post silent, post description)."),

    ("heading", "Export + upload + confirm  (all four clips)"),
    ("spoken", "Now let’s get all four clips out of Photo Booth and uploaded. For each one: click the clip in "
               "the bottom strip, then drag it onto your Desktop — or right-click and choose Export to the "
               "Desktop. You’ll end up with four files."),
    ("spoken", "Now open the upload link I sent you and send all four files. … I’ll wait right here until I "
               "can confirm they’ve all arrived on our end."),
    ("instr", "Stay until you see receipt confirmation for ALL FOUR clips. Label each with her study ID, today’s "
              "timepoint, pre/post, and silent/description."),
    ("spoken", "Got all four — they’ve come through on my side, thank you."),
    ("instr", "Then the local-copy step per IRB plan, e.g.:"),
    ("spoken", "You can now [delete the clips from Photo Booth and the Desktop / keep them until …]."),

    ("heading", "Acceptability + close"),
    ("spoken", "Just a few quick questions about how that felt for you."),
    ("instr", "Administer ratings, enter in REDCap."),
    ("spoken", "That’s all for today — thank you. Your next contact will be [date/visit]. Take care."),

    ("instr", "Reminders: Effects OFF (Control Center + Photo Booth “Normal”)  ·  FOUR clips per session — "
              "silent + description, pre and post  ·  SAME six images, SAME order, at pre and post  ·  Zoom is "
              "supervision only, Photo Booth records locally  ·  confirm ALL FOUR uploaded before she logs off  ·  "
              "capture POST immediately after the massage  ·  label clips by study ID / timepoint / pre-post / "
              "silent-or-description."),
]


def esc(s):
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "{":
            out.append("\\{")
        elif ch == "}":
            out.append("\\}")
        elif o < 128:
            out.append(ch)
        else:
            out.append("\\u%d?" % o)
    return "".join(out)


def para(kind, text):
    t = esc(text)
    if kind == "title":
        return "\\pard\\qc\\sb80\\sa40\\b\\fs30 " + t + "\\b0\\par"
    if kind == "subtitle":
        return "\\pard\\qc\\sa200\\b\\fs26 " + t + "\\b0\\par"
    if kind == "heading":
        return "\\pard\\sb220\\sa80\\b\\fs26 " + t + "\\b0\\par"
    if kind == "spoken":
        return "\\pard\\sa140\\b\\fs26 \\u8220?" + t + "\\u8221?\\b0\\par"
    if kind == "instr":
        return "\\pard\\sa140\\i\\fs26 " + t + "\\i0\\par"
    return "\\pard\\sa140\\fs26 " + t + "\\par"


body = "\n".join(para(k, v) for k, v in BLOCKS)
rtf = ("{\\rtf1\\ansi\\ansicpg1252\\deff0"
       "{\\fonttbl{\\f0\\froman Times New Roman;}}"
       "\\f0\\fs26\n" + body + "\n}")

with open("/tmp/ra_script.rtf", "w") as f:
    f.write(rtf)
print("wrote /tmp/ra_script.rtf  (%d blocks)" % len(BLOCKS))
```

- [ ] **Step 2: Generate the docx**

Run:
```bash
.venv/bin/python docs/make_ra_script.py
textutil -convert docx /tmp/ra_script.rtf -output "$HOME/Downloads/RA_Script_Card_EASE_PrePost.docx"
```
Expected: `wrote /tmp/ra_script.rtf` then the docx is written.

- [ ] **Step 3: Verify font + content**

Run:
```bash
OUT="$HOME/Downloads/RA_Script_Card_EASE_PrePost.docx"
unzip -p "$OUT" word/document.xml | grep -o "Times New Roman" | head -1
unzip -p "$OUT" word/document.xml | grep -o 'w:sz w:val="26"' | head -1
T=$(textutil -convert txt -stdout "$OUT")
echo "FOUR clips: $(echo "$T" | grep -c 'four')  silent-clip parts: $(echo "$T" | grep -c 'silent clip')"
```
Expected: `Times New Roman`, `w:sz w:val="26"` (13 pt), and non-zero counts for "four" and "silent clip".

- [ ] **Step 4: Checkpoint.**

---

### Task 6: Launch + manual acceptance

**Files:** none.

- [ ] **Step 1: Relaunch the app**

Run (background): `.venv/bin/python app.py & ` then poll:
```bash
for i in $(seq 1 20); do c=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:7860/); [ "$c" = 200 ] && echo "UP 200" && break; sleep 1; done
```
Expected: `UP 200`.

- [ ] **Step 2: Confirm clinical + compare apps coexist**

Run: `curl -s -o /dev/null -w "compare(7861): %{http_code}\n" http://localhost:7861/ 2>/dev/null || echo "compare not running (fine)"`
Expected: clinical app on 7860 serves; compare app unaffected.

- [ ] **Step 3: Manual acceptance (operator)**

1. Open `http://localhost:7860/`. Confirm: four **upload** slots (drag/drop), no webcam, no OASIS stepper, no countdown.
2. Upload a baseline silent + description clip → **Analyze baseline →**; repeat for post → **Analyze post →**; **Generate Δ report** → confirm the convergence report renders and a row is written to `runs/`.
3. Leave "self-report done" unchecked once and confirm the 🛑 banner appears in the report.

---

## Removal note
This plan removes only the recording **UI** from `build_ui`. It does NOT delete `load_oasis_images`, `WEBCAM_CONSTRAINTS`, `EASE_THEME`, or any analysis function — `compare_app.py` imports those and `test_upload_ui.py` + `test_compare.py` guard against breaking them.
