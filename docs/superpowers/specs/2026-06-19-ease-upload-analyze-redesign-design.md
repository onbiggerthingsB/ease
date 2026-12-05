# EASE — Upload-and-analyze redesign (record → upload)

**Date:** 2026-06-19 · **App:** `app.py` (clinical Gradio app, port 7860) · **Type:** repurpose existing app

## Goal

Convert the clinical app from an **in-browser recording** tool into an **upload-and-analyze** tool. Participants now record locally (Zoom supervision + Photo Booth) and send the files; a researcher uploads the participant's clips and the app runs OpenFace 3.0 (face AUs) + eGeMAPS/openSMILE (voice) and produces the existing pre→post Δ convergence report. One participant per run.

## Why

Methodology shifted: recording moved out of the website (to control capture quality — local, uncompressed, no Zoom processing). The website's remaining job is analysis, not capture.

## Trial → upload mapping

The RA guides the participant to record the silent and talking parts as **separate clips**, so per timepoint there are two clips, and per session four:
- Baseline — **silent** clip (~20 s, still/quiet) → FACE (OpenFace)
- Baseline — **description** clip (describe 6 OASIS images) → VOICE (eGeMAPS)
- Post — **silent** clip → FACE
- Post — **description** clip → VOICE

No time-segmentation or VAD: each clip is single-purpose, so the app reuses the existing `do_analyze` routing (silent→face, description→voice) unchanged.

## Design

### Inputs (researcher-facing)
- `Participant ID`, `REDCap record ID`, and the `self-report done` checkbox (unchanged — REDCap self-report remains the primary endpoint and the report's 🛑 gate).
- **Four upload slots**, `gr.Video(sources=["upload"], include_audio=True, format=None)` (no re-encode; no webcam options): `Baseline — silent clip (→ face)`, `Baseline — description clip (→ voice)`, `Post — silent clip (→ face)`, `Post — description clip (→ voice)`.
- Workflow mirrors today's: enter ID → upload baseline pair → **Analyze baseline** → upload post pair → **Analyze post** → **Generate Δ report**.

### Removed (record-only UI, now irrelevant)
- The OASIS image stepper, the silent-rest countdown `gr.HTML`, the camera-tips note, and the "press record / allow camera" copy. Intro becomes a researcher tool ("Upload the participant's clips for analysis").

### Unchanged core (reused as-is)
- `do_analyze` routing: silent clip → `analyze_face_video` (OpenFace), description clip → `extract_audio_16k` → `run_outcomes` (eGeMAPS); per-channel None-gating.
- The convergence **Δ report** + per-channel detail + CSV row (`_save_run`, `join_outcomes`).
- The **participant-identity guard** (baseline vs post must match), the single `try/finally` **PHI purge** of uploaded clips after analysis (researcher keeps masters per IRB; app keeps only de-identified results), and the launch-time temp sweep.

### Label change
- "reading" → "description" in user-facing labels (the clip is image-description, not a read passage). Internal variable names may stay.

### Must-preserve (cross-file dependency)
- `compare_app.py` imports `app.load_oasis_images`, `app.WEBCAM_CONSTRAINTS`, `app.EASE_THEME`, and the analysis functions. **Do not delete these symbols** — only the *recording UI that used them in build_ui* is removed. `compare_app` (7861, the web-vs-Zoom validation tool) is left untouched.

### Accompanying doc change
- Update the RA Script Card generator + regenerate `RA_Script_Card_EASE_PrePost.docx` to **two clips per timepoint** (record a silent clip, then a separate description clip), replacing the single combined clip.

## Error handling (existing behavior, retained)
- Missing a slot → that channel gates to `n/a` (None-gating); face not found → "no face detected"; no audio → voice n/a. The Δ report renders with `n/a` rows rather than crashing.
- A non-video upload → handled by the existing analysis-error try/except (usable message, no crash).

## Out of scope
- Batch / multi-participant upload (single participant per run).
- Per-clip-only feature export (we keep the full Δ report).
- Auto time-segmentation / VAD of a combined clip (clips are separate by design).
- The optional fixed read passage.
- Any change to `compare_app.py`, the schema (stays v4), or `join_outcomes`.

## Testing / verification
- `test_routing.py` (silent→face, description→voice) and `test_report.py` stay valid and green (routing + report unchanged).
- Update/add a UI assertion: the four `gr.Video` slots are `sources=["upload"]`, `format=None`.
- `compare_app` still imports and `test_compare.py` still passes (the preserved symbols).
- `./run_smoke_test.sh` stays green; `app.build_ui()` constructs; launch on 7860 returns HTTP 200.
- Manual: upload a real 4-clip set, confirm the Δ report renders and a CSV row is written.
