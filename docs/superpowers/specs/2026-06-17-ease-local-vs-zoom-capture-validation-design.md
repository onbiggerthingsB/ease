# EASE — Local-vs-Zoom capture-quality validation (test scaffold)

**Date:** 2026-06-17 · **App:** local Gradio 6.15.2 webapp (`app.py`) · **Type:** one-off, removable test scaffold

A controlled A/B test of the study's core methods claim — that recording **locally** (the device camera, full quality) preserves the face/voice signal, while recording **through Zoom** degrades it. The participant performs the same timed task twice; both recordings are run through the *identical* EASE face + voice channels and compared feature-by-feature.

## Goal

Quantify how much each measured channel (OpenFace AUs, eGeMAPS acoustics) changes when the same performance is captured via Zoom instead of locally — so the "record locally, never through a meeting tool" requirement is backed by data, not assertion.

## Methodological decisions (locked)

- **The "Zoom" artifact = Zoom's recording of the participant's WEBCAM, face full-frame** (Zoom local/cloud recording of the camera feed) — NOT a screen-recording of the browser preview. This applies Zoom's real video codec/bitrate/processing to the actual face, which is the fair "what if we'd recorded through Zoom" test; OpenFace can read it.
- **Two separate takes** (local, then Zoom): a single camera can't feed the browser and Zoom simultaneously. Consequence: **take-to-take variability is a confound** — one Local/Zoom pair cannot fully separate "Zoom degraded the signal" from "the second performance differed." Mitigations: identical on-screen timing (below), same script/lighting/position, back-to-back runs, and ideally **3 local + 3 Zoom** takes so within-method noise is visible against the Zoom effect.
- **Confounds to control at recording time:** turn **off** Zoom "Touch Up My Appearance" / lighting filters for the face test. For voice, Zoom noise-suppression / auto-gain is exactly the processing that moves eGeMAPS — leaving it **on** is the realistic measurement; record which setting was used either way.
- Uploaded Zoom `.mp4` flows through the same `extract_audio_16k` → **16 kHz pin**, so voice features are rate-consistent with the local take.

## Architecture (isolated + removable)

Two new files, **zero edits to the clinical `app.py` capture/report flow**:

- **`compare_capture.py`** — pure, UI-free logic:
  - `analyze_video(path) -> dict` — runs the existing `app.analyze_face_video(path)` for face AUs and `app.extract_audio_16k(path)` → `app.run_outcomes(wav)` for eGeMAPS; returns `{face, voice, meta}` where `meta` = face-detected, n_frames, audio-present, duration, source sample-rate. Returns explicit status (not just None) when face/audio is absent.
  - `build_comparison(local, zoom) -> (markdown, rows)` — the side-by-side table + headline. Pure function of two `analyze_video` results.
- **`compare_app.py`** — minimal standalone Gradio app on its own port (default **7861**) that imports `analyze_video`/`build_comparison` plus `WEBCAM_CONSTRAINTS`, `EASE_THEME`, `load_oasis_images` from `app.py`. Builds: the guided timed-run widget, the two capture slots, the compare button, and the results table.

Removal later = delete the two files. The clinical app is untouched and unaware.

## Guided timed run (the shared metronome)

A self-contained client-side widget (`gr.HTML` + embedded JS), so timing is smooth and identical every run with no server round-trips:

- The 6 OASIS images (`load_oasis_images()`, sorted) are **base64-embedded** into the widget so the slideshow is fully self-contained.
- One "**Start guided run**" button drives: **20 s silent rest** (eyes open, still, no talking) → **image 1 … 6, 10 s each**, auto-advancing with a visible per-segment countdown → "**Stop recording**" message. Fixed total = 20 + 6×10 = **80 s**.
- The participant follows the *same* on-screen clock for both the local take and the Zoom take, so segment lengths match across conditions.
- The guided run **only paces the on-screen stimulus** — it does not start/stop any recording. The participant starts the recording themselves first, then clicks "Start guided run": on the **"Direct (local)" webcam slot** for the local take, or **in Zoom** for the Zoom take. After the 80 s sequence ends they stop the recording (and, for the Zoom take, upload the resulting file to the "Via Zoom" slot).
- Durations are constants at the top of `compare_app.py` (`SILENT_S = 20`, `IMAGE_S = 10`) for easy adjustment.

## Capture inputs

Two `gr.Video` slots — "**Direct (local)**" and "**Via Zoom**":

- Each `sources=["upload", "webcam"]`, with the same `WEBCAM_CONSTRAINTS` and `format=None` passthrough as the clinical recorder, so the local take is captured identically and the Zoom `.mp4` is ingested untouched.
- **Not auto-purged.** These are test recordings (the researcher's own face), and re-running/inspection matters more here than PHI deletion. The panel labels this clearly ("test recordings are retained locally; delete manually when done"). This is the one deliberate divergence from the clinical flow's purge policy, justified by it being a non-participant test tool.

## Comparison output

"**Analyze & compare**" → `analyze_video` on each slot → `build_comparison` renders a neutral table (no "relaxation" framing, no status colors implying good/bad):

- **Meta:** face detected? · n_frames · audio present? · duration (s) · source sample-rate (Hz) — Local | Zoom
- **Face AUs:** AU01, AU04, AU06, AU09, AU12, duchenne, tension_au, face_score → Local | Zoom | Δ | %Δ
- **eGeMAPS:** F0_mean_semitone, F0_variability, loudness_mean, shimmer_dB, HNR_dB, jitter, vocal_arousal_index → Local | Zoom | Δ | %Δ
- **Headline:** the largest %Δ features, plus a loud flag if Zoom **broke face detection** (no face / far fewer frames) or **dropped audio** — the most consequential possible outcomes.
- Missing values render as `n/a` (reusing the channel-absence handling), never as a fake 0.

## Testing

`test_compare.py` (run in `.venv`), mocked/fast:

- `build_comparison` Δ and %Δ math correct (incl. %Δ guard when the local value is 0).
- Graceful handling when the Zoom result has **no face** and/or **no audio** → meta flags set, feature rows `n/a`, headline calls it out; no crash.
- `analyze_video` returns the expected `{face, voice, meta}` shape (with `app.analyze_face_video`/`extract_audio_16k`/`run_outcomes` spied).
- `compare_app.build_ui()` constructs without error and the guided-run widget embeds the OASIS images.

## Out of scope / guardrails

- No changes to `do_analyze`, the clinical pre/post report, clip→channel routing, schema, REDCap gating, or the clinical recorders.
- No statistical analysis beyond per-feature Δ/%Δ (the researcher interprets; repeat takes give the noise estimate).
- Not a permanent feature — removed after the validation unless the user later asks to keep it.
- No new dependencies.

## Verification

- `compare_capture.py` functions importable; `test_compare.py` PASS.
- `compare_app.build_ui()` constructs; launch on 7861 returns HTTP 200.
- Manual: run one local + one Zoom take through the guided timer, upload, and confirm the table renders with sensible Δ/%Δ and the face-detection/audio flags behave (e.g. a deliberately bad Zoom take shows the degradation).
- Clinical app (`app.py` on 7860) unchanged — its tests + smoke harness still PASS.
