# EASE app — UI cleanup ("cleaner and easier to read")

Requested 2026-10-27: "make it look cleaner and easier to read" (user skipped design questions;
the calls below are Claude's, stated so they can be overridden).

## Who reads it
Researchers / RAs on the MGH Windows machine and a Mac: upload a participant's four clips,
analyze, read the pre→post report, download the de-identified CSV. Not participants.

## Problems seen in the current UI (screenshots, 2026-10-27)
- Intro is a wall of technical text (venv names, AU numbers, `runs/` paths, "Photo Booth").
- "Use the same Participant ID" is repeated three times; long italic captions everywhere.
- Upload drop zones are very tall; slot labels are jargon ("Silent clip (→ FACE) — upload the ~20 s still/quiet recording").
- Report: two summaries that can disagree (plain-words count ignores noise, convergence uses it);
  the same numbers appear three times; jargon (F0, HNR, eGeMAPS); a "Tier" column that says
  "Exploratory" on every row; a smile row that is no longer a marker.
- Chart integrity: per-marker slopegraphs each auto-zoom their y-axis, so a change far inside the
  measurement noise looks dramatic.

## Calls (Claude's)
- Stay on Gradio 6 + the existing Calm-sage palette and `static/ease.css`; no new framework, no new
  runtime dependency. Same launch command on Windows and Mac.
- No behaviour changes: participant gate, PHI purge, .mov remux, CSV export, handlers and the
  4 `gr.Video(sources=["upload"], format=None)` slots all stay (tests rely on them).

## Page layout (top → bottom)
1. **Header**: "EASE · Face & Voice Markers", one plain sentence of purpose, and a small privacy
   note ("Runs on this computer · clips are deleted after analysis").
2. **Step 1 · Participant**: the ID field with one short helper line (said once).
3. **Step 2 · Recordings**: two side-by-side cards, "Before massage" and "After massage". Each has
   two compact upload slots with plain labels — "Silent clip · face · ~20 s" and
   "Picture description · voice · ~2 min" — its Analyze button, and a one-line status
   (not analyzed / analyzed ✓ / analyzed with warnings).
4. **Step 3 · Results**: primary "Generate report" button; the report appears below.
   "Download CSV" and "Reset session" are secondary and visually quieter; Reset is clearly separated.
5. **"How this works"** accordion (closed): the technical detail moved out of the intro — what each
   clip feeds, OpenFace 3.0 / openSMILE eGeMAPS, licences (non-commercial research use), data handling.

## Report layout
1. **Quality banner** (only if there are QC warnings), plain language, before any result.
2. **Headline**: one line per channel, using the modality-level verdict from the voice re-scoring
   (item 2): e.g. "Face — within measurement noise" / "Voice pitch — 1.2 semitones lower, beyond
   noise (toward calmer)". No competing count.
3. **One chart, honest scale**: a single aligned dot plot, one row per headline marker; x = change
   from before→after on a common scale (change ÷ the marker's noise band), centred at 0, shaded
   "within noise" zone, "toward calmer →" always to the right; two-sided descriptors drawn neutrally
   (no calmer/away colouring). Colour is never the only cue (labels/shapes too). Follow the
   `dataviz` skill.
4. **One table**: plain names (Pitch, Pitch variability, Loudness, Brow composite…), Before, After,
   Change, Verdict (toward calmer / within noise / away / descriptive only). No Tier column —
   "exploratory" is said once under the table.
5. **Details** accordion: two-sided voice descriptors (jitter, shimmer, HNR, F0 variability),
   AU01/AU04/AU09 reference rows, MediaPipe brow-geometry columns (item 3, exploratory, not tallied),
   QC numbers, provenance.
6. One caveat line at the end ("operationalised signals, not emotions; exploratory").

## Type & spacing
16 px base, clear heading scale (no more than three sizes), sentence case, minimal italics,
tabular numbers, max content width ≈ 1100 px, generous vertical rhythm, cards with soft borders.
Must stay readable at a narrow laptop width (cards stack).

## Out of scope
Changing what is measured or how statuses are computed (that is items 2 and 3, done before this);
a non-Gradio frontend.
