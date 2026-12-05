# EASE — Spec-Reconciliation Redesign

**Date:** 2026-06-16 · **Branch base:** `oasis-reading-task` (cc1c614) · **Authoritative spec:** `EASE_clinical_trial_system_spec.md`

Closes the gaps between the current implementation and the clinical-trial spec. This is a **targeted gap-closing patch**, not a from-scratch rebuild: the codebase already satisfies ~90% of the spec and passes the smoke harness (13/13), so re-deriving the working bridges/schema/report would only add regression risk. "Rebuild cleanly from intent" is met by reconciling against the spec, not re-typing working code.

## Already aligned (no change)
§2 principles · §3 two-step flow (silent rest → face, OASIS → voice) · §5 OpenFace AU-score + eGeMAPS · §6 local capture / no-Zoom / one continuous recording / raw-clip deletion · §8 convergence report with noise floors, no emotion labels, no circumplex · §9 schema v4 + merge (`sr_*/va_*/face_*`) · §10 isolated-venv subprocess bridges · §11 removals · self-report REDCap-only pointer · manual stepper.

## Resolved open decisions (§13)
1. **rPPG → removed entirely** (clean codebase; not kept dormant).
2. **Self-report → REDCap-only pointer** (no live in-app deltas; no schema bump).
3. **Silent-rest duration → 20 s** (default per spec; confirm against IRB protocol).
4. **Image advance → manual Next** (RA/participant-paced, ~10 s guideline; no auto-timer).
5. **Negatives → swap for negative scenes** (content-type matched).

## Changes

### C1 — Voice: named pitch features in the convergence panel  *(the one substantive code change)*
**Why:** §5.2/§8/§11 forbid burying pitch in a single z-blended composite; the current convergence "Vocal arousal index" row is exactly that composite.
- Replace the single `vocal_index` row with **5 named eGeMAPS rows**, each a measure in the small-multiples panel with direction, heuristic noise band, and EXPLORATORY tag:
  - F0 mean ↓ · F0 variability ↓ · loudness ↓ · shimmer ↓ · **HNR ↑** (all toward relaxation). HNR's direction is acoustically soft → render it with a "direction soft" flag, but it still counts in the tally (matches the existing per-feature detail logic).
- **Drop `vocal_arousal_index` from the report** (headline + convergence). Raw eGeMAPS numbers remain in the collapsed per-channel detail (§8.4).
- Convergence tally counts the 5 voice measures + 2 face measures (tension, face_score): "X of Y measures moved toward relaxation (Z beyond noise)."
- **Honesty caveat (render near panel):** voice/face noise bands are **heuristic placeholders** pending the §14 validation sub-study (no established MDC). Keep existing green/gray/amber + standing caveats.
- Affected: `app.py` `_convergence_signals` / `_CONV_RANGE` / `_acoustic_report`; `test_report.py` convergence assertions.

### C2 — Remove rPPG entirely
- Delete `rppg_hr_hrv.py`, `test_rppg_synthetic.py`.
- `outcomes_bridge.py` → audio-only (drop the `ENABLE_RPPG` guard and the `--video` branch).
- `test_outcomes_bridge.py` → voice-only (drop the "rPPG disabled" check).
- Update doc notes in §10/§11/§13 of the authoritative spec to "removed" (not "disabled").
- Confirm no remaining `rppg` references in the active pipeline.

### C3 — OASIS stimulus fixes
- **Rename all 6 to content-neutral, valence-interleaved:** `1_P / 2_N / 3_U / 4_P / 5_N / 6_U` (positive, negative, neutral, repeating). Sorted filename order = interleaved; no leaked manipulation in names.
- **Swap the 2 human-figure negatives** (DepressedPose/FrustratedPose) for **2 moderate negative OASIS *scenes*** (user provides) so all three valence conditions match on content type.
- **Move `selected_images_ratings.csv` out** of `assets/oasis/` → `docs/oasis_selection.csv` (study documentation, separate from the live image folder). Keep a **private** filename→OASIS-ID mapping there (so the live folder stays blind).
- `assets/oasis/README.md` updated to the interleaved/content-neutral convention; images remain gitignored; empty-folder message unchanged.

### C4 — Silent-rest visible countdown
- Add a **~20 s countdown** to the silent-rest step (client-side, display-only `gr.HTML`/JS — does not touch the recorder or routing). Participant/RA still controls record start/stop.

### C5 — Copy / methods alignment
- Silent-rest prompt states the confirmed duration; image-description copy states "self/RA-paced, ~10 s each" (matches manual advance).
- Intro/script-card already reflect the two-step OASIS flow; adjust only where wording lags the above.

## Verification
- `./run_smoke_test.sh` passes after changes.
- `test_routing.py` still confirms face←silent, voice←image-description audio; OASIS-loader checks intact.
- `test_report.py` updated: convergence shows the 5 named voice rows + 2 face rows; no `vocal_arousal_index` in the report; no rPPG/HR rows; tally counts named measures.
- e2e on a sample pre/post pair: face populates from silent, eGeMAPS from image-description; schema clean (v4, no removed keys).
- Relaunch preview; confirm flow + countdown + named-feature convergence panel.

## Out of scope
Full repo rebuild · live in-app self-report numbers (REDCap-only stands) · auto-advance timer · the §14 validation sub-study (separate from this capture system) · any Zoom integration.

## Schema
**No change** — schema_version stays **4**; retained/removed keys per §9 unchanged (rPPG keys were already absent; dropping `vocal_arousal_index` from the *report* doesn't remove it from the stored `voice_stress` block, which keeps the raw eGeMAPS features).
