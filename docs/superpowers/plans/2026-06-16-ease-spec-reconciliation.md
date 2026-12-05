# EASE Spec-Reconciliation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the named gaps between the EASE app and `EASE_clinical_trial_system_spec.md` — named voice pitch features in the convergence panel, full rPPG removal, OASIS content-neutral/interleaved stimuli, and a silent-rest countdown.

**Architecture:** Targeted patch on the existing local Gradio app (`oasis-reading-task` @ cc1c614). Channels/bridges/schema/report structure stay; only the voice channel's *report representation* and the rPPG remnants change, plus stimulus naming and a UI countdown. Verify with the existing smoke harness + unit tests + headless e2e + preview.

**Tech Stack:** Python 3.11, Gradio 6, matplotlib, isolated venvs (`.venv`, `.venv-face`, `.venv-outcomes`) with subprocess bridges.

**Run all commands from** the repository folder. Tests are `__main__` scripts (not pytest): run `<venv>/bin/python <file>`; exit 0 = PASS.

---

### Task 0: Implementation branch

- [ ] **Step 1: Branch off the approved base**

```bash
git checkout oasis-reading-task
git checkout -b spec-reconciliation
git branch --show-current   # expect: spec-reconciliation
```

---

### Task 1: Remove rPPG entirely (C2)

**Files:**
- Delete: `rppg_hr_hrv.py`, `test_rppg_synthetic.py`
- Modify: `outcomes_bridge.py` (audio-only)
- Modify: `test_outcomes_bridge.py` (voice-only)

- [ ] **Step 1: Delete the rPPG module and its test**

```bash
git rm rppg_hr_hrv.py test_rppg_synthetic.py
```

- [ ] **Step 2: Rewrite `outcomes_bridge.py` to audio-only**

Replace the **entire file** with:

```python
"""Cross-venv bridge: run the openSMILE voice-acoustics module and emit JSON.

The Gradio webapp (app.py) runs in `.venv`. The voice-acoustics module runs in
`.venv-outcomes` (numpy 1.26.4 / opensmile) — a deliberately separate, incompatible
environment. The webapp cannot import it directly, so it shells out to THIS script
using the `.venv-outcomes` interpreter:

    .venv-outcomes/bin/python outcomes_bridge.py --audio speech.wav --out result.json

Results are written as JSON to --out (a file, not stdout) so log spam on stdout/stderr
can never corrupt the payload. The branch fails soft: a module error becomes an
{"error": ...} object rather than a crash.

JSON shape:  { "voice": { ...analyze_audio output... } | { "error": str } | null }
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description="EASE voice-acoustics bridge → JSON.")
    ap.add_argument("--audio", help="speech wav for openSMILE voice features")
    ap.add_argument("--out", required=True, help="path to write the JSON result")
    args = ap.parse_args()

    result = {"voice": None}
    if args.audio:
        try:
            from voice_features import analyze_audio
            result["voice"] = analyze_audio(args.audio)
        except Exception as e:  # noqa: BLE001 — surface as data, never crash the bridge
            result["voice"] = {"error": f"{type(e).__name__}: {e}"}

    Path(args.out).write_text(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 3: Update `test_outcomes_bridge.py` to voice-only**

In `test_outcomes_bridge.py`: delete the `build_face_video` function, the `TRUE_HR_BPM/FPS/SECONDS/HR_TOL_BPM` constants, the `import cv2`, and the `video=` building/passing. The `run_bridge` call becomes `run_bridge(audio=audio)`. Replace the rPPG-branch block:

```python
        print("── bridge end-to-end test (voice active · rPPG disabled) ──")
        result = run_bridge(video=video, audio=audio)

        # ----- rPPG branch (must stay disabled) -----
        if result.get("rppg") is None:
            print("  ✓ rPPG disabled — bridge returns rppg=None even with --video (ENABLE_RPPG=False)")
        else:
            print(f"  ✗ FAIL rPPG should be disabled but returned: {result.get('rppg')}")
            ok = False

        # ----- voice branch -----
```

with:

```python
        print("── bridge end-to-end test (voice-acoustics only) ──")
        result = run_bridge(audio=audio)

        # ----- rPPG must be fully gone (no key at all) -----
        if "rppg" not in result:
            print("  ✓ rPPG fully removed — no 'rppg' key in bridge output")
        else:
            print(f"  ✗ FAIL bridge still emits 'rppg': {result.get('rppg')}")
            ok = False

        # ----- voice branch -----
```

(Also remove the now-unused `video = td / "face.mp4"` line and its `build_face_video(video)` call in `main`.)

- [ ] **Step 4: Run the bridge test — expect PASS**

```bash
.venv-outcomes/bin/python test_outcomes_bridge.py
```
Expected: `RESULT: PASS ✅` (voice features populated, no `rppg` key).

- [ ] **Step 5: Verify no rPPG references remain in the active pipeline**

```bash
grep -rnE "rppg|hr_hrv|ENABLE_RPPG" app.py outcomes_bridge.py join_outcomes.py run_smoke_test.sh
```
Expected: **no matches** (empty output). If any appear, remove them.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "Remove rPPG channel entirely (module, bridge branch, test)"
```

---

### Task 2: Named voice pitch features in the convergence panel (C1)

**Files:**
- Modify: `app.py` — `_CONV_RANGE`, `_convergence_signals` voice block, `_acoustic_report`
- Modify: `test_report.py` — `_state` voice fields + convergence assertions

- [ ] **Step 1: Update the failing test first — `test_report.py` `_state` voice fields**

In `test_report.py`, replace the `_state` signature and `voice_stress` dict so each named feature has pre/post values that move toward relaxation. Change the signature line and the `voice_stress` dict inside `tp`:

```python
def _state(sr_done=True,
           f0_b=30.0, f0_p=26.0, f0v_b=0.30, f0v_p=0.15,
           loud_b=0.80, loud_p=0.60, shim_b=1.20, shim_p=0.90, hnr_b=10.0, hnr_p=13.0,
           tension_b=0.30, tension_p=0.10, face_b=0.10, face_p=0.55,
           dur=20.0, dstd=0.05):
    """Build a minimal pre/post state dict mirroring do_analyze's state[label]
    for the reduced channel set (face + voice-eGeMAPS, named features)."""
    def tp(f0, f0v, loud, shim, hnr, tension, face):
        return {
            "face": {"duchenne": 0.6, "tension_au": tension, "face_score": face,
                     "AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6,
                     "n_frames": 20, "duchenne_std": dstd},
            "face_score": face,
            "voice_stress": {"F0_mean_semitone": f0, "F0_variability": f0v,
                             "loudness_mean": loud, "shimmer_dB": shim, "HNR_dB": hnr,
                             "jitter": 0.02, "duration_s": dur},
            "audio_missing": False, "redcap_id": "R123", "selfreport_done": sr_done, "time": "t",
        }
    return {"baseline": tp(f0_b, f0v_b, loud_b, shim_b, hnr_b, tension_b, face_b),
            "post": tp(f0_p, f0v_p, loud_p, shim_p, hnr_p, tension_p, face_p)}
```

Then replace the convergence-logic assertion block (the `vocal_index`/`tension`/`face_score` checks and the `convergence kinds ==` check) with:

```python
    # ── convergence: named voice features + face, all toward relaxation ──
    k = _by_kind(app._convergence_signals(_state()["baseline"], _state()["post"]))
    for kind in ("f0_mean", "f0_var", "loudness", "shimmer", "hnr", "tension", "face_score"):
        checks.append((f"{kind} present in convergence", kind in k))
    checks.append(("F0 mean ↓ → green", k["f0_mean"]["status"] == "green"))
    checks.append(("loudness ↓ → green", k["loudness"]["status"] == "green"))
    checks.append(("HNR ↑ → green", k["hnr"]["status"] == "green"))
    checks.append(("face_score ↑ → green", k["face_score"]["status"] == "green"))
    checks.append(("convergence kinds == 5 voice + 2 face",
                   set(k) == {"f0_mean", "f0_var", "loudness", "shimmer", "hnr", "tension", "face_score"}))
    checks.append(("NO vocal_index composite kind", "vocal_index" not in k))
```

Update the summary-tally assertion to the new counts:

```python
    md_present, img_present = app.report(_state(sr_done=True))
    checks.append(("summary tally: 7 of 7 toward, 7 beyond noise",
                   "7 of 7 objective channels moved toward relaxation" in md_present
                   and "7 beyond measurement noise" in md_present))
```

Update the "no composite line" assertion to also forbid the composite index from the report body:

```python
    checks.append(("no vocal_arousal_index composite in report",
                   "vocal_arousal_index" not in md_present and "Vocal arousal" not in md_present))
```

(Keep all other assertions: primary-first, collapsible, banner present/absent, no Cardiovascular/HR, no Linguistic, image ndarray.)

- [ ] **Step 2: Run the report test — expect FAIL**

```bash
.venv/bin/python test_report.py
```
Expected: FAIL (KeyError on `f0_mean` / missing kinds — convergence still emits `vocal_index`).

- [ ] **Step 3: Update `_CONV_RANGE` in `app.py`**

Replace the `_CONV_RANGE` dict with:

```python
_CONV_RANGE = {
    # voice — eGeMAPS named features (display ranges; relaxation = lower arousal)
    "f0_mean":   (15.0, 40.0, False),   # semitones from 27.5 Hz; lower = calmer
    "f0_var":    (0.0, 1.0, False),     # F0 dispersion; lower = calmer
    "loudness":  (0.0, 3.0, False),     # lower = less vocal effort
    "shimmer":   (0.0, 3.0, False),     # dB; lower = steadier amplitude
    "hnr":       (0.0, 30.0, True),     # dB; higher = less strain (direction soft)
    # face — OpenFace AUs
    "tension":   (0.0, 1.0, False),     # lower = more relaxed
    "face_score": (-1.0, 1.0, True),    # higher = more relaxed
}
```

- [ ] **Step 4: Replace the voice block in `_convergence_signals`**

Replace the `# ── EXPLORATORY — vocal arousal index (openSMILE) + short-clip flag ──` block with:

```python
    # ── EXPLORATORY — voice eGeMAPS named features (no established MDC; heuristic
    #    noise bands pending the validation sub-study). Pitch surfaced by name, not
    #    folded into a z-blended composite (spec §5.2/§8/§11).
    bs, ps = b.get("voice_stress"), p.get("voice_stress")
    if bs and ps and "error" not in bs and "error" not in ps:
        dur = min(_num(bs.get("duration_s")) or 1e9, _num(ps.get("duration_s")) or 1e9)
        short = "short clip (<12 s)" if dur < 12.0 else ""
        add("F0 mean", "EXPLORATORY", "f0_mean", -1,
            bs.get("F0_mean_semitone"), ps.get("F0_mean_semitone"), " st", "{:+.2f}", 0.5)
        add("F0 variability", "EXPLORATORY", "f0_var", -1,
            bs.get("F0_variability"), ps.get("F0_variability"), "", "{:+.3f}", 0.05, note=short)
        add("Loudness", "EXPLORATORY", "loudness", -1,
            bs.get("loudness_mean"), ps.get("loudness_mean"), "", "{:+.3f}", 0.10)
        add("Shimmer", "EXPLORATORY", "shimmer", -1,
            bs.get("shimmer_dB"), ps.get("shimmer_dB"), " dB", "{:+.3f}", 0.20, note=short)
        add("HNR", "EXPLORATORY", "hnr", +1,
            bs.get("HNR_dB"), ps.get("HNR_dB"), " dB", "{:+.2f}", 1.0, note="direction soft")
```

- [ ] **Step 5: Replace `_acoustic_report` (drop composite; show named table)**

Replace the whole `_acoustic_report` function with:

```python
def _acoustic_report(b, p, show_voice_detail=False) -> str:
    """Per-channel detail for openSMILE / eGeMAPS voice acoustics — the named features
    as a Δ table (no z-blended composite; pitch is surfaced by name in the convergence
    panel and here). show_voice_detail adds jitter for completeness."""
    bv, pv = b.get("voice_stress"), p.get("voice_stress")
    if not bv or not pv or "error" in bv or "error" in pv:
        return ""
    out = "\n\n### 🎚 Voice acoustics (eGeMAPS — EXPLORATORY)\n\n"
    out += "| Measure | Δ | Direction | Interpretation |\n|---|---|---|---|\n"
    out += _delta_row("F0 mean", bv.get("F0_mean_semitone"), pv.get("F0_mean_semitone"), -1, unit=" st",
                      note="lower pitch often = calmer") + "\n"
    out += _delta_row("F0 variability", bv.get("F0_variability"), pv.get("F0_variability"), -1, fmt="{:+.3f}",
                      note="lower = flatter/steadier pitch") + "\n"
    out += _delta_row("Loudness", bv.get("loudness_mean"), pv.get("loudness_mean"), -1, fmt="{:+.3f}",
                      note="lower = less vocal effort") + "\n"
    out += _delta_row("Shimmer", bv.get("shimmer_dB"), pv.get("shimmer_dB"), -1, unit=" dB", fmt="{:+.3f}",
                      note="lower = steadier amplitude") + "\n"
    out += _delta_row("HNR", bv.get("HNR_dB"), pv.get("HNR_dB"), +1, unit=" dB",
                      note="higher = less strain (direction soft)") + "\n"
    if show_voice_detail:
        out += _delta_row("Jitter", bv.get("jitter"), pv.get("jitter"), -1, fmt="{:+.4f}",
                          note="lower = steadier voice") + "\n"
    out += "\n*eGeMAPS features; relaxation = lower pitch/loudness/shimmer. Noise bands are heuristic (no established MDC).*\n"
    return out
```

- [ ] **Step 6: Run the report test — expect PASS**

```bash
.venv/bin/python test_report.py
```
Expected: `RESULT: PASS ✅` (7 named+face kinds, 7/7 tally, no composite).

- [ ] **Step 7: Eyeball the rendered convergence image**

```bash
.venv/bin/python -c "import test_report; test_report.main()" >/dev/null 2>&1
open /tmp/report_present.png
```
Expected: 7 rows (F0 mean, F0 variability, Loudness, Shimmer, HNR, Face tension, Face score), all green arrows toward relaxation; no "Vocal arousal index" row.

- [ ] **Step 8: Commit**

```bash
git add app.py test_report.py
git commit -m "Voice: named eGeMAPS pitch features in convergence; drop vocal_arousal_index composite (spec §5.2/§8)"
```

---

### Task 3: OASIS stimuli — content-neutral, interleaved, CSV relocated (C3)

**Files:**
- Move: `assets/oasis/selected_images_ratings.csv` → `docs/oasis_selection.csv`
- Rename: image files in `assets/oasis/` (gitignored)
- Modify: `assets/oasis/README.md`

> Images are gitignored — these are local filesystem operations, not committed content. The 2 negative *scenes* are provided by the user (see Step 4).

- [ ] **Step 1: Relocate the ratings CSV out of the live image folder**

```bash
mkdir -p docs
git mv assets/oasis/selected_images_ratings.csv docs/oasis_selection.csv 2>/dev/null \
  || mv assets/oasis/selected_images_ratings.csv docs/oasis_selection.csv
ls assets/oasis/*.csv 2>/dev/null && echo "STILL THERE — fix" || echo "  ✓ CSV out of live folder"
```

- [ ] **Step 2: Rename the existing positive/neutral images to interleaved content-neutral slots**

Interleaved order = positive, negative, neutral, repeating → sorted filenames `1_P 2_N 3_U 4_P 5_N 6_U`. Remove the human-figure negatives (being swapped per the design decision):

```bash
cd assets/oasis
mv positive_1_Lake9.jpg     1_P.jpg
mv neutral_1_Paperclips1.jpg 3_U.jpg
mv positive_2_Beach2.jpg    4_P.jpg
mv neutral_2_Wall4.jpg      6_U.jpg
rm -f negative_1_DepressedPose1.jpg negative_2_FrustratedPose2.jpg
cd ../..
ls assets/oasis/
```
Expected: `1_P.jpg 3_U.jpg 4_P.jpg 6_U.jpg README.md` (slots `2_N.jpg`, `5_N.jpg` pending Step 4).

- [ ] **Step 3: Rewrite `assets/oasis/README.md`**

Replace the file with:

```markdown
# OASIS image-description task — image folder

The app (`load_oasis_images()` in `app.py`) loads whatever image files are here, in
**sorted-filename order**, the same order at pre and post.

## Convention (content-neutral, valence-interleaved)

Six images, **2 positive / 2 negative / 2 neutral**, named so they sort interleaved by
valence and leak nothing about the manipulation:

```
1_P.jpg   positive
2_N.jpg   negative
3_U.jpg   neutral
4_P.jpg   positive
5_N.jpg   negative
6_U.jpg   neutral
```

- **Negatives are moderate SCENES** (not human-figure/graphic) so all three valence
  conditions match on content type (scenes/objects).
- Accepted extensions: `.jpg .jpeg .png .webp .gif .bmp`.
- Empty folder → the app shows a "no images found" message, no crash.
- Images are **gitignored** (not bundled). The private filename→OASIS-ID + valence/arousal
  mapping lives in `docs/oasis_selection.csv`, kept out of this live folder for blinding.
- Order is fixed; `load_oasis_images()` marks where a seeded per-participant randomization
  could later be added (kept fixed so pre = post).
```

- [ ] **Step 4: USER-PROVIDED — drop in the 2 negative scenes**

Wait for the user to place 2 moderate negative OASIS **scene** images, named `2_N.jpg` and `5_N.jpg`, into `assets/oasis/`. Add their OASIS-IDs + ratings to `docs/oasis_selection.csv`. Then verify the loader sees all six in order:

```bash
.venv/bin/python -c "import app; print([p.split('/')[-1] for p in app.load_oasis_images()])"
```
Expected: `['1_P.jpg', '2_N.jpg', '3_U.jpg', '4_P.jpg', '5_N.jpg', '6_U.jpg']`

> If the user hasn't provided them yet, proceed — the app shows whatever is present; the missing negatives are a data task, not a code blocker.

- [ ] **Step 5: Commit (README + CSV move only; images are gitignored)**

```bash
git add assets/oasis/README.md docs/oasis_selection.csv
git commit -m "OASIS: content-neutral interleaved naming convention; relocate ratings CSV to docs/"
```

---

### Task 4: Silent-rest countdown + configurable duration (C4, §13.3)

**Files:**
- Modify: `app.py` — add `SILENT_REST_SECONDS`, a countdown `gr.HTML`, place it by the silent step

- [ ] **Step 1: Add the duration constant**

Near the other config constants in `app.py` (after `OASIS_DIR`/`load_oasis_images`), add:

```python
# Silent-rest duration (seconds). Confirm against the IRB protocol; spec default = 20.
SILENT_REST_SECONDS = 20
```

- [ ] **Step 2: Add a display-only countdown widget in `build_ui`**

Immediately after the inline protocol `gr.Markdown(...)` block (the "Standardized protocol —" one) and before the OASIS panel, add:

```python
        gr.HTML(
            f"""
            <div style="margin:6px 0;padding:8px 12px;border:1px solid #ccc;border-radius:8px;display:inline-block;">
              <b>🤫 Silent-rest timer</b>
              <button type="button" style="margin:0 8px;padding:2px 10px;cursor:pointer;"
                onclick="(function(){{var n={SILENT_REST_SECONDS};var el=document.getElementById('ease-rest-count');
                el.textContent=n;var t=setInterval(function(){{n--;el.textContent=n;
                if(n<=0){{clearInterval(t);el.textContent='✅ done — stop the silent recording';}}}},1000);}})()">
                ▶ Start {SILENT_REST_SECONDS}s timer</button>
              <span id="ease-rest-count" style="font-weight:bold;">{SILENT_REST_SECONDS}</span>
              <span style="color:#888;"> s — start this and the SILENT recording together.</span>
            </div>
            """
        )
```

- [ ] **Step 3: Verify the app still builds**

```bash
.venv/bin/python -c "import app; app.build_ui(); print('UI OK')" 2>&1 | grep -E "UI OK|Error"
```
Expected: `UI OK`.

- [ ] **Step 4: Commit**

```bash
git add app.py
git commit -m "Add silent-rest countdown widget + SILENT_REST_SECONDS constant"
```

> Note for executor: the countdown uses an inline `onclick`. If the live preview (Task 6) shows the button does nothing (Gradio sanitized the handler), fall back to a static `gr.Markdown(f"**Silent rest: ~{SILENT_REST_SECONDS} seconds** — the RA times it.")` and drop the HTML. The countdown is "preferred," not required (spec §3).

---

### Task 5: Copy alignment (C5)

**Files:**
- Modify: `app.py` — silent-rest + image-description wording

- [ ] **Step 1: Make the silent-rest copy reference the duration constant and confirm "no auto-advance"**

In `SCRIPT_CARD_MD`, the silent-rest prompt currently hard-codes "twenty seconds". Leave the verbatim quote but ensure the surrounding instruction matches `SILENT_REST_SECONDS`. In the inline protocol `gr.Markdown` list item for the image step, confirm it reads self/RA-paced (it already says "describe the 6 images aloud, ~10s each" — manual advance). Add an explicit pacing note to the image-description bullet:

Change the inline protocol bullet 2 to:

```python
            "2. **② IMAGE DESCRIPTION (required, second):** *describe the 6 images aloud, self/RA-paced ~10s each* (use **Next →** in the image panel below) — feeds **VOICE** (eGeMAPS acoustics).\n\n"
```

- [ ] **Step 2: Verify build + no stale references**

```bash
.venv/bin/python -c "import app; app.build_ui(); print('UI OK')" 2>&1 | grep -E "UI OK|Error"
grep -nE "vocal arousal index|read the paragraph|heart rate|read-aloud" app.py || echo "  ✓ no stale copy"
```
Expected: `UI OK` and `✓ no stale copy`.

- [ ] **Step 3: Commit**

```bash
git add app.py
git commit -m "Copy: self/RA-paced image description; silent-rest duration via constant"
```

---

### Task 6: Full verification

- [ ] **Step 1: Run the smoke harness — expect all green**

```bash
./run_smoke_test.sh 2>&1 | tail -5
```
Expected: `SMOKE TEST: PASS ✅` (count may differ from 13 since the rPPG bridge test changed; all must pass, 0 failed).

- [ ] **Step 2: Confirm routing + OASIS loader test passes**

```bash
.venv/bin/python test_routing.py 2>&1 | tail -3
```
Expected: `RESULT: PASS ✅` (face←silent, voice←image-description audio; loader checks).

- [ ] **Step 3: Headless e2e — face + voice populate, schema clean**

```bash
rm -rf /tmp/ease_smoke && mkdir -p /tmp/ease_smoke
ffmpeg -y -loglevel error -loop 1 -i samples/sample_face.jpg -i samples/pre_speech.wav \
  -map 0:v -map 1:a -c:v libx264 -pix_fmt yuv420p -r 30 -t 12 \
  -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:a aac /tmp/ease_smoke/test_pre.mp4
ffmpeg -y -loglevel error -loop 1 -i samples/sample_face.jpg -i samples/post_speech.wav \
  -map 0:v -map 1:a -c:v libx264 -pix_fmt yuv420p -r 30 -t 12 \
  -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:a aac /tmp/ease_smoke/test_post.mp4
.venv/bin/python headless_e2e.py /tmp/ease_smoke/test_pre.mp4 /tmp/ease_smoke/test_post.mp4 /tmp/ease_smoke 2>&1 | tail -4
```
Expected: `HEADLESS E2E: PASS ✅` (face + voice_stress, schema v4, no removed keys).

- [ ] **Step 4: Relaunch preview and confirm flow**

```bash
.venv/bin/python -c "import app; app.build_ui(); print('builds')"
```
Then via the preview tooling (not bash): start `ease-app`, confirm — silent-rest step + countdown button, OASIS stepper (Next → advances), convergence panel shows the 5 named voice rows + 2 face rows with no "Vocal arousal index" / no HR / no circumplex, intro/script copy matches.

- [ ] **Step 5: Final commit if any preview-driven fixes were made**

```bash
git add -A && git commit -m "Verification fixes" || echo "nothing to commit"
```

---

## Self-Review

**Spec coverage:** C1 → Task 2 ✓ · C2 → Task 1 ✓ · C3 → Task 3 ✓ · C4 → Task 4 ✓ · C5 → Task 5 ✓ · §13 decisions baked in (rPPG removed=Task 1, REDCap-only=unchanged, 20s=Task 4 constant, manual advance=Task 5 copy, scene negatives=Task 3 Step 4) ✓ · Verification → Task 6 ✓. No schema change (per design) — no schema task needed.

**Placeholder scan:** Task 3 Step 4 depends on user-provided images — explicitly flagged as a data task with a proceed-anyway note, not a code placeholder. All code steps contain full code.

**Type/name consistency:** `_CONV_RANGE` kinds (`f0_mean/f0_var/loudness/shimmer/hnr/tension/face_score`) match the `add(..., kind, ...)` calls in `_convergence_signals` and the `test_report.py` assertions. `voice_stress` keys (`F0_mean_semitone/F0_variability/loudness_mean/shimmer_dB/HNR_dB/jitter`) match `voice_features.py` output and the `_state` test fixture. `SILENT_REST_SECONDS` defined in Task 4 Step 1, used in Steps 2 and Task 5.
