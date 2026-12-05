# EASE Affect Detection — Upload-and-Analyze Webapp

A **local, single-researcher** tool that turns participant recordings into
**de-identified objective markers** for the EASE auricular-massage study. It runs
at `http://127.0.0.1:7860` (localhost only) and is an **upload-and-analyze** app —
**not** a recording tool. Participants record their own clips locally (the laptop's
built-in camera app, with Zoom supervision) and send them to the researcher, who uploads them here.

Within a session this measures relaxation change **before vs after** the massage,
keyed `participant` + `timepoint` (pre/post).

> **About this repository.** It is public so the study's laptops can download signed
> releases from [Releases](https://github.com/onbiggerthingsB/ease/releases); it is an internal
> research tool of the EASE study team, not a product. It contains **no participant data**:
> recordings are deleted right after analysis and results stay on each laptop. The test inputs
> in `samples/` are a crop of NASA's public-domain portrait of astronaut Eileen Collins (the
> scikit-image `astronaut` test image) and synthetic speech-like audio, both made by
> `samples/make_samples.py`; every clip in `golden/` is built from them. The face (OpenFace 3.0)
> and voice (openSMILE) tools are downloaded at install time and are licensed for
> **non-commercial research use only** (see *Known risks* below).

> **The PRIMARY endpoint is self-report** (PSS-10 / PANAS / DASS-21), captured
> externally in **REDCap** and scored by `selfreport_scores.py`. Everything this
> webapp produces is **secondary, exploratory objective evidence** that complements
> the self-report.

## Two active objective channels

Both are exploratory secondary markers. Each reads **only** the clip the study
design makes valid for it — a missing clip gates only its own channel to n/a; the
app never reads a channel from the wrong clip (talking corrupts the AU12 smile).

| Channel | Tool | venv | Reads | Output |
|---|---|---|---|---|
| **Face** | OpenFace 3.0 (`openface-test`, CMU MultiComp) via `face_bridge.py` | `.venv-face` | **silent** clip | Action-Unit occurrence scores only (0–1, uncalibrated) — **no emotion classifier** |
| **Voice acoustics** | openSMILE / eGeMAPS (`voice_features.py` via `outcomes_bridge.py`) | `.venv-outcomes` | **description** clip | named eGeMAPS features (F0, loudness, HNR, shimmer, jitter) |

**Face is AU-only.** From OpenFace 3.0 Action Units:

```
duchenne   = (AU06 + AU12) / 2          # genuine-smile muscles
tension_au = (AU01 + AU04 + AU09) / 3   # inner-brow raise, brow lower, nose wrinkle
face_score = duchenne − tension_au
```

This is a *relaxation* construct (smile vs. brow/nose tension), a **narrower
instrument** than an emotion model — it does not read happiness/sadness/anger, only
these AUs (and OpenFace 3.0's AU9 sensitivity is weak).

**The AU values are occurrence scores, not intensities.** OpenFace 3.0's AU head is an
occurrence detector — trained with a weighted asymmetric loss and evaluated by F1
(Hu et al., 2025, arXiv:2506.02891) — and each value is an **uncalibrated 0–1
cosine-similarity score** (`face_bridge.py` keeps the raw head output). They are not
FACS intensity grades; only within-subject change on this same pipeline is interpretable.

**`tension_au` is an exploratory brow/forehead composite with a known floor.** At silent
rest AU04 (brow lowerer) and AU09 (nose wrinkler) read ~0.000 in the pilots, so the
composite — the report's *Brow/forehead composite* row — mostly reflects AU01 (inner-brow
raiser, frontalis). It is **not** a validated corrugator/relaxation marker: AU04 at the
floor cannot register a further decrease.

**Voice acoustics** extracts the eGeMAPSv02 Functionals set and foregrounds a stress
subset (F0 mean + variability, jitter, shimmer, HNR, loudness, alpha-ratio,
Hammarberg index, voiced-segments/sec) plus a composite `vocal_arousal_index`. The
description clip's audio is extracted to **16 kHz mono** before analysis. Per-subject
**pre→post change** is the analysis unit.

## The two clips per timepoint

Each timepoint, the researcher uploads **two** clips; per session, **four** total
(baseline silent + baseline description, post silent + post description):

| Clip | Participant did | Drives |
|---|---|---|
| **Silent** (~20 s) | Sit still, silent, relaxed face, look at the lens | **Face** (OpenFace AUs) |
| **Description** | Describe the 6 OASIS images aloud (same images, same order pre↔post) | **Voice acoustics** (eGeMAPS) |

**Why two clips:** talking distorts the smile/tension AUs, so the face channel needs
a silent clip; the voice channel needs actual speech with controlled content. Showing
the **same OASIS images in the same order** at pre and post keeps the elicited speech
(and its acoustics) comparable across timepoints. Routing in `do_analyze` is strict:
silent → face, description → voice; a missing clip gates only its own channel to
`None` and is never substituted from the other clip.

## Setup

Already done in this folder. Uses `uv` + **Python 3.11**.

```bash
cd ease-affect-test
source .venv/bin/activate   # or use .venv/bin/python directly
```

### Why three isolated venvs

The stacks have mutually incompatible numpy/scipy/torch pins, so each runs in its own
venv; the webapp shells out to the others via subprocess bridges.

| venv | Holds | Why isolated |
|---|---|---|
| `.venv` | the Gradio webapp (`app.py`) | main app |
| `.venv-face` | OpenFace 3.0 (`openface-test`, torch 2.12 / numpy 1.26) | incompatible torch/numpy vs `.venv` |
| `.venv-outcomes` | openSMILE / eGeMAPS + self-report scoring (numpy 1.26 `<2`, scipy 1.17) | needs newer scipy than the app pins |

## Running the webapp — `app.py`

```bash
.venv/bin/python app.py        # → http://127.0.0.1:7860 (opens in browser)
```

Workflow:

1. **Enter the Participant ID** (required — it is the `runs/` folder name and the join
   key; a blank ID would collapse two subjects onto one record).
2. **Upload the baseline pair** — the **silent** clip and the **description** clip.
3. Click **Analyze baseline**.
4. Have the participant perform the EASE 4-step auricular massage on both ears.
5. **Upload the post pair** and click **Analyze post**.
6. Click **Generate report** → the before → after report (scoring v2, `scoring.py`): one
   scored marker per channel — the brow/forehead composite (face) and pitch (voice), lower =
   calmer, each against a rule-of-thumb band, not scored when the pair fails a quality check —
   with the other features described but never counted, the change chart (`report_chart.py`)
   and a closed details section (incl. the exploratory MediaPipe brow geometry and the previous
   v1 tally for comparison). **Download CSV** gives the de-identified rows.

Notes:

- **Self-report gate:** tick the *self-report completed* box and enter the REDCap
  record ID. *Analyze* shows a 🛑 **PRIMARY ENDPOINT MISSING** banner when the box is
  unchecked — the objective markers here are secondary, so the self-report must be
  captured in REDCap before the participant leaves.
- **Graceful degradation:** if a clip is missing, only its channel is gated to n/a
  (recorded honestly in the result), never read from the other clip.
- **Face backend swap:** `EASE_FACE_BACKEND=pyfeat` selects a legacy in-process Py-Feat
  path (lazy-loaded) for rollback / agreement checks; default is `openface`. Py-Feat and torch
  are no longer in `.venv`, so this rollback needs a **manual** py-feat install first; without
  it every clip is recorded as face status `backend error` (never as `no face`).

### OASIS images

The description task shows the standardized OASIS image set in `assets/oasis/`
(2 positive / 2 negative / 2 neutral), loaded in sorted-filename order so pre and post
show the **same images in the same order**.

## PHI handling

**Uploaded clips and the extracted 16 kHz WAV are deleted after analysis on every
path** — `do_analyze` purges them in a `try/finally`, and a launch-time + reset-time
sweep removes any media orphaned by a hard crash. The face bridge's per-frame jpgs live in
an app-owned temp dir that is deleted after every run, even a timed-out one; the launch
sweep also clears the partial `tmpXXXX` file an aborted upload leaves behind. **Only
de-identified JSON/CSV persist.** Face/audio never leaves the machine.

## Persisted output (schema v4, append-only)

Each *Analyze* writes a **new, timestamped** file:

```
runs/{participant}_{pre|post}/result-<ISO-timestamp>.json
```

It is **append-only** — a re-record writes another `result-<ts>.json` and never
truncates a prior one, so a re-analysis can't destroy an earlier baseline.
`join_outcomes.py` selects the newest file per participant×timepoint.
**`schema_version` = 4** (reduced channel set). Keys include:
`schema_version, participant, timepoint, time, redcap_id, selfreport_done,
audio_missing, face{AU01,AU04,AU06,AU09,AU12, duchenne, tension_au, face_score,
n_frames, duchenne_std}, scores{face}, voice_stress{…eGeMAPS…},
face_status, voice_status, silent_speech_flag`. NaN is sanitized to `null` so the
JSON is always valid.

## CLI tools (run in `.venv-outcomes`)

### `voice_features.py` — acoustic stress markers (openSMILE eGeMAPS)

Extracts the eGeMAPSv02 Functionals set, foregrounds the stress subset, and computes
`vocal_arousal_index`. Reports within-participant pre→post delta and % change.

```bash
.venv-outcomes/bin/python voice_features.py pre.wav post.wav --participant P001
# → prints the pre/post comparison table, writes voice_features.csv (va_* in the merge)
```

- Requires **actual speech** recorded with the **same prompt + microphone** at both
  timepoints. eGeMAPS is sample-rate dependent, so every clip is analyzed at a fixed
  16 kHz (openSMILE resamples).
- A second pitch tracker, SwiftF0 (`swiftf0_pitch.py`, run in its own subprocess after
  openSMILE), adds `swiftf0_*` columns (median / mean / p20-p80 range in semitones re 27.5 Hz,
  voiced time, and the gap to openSMILE's median pitch). Exploratory and never scored; if it
  cannot run, `swiftf0_error` says why and every openSMILE value is unchanged.

### `selfreport_scores.py` — validated self-report from REDCap (the PRIMARY endpoint)

Scores item-level REDCap exports into the same per-participant / per-timepoint schema
so the self-report joins the objective channels. Pure-Python (pandas + requests); all
REDCap field names live in a `CONFIG` dict at the top (the scoring logic never
hardcodes a field).

- **PSS-10** (0–40) — reverse-scores items 4,5,7,8.
- **PANAS-20** — Positive Affect + Negative Affect (each 10–50).
- **DASS-21** — Depression / Anxiety / Stress subscales (sum ×2, each 0–42).
- Missing data: prorate a subscale if <20% of its items are missing, else NaN + a `*_flag`.

```bash
.venv-outcomes/bin/python selfreport_scores.py redcap_export.csv
.venv-outcomes/bin/python selfreport_scores.py --redcap-api   # pulls via REDCap API
#   (reads REDCAP_URL + REDCAP_TOKEN env vars)
# → writes selfreport_scores.csv (sr_* in the merge) + selfreport_scores_deltas.csv
```

### `join_outcomes.py` — one analysis-ready table

Merges the channel CSVs **plus the webapp's face JSON** into a single wide table keyed
on `participant` + `timepoint`, columns source-prefixed so nothing collides:

| Prefix | Channel | Source |
|---|---|---|
| `sr_*` | self-report (PRIMARY) | `selfreport_scores.csv` |
| `va_*` | voice acoustics | `voice_features.csv` (+ `voice_stress` from the JSON) |
| `face_*` | face Action Units | `runs/**/result-*.json` (OpenFace AUs) |

```bash
.venv-outcomes/bin/python join_outcomes.py        # → ease_merged.csv
```

- **Outer join** — a participant×timepoint with data from any channel appears, NaN
  where missing. Selects the newest `result-*.json` per participant×timepoint; emits
  schema-version + unknown-channel warnings so a stale or new channel can't silently vanish.

## Tests

The `test_*.py` files are self-contained scripts (each prints `RESULT: PASS` and exits
0/1); run each in its module's venv:

```bash
.venv/bin/python          test_routing.py                 # strict silent→face / description→voice routing
.venv/bin/python          test_report.py                  # Δ report layout
.venv-face/bin/python     test_face.py                    # OpenFace AU sanity check
.venv-outcomes/bin/python test_voice_features_synthetic.py # eGeMAPS stress features populate
.venv-outcomes/bin/python test_voice_sr.py                # eGeMAPS sample-rate handling
.venv-outcomes/bin/python test_outcomes_bridge.py         # voice via the webapp bridge
.venv-outcomes/bin/python test_selfreport_scores.py       # hand-calculated PSS/PANAS/DASS
.venv-outcomes/bin/python test_join_outcomes.py           # merge all channels into one table
```

`run_smoke_test.sh` is a re-runnable end-to-end pre-flight that exercises every
automated check across the venv-split stacks and prints one PASS/FAIL line per check:

```bash
./run_smoke_test.sh
```

## Capture-validation scaffold — `compare_app.py`

A separate, removable web-vs-Zoom capture-validation tool on **port 7861**. It records
the same content twice (once locally, once via Zoom) and compares the resulting
acoustics, to check whether Zoom's processing distorts the eGeMAPS features. It does
**not** touch `app.py`'s clinical flow. To remove: delete `compare_app.py`,
`compare_capture.py`, and `test_compare.py`.

## Permissions (macOS)

The webapp itself does not record — participants record on their own machines.
`compare_app.py` (the validation scaffold) does capture, so its first run triggers
macOS camera + microphone prompts; grant both in System Settings → Privacy & Security.

## Known risks

| Issue | Action |
|---|---|
| **OpenFace 3.0 (`openface-test` 0.1.26) is noncommercial-research-only** — CMU *Academic or Non-Profit Organization Noncommercial Research Use Only* license: personal, non-transferable, "noncommercial internal research purposes", no third-party access ([LICENSE](https://github.com/CMU-MultiComp-Lab/OpenFace-3.0/blob/main/LICENSE)); the weights (`nutPace/openface_weights`) carry **no license**. Not permissive | Fine for this academic study; **any commercial use needs a license decision by the PI / MGH Innovation** |
| **openSMILE 2.6.0 is under the audEERING Research License** — non-commercial; clause B allows commercial research whose primary purpose is publication; the commercial-use restriction extends to "features extracted with the software" ([LICENSE](https://github.com/audeering/opensmile-python/blob/main/LICENSE), also shipped in the wheel). PyPI's *MIT* classifier is misleading | Same: fine for this academic study; commercial use needs a PI / MGH Innovation license decision |
| **SwiftF0 0.3.0 (`swift-f0`, second pitch tracker, exploratory) is MIT**; it runs on **onnxruntime 1.32.0 (MIT)**, which pulls in protobuf (BSD-3-Clause). Permissive. It is a second opinion on pitch only (report details + CSV, a "read with care" note when it is more than 1 semitone from openSMILE's median pitch), never scored | No license action needed. onnxruntime 1.32.0 ships Windows x86_64 and macOS 14+ arm64 wheels only (no Intel-Mac wheel); if it cannot load, the voice values are unaffected and `swiftf0_error` says why |
| **Face channel is smile-vs-tension AUs only** (no emotion model) | Appropriate for relaxation, but report it as a limitation; AU9 detection is weak |
| **AU values are uncalibrated 0–1 occurrence scores**, and `tension_au` floors at rest (AU04/AU09 ≈ 0.000 in the pilots, so it mostly tracks AU01) | Report it as an exploratory brow/forehead composite, not a validated corrugator/relaxation marker |
| **Bias** — AU models skew to majority-group faces | Report per-subgroup accuracy if face is a primary EASE outcome |
| **Barrett et al. 2019** critique of FER as "true emotion" | Frame outputs as *operationalized affective signals*, not ground truth |
| **N=1 single-trial signal is noisy** | Use within-subject pre/post + group statistics for inference |

## Dependency pins (Python 3.11)

- `.venv-face`: `openface-test==0.1.26`; pin the weights revision when downloading:
  ```bash
  .venv-face/bin/python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('nutPace/openface_weights', revision='3844412b54706ed0a930b99589508ed3c101f39e', local_dir='weights')"
  ```
- `.venv-outcomes`: `numpy==1.26.4` (pinned `<2`), `scipy==1.17.1`, `pandas`,
  `opensmile==2.6.0`, `soundfile`, `swift-f0==0.3.0` (+ `onnxruntime==1.32.0`, `protobuf`).

Lockfiles (`requirements-*.lock`) pin all venvs for reproducibility.
