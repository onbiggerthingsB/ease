# EASE — References & Methods

Authoritative citation record and methods text for the EASE within-subject pre/post trial.
The implemented system (`app.py` + bridges) is built to this methods description; see the
fidelity mapping at the bottom.

## Self-report instruments — primary outcome measure
- **PSS-10** — Cohen, S., Kamarck, T., & Mermelstein, R. (1983). A global measure of perceived stress. *Journal of Health and Social Behavior, 24*(4), 385–396.
  10-item self-report of perceived stress; a primary measure of whether the intervention reduced stress.
- **PANAS** — Watson, D., Clark, L. A., & Tellegen, A. (1988). Development and validation of brief measures of positive and negative affect: The PANAS scales. *Journal of Personality and Social Psychology, 54*(6), 1063–1070.
  Positive/negative mood; tracks emotional-state change before vs. after the intervention.
- **DASS-21** — Lovibond, S. H., & Lovibond, P. F. (1995). *Manual for the Depression Anxiety Stress Scales* (2nd ed.). Psychology Foundation of Australia.
  21-item depression/anxiety/stress symptoms; standardized self-report of emotional state.

## Stimulus set — images participants view and describe
- **OASIS** — Kurdi, B., Lozano, S., & Banaji, M. R. (2017). Introducing the Open Affective Standardized Image Set (OASIS). *Behavior Research Methods, 49*(2), 457–470. https://doi.org/10.3758/s13428-016-0715-3
  Validated, pre-rated emotional photographs; 6 used (2 positive, 2 negative, 2 neutral), selected by published valence/arousal ratings, described aloud.

## Task-design basis — the published study whose method is adapted
- **Abbas et al. (2021)** — Abbas, A., Sauder, C., Yadav, V., Koesmahargyo, V., Aghjayan, A., Marecki, S., Evans, M., & Galatzer-Levy, I. R. (2021). Remote digital measurement of facial and vocal markers of major depressive disorder severity and treatment response: A pilot study. *Frontiers in Digital Health, 3*, 610006. https://doi.org/10.3389/fdgth.2021.610006
  Image-description task structure (describe emotional images while face + voice recorded) is adapted from this study — task design only, not its proprietary analysis software.

## Facial analysis software — measures facial expression from video
- **OpenFace 3.0** — Hu, J., Mathur, L., Liang, P. P., & Morency, L.-P. (2025). OpenFace 3.0: A lightweight multitask system for comprehensive facial behavior analysis. arXiv:2506.02891.
  Analyzes the video to measure which facial muscles are active (smile, brow-tension).
- **AU relation graph model** — Luo, C., Song, S., Xie, W., Shen, L., & Gunes, H. (2022). Learning multi-dimensional edge feature-based AU relation graph for facial action unit recognition. *IJCAI-22*, 1239–1246.
  The action-unit detection model OpenFace 3.0 uses.
- **DISFA** — Mavadati, S. M., Mahoor, M. H., Bartlett, K., Trinh, P., & Cohn, J. F. (2013). DISFA: A spontaneous facial action intensity database. *IEEE Transactions on Affective Computing, 4*(2), 151–160.
  Labeled dataset that defines the set of facial muscles measured.

## Voice / acoustic software — measures how the voice sounds
- **eGeMAPS / openSMILE** — Eyben, F., Scherer, K. R., Schuller, B. W., Sundberg, J., André, E., Busso, C., Devillers, L. Y., Epps, J., Laukka, P., Narayanan, S. S., & Truong, K. P. (2016). The Geneva Minimalistic Acoustic Parameter Set (GeMAPS) for voice research and affective computing. *IEEE Transactions on Affective Computing, 7*(2), 190–202.
  Standardized voice measurements (run via openSMILE) used to detect vocal stress/arousal change.

---

## Methods (as written)

Participants will complete a short assessment immediately before and immediately after the intervention, so that each participant serves as their own comparison. The main outcome is how participants rate their own emotional state, measured with three standard questionnaires given through REDCap: the Perceived Stress Scale (PSS-10; Cohen et al., 1983), the Positive and Negative Affect Schedule (PANAS; Watson et al., 1988), and the Depression, Anxiety and Stress Scales (DASS-21; Lovibond & Lovibond, 1995). Alongside these questionnaires, participants complete a short recording task based on the approach used by Abbas et al. (2021). Each session begins with a 20-second quiet period, during which the participant sits still and silent while looking at the screen. The participant then views six standardized images from the Open Affective Standardized Image Set (OASIS; Kurdi et al., 2017): two positive, two negative, and two neutral, chosen using the set's published ratings, and describes each one aloud for about ten seconds. A trained research assistant supervises the session live over Zoom, sharing their screen to show the images and guide the participant. To keep the recording clear, the face and voice are not captured through Zoom; instead, they are recorded on the participant's own device by the study application, which walks the participant through each step. The participant joins Zoom with their own camera off, so the device camera is free for the study application to record. Zoom is used only for supervision and to show the images; it is not recorded, and nothing from the Zoom call is saved or analyzed. Two objective measures are taken from the local recording. Facial expression is measured with OpenFace 3.0 (Hu et al., 2025), which tracks smile- and tension-related facial muscles during the quiet period, when the participant is not talking. Voice is measured with eGeMAPS (Eyben et al., 2016), run through openSMILE on the image-description part, capturing features such as pitch and loudness that reflect arousal. All face and voice data are processed on the participant's device, and only de-identified results are sent to the study database; the raw recordings are deleted after analysis. The same measures are collected before and after the intervention, and the analysis focuses on the change within each participant. The questionnaires are the primary outcome; the face and voice measures are secondary and exploratory.

---

## Methods → implementation fidelity

| Methods statement | Where in the system |
|---|---|
| Within-subject, immediately before & after | Baseline + Post capture columns; pre→post Δ report; `join_outcomes` keys on participant×timepoint |
| Primary outcome: PSS-10 / PANAS / DASS-21 via REDCap | Self-report = primary endpoint; report leads with it (status + REDCap pointer); 🛑 gating banner if not marked done; scored offline (`selfreport_scores.py`) |
| Task adapted from Abbas et al. (2021) | Image-description recording task (task design only; our own OpenFace + eGeMAPS analysis) |
| 20-second quiet period, still & silent, looking at screen | SILENT-REST step (step 1), `SILENT_REST_SECONDS = 20`, on-screen countdown, "eyes open, no talking" prompt |
| Six OASIS images (2 pos / 2 neg / 2 neu) by published ratings, ~10 s each aloud | OASIS stepper, 6 images interleaved (`1_P 2_N 3_U 4_P 5_N 6_U`), self/RA-paced ~10 s; ratings in `docs/oasis_selection.csv` |
| RA supervises over Zoom (screen-share images); Zoom not recorded/analyzed; participant Zoom camera off | Operational only — the app contains **no Zoom code**; local device camera free for capture |
| Face & voice recorded locally by the study app, not through Zoom | Local Gradio capture (`gr.Video` webcam); full-quality, on-device |
| Face = OpenFace 3.0, smile/tension muscles, during the quiet (non-talking) period | Face channel ← **silent** clip; OpenFace 3.0 AUs → `duchenne` / `tension_au` / `face_score` |
| Voice = eGeMAPS via openSMILE on the image-description part; pitch/loudness | Voice channel ← **image-description** clip; eGeMAPS named features (F0, loudness, HNR, shimmer) |
| On-device processing; only de-identified results stored; raw recordings deleted | Local subprocess bridges; de-identified JSON to `runs/`; raw clips deleted after analysis |
| Questionnaires primary; face/voice secondary & exploratory | Report evidence hierarchy: primary self-report leads, objective convergence is secondary/exploratory with standing caveats |
