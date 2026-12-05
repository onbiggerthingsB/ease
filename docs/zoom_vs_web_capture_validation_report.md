# EASE — Local (Web) vs Zoom Capture Validation

**Date:** 2026-06-17 · Data: `compare_runs.csv`

## Verdict: record locally (Web), not Zoom — for both channels.
Local capture preserves the signal OpenFace and eGeMAPS are built to read; Zoom degrades the video and reshapes the acoustic features. Keep Zoom for supervision only (camera off), as the protocol specifies.

## Method
The same task was recorded twice — once locally in the study app, once by Zoom (camera on) — and both were run through the identical EASE channels (OpenFace face AUs; eGeMAPS/openSMILE voice). The voice clip used an **identical read-aloud script** on both takes, so only the capture path differed. Audio was extracted to lossless 16 kHz for both.

## 1. Silent clip → face / video
Same resolution (1080p) and face detected in both, but Zoom compressed the video to **~277–364 kbps** (the visible blur); local is not re-compressed. The face was at neutral rest, so AU values were near-zero and their %Δ is noise — this channel's case therefore rests on **compression degrading OpenFace's input**, not a measured AU difference. **Better: Web (moderate evidence).**

## 2. Image-description clip → voice (strong evidence)
Identical script, clean speech. Zoom substantially altered the eGeMAPS features:

| Feature | Local | Zoom | %Δ |
|---|---|---|---|
| HNR | +1.29 dB | +2.81 dB | **+119%** |
| F0 variability | 0.151 | 0.463 | **+206%** |
| Jitter | 0.019 | 0.024 | +25% |
| Vocal arousal index | −0.55 | −0.27 | +50% |
| F0 mean | ≈86 Hz | ≈112 Hz | +24% |
| Loudness / shimmer | — | — | ≈ stable |

These are the fingerprints of Zoom's noise-suppression + auto-gain + codec. eGeMAPS cannot tell real voice from Zoom's processing — through Zoom it partly measures the codec. F0 is physiologically plausible, confirming the pipeline reads real speech. **Better: Web.**

## Why Web is better for the trial
It is the faithful signal (DSP off, lossless audio, uncompressed-passthrough video) the tools were designed to read. Zoom's "cleaner" numbers are altered, not better. And Zoom's adaptive processing can distort pre vs post differently, adding error to the within-subject change the trial is built to detect.

## Caveats
One pair per channel (rows 1–5 are the same run saved 5×; row 6 is the clean voice run), so take-to-take variation is not yet separated from the capture effect — run **3 local + 3 Zoom** with the fixed script for citable magnitudes. Face AUs were inconclusive (neutral face); local video bitrate is not captured (the webm container omits the metadata ffprobe needs).

## Recommendation
Capture face and voice locally on the device via the study app; use Zoom for supervision only, camera off.
