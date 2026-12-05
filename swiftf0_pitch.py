"""Second pitch tracker for the voice channel: SwiftF0 (added 2026-12; exploratory, never scored).

openSMILE's pitch (F0 in semitones) is the voice marker that holds up best, but nothing checks it
against an octave error. SwiftF0 (Nieradzik 2025, MIT licence; a small ONNX model run by
onnxruntime, which led a 19-tracker benchmark on degraded audio) tracks pitch on the SAME 16 kHz mono
signal openSMILE analyses, so voice_features can store its median pitch next to openSMILE's and the
gap between the two. It is a second opinion only: no verdict, band, headline or vote reads it.

voice_features.analyze_audio runs this file as its OWN subprocess, AFTER every openSMILE value is
computed:

    python swiftf0_pitch.py --audio WAV --out JSON

so a missing package, an exception, a native crash or a hang here can never cost or change an
openSMILE value: voice_features then leaves the SwiftF0 keys empty with a short swiftf0_error. The
result goes to --out (not stdout), as the other bridges do: {KEYS...} or {"error": short reason}.

Per clip (summarize):
    voiced frames   SwiftF0's own voicing decision: confidence >= VOICED_CONFIDENCE (0.5, the value
                    its confidence is calibrated to), with a finite pitch
    semitones       12 * log2(f / 27.5): the reference of eGeMAPS' F0semitoneFrom27.5Hz, so the
                    numbers sit on openSMILE's scale
    swiftf0_median_semitone, swiftf0_mean_semitone   over the voiced frames
    swiftf0_p20_p80_range_st                         80th minus 20th percentile (numpy, linear)
    swiftf0_voiced_s                                  voiced frames x 16 ms (one SwiftF0 frame)
With no voiced frame (silence, a muted microphone) the pitch values are None and the voiced time 0.

Signal (read_signal): channel 0 of the file, as openSMILE reads it (Smile(channels=0)), resampled
to 16 kHz with openSMILE's own resampler (audresample) only when the file is at another rate. The
app always passes its extracted 16 kHz mono WAV, so there nothing is resampled.

Determinism: ONE ONNX Runtime thread (THREADS). The model's output bits change with the thread count
at higher counts, so the default (one per core) would tie the values to the laptop's core count.
ONNX Runtime still chooses CPU kernels by processor, so another processor can differ in the last
digits; golden_check and ease_manager.gate give these keys their own small absolute band across
machines (ABS_SWIFTF0 / SWIFTF0_ABS_TOL).

Needs numpy, soundfile and swift-f0 (+ onnxruntime) from .venv-outcomes; audresample (also there,
an openSMILE dependency) only for a file that is not at 16 kHz.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TARGET_SR = 16000           # SwiftF0's rate, and the rate voice_features pins openSMILE to
SEMITONE_REF_HZ = 27.5      # eGeMAPS F0semitoneFrom27.5Hz
VOICED_CONFIDENCE = 0.5     # SwiftF0's voicing threshold: "a frame is voiced when its confidence is at least 0.5"
THREADS = 1                 # one ONNX Runtime thread: the result does not depend on the core count
KEYS = ("swiftf0_median_semitone", "swiftf0_mean_semitone", "swiftf0_p20_p80_range_st", "swiftf0_voiced_s")


def semitones(hz):
    """Hz → semitones re 27.5 Hz, exactly as eGeMAPS' F0semitoneFrom27.5Hz: 12 * log2(f / 27.5)."""
    import numpy as np
    return 12.0 * np.log2(np.asarray(hz, dtype=np.float64) / SEMITONE_REF_HZ)


def summarize(pitch_hz, confidence, frame_s: float) -> dict:
    """The per-clip SwiftF0 values (KEYS) from its per-frame pitch (Hz) and confidence: plain floats,
    or None for the pitch values when no frame is voiced (the voiced time is then 0.0)."""
    import numpy as np
    pitch = np.asarray(pitch_hz, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64)
    voiced = (conf >= VOICED_CONFIDENCE) & np.isfinite(pitch) & (pitch > 0)
    n = int(voiced.sum())
    out = dict.fromkeys(KEYS)
    out["swiftf0_voiced_s"] = round(n * float(frame_s), 6)   # a whole number of 16 ms frames
    if n:
        st = semitones(pitch[voiced])
        p20, p80 = np.percentile(st, [20, 80])
        out["swiftf0_median_semitone"] = float(np.median(st))
        out["swiftf0_mean_semitone"] = float(np.mean(st))
        out["swiftf0_p20_p80_range_st"] = float(p80 - p20)
    return out


def read_signal(path):
    """Channel 0 of the file at 16 kHz as float32: the signal openSMILE analyses (see the module
    docstring); resampled with audresample only when the file is at another rate."""
    import soundfile as sf
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    signal = audio[:, 0]
    if sr != TARGET_SR:
        import audresample
        signal = audresample.resample(signal, sr, TARGET_SR)[0]
    return signal


def measure(path) -> dict:
    """SwiftF0 on one audio file → summarize()'s values. Raises on any failure (main catches it)."""
    from swift_f0 import FRAME_PERIOD, SwiftF0
    result = SwiftF0(threads=THREADS).detect(read_signal(path), TARGET_SR)
    return summarize(result.pitch_hz, result.confidence, FRAME_PERIOD)


def reason(e: BaseException) -> str:
    """A short reason for a failed run, with no path: "<module> not installed" for a missing module,
    else the exception's type (its message can hold the clip's path)."""
    if isinstance(e, ModuleNotFoundError) and e.name:
        return f"{e.name} not installed"
    if isinstance(e, ImportError) and e.name:
        return f"ImportError ({e.name})"
    return type(e).__name__


def main() -> int:
    ap = argparse.ArgumentParser(description="SwiftF0 second pitch tracker → JSON (run by voice_features).")
    ap.add_argument("--audio", required=True, help="speech wav (the clip openSMILE analysed)")
    ap.add_argument("--out", required=True, help="path to write the JSON result")
    args = ap.parse_args()
    try:
        result = measure(args.audio)
    except Exception as e:  # noqa: BLE001 — surfaced as a short reason, never a crash
        result = {"error": reason(e)}
    Path(args.out).write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
