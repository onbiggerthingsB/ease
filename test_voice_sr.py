"""Verify the eGeMAPS sample-rate pin (run in .venv-outcomes).

After the fix, voice_features pins openSMILE to 16 kHz and resamples any input, so the
SAME voice content yields ~equal features whether the source file is 16 kHz or 48 kHz
(previously they diverged by tens of percent). Also checks the persisted provenance fields.

Tolerances are about HALF the scoring bands, so a rate effect could never move a marker
across a band on its own: pitch |Δ| < 0.25 st (band ±0.5 st), loudness |Δ| < 0.05 (band
±0.10), and voiced time |Δ| < 0.25 s (the voiced-speech checks block under 2 s, warn
under 5 s). Measured: pitch identical, loudness rel 0.000. A muted (silent) 48 kHz clip
must be flagged no_voiced_speech just like a 16 kHz one.

Run:  .venv-outcomes/bin/python test_voice_sr.py
"""

import os
import sys
import tempfile

import numpy as np
import scipy.signal as ss
import soundfile as sf

import voice_features as V


def _voiceish(fs, dur=4.0):
    """A pseudo-voiced signal: 140 Hz fundamental + harmonics + slight vibrato + low noise."""
    t = np.linspace(0, dur, int(fs * dur), endpoint=False)
    f0 = 140.0 + 3.0 * np.sin(2 * np.pi * 5.0 * t)        # gentle vibrato
    phase = 2 * np.pi * np.cumsum(f0) / fs
    sig = 0.5 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)
    sig += 0.01 * np.random.RandomState(0).randn(len(t))
    return sig.astype("float32")


def main() -> int:
    checks = []
    s48 = _voiceish(48000)
    s16 = ss.resample_poly(s48, 16000, 48000).astype("float32")   # same content at 16 kHz

    with tempfile.TemporaryDirectory() as td:
        p48 = os.path.join(td, "a48.wav")
        p16 = os.path.join(td, "a16.wav")
        sf.write(p48, s48, 48000)
        sf.write(p16, s16, 16000)

        p48_mute = os.path.join(td, "mute48.wav")
        sf.write(p48_mute, np.zeros(48000 * 10, dtype="float32"), 48000)

        smile = V._build_smile()
        r48 = V.analyze_audio(p48, smile)
        r16 = V.analyze_audio(p16, smile)
        r48_mute = V.analyze_audio(p48_mute, smile)

    checks.append(("egemaps pinned to 16 kHz (48k file)", r48.get("egemaps_sr_hz") == 16000))
    checks.append(("source rate recorded as 48000", r48.get("sample_rate_hz") == 48000))
    checks.append(("source rate recorded as 16000", r16.get("sample_rate_hz") == 16000))

    # Rate-independence: same content → close features regardless of source rate, within about
    # half of each scoring band (scoring.CHANNELS / DESCRIPTORS: pitch ±0.5 st, loudness ±0.10).
    f0_48, f0_16 = r48["F0_mean_semitone"], r16["F0_mean_semitone"]
    loud_48, loud_16 = r48["loudness_mean"], r16["loudness_mean"]
    checks.append(("F0 finite at both rates", np.isfinite(f0_48) and np.isfinite(f0_16)))
    checks.append((f"F0 rate-independent (|Δ|<0.25 st, half the ±0.5 st band)  [48k={f0_48:.4f} 16k={f0_16:.4f}]",
                   abs(f0_48 - f0_16) < 0.25))
    dl = abs(loud_48 - loud_16)
    checks.append((f"loudness rate-independent (|Δ|<0.05, half the ±0.10 band)  "
                   f"[48k={loud_48:.4f} 16k={loud_16:.4f} |Δ|={dl:.4f}]", dl < 0.05))
    v48, v16 = r48.get("voiced_s", float("nan")), r16.get("voiced_s", float("nan"))
    checks.append((f"voiced time rate-independent (|Δ|<0.25 s)  [48k={v48:.2f} 16k={v16:.2f} s]",
                   np.isfinite(v48) and np.isfinite(v16) and abs(v48 - v16) < 0.25))
    checks.append(("silent 48 kHz clip → no_voiced_speech, pitch NaN (same guard at any source rate)",
                   r48_mute.get("no_voiced_speech") is True and np.isnan(r48_mute["F0_mean_semitone"])))

    print("── eGeMAPS sample-rate pin ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
