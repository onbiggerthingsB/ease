"""Builds the three test inputs in samples/ — no real participant, staff member or private photo.

    .venv-face/bin/python samples/make_samples.py

  • sample_face.jpg — a face crop of NASA's portrait of astronaut Eileen Collins, the standard
    `astronaut` test image shipped with scikit-image (installed in .venv-face). NASA photograph,
    public domain ("No known copyright restrictions, released into the public domain").
  • pre_speech.wav / post_speech.wav — SYNTHETIC speech-like audio made below (a glottal pulse
    train with jitter, shimmer and breath noise through moving vowel formants, in syllables and
    phrases). No recording of anyone. "post" is a little lower and steadier in pitch than "pre".

The committed files are what every test and every fixture clip in golden/ is built from; running
this again rewrites them, after which golden/fixture*.mp4 and every golden/reference_*.json must
be rebuilt and re-recorded (see golden_check.py). Deterministic for a given numpy / Pillow /
scikit-image build.
"""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SR = 16000

# Face crop of the 512 × 512 astronaut image (left, top, right, bottom), scaled ×2 → 600 × 600.
FACE_BOX = (75, 0, 375, 300)
FACE_SIZE = 600

# (F1, F2, F3, F4) in Hz for five vowels, and the formant bandwidths.
VOWELS = ((730, 1090, 2440, 3400),   # a
          (270, 2290, 3010, 3700),   # i
          (300, 870, 2240, 3400),    # u
          (530, 1840, 2480, 3500),   # e
          (570, 840, 2410, 3400))    # o
BANDWIDTHS = (70, 100, 130, 160)


def make_face(out: Path) -> None:
    from PIL import Image
    from skimage import data

    img = Image.fromarray(data.astronaut()).crop(FACE_BOX)
    img = img.resize((FACE_SIZE, FACE_SIZE), Image.LANCZOS)
    img.save(out, "JPEG", quality=92)            # no EXIF: a plain RGB array has none


def _plan(rng, dur: float):
    """Syllables (start, end, vowel, stress) grouped into phrases with pauses."""
    t, phrase_start, segs, phrases = 0.3, 0.3, [], []
    while t < dur - 0.45:
        length = rng.uniform(0.15, 0.27)
        segs.append((t, t + length, int(rng.integers(len(VOWELS))), rng.uniform(0.65, 1.0)))
        t += length + rng.uniform(0.035, 0.09)
        if rng.random() < 0.2 and t < dur - 1.0:  # phrase break
            phrases.append((phrase_start, t))
            t += rng.uniform(0.25, 0.45)
            phrase_start = t
    phrases.append((phrase_start, t))
    return segs, phrases


def _rosenberg(n: int) -> np.ndarray:
    """One glottal flow pulse over a period of n samples (opening 40 %, closing 16 %)."""
    n1, n2 = max(1, int(0.40 * n)), max(1, int(0.16 * n))
    k = np.arange(n)
    g = np.zeros(n)
    g[:n1] = 0.5 * (1 - np.cos(np.pi * k[:n1] / n1))
    close = k[n1:n1 + n2] - n1
    g[n1:n1 + n2] = np.cos(np.pi * close / (2 * n2))
    return g


def make_speech(out: Path, *, seed: int, dur: float, f0: float, f0_swing: float,
                jitter: float, shimmer: float) -> None:
    rng = np.random.default_rng(seed)
    n = int(round(dur * SR))
    segs, phrases = _plan(rng, dur)

    # Pitch target over time: declination within each phrase + a rise-fall accent per syllable.
    t = np.arange(n) / SR
    pitch = np.full(n, f0)
    for a, b in phrases:
        m = (t >= a) & (t < b)
        pitch[m] = f0 * (1 + 0.08 - 0.16 * (t[m] - a) / max(b - a, 1e-3))
    voiced = np.zeros(n)
    vowel_at = np.zeros(n, dtype=int)
    for a, b, v, stress in segs:
        i0, i1 = int(a * SR), int(b * SR)
        k = np.arange(i1 - i0)
        ramp = int(0.02 * SR)
        env = np.ones(i1 - i0)
        env[:ramp] = 0.5 * (1 - np.cos(np.pi * k[:ramp] / ramp))
        env[-ramp:] = env[:ramp][::-1]
        voiced[i0:i1] = env * stress
        accent = f0_swing * stress * np.sin(np.pi * k / len(k))
        pitch[i0:i1] *= 2 ** (accent / 12)
        vowel_at[i0:i1] = v

    # Glottal source, one period at a time (jitter = period noise, shimmer = amplitude noise).
    flow = np.zeros(n + 2000)
    pos = 0
    while pos < n:
        period = SR / (pitch[pos] * (1 + jitter * rng.standard_normal()))
        p = max(20, int(round(period)))
        if voiced[pos] > 0:
            flow[pos:pos + p] += _rosenberg(p) * voiced[pos] * (1 + shimmer * rng.standard_normal())
        pos += p
    flow = flow[:n]
    source = np.diff(flow, prepend=0.0)                     # lip radiation
    source += 0.04 * np.abs(source).max() * rng.standard_normal(n) * (flow / (flow.max() or 1))

    # Vocal tract: four resonators whose frequencies glide to each syllable's vowel.
    targets = np.array([VOWELS[v] for v in vowel_at], dtype=float)
    smooth = np.ones(int(0.03 * SR)) / int(0.03 * SR)
    for j in range(4):
        targets[:, j] = np.convolve(targets[:, j], smooth, mode="same")
    y = source
    for j, bw in enumerate(BANDWIDTHS):
        r = np.exp(-np.pi * bw / SR)
        c1 = 2 * r * np.cos(2 * np.pi * targets[:, j] / SR)
        c2 = -r * r
        gain = 1 - r
        z = np.zeros(n)
        z1 = z2 = 0.0
        for i in range(n):
            v = gain * y[i] + c1[i] * z1 + c2 * z2
            z[i] = v
            z2, z1 = z1, v
        y = z

    # Consonant-like noise bursts before about half of the syllables, and a quiet noise floor.
    hiss = np.diff(rng.standard_normal(n + 1))
    for a, _b, _v, _s in segs:
        if rng.random() < 0.5:
            i0, i1 = max(0, int((a - 0.05) * SR)), int(a * SR)
            y[i0:i1] += 0.08 * np.abs(y).max() * hiss[i0:i1] * np.hanning(i1 - i0)
    y = y / np.abs(y).max() * 0.7
    y += 10 ** (-60 / 20) * rng.standard_normal(n)
    pcm = np.clip(np.round(y * 32767), -32768, 32767).astype("<i2")
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main() -> None:
    make_face(HERE / "sample_face.jpg")
    make_speech(HERE / "pre_speech.wav", seed=11, dur=5.984, f0=128.0, f0_swing=2.5,
                jitter=0.010, shimmer=0.06)
    make_speech(HERE / "post_speech.wav", seed=12, dur=6.299, f0=118.0, f0_swing=1.5,
                jitter=0.008, shimmer=0.05)
    print("wrote samples/sample_face.jpg, samples/pre_speech.wav, samples/post_speech.wav")


if __name__ == "__main__":
    main()
