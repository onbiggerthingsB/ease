"""End-to-end test for outcomes_bridge.py (the cross-venv JSON bridge).

Runs in `.venv-outcomes`. Exercises the VOICE branch through the real subprocess +
JSON-file contract the webapp uses:

  • AUDIO / voice — synthesizes a voiced harmonic wav, runs the bridge, asserts the
    eGeMAPS stress features come back populated.

  • FULL VECTOR — the same payload carries all 88 functionals (`egemaps`) as numbers,
    plus egemaps_feature_set and F0 median/p20/p80, parsed exactly the way
    app.run_outcomes parses it; a normal clip's payload is strict JSON. A too-short clip
    (openSMILE fills NaN) must still yield a parseable payload with NaN restored.

  • rPPG — fully removed; asserts no 'rppg' key appears in bridge output.

Run:  .venv-outcomes/bin/python test_outcomes_bridge.py
"""

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).parent
BRIDGE = HERE / "outcomes_bridge.py"

F0_CONVENIENCE = {
    "F0_median_semitone": "F0semitoneFrom27.5Hz_sma3nz_percentile50.0",
    "F0_p20_semitone": "F0semitoneFrom27.5Hz_sma3nz_percentile20.0",
    "F0_p80_semitone": "F0semitoneFrom27.5Hz_sma3nz_percentile80.0",
}


def _reject_constant(tok):
    raise ValueError(f"non-standard JSON token {tok}")


def synth_voice(f0=120.0, fs=16000, dur=4.0, seed=2):
    rng = np.random.default_rng(seed)
    n = int(fs * dur)
    t = np.arange(n) / fs
    f_inst = f0 * (1.0 + 0.012 * rng.standard_normal(n))
    phase = 2 * np.pi * np.cumsum(f_inst) / fs
    sig = sum(a * np.sin(h * phase) for h, a in [(1, 1.0), (2, 0.5), (3, 0.33), (4, 0.25), (5, 0.2)])
    am = 1.0 + 0.04 * np.sin(2 * np.pi * 6.0 * t) + 0.02 * rng.standard_normal(n)
    sig = sig * am + 0.006 * rng.standard_normal(n)
    sig = (sig / (np.max(np.abs(sig)) * 1.05)).astype(np.float32)
    return sig, fs


def run_bridge_text(audio=None) -> str:
    """Run the bridge subprocess; return the raw JSON text it wrote."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "result.json"
        cmd = [sys.executable, str(BRIDGE), "--out", str(out)]
        if audio:
            cmd += ["--audio", str(audio)]
        subprocess.run(cmd, check=True, capture_output=True)
        return out.read_text(encoding="utf-8")


def run_bridge(audio=None) -> dict:
    # Same parse as app.run_outcomes: json.loads(out_json.read_text(encoding="utf-8")).
    return json.loads(run_bridge_text(audio))


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        audio = td / "voice.wav"
        sig, fs = synth_voice()
        sf.write(audio, sig, fs)

        print("── bridge end-to-end test (voice-acoustics only) ──")
        raw = run_bridge_text(audio=audio)
        result = json.loads(raw)

        # ----- rPPG must be fully gone (no key at all) -----
        if "rppg" not in result:
            print("  ✓ rPPG fully removed — no 'rppg' key in bridge output")
        else:
            print(f"  ✗ FAIL bridge still emits 'rppg': {result.get('rppg')}")
            ok = False

        # ----- voice branch -----
        voice = result.get("voice") or {}
        if "error" in voice:
            print(f"  ✗ FAIL voice branch errored: {voice['error']}")
            ok = False
        else:
            checks = {
                "F0_mean_semitone": voice.get("F0_mean_semitone", 0) > 10,
                "jitter": voice.get("jitter", 0) > 0,
                "shimmer_dB": voice.get("shimmer_dB", 0) > 0,
                "HNR_dB": np.isfinite(voice.get("HNR_dB", float("nan"))) and voice.get("HNR_dB", 0) > 0,
            }
            print(f"  voice  F0={voice.get('F0_mean_semitone'):.2f}st  jitter={voice.get('jitter'):.4f}  "
                  f"shimmer={voice.get('shimmer_dB'):.3f}  HNR={voice.get('HNR_dB'):.2f}dB")
            if all(checks.values()):
                print("  ✓ voice eGeMAPS stress features populated via bridge")
            else:
                print(f"  ✗ FAIL voice checks: {checks}")
                ok = False

            # ----- full 88-functional vector (additive) -----
            eg = voice.get("egemaps")
            eg = eg if isinstance(eg, dict) else {}
            try:
                json.loads(raw, parse_constant=_reject_constant)
                strict = True
            except ValueError:
                strict = False
            full_checks = {
                "egemaps has 88 numeric functionals": len(eg) == 88 and all(
                    isinstance(v, float) and np.isfinite(v) for v in eg.values()),
                "egemaps_feature_set": voice.get("egemaps_feature_set") == "eGeMAPSv02 Functionals",
                "F0 median/p20/p80 = egemaps entries": all(
                    col in eg and voice.get(k) == eg[col] for k, col in F0_CONVENIENCE.items()),
                "stress subset = egemaps entries": all(
                    col in eg and voice.get(k) == eg[col] for k, col in [
                        ("F0_mean_semitone", "F0semitoneFrom27.5Hz_sma3nz_amean"),
                        ("HNR_dB", "HNRdBACF_sma3nz_amean")]),
                "strict JSON (no NaN/Infinity tokens) for a voiced clip": strict,
            }
            print(f"  voice  egemaps={len(eg)} functionals  F0 p20/median/p80="
                  f"{voice.get('F0_p20_semitone')}/{voice.get('F0_median_semitone')}/{voice.get('F0_p80_semitone')}")
            for name, passed in full_checks.items():
                print(f"  {'✓' if passed else '✗ FAIL'} {name}")
                ok = ok and passed

        # ----- too-short clip: openSMILE fills NaN; the payload must still parse -----
        short = td / "too_short.wav"
        sf.write(short, np.zeros(fs // 20, dtype=np.float32), fs)   # 50 ms
        try:
            vshort = run_bridge(audio=short).get("voice") or {}
        except (subprocess.CalledProcessError, ValueError) as e:
            vshort = {"error": f"{type(e).__name__}: {e}"}
        eg_short = vshort.get("egemaps") if isinstance(vshort.get("egemaps"), dict) else {}
        is_nan = lambda v: isinstance(v, float) and math.isnan(v)  # noqa: E731
        nan_ok = ("error" not in vshort and len(eg_short) == 88
                  and all(is_nan(v) for v in eg_short.values())
                  and all(is_nan(vshort.get(k)) for k in F0_CONVENIENCE))
        if nan_ok:
            print("  ✓ too-short clip: bridge JSON parses, 88 NaN restored as float('nan')")
        else:
            print(f"  ✗ FAIL too-short clip NaN round trip: {str(vshort)[:160]}")
            ok = False

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
