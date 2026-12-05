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
import os
import sys
from pathlib import Path

# Anchor CWD to this file's folder so any relative path (model/config) resolves regardless of
# where the app launched the bridge from — mirrors face_bridge.py. Safe: affects only this
# subprocess. (Voice currently uses no relative paths, but this prevents a future surprise.)
os.chdir(Path(__file__).resolve().parent)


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
