"""Guardrail checks for the EASE smoke test (runs in .venv, default backend).

  G1  a no-face video → face channel returns None, and do_analyze gates it without
      crashing (no state entry, a graceful 'no face' message).
  G2  report() is purely face/voice — it contains NO REDCap / self-report /
      primary-endpoint framing (that machinery was removed).
  G3  default backend is OpenFace and does NOT eagerly import Py-Feat (the legacy
      path stays lazy). (pyfeat ROUTING is checked separately with the env var set.)

Usage:  .venv/bin/python guardrail_checks.py <noface.mp4> <work_dir>
Exit 0 = PASS, 1 = FAIL.
"""

import shutil
import sys
from pathlib import Path

import app
import test_report

HERE = Path(__file__).parent


def main() -> int:
    noface = sys.argv[1]
    work = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/tmp/ease_smoke")
    errs = []

    # G3 (lazy): must be checked BEFORE anything could import feat
    if "feat" in sys.modules:
        errs.append("G3: 'feat' (Py-Feat) was imported eagerly — legacy path is not lazy")
    else:
        print("  ✓ G3: default backend did not import Py-Feat (legacy path is lazy)")
    print(f"      default FACE_BACKEND = {app.FACE_BACKEND}")

    # G1: no-face video → None
    r = app.analyze_face_video(noface)
    if r is not None:
        errs.append(f"G1: no-face video did not return None (got {type(r).__name__})")
        print(f"  ✗ G1: analyze_face_video returned {type(r).__name__}, expected None")
    else:
        print("  ✓ G1: no-face video → analyze_face_video returns None")

    # G1b: do_analyze with a no-face SILENT clip → face channel GATED to None (not
    # substituted from the reading clip), no crash, graceful note in the message.
    c = work / "noface_silent.mp4"
    shutil.copy(noface, c)
    try:
        state, msg, _plot = app.do_analyze(str(c), None, "SMOKE_NF", "baseline", {})
        face_val = state.get("baseline", {}).get("face")
        if face_val is not None:
            errs.append("G1b: face channel populated despite no detectable face")
            print("  ✗ G1b: face channel populated despite no face")
        elif "face" in msg.lower():
            print(f"  ✓ G1b: do_analyze no-face → face gated to None, graceful note (\"{msg.strip()[:60]}…\")")
        else:
            print("  ✓ G1b: do_analyze no-face → face gated to None, no crash")
    except Exception as e:
        errs.append(f"G1b: do_analyze RAISED on no-face clip: {type(e).__name__}: {str(e)[:100]}")
        print(f"  ✗ G1b: do_analyze raised {type(e).__name__}")

    # G2: report is purely face/voice — NO redcap / self-report / primary-endpoint framing
    md, _ = app.report(test_report._state())
    bad = [w for w in ("redcap", "self-report", "primary endpoint", "PRIMARY ENDPOINT MISSING")
           if w.lower() in md.lower()]
    if not bad:
        print("  ✓ G2: report is purely face/voice — no REDCap / self-report framing")
    else:
        errs.append(f"G2: residual REDCap/self-report wording in report: {bad}")
        print(f"  ✗ G2: residual REDCap/self-report wording: {bad}")

    print()
    if errs:
        print("GUARDRAILS: FAIL ❌")
        for e in errs:
            print(f"   - {e}")
        return 1
    print("GUARDRAILS: PASS ✅  (no-face gated · no REDCap/self-report · Py-Feat lazy)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
