"""Before/after gate checks for the EASE manager (install/update by email, Task 3).

The manager side (ease_manager/gate.py) is standard library only (checked here), so this runs on
any Python 3.11; the one REAL measurement shells out to the main venv (.venv) as an install would.

  • gate.compare: identical → ok; one existing value +1e-6 → CHANGED (not ok); the same key listed
    in the release's declared changes → ok and recorded as declared_changed; a removed key →
    missing (not ok, even if declared); an extra key → new (still ok); NaN == NaN. A declared key
    also covers that value on the brow clip (fixture_brow:<key>), and only that value.
  • gate.combine: the brow clip's values under "fixture_brow:"; without them it is the fixture's
    values unchanged (so is their fingerprint: an older package's fingerprint does not move); a
    move on the brow clip alone → compare not ok and a different fingerprint.
  • gate.compare_brow_reference (golden_check's varied band 2e-3 / 5 %, logged only by the
    manager): 4 % off → ok, 6 % off → not ok, absolute floor 2e-3.
  • gate.compare_reference (golden_check's cross-machine band 1e-4 / 1 %): 0.5 % off → ok,
    2 % off → not ok; accepts the whole reference_fixture.json or just its "values"; gate.drift
    gives reference / measured / difference per value outside the band (NaN / inf as strings).
  • Float boundary: 0.0032 vs 0.0031 differ by 1.0000000000000026e-4 in binary floats, i.e. one
    last digit at 4 decimals sits exactly on the 1e-4 band → inside it (gate._same and
    golden_check._same, the latter run in the main venv); 0.0032 vs 0.0030 → still outside.
    inf matches only the same inf, never a number.
  • the second pitch tracker's values (voice.swiftf0_*, SwiftF0 on ONNX Runtime, 2026-12): across
    machines (compare_reference, compare_brow_reference, golden_check's cross-machine check) they get
    an absolute floor of 0.05 on top of the band (ONNX Runtime picks CPU kernels by processor), the
    same constant in gate.py and golden_check.py; every other key keeps its band exactly; on the same
    laptop (compare, the update gate) and on the same machine in golden_check they stay strict; a
    swiftf0 key missing at first install is missing like any other value.
  • gate.fingerprint: 8 upper-case hex chars, key-order independent, moves when a value changes
    in the 6th significant digit, pinned to sha256("k=<.6g>\\n…") with NaN as "nan".
  • gate.measure (scripted runner, path with spaces + non-ASCII): runs exactly
    [python, "golden_check.py", "--measure", fixture, "--json", <tmp>] in the version folder with the
    given env; returns the floats; cleans its temp JSON; non-zero exit / no output / timeout →
    GateError with a plain message (stderr goes to the log, not the message).
  • gate.write_report: data/install_reports/<version>.json + identical current.json with exactly
    version/kind/fingerprint/gate/platform/python/ffmpeg — no user names, no paths — plus
    reference_drift only when Kerun accepted one, and brow_baseline (sorted, NaN as a string) only
    when the brow clip was measured.
  • golden/fixture.mp4 (< 2 MB) and golden/reference_fixture.json (same shape as
    reference_synthetic.json, every legacy key present, within the cross-machine band of it).
  • golden/fixture_brow.mp4: its base64 copy (as make_release writes it) < 3 MB, far inside the
    package's 5 MB per-file limit; standard High-profile H.264 with fixture.mp4's pixel format
    (ffprobe; not the lossless High 4:4:4 profile);
    golden/reference_fixture_brow.json has the same shape and keys as reference_fixture.json, and
    tension_au, AU01 and AU04 (mean, median, p90, sd) are clearly non-zero (>= 1e-3) on it, where
    reference_fixture.json has them all exactly 0.
  • REAL: .venv/bin/python golden_check.py --measure golden/fixture.mp4 --json <tmp> reproduces
    reference_fixture.json exactly on this machine and leaves the clip byte-identical; the same for
    golden/fixture_brow.mp4 and reference_fixture_brow.json, with tension_au / AU01 / AU04 clearly
    non-zero in the measured values; a missing clip → exit 1 and no JSON; --measure without
    --json → usage error (exit 2). "Exactly" holds at the thread count the references were made
    with: the default (one per core, on Kerun's Mac). The face engine's CPU arithmetic moves some
    values at about 1e-6 relative with the thread count, so the measurement runs with the thread
    variables (OMP_NUM_THREADS, MKL_NUM_THREADS, ...) removed, and on a machine with another core
    count a few values can differ in the 6th digit — that is not a measurement change.

Run:  .venv-outcomes/bin/python test_manager_gate.py     (exit 0 = PASS, 1 = FAIL)
"""

import ast
import base64
import dataclasses
import hashlib
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

# thread-count variables of the numeric libraries under the face engine (see the REAL section)
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "NUMEXPR_NUM_THREADS")

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden"
FIXTURE = GOLDEN / "fixture.mp4"
REF_FIXTURE = GOLDEN / "reference_fixture.json"
FIXTURE_BROW = GOLDEN / "fixture_brow.mp4"
REF_FIXTURE_BROW = GOLDEN / "reference_fixture_brow.json"
BROW_KEYS = [f"face.{k}{s}" for k in ("tension_au", "AU01", "AU04") for s in ("", "_median", "_p90", "_sd")]
BROW_NONZERO = 1e-3        # "clearly non-zero": 10x golden_check's cross-machine absolute band
REF_SYNTHETIC = GOLDEN / "reference_synthetic.json"
MAIN_PY = HERE / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REPORT_KEYS = {"version", "kind", "fingerprint", "gate", "platform", "python", "ffmpeg"}
CROSS_ABS, CROSS_REL = 1e-4, 0.01  # golden_check's ABS_CROSS / REL_CROSS — must not move
# golden_check._same on the 4-decimal float boundary, in the main venv (golden_check imports app)
GOLDEN_SAME_PROBE = (
    "import golden_check as g\n"
    "a = (g._same(0.0032, 0.0031, 1e-4), g._same(0.0031, 0.0032, 1e-4), g._same(0.0032, 0.0030, 1e-4),\n"
    "      g._same(float('inf'), float('inf'), 0.0), g._same(float('inf'), 1.0, 1e-4),\n"
    "      g._same(float('nan'), float('nan'), 0.0), (g.ABS_CROSS, g.REL_CROSS) == (1e-4, 0.01),\n"
    "      (g.ABS_FLOOR, g.REL_SAME) == (1e-9, 1e-7), (g.ABS_CROSS_VARIED, g.REL_CROSS_VARIED) == (2e-3, 0.05))\n"
    # the SwiftF0 floor: same constant as the gate; cross-machine only; every other key's band unchanged
    "x, c, cv = (1e-4, 0.01), 'voice.swiftf0_opensmile_median_gap_st', (2e-3, 0.05)\n"
    "print(*a, (g.ABS_SWIFTF0, g.SWIFTF0_KEY_PREFIX) == (0.05, 'voice.swiftf0_'),\n"
    "      g._tolerance(c, 0.02, 0.0, False, x) == 0.05, g._tolerance(c, 30.0, 0.0, False, x) == 0.3,\n"
    "      g._tolerance(c, 0.02, 0.0, False, cv) == 0.05,\n"
    "      g._tolerance(c, 0.0, 0.0, True, x) == 1e-9, g._tolerance(c, 30.0, 1e-6, True, x) == 3e-6,\n"
    "      g._tolerance('voice.F0_median_semitone', 0.005, 0.0, False, x) == 1e-4,\n"
    "      g._tolerance('voice.F0_median_semitone', 30.0, 0.0, False, x) == 0.3,\n"
    "      g._tolerance('face.AU04', 0.01, 0.0, False, cv) == 2e-3,\n"
    "      g._tolerance('face.AU04', 0.01, 1e-12, True, x) == 1e-9)\n"
)
BROW_ABS, BROW_REL = 2e-3, 0.05    # golden_check's ABS_CROSS_VARIED / REL_CROSS_VARIED (checked above)

checks: list[tuple[str, bool]] = []


def check(name: str, ok) -> None:
    checks.append((name, bool(ok)))


def section(title: str, fn) -> None:
    """Run one group of checks; an unexpected exception is a failed check, not a crash."""
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        tb = traceback.format_exc().strip().splitlines()
        check(f"{title}: raised {type(e).__name__}: {e} ({tb[-3].strip() if len(tb) > 2 else ''})", False)


def _legacy() -> dict:
    return json.loads(REF_SYNTHETIC.read_text(encoding="utf-8"))["values"]


class _ScriptedRunner:
    """Stand-in for ease_manager.runner.RecordingRunner (Task 2): the same
    run(args, *, env, cwd, timeout) signature. Records each call and, like
    `golden_check.py --measure`, writes {"values", "provenance"} to the --json path."""

    def __init__(self, values=None, returncode=0, stderr="", write=True, raise_exc=None):
        self.values, self.returncode, self.stderr = values or {}, returncode, stderr
        self.write, self.raise_exc, self.calls, self.json_paths = write, raise_exc, [], []

    def run(self, args, *, env=None, cwd=None, timeout=None):
        self.calls.append({"args": list(args), "env": env, "cwd": cwd, "timeout": timeout})
        if self.raise_exc is not None:
            raise self.raise_exc
        if "--json" in args:
            out = Path(args[args.index("--json") + 1])
            self.json_paths.append(out)
            if self.write and self.returncode == 0:
                out.write_text(json.dumps({"values": self.values,
                                           "provenance": {"platform": "Test-x"}}), encoding="utf-8")
        return subprocess.CompletedProcess(list(args), self.returncode, stdout="", stderr=self.stderr)


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record):
        self.messages.append(record.getMessage())


LOG = _ListHandler()  # captures the manager's log (the gate's failure detail) for the whole run


def gate_unit_checks(G) -> None:
    base = _legacy()
    nan = float("nan")

    def _stdlib_only():
        tree = ast.parse((HERE / "ease_manager" / "gate.py").read_text(encoding="utf-8"))
        absolute = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                absolute |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                absolute.add(node.module.split(".")[0])
        absolute.discard("__future__")
        check(f"gate.py imports only the Python 3.11 standard library ({', '.join(sorted(absolute))})",
              absolute and absolute <= set(sys.stdlib_module_names))
    section("stdlib only", _stdlib_only)

    # ── compare (update gate: same laptop, old vs new version) ──
    def _compare():
        r = G.compare(base, dict(base), set())
        check("compare: identical → ok, nothing changed/missing/new",
              r.ok and r.changed == [] and r.missing == [] and r.new == [] and r.declared_changed == [])
        check("compare: GateResult fields are exactly ok/changed/missing/new/declared_changed",
              [f.name for f in dataclasses.fields(r)] == ["ok", "changed", "missing", "new", "declared_changed"])
        noise = dict(base, **{"face.AU06": base["face.AU06"] + 1e-12})
        check("compare: float noise (1e-12) on an existing value → still ok", G.compare(base, noise, set()).ok)
        bumped = dict(base, **{"face.AU06": base["face.AU06"] + 1e-6})
        r = G.compare(base, bumped, set())
        check("compare: one existing value +1e-6 → not ok, changed == [face.AU06]",
              (not r.ok) and r.changed == ["face.AU06"] and r.declared_changed == [])
        r = G.compare(base, bumped, {"face.AU06"})
        check("compare: same change declared in the manifest → ok, declared_changed == [face.AU06]",
              r.ok and r.changed == [] and r.declared_changed == ["face.AU06"])
        r = G.compare(base, bumped, {"voice.jitter"})
        check("compare: a declaration for a DIFFERENT key does not excuse the change",
              (not r.ok) and r.changed == ["face.AU06"])
        gone = {k: v for k, v in base.items() if k != "voice.jitter"}
        r = G.compare(base, gone, set())
        check("compare: key absent in new → missing == [voice.jitter], not ok",
              (not r.ok) and r.missing == ["voice.jitter"] and r.changed == [])
        check("compare: a missing key is not ok even when declared",
              not G.compare(base, gone, {"voice.jitter"}).ok)
        extra = dict(base, **{"voice.egemaps.newThing_amean": 1.25})
        r = G.compare(base, extra, set())
        check("compare: extra key in new → new == [it], still ok",
              r.ok and r.new == ["voice.egemaps.newThing_amean"] and r.changed == [])
        r = G.compare({"a": nan, "b": 1.0}, {"a": nan, "b": 1.0}, set())
        check("compare: NaN vs NaN → ok", r.ok and r.changed == [])
        r = G.compare({"a": nan}, {"a": 0.5}, set())
        check("compare: NaN vs a number → changed", (not r.ok) and r.changed == ["a"])
        r = G.compare({"a": 0.5}, {"a": nan}, set())
        check("compare: a number vs NaN → changed", (not r.ok) and r.changed == ["a"])
        inf = float("inf")
        check("compare: inf vs inf → ok", G.compare({"a": inf}, {"a": inf}, set()).ok)
        check("compare: inf vs a number, a number vs inf, inf vs -inf → changed",
              not G.compare({"a": inf}, {"a": 0.5}, set()).ok and not G.compare({"a": 0.5}, {"a": inf}, set()).ok
              and not G.compare({"a": inf}, {"a": -inf}, set()).ok
              and not G.compare({"a": inf}, {"a": 0.5}, set(), abs_tol=CROSS_ABS, rel_tol=CROSS_REL).ok)
        r = G.compare({"z": 1.0, "a": 2.0, "m": 3.0}, {"z": 9.0, "a": 9.0, "m": 9.0}, set())
        check("compare: changed keys are sorted", r.changed == ["a", "m", "z"])
    section("compare", _compare)

    # ── compare_reference (first install: laptop vs the Mac reference) ──
    def _compare_reference():
        ref_doc = {"provenance": {"platform": "Darwin-arm64"}, "values": base, "jitter": {}}
        off_05 = {k: v * 1.005 for k, v in base.items()}
        off_2 = {k: v * 1.02 for k, v in base.items()}
        r = G.compare_reference(off_05, ref_doc)
        check("compare_reference: every value 0.5 % off → ok (cross-machine band)", r.ok and r.changed == [])
        r = G.compare_reference(off_2, ref_doc)
        check("compare_reference: every value 2 % off → not ok", (not r.ok) and "face.AU06" in r.changed)
        check("compare_reference: accepts the flat values dict too",
              G.compare_reference(off_05, base).ok and not G.compare_reference(off_2, base).ok)
        tiny = {"a": 0.0}
        check("compare_reference: absolute floor 1e-4 (0 vs 5e-5 ok, 0 vs 5e-4 not)",
              G.compare_reference({"a": 5e-5}, tiny).ok and not G.compare_reference({"a": 5e-4}, tiny).ok)
        check("float boundary: abs(0.0032 - 0.0031) is just over 1e-4 in binary floats (the case below)",
              abs(0.0032 - 0.0031) > 1e-4)
        check("compare_reference: 0.0031 vs reference 0.0032 (one last digit at 4 dp) → ok, on the 1e-4 band",
              G.compare_reference({"a": 0.0031}, {"a": 0.0032}).ok
              and G.compare_reference({"a": 0.0032}, {"a": 0.0031}).ok)
        check("compare_reference: 0.0030 vs reference 0.0032 → not ok (2e-4, outside the band)",
              not G.compare_reference({"a": 0.0030}, {"a": 0.0032}).ok
              and not G.compare_reference({"a": 0.0032}, {"a": 0.0030}).ok)
        check("gate._same: 0.0032 vs 0.0031 within 1e-4 abs (no rel), 0.0032 vs 0.0030 not",
              G._same(0.0032, 0.0031, 1e-4, 0.0) and G._same(0.0031, 0.0032, 1e-4, 0.0)
              and not G._same(0.0032, 0.0030, 1e-4, 0.0))
        check("gate: tolerances unchanged (1e-9 / 1e-7 same laptop, 1e-4 / 1 % cross-machine)",
              (G.SAME_ABS_TOL, G.SAME_REL_TOL, G.CROSS_ABS_TOL, G.CROSS_REL_TOL) == (1e-9, 1e-7, CROSS_ABS, CROSS_REL))
        gone = {k: v for k, v in base.items() if k != "face.AU12"}
        r = G.compare_reference(gone, ref_doc)
        check("compare_reference: a missing reference key → not ok", (not r.ok) and r.missing == ["face.AU12"])
        r = G.compare_reference(off_2, ref_doc)
        d = G.drift(off_2, ref_doc, r.changed)
        k0 = r.changed[0]
        check("drift: reference, measured and difference for every value outside the band",
              sorted(d) == sorted(r.changed) and d[k0]["reference"] == base[k0] and d[k0]["measured"] == off_2[k0]
              and abs(d[k0]["difference"] - (off_2[k0] - base[k0])) < 1e-15)
        dn = G.drift({"a": float("nan"), "b": 1.0}, {"a": 1.0, "b": float("inf")}, ["a", "b", "gone"])
        check("drift: NaN / inf are written as strings JSON can hold; keys not on both sides are left out",
              dn == {"a": {"reference": 1.0, "measured": "nan", "difference": "nan"},
                     "b": {"reference": "inf", "measured": 1.0, "difference": "-inf"}}
              and json.loads(json.dumps(dn, allow_nan=False)) == dn)
    section("compare_reference", _compare_reference)

    # ── the moving-brow clip: combined comparison, fingerprint, logged reference drift ──
    def _brow():
        P = G.BROW_PREFIX
        check("gate.BROW_PREFIX is 'fixture_brow:' (the manifest field / file name it stands for)",
              P == "fixture_brow:")
        brow = {"face.tension_au": 0.0114, "face.AU04": 0.0050, "voice.F0_mean_semitone": 23.68}
        both = G.combine(base, brow)
        check("combine: the fixture's values unchanged plus the brow clip's under fixture_brow:",
              {k: v for k, v in both.items() if not k.startswith(P)} == base
              and {k[len(P):]: v for k, v in both.items() if k.startswith(P)} == brow
              and len(both) == len(base) + len(brow))
        check("combine: no brow values (an older package) → exactly the fixture's values, same fingerprint",
              G.combine(base, None) == base and G.combine(base, {}) == base
              and G.fingerprint(G.combine(base, None)) == G.fingerprint(base))
        moved = dict(brow, **{"face.tension_au": brow["face.tension_au"] * 1.0001})
        r = G.compare(both, G.combine(base, moved), set())
        check("compare: tension_au moved on the brow clip only → not ok, changed == [fixture_brow:face.tension_au]",
              (not r.ok) and r.changed == [P + "face.tension_au"] and r.missing == [])
        check("fingerprint: a move on the brow clip alone changes the install fingerprint",
              G.fingerprint(G.combine(base, moved)) != G.fingerprint(both))
        r = G.compare(both, G.combine(base, moved), {"face.tension_au"})
        check("compare: a declared key also covers that value on the brow clip",
              r.ok and r.changed == [] and r.declared_changed == [P + "face.tension_au"])
        r = G.compare(both, G.combine(base, moved), {"face.AU04"})
        check("compare: a declaration for another key does not excuse the brow clip's change",
              (not r.ok) and r.changed == [P + "face.tension_au"])
        gone = {k: v for k, v in brow.items() if k != "face.AU04"}
        r = G.compare(both, G.combine(base, gone), {"face.AU04"})
        check("compare: a value the brow clip no longer produces → missing (not ok, even if declared)",
              (not r.ok) and r.missing == [P + "face.AU04"])
        r = G.compare(G.combine(base, None), both, set())
        check("compare: brow values only on the new side (the old side had none) → new, still ok",
              r.ok and r.new == sorted(P + k for k in brow))
        check("gate: the brow drift band is golden_check's varied band (2e-3 / 5 %)",
              (G.BROW_DRIFT_ABS_TOL, G.BROW_DRIFT_REL_TOL) == (BROW_ABS, BROW_REL))
        ref_doc = {"provenance": {"platform": "Darwin-arm64"}, "values": brow, "jitter": {}}
        r4 = G.compare_brow_reference({k: v * 1.04 for k, v in brow.items()}, ref_doc)
        r6 = G.compare_brow_reference({k: v * 1.06 for k, v in brow.items()}, ref_doc)
        check("compare_brow_reference: every value 4 % off → ok; 6 % off → F0 (23.68) outside, the small "
              "brow values (6 % of ~0.01) still inside the 2e-3 absolute floor",
              r4.ok and (not r6.ok) and r6.changed == ["voice.F0_mean_semitone"])
        check("compare_brow_reference: absolute floor 2e-3 (0 vs 1.5e-3 ok, 0 vs 3e-3 not); flat values too",
              G.compare_brow_reference({"a": 1.5e-3}, {"a": 0.0}).ok
              and not G.compare_brow_reference({"a": 3e-3}, {"a": 0.0}).ok)
    section("brow clip", _brow)

    # ── the second pitch tracker (SwiftF0): its own absolute floor across machines only ──
    def _swiftf0():
        P, F = G.BROW_PREFIX, G.SWIFTF0_ABS_TOL
        check("gate: SwiftF0 keys are voice.swiftf0_*, cross-machine absolute floor 0.05",
              (G.SWIFTF0_KEY_PREFIX, F) == ("voice.swiftf0_", 0.05))
        gap, med, vs = ("voice.swiftf0_opensmile_median_gap_st", "voice.swiftf0_median_semitone",
                        "voice.swiftf0_voiced_s")
        ref = dict(base, **{gap: 0.02, med: 34.35, vs: 10.0})
        moved = dict(ref, **{gap: 0.06, med: 34.39, vs: 10.032})         # 0.04 st, 0.04 st, 2 frames
        r = G.compare_reference(moved, {"provenance": {}, "values": ref, "jitter": {}})
        check("compare_reference: SwiftF0 values 0.04 off (gap 0.02 → 0.06) → ok (absolute floor 0.05)",
              r.ok and r.changed == [])
        r = G.compare_reference(dict(ref, **{gap: 0.08}), ref)
        check("compare_reference: the SwiftF0 gap 0.06 off → changed (outside the floor)",
              (not r.ok) and r.changed == [gap])
        r = G.compare_reference(dict(ref, **{med: 34.35 * 1.02}), ref)
        check("compare_reference: SwiftF0 median 2 % off → changed (the 1 % band still applies above the floor)",
              (not r.ok) and r.changed == [med])
        tiny = {"voice.F0_median_semitone": 0.02, "voice.swiftf0_x": 0.02}
        r = G.compare_reference({"voice.F0_median_semitone": 0.06, "voice.swiftf0_x": 0.06}, tiny)
        check("compare_reference: the same 0.04 on a non-SwiftF0 key → changed (its band is not loosened)",
              r.changed == ["voice.F0_median_semitone"])
        r = G.compare_reference({k: v for k, v in ref.items() if k != gap}, ref)
        check("compare_reference: a SwiftF0 value not produced on the laptop → missing (not ok)",
              (not r.ok) and r.missing == [gap])
        r = G.compare_brow_reference({gap: 0.06, "face.AU04": 0.0050}, {gap: 0.02, "face.AU04": 0.0050})
        r2 = G.compare_brow_reference({gap: 0.02, "face.AU04": 0.0090}, {gap: 0.02, "face.AU04": 0.0050})
        check("compare_brow_reference: SwiftF0 0.04 off → ok; AU04 0.004 off → still outside its 2e-3 floor",
              r.ok and (not r2.ok) and r2.changed == ["face.AU04"])
        old = G.combine(ref, {gap: 0.02})
        r = G.compare(old, G.combine(dict(ref, **{gap: 0.02 + 1e-6}), {gap: 0.02}), set())
        r2 = G.compare(old, G.combine(ref, {gap: 0.02 + 1e-6}), set())
        check("compare (update, same laptop): a SwiftF0 value +1e-6 → changed, on either clip (strict)",
              r.changed == [gap] and r2.changed == [P + gap])
        r = G.compare(base, ref, set())
        check("compare (update): SwiftF0 values only on the new side → new, still ok",
              r.ok and r.new == sorted([gap, med, vs]))
    section("swiftf0", _swiftf0)

    # ── fingerprint ──
    def _fingerprint():
        fp = G.fingerprint(base)
        check("fingerprint: 8 upper-case hex chars",
              isinstance(fp, str) and len(fp) == 8 and all(c in "0123456789ABCDEF" for c in fp))
        check("fingerprint: independent of key order",
              G.fingerprint(dict(reversed(list(base.items())))) == fp)
        check("fingerprint: moves when a value changes in the 6th significant digit",
              G.fingerprint({"a": 1.23456}) != G.fingerprint({"a": 1.23457}))
        check("fingerprint: ignores digits beyond the 6th significant one",
              G.fingerprint({"a": 1.234560001}) == G.fingerprint({"a": 1.23456}))
        want = hashlib.sha256("a=1.5\nb=nan".encode("utf-8")).hexdigest()[:8].upper()
        check("fingerprint: = SHA-256 of sorted 'k=<.6g>' lines, NaN as 'nan'",
              G.fingerprint({"b": nan, "a": 1.5}) == want)
        check("fingerprint: -0.0 and 0.0 are the same number", G.fingerprint({"a": -0.0}) == G.fingerprint({"a": 0.0}))
    section("fingerprint", _fingerprint)

    # ── measure (scripted runner; the real run is below) ──
    def _measure():
        with tempfile.TemporaryDirectory() as td:
            vdir = Path(td) / "José Ramírez" / "EASE root" / "versions" / "2026.10.28.1"
            vdir.mkdir(parents=True)
            fixture = vdir / "golden" / "fixture.mp4"
            fixture.parent.mkdir()
            fixture.write_bytes(b"not really a video")
            py = Path(td) / "José Ramírez" / "envs" / "main-0123456789ab" / "bin" / "python"
            env = {"PATH": "/x/shared/ffmpeg", "EASE_TEST": "1"}
            scripted = {"face.AU06": 0.5, "voice.F0_mean_semitone": 26.5, "voice.nan_one": nan, "face.n_frames": 20}
            rr = _ScriptedRunner(values=scripted)
            got = G.measure(vdir, py, env, fixture, rr)
            call = rr.calls[0] if rr.calls else {"args": [], "cwd": None, "env": None}
            a = call["args"]
            check("measure: exactly one command", len(rr.calls) == 1)
            check("measure: command is [python, golden_check.py, --measure, fixture, --json, <tmp>]",
                  len(a) == 6 and a[:5] == [str(py), "golden_check.py", "--measure", str(fixture), "--json"]
                  and a[5].endswith(".json"))
            check("measure: runs in the version folder (cwd=version_dir)", call["cwd"] is not None
                  and Path(call["cwd"]) == vdir)
            check("measure: passes the given env through", call["env"] == env)
            check("measure: returns the measured floats (NaN kept, ints → float)",
                  set(got) == set(scripted) and got["face.AU06"] == 0.5 and math.isnan(got["voice.nan_one"])
                  and isinstance(got["face.n_frames"], float) and got["face.n_frames"] == 20.0)
            check("measure: temp JSON lives outside the version folder and is cleaned up",
                  rr.json_paths and vdir not in rr.json_paths[0].parents and not rr.json_paths[0].exists())
            check("measure: the fixture is left in place", fixture.exists())

            err = None
            try:
                G.measure(vdir, py, env, fixture,
                          _ScriptedRunner(returncode=1, stderr="Traceback ...\nSystemExit: face channel failed XYZZY"))
            except G.GateError as e:
                err = e
            check("measure: non-zero exit → GateError", err is not None)
            check("measure: GateError message is plain language (no traceback / stderr in it)",
                  err is not None and str(err).strip() != "" and "Traceback" not in str(err)
                  and "XYZZY" not in str(err))
            check("measure: the failing run's stderr goes to the log", any("XYZZY" in m for m in LOG.messages))

            err = None
            try:
                G.measure(vdir, py, env, fixture, _ScriptedRunner(write=False))
            except G.GateError as e:
                err = e
            check("measure: exit 0 but no JSON written → GateError", err is not None)

            err = None
            try:
                G.measure(vdir, py, env, fixture,
                          _ScriptedRunner(raise_exc=subprocess.TimeoutExpired(["python"], 10)))
            except G.GateError as e:
                err = e
            check("measure: timeout → GateError", err is not None)

            err = None
            try:
                G.measure(vdir, py, env, fixture, _ScriptedRunner(raise_exc=FileNotFoundError(str(py))))
            except G.GateError as e:
                err = e
            check("measure: python missing → GateError", err is not None)

            err = None
            try:
                G.measure(vdir, py, env, fixture, _ScriptedRunner(values={"face.AU06": "oops"}))
            except G.GateError as e:
                err = e
            check("measure: a non-numeric value in the output → GateError", err is not None)
            check("GateError is an Exception subclass", issubclass(G.GateError, Exception))
    section("measure", _measure)

    # ── write_report ──
    def _write_report():
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "José Ramírez" / "EASE"
            p = SimpleNamespace(root=root, data=root / "data", reports=root / "data" / "install_reports",
                                shared=root / "shared", ffmpeg=root / "shared" / "ffmpeg")
            values = dict(base, **{"voice.egemaps.newThing_amean": 1.25})
            res = G.compare(base, values, set())
            out = G.write_report(p, "2026.10.28.1", values, res, "first-install")
            cur = p.reports / "current.json"
            check("write_report: writes data/install_reports/<version>.json and returns its path",
                  Path(out) == p.reports / "2026.10.28.1.json" and Path(out).is_file())
            check("write_report: current.json is an identical copy",
                  cur.is_file() and cur.read_bytes() == Path(out).read_bytes())
            doc = json.loads(Path(out).read_text(encoding="utf-8"))
            check("write_report: keys are exactly version/kind/fingerprint/gate/platform/python/ffmpeg",
                  set(doc) == REPORT_KEYS)
            check("write_report: version, kind and fingerprint recorded",
                  doc.get("version") == "2026.10.28.1" and doc.get("kind") == "first-install"
                  and doc.get("fingerprint") == G.fingerprint(values) and len(doc.get("fingerprint", "")) == 8)
            check("write_report: gate block = the GateResult",
                  doc.get("gate") == dataclasses.asdict(res) and doc["gate"]["new"] == ["voice.egemaps.newThing_amean"])
            check("write_report: platform/python/ffmpeg are non-empty strings",
                  all(isinstance(doc.get(k), str) and doc[k] for k in ("platform", "python", "ffmpeg")))
            text = Path(out).read_text(encoding="utf-8")
            home = str(Path.home())
            check("write_report: no user names or paths in the report",
                  "José" not in text and "Jos\\u00e9" not in text and home not in text and str(root) not in text
                  and td not in text and os.environ.get("USER", "\0") not in text)
            out2 = G.write_report(p, "2026.10.29.1", values, res, "update")
            check("write_report: a later report becomes current.json; the earlier one is kept",
                  json.loads(cur.read_text(encoding="utf-8"))["version"] == "2026.10.29.1"
                  and Path(out).is_file() and Path(out2).is_file())
            check("write_report: no .tmp leftovers", not list(p.reports.glob("*.tmp")))
            accepted = {"face.AU06": {"reference": 0.25, "measured": 0.2551, "difference": 0.0051}}
            out3 = G.write_report(p, "2026.10.29.2", values, res, "first-install", reference_drift=accepted)
            doc3 = json.loads(Path(out3).read_text(encoding="utf-8"))
            check("write_report: an accepted reference drift is recorded as reference_drift (only then)",
                  set(doc3) == REPORT_KEYS | {"reference_drift"} and doc3["reference_drift"] == accepted
                  and "reference_drift" not in json.loads(Path(out2).read_text(encoding="utf-8")))
            check("write_report: no brow_baseline unless the brow clip was measured",
                  all("brow_baseline" not in json.loads(Path(o).read_text(encoding="utf-8")) for o in (out, out2, out3)))
            brow = {"face.tension_au": 0.0114, "face.AU04": 0.005, "voice.nan_one": nan}
            both = G.combine(values, brow)
            out4 = G.write_report(p, "2026.10.29.3", both, G.compare(base, both, set()), "first-install",
                                  brow_baseline=brow)
            text4 = Path(out4).read_text(encoding="utf-8")
            doc4 = json.loads(text4)
            check("write_report: brow_baseline = this laptop's own brow-clip values (sorted, NaN as a string), "
                  "and the fingerprint covers both clips",
                  set(doc4) == REPORT_KEYS | {"brow_baseline"}
                  and list(doc4["brow_baseline"]) == sorted(brow)
                  and doc4["brow_baseline"] == {"face.AU04": 0.005, "face.tension_au": 0.0114, "voice.nan_one": "nan"}
                  and doc4["fingerprint"] == G.fingerprint(both) != G.fingerprint(values)
                  and "NaN" not in text4)
            for bad_kind in ("install", ""):
                err = None
                try:
                    G.write_report(p, "2026.10.30.1", values, res, bad_kind)
                except ValueError as e:
                    err = e
                check(f"write_report: kind {bad_kind!r} → ValueError", err is not None)
            err = None
            try:
                G.write_report(p, "../2026.10.30.1", values, res, "update")
            except ValueError as e:
                err = e
            check("write_report: a version with a path separator → ValueError, nothing written outside",
                  err is not None and not (p.data / "2026.10.30.1.json").exists())
    section("write_report", _write_report)


def fixture_checks(G) -> None:
    def _files():
        check("golden/fixture.mp4 exists and is < 2 MB",
              FIXTURE.is_file() and 0 < FIXTURE.stat().st_size < 2 * 1024 * 1024)
        ref = json.loads(REF_FIXTURE.read_text(encoding="utf-8"))
        syn = json.loads(REF_SYNTHETIC.read_text(encoding="utf-8"))
        check("reference_fixture.json: same shape as reference_synthetic.json (provenance/values/jitter)",
              set(ref) == set(syn) == {"provenance", "values", "jitter"}
              and set(ref["provenance"]) == set(syn["provenance"]) and set(ref["jitter"]) == set(ref["values"]))
        legacy = set(syn["values"])
        check(f"reference_fixture.json: all {len(legacy)} legacy keys present (+ {len(set(ref['values']) - legacy)} new)",
              len(legacy) == 24 and legacy <= set(ref["values"]))
        if G is not None:
            check("reference_fixture.json legacy values agree with reference_synthetic.json (cross-machine band)",
                  G.compare_reference({k: ref["values"][k] for k in legacy}, syn).ok)
    section("fixture files", _files)

    def _brow_files():
        data = FIXTURE_BROW.read_bytes()
        b64 = base64.encodebytes(data)                       # exactly what make_release ships
        check(f"golden/fixture_brow.mp4: base64 copy {len(b64) / 1e6:.2f} MB < 3 MB "
              f"(the package's per-file limit is 5 MB)", 0 < len(data) and len(b64) < 3 * 1000 * 1000)
        ffprobe = shutil.which("ffprobe")

        def video_format(clip: Path) -> dict:
            r = (subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                 "stream=codec_name,profile,pix_fmt,color_range", "-of", "json", str(clip)],
                                capture_output=True, text=True, timeout=120) if ffprobe else None)
            return (json.loads(r.stdout).get("streams") or [{}])[0] if r and r.returncode == 0 else {}
        fmt, fmt_static = video_format(FIXTURE_BROW), video_format(FIXTURE)
        check(f"golden/fixture_brow.mp4: standard High-profile H.264 with the same pixel format as "
              f"fixture.mp4, which every laptop already decodes ({fmt})",
              fmt.get("codec_name") == "h264" and fmt.get("profile") == "High" and fmt == fmt_static)
        ref = json.loads(REF_FIXTURE_BROW.read_text(encoding="utf-8"))
        static = json.loads(REF_FIXTURE.read_text(encoding="utf-8"))
        check("reference_fixture_brow.json: same shape and keys as reference_fixture.json",
              set(ref) == set(static) and set(ref["provenance"]) == set(static["provenance"])
              and set(ref["values"]) == set(static["values"]) and set(ref["jitter"]) == set(ref["values"]))
        check("reference_fixture.json (static face): tension_au / AU01 / AU04 (mean, median, p90, sd) all "
              "exactly 0 — what the brow clip is for", all(static["values"][k] == 0.0 for k in BROW_KEYS))
        low = {k: ref["values"][k] for k in BROW_KEYS if not ref["values"][k] >= BROW_NONZERO}
        check(f"reference_fixture_brow.json: tension_au / AU01 / AU04 (mean, median, p90, sd) clearly "
              f"non-zero (>= {BROW_NONZERO:g}) {low or ''}", not low)
        check("reference_fixture_brow.json: a face in all 20 sampled frames",
              ref["values"]["face.n_frames"] == 20.0 and ref["values"]["face.det_rate"] == 1.0)
    section("brow fixture files", _brow_files)

    def _real_measure():
        if not MAIN_PY.exists():
            check(f"REAL measure: main venv python present at {MAIN_PY.relative_to(HERE)}", False)
            return
        # the references were made at the default thread count (a set OMP_NUM_THREADS etc. moves
        # some values at ~1e-6 relative): measure at the default too, as the laptops do
        env = {k: v for k, v in os.environ.items() if k not in THREAD_VARS}
        with tempfile.TemporaryDirectory() as td:
            for clip, ref_path in ((FIXTURE, REF_FIXTURE), (FIXTURE_BROW, REF_FIXTURE_BROW)):
                name = clip.relative_to(HERE).as_posix()
                ref = json.loads(ref_path.read_text(encoding="utf-8"))["values"]
                before = hashlib.sha256(clip.read_bytes()).hexdigest()
                out = Path(td) / "out dir é" / f"measured {clip.stem}.json"
                r = subprocess.run([str(MAIN_PY), "golden_check.py", "--measure", name,
                                    "--json", str(out)], cwd=HERE, capture_output=True, text=True, timeout=900,
                                   env=env)
                check(f"REAL: golden_check.py --measure {name} --json <tmp> → exit 0",
                      r.returncode == 0 or print(r.stdout[-1500:], r.stderr[-1500:]))
                doc = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
                check(f"REAL ({clip.name}): output is {{values, provenance}}", set(doc) == {"values", "provenance"})
                got = doc.get("values", {})
                diff = sorted(k for k in set(ref) | set(got)
                              if k not in ref or k not in got
                              or not (ref[k] == got[k] or (math.isnan(ref[k]) and math.isnan(got[k]))))
                check(f"REAL: reproduces {ref_path.name} exactly ({len(got)} values; differing: {diff[:5]})",
                      bool(got) and not diff)
                check(f"REAL ({clip.name}): the clip is left in place, byte-identical",
                      clip.exists() and hashlib.sha256(clip.read_bytes()).hexdigest() == before)
                if clip == FIXTURE_BROW:
                    low = {k: got.get(k) for k in BROW_KEYS if not got.get(k, 0.0) >= BROW_NONZERO}
                    check(f"REAL ({clip.name}): tension_au / AU01 / AU04 (mean, median, p90, sd) clearly "
                          f"non-zero (>= {BROW_NONZERO:g}) {low or ''}", bool(got) and not low)
            missing_out = Path(td) / "missing.json"
            r2 = subprocess.run([str(MAIN_PY), "golden_check.py", "--measure", str(Path(td) / "nope.mp4"),
                                 "--json", str(missing_out)], cwd=HERE, capture_output=True, text=True, timeout=300)
            check("REAL: --measure on a missing clip → exit 1, no JSON written",
                  r2.returncode == 1 and not missing_out.exists())
            r3 = subprocess.run([str(MAIN_PY), "golden_check.py", "--measure", str(FIXTURE)],
                                cwd=HERE, capture_output=True, text=True, timeout=300)
            check("REAL: --measure without --json → usage error (exit 2)", r3.returncode == 2)
    section("real measure", _real_measure)

    def _golden_same():
        if not MAIN_PY.exists():
            check(f"golden_check._same: main venv python present at {MAIN_PY.relative_to(HERE)}", False)
            return
        r = subprocess.run([str(MAIN_PY), "-c", GOLDEN_SAME_PROBE], cwd=HERE, capture_output=True,
                           encoding="utf-8", errors="replace", timeout=300)
        got = (r.stdout.strip().splitlines() or [""])[-1].split()
        check(f"golden_check._same: 0.0032 vs 0.0031 within 1e-4 (both ways), 0.0032 vs 0.0030 not ({got})",
              got[:3] == ["True", "True", "False"] or print(r.stderr[-1500:]))
        check("golden_check._same: inf == inf, inf never close to a number, NaN == NaN",
              got[3:6] == ["True", "False", "True"])
        check("golden_check: tolerances unchanged (1e-4 / 1 %, 1e-9 / 1e-7, varied 2e-3 / 5 %)",
              got[6:9] == ["True", "True", "True"])
        check(f"golden_check: SwiftF0 floor 0.05 across machines only (same constant as the gate), every "
              f"other key's tolerance unchanged ({got[9:]})",
              got[9:] == ["True"] * 10 and G is not None and G.SWIFTF0_ABS_TOL == 0.05)
    section("golden_check._same", _golden_same)


def main() -> int:
    lg = logging.getLogger("ease_manager")
    lg.addHandler(LOG)
    lg.setLevel(logging.DEBUG)
    G = None
    try:
        sys.path.insert(0, str(HERE))
        from ease_manager import gate as G  # noqa: N812
        check("import ease_manager.gate", True)
    except Exception as e:  # noqa: BLE001
        check(f"import ease_manager.gate ({type(e).__name__}: {e})", False)
    if G is not None:
        gate_unit_checks(G)
    fixture_checks(G)

    print("── before/after gate (ease_manager.gate + golden_check --measure) ──")
    ok = True
    for name, p in checks:
        print(f"  {'✓' if p else '✗ FAIL'} {name}")
        ok = ok and p
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
