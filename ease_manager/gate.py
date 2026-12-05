"""Before/after gate for EASE installs and updates (Python 3.11 standard library only).

Raw participant clips are deleted right after analysis, so a version switch that silently moves an
existing measurement can never be undone. Every switch therefore measures the package's fixture
clips (shipped byte-identical inside every package) with `golden_check.py --measure`:
golden/fixture.mp4 (a static face: the brow AUs and tension_au are exactly 0 on it) and, in
packages that ship it, golden/fixture_brow.mp4 (a rotating face: AU01 / AU04 / tension_au are
clearly non-zero, so a change to the primary face marker shows). Then:

  • first install → compare_reference(): this laptop's fixture.mp4 values vs the Mac reference
    (golden/reference_fixture.json) within golden_check's cross-machine band (1e-4 abs / 1 % rel).
    A value outside it stops the install unless Kerun, on site, accepts it (`install
    --accept-reference-drift`): drift() then lists every such value in the install report.
    The brow clip's values are recorded in the install report as this laptop's own baseline
    (brow_baseline); compare_brow_reference() sets them against the Mac reference
    (golden/reference_fixture_brow.json) for the LOG only, never blocking: Windows decoding moves
    these small brow values by up to ~5 % (golden_check's varied-fixture band, 2e-3 / 5 %);
  • update → compare(): the current and the new version side by side on the same laptop, on both
    clips (combine(): the brow clip's keys carry the BROW_PREFIX). Every existing value must
    match (float noise only: 1e-9 abs / 1e-7 rel) unless the signed manifest declares it (a
    declared key covers both clips); new values are allowed; a removed value never is.

Each pass writes an install report (data/install_reports/<version>.json, copied to current.json)
holding a fingerprint of both clips' values. Laptops of the same model on the same version show
the same fingerprint; another processor need not: the face engine's CPU arithmetic depends on the
thread count (the core count by default), which moves some values at about 1e-6 relative — on
the brow clip's AU01 / AU04 / tension_au too — and the fingerprint rounds to 6 significant
digits. The gate itself is unaffected (each update compares the same laptop with itself, and a
fixed thread count gives bit-identical values), but a release that changes threading (a torch
upgrade, thread variables in the launch environment) moves those values and is refused unless
it declares them. A package without the brow clip (an older release) is checked on fixture.mp4
alone, exactly as before, and its fingerprint is the one older managers wrote; the manager
refuses such an update once the installed version came with the brow clip.

The second pitch tracker's values (voice.swiftf0_*, SwiftF0 on ONNX Runtime, added 2026-12,
exploratory) get an absolute floor of SWIFTF0_ABS_TOL on top of the band in the two cross-machine
comparisons (compare_reference, compare_brow_reference): ONNX Runtime picks its CPU kernels by
processor, so another processor can move them in the last digits and, rarely, flip one 16 ms frame's
voicing. The update comparison (same laptop) keeps them strict, and every other key's band is
unchanged. golden_check.py has the same constant (ABS_SWIFTF0).

User-facing text (GateError messages) is plain language; technical detail goes to the log.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import re
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotations only — keeps this module importable on its own
    from .layout import Paths
    from .runner import Runner

__all__ = ["GateError", "GateResult", "measure", "compare", "compare_reference", "compare_brow_reference",
           "combine", "drift", "fingerprint", "write_report"]

log = logging.getLogger(__name__)
log.addHandler(logging.NullHandler())  # technical detail goes to the manager's log file, never the console

# Same tolerances as golden_check.py: same machine (ABS_FLOOR / REL_SAME) and cross-machine
# (ABS_CROSS / REL_CROSS).
SAME_ABS_TOL, SAME_REL_TOL = 1e-9, 1e-7
CROSS_ABS_TOL, CROSS_REL_TOL = 1e-4, 0.01
# Float-representation slack on top of every band (as in golden_check): 0.0032 - 0.0031 is
# 1.0000000000000026e-4 in binary floats, so a value one last digit off at 4 decimals would
# otherwise fail the 1e-4 band it sits exactly on. Relative, and far below every tolerance above.
FLOAT_EPS = 1e-12
# The moving-brow clip vs the Mac reference at first install: golden_check's varied-fixture band
# (ABS_CROSS_VARIED / REL_CROSS_VARIED). Logged only, never blocking.
BROW_DRIFT_ABS_TOL, BROW_DRIFT_REL_TOL = 2e-3, 0.05
# The brow clip's values in a combined dict (update comparison, fingerprint): "fixture_brow:face.AU04"
BROW_PREFIX = "fixture_brow:"
# The second pitch tracker's values: an absolute floor across machines only (golden_check.ABS_SWIFTF0).
SWIFTF0_KEY_PREFIX = "voice.swiftf0_"
SWIFTF0_ABS_TOL = 0.05

MEASURE_TIMEOUT_S = 1800.0  # first run on a laptop loads torch + OpenFace cold; normally < 2 min
REPORT_KINDS = ("first-install", "update")
_VERSION_RE = re.compile(r"[0-9A-Za-z][0-9A-Za-z._-]*")  # a bare file-name stem, no separators
_LOG_TAIL = 4000

MSG_START = ("The before/after check could not start this version of EASE. "
             "The details are in the log.")
MSG_TIMEOUT = ("The before/after check did not finish in time "
               f"({int(MEASURE_TIMEOUT_S // 60)} minutes). The details are in the log.")
MSG_FAILED = ("The before/after check could not measure the reference clip with this version of EASE. "
              "The details are in the log.")
MSG_NO_OUTPUT = ("The before/after check finished without usable results. "
                 "The details are in the log.")


class GateError(Exception):
    """The before/after check could not produce a result. str(e) is a plain-language message for
    the person running the install; the technical detail (stderr) is in the log."""


@dataclass
class GateResult:
    ok: bool
    changed: list[str]           # existing values that moved and were NOT declared → blocks the switch
    missing: list[str]           # existing values no longer produced → always blocks the switch
    new: list[str]               # values only the new side produces → allowed
    declared_changed: list[str]  # moved, but declared in the signed manifest → allowed, recorded


def _tail(text: str | None) -> str:
    text = text or ""
    return text if len(text) <= _LOG_TAIL else "..." + text[-_LOG_TAIL:]


def measure(version_dir: Path, python: Path, env: dict, fixture: Path, runner: Runner) -> dict[str, float]:
    """Run `<python> golden_check.py --measure <fixture> --json <tmp>` in `version_dir` and return
    its flat {key: float} values. The temp JSON lives in a private temp folder (never inside the
    version folder) and is removed afterwards. Raises GateError on any failure."""
    with tempfile.TemporaryDirectory(prefix="ease-gate-") as td:
        out = Path(td) / "measure.json"
        args = [str(python), "golden_check.py", "--measure", str(fixture), "--json", str(out)]
        name = Path(version_dir).name
        try:
            res = runner.run(args, env=env, cwd=version_dir, timeout=MEASURE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            log.error("gate: golden_check --measure timed out after %.0f s (version %s)", MEASURE_TIMEOUT_S, name)
            raise GateError(MSG_TIMEOUT) from None
        except OSError as e:
            log.error("gate: could not start the measurement for version %s: %s: %s", name, type(e).__name__, e)
            raise GateError(MSG_START) from None
        if res.returncode != 0:
            log.error("gate: golden_check --measure exited %s (version %s)\n--- stdout ---\n%s\n--- stderr ---\n%s",
                      res.returncode, name, _tail(res.stdout), _tail(res.stderr))
            raise GateError(MSG_FAILED)
        try:
            raw = json.loads(out.read_text(encoding="utf-8"))["values"]
            if not isinstance(raw, dict) or not raw:
                raise ValueError("'values' is empty or not an object")
            values: dict[str, float] = {}
            for k, v in raw.items():
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise ValueError(f"value for {k!r} is not a number")
                values[str(k)] = float(v)
        except (OSError, ValueError, KeyError, TypeError) as e:
            log.error("gate: golden_check --measure produced no usable JSON (version %s): %s: %s",
                      name, type(e).__name__, e)
            raise GateError(MSG_NO_OUTPUT) from None
    log.info("gate: measured %d values with version %s", len(values), name)
    return values


def _same(a: float, b: float, abs_tol: float, rel_tol: float) -> bool:
    if a == b:  # also inf == inf
        return True
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):  # only inf == inf (above); never "close" to a number
        return False
    return abs(a - b) <= max(abs_tol, rel_tol * abs(a)) + FLOAT_EPS * max(1.0, abs(a), abs(b))


def _declared(key: str, declared: set[str]) -> bool:
    """A declared key covers that value on both clips: "face.AU04" also declares
    "fixture_brow:face.AU04"."""
    return key in declared or (key.startswith(BROW_PREFIX) and key[len(BROW_PREFIX):] in declared)


def _is_swiftf0(key: str) -> bool:
    """A second-pitch-tracker value, on either clip ("voice.swiftf0_…" or "fixture_brow:voice.swiftf0_…")."""
    return (key[len(BROW_PREFIX):] if key.startswith(BROW_PREFIX) else key).startswith(SWIFTF0_KEY_PREFIX)


def compare(old: dict, new: dict, declared: set[str], *,
            abs_tol: float = SAME_ABS_TOL, rel_tol: float = SAME_REL_TOL,
            swiftf0_abs_tol: float | None = None) -> GateResult:
    """Old (reference / current version) vs new values. ok iff no undeclared value moved and no
    existing value went missing; keys only in `new` are listed as new and allowed. NaN == NaN.
    The tolerance is relative to the old value, as in golden_check. A declared key also covers
    the same value on the brow clip (BROW_PREFIX + key). `swiftf0_abs_tol` (cross-machine
    comparisons only) raises the absolute tolerance of the SwiftF0 values to at least that."""
    changed, missing, declared_changed = [], [], []
    for k in sorted(old):
        a_tol = (max(abs_tol, swiftf0_abs_tol) if swiftf0_abs_tol is not None and _is_swiftf0(k)
                 else abs_tol)
        if k not in new:
            missing.append(k)
        elif not _same(float(old[k]), float(new[k]), a_tol, rel_tol):
            (declared_changed if _declared(k, declared) else changed).append(k)
    added = sorted(k for k in new if k not in old)
    return GateResult(ok=not changed and not missing, changed=changed, missing=missing,
                      new=added, declared_changed=declared_changed)


def _reference_values(reference: dict) -> dict:
    return reference["values"] if isinstance(reference.get("values"), dict) else reference


def compare_reference(values: dict, reference: dict) -> GateResult:
    """First install: this machine's values vs the release's reference_fixture.json, within
    golden_check's cross-machine tolerance. `reference` may be the whole reference document
    ({"provenance", "values", "jitter"}) or just its values."""
    return compare(_reference_values(reference), values, set(), abs_tol=CROSS_ABS_TOL, rel_tol=CROSS_REL_TOL,
                   swiftf0_abs_tol=SWIFTF0_ABS_TOL)


def compare_brow_reference(values: dict, reference: dict) -> GateResult:
    """First install, brow clip: this laptop's values vs reference_fixture_brow.json within
    golden_check's varied-fixture band (2e-3 abs / 5 % rel). For the LOG only — the caller never
    stops an install on it (Windows decoding moves these small values by up to ~5 %); the laptop's
    own values become its baseline in the install report. `reference` as for compare_reference."""
    return compare(_reference_values(reference), values, set(),
                   abs_tol=BROW_DRIFT_ABS_TOL, rel_tol=BROW_DRIFT_REL_TOL, swiftf0_abs_tol=SWIFTF0_ABS_TOL)


def combine(values: dict, brow: dict | None) -> dict:
    """fixture.mp4's values plus the brow clip's under BROW_PREFIX: one dict for compare() and
    fingerprint(). Without brow values (a package without the brow clip) it equals `values`, so
    the fingerprint is the one an older manager wrote."""
    out = dict(values)
    for k, v in (brow or {}).items():
        out[BROW_PREFIX + k] = v
    return out


def _json_number(v: float):
    """A float JSON can hold (NaN / ±inf as the strings "nan" / "inf" / "-inf")."""
    v = float(v)
    return v if math.isfinite(v) else str(v)


def drift(values: dict, reference: dict, keys) -> dict[str, dict]:
    """{key: {"reference", "measured", "difference"}} for `keys` (the values compare_reference
    found outside the band): for the log, for Kerun's decision, and for the install report when
    Kerun accepts them. `reference` as for compare_reference."""
    ref = _reference_values(reference)
    out = {}
    for k in keys:
        if k in ref and k in values:
            r, m = float(ref[k]), float(values[k])
            out[k] = {"reference": _json_number(r), "measured": _json_number(m), "difference": _json_number(m - r)}
    return out


def _fmt(v: float) -> str:
    v = float(v)
    if math.isnan(v):
        return "nan"
    if v == 0.0:
        v = 0.0  # -0.0 and 0.0 are the same number; keep the fingerprint the same too
    return format(v, ".6g")


def fingerprint(values: dict) -> str:
    """8 upper-case hex chars: SHA-256 over the sorted "key=<value to 6 significant digits>" lines.
    Same numbers → same fingerprint on every laptop (the numbers themselves can differ in about the
    6th digit between processors with different core counts: see the module docstring)."""
    text = "\n".join(f"{k}={_fmt(values[k])}" for k in sorted(values))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8].upper()


def _ffmpeg_version(p: Paths) -> str:
    """First line of `ffmpeg -version` (no path in it): the laptop's shared ffmpeg if installed,
    else whatever is on PATH; "unknown" if neither runs."""
    exe_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    candidates = []
    ff_dir = getattr(p, "ffmpeg", None)
    if ff_dir is not None:
        candidates.append(Path(ff_dir) / exe_name)
    on_path = shutil.which("ffmpeg")
    if on_path:
        candidates.append(Path(on_path))
    for exe in candidates:
        if not exe.is_file():
            continue
        try:
            r = subprocess.run([str(exe), "-version"], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        lines = (r.stdout or "").splitlines()
        if r.returncode == 0 and lines and lines[0].strip():
            return lines[0].strip()
    return "unknown"


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_report(p: Paths, version: str, values: dict, result: GateResult, kind: str,
                 reference_drift: dict | None = None, brow_baseline: dict | None = None) -> Path:
    """Write data/install_reports/<version>.json and copy it to current.json. Holds only the version,
    kind, fingerprint (of `values`: combine() both clips' values), gate verdict, platform, Python and
    ffmpeg versions — no user names, no paths — plus, when Kerun accepted a first install outside the
    reference band, `reference_drift` (see drift()), and, when the package ships the brow clip,
    `brow_baseline`: this laptop's own values on it for this version (NaN / inf as strings)."""
    if kind not in REPORT_KINDS:
        raise ValueError(f"kind must be one of {REPORT_KINDS}, not {kind!r}")
    if not isinstance(version, str) or not _VERSION_RE.fullmatch(version) or version == "current":
        raise ValueError(f"not a valid version name: {version!r}")
    report = {
        "version": version,
        "kind": kind,
        "fingerprint": fingerprint(values),
        "gate": asdict(result),
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
        "ffmpeg": _ffmpeg_version(p),
    }
    if reference_drift:
        report["reference_drift"] = reference_drift
    if brow_baseline:
        report["brow_baseline"] = {k: _json_number(brow_baseline[k]) for k in sorted(brow_baseline)}
    data = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
    reports = Path(p.reports)
    reports.mkdir(parents=True, exist_ok=True)
    out = reports / f"{version}.json"
    _write_atomic(out, data)
    _write_atomic(reports / "current.json", data)
    log.info("gate: install report %s written (%s, fingerprint %s, ok=%s)", out.name, kind, report["fingerprint"], result.ok)
    return out
