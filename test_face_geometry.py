"""Tests for the MediaPipe brow-geometry module (face_geometry.py).

Uses only the bundled samples/sample_face.jpg (transformed copies of it in memory, and a short
clip of it written to a temp dir) — no other media. Checks: pinned model checksum; landmark
indices against MediaPipe's own connection sets; anatomical layout of those landmarks on the
sample, including PER-SIDE left/right symmetry; the sample → metrics present and plausible
(near-frontal pose); the head-pose sign conventions (Euler extraction round-trips known
rotations; yaw sign matches the nose-tip offset; the transformation matrix agrees with a Kabsch
fit of the model's own canonical mesh); in-plane tilt and mirroring behave; a plain grey frame
→ None; a NaN from the model → None; the input frame is never modified; runs bit-identical;
summarize() key set, rounding and empty/None handling; BrowCollector fail-soft with the FIXED
key set and no path leak; one frame that raises is counted (mp_frame_errors) without an
mp_error, which is kept for a real failure (no model, or every frame raised); analyze_video /
--video on a clip samples exactly face_bridge's
frames (its own _skip_frames) and writes strict JSON.

Run:  .venv-face/bin/python test_face_geometry.py
(model first: .venv-face/bin/python face_geometry.py --download)
"""

import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np

import face_geometry as fg

HERE = Path(__file__).parent
SAMPLE = HERE / "samples" / "sample_face.jpg"
SUMMARY_KEYS = (
    [f"mp_{k}" for k in ("brow_down", "brow_inner_up", "inner_brow_dist_iod", "brow_eye_dist_iod",
                         "eye_open", "head_yaw", "head_pitch", "head_roll")]
    + [f"mp_{k}_{s}" for k in ("brow_down", "brow_inner_up", "inner_brow_dist_iod", "brow_eye_dist_iod")
       for s in ("median", "sd")]
    + ["mp_n_frames", "mp_n_sampled", "mp_detect_rate", "mp_model", "mp_version"])
FRAME_KEYS = set(fg.BLENDSHAPES) | set(fg.GEOMETRY)

results = []


def check(name, passed, detail=""):
    results.append(bool(passed))
    print(f"  {'✓' if passed else '✗ FAIL'} {name}{('  ' + detail) if detail else ''}")


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def _rot(yaw, pitch, roll):
    """R = Rz(roll)·Ry(yaw)·Rx(pitch), angles in degrees — the documented convention."""
    y, p, r = (math.radians(a) for a in (yaw, pitch, roll))
    rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(r), -math.sin(r), 0], [math.sin(r), math.cos(r), 0], [0, 0, 1]])
    return rz @ ry @ rx


def _pb_fields(buf):
    """Minimal protobuf wire-format walker → [(field number, wire type, value)]."""
    out, i = [], 0
    while i < len(buf):
        key, i = _varint(buf, i)
        field, wt = key >> 3, key & 7
        if wt == 0:
            val, i = _varint(buf, i)
        elif wt == 1:
            val, i = buf[i:i + 8], i + 8
        elif wt == 2:
            n, i = _varint(buf, i)
            val, i = buf[i:i + n], i + n
        elif wt == 5:
            val, i = buf[i:i + 4], i + 4
        else:
            raise ValueError(f"wire type {wt}")
        out.append((field, wt, val))
    return out


def _varint(buf, i):
    shift = val = 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, i
        shift += 7


def _canonical_mesh():
    """The canonical face mesh bundled in the pinned .task (geometry pipeline metadata:
    field 1 = canonical Mesh3d, its field 3 = the vertex buffer — repeated float, packed or
    one fixed32 per value — 5 floats per vertex: x, y, z, u, v). Returns an (N, 3) array, or
    None if the layout is not as expected."""
    try:
        with zipfile.ZipFile(fg.DEFAULT_MODEL) as z:
            meta = z.read("geometry_pipeline_metadata_landmarks.binarypb")
        mesh = next(v for f, wt, v in _pb_fields(meta) if f == 1 and wt == 2)
        vb = b"".join(v for f, wt, v in _pb_fields(mesh) if f == 3 and wt in (2, 5))
        floats = np.array(struct.unpack(f"<{len(vb) // 4}f", vb)).reshape(-1, 5)
        return floats[:, :3]
    except Exception:  # noqa: BLE001
        return None


def _kabsch(src, dst):
    """Rotation R minimising |R·src − dst| for centred point sets (rows = points)."""
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1, 1, d]) @ u.T


def _angle_deg(r1, r2):
    c = (np.trace(r1.T @ r2) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def rotate(img, deg):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)  # +deg = counter-clockwise on screen
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


def main() -> int:
    print("── MediaPipe brow geometry (face_geometry.py) ──")
    if not fg.DEFAULT_MODEL.exists():
        print("✗ FAIL: model missing — run: .venv-face/bin/python face_geometry.py --download")
        return 1
    data = fg.DEFAULT_MODEL.read_bytes()
    check("model is face_landmarker float16 v1 (size + SHA-256 pinned)",
          len(data) == fg.MODEL_SIZE and hashlib.sha256(data).hexdigest() == fg.MODEL_SHA256)

    # ── landmark indices come from MediaPipe's own connection sets ──
    from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as C

    def idx(conns):
        return {i for c in conns for i in (c.start, c.end)}
    r_eye, l_eye = idx(C.FACE_LANDMARKS_RIGHT_EYE), idx(C.FACE_LANDMARKS_LEFT_EYE)
    r_brow, l_brow = idx(C.FACE_LANDMARKS_RIGHT_EYEBROW), idx(C.FACE_LANDMARKS_LEFT_EYEBROW)
    check("eye corners + upper-lid points ∈ FACE_LANDMARKS_{RIGHT,LEFT}_EYE",
          set(fg.R_EYE_CORNERS) | {fg.R_UPPER_LID} <= r_eye and set(fg.L_EYE_CORNERS) | {fg.L_UPPER_LID} <= l_eye)
    check("brow points == FACE_LANDMARKS_{RIGHT,LEFT}_EYEBROW (all 10 per side)",
          set(fg.R_BROW) == r_brow and set(fg.L_BROW) == l_brow)
    check("inner-brow points ⊂ the brow sets", set(fg.R_INNER_BROW) <= r_brow and set(fg.L_INNER_BROW) <= l_brow)

    img = cv2.imread(str(SAMPLE))
    if img is None:
        print("✗ FAIL: cannot read the sample face")
        return 1
    lm = fg.load_landmarker()

    # ── anatomical layout of those indices on the sample (raw landmarks, pixel units) ──
    import mediapipe as mp
    h, w = img.shape[:2]
    res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=fg._to_rgb(img)))
    p = np.array([(q.x * w, q.y * h) for q in res.face_landmarks[0]])
    mid_x = (p[list(fg.R_EYE_CORNERS)].mean(0)[0] + p[list(fg.L_EYE_CORNERS)].mean(0)[0]) / 2
    check("478 landmarks (Face Mesh V2 + iris)", len(res.face_landmarks[0]) == 478)
    check("subject's right eye (33/133) on the image's left", p[list(fg.R_EYE_CORNERS), 0].max() < mid_x < p[list(fg.L_EYE_CORNERS), 0].min())
    check("outer corners lateral to inner corners (33 < 133, 362 < 263 in x)",
          p[33, 0] < p[133, 0] and p[362, 0] < p[263, 0])
    check("upper brow contour above the lower one (both sides)",
          p[[70, 63, 105, 66, 107], 1].mean() < p[[46, 53, 52, 65, 55], 1].mean()
          and p[[300, 293, 334, 296, 336], 1].mean() < p[[276, 283, 282, 295, 285], 1].mean())
    check("brows above the upper lids, lids above the lower lids (159 < 145, 386 < 374)",
          p[list(fg.R_BROW), 1].mean() < p[159, 1] < p[145, 1] and p[list(fg.L_BROW), 1].mean() < p[386, 1] < p[374, 1])
    check("inner-brow points are the brow ends nearest the midline",
          abs(p[list(fg.R_INNER_BROW), 0].mean() - mid_x) < abs(p[[70, 46], 0].mean() - mid_x)
          and abs(p[list(fg.L_INNER_BROW), 0].mean() - mid_x) < abs(p[[300, 276], 0].mean() - mid_x))

    # per-side symmetry on the near-frontal sample: each side's brow-to-lid distance (head frame)
    # and eye-centre-to-inner-brow distance agree within 10 % — swapping one side's index set
    # (e.g. the left lid for both sides) breaks this
    p3 = np.array([(q.x * w, q.y * h, q.z * w) for q in res.face_landmarks[0]])
    head = (p3 * fg._TO_CAMERA) @ fg._head_rotation(res.facial_transformation_matrixes[0])
    be_r = head[list(fg.R_BROW), 1].mean() - head[fg.R_UPPER_LID, 1]
    be_l = head[list(fg.L_BROW), 1].mean() - head[fg.L_UPPER_LID, 1]
    eib_r = np.linalg.norm(p3[list(fg.R_EYE_CORNERS)].mean(0) - p3[list(fg.R_INNER_BROW)].mean(0))
    eib_l = np.linalg.norm(p3[list(fg.L_EYE_CORNERS)].mean(0) - p3[list(fg.L_INNER_BROW)].mean(0))
    check("per-side brow-to-lid (head frame): left/right within 10 %", be_r > 0 and be_l > 0 and rel(be_l, be_r) < 0.10,
          f"R {be_r:.1f} px  L {be_l:.1f} px")
    check("per-side eye-centre-to-inner-brow: left/right within 10 %", rel(eib_l, eib_r) < 0.10,
          f"R {eib_r:.1f} px  L {eib_l:.1f} px")
    # vertical distances cannot tell the sides apart, 3-D ones can: each brow to its OWN upper
    # lid is symmetric, while a brow measured to the opposite lid (a swapped index set) is not
    d3_r = np.linalg.norm(p3[list(fg.R_BROW)].mean(0) - p3[fg.R_UPPER_LID])
    d3_l = np.linalg.norm(p3[list(fg.L_BROW)].mean(0) - p3[fg.L_UPPER_LID])
    d3_x = np.linalg.norm(p3[list(fg.R_BROW)].mean(0) - p3[fg.L_UPPER_LID])
    check("per-side brow-to-own-lid (3-D): left/right within 10 %", rel(d3_l, d3_r) < 0.10,
          f"R {d3_r:.1f} px  L {d3_l:.1f} px")
    check("  (control: a brow measured to the OPPOSITE lid is > 2× as far — a side swap shows)",
          d3_x > 2 * max(d3_r, d3_l), f"{d3_x:.1f} px")

    # ── head-pose sign conventions ──
    ok_rt = True
    for yaw, pitch, roll in ((20, 0, 0), (0, 15, 0), (0, 0, 10), (-25, 12, -8), (7, -9, 4)):
        got = fg._euler_deg(_rot(yaw, pitch, roll))
        ok_rt = ok_rt and all(abs(a - b) < 1e-6 for a, b in zip(got, (yaw, pitch, roll)))
    check("Euler extraction round-trips R = Rz(roll)·Ry(yaw)·Rx(pitch) (signs pinned)", ok_rt)
    r_mat = fg._head_rotation(res.facial_transformation_matrixes[0])
    yaw_s, pitch_s, roll_s = fg._euler_deg(r_mat)
    nose_off = p[1, 0] - mid_x       # landmark 1 = nose tip; > 0 = right of the eye midpoint in the image
    check("yaw sign matches the nose-tip offset (yaw > 0 ⇔ nose right of mid-eyes in the image)",
          np.sign(yaw_s) == np.sign(nose_off) and abs(nose_off) > 1, f"yaw {yaw_s:+.1f}°, nose {nose_off:+.1f} px")
    canon = _canonical_mesh()
    if canon is None or len(canon) < 468:
        check("canonical mesh decoded from the pinned .task", False, "layout not as expected")
    else:
        det = (p3[:468] * fg._TO_CAMERA)
        r_k = _kabsch(canon[:468], det)
        ang = _angle_deg(r_k, r_mat)
        check("transformation-matrix rotation agrees with a Kabsch fit of the canonical mesh (< 6°)",
              ang < 6, f"{ang:.2f}°")
        ky = fg._euler_deg(r_k)[0]
        check("  … and both give the same yaw sign", np.sign(ky) == np.sign(yaw_s), f"Kabsch yaw {ky:+.1f}°")

    # ── sample face → metrics present + plausible ──
    before = img.copy()
    m = fg.frame_metrics(lm, img)
    check("sample face detected", m is not None)
    if m is None:
        print("\nRESULT: FAIL ❌")
        return 1
    check("input frame not modified (OpenFace sees the identical frame)", np.array_equal(img, before))
    print("  per-frame: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()))
    check("all per-frame keys present, all finite floats",
          set(m) == FRAME_KEYS and all(isinstance(v, float) and np.isfinite(v) for v in m.values()))
    check("blendshapes in [0, 1]", all(0.0 <= m[k] <= 1.0 for k in fg.BLENDSHAPES))
    check("eye_open == 1 − mean(eyeBlink) and in [0, 1]",
          abs(m["eye_open"] - (1 - (m["eyeBlinkLeft"] + m["eyeBlinkRight"]) / 2)) < 1e-12 and 0 <= m["eye_open"] <= 1)
    check("inner-brow distance plausible (0.3–0.7 IOD)", 0.3 < m["inner_brow_dist_iod"] < 0.7, f"{m['inner_brow_dist_iod']:.3f}")
    check("brow-to-lid distance plausible (0.15–0.45 IOD)", 0.15 < m["brow_eye_dist_iod"] < 0.45, f"{m['brow_eye_dist_iod']:.3f}")
    check("near-frontal pose (|yaw|, |pitch|, |roll| < 15°)",
          max(abs(m["head_yaw"]), abs(m["head_pitch"]), abs(m["head_roll"])) < 15)
    check("smiling sample → low brow lowering (mean browDown < 0.3)", (m["browDownLeft"] + m["browDownRight"]) / 2 < 0.3)

    # ── L/R symmetry + pose signs: mirrored sample ──
    mm = fg.frame_metrics(lm, cv2.flip(img, 1))
    check("mirror: face detected", mm is not None)
    if mm is not None:
        # Mirroring negates yaw and roll (so their signs flip whenever they are clearly non-zero; the
        # sample face is near-frontal, yaw ≈ 0, where a sign test alone would be a coin toss).
        check("mirror: yaw and roll negate (±2°), pitch keeps it (±3°)",
              abs(mm["head_yaw"] + m["head_yaw"]) < 2 and abs(mm["head_roll"] + m["head_roll"]) < 2
              and abs(mm["head_pitch"] - m["head_pitch"]) < 3, f"yaw {m['head_yaw']:+.1f}→{mm['head_yaw']:+.1f}  roll {m['head_roll']:+.1f}→{mm['head_roll']:+.1f}")
        # Absolute, in IOD units: a relative band would tighten for a face whose brow sits close to the lid.
        check("mirror: IOD-normalised geometry within 0.015 IOD",
              abs(mm["inner_brow_dist_iod"] - m["inner_brow_dist_iod"]) < 0.015
              and abs(mm["brow_eye_dist_iod"] - m["brow_eye_dist_iod"]) < 0.015,
              f"{m['inner_brow_dist_iod']:.4f}→{mm['inner_brow_dist_iod']:.4f}  {m['brow_eye_dist_iod']:.4f}→{mm['brow_eye_dist_iod']:.4f}")

    # ── in-plane tilt: roll tracks it; head-frame geometry stays put ──
    for deg in (15, -15):
        mr = fg.frame_metrics(lm, rotate(img, deg))
        ok = mr is not None
        d_roll = (mr["head_roll"] - m["head_roll"]) if ok else float("nan")
        check(f"tilt {deg:+d}° (ccw +): roll changes by {deg:+d}±4°", ok and abs(d_roll - deg) < 4, f"Δroll={d_roll:+.1f}")
        check(f"tilt {deg:+d}°: inner-brow and brow-to-lid (head-frame) within 7 %",
              ok and rel(mr["inner_brow_dist_iod"], m["inner_brow_dist_iod"]) < 0.07
              and rel(mr["brow_eye_dist_iod"], m["brow_eye_dist_iod"]) < 0.07,
              f"{mr['inner_brow_dist_iod']:.4f} / {mr['brow_eye_dist_iod']:.4f}" if ok else "")

    # ── no face → None ──
    grey = np.full((480, 640, 3), 128, np.uint8)
    check("plain grey frame → None", fg.frame_metrics(lm, grey) is None)

    class _NaNLandmarker:  # the real result, with one blendshape score turned into NaN
        def detect(self, image):
            r = lm.detect(image)
            for c in r.face_blendshapes[0]:
                if c.category_name == "browInnerUp":
                    c.score = float("nan")
            return r
    check("a NaN from the model → None (counted as a no-face frame, never NaN in JSON)",
          fg.frame_metrics(_NaNLandmarker(), img) is None)
    check("summary rounding maps NaN/Inf to None", fg._r(float("nan")) is None and fg._r(float("inf")) is None)
    check("grayscale (2-D) and BGRA frames accepted",
          fg.frame_metrics(lm, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) is not None
          and fg.frame_metrics(lm, cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)) is not None)

    # ── determinism ──
    m2 = fg.frame_metrics(lm, img)
    lm_b = fg.load_landmarker()
    m3 = fg.frame_metrics(lm_b, img)
    lm_b.close()
    check("two runs bit-identical (same landmarker)", m2 == m)
    check("fresh landmarker bit-identical", m3 == m)
    frames = [m, None, fg.frame_metrics(lm, rotate(img, 10))]
    s1, s2 = fg.summarize(frames, 3), fg.summarize([dict(f) if f else None for f in frames], 3)
    check("summaries identical", json.dumps(s1, sort_keys=True) == json.dumps(s2, sort_keys=True))

    # ── summarize ──
    print("  summary: " + "  ".join(f"{k}={v}" for k, v in s1.items()))
    diff = sorted(set(s1) ^ set(SUMMARY_KEYS))
    check("summary key set exact (== fg.SUMMARY_KEYS)", list(s1) == SUMMARY_KEYS == list(fg.SUMMARY_KEYS),
          f"differs: {diff}" if diff else "")
    nums = {k: v for k, v in s1.items() if k not in ("mp_model", "mp_version")}
    check("numbers only (mp_model/mp_version the only strings)",
          all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in nums.values()))
    check("floats rounded to 4 dp", all(round(v, 4) == v for v in nums.values() if isinstance(v, float)))
    check("mp_n_frames=2, mp_n_sampled=3, mp_detect_rate=0.6667 (None entry = no-face frame)",
          s1["mp_n_frames"] == 2 and s1["mp_n_sampled"] == 3 and s1["mp_detect_rate"] == 0.6667)
    check("mp_brow_down = mean of L/R browDown",
          abs(s1["mp_brow_down"] - np.mean([(f["browDownLeft"] + f["browDownRight"]) / 2 for f in frames if f])) < 1e-4)
    check("mp_model / mp_version", s1["mp_model"] == "face_landmarker float16 v1" and s1["mp_version"] == "0.10.35")
    one = fg.summarize([m], 1)
    check("single frame → SD 0.0, median == mean",
          all(one[f"mp_{k}_sd"] == 0.0 and one[f"mp_{k}_median"] == one[f"mp_{k}"] for k in fg.BROW_METRICS))
    e = fg.summarize([], 20)
    check("summarize([], 20): same keys, metrics None, n=0, rate 0.0",
          list(e) == SUMMARY_KEYS and e["mp_n_frames"] == 0 and e["mp_detect_rate"] == 0.0
          and all(e[k] is None for k in SUMMARY_KEYS
                  if k not in ("mp_n_frames", "mp_n_sampled", "mp_detect_rate", "mp_model", "mp_version")))
    e0 = fg.summarize([], 0)
    check("summarize([], 0) — no division by zero, JSON-serialisable",
          e0["mp_detect_rate"] == 0.0 and json.loads(json.dumps(e0)) == e0)

    # ── checksum guard + fail-soft collector ──
    with tempfile.TemporaryDirectory() as td:
        bogus = Path(td) / "face_landmarker.task"
        bogus.write_bytes(b"not a model")
        try:
            fg.load_landmarker(bogus)
            refused = False
        except ValueError:
            refused = True
        check("wrong model file refused (checksum)", refused)
        missing = fg.BrowCollector(Path(td) / "nope" / "face_landmarker.task")
        missing.add(img)
        ms = missing.summary()
        check("BrowCollector without model → the FIXED key set, all None, + mp_error (type only)",
              list(ms) == SUMMARY_KEYS + ["mp_error"] and ms["mp_error"] == "FileNotFoundError"
              and all(ms[k] is None for k in SUMMARY_KEYS))
        check("  … no path leak", td not in json.dumps(ms) and "nope" not in json.dumps(ms))
        check("failure_summary(): fixed keys, all None", fg.failure_summary("X") == {**{k: None for k in SUMMARY_KEYS}, "mp_error": "X"})
    col = fg.BrowCollector()
    for f in (img, grey):
        col.add(f)
    col.close()
    cs = col.summary()  # after close()
    check("BrowCollector (summary after close) == summarize on the same frames", cs == fg.summarize([m, None], 2))
    # one frame that raises (a float frame → frame_metrics' ValueError) among good ones: NOT a failure
    col = fg.BrowCollector()
    col.add(img, i=0)
    col.add(img.astype(np.float32), i=5)
    col.add(grey, i=10)
    col.close()
    ps = col.summary()
    check("one frame that raises → no mp_error (the other frames' values stand), mp_frame_errors = 1",
          "mp_error" not in ps and ps.get("mp_frame_errors") == 1
          and {k: v for k, v in ps.items() if k != "mp_frame_errors"} == fg.summarize([m, None, None], 3))
    check("  … that frame's record is a no-face record",
          [r["i"] for r in col.frame_records()] == [0, 5, 10]
          and all(v is None for k, v in col.frame_records()[1].items() if k != "i"))
    # every frame raises: nothing could be read — a genuine failure, mp_error kept as before
    col = fg.BrowCollector()
    for k in range(3):
        col.add(img.astype(np.float32), i=k)
    col.close()
    fs = col.summary()
    check("every frame raises → mp_error = the exception type (as before) + mp_frame_errors = 3, no values",
          fs.get("mp_error") == "ValueError" and fs.get("mp_frame_errors") == 3
          and fs["mp_n_frames"] == 0 and fs["mp_brow_down"] is None)
    col = fg.BrowCollector()
    col.add(img, i=0)
    col.add(grey, i=7)
    col.close()
    recs = col.frame_records()
    check("per-frame records: one per indexed frame, fixed keys, 5 dp, None where no face",
          [r["i"] for r in recs] == [0, 7] and all(list(r) == ["i", *fg.FRAME_RECORD_KEYS] for r in recs)
          and all(isinstance(v, float) and round(v, 5) == v for k, v in recs[0].items() if k != "i")
          and all(v is None for k, v in recs[1].items() if k != "i"))
    check("per-frame record = the frame's metrics (brow_down = mean L/R browDown)",
          abs(recs[0]["mp_brow_down"] - (m["browDownLeft"] + m["browDownRight"]) / 2) < 1e-5
          and abs(recs[0]["mp_head_yaw"] - m["head_yaw"]) < 1e-5)

    # ── a clip: analyze_video samples EXACTLY face_bridge's frames (its own stride) ──
    import face_bridge
    with tempfile.TemporaryDirectory() as td:
        clip = Path(td) / "clip.avi"
        vw = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 30, (img.shape[1], img.shape[0]))
        n_written = 90
        for k in range(n_written):   # 15 face frames, 15 grey frames, repeated
            vw.write(img if (k // 15) % 2 == 0 else np.full_like(img, 128))
        vw.release()
        stride = face_bridge._skip_frames(clip)
        sampled = list(range(0, n_written, stride))
        res = fg.analyze_video(clip)
        mp_s, mp_f = res["mp"], res["mp_frames"]
        check("analyze_video: mp_n_sampled == the frames face_bridge samples (same stride)",
              mp_s["mp_n_sampled"] == len(sampled) and stride > 1, f"stride {stride}, sampled {len(sampled)}")
        check("analyze_video: one record per sampled frame, i = the stride-sampled indices",
              [r["i"] for r in mp_f] == sampled)
        want_face = [i for i in sampled if (i // 15) % 2 == 0]
        check("analyze_video: a face exactly on the face frames, None on the grey ones",
              [r["i"] for r in mp_f if r["mp_brow_down"] is not None] == want_face
              and mp_s["mp_n_frames"] == len(want_face))
        check("analyze_video: stride is face_bridge._skip_frames (one definition, not a copy)",
              "from face_bridge import _skip_frames" in Path(fg.__file__).read_text(encoding="utf-8")
              and not hasattr(fg, "_skip_frames"))
        out = Path(td) / "mp.json"
        r = subprocess.run([sys.executable, str(HERE / "face_geometry.py"), "--video", str(clip), "--out", str(out)],
                           capture_output=True, text=True, timeout=300, cwd=str(HERE))
        raw = out.read_text(encoding="utf-8") if out.exists() else ""
        try:
            parsed = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        except ValueError:
            parsed = None
        check("--video --out: exit 0, strict JSON (no NaN/Infinity), same result as analyze_video",
              r.returncode == 0 and parsed == json.loads(json.dumps(res)), (r.stderr or "")[-200:])
        check("--video --out: no path in the output", str(td) not in raw and str(clip) not in raw)
        bad = fg.analyze_video(Path(td) / "missing.mp4")
        check("analyze_video on an unreadable clip → fixed keys + mp_error, no raise",
              list(bad["mp"]) == SUMMARY_KEYS + ["mp_error"] and bad["mp_frames"] == [])

    lm.close()
    ok = all(results)
    print(f"\n{sum(results)}/{len(results)} checks passed")
    print("RESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
