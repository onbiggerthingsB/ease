"""MediaPipe Face Landmarker brow geometry → per-frame metrics + per-clip summary (.venv-face).

EXPLORATORY and never tallied: a second, independent read of the brow / corrugator region (the
area OpenFace's AU04 covers) — MediaPipe blendshape coefficients plus landmark geometry
normalised by inter-ocular distance, with head pose for quality control. It never changes an
existing face value: it only adds new, `mp_`-prefixed keys.

HOW THE APP RUNS IT — in its OWN .venv-face subprocess, after face_bridge.py (OpenFace) has
finished and its values are already safe in the app:

    .venv-face/bin/python face_geometry.py --video clip.mp4 --out mp.json

analyze_video() decodes the clip with OpenCV and keeps EXACTLY the frames face_bridge samples:
the stride comes from face_bridge._skip_frames itself (one definition, imported, not copied)
and the loop is the same "every stride-th decoded frame" loop, so MediaPipe sees the same
pixels OpenFace saw. A MediaPipe failure — even a native crash that kills this process — can
therefore never cost the OpenFace values; app.py records `mp_error` and keeps the fixed mp_*
key set with None values. The --out JSON holds numbers only (no NaN/Inf, no paths):
    {"mp": {<SUMMARY_KEYS>, maybe "mp_frame_errors", maybe "mp_error"},
     "mp_frames": [{"i", <FRAME_RECORD_KEYS>}, ...]}

Library use:
    from face_geometry import load_landmarker, frame_metrics, summarize
    lm = load_landmarker()                       # weights_mp/face_landmarker.task (SHA-256 checked)
    per_frame = [frame_metrics(lm, bgr) for bgr in sampled_frames]   # None = no face in that frame
    out.update(summarize(per_frame, n_attempted=len(sampled_frames)))
or fail-soft (never raises): geo = BrowCollector(); geo.add(bgr, i) per frame; geo.summary().

MODEL — face_landmarker.task, float16, version 1 (pinned; NOT 'latest'), from Google's official
MediaPipe model storage:
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
    SHA-256 64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff · 3,758,596 bytes
The bundle = BlazeFace short-range detector + Face Mesh V2 (478 landmarks) + Blendshape V2
(52 coefficients). It ships in the migration bundle under weights_mp/ and is listed in
weights.sha256, so verify_install.py hash-checks it like the OpenFace weights.
Licence: Apache License 2.0 per each model card, linked from
https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker :
    https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf
    https://storage.googleapis.com/mediapipe-assets/Model%20Card%20MediaPipe%20Face%20Mesh%20V2.pdf
    https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Blendshape%20V2.pdf
Fetch it with `python face_geometry.py --download`. load_landmarker() refuses any other file
(checksum) so `mp_model` can never mislabel the weights. Library: mediapipe==0.10.35 (Apache-2.0).
Task options: IMAGE mode, num_faces=1, CPU delegate, detection/presence confidence 0.5,
blendshapes + facial transformation matrix on.

LANDMARK INDICES (Face Mesh canonical model; "left"/"right" = the SUBJECT's, so in a
non-mirrored frame the subject's right eye is on the image's left). Source: MediaPipe's own
connection sets FaceLandmarksConnections.FACE_LANDMARKS_{RIGHT,LEFT}_{EYE,EYEBROW} in
mediapipe/tasks/python/vision/face_landmarker.py (same lists as the legacy
mediapipe/python/solutions/face_mesh_connections.py), indices drawn on the canonical model map
https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model_uv_visualization.png
(test_face_geometry.py asserts every index below is in those sets):
    eye corners (outer, inner)   right 33, 133          left 263, 362
    upper-eyelid midpoint        right 159              left 386     (middle of the 7 upper-lid points)
    eyebrow, upper contour       right 70 63 105 66 107  left 300 293 334 296 336   (outer → inner)
    eyebrow, lower contour       right 46 53 52 65 55    left 276 283 282 295 285   (outer → inner)
    eye centre  = midpoint of the two corners (NOT the iris — the iris moves with gaze)
    inner brow  = mean of the inner ends of the two brow contours: right (107, 55), left (336, 285)
    mid-brow    = centroid of the 10 brow contour points of that side
Checked on samples/sample_face.jpg (near-frontal): upper contour sits above the lower one,
33/133 on the image's left, left/right brow-to-lid distances agree within 1 % (0.264 vs 0.263
IOD), the ratios are plausible (inner-brow ≈ 0.45 IOD, brow-to-lid ≈ 0.26 IOD), and the pose
is near-frontal (yaw −7°, pitch 3°, roll 2°).

PER-FRAME METRICS (frame_metrics): the nine blendshape scores browDownLeft, browDownRight,
browInnerUp, browOuterUpLeft, browOuterUpRight, eyeBlinkLeft, eyeBlinkRight, eyeSquintLeft,
eyeSquintRight (0–1; Left/Right exactly as MediaPipe names them — the summary only uses L/R
means, so the per-side convention never matters there), plus
    inner_brow_dist_iod = |inner brow L − inner brow R| / IOD      (corrugator pulls them together → smaller)
    brow_eye_dist_iod   = mean over L/R of the vertical distance mid-brow → upper-eyelid midpoint,
                          / IOD                                     (brow lowering → smaller)
    eye_open            = 1 − mean(eyeBlinkLeft, eyeBlinkRight)
    head_yaw, head_pitch, head_roll  (degrees, from the facial transformation matrix)
IOD = 3-D distance between the two eye centres. Landmarks are taken in pixel units
(x·W, y·H, z·W — MediaPipe's z uses roughly the x scale), so non-square frames are handled.
"Vertical" is the HEAD's own up axis (the rotation of the transformation matrix), not the
image's, so in-plane tilt doesn't shrink it (±15° tilt: within 6 %, ≈ landmark jitter; plain
image-y would lose ~17 % at 25°); turns and nods are only partly compensated (2-D landmarks +
predicted depth), so keep the mp_head_* means as covariates / QC. Note: brow_eye_dist_iod is
measured to the upper lid, so lid aperture also moves it — read it together with eye_open.

HEAD POSE: rotation R of the facial transformation matrix (canonical face → camera, OpenGL
axes: x right, y up, z toward the camera), Tait–Bryan R = Rz(roll)·Ry(yaw)·Rx(pitch):
    yaw = asin(−R[2,0]), pitch = atan2(R[2,1], R[2,2]), roll = atan2(R[1,0], R[0,0]).
0/0/0 = facing the camera. Signs (non-mirrored frame), checked on mirrored / rotated /
perspective-tilted copies of the sample face:
    yaw   > 0  face turned toward the subject's LEFT (image right); the sample is −7°, nose left of mid-eyes
    pitch > 0  looking DOWN (top of the head toward the camera); tilting the top of the image
               plane away from the camera (≈ chin up) lowered it
    roll  > 0  head tilted counter-clockwise on screen (toward the subject's right shoulder);
               rotating the frame ±15° moves roll by ±15 ± 0.2°
A horizontal mirror flips yaw and roll and keeps pitch (asserted in test_face_geometry.py).

SUMMARY (summarize; all keys prefixed mp_, floats rounded to 4 dp, numbers only):
    mp_brow_down (mean of L/R browDown), mp_brow_inner_up, mp_inner_brow_dist_iod,
    mp_brow_eye_dist_iod, mp_eye_open, mp_head_yaw, mp_head_pitch, mp_head_roll  (means over
    face frames); for the four brow metrics also _median and _sd (population SD, like
    face_bridge's duchenne_std; 0.0 for a single frame); mp_n_frames; mp_n_sampled (frames
    attempted — equals face_bridge's n_sampled on the same clip); mp_detect_rate (= face
    frames / n_attempted); mp_model ("face_landmarker float16 v1"); mp_version (mediapipe).
The key set (SUMMARY_KEYS) never changes: with no face frame the metric keys are None, and if
the model or library cannot load, EVERY key is None and `mp_error` names the exception type.
A frame whose metrics are not all finite counts as a no-face frame (NaN/Inf never reach JSON).
A frame that RAISES counts as a no-face frame too, and BrowCollector adds `mp_frame_errors`
(how many did; only when > 0) next to the other frames' values — no `mp_error`, unless every
frame raised (a real failure, named by the first frame's exception type as before).

PER-FRAME RECORDS (BrowCollector.frame_records; app.py merges them by frame index `i` into
face["frames"], the OpenFace per-frame table): FRAME_RECORD_KEYS, rounded to 5 dp like the
OpenFace records, None when MediaPipe found no face in that frame.

DETERMINISM: IMAGE mode keeps no state between frames and runs on the CPU delegate, so the
same frame gives bit-identical output (tested: same landmarker twice, and a fresh one).

Run:  .venv-face/bin/python face_geometry.py --download        (fetch + verify the model)
      .venv-face/bin/python face_geometry.py --image samples/sample_face.jpg
      .venv-face/bin/python face_geometry.py --video clip.mp4 --out mp.json   (what app.py runs)
"""

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
MODEL_SIZE = 3_758_596
MODEL_LABEL = "face_landmarker float16 v1"
DEFAULT_MODEL = HERE / "weights_mp" / "face_landmarker.task"
NDIGITS = 4

# Face Mesh canonical indices — see the module docstring for the source.
R_EYE_CORNERS, L_EYE_CORNERS = (33, 133), (263, 362)
R_UPPER_LID, L_UPPER_LID = 159, 386
R_BROW = (70, 63, 105, 66, 107, 46, 53, 52, 65, 55)
L_BROW = (300, 293, 334, 296, 336, 276, 283, 282, 295, 285)
R_INNER_BROW, L_INNER_BROW = (107, 55), (336, 285)

BLENDSHAPES = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
               "browOuterUpRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft",
               "eyeSquintRight")
GEOMETRY = ("inner_brow_dist_iod", "brow_eye_dist_iod", "eye_open",
            "head_yaw", "head_pitch", "head_roll")
BROW_METRICS = ("brow_down", "brow_inner_up", "inner_brow_dist_iod", "brow_eye_dist_iod")
MEAN_METRICS = BROW_METRICS + ("eye_open", "head_yaw", "head_pitch", "head_roll")
# The per-clip summary's FIXED key set (app.py imports it for the failure dict + CSV columns).
SUMMARY_KEYS = (tuple(f"mp_{k}" for k in MEAN_METRICS)
                + tuple(f"mp_{k}_{s}" for k in BROW_METRICS for s in ("median", "sd"))
                + ("mp_n_frames", "mp_n_sampled", "mp_detect_rate", "mp_model", "mp_version"))
# Per-frame record keys merged into face["frames"] (besides the frame index "i").
FRAME_RECORD_KEYS = tuple(f"mp_{k}" for k in MEAN_METRICS)

# landmark space (x right, y DOWN, z AWAY from camera) → OpenGL camera axes (y up, z toward camera)
_TO_CAMERA = np.array([1.0, -1.0, -1.0])


def load_landmarker(model_path=None, verify: bool = True):
    """FaceLandmarker (IMAGE mode, 1 face, blendshapes + transformation matrix, CPU).
    The model is read as bytes (no path handed to the C++ side, so non-ASCII Windows paths are
    fine) and, by default, must match the pinned float16 v1 checksum."""
    path = Path(model_path) if model_path else DEFAULT_MODEL
    data = path.read_bytes()
    if verify and hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError(f"face_landmarker.task checksum mismatch (expected {MODEL_LABEL})")
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode
    opts = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=data, delegate=BaseOptions.Delegate.CPU),
        running_mode=RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    landmarker = FaceLandmarker.create_from_options(opts)
    landmarker._ease_model_bytes = data  # keep the buffer alive as long as the landmarker
    return landmarker


def _to_rgb(bgr) -> np.ndarray:
    """New contiguous uint8 RGB array; the caller's frame is never modified."""
    a = np.asarray(bgr)
    if a.dtype != np.uint8:
        raise ValueError(f"expected a uint8 frame, got {a.dtype}")
    if a.ndim == 2:
        return np.ascontiguousarray(cv2.cvtColor(a, cv2.COLOR_GRAY2RGB))
    if a.ndim == 3 and a.shape[2] == 4:
        return np.ascontiguousarray(cv2.cvtColor(a, cv2.COLOR_BGRA2RGB))
    if a.ndim == 3 and a.shape[2] == 3:
        return np.ascontiguousarray(cv2.cvtColor(a, cv2.COLOR_BGR2RGB))
    raise ValueError(f"unsupported frame shape {a.shape}")


def _head_rotation(matrix) -> np.ndarray:
    """Pure rotation from the 4×4 facial transformation matrix (SVD strips any scale)."""
    m = np.asarray(matrix, dtype=np.float64).reshape(4, 4)[:3, :3]
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:  # never expected; keep it a proper rotation
        u[:, -1] *= -1
        r = u @ vt
    return r


def _euler_deg(r: np.ndarray) -> tuple[float, float, float]:
    """(yaw, pitch, roll) in degrees for R = Rz(roll)·Ry(yaw)·Rx(pitch)."""
    yaw = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    pitch = math.atan2(r[2, 1], r[2, 2])
    roll = math.atan2(r[1, 0], r[0, 0])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def frame_metrics(landmarker, bgr) -> dict | None:
    """One BGR frame → per-frame brow/eye/pose metrics (floats, unrounded), or None when no
    face (or no usable blendshapes / matrix) is found."""
    import mediapipe as mp
    rgb = _to_rgb(bgr)
    h, w = rgb.shape[:2]
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks or not res.face_blendshapes or not res.facial_transformation_matrixes:
        return None
    lms = res.face_landmarks[0]
    pts = np.array([(p.x * w, p.y * h, p.z * w) for p in lms], dtype=np.float64)
    scores = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
    if not all(k in scores for k in BLENDSHAPES):
        return None

    r = _head_rotation(res.facial_transformation_matrixes[0])
    head = (pts * _TO_CAMERA) @ r  # rows in the head frame: x lateral, y UP, z out of the face

    eye_r = pts[list(R_EYE_CORNERS)].mean(axis=0)
    eye_l = pts[list(L_EYE_CORNERS)].mean(axis=0)
    iod = float(np.linalg.norm(eye_l - eye_r))
    if not iod > 0:
        return None
    inner = float(np.linalg.norm(pts[list(L_INNER_BROW)].mean(axis=0)
                                 - pts[list(R_INNER_BROW)].mean(axis=0)))
    # head-frame vertical distance mid-brow (centroid) → upper-lid midpoint, brow above = positive
    be_r = float(head[list(R_BROW), 1].mean() - head[R_UPPER_LID, 1])
    be_l = float(head[list(L_BROW), 1].mean() - head[L_UPPER_LID, 1])
    yaw, pitch, roll = _euler_deg(r)

    out = {k: scores[k] for k in BLENDSHAPES}
    out["inner_brow_dist_iod"] = inner / iod
    out["brow_eye_dist_iod"] = (be_r + be_l) / 2 / iod
    out["eye_open"] = 1.0 - (scores["eyeBlinkLeft"] + scores["eyeBlinkRight"]) / 2
    out["head_yaw"], out["head_pitch"], out["head_roll"] = yaw, pitch, roll
    if not all(math.isfinite(v) for v in out.values()):
        return None  # a NaN/Inf from the model (score or degenerate matrix) = no usable face
    return out


def _r(x, ndigits=NDIGITS):
    """Rounded float, or None when not finite (defensive: NaN/Inf never reach the JSON)."""
    v = float(x)
    return round(v, ndigits) + 0.0 if math.isfinite(v) else None  # + 0.0 turns -0.0 into 0.0


def _mp_version() -> str:
    try:
        from importlib.metadata import version
        return version("mediapipe")
    except Exception:  # noqa: BLE001
        return "unknown"


def summarize(frames: list, n_attempted: int) -> dict:
    """Per-frame dicts (None entries = no-face frames, ignored) → the mp_ per-clip summary.
    Same key set whatever the input; metric values are None when no frame had a face."""
    good = [f for f in frames if f]
    n = len(good)
    series = {
        "brow_down": [(f["browDownLeft"] + f["browDownRight"]) / 2 for f in good],
        "brow_inner_up": [f["browInnerUp"] for f in good],
        **{k: [f[k] for f in good] for k in GEOMETRY},
    }
    out = {}
    for k in MEAN_METRICS:
        out[f"mp_{k}"] = _r(np.mean(series[k])) if n else None
    for k in BROW_METRICS:
        out[f"mp_{k}_median"] = _r(np.median(series[k])) if n else None
        out[f"mp_{k}_sd"] = _r(np.std(series[k])) if n else None
    out["mp_n_frames"] = n
    out["mp_n_sampled"] = int(n_attempted or 0)
    out["mp_detect_rate"] = _r(min(1.0, n / n_attempted)) if n_attempted and n_attempted > 0 else 0.0
    out["mp_model"] = MODEL_LABEL
    out["mp_version"] = _mp_version()
    return out


def failure_summary(error: str) -> dict:
    """The fixed mp_* key set with every value None, plus `mp_error` (an exception TYPE name or
    a short reason — never a path). Same keys as a successful summary, so a failed MediaPipe
    pass and a no-face clip have the same schema downstream."""
    return {**{k: None for k in SUMMARY_KEYS}, "mp_error": str(error or "unavailable")[:80]}


def _frame_record(i, m) -> dict:
    """One per-frame record for face["frames"]: the frame index + FRAME_RECORD_KEYS (5 dp)."""
    vals = {}
    if m is not None:
        vals = {"mp_brow_down": (m["browDownLeft"] + m["browDownRight"]) / 2,
                "mp_brow_inner_up": m["browInnerUp"],
                **{f"mp_{k}": m[k] for k in GEOMETRY}}
    return {"i": int(i), **{k: (None if vals.get(k) is None else _r(vals[k], 5))
                            for k in FRAME_RECORD_KEYS}}


class BrowCollector:
    """Fail-soft per-clip accumulator: never raises, never touches the frame. If the
    model/library is missing, summary() still returns the fixed key set (with `mp_error`, an
    exception TYPE name only — no paths/usernames in outputs). A frame that raises counts as an
    attempted no-face frame and in `mp_frame_errors` (only present when > 0); the other frames'
    values stand. `mp_error` is reserved for a real failure — no model, or EVERY frame raised (then
    it names the first frame's exception type, as before). summary() may be called before or
    after close()."""

    def __init__(self, model_path=None):
        self.frames, self.records, self.n_attempted, self.error = [], [], 0, None
        self.frame_errors, self._frame_error = 0, None  # frames that raised; first exception type
        try:
            self._lm = load_landmarker(model_path)
        except Exception as e:  # noqa: BLE001
            self._lm, self.error = None, type(e).__name__
        self._loaded = self._lm is not None

    def add(self, bgr, i=None) -> None:
        """Analyze one sampled frame. `i` (its decoded-frame index) adds a per-frame record."""
        if self._lm is None:
            return
        self.n_attempted += 1
        try:
            m = frame_metrics(self._lm, bgr)
        except Exception as e:  # noqa: BLE001 — a bad frame counts as attempted, no face
            self.frame_errors += 1
            self._frame_error = self._frame_error or type(e).__name__
            m = None
        if m is not None:
            self.frames.append(m)
        if i is not None:
            self.records.append(_frame_record(i, m))

    def frame_records(self) -> list:
        """[{"i", mp_*…}] for every sampled frame added with an index (None = no face there)."""
        return list(self.records) if self._loaded else []

    def summary(self) -> dict:
        if not self._loaded:
            return failure_summary(self.error)
        try:
            out = summarize(self.frames, self.n_attempted)
        except Exception as e:  # noqa: BLE001
            return failure_summary(type(e).__name__)
        if self.frame_errors:
            out["mp_frame_errors"] = self.frame_errors
            if self.frame_errors >= self.n_attempted:  # not one frame could be read: a failure
                out["mp_error"] = self._frame_error
        return out

    def close(self) -> None:
        if self._lm is not None:
            try:
                self._lm.close()
            except Exception:  # noqa: BLE001
                pass
            self._lm = None


def analyze_video(video_path, model_path=None) -> dict:
    """MediaPipe over EXACTLY the frames face_bridge samples → {"mp": summary, "mp_frames": [...]}.

    Same stride (face_bridge._skip_frames, imported) and the same loop: every decoded frame is
    read in order and every stride-th one (idx % stride == 0) is analyzed. Never raises."""
    try:
        from face_bridge import _skip_frames  # the ONE stride definition (lazy: no OpenFace load)
        stride = _skip_frames(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"mp": failure_summary("VideoNotOpened"), "mp_frames": []}
        col = BrowCollector(model_path)
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % stride == 0:
                    col.add(frame, i=idx)
                idx += 1
        finally:
            cap.release()
            col.close()
        return {"mp": col.summary(), "mp_frames": col.frame_records()}
    except Exception as e:  # noqa: BLE001 — surface as data, never crash the caller
        return {"mp": failure_summary(type(e).__name__), "mp_frames": []}


def _finite_json(o):
    """Recursively map non-finite floats to None (strict JSON: no NaN/Infinity tokens)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite_json(v) for v in o]
    return o


def download_model(dest=None) -> Path:
    """Fetch the pinned float16 v1 model from Google's MediaPipe storage, verify, write."""
    dest = Path(dest) if dest else DEFAULT_MODEL
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == MODEL_SHA256:
        return dest
    with urllib.request.urlopen(MODEL_URL, timeout=120) as resp:
        data = resp.read()
    if len(data) != MODEL_SIZE or hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError(f"downloaded file does not match {MODEL_LABEL} (size/SHA-256)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def main() -> int:
    ap = argparse.ArgumentParser(description="MediaPipe brow geometry (face_landmarker float16 v1).")
    ap.add_argument("--download", action="store_true", help="fetch + verify the pinned model")
    ap.add_argument("--image", help="print the per-frame metrics for one image (numbers only)")
    ap.add_argument("--model", help="model path (default weights_mp/face_landmarker.task)")
    ap.add_argument("--video", help="analyze the frames face_bridge samples from this clip")
    ap.add_argument("--out", help="with --video: write the JSON result here (numbers only)")
    args = ap.parse_args()
    if args.video:
        if not args.out:
            ap.error("--video needs --out")
        res = analyze_video(args.video, args.model)
        # a file, not stdout, so library log spam can't corrupt the payload (as face_bridge)
        Path(args.out).write_text(json.dumps(_finite_json(res), allow_nan=False), encoding="utf-8")
        return 0
    if args.download:
        download_model(args.model)
        print(f"✓ {MODEL_LABEL} present, SHA-256 verified")
    if args.image:
        img = cv2.imread(str(args.image))
        if img is None:
            print("✗ cannot read the image")
            return 1
        lm = load_landmarker(args.model)
        m = frame_metrics(lm, img)
        lm.close()
        print(json.dumps(None if m is None else {k: _r(v) for k, v in m.items()}, indent=2))
    if not (args.download or args.image or args.video):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
