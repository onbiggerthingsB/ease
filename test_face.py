"""Smoke test for the OpenFace 3.0 face backend (face_bridge.py).

Builds a short video from the bundled smiling sample face, runs the real OpenFace 3.0
pipeline (RetinaFace + MultitaskPredictor) over it, and asserts the AU-only face dict
has the expected keys and sane ranges: a smile → high AU12 lip-corner pull (the sample's
smile raises the cheeks little, so AU06 and the Duchenne mean stay moderate),
near-zero tension (AU1+AU4+AU9), positive face_score.

Also checks the ADDITIVE QC keys (all 8 DISFA-8 AUs, detection rate / confidence, per-frame
spread, gaze, framing, clip provenance) and the per-frame `frames` records: numbers only,
rounded to 5 dp, one per used frame, and consistent with the clip-level values. A second clip
alternates face and blank grey frames, so det_rate is checked away from the trivial 1.0. A few
pure helper checks (timestamp fallback, spread maths) run without the models.

Frame files (frame_io_checks): every sampled frame makes a round trip through a temp JPEG, and on
Windows OpenCV cannot open a folder under a profile such as C:\\Users\\José Ramírez. That is
simulated here (cv2.imwrite / cv2.imread made to fail): not one frame written, or not one read
back, must raise FrameIOError — a backend error in the app — never return None ("no face"); a
clip of grey frames that read fine must still be None; one frame that could not be written is
skipped (never replaced by the previous frame's file) and the rest still measured; and the
bridge's JSON for such a run is an error with no path in it.

Unopenable clip (clip_open_checks): a clip OpenCV cannot open — simulated with a stand-in
cv2.VideoCapture that never opens (as for a path its backend cannot take on Windows), and for
real with a file of junk bytes under a folder named with Á, Í and Ł — or one that opens but
decodes not one frame, must raise ClipOpenError (a backend error in the app), never return None
("no face"); the bridge's JSON for it is an error with no path in it.

Clip length (duration_s, webm_checks): taken from the decoded frames' own timestamps, so a 2 s
clip reads 2 s although the adaptive stride still analyses ~20 frames, and a browser-style .webm
(no duration header, a 1 s gap in its timestamps, an OpenCV frame count of about -2.8e17) reads
its true 6 s — not the 5 s its 150 frames would suggest at 30 fps.

Face box at the picture's edge (edge_checks): every used frame's record carries the box get_face
cropped; the clip-level fractions count every frame the detector found a face in. A stand-in
detector that crops exactly like the installed get_face (img[y1:y2, x1:x2], no clipping) gives
known boxes: past the left or top edge → an empty crop, a frame that is NOT used (silently "no
face" before) but still counted; past the right edge → a clipped crop that is used; a few
pixels from the top → reaches the edge. A real clip whose face is pushed up out of the picture
(the box then hugs the visible part, 1-9 px from the top) must show in face_box_top_frac.

Run:  .venv-face/bin/python test_face.py
(OpenFace 3.0 lives in .venv-face; run weights download first: .venv-face/bin/openface download)
"""

import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

import face_bridge as FB
from face_bridge import AU_ALL, SPREAD_KEYS, _frame_time_s, _skip_frames, _spread, analyze_face_video

HERE = Path(__file__).parent
SAMPLE = HERE / "samples" / "sample_face.jpg"
FPS, N_WRITTEN = 30, 150  # ~5 s fixture
FACE_BLOCK = 15  # partial-face clip: 15 face frames, 15 grey frames, repeated
EXPECT_KEYS = {"AU01", "AU04", "AU06", "AU09", "AU12",
               "duchenne", "tension_au", "face_score", "n_frames", "duchenne_std"}
NEW_KEYS = ({"AU02", "AU25", "AU26", "n_sampled", "det_rate", "det_conf_mean", "det_conf_min",
             "au04_zero_frac", "gaze_yaw_mean", "gaze_pitch_mean", "face_px_mean",
             "clip_fps", "clip_frame_count_reported", "video_backend", "frames",
             "duration_s", "frame_w", "frame_h", "n_detected",
             "face_box_off_frame_frac", "face_box_edge_frac", "face_box_top_frac"}
            | {f"{k}_{s}" for k in SPREAD_KEYS for s in ("median", "sd", "p90")})
FRAME_KEYS = ["i", "t_s", *AU_ALL, "det_conf", "bbox_h", "gaze_yaw", "gaze_pitch", "bbox"]
EDGE_SHIFT_UP_PX = 190  # pushes the sample face's forehead ~78 px out of the top of the picture


class _FakeCap:
    """Stands in for cv2.VideoCapture: reports a fixed CAP_PROP_POS_MSEC."""
    def __init__(self, ms):
        self.ms = ms

    def get(self, prop):
        return self.ms


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _close(a, b, tol=1e-4) -> bool:
    return a is not None and b is not None and abs(a - b) <= tol


def _missing(*a, **k):
    raise AttributeError("not implemented")


def helper_checks() -> list:
    """Pure checks (no models): timestamp source + fallback, spread maths, clip length from the
    decoded timestamps, face-box edge flags."""
    med, sd, p90 = _spread([1.0, 2.0, 3.0, 4.0])
    dur, edge = getattr(FB, "_duration_s", _missing), getattr(FB, "_edge_flags", _missing)

    def safe(fn, *a):
        try:
            return fn(*a)
        except Exception as e:  # noqa: BLE001
            return f"raised {type(e).__name__}"
    cfr = [i / 30 for i in range(150)]
    gap = [i / 30 for i in range(60)] + [i / 30 for i in range(90, 180)]  # a 1 s hole in the clock
    return [
        ("duration_s: 150 frames at 30 fps → 5.0 s (first → last frame + one frame)",
         safe(dur, cfr) == 5.0),
        ("duration_s: a 1 s gap in the timestamps (VFR) → 6.0 s, not 150 / 30 = 5 s",
         safe(dur, gap) == 6.0),
        ("duration_s: frames without a timestamp are left out", safe(dur, [None, 0.0, 1 / 30, 2 / 30]) == 0.1),
        ("duration_s: every frame on the container clock → that clock (5.0 s)",
         safe(dur, [i / 25 for i in range(150)], cfr) == 5.0),
        ("duration_s: no container clock past frame 0 → the i / fps times (5.0 s)",
         safe(dur, cfr, [0.0] + [None] * 149) == 5.0),
        ("duration_s: container clock on some frames only (two clocks mixed) → None, never a short span",
         safe(dur, cfr[:149] + [0.5], cfr[:149] + [None]) is None),
        ("duration_s: unknown → None (no frame / one frame / no timestamps / clock never advances)",
         all(safe(dur, t) is None for t in ([], [0.0], [None, None, None], [0.0, 0.0]))),
        ("edge flags: a face well inside a 600×600 picture → (False, False, False)",
         safe(edge, [206, 112, 395, 355], 600, 600) == (False, False, False)),
        ("edge flags: box hugging the top (y1 = 1 px; forehead cut) → reaches the edge and the top, not past",
         safe(edge, [208, 1, 396, 166], 600, 600) == (False, True, True)),
        ("edge flags: box past the left edge (x1 = -3 → empty crop) → past + edge, not top",
         safe(edge, [-3, 122, 146, 349], 600, 600) == (True, True, False)),
        ("edge flags: box past the bottom (y2 = 619) → past + edge, not top",
         safe(edge, [212, 400, 391, 619], 600, 600) == (True, True, False)),
        ("edge flags: 3 px from the left (inside 5 % of the box width) → edge only",
         safe(edge, [3, 120, 181, 354], 600, 600) == (False, True, False)),
        ("edge flags: 10 px from the left (outside 5 % of the 187 px box width) → none",
         safe(edge, [10, 111, 197, 353], 600, 600) == (False, False, False)),
    ] + [
        ("t_s prefers the container clock (VFR .webm: 1240 ms, not 30/25 = 1.2 s)",
         _close(_frame_time_s(_FakeCap(1240.0), 30, 25.0), 1.24, 1e-9)),
        ("t_s first frame at 0 ms → 0.0", _frame_time_s(_FakeCap(0.0), 0, 25.0) == 0.0),
        ("t_s falls back to i / fps when the backend reports 0 past frame 0",
         _close(_frame_time_s(_FakeCap(0.0), 45, 25.0), 1.8, 1e-9)),
        ("t_s → None when neither clock nor fps is usable",
         _frame_time_s(_FakeCap(float("nan")), 45, None) is None),
        ("spread: median / population sd / linear p90",
         _close(med, 2.5, 1e-12) and _close(sd, 1.25 ** 0.5, 1e-12) and _close(p90, 3.7, 1e-12)),
    ]


def partial_face_checks(img) -> list:
    """A clip where only SOME sampled frames hold a face: FACE_BLOCK frames of the sample face,
    then FACE_BLOCK blank grey frames, repeated. Exercises the n_sampled / det_rate bookkeeping
    (on the static clip every sampled frame is used, so det_rate == 1.0 there trivially) and
    that i / t_s stay right when frames are skipped."""
    h, w = img.shape[:2]
    grey = np.full_like(img, 128)
    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / "partial.mp4"
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for n in range(N_WRITTEN):
            wr.write(img if (n // FACE_BLOCK) % 2 == 0 else grey)
        wr.release()
        stride = _skip_frames(vid)
        face = analyze_face_video(str(vid))
    sampled = list(range(0, N_WRITTEN, stride))
    want_i = [i for i in sampled if (i // FACE_BLOCK) % 2 == 0]  # sampled frames that show the face
    if face is None:
        return [("partial-face clip: face found on the face frames", False)]
    got_i = [r["i"] for r in face["frames"]]
    print(f"\n  partial-face clip: sampled={face['n_sampled']} used={face['n_frames']} "
          f"det_rate={face['det_rate']:.3f} (expect {len(want_i)}/{len(sampled)})")
    return [
        ("partial-face clip: every stride-th frame counted as sampled (face or not)",
         face["n_sampled"] == len(sampled)),
        ("partial-face clip: 0 < det_rate < 1", 0.0 < face["det_rate"] < 1.0),
        ("partial-face clip: det_rate == n_frames / n_sampled",
         _close(face["det_rate"], face["n_frames"] / face["n_sampled"], 1e-12)),
        ("partial-face clip: used frames = exactly the sampled face frames (strict subset of the sample)",
         got_i == want_i and set(got_i) < set(sampled)),
        ("partial-face clip: one record per used frame, t_s == i / fps", len(face["frames"]) == face["n_frames"]
         and all(_close(r["t_s"], r["i"] / FPS, 1e-4) for r in face["frames"])),
    ]


def frame_io_checks(img) -> list:
    """Sampled frames that cannot make the round trip through the temp folder (see the module
    docstring). cv2.imwrite / cv2.imread are patched on the cv2 module itself, which is what
    face_bridge and OpenFace's FaceDetector both call."""
    h, w = img.shape[:2]
    real_write, real_read = cv2.imwrite, cv2.imread
    out = []
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        face_vid, grey_vid = td / "face.mp4", td / "grey.mp4"
        for vid, frame in ((face_vid, img), (grey_vid, np.full_like(img, 128))):
            wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
            for _ in range(60):
                wr.write(frame)
            wr.release()
        ref = analyze_face_video(str(face_vid))
        out.append(("2 s clip: duration_s 2.0 although the adaptive stride still analyses ~20 frames",
                     ref.get("duration_s") == 2.0 and ref["n_frames"] >= 10))

        def run(**patch):
            """analyze_face_video(face clip) with cv2 functions patched → (result, exception)."""
            for k, fn in patch.items():
                setattr(cv2, k, fn)
            try:
                return analyze_face_video(str(face_vid)), None
            except Exception as e:  # noqa: BLE001
                return None, e
            finally:
                cv2.imwrite, cv2.imread = real_write, real_read

        out.append(("grey frames that read fine (no face anywhere) → None ('no face'), not an error",
                    analyze_face_video(str(grey_vid)) is None))
        _, err = run(imwrite=lambda *a, **k: False)
        out.append(("not one frame written (Windows narrow-path OpenCV) → FrameIOError, never None",
                    isinstance(err, FB.FrameIOError)))
        _, err = run(imread=lambda *a, **k: None)
        out.append(("not one frame read back → FrameIOError, never None", isinstance(err, FB.FrameIOError)))
        calls = []

        def second_fails(path, frame, *a, **k):
            calls.append(path)
            return False if len(calls) == 2 else real_write(path, frame, *a, **k)
        got, err = run(imwrite=second_fails)
        out.append(("one frame not written → skipped (not the stale file's face), the rest measured",
                    err is None and isinstance(got, dict) and got["n_sampled"] == ref["n_sampled"]
                    and got["n_frames"] == ref["n_frames"] - 1
                    and [r["i"] for r in got["frames"]] == [r["i"] for r in ref["frames"]][:1]
                    + [r["i"] for r in ref["frames"]][2:]))

        res, argv = td / "bridge.json", sys.argv
        sys.argv = ["face_bridge.py", "--video", str(face_vid), "--out", str(res)]
        cv2.imwrite = lambda *a, **k: False
        try:
            FB.main()
        finally:
            cv2.imwrite, sys.argv = real_write, argv
        face = json.loads(res.read_text(encoding="utf-8"))["face"]
        print(f"\n  bridge JSON when no frame can be written: {face}")
        out.append(("bridge JSON: {'error': 'FrameIOError: …'} (→ 'backend error' in the app), no path in it",
                    isinstance(face, dict) and face.get("error", "").startswith("FrameIOError:")
                    and str(td) not in face["error"] and "f.jpg" not in face["error"]))
    return out


class _NoClipCap:
    """Stands in for cv2.VideoCapture on a clip OpenCV cannot open (isOpened() False), or with
    opens=True on one that opens but decodes no frame (read() → (False, None) at once)."""
    def __init__(self, path, *a, opens=False, **k):
        self.opens = opens

    def isOpened(self):  # noqa: N802 — cv2's name
        return self.opens

    def read(self):
        return False, None

    def get(self, prop):
        return 0.0

    def getBackendName(self):  # noqa: N802 — cv2's name
        return "FAKE"

    def release(self):
        pass


def clip_open_checks() -> list:
    """A clip that cannot be opened (or decodes no frame) is a backend error, never "no face"."""
    real_cap = cv2.VideoCapture
    out = []

    def run(video, cap=None):
        """analyze_face_video(video) with cv2.VideoCapture optionally replaced → (result, exception)."""
        if cap is not None:
            cv2.VideoCapture = cap
        try:
            return analyze_face_video(str(video)), None
        except Exception as e:  # noqa: BLE001
            return None, e
        finally:
            cv2.VideoCapture = real_cap

    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "Profil \u00c1 \u00cd \u0141"
        folder.mkdir()
        junk = folder / "clip.mp4"
        junk.write_bytes(b"not a video at all " * 64)
        got, err = run(folder / "any.mp4", cap=_NoClipCap)
        out.append(("clip cv2.VideoCapture cannot open (simulated, as for a Windows path) → ClipOpenError, never None",
                    got is None and isinstance(err, FB.ClipOpenError)))
        got, err = run(junk)
        out.append(("junk bytes under a folder named with Á Í Ł (real OpenCV) → ClipOpenError, never None",
                    got is None and isinstance(err, FB.ClipOpenError)))
        got, err = run(folder / "any.mp4", cap=lambda p, *a, **k: _NoClipCap(p, opens=True))
        out.append(("clip opens but not one frame decodes → ClipOpenError, never None",
                    got is None and isinstance(err, FB.ClipOpenError)))

        res, argv = Path(td) / "bridge.json", sys.argv
        sys.argv = ["face_bridge.py", "--video", str(junk), "--out", str(res)]
        try:
            FB.main()
        finally:
            sys.argv = argv
        face = json.loads(res.read_text(encoding="utf-8"))["face"]
        print(f"\n  bridge JSON for a clip that cannot be opened: {face}")
        out.append(("bridge JSON: {'error': 'ClipOpenError: …'} (→ 'backend error' in the app), no path in it",
                    isinstance(face, dict) and face.get("error", "").startswith("ClipOpenError:")
                    and td not in face["error"] and "clip.mp4" not in face["error"]
                    and "\u0141" not in face["error"]))
    return out


def webm_checks() -> list:
    """A browser-style .webm (VP8, no duration header, a 1 s hole in its timestamps — a variable
    frame rate), built with ffmpeg like the smoke suite's fixtures: duration_s comes from the
    decoded frames' timestamps, never from the container's frame count."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return [("webm clip: ffmpeg is needed to build it", False)]
    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / "gap.webm"
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-loop", "1", "-framerate", str(FPS),
                        "-i", str(SAMPLE), "-t", "6", "-vf", "scale=240:-2,select='not(between(n,60,89))'",
                        "-fps_mode", "vfr", "-c:v", "libvpx", "-b:v", "300k", "-live", "1", "-f", "webm",
                        str(vid)], check=True)
        face = analyze_face_video(str(vid))
    if not isinstance(face, dict):
        return [("webm clip: a face found", False)]
    print(f"\n  webm clip: OpenCV frame count {face['clip_frame_count_reported']} at {face['clip_fps']:g} fps · "
          f"duration_s {face.get('duration_s')}")
    return [("webm (VFR, 1 s gap, no duration header): duration_s 6.0 s from the timestamps, "
             "not 150 frames / 30 fps = 5 s",
             face.get("duration_s") is not None and abs(face["duration_s"] - 6.0) <= 0.02)]


class _BoxDetector:
    """Stands in for OpenFace's FaceDetector with KNOWN boxes: get_face(path) reads the frame back
    and crops the next box of `boxes` exactly as the installed get_face does (bbox =
    det[:4].astype(int); img[y1:y2, x1:x2], no clipping to the frame)."""
    def __init__(self, boxes):
        self.boxes, self.n = boxes, 0

    def get_face(self, path):
        frame = cv2.imread(path, cv2.IMREAD_COLOR)
        det = np.array([*self.boxes[self.n % len(self.boxes)], 0.99] + [0.0] * 10, dtype=np.float32)
        self.n += 1
        b = det[:4].astype(int)
        return frame[b[1]:b[3], b[0]:b[2]], det[None, :]


def edge_checks(img) -> list:
    """The face box at the picture's edge (see the module docstring)."""
    h, w = img.shape[:2]
    out = []
    # ── known boxes (600×600 sample): 100 frames → stride 5 → 20 sampled, each box 4 times ──
    boxes = ([206, 112, 395, 355],   # inside                          → used
             [-20, 112, 170, 355],   # past the left edge  → empty crop → NOT used
             [206, -10, 395, 240],   # past the top edge   → empty crop → NOT used
             [206, 3, 395, 245],     # 3 px from the top (forehead cut) → used
             [430, 112, 610, 355])   # past the right edge → clipped crop → used
    real_fd = FB._load_models()[0]
    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / "boxes.mp4"
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for _ in range(100):
            wr.write(img)
        wr.release()
        FB._FD = _BoxDetector(boxes)
        try:
            face = analyze_face_video(str(vid))
        finally:
            FB._FD = real_fd
    if not isinstance(face, dict) or "n_detected" not in face:
        return [("known boxes: face dict with the edge keys", False)]
    print(f"\n  known boxes: sampled={face['n_sampled']} detected={face['n_detected']} used={face['n_frames']} "
          f"off-frame={face['face_box_off_frame_frac']} edge={face['face_box_edge_frac']} "
          f"top={face['face_box_top_frac']} · {face['frame_w']}×{face['frame_h']}")
    out += [
        ("known boxes: an empty crop (box past the left / top edge) is not used — but still counted as detected",
         face["n_sampled"] == 20 and face["n_detected"] == 20 and face["n_frames"] == 12),
        ("known boxes: off-frame 12/20 (left, top, right), reaches an edge 16/20, reaches the top 8/20",
         face["face_box_off_frame_frac"] == 0.6 and face["face_box_edge_frac"] == 0.8
         and face["face_box_top_frac"] == 0.4),
        ("known boxes: each used frame's record holds the box get_face cropped",
         [r["bbox"] for r in face["frames"]] == [boxes[0], boxes[3], boxes[4]] * 4),
        ("known boxes: frame_w / frame_h = the picture", (face["frame_w"], face["frame_h"]) == (w, h)),
    ]
    # ── a real clip: the face pushed up out of the picture in the second half ──
    m = np.float32([[1, 0, 0], [0, 1, -EDGE_SHIFT_UP_PX]])
    cut = cv2.warpAffine(img, m, (w, h), borderValue=(128, 128, 128))
    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / "cut.mp4"
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for n in range(N_WRITTEN):
            wr.write(img if n < N_WRITTEN // 2 else cut)
        wr.release()
        stride = _skip_frames(vid)
        face = analyze_face_video(str(vid))
    sampled = list(range(0, N_WRITTEN, stride))
    n_cut = sum(i >= N_WRITTEN // 2 for i in sampled)
    if not isinstance(face, dict) or "face_box_top_frac" not in face:
        return out + [("real clip, forehead cut: face dict with the edge keys", False)]
    recs = face["frames"]
    cut_tops = [r["bbox"][1] for r in recs if r["i"] >= N_WRITTEN // 2]
    au01 = [sum(r["AU01"] for r in recs if (r["i"] >= N_WRITTEN // 2) == c) / max(1, sum(
        (r["i"] >= N_WRITTEN // 2) == c for r in recs)) for c in (False, True)]
    print(f"  real clip, face pushed up {EDGE_SHIFT_UP_PX} px: box tops {cut_tops} · AU01 {au01[0]:.3f} in view → "
          f"{au01[1]:.3f} cut · top={face['face_box_top_frac']:.3f} edge={face['face_box_edge_frac']:.3f}")
    out += [
        ("real clip, forehead cut in half the frames: every sampled frame detected, the cut ones in face_box_top_frac",
         face["n_detected"] == len(sampled)
         and _close(face["face_box_top_frac"], n_cut / len(sampled), 1e-12)
         and _close(face["face_box_edge_frac"], n_cut / len(sampled), 1e-12)),
        ("real clip: the detector's box hugs the visible part (top within 10 px), never far past it",
         bool(cut_tops) and all(-10 <= t <= 10 for t in cut_tops)),
    ]
    return out


def main() -> int:
    ok = True
    img = cv2.imread(str(SAMPLE))
    if img is None:
        print("✗ FAIL: cannot read", SAMPLE)
        return 1
    h, w = img.shape[:2]
    with tempfile.TemporaryDirectory() as td:
        vid = Path(td) / "smile.mp4"
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for _ in range(N_WRITTEN):
            wr.write(img)
        wr.release()
        stride = _skip_frames(vid)
        face = analyze_face_video(str(vid))

    print("── OpenFace 3.0 face smoke test ──")
    if face is None:
        print("✗ FAIL: no face detected in the smiling sample clip")
        return 1
    print(f"  keys: {sorted(k for k in face if k != 'frames')} + frames[{len(face.get('frames') or [])}]")
    print(f"  AU6={face['AU06']:.3f} AU12={face['AU12']:.3f} | AU1={face['AU01']:.3f} AU4={face['AU04']:.3f} AU9={face['AU09']:.3f}")
    print(f"  duchenne={face['duchenne']:.3f}  tension_au={face['tension_au']:.3f}  face_score={face['face_score']:+.3f}  n_frames={face['n_frames']}")

    checks = [
        ("all expected keys present", EXPECT_KEYS <= set(face.keys())),
        ("AUs in [0,1]", all(0.0 <= face[k] <= 1.0 for k in ["AU01", "AU04", "AU06", "AU09", "AU12"])),
        ("smile → high AU12 lip-corner pull (>0.7)", face["AU12"] > 0.7),
        ("smile → low tension (<0.2)", face["tension_au"] < 0.2),
        ("face_score clearly positive for a smile (>0.4)", face["face_score"] > 0.4),
        ("face_score == duchenne - tension_au", abs(face["face_score"] - (face["duchenne"] - face["tension_au"])) < 1e-6),
        ("n_frames ~ target (10-30)", 10 <= face["n_frames"] <= 30),
    ]
    print()
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed

    # ── additive QC keys + per-frame records ──
    if not NEW_KEYS <= set(face.keys()):
        print(f"\n  ✗ FAIL new QC keys missing: {sorted(NEW_KEYS - set(face.keys()))}")
        print("\nRESULT: FAIL ❌")
        return 1
    fr = face["frames"]
    print(f"\n  AU2={face['AU02']:.3f} AU25={face['AU25']:.3f} AU26={face['AU26']:.3f} | "
          f"sampled={face['n_sampled']} det_rate={face['det_rate']:.2f} "
          f"conf={face['det_conf_min']:.3f}..{face['det_conf_mean']:.3f} | "
          f"gaze yaw/pitch={face['gaze_yaw_mean']:+.3f}/{face['gaze_pitch_mean']:+.3f} | "
          f"face_px={face['face_px_mean']:.0f} | {face['clip_fps']:g} fps, "
          f"{face['clip_frame_count_reported']} frames, {face['video_backend']}")

    def fmean(k):
        return sum(r[k] for r in fr) / len(fr)

    t_med, t_sd, t_p90 = _spread([(r["AU01"] + r["AU04"] + r["AU09"]) / 3 for r in fr])
    try:
        json.dumps(face, allow_nan=False)
        strict_json = True
    except ValueError:
        strict_json = False
    new_checks = [
        ("all 8 AU means in [0,1]", all(0.0 <= face[k] <= 1.0 for k in AU_ALL)),
        ("head order: teeth-showing smile → AU25 lips-part high (>0.5), above AU26 jaw-drop",
         face["AU25"] > 0.5 and face["AU25"] > face["AU26"]),
        ("n_sampled ≥ n_frames and det_rate == n_frames / n_sampled",
         face["n_sampled"] >= face["n_frames"] and _close(face["det_rate"], face["n_frames"] / face["n_sampled"], 1e-12)),
        ("static face → every sampled frame used (det_rate 1.0)", face["det_rate"] == 1.0),
        ("0.5 ≤ det_conf_min ≤ det_conf_mean ≤ 1 (RetinaFace vis threshold)",
         0.5 <= face["det_conf_min"] <= face["det_conf_mean"] <= 1.0),
        ("spread keys sane (sd ≥ 0, median ≤ p90, in [0,1])",
         all(face[f"{k}_sd"] >= 0 and 0.0 <= face[f"{k}_median"] <= face[f"{k}_p90"] <= 1.0 for k in SPREAD_KEYS)),
        ("smile → AU04 at the floor (au04_zero_frac == 1)", face["au04_zero_frac"] == 1.0),
        ("gaze means finite", _is_num(face["gaze_yaw_mean"]) and _is_num(face["gaze_pitch_mean"])),
        ("face_px_mean within the frame height", 0 < face["face_px_mean"] <= h),
        (f"clip provenance: {FPS} fps, {N_WRITTEN} frames, backend named",
         face["clip_fps"] == FPS and face["clip_frame_count_reported"] == N_WRITTEN
         and isinstance(face["video_backend"], str) and face["video_backend"] != ""),
        ("only string value is video_backend (no paths / names persisted)",
         [k for k, v in face.items() if isinstance(v, str)] == ["video_backend"]),
        ("frames: one record per used frame (len == n_frames)", len(fr) == face["n_frames"]),
        ("frames: exact record keys, in order", all(list(r) == FRAME_KEYS for r in fr)),
        ("frames: numbers only (no None / str / bool); bbox = 4 whole pixels [x1, y1, x2, y2]",
         all(_is_num(v) for r in fr for k, v in r.items() if k != "bbox")
         and all(isinstance(r.get("bbox"), list) and len(r["bbox"]) == 4
                 and all(type(v) is int for v in r["bbox"]) for r in fr)),
        ("frames: rounded to 5 dp", all(round(v, 5) == v for r in fr for k, v in r.items() if k not in ("i", "bbox"))),
        ("frames: bbox is the box bbox_h was measured on (height within 1 px), inside the picture",
         all(abs((r["bbox"][3] - r["bbox"][1]) - r["bbox_h"]) <= 1 and 0 < r["bbox"][0] < r["bbox"][2] < w
             and 0 < r["bbox"][1] < r["bbox"][3] < h for r in fr)),
        (f"duration_s == {N_WRITTEN} frames / {FPS} fps", face["duration_s"] == N_WRITTEN / FPS),
        ("frame_w / frame_h = the picture", (face["frame_w"], face["frame_h"]) == (w, h)),
        ("static face: detected in every sampled frame (n_detected == n_sampled), well inside the picture",
         face["n_detected"] == face["n_sampled"] and face["face_box_off_frame_frac"] == 0.0
         and face["face_box_edge_frac"] == 0.0 and face["face_box_top_frac"] == 0.0),
        ("frames: i = the stride-sampled decoded-frame indices", [r["i"] for r in fr] == list(range(0, N_WRITTEN, stride))),
        ("frames: t_s == i / fps on a constant-rate clip", all(_close(r["t_s"], r["i"] / FPS, 1e-4) for r in fr)),
        ("frames agree with the clip means (all 8 AUs)", all(_close(fmean(k), face[k]) for k in AU_ALL)),
        ("frames agree with det_conf / face_px / gaze means",
         _close(fmean("det_conf"), face["det_conf_mean"]) and _close(fmean("bbox_h"), face["face_px_mean"], 1e-3)
         and _close(fmean("gaze_yaw"), face["gaze_yaw_mean"]) and _close(fmean("gaze_pitch"), face["gaze_pitch_mean"])),
        ("frames reproduce the tension_au median / sd / p90",
         _close(t_med, face["tension_au_median"]) and _close(t_sd, face["tension_au_sd"]) and _close(t_p90, face["tension_au_p90"])),
        ("payload is strict JSON (no NaN / Inf)", strict_json),
    ] + (helper_checks() + partial_face_checks(img) + frame_io_checks(img) + clip_open_checks()
         + webm_checks() + edge_checks(img))
    print()
    for name, passed in new_checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed

    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
