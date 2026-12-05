"""Cross-venv bridge: OpenFace 3.0 face-AU analysis → JSON.

The Gradio webapp (app.py) runs in `.venv` (wav2vec2 + gradio, torch 2.4 / numpy
1.23). OpenFace 3.0 (`openface-test`, CMU MultiComp) needs torch 2.12 / numpy 1.26,
which is incompatible — so it lives in `.venv-face` and the webapp shells out to THIS
script (mirroring outcomes_bridge.py / text_bridge.py):

    .venv-face/bin/python face_bridge.py --video clip.mp4 --out result.json

PIPELINE: read the clip → adaptively sample ~FACE_TARGET_FRAMES evenly-spaced frames
(the per-clip aggregate is a MEAN, so ~20 samples are as stable as every frame) →
RetinaFace `get_face` (path-based: each frame is written to a temp jpg) →
MultitaskPredictor → take the RAW 0–1 `au_output` (the model's sigmoid is intentionally
left off; the head already emits 0–1 occurrence values — applying sigmoid would crush
the signal to [0.5, 0.73]) → aggregate.

FACE CHANNEL = smile-vs-tension Action Units only (no emotion classifier):
    duchenne   = (AU06 + AU12) / 2            # genuine-smile muscles (reward)
    tension_au = (AU01 + AU04 + AU09) / 3      # inner-brow raise, brow lower, nose wrinkle (penalize)
    face_score = duchenne - tension_au

AU INDEX MAP (OpenFace 3.0 MTL head = DISFA-8 order [AU1,AU2,AU4,AU6,AU9,AU12,AU25,AU26];
confirmed empirically on smile/surprise/disgust faces):
    AU01→0, AU04→2, AU06→3, AU09→4, AU12→5
    (kept, not scored) AU02→1, AU25→6, AU26→7 — the installed head is 8-wide
    (MTL(au_numbers=8)); on the bundled teeth-showing smile AU25 (lips part) ≈ 0.99 while
    AU26 (jaw drop) ≈ 0.10, as the DISFA-8 order predicts.

ADDED QC / PROVENANCE KEYS (additive — the keys above are computed EXACTLY as before, on the
same sampled frames; nothing below feeds duchenne / tension_au / face_score / n_frames):
    AU02, AU25, AU26          clip means of the other three heads, so all 8 AUs are kept
    n_sampled                 frames attempted (every stride-th decoded frame)
    det_rate                  n_used / n_sampled  (n_frames stays = n_used)
    det_conf_mean/_min        RetinaFace confidence of the face actually cropped (dets[0][4])
    <k>_median/_sd/_p90       per-frame spread for k in AU01, AU04, AU09, tension_au
                              (sd = population, ddof=0; p90 = numpy linear-interpolated)
    au04_zero_frac            fraction of used frames with AU04 < 1e-3 (floor indicator)
    gaze_yaw_mean/_pitch_mean MTL gaze head, raw model units (yaw = out[0], pitch = out[1],
                              the openface demo.py convention)
    face_px_mean              mean RetinaFace bbox height in pixels (framing QC)
    clip_fps, clip_frame_count_reported, video_backend
                              what OpenCV reports for the container (.webm counts are garbage)
    duration_s                the clip's length in seconds from EVERY decoded frame's own
                              timestamp (_frame_time_s): first → last frame plus one median frame
                              interval, rounded to ms. Never the container's frame count, so it
                              holds for variable-frame-rate browser .webm; None if unknown.
    frame_w, frame_h          the picture's size in pixels (first decoded frame)
    n_detected                sampled frames in which RetinaFace found a face (get_face returned
                              one); n_frames ≤ n_detected, because a box past the left or top
                              edge gives an EMPTY crop (get_face slices img[y1:y2, x1:x2] with no
                              clipping) that the model cannot read — that frame is skipped as
                              before, but it is counted here
    face_box_off_frame_frac   of the n_detected frames, the fraction whose cropped box lies partly
                              past an edge of the picture (x1 < 0, y1 < 0, x2 > W or y2 > H): the
                              crop was empty, wrapped or cut
    face_box_edge_frac        … whose box reaches or crosses any edge — comes within EDGE_MARGIN
                              (5 %) of the box's own width / height of it. RetinaFace pulls its
                              box in to the visible part of a face cut by the picture's edge, so
                              such a box mostly stops a few pixels short of the edge (sample
                              face pushed 18–78 px out of the top: box top 1–9 px from it)
    face_box_top_frac         … whose box reaches or crosses the TOP edge: a forehead cut off
                              there inflates AU01 while det_rate stays 1.0
    frames                    one record per USED frame, numbers only, rounded to 5 dp:
                              {i, t_s, AU01, AU02, AU04, AU06, AU09, AU12, AU25, AU26,
                               det_conf, bbox_h, gaze_yaw, gaze_pitch, bbox}
                              i = 0-based decoded-frame index; t_s = container timestamp
                              (CAP_PROP_POS_MSEC, else i / clip_fps); bbox = [x1, y1, x2, y2],
                              the whole-pixel box get_face cropped (dets[0][:4].astype(int)). A
                              sampled i missing from the list = a frame with no usable face.
None of these keys changes which frames are sampled, detected, cropped or scored.

FRAME FILES. get_face() is path-based: each sampled frame is written to a temp JPEG
(cv2.imwrite) that OpenFace reads back (cv2.imread). On Windows OpenCV's own file I/O takes
narrow (ANSI) paths and cannot open a folder such as C:\\Users\\José…\\, so app.py hands this
bridge an ASCII-only temp folder there (app.face_frame_dir). Whatever the cause, a frame that
could not be written, or whose file could not be read back, is a TECHNICAL miss: it is skipped
like before (never replaced by the previous frame's file), and if NOT ONE sampled frame made
the round trip the run raises FrameIOError → {"face": {"error": ...}} → "backend error" in the
app, never "no face". A frame that was read but holds no usable face is simply skipped, and a
clip with no face anywhere is still {"face": null}. The normal path is unchanged (golden check).

UNOPENABLE CLIP. A clip OpenCV cannot open (cv2.VideoCapture → not isOpened(), e.g. a path its
backend cannot take on Windows, or a damaged file), or one that opens but yields not one decoded
frame, raises ClipOpenError → {"face": {"error": ...}} → "backend error" in the app, never "no
face": nothing was looked at, so nothing can be said about a face. The message holds no path.

Result JSON is written to --out (a file, not stdout) so model-load log spam can't corrupt
the payload. Fails soft: any error → {"face": {"error": ...}}; no face → {"face": null}.
"""

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WEIGHTS = HERE / "weights"
# OpenFace's RetinaFace detector loads its backbone via a RELATIVE path
# ('./weights/mobilenetV1X0.25_pretrain.tar'), so it only resolves when the process's working
# directory is THIS folder. This bridge runs as its own subprocess (launched by app.py from
# wherever the app happened to be started — the preview server, or PowerShell opened in another
# folder), so anchor the working directory here. Safe: it only affects this subprocess.
os.chdir(HERE)
FACE_TARGET_FRAMES = 20  # keep in sync with app.py

# DISFA-8 AU order → tensor index (empirically confirmed)
AU_IDX = {"AU01": 0, "AU04": 2, "AU06": 3, "AU09": 4, "AU12": 5}
# The three DISFA-8 heads the score doesn't use — kept as data only (AU2 outer brow raise,
# AU25 lips part, AU26 jaw drop). AU_ALL = all 8 in head order, for the per-frame records.
AU_IDX_EXTRA = {"AU02": 1, "AU25": 6, "AU26": 7}
AU_ALL = dict(sorted({**AU_IDX, **AU_IDX_EXTRA}.items(), key=lambda kv: kv[1]))
SPREAD_KEYS = ("AU01", "AU04", "AU09", "tension_au")  # → <k>_median / <k>_sd / <k>_p90
AU04_FLOOR = 1e-3  # AU04 below this counts as "at the floor" for au04_zero_frac
EDGE_MARGIN = 0.05  # a box side this close to the picture's edge (× the box's own size) reaches it

_FD = None  # FaceDetector (lazy, loaded once)
_MT = None  # MultitaskPredictor


class FrameIOError(RuntimeError):
    """Not one sampled frame could be written to and read back from the temp folder — a
    technical failure (the app's "backend error"), never "no face"."""


class ClipOpenError(RuntimeError):
    """The clip could not be opened, or not one frame could be decoded from it — a technical
    failure (the app's "backend error"), never "no face"."""


def _write_frame(path: str, frame) -> bool:
    """cv2.imwrite(path, frame) → True when the JPEG was written; False (never an exception)
    when it was not, e.g. a folder OpenCV's narrow-path file I/O cannot open on Windows."""
    try:
        return bool(cv2.imwrite(path, frame))
    except cv2.error:
        return False


def _frame_unreadable(path: str) -> bool:
    """True when the frame file just written cannot be read back the way OpenFace reads it
    (cv2.imread → None). Only asked after get_face() raised, so the normal path does no extra I/O."""
    try:
        return cv2.imread(path, cv2.IMREAD_COLOR) is None
    except cv2.error:
        return True


def _load_models(device="cpu"):
    global _FD, _MT
    if _FD is None:
        from openface.face_detection import FaceDetector
        from openface.multitask_model import MultitaskPredictor
        _FD = FaceDetector(model_path=str(WEIGHTS / "Alignment_RetinaFace.pth"), device=device)
        _MT = MultitaskPredictor(model_path=str(WEIGHTS / "MTL_backbone.pth"), device=device)
    return _FD, _MT


def _skip_frames(video_path) -> int:
    """Adaptive stride so we score ~FACE_TARGET_FRAMES frames regardless of clip length
    (mirrors app.py's _face_skip_frames; .webm reports a garbage count → safe default)."""
    try:
        cap = cv2.VideoCapture(str(video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    except Exception:
        n = 0
    if n <= 0:
        return 15
    return max(1, round(n / FACE_TARGET_FRAMES))


# ── helpers for the additive QC keys. Each one fails soft to None, so a hiccup reading the
#    extra data can never drop a frame or move a scored value. ──

def _num(x):
    """float(x) if finite, else None — keeps NaN/Inf out of the JSON payload."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _r5(x):
    """A per-frame record value: rounded to 5 dp (None if missing / non-finite)."""
    v = _num(x)
    return None if v is None else round(v, 5)


def _mean(vals):
    """Mean of the non-None values (None if there are none)."""
    vs = [v for v in vals if v is not None]
    return sum(vs) / len(vs) if vs else None


def _spread(vals) -> tuple:
    """(median, population sd, linear-interpolated p90) of a non-empty list of floats."""
    a = np.asarray(vals, dtype=np.float64)
    return _num(np.median(a)), _num(a.std()), _num(np.percentile(a, 90))


def _clip_info(cap) -> dict:
    """What OpenCV reports for the container — provenance only, never used for sampling.
    Getters only (no seek), so reading them leaves the decoded frames untouched."""
    try:
        backend = str(cap.getBackendName())
    except Exception:
        backend = None
    try:
        fps = _num(cap.get(cv2.CAP_PROP_FPS))
        count = _num(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    except Exception:
        fps = count = None
    return {"clip_fps": fps,
            "clip_frame_count_reported": int(count) if count is not None else None,
            "video_backend": backend}


def _container_time_s(cap, i):
    """The container clock's timestamp (s) of the frame just read (CAP_PROP_POS_MSEC), or None
    when the backend gives nothing usable (NaN, negative, or 0 past the first frame)."""
    try:
        ms = float(cap.get(cv2.CAP_PROP_POS_MSEC))
    except Exception:
        ms = float("nan")
    if math.isfinite(ms) and ms >= 0 and (ms > 0 or i == 0):
        return ms / 1000.0
    return None


def _frame_time_s(cap, i, fps):
    """Timestamp (s) of the frame just read. Prefer the container's own clock
    (CAP_PROP_POS_MSEC — right for variable-frame-rate browser .webm, where i / fps drifts);
    fall back to i / fps when the backend gives nothing usable (NaN, negative, or 0 past the
    first frame). None if neither is available."""
    t = _container_time_s(cap, i)
    if t is not None:
        return t
    return i / fps if (fps is not None and fps > 0) else None


def _det_info(dets):
    """(confidence, bbox height px) of the detection get_face cropped — it always crops
    dets[0]; rows are [x1, y1, x2, y2, score, 5×(x, y) landmarks]."""
    try:
        d = dets[0]
        return _num(d[4]), _num(d[3] - d[1])
    except Exception:
        return None, None


def _box(dets):
    """[x1, y1, x2, y2] in whole pixels: the box get_face cropped, cast exactly as it casts it
    (dets[0][:4].astype(int)) before slicing img[y1:y2, x1:x2]. None if unreadable."""
    try:
        d = dets[0][:4]
        if not all(_num(v) is not None for v in d):
            return None
        return [int(v) for v in d.astype(int)]
    except Exception:
        return None


def _edge_flags(box, w, h) -> tuple:
    """(past an edge, reaches an edge, reaches the top) for a face box in a w×h picture. Past =
    partly outside it (x1 < 0, y1 < 0, x2 > w, y2 > h). Reaches = a side within EDGE_MARGIN of
    the box's own width / height from the edge, or beyond it (see the module docstring)."""
    x1, y1, x2, y2 = box
    mx, my = EDGE_MARGIN * abs(x2 - x1), EDGE_MARGIN * abs(y2 - y1)
    top = y1 < my
    past = x1 < 0 or y1 < 0 or x2 > w or y2 > h
    return past, (top or x1 < mx or x2 > w - mx or y2 > h - my), top


def _duration_s(times, clock=None):
    """Clip length (s) from the decoded frames' timestamps: earliest → latest frame, plus one median
    frame interval for the last frame's own time on screen; rounded to ms. Frames without a
    timestamp (None) are left out. None when fewer than two have one, or the clock never advances.

    One clock only. `clock` = each frame's container timestamp (_container_time_s, None where the
    backend gave none): when every frame after the first has one, those are used; when none does,
    `times` (container time or the i / fps fallback, _frame_time_s) is; a MIX of the two → None —
    a .webm's reported fps can be far off, so a span read across both clocks could make the clip
    look too short and falsely block it. Without `clock`, `times` is used as given."""
    if clock is not None:
        rest = clock[1:]
        if rest and all(t is not None for t in rest):
            times = clock
        elif any(t is not None for t in rest):
            return None
    ts = [t for t in times if t is not None]
    if len(ts) < 2:
        return None
    srt = sorted(ts)
    steps = [b - a for a, b in zip(srt, srt[1:]) if b > a]
    span = srt[-1] - srt[0]
    if not steps or not span > 0:
        return None
    return round(span + float(np.median(steps)), 3)


def _gaze_info(gaze):
    """(yaw, pitch) from the MTL gaze head (openface demo.py: out[0][0] = yaw, out[0][1] = pitch)."""
    try:
        g = gaze.reshape(-1)
        return _num(g[0]), _num(g[1])
    except Exception:
        return None, None


def _au_all(au) -> dict:
    """All 8 DISFA-8 heads of one frame, in head order (None for any head that can't be read)."""
    out = {}
    for k, i in AU_ALL.items():
        try:
            out[k] = _num(au[i])
        except Exception:
            out[k] = None
    return out


def analyze_face_video(video_path, device="cpu") -> dict | None:
    """OpenFace 3.0 over the clip → the AU-only face dict, plus the additive QC keys and
    per-frame records listed in the module docstring. None if no face anywhere."""
    import torch
    fd, mt = _load_models(device)
    stride = _skip_frames(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():  # nothing was looked at: technical, not "no face" (no path in the message)
        raise ClipOpenError("the clip could not be opened for reading")
    clip = _clip_info(cap)

    au_sums = {k: 0.0 for k in AU_IDX}
    duch_vals = []
    n_used = 0
    # additive QC accumulators (the scored keys above never read these)
    n_sampled = 0
    n_io_failed = 0  # sampled frames whose file could not be written / read back (a technical miss)
    spread = {k: [] for k in SPREAD_KEYS}  # per-used-frame values → median / sd / p90
    recs = []                               # per-used-frame records, full precision
    times = []          # every decoded frame's timestamp → duration_s
    clock = []          # … its container-clock timestamp only (None where there is none)
    frame_hw = None     # (height, width) of the first decoded frame
    n_detected = 0      # sampled frames where get_face found a face (its crop may still be unusable)
    n_past = n_edge = n_top = 0  # … whose box is past / reaches an edge / reaches the top (_edge_flags)
    idx = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = str(Path(td) / "f.jpg")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            times.append(_frame_time_s(cap, idx, clip["clip_fps"]))  # getters only: decoding untouched
            clock.append(_container_time_s(cap, idx))
            if frame_hw is None:
                frame_hw = frame.shape[:2]
            if idx % stride != 0:
                idx += 1
                continue
            fi = idx  # decoded-frame index of this sampled frame
            idx += 1
            n_sampled += 1
            t_s = times[-1]  # = _frame_time_s(cap, fi, clip_fps), read just above
            if not _write_frame(tmp, frame):
                n_io_failed += 1                     # skipped: f.jpg may still hold an older frame
                continue
            try:
                face, dets = fd.get_face(tmp)        # path-based API
            except Exception:
                face = None
                if _frame_unreadable(tmp):
                    n_io_failed += 1
            if face is None:
                continue
            # additive: where the cropped box sits in the picture — counted, never gates the frame
            n_detected += 1
            box = _box(dets)
            if box is not None:
                past, edge, top = _edge_flags(box, frame.shape[1], frame.shape[0])
                n_past, n_edge, n_top = n_past + past, n_edge + edge, n_top + top
            try:
                with torch.no_grad():
                    _emo, gaze, au = mt.predict(face)
                au = au.reshape(-1)
            except Exception:
                continue
            vals = {k: float(au[i]) for k, i in AU_IDX.items()}  # RAW 0–1, no sigmoid
            for k, v in vals.items():
                au_sums[k] += v
            duch_vals.append((vals["AU06"] + vals["AU12"]) / 2)
            n_used += 1
            # additive per-frame data — read AFTER the frame is counted, never gates it
            for k in ("AU01", "AU04", "AU09"):
                spread[k].append(vals[k])
            spread["tension_au"].append((vals["AU01"] + vals["AU04"] + vals["AU09"]) / 3)
            rec = {"i": fi, "t_s": t_s, **_au_all(au)}
            rec["det_conf"], rec["bbox_h"] = _det_info(dets)
            rec["gaze_yaw"], rec["gaze_pitch"] = _gaze_info(gaze)
            rec["bbox"] = box
            recs.append(rec)
    cap.release()

    if n_sampled == 0:  # opened, but not one frame decoded: technical, not "no face"
        raise ClipOpenError("the clip opened but not one frame could be decoded")
    if n_sampled and n_io_failed == n_sampled:  # no frame made the round trip: technical, not "no face"
        raise FrameIOError(f"none of the {n_sampled} sampled frames could be written to and read "
                           f"back from the temp folder")
    if n_used == 0:
        return None

    out = {k: au_sums[k] / n_used for k in AU_IDX}
    out["duchenne"] = (out["AU06"] + out["AU12"]) / 2
    out["tension_au"] = (out["AU01"] + out["AU04"] + out["AU09"]) / 3
    out["face_score"] = out["duchenne"] - out["tension_au"]
    out["n_frames"] = int(n_used)
    if len(duch_vals) > 1:
        m = sum(duch_vals) / len(duch_vals)
        out["duchenne_std"] = (sum((x - m) ** 2 for x in duch_vals) / len(duch_vals)) ** 0.5
    else:
        out["duchenne_std"] = 0.0

    # ── additive QC / provenance keys (module docstring). Existing keys above are untouched. ──
    for k in AU_IDX_EXTRA:
        out[k] = _mean([r[k] for r in recs])
    out["n_sampled"] = int(n_sampled)
    out["det_rate"] = n_used / n_sampled
    confs = [r["det_conf"] for r in recs if r["det_conf"] is not None]
    out["det_conf_mean"] = _mean(confs)
    out["det_conf_min"] = min(confs) if confs else None
    for k in SPREAD_KEYS:
        out[f"{k}_median"], out[f"{k}_sd"], out[f"{k}_p90"] = _spread(spread[k])
    out["au04_zero_frac"] = sum(v < AU04_FLOOR for v in spread["AU04"]) / n_used
    out["gaze_yaw_mean"] = _mean([r["gaze_yaw"] for r in recs])
    out["gaze_pitch_mean"] = _mean([r["gaze_pitch"] for r in recs])
    out["face_px_mean"] = _mean([r["bbox_h"] for r in recs])
    out.update(clip)
    out["duration_s"] = _duration_s(times, clock)
    out["frame_w"], out["frame_h"] = (int(frame_hw[1]), int(frame_hw[0])) if frame_hw else (None, None)
    out["n_detected"] = int(n_detected)  # ≥ n_used ≥ 1 here
    out["face_box_off_frame_frac"] = n_past / n_detected
    out["face_box_edge_frac"] = n_edge / n_detected
    out["face_box_top_frac"] = n_top / n_detected
    out["frames"] = [{k: (v if k in ("i", "bbox") else _r5(v)) for k, v in r.items()} for r in recs]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenFace 3.0 face-AU bridge → JSON.")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    result = {"face": None}
    try:
        result["face"] = analyze_face_video(args.video, device=args.device)
    except Exception as e:  # noqa: BLE001 — surface as data, never crash the bridge
        result["face"] = {"error": f"{type(e).__name__}: {e}"}
    Path(args.out).write_text(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
