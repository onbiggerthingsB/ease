# Local-vs-Zoom Capture Validation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
> **Note:** this directory is NOT a git repo — skip all commit steps; each task ends with a verification checkpoint instead.

**Goal:** Add a removable test scaffold that runs a local take and a Zoom take of the same timed task through the identical EASE face + voice channels and shows a neutral side-by-side comparison.

**Architecture:** Two new files only — `compare_capture.py` (pure analysis/table logic, reuses `app.analyze_face_video` / `extract_audio_16k` / `run_outcomes`) and `compare_app.py` (standalone Gradio app on port 7861 with a base64 guided-run widget + two upload/webcam slots). Zero edits to the clinical `app.py` flow.

**Tech Stack:** Python 3.11, Gradio 6.15.2, the existing `.venv` (imports `app`), script-style tests run with `.venv/bin/python` (no pytest in this project).

**Reused symbols (verified):** `app.analyze_face_video(path)->dict|None` (keys: `AU01 AU04 AU06 AU09 AU12 duchenne tension_au face_score n_frames duchenne_std`); `app.has_audio_stream(path)->bool`; `app.extract_audio_16k(path)->wav|None`; `app.run_outcomes(wav)->{"available","voice":{...}|None,"error"?}` (voice keys: `F0_mean_semitone F0_variability loudness_mean shimmer_dB HNR_dB jitter vocal_arousal_index duration_s sample_rate_hz`); `app.load_oasis_images()->list[str]`; `app.WEBCAM_CONSTRAINTS`; `app.EASE_THEME`; `app.TMP_DIR`.

---

### Task 1: `compare_capture.analyze_video` — run one video through the channels

**Files:**
- Create: `compare_capture.py`
- Test: `test_compare.py`

- [ ] **Step 1: Write the failing test** (create `test_compare.py`)

```python
"""Tests for the local-vs-Zoom comparison scaffold (run in .venv).
Run:  .venv/bin/python test_compare.py     (exit 0 = PASS, 1 = FAIL)
"""
import sys
import app
import compare_capture as C

FACE = {"AU01": 0.1, "AU04": 0.1, "AU06": 0.6, "AU09": 0.1, "AU12": 0.6,
        "duchenne": 0.6, "tension_au": 0.1, "face_score": 0.5,
        "n_frames": 18, "duchenne_std": 0.05}
VOICE = {"F0_mean_semitone": 28.0, "F0_variability": 0.20, "loudness_mean": 0.70,
         "shimmer_dB": 1.0, "HNR_dB": 12.0, "jitter": 0.02, "vocal_arousal_index": -0.2,
         "duration_s": 80.0, "sample_rate_hz": 48000}


def _spy(face=FACE, audio=True, voice=VOICE, err=None):
    app.analyze_face_video = lambda p: face
    app.has_audio_stream = lambda p: audio
    app.extract_audio_16k = lambda p: "/tmp/_cmp.wav"
    app.run_outcomes = lambda wav: {"available": True, "voice": voice, "error": err}
    # extract_audio_16k is mocked to return a path that is never created, so
    # analyze_video's Path(wav).unlink(missing_ok=True) is a harmless no-op.


def main() -> int:
    checks = []

    _spy()
    r = C.analyze_video("local.mp4")
    checks.append(("analyze_video returns video/face/voice/meta",
                   set(r) == {"video", "face", "voice", "voice_error", "meta"}))
    checks.append(("meta face_detected True", r["meta"]["face_detected"] is True))
    checks.append(("meta n_frames lifted", r["meta"]["n_frames"] == 18))
    checks.append(("meta audio_present True", r["meta"]["audio_present"] is True))
    checks.append(("meta sample_rate lifted", r["meta"]["sample_rate_hz"] == 48000))

    # no face detected
    _spy(face=None)
    rnf = C.analyze_video("x.mp4")
    checks.append(("no face → face None + meta False",
                   rnf["face"] is None and rnf["meta"]["face_detected"] is False
                   and rnf["meta"]["n_frames"] == 0))

    # no audio track
    _spy(audio=False)
    rna = C.analyze_video("x.mp4")
    checks.append(("no audio → voice None + meta audio_present False",
                   rna["voice"] is None and rna["meta"]["audio_present"] is False))

    # empty path
    checks.append(("empty path → all absent",
                   C.analyze_video(None)["meta"]["face_detected"] is False))

    print("── compare_capture.analyze_video ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print("\nRESULT:", "PASS ✅" if ok else "FAIL ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python test_compare.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'compare_capture'`.

- [ ] **Step 3: Write minimal implementation** (create `compare_capture.py`)

```python
"""Pure analysis + comparison logic for the local-vs-Zoom capture-quality validation.

Reuses the clinical EASE channels (app.analyze_face_video / extract_audio_16k /
run_outcomes) so the test measures the SAME pipeline the study uses. No UI; importable
and testable. This is a removable test scaffold — see
docs/superpowers/specs/2026-06-17-ease-local-vs-zoom-capture-validation-design.md.
"""
from __future__ import annotations

from pathlib import Path

import app

# Face AUs + derived scores shown in the comparison (order = table row order).
FACE_FIELDS = ["AU01", "AU04", "AU06", "AU09", "AU12", "duchenne", "tension_au", "face_score"]
# eGeMAPS named features shown in the comparison.
VOICE_FIELDS = ["F0_mean_semitone", "F0_variability", "loudness_mean",
                "shimmer_dB", "HNR_dB", "jitter", "vocal_arousal_index"]


def analyze_video(path: str | None) -> dict:
    """Run ONE video through the EASE face + voice channels (identical to the clinical
    capture). The extracted 16 kHz WAV is deleted after analysis; the SOURCE video is left
    in place (test recordings are retained so the comparison can be re-run)."""
    absent = {"face_detected": False, "n_frames": 0, "audio_present": False,
              "duration_s": None, "sample_rate_hz": None}
    if not path:
        return {"video": None, "face": None, "voice": None,
                "voice_error": "no video", "meta": dict(absent)}

    face = app.analyze_face_video(path)
    audio_present = bool(app.has_audio_stream(path))
    voice, voice_error = None, None
    if audio_present:
        wav = app.extract_audio_16k(path)
        try:
            outcomes = app.run_outcomes(wav)
            voice = outcomes.get("voice")
            voice_error = outcomes.get("error")
        finally:
            if wav:
                Path(wav).unlink(missing_ok=True)

    meta = {
        "face_detected": face is not None,
        "n_frames": int(face.get("n_frames", 0)) if face else 0,
        "audio_present": audio_present,
        "duration_s": (voice or {}).get("duration_s"),
        "sample_rate_hz": (voice or {}).get("sample_rate_hz"),
    }
    return {"video": path, "face": face, "voice": voice,
            "voice_error": voice_error, "meta": meta}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python test_compare.py`
Expected: PASS ✅ (all analyze_video checks green).

- [ ] **Step 5: Checkpoint** (no git — confirm green and continue)

---

### Task 2: `compare_capture.build_comparison` — the side-by-side table

**Files:**
- Modify: `compare_capture.py` (append functions)
- Test: `test_compare.py` (append checks)

- [ ] **Step 1: Write the failing test** — insert these checks in `main()` BEFORE the `print("── ...")` line:

```python
    # ── build_comparison ──
    _spy()
    lo = C.analyze_video("local.mp4")
    zo_voice = dict(VOICE); zo_voice["loudness_mean"] = 1.40  # +100% vs 0.70
    _spy(voice=zo_voice)
    zo = C.analyze_video("zoom.mp4")
    md, rows = C.build_comparison(lo, zo)
    checks.append(("table has face + voice rows",
                   len(rows) == len(C.FACE_FIELDS) + len(C.VOICE_FIELDS)))
    checks.append(("loudness %Δ computed (+100%)",
                   any(r[0] == "loudness_mean" and r[4] == "+100.0%" for r in rows)))
    checks.append(("markdown has both sections",
                   "Face (OpenFace AUs)" in md and "Voice (eGeMAPS)" in md))

    # %Δ guard when local value is 0
    z0 = ("face_score", 0.0, 0.5)
    checks.append(("%Δ n/a when local is 0", C._row(*z0)[4] == "n/a"))

    # dramatic failure: Zoom broke face detection
    _spy(face=None)
    zbad = C.analyze_video("zoom_bad.mp4")
    md2, _ = C.build_comparison(lo, zbad)
    checks.append(("headline flags broken face detection", "BROKE face detection" in md2))

    # Zoom dropped audio
    _spy(audio=False)
    zna = C.analyze_video("zoom_noaudio.mp4")
    md3, _ = C.build_comparison(lo, zna)
    checks.append(("headline flags dropped audio", "dropped the audio" in md3))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python test_compare.py`
Expected: FAIL — `AttributeError: module 'compare_capture' has no attribute 'build_comparison'`.

- [ ] **Step 3: Write minimal implementation** — append to `compare_capture.py`:

```python
def _fmt(v) -> str:
    return f"{v:.3f}" if isinstance(v, (int, float)) and not isinstance(v, bool) else "n/a"


def _row(label: str, lv, zv) -> tuple:
    """One comparison row: (label, local, zoom, Δ, %Δ). n/a where a value is missing;
    %Δ is n/a when the local value is 0 (no meaningful percentage)."""
    num = (isinstance(lv, (int, float)) and not isinstance(lv, bool)
           and isinstance(zv, (int, float)) and not isinstance(zv, bool))
    if num:
        d = zv - lv
        pct = (d / abs(lv) * 100.0) if lv != 0 else None
        return (label, _fmt(lv), _fmt(zv), f"{d:+.3f}",
                f"{pct:+.1f}%" if pct is not None else "n/a")
    return (label, _fmt(lv), _fmt(zv), "n/a", "n/a")


def build_comparison(local: dict, zoom: dict) -> tuple[str, list]:
    """Neutral Local-vs-Zoom table (markdown) + raw rows. Measures how much Zoom CHANGES
    each value vs local capture — not whether a value is good or bad."""
    lf, zf = local.get("face") or {}, zoom.get("face") or {}
    lv, zv = local.get("voice") or {}, zoom.get("voice") or {}
    lm, zm = local["meta"], zoom["meta"]

    face_rows = [_row(f, lf.get(f), zf.get(f)) for f in FACE_FIELDS]
    voice_rows = [_row(f, lv.get(f), zv.get(f)) for f in VOICE_FIELDS]
    rows = face_rows + voice_rows

    # headline: biggest movers (by |%Δ|)
    movers = []
    for (label, _l, _z, _d, pct) in rows:
        if pct.endswith("%"):
            try:
                movers.append((abs(float(pct.rstrip("%"))), label, pct))
            except ValueError:
                pass
    movers.sort(reverse=True)
    top = ", ".join(f"{lbl} {p}" for _a, lbl, p in movers[:3]) or "none measurable"

    # dramatic failure modes
    flags = []
    if lm["face_detected"] and not zm["face_detected"]:
        flags.append("🚩 **Zoom BROKE face detection** — local found a face, Zoom did not.")
    elif lm["n_frames"] and zm["n_frames"] and zm["n_frames"] < 0.5 * lm["n_frames"]:
        flags.append(f"🚩 Zoom usable frames dropped {lm['n_frames']}→{zm['n_frames']}.")
    if lm["audio_present"] and not zm["audio_present"]:
        flags.append("🚩 **Zoom dropped the audio track.**")

    md = ["## Local vs Zoom — capture-method comparison\n",
          f"**Biggest changes:** {top}\n"]
    md += [f"{f}\n" for f in flags]
    md += ["\n### Meta\n| | Local | Zoom |\n|---|---|---|",
           f"| face detected | {lm['face_detected']} | {zm['face_detected']} |",
           f"| usable frames | {lm['n_frames']} | {zm['n_frames']} |",
           f"| audio present | {lm['audio_present']} | {zm['audio_present']} |",
           f"| duration (s) | {_fmt(lm['duration_s'])} | {_fmt(zm['duration_s'])} |",
           f"| sample rate (Hz) | {lm['sample_rate_hz'] or 'n/a'} | {zm['sample_rate_hz'] or 'n/a'} |"]

    def _section(title, rs):
        out = [f"\n### {title}\n| feature | Local | Zoom | Δ | %Δ |", "|---|---|---|---|---|"]
        out += [f"| {label} | {l} | {z} | {d} | {pct} |" for (label, l, z, d, pct) in rs]
        return out

    md += _section("Face (OpenFace AUs)", face_rows)
    md += _section("Voice (eGeMAPS)", voice_rows)
    md.append("\n*Neutral readout — a large %Δ means Zoom materially changes that "
              "measurement vs local capture. Repeat takes (e.g. 3 local + 3 Zoom) to "
              "separate the Zoom effect from take-to-take variation.*")
    return "\n".join(md), rows
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python test_compare.py`
Expected: PASS ✅ (analyze_video + build_comparison checks green).

- [ ] **Step 5: Checkpoint** — confirm green, continue.

---

### Task 3: `compare_app.guided_run_html` — base64 guided-run widget

**Files:**
- Create: `compare_app.py`
- Test: `test_compare.py` (append checks)

- [ ] **Step 1: Write the failing test** — insert in `main()` before the print line:

```python
    # ── guided-run widget ──
    import compare_app as A
    import tempfile, os
    paths = []
    tmpd = tempfile.mkdtemp()
    for i in range(3):
        p = os.path.join(tmpd, f"{i}.jpg")
        with open(p, "wb") as f:
            f.write(b"\xff\xd8\xff\xe0JPEGDATA")  # fake jpeg bytes
        paths.append(p)
    html = A.guided_run_html(paths, silent_s=20, image_s=10)
    checks.append(("widget embeds one data URI per image", html.count("data:image") == 3))
    checks.append(("widget carries the silent + image durations",
                   '"silent":20' in html.replace(" ", "") or "20" in html))
    checks.append(("widget has a start button hook", "ease-cmp-start" in html))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python test_compare.py`
Expected: FAIL — `ModuleNotFoundError: No module named 'compare_app'`.

- [ ] **Step 3: Write minimal implementation** (create `compare_app.py`)

```python
"""Standalone local-vs-Zoom capture-validation app (removable test scaffold).

Launches its OWN Gradio app on port 7861 and reuses the clinical EASE channels via
compare_capture. Does NOT touch app.py's clinical flow. To remove: delete this file and
compare_capture.py (and test_compare.py). See the design doc:
docs/superpowers/specs/2026-06-17-ease-local-vs-zoom-capture-validation-design.md
"""
from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path

import gradio as gr

import app
import compare_capture as C

SILENT_S = 20   # silent-rest seconds (match the clinical protocol)
IMAGE_S = 10    # seconds per OASIS image
PORT = 7861

_FORCE_LIGHT_HEAD = ("<script>(function(){var u=new URL(window.location.href);"
                     "if(u.searchParams.get('__theme')!=='light'){"
                     "u.searchParams.set('__theme','light');window.location.replace(u.href);}})();</script>")


def guided_run_html(image_paths, silent_s: int = SILENT_S, image_s: int = IMAGE_S) -> str:
    """Self-contained guided-run widget: a Start button + JS that walks the silent rest
    then each OASIS image for image_s seconds (auto-advancing countdown). Images are
    base64-embedded so the slideshow needs no server round-trips and is identical every
    run. The widget ONLY paces the on-screen stimulus — it does not start/stop recording."""
    uris = []
    for p in image_paths:
        mime = mimetypes.guess_type(str(p))[0] or "image/jpeg"
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        uris.append(f"data:{mime};base64,{b64}")
    cfg = json.dumps({"imgs": uris, "silent": silent_s, "image": image_s})
    return f"""
    <div style="margin:8px 0;padding:14px;border:1px solid #9FE1CB;background:#E1F5EE;border-radius:12px;max-width:560px;">
      <b style="color:#085041;">🎬 Guided timed run — {silent_s}s silent + {len(uris)}×{image_s}s images</b>
      <div style="margin:8px 0;">
        <button type="button" id="ease-cmp-start"
          style="padding:6px 16px;cursor:pointer;background:#1D9E75;color:#fff;border:none;border-radius:8px;">
          ▶ Start guided run</button>
        <span id="ease-cmp-phase" style="margin-left:10px;font-weight:bold;color:#085041;">ready</span>
        <span id="ease-cmp-count" style="margin-left:6px;font-weight:bold;color:#0F6E56;font-size:1.2em;"></span>
      </div>
      <img id="ease-cmp-img" alt="" style="max-width:100%;border-radius:8px;display:none;"/>
      <div style="color:#5F5E5A;font-size:.9em;margin-top:6px;">Start your recording first, then click Start guided run. Follow this for BOTH the local and the Zoom take.</div>
    </div>
    <script>(function(){{
      var cfg={cfg};
      var steps=[{{label:'🤫 Silent rest — sit still, eyes open, no talking',dur:cfg.silent,img:null}}];
      for(var i=0;i<cfg.imgs.length;i++){{steps.push({{label:'🗣 Describe image '+(i+1)+' of '+cfg.imgs.length,dur:cfg.image,img:cfg.imgs[i]}});}}
      var btn=document.getElementById('ease-cmp-start');
      var ph=document.getElementById('ease-cmp-phase');
      var ct=document.getElementById('ease-cmp-count');
      var im=document.getElementById('ease-cmp-img');
      var timer=null;
      function run(k){{
        if(k>=steps.length){{ph.textContent='✅ done — stop recording';ct.textContent='';im.style.display='none';return;}}
        var s=steps[k];ph.textContent=s.label;
        if(s.img){{im.src=s.img;im.style.display='block';}}else{{im.style.display='none';}}
        var n=s.dur;ct.textContent=n;
        timer=setInterval(function(){{n--;ct.textContent=n;if(n<=0){{clearInterval(timer);run(k+1);}}}},1000);
      }}
      btn.onclick=function(){{if(timer)clearInterval(timer);run(0);}};
    }})();</script>
    """
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python test_compare.py`
Expected: PASS ✅.

- [ ] **Step 5: Checkpoint** — confirm green, continue.

---

### Task 4: `compare_app.build_ui` + `do_compare` handler + launch

**Files:**
- Modify: `compare_app.py` (append UI + handler + main)
- Test: `test_compare.py` (append checks)

- [ ] **Step 1: Write the failing test** — insert in `main()` before the print line:

```python
    # ── compare_app UI + handler ──
    # do_compare runs analyze_video on each path then build_comparison → markdown
    _spy()
    md_h = A.do_compare("local.mp4", "zoom.mp4")
    checks.append(("do_compare returns a markdown comparison",
                   "capture-method comparison" in md_h))
    checks.append(("do_compare with no videos → guidance message",
                   "upload or record" in A.do_compare(None, None).lower()))
    demo = A.build_ui()
    checks.append(("build_ui constructs a Blocks", isinstance(demo, gr.Blocks)))
    vids = [b for b in demo.blocks.values() if isinstance(b, gr.Video)]
    checks.append(("two video slots, upload+webcam",
                   len(vids) == 2 and all("upload" in v.get_config()["sources"]
                                          and "webcam" in v.get_config()["sources"] for v in vids)))
    checks.append(("video slots use passthrough (format None)",
                   all(v.get_config().get("format") is None for v in vids)))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python test_compare.py`
Expected: FAIL — `AttributeError: module 'compare_app' has no attribute 'do_compare'`.

- [ ] **Step 3: Write minimal implementation** — append to `compare_app.py`:

```python
def do_compare(local_path, zoom_path) -> str:
    """Analyze both videos through the EASE channels and render the comparison markdown."""
    if not local_path and not zoom_path:
        return "Upload or record a **Direct (local)** clip and a **Via Zoom** clip, then click **Analyze & compare**."
    local = C.analyze_video(local_path)
    zoom = C.analyze_video(zoom_path)
    md, _rows = C.build_comparison(local, zoom)
    return md


def _slot(label):
    return gr.Video(sources=["upload", "webcam"], include_audio=True, format=None,
                    label=label, webcam_options=gr.WebcamOptions(mirror=False,
                    constraints=app.WEBCAM_CONSTRAINTS))


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="EASE — Local vs Zoom capture test", head=_FORCE_LIGHT_HEAD) as demo:
        gr.Markdown("# EASE — Local vs Zoom capture validation\n"
                    "Run the **same guided take twice** — once recorded locally here, once recorded "
                    "by Zoom (webcam, face full-frame) — then compare what each channel measured. "
                    "*Test recordings are retained locally (not auto-deleted); delete them manually when done.*")
        imgs = app.load_oasis_images()
        if imgs:
            gr.HTML(guided_run_html(imgs))
        else:
            gr.Markdown("⚠ No OASIS images found in `assets/oasis/` — the guided slideshow needs them.")
        with gr.Row():
            local_v = _slot("① Direct (local) — record here")
            zoom_v = _slot("② Via Zoom — upload the Zoom recording")
        btn = gr.Button("Analyze & compare", variant="primary")
        out = gr.Markdown()
        btn.click(do_compare, inputs=[local_v, zoom_v], outputs=[out])
    return demo


if __name__ == "__main__":
    app.sweep_gradio_temp()
    build_ui().launch(server_port=PORT, theme=app.EASE_THEME, inbrowser=False)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python test_compare.py`
Expected: PASS ✅ (all checks across all four tasks green).

- [ ] **Step 5: Checkpoint** — confirm green, continue.

---

### Task 5: Full verification — scaffold green, clinical app untouched, launch

**Files:** none (verification only)

- [ ] **Step 1: Run the full scaffold test**

Run: `.venv/bin/python test_compare.py`
Expected: `RESULT: PASS ✅`.

- [ ] **Step 2: Confirm the clinical app is untouched**

Run:
```bash
.venv/bin/python test_routing.py | tail -1
.venv/bin/python test_report.py  | tail -1
.venv/bin/python test_review_fixes.py | tail -1
.venv/bin/python test_offline_fixes.py | tail -1
```
Expected: every line `RESULT: PASS ✅` (the scaffold added files only; nothing in `app.py` changed).

- [ ] **Step 3: Run the smoke harness**

Run: `./run_smoke_test.sh 2>&1 | grep -E "SMOKE TEST:|checks passed:"`
Expected: `checks passed: 13 · failed: 0` and `SMOKE TEST: PASS ✅`.

- [ ] **Step 4: Launch the comparison app and confirm it serves**

Run (background): `.venv/bin/python compare_app.py &` then
`for i in $(seq 1 15); do c=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:7861/); [ "$c" = 200 ] && echo "UP $c" && break; sleep 1; done`
Expected: `UP 200`. (Then stop the background process.)

- [ ] **Step 5: Manual acceptance (operator)**

1. Open `http://localhost:7861/`, click **Start guided run**, confirm the 20 s silent countdown then 6 images at 10 s each, ending on "stop recording".
2. Record a local take in slot ①; upload a Zoom take (or a deliberately degraded clip) in slot ②.
3. Click **Analyze & compare**; confirm the table renders with Δ/%Δ and that a bad Zoom clip trips the face-detection / audio flags.

---

## Removal (when the validation is done)

Delete `compare_app.py`, `compare_capture.py`, and `test_compare.py`. No other file references them; the clinical app (`app.py` on 7860) is unaffected.
