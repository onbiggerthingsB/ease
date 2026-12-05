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

# This run is IMAGE-DESCRIPTION ONLY: the silent/face capture was validated separately,
# and 20 s of silence dilutes the voice (eGeMAPS F0) features. Set SILENT_S > 0 to re-add
# a silent-rest lead-in if you ever want the combined take again.
SILENT_S = 0    # silent-rest seconds (0 = image-description only)
IMAGE_S = 15    # seconds per OASIS image (enough to read the ~25-word script unrushed)
PORT = 7861

# Fixed read-aloud descriptions shown under each OASIS image, in sorted image order
# (Lake, Pollution, Paperclips, Beach, Jail, Wall). Reading the IDENTICAL words on the web
# and Zoom takes controls speech content, so the Local-vs-Zoom voice delta reflects Zoom's
# audio processing rather than different wording. Read each flat and even on both takes.
READ_SCRIPTS = [
    "This is a calm mountain lake. Still water reflects the trees and sky, with hills in the distance and small boats resting near the quiet shore.",
    "This image shows industrial pollution. Tall smokestacks release thick smoke into a grey, hazy sky, and the whole scene looks dull, dirty, and clouded over.",
    "This is a pile of metal paperclips. The small silver wires overlap in many directions, forming a dense, tangled heap of identical bent shapes.",
    "This is a wide sandy beach. Gentle waves roll toward the shore under an open sky, and the pale sand stretches out to meet the water.",
    "This image shows a jail. Rows of metal bars enclose a narrow, empty cell, the walls look cold and bare, and the corridor fades into shadow.",
    "This is a plain brick wall. Rows of rectangular bricks repeat in a steady pattern, separated by thin lines of mortar, forming a flat, even surface.",
]

# Per-frame VIDEO bitrate for the browser recorder. The blur after "stop" is the
# browser's DEFAULT MediaRecorder bitrate (~2.5 Mbps) compressing the clip far below the
# crisp live preview. Gradio passes no bitrate to MediaRecorder, so we wrap the global
# MediaRecorder constructor (via an injected <head> script, before Gradio's webcam JS
# runs) to force a high videoBitsPerSecond. 12 Mbps ≈ visually near-lossless at 1080p;
# bump RECORD_VBPS if you want even more. Verify the jump in the Meta "video bitrate" row.
RECORD_VBPS = 12_000_000
RECORD_ABPS = 192_000

_FORCE_LIGHT_HEAD = (
    "<script>(function(){var u=new URL(window.location.href);"
    "if(u.searchParams.get('__theme')!=='light'){"
    "u.searchParams.set('__theme','light');window.location.replace(u.href);}})();</script>"
    "<script>(function(){var N=window.MediaRecorder;if(!N||N.__hiq)return;"
    "function P(s,o){o=o||{};"
    "if(o.videoBitsPerSecond==null&&o.bitsPerSecond==null)o.videoBitsPerSecond=" + str(RECORD_VBPS) + ";"
    "if(o.audioBitsPerSecond==null&&o.bitsPerSecond==null)o.audioBitsPerSecond=" + str(RECORD_ABPS) + ";"
    "return new N(s,o);}"
    "P.isTypeSupported=function(t){return N.isTypeSupported(t);};"
    "P.prototype=N.prototype;P.__hiq=true;window.MediaRecorder=P;})();</script>"
    # Guided-run driver. It MUST live in <head> (which executes): gr.HTML inserts its body
    # via innerHTML, and <script> tags inserted that way never run. The button calls this
    # global via inline onclick (inline handlers DO run) and the config comes from a
    # <script type=application/json> data island in the widget.
    "<script>window.__easeGuided=function(){"
    "var el=document.getElementById('ease-cmp-cfg');if(!el)return;"
    "var c=JSON.parse(el.textContent||'{}');var sc=c.scripts||[];var st=[];"
    "if(c.silent>0)st.push({l:'🤫 Silent rest — sit still, eyes open, no talking',d:c.silent,m:null,t:''});"
    "for(var i=0;i<(c.imgs||[]).length;i++)st.push({l:'🗣 Describe image '+(i+1)+' of '+c.imgs.length,d:c.image,m:c.imgs[i],t:sc[i]||''});"
    "var ph=document.getElementById('ease-cmp-phase'),ct=document.getElementById('ease-cmp-count'),im=document.getElementById('ease-cmp-img'),tx=document.getElementById('ease-cmp-script');"
    "if(window.__et)clearInterval(window.__et);"
    "function r(k){if(k>=st.length){ph.textContent='✅ done — stop recording';ct.textContent='';im.style.display='none';if(tx)tx.textContent='';return;}"
    "var s=st[k];ph.textContent=s.l;if(s.m){im.src=s.m;im.style.display='block';}else{im.style.display='none';}"
    "if(tx)tx.textContent=s.t?('“'+s.t+'”'):'';"
    "var n=s.d;ct.textContent=n;window.__et=setInterval(function(){n--;ct.textContent=n;if(n<=0){clearInterval(window.__et);r(k+1);}},1000);}"
    "r(0);};</script>"
)


def guided_run_html(image_paths, silent_s: int = SILENT_S, image_s: int = IMAGE_S) -> str:
    """Self-contained guided-run widget: a Start button + JS that paces an optional silent
    rest (only when silent_s > 0) then each OASIS image for image_s seconds (auto-advancing
    countdown). Images are base64-embedded so the slideshow needs no server round-trips and
    is identical every run. The widget ONLY paces the on-screen stimulus — it does not
    start/stop recording."""
    uris = []
    for p in image_paths:
        mime = mimetypes.guess_type(str(p))[0] or "image/jpeg"
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        uris.append(f"data:{mime};base64,{b64}")
    # Per-image read-aloud lines, aligned by index to the images (padded/truncated to fit).
    scripts = [READ_SCRIPTS[i] if i < len(READ_SCRIPTS) else "" for i in range(len(uris))]
    # Escape any "</" so an embedded value can never close the <script> tag early.
    cfg = json.dumps({"imgs": uris, "scripts": scripts, "silent": silent_s,
                      "image": image_s}).replace("</", "<\\/")
    head_label = (f"{silent_s}s silent + {len(uris)}×{image_s}s images" if silent_s > 0
                  else f"{len(uris)}×{image_s}s image descriptions")
    return f"""
    <div style="margin:8px 0;padding:14px;border:1px solid #9FE1CB;background:#E1F5EE;border-radius:12px;max-width:760px;">
      <b style="color:#085041;">🎬 Guided timed run — {head_label}</b>
      <div style="margin:8px 0;">
        <button type="button" id="ease-cmp-start"
          onclick="window.__easeGuided&&window.__easeGuided()"
          style="padding:6px 16px;cursor:pointer;background:#1D9E75;color:#fff;border:none;border-radius:8px;">
          ▶ Start guided run</button>
        <span id="ease-cmp-phase" style="margin-left:10px;font-weight:bold;color:#085041;">ready</span>
        <span id="ease-cmp-count" style="margin-left:6px;font-weight:bold;color:#0F6E56;font-size:1.4em;"></span>
      </div>
      <img id="ease-cmp-img" alt="" style="max-width:100%;max-height:50vh;border:1px solid #9FE1CB;border-radius:8px;display:none;"/>
      <div style="margin-top:8px;color:#085041;font-weight:bold;font-size:.9em;">📖 Read this aloud — same words, same tone, on BOTH takes:</div>
      <div id="ease-cmp-script" style="font-size:1.25em;line-height:1.5;color:#04342C;min-height:2.6em;margin-top:2px;"></div>
      <div style="color:#5F5E5A;font-size:.9em;margin-top:6px;">Start your recording first, then click Start guided run. Follow this for BOTH the local and the Zoom take.</div>
    </div>
    <script type="application/json" id="ease-cmp-cfg">{cfg}</script>
    """


CSV_PATH = app.HERE / "compare_runs.csv"


def do_compare(local_path, zoom_path):
    """Analyze both videos through the EASE channels. Returns (markdown, results) where
    results = (local, zoom) is stashed in gr.State so Save can reuse it without re-running
    OpenFace/openSMILE."""
    if not local_path and not zoom_path:
        return ("Upload or record a **Direct (local)** clip and a **Via Zoom** clip, then click **Analyze & compare**.", None)
    local = C.analyze_video(local_path)
    zoom = C.analyze_video(zoom_path)
    md, _rows = C.build_comparison(local, zoom)
    return md, (local, zoom)


def do_save(results, note) -> str:
    """Append the LAST analyzed comparison to the CSV (one row per pair). Reuses the
    results from gr.State — no re-analysis."""
    if not results:
        return "Run **Analyze & compare** first, then save."
    from datetime import datetime
    local, zoom = results
    row = C.comparison_row(local, zoom, note=(note or "").strip(),
                           timestamp=datetime.now().isoformat(timespec="seconds"))
    n = C.append_csv_row(row, CSV_PATH)
    return f"✅ Saved to `{CSV_PATH.name}` — now **{n}** comparison row(s)."


def _slot(label):
    return gr.Video(sources=["upload", "webcam"], include_audio=True, format=None,
                    label=label, webcam_options=gr.WebcamOptions(mirror=False,
                    constraints=app.WEBCAM_CONSTRAINTS))


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="EASE — Local vs Zoom capture test") as demo:
        gr.Markdown("# EASE — Local vs Zoom capture validation\n"
                    "**Image-description (voice) comparison.** Describe the 6 OASIS images **twice** — "
                    "once recorded locally here, once recorded by Zoom (camera on) — then compare what "
                    "each channel measured. The meaningful axis here is the **Voice (eGeMAPS)** table; "
                    "the face rows are not used for the talking task. "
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
        results_state = gr.State(None)
        btn.click(do_compare, inputs=[local_v, zoom_v], outputs=[out, results_state])
        with gr.Row():
            note_box = gr.Textbox(label="Note / pair label (optional)",
                                  placeholder="e.g. subject1 · pair 2 · Zoom NS on", scale=3)
            save_btn = gr.Button("💾 Save this comparison to CSV", scale=1)
        save_out = gr.Markdown()
        save_btn.click(do_save, inputs=[results_state, note_box], outputs=[save_out])
    return demo


if __name__ == "__main__":
    app.sweep_gradio_temp()
    build_ui().launch(server_port=PORT, theme=app.EASE_THEME, head=_FORCE_LIGHT_HEAD, inbrowser=False)
