# EASE "Calm sage" Restyle Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restyle the EASE Gradio app into a calm, cohesive "Calm sage" look (sage-green accent, warm neutrals) uniformly across intro, capture flow, and Δ-report — rendering only.

**Architecture:** A custom Gradio theme (`EASE_THEME`, a `gr.themes.Soft` with a sage primary `Color`, warm `stone` neutral, system font) handles buttons/cards/inputs/page bg; a small `static/ease.css` (loaded via `gr.Blocks(css=…)`) plus `elem_classes` on key components handles the container width, intro/report/accordion specifics; the two matplotlib chart helpers get re-themed neutrals. No flow/logic/schema/test changes.

**Tech Stack:** Python 3.11, Gradio 6.15.2, matplotlib. Run all commands from the repository folder.

**Verification model (rendering-only — no new unit tests):** each task ends with a build check (`.venv/bin/python -c "import app; app.build_ui(); print('UI OK')"`) and a commit; the final task runs the smoke harness (must stay green) and a preview screenshot pass. Visual correctness is confirmed by screenshot, not assertions.

---

### Task 0: Branch

- [ ] **Step 1: Create the branch off main**

```bash
git checkout main
git checkout -b restyle-calm-sage
git branch --show-current   # expect: restyle-calm-sage
```

---

### Task 1: Theme + global CSS scaffolding + wiring

**Files:**
- Create: `static/ease.css`
- Modify: `app.py` (add `EASE_SAGE` Color + `EASE_THEME` + `_EASE_CSS`; change the `gr.Blocks(...)` call; add `elem_classes` to the intro markdown)

- [ ] **Step 1: Create `static/ease.css`**

```bash
mkdir -p static
```
Create `static/ease.css` with exactly:

```css
.gradio-container { max-width: 980px !important; margin: 0 auto !important; }
.ease-intro h1 { color: #0F6E56; letter-spacing: 0.3px; }
.ease-report h2, .ease-report h3 { color: #0F6E56; }
.ease-report blockquote { background: #FAF3E9; border-left: 4px solid #1D9E75; border-radius: 0; padding: 8px 12px; color: #2C2C2A; margin: 8px 0; }
.ease-report details { background: #F7F5F0; border: 1px solid #D3D1C7; border-radius: 8px; padding: 8px 12px; }
.ease-report th { color: #085041; }
.ease-report table { border-collapse: collapse; }
.ease-accordion .label-wrap span { color: #0F6E56; }
```

- [ ] **Step 2: Add the sage Color, theme, and CSS loader to `app.py`**

After the `OASIS_DIR`/`load_oasis_images` block (just before the `# ─── inference helpers ───` comment, near line 86), add:

```python
# ─────────────────────────── "Calm sage" theme ───────────────────────────
EASE_SAGE = gr.themes.Color(
    c50="#E1F5EE", c100="#9FE1CB", c200="#5DCAA5", c300="#38B591", c400="#1D9E75",
    c500="#178A66", c600="#0F6E56", c700="#0C5A48", c800="#085041", c900="#04342C",
    c950="#022018", name="sage",
)
EASE_THEME = gr.themes.Soft(
    primary_hue=EASE_SAGE,
    neutral_hue="stone",
    font=["system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#F1EFE8",
    block_background_fill="#FFFFFF",
    button_primary_text_color="#FFFFFF",
)
_EASE_CSS = (HERE / "static" / "ease.css").read_text()
```

- [ ] **Step 3: Wire the theme + CSS into `gr.Blocks` and tag the intro**

In `build_ui()`, change line 876 from:

```python
    with gr.Blocks(title="EASE Affect Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(INTRO_MD)
```
to:
```python
    with gr.Blocks(title="EASE Affect Demo", theme=EASE_THEME, css=_EASE_CSS) as demo:
        gr.Markdown(INTRO_MD, elem_classes="ease-intro")
```

- [ ] **Step 4: Build check**

```bash
.venv/bin/python -c "import app; app.build_ui(); print('UI OK')" 2>&1 | grep -E "UI OK|Error|Traceback"
```
Expected: `UI OK`. (A Gradio theme/deprecation warning is fine; a `Traceback` is not.)

- [ ] **Step 5: Commit**

```bash
git add static/ease.css app.py
git commit -m "Restyle: Calm-sage Gradio theme + ease.css scaffolding + wiring"
```

---

### Task 2: Tag components for component-level CSS (report + accordions)

**Files:** Modify `app.py` (`build_ui` — add `elem_classes` to the report markdowns and the three accordions)

> The theme already styles buttons (primary = sage via `primary_hue`), cards, inputs, and the page background. This task wires the CSS hooks the theme can't reach: the report markdown and accordion headers.

- [ ] **Step 1: Tag the report + capture-feedback markdowns**

In `build_ui`, add `elem_classes="ease-report"` to the three result/feedback markdowns:
- line 967: `bl_out = gr.Markdown("Record the **silent-rest** …", elem_classes="ease-report")`
- line 977: `po_out = gr.Markdown("Record the same **silent-rest** …", elem_classes="ease-report")`
- line 982: `report_md = gr.Markdown("Capture both …", elem_classes="ease-report")`

- [ ] **Step 2: Tag the three accordions**

Add `elem_classes="ease-accordion"` to each `gr.Accordion(...)`:
- line 878 (session script): `with gr.Accordion("🗣 Session script …", open=True, elem_classes="ease-accordion"):`
- line 880 (protocol reminder): `with gr.Accordion("📋 EASE Protocol Reminder …", open=False, elem_classes="ease-accordion"):`
- line 926 (image-description task): `with gr.Accordion("🖼 Image-description task …", open=True, elem_classes="ease-accordion"):`

- [ ] **Step 3: Build check**

```bash
.venv/bin/python -c "import app; app.build_ui(); print('UI OK')" 2>&1 | grep -E "UI OK|Error|Traceback"
```
Expected: `UI OK`.

- [ ] **Step 4: Commit**

```bash
git add app.py
git commit -m "Restyle: elem_classes hooks on report markdowns + accordions"
```

---

### Task 3: Recolor the silent-rest countdown widget to sage

**Files:** Modify `app.py` (the inline `gr.HTML(...)` countdown block, ~line 907)

- [ ] **Step 1: Read the current widget**

```bash
sed -n '906,920p' app.py
```
It is a `gr.HTML(f"""…""")` with a bordered `<div>`, a `<button>` (neutral grey), and a count `<span>`.

- [ ] **Step 2: Recolor the inline styles to sage**

Edit the widget's inline CSS so it uses the sage palette: the wrapper border `#9FE1CB` with background `#E1F5EE`; the button background `#1D9E75` with white text; the `<b>` label and count `#085041`. Replace the widget's `<div …>` opening and `<button …>` so they read:

```python
              <div style="margin:6px 0;padding:10px 14px;border:1px solid #9FE1CB;background:#E1F5EE;border-radius:10px;display:inline-block;">
                <b style="color:#085041;">🤫 Silent-rest timer</b>
                <button type="button" style="margin:0 8px;padding:3px 12px;cursor:pointer;background:#1D9E75;color:#FFFFFF;border:none;border-radius:6px;"
```
and the count `<span>` style to `style="font-weight:bold;color:#085041;"`, and the trailing helper `<span>` to `style="color:#5F5E5A;"`. Keep the `onclick` JS and `id="ease-rest-count"` and `{SILENT_REST_SECONDS}` interpolations exactly as they are.

- [ ] **Step 3: Build check + confirm the timer JS is intact**

```bash
.venv/bin/python -c "import app; app.build_ui(); print('UI OK')" 2>&1 | grep -E "UI OK|Error|Traceback"
grep -c "ease-rest-count" app.py   # expect: 1 (id still present)
grep -c "SILENT_REST_SECONDS" app.py  # expect: >=3 (constant + 3 interpolations intact)
```
Expected: `UI OK`, counts as noted.

- [ ] **Step 4: Commit**

```bash
git add app.py
git commit -m "Restyle: sage palette on the silent-rest countdown widget"
```

---

### Task 4: Re-theme matplotlib chart neutrals (status colors unchanged)

**Files:** Modify `app.py` (`empty_plot` ~236, `_fig_to_array` ~228, `_convergence_chart` ~350, `report_figure` ~405)

> Only neutrals change (figure background → warm page tone, title/label text → sage text). The green/gray/amber status dots and arrows stay exactly as they are (semantic).

- [ ] **Step 1: Figure background in `report_figure` and `empty_plot`**

In `report_figure` (line ~410), add the facecolor:
```python
    fig = plt.figure(figsize=(7.2, conv_h + 0.6), constrained_layout=True, facecolor="#F1EFE8")
```
In `empty_plot` (line ~238), add the facecolor and set the hint text color:
```python
    fig, ax = plt.subplots(figsize=(7.0, 3.0), facecolor="#F1EFE8")
```
and in its `ax.text(...)` call change `color="#888"` (or whatever the current hint color is) to `color="#5F5E5A"`.

- [ ] **Step 2: Preserve the background through `_fig_to_array`**

In `_fig_to_array` (line ~228), make `savefig` keep the figure's facecolor:
```python
    fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
```

- [ ] **Step 3: Title + label neutrals in `_convergence_chart`**

In `_convergence_chart`, set the neutral text colors to the sage text tokens (do NOT touch the `_STATUS_COLOR` green/gray/amber). Specifically:
- the `ax.set_title("Convergence across channels …", …)` call (line ~401): add `color="#2C2C2A"`.
- the row-label `ax.text(...)` that currently uses `color="#222"`: change to `color="#2C2C2A"`.
- the tier-label `ax.text(...)` that currently uses `color="#444"`: change to `color="#5F5E5A"`.
- the "toward relaxation →" guide label currently `color="#2e7d32"`: change to `color="#0F6E56"` (align the directional guide to sage; it is a label, not a status dot).

Leave every `_STATUS_COLOR[...]`, the green `#639922`/gray `#888780`/amber `#BA7517` dots, the noise-band gray rectangle, and the "← away" gray label unchanged.

- [ ] **Step 4: Build check + render a sample report image**

```bash
.venv/bin/python test_report.py 2>&1 | tail -2
```
Expected: `RESULT: PASS ✅` (this also writes `/tmp/report_present.png`). Open it and confirm: warm background, sage title text, green/gray/amber dots unchanged.

- [ ] **Step 5: Commit**

```bash
git add app.py
git commit -m "Restyle: warm/sage neutrals on the convergence chart (status colors unchanged)"
```

---

### Task 5: Full verification

- [ ] **Step 1: Smoke harness stays green**

```bash
./run_smoke_test.sh 2>&1 | tail -3
```
Expected: `SMOKE TEST: PASS ✅` (0 failed). Rendering-only change — if any check fails, the restyle altered behavior; investigate before proceeding.

- [ ] **Step 2: Relaunch preview and screenshot the three surfaces**

Using the preview tooling (not bash): stop any running `ease-app`, start it fresh, and screenshot — (a) the intro (sage `EASE` heading, warm page, centered ~980px), (b) the capture flow (sage primary buttons, the sage countdown timer button ticking, the OASIS accordion + stepper), and (c) a rendered Δ-report (sage section headings, the 🛑 banner / caveats as sage callouts, the `<details>` block, the convergence image with warm bg + unchanged green/gray/amber dots). Confirm text contrast is legible throughout.

- [ ] **Step 3: Final commit if any preview-driven tweaks were made**

```bash
git add -A && git commit -m "Restyle: preview verification tweaks" || echo "nothing to commit"
```

---

## Self-Review

**Spec coverage:** palette + theme → Task 1 ✓ · max-width/container/wordmark(intro h1) → Task 1 (CSS + ease-intro) ✓ · buttons (theme `primary_hue`) → Task 1 ✓ · accordions/report markdown hooks → Task 2 ✓ · countdown widget → Task 3 ✓ · matplotlib neutrals, status colors unchanged → Task 4 ✓ · smoke-green + preview screenshots → Task 5 ✓. Guardrails (no logic/schema/flow/test changes) honored — every task is theme/CSS/inline-style/chart-neutral only.

**Placeholder scan:** no TBD/TODO; every code step shows the exact CSS/Python. The `sed`-then-edit steps (Task 3 Step 2, Task 4 Step 3) name the exact current values to replace and the exact replacements — not "adjust appropriately."

**Type/name consistency:** `EASE_SAGE`/`EASE_THEME`/`_EASE_CSS` defined in Task 1 and used in the same task's `gr.Blocks` call. `elem_classes` strings (`ease-intro`, `ease-report`, `ease-accordion`) match exactly between the `app.py` tags (Tasks 1–2) and the selectors in `static/ease.css` (Task 1). `SILENT_REST_SECONDS` and `ease-rest-count` preserved in Task 3. `facecolor`/`get_facecolor` consistent between `report_figure`/`empty_plot` (Task 4 Step 1) and `_fig_to_array` (Task 4 Step 2).
