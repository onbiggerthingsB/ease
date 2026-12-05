# EASE Web Restyle — "Calm sage" (Gradio theme + CSS)

**Date:** 2026-06-16 · **Branch base:** `main` · **App:** local Gradio 6.15.2 webapp (`app.py`)

A **rendering-only** visual restyle of the EASE clinical-trial app into a calm, cohesive "Calm sage" look, applied **uniformly** across the whole app. Implemented as a custom Gradio **theme** + a small **CSS file** — no changes to flow, logic, channels, schema, the report's structure, REDCap gating, the OASIS loader, or raw-clip deletion.

## Goal & constraints
- One cohesive visual system across the intro, the participant capture flow, and the Δ-report — restful, legible, professional, **clinically appropriate** (participants seek relaxation; nothing aggressive/distressing).
- **Restyle Gradio only** (chosen over a custom-frontend rebuild): keep all capture/report machinery and tests intact. Bounded by Gradio's DOM.
- Preserve the spec-mandated results behavior: evidence hierarchy (primary self-report → convergence → detail), honesty caveats, **no emotion labels**, semantic noise-floor colors on the convergence panel.
- Preserve accessibility: text ≥ WCAG AA contrast, no font below 12px, focus states intact.

## Palette — Calm sage
| Token | Value | Use |
|---|---|---|
| accent | `#1D9E75` | primary buttons, links, section headings, wordmark |
| accent-hover | `#0F6E56` | button hover/active |
| accent-fill | `#E1F5EE` | pills, light callouts, accordion headers |
| accent-text | `#085041` | text on `accent-fill` |
| page bg | `#F1EFE8` | app background (warm neutral) |
| surface | `#FFFFFF` | cards, recorders, report panel |
| border | `#D3D1C7` (soft) | 0.5–1px borders |
| text | `#2C2C2A` | primary text |
| text-muted | `#5F5E5A` | secondary/hints |
| **semantic — convergence (UNCHANGED meaning)** | green `#639922` · gray `#888780` · amber `#BA7517` | toward relaxation · within noise · away |

Dark-mode is not required (the app launches light; participants/RAs use it in a controlled setting) — design for light mode, keep contrast high.

## Typography & layout
- Clean sans throughout — system/Inter stack (`gr.themes` `font=` + CSS fallback). Calm sizing; body line-height ~1.6.
- Centered **max-width ≈ 960px** container (`.gradio-container`), generous vertical rhythm, more padding on cards.
- A small **"EASE" wordmark** at the top in the accent (a `gr.HTML`/`gr.Markdown` header element), sentence-case tagline.

## Components (uniform restyle)
- **Buttons:** primary = filled sage (`Analyze baseline →`, `Analyze post →`, `Generate Δ report`); secondary = sage outline (`Reset session`).
- **Accordions:** session-script card, protocol reminder, OASIS image-description panel — sage header tint, soft border, rounded.
- **OASIS stepper:** `← Prev / Next → / ↺ Restart` buttons + caption styled to match; image framed in a soft card.
- **Silent-rest countdown widget** (existing inline `gr.HTML`): recolor button + count to sage (currently neutral grey).
- **Recorders:** label styling, rounded frame, the `① SILENT REST` / `② IMAGE-DESCRIPTION` headers in accent.
- **Δ-report** (`gr.Markdown`): CSS styles its `h2/h3` (accent), the 🛑 PRIMARY-ENDPOINT banner as a warning callout, the "✅ Captured" line as a success pill, the `<details>` per-channel block, and the tally table. Content/wording/order **unchanged**.
- **Convergence chart image** (`report_figure` matplotlib PNG): **keep the three status colors exactly** (green `#639922` / gray `#888780` / amber `#BA7517` — semantic, do not retint). Only restyle the chart's *neutrals*: figure background to the warm page tone and title/axis text to the text token. (Cosmetic only — the noise-floor logic, row content, and status encoding are unchanged.)
- **Status/empty plot** (`empty_plot()`): match background/font.

## Implementation shape (for the plan)
- **New file `static/ease.css`** — the stylesheet. Target components **robustly** via `elem_id` / `elem_classes` added in `build_ui` (preferred over guessing Gradio's internal class names, which are version-specific), plus a few stable globals (`.gradio-container` max-width, the wordmark).
- **`EASE_THEME`** in `app.py` — a `gr.themes.Soft(...)` (or `Base`) configured with a green/teal primary hue (custom `gr.themes.utils.colors` Color built from the teal ramp), warm neutral, rounded radius, and the sans font; `.set(...)` for button/border tokens where the theme reaches.
- **Wire:** `gr.Blocks(title=…, theme=EASE_THEME, css=Path("static/ease.css").read_text())`. Add `elem_classes`/`elem_id` to: the wordmark, primary/secondary buttons, the accordions, the OASIS panel, the report markdown, the countdown HTML.
- **Matplotlib:** small palette constants in the chart functions for **neutrals only** (figure facecolor, title/axis text color) — set to the sage page/text tokens. The status green/gray/amber stay as their existing semantic hexes.

## Out of scope / guardrails
- No changes to `do_analyze`, clip→channel routing, channels, schema (`schema_version` stays 4), REDCap/self-report gating, the 🛑 banner *logic*, face/no-face gating, `load_oasis_images`, or raw-clip deletion.
- No change to the **content, wording, order, or hierarchy** of the Δ-report — only its CSS/visual presentation.
- No new dependencies, no build system, no custom frontend, no Zoom, no dark-mode requirement.
- Not a custom-frontend rebuild (explicitly rejected in scoping).

## Verification
- `./run_smoke_test.sh` still **PASS** (rendering-only change; no test should need editing — if `test_report.py` asserts on exact strings, confirm they're unaffected since wording is unchanged).
- `app.build_ui()` imports/constructs without error; `static/ease.css` loads.
- Relaunch the preview and screenshot: intro/wordmark, the capture flow (silent-rest + countdown + OASIS stepper), and a rendered Δ-report — confirm the sage system is applied uniformly, the convergence dots still read green/gray/amber, the 🛑 banner and "Captured" pill render, and text contrast is legible.
