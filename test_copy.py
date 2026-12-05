#!/usr/bin/env python3
"""House style for the text the page shows (copy only: no measurement changes).

  • no em dash used as punctuation in any string the app can show (app.py, ui_shell.py,
    scoring.py, report_chart.py, marker_meta.py): a string with an em dash and a letter fails.
    A lone "—" (an empty table cell) is allowed; docstrings and comments are not checked.
  • Gradio's own upload-box text is sentence case like the rest of the page: the app passes
    UI.UPLOAD_TEXT_EN to launch(i18n=...), and each key it overrides is one of Gradio's own
    English strings (so a Gradio update that renames a key is caught here).

Run in .venv:  .venv/bin/python test_copy.py
"""
import ast
import os
import re
from pathlib import Path

import gradio

import ui_shell as UI

HERE = Path(__file__).parent
SHOWN = ("app.py", "ui_shell.py", "scoring.py", "report_chart.py", "marker_meta.py")


def _docstrings(tree):
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            first = n.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) \
                    and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def em_dash_prose(path: Path):
    """(line, text) for every non-docstring string constant with an em dash next to words."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = _docstrings(tree)
    bad = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs \
                and "—" in n.value and re.search(r"[A-Za-z]", n.value):
            bad.append((n.lineno, n.value.strip()[:80]))
    return bad


def main() -> int:
    checks = []
    for name in SHOWN:
        bad = em_dash_prose(HERE / name)
        checks.append((f"{name}: no em dash used as punctuation in shown text"
                       + ("" if not bad else f" (line {bad[0][0]}: {bad[0][1]!r})"), not bad))

    # the upload box's own text
    want = {"upload_text.drop_video", "upload_text.click_to_upload"}
    checks.append(("UPLOAD_TEXT_EN overrides the upload box's drop and click lines",
                   set(UI.UPLOAD_TEXT_EN) == want))
    checks.append(("…in sentence case (only the first letter capital)",
                   all(v[:1].isupper() and v[1:] == v[1:].lower() for v in UI.UPLOAD_TEXT_EN.values())))
    assets = Path(os.path.dirname(gradio.__file__)) / "templates" / "frontend" / "assets"
    core = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in assets.glob("core-*.js"))
    checks.append(("…and both keys are Gradio's own English strings (Click to Upload, Drop Video Here)",
                   "click_to_upload:`Click to Upload`" in core and "drop_video:`Drop Video Here`" in core))
    src = (HERE / "app.py").read_text(encoding="utf-8")
    checks.append(("app.py launches with i18n=gr.I18n(en=UI.UPLOAD_TEXT_EN)",
                   "i18n=gr.I18n(en=UI.UPLOAD_TEXT_EN)" in src))

    print("── Page copy: house style ──")
    ok = True
    for name, passed in checks:
        print(f"  {'✓' if passed else '✗ FAIL'} {name}")
        ok = ok and passed
    print(f"\nRESULT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
