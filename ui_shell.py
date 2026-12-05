"""EASE page shell — the plain-language page copy and two small helpers behind app.build_ui().

Kept out of app.py so the wording researchers read (header, step titles, clip labels, the
"How this works" panel) lives in one place, away from the analysis code, and so the per-card
status line and the launch-port override can be tested without starting Gradio.

Nothing here measures, saves or deletes anything. card_status_html() and the two status_after_*
helpers only read what do_analyze() already put in the session state (the channel statuses, the
entry's time stamp and its `saved` flag); clip_deleted() only asks whether an upload slot's clip
is still on disk (status_after_analyze() asks it about the card's two slots); launch_port() only
reads the EASE_PORT environment variable and launch_inbrowser() only whether EASE_VERSION is set;
app_version() / header_html() / about_html() only read EASE_VERSION and the install report the
EASE manager's launcher points EASE_INSTALL_REPORT at (version, pipeline epoch and install
fingerprint for the header and the closed "About this install" panel — no paths shown).

STATUS LINE — why the upload step remembers the entry it saw. An Analyze click that is refused
(no Participant ID) or fails leaves the session state as it was, so the status cannot be read
off the state alone: status_after_upload() records the result entry present when a new clip
arrived ("seen"), and status_after_analyze() only clears the "new clip not analyzed yet" note
once do_analyze has actually REPLACED that entry. When the entry was not replaced but the card's
clips are gone from disk (do_analyze deletes them even when it fails), the line says the clips
were deleted and must be uploaded again — the marker remembers that ("deleted") until the next
upload, so it survives the slots being emptied. A result that was analyzed but could not be
saved to runs/ never shows "Analyzed ✓" (and says to upload the clips again: they are gone too).
The line also reads, through scoring.timepoint_qc, the entry's face frame counts and description
clip length: a capture that already fails a v2 blocking check says so, and to re-record while
the participant is still there.

REPORT ON SCREEN. report_basis() records which results a generated report was built from (the
before / after entries' time stamps); report_is_stale() is True once an Analyze has replaced
either of them, and the page then swaps the old headline, table and details for one line
(REPORT_STALE_MD) — stale verdicts never sit next to fresh card statuses.

CLIP SLOTS AFTER ANALYZE. do_analyze() deletes the clips it was given as soon as it has run on
them — after a completed analysis, and also after one that failed partway (raw video is never
kept, whatever the outcome; the master recordings stay in the camera app's folder). The page
then empties exactly the upload slots whose clip is gone from disk (clip_deleted()), so it never
shows a preview of a clip that no longer exists, and every message that asks for another Analyze
says to upload both clips again (REANALYZE_NOTE). Emptying the slots is the LAST step after
Analyze, so a click in between can still send the deleted paths: the Analyze button's handler
(app.analyze_card) refuses a slot whose clip is gone (CLIPS_GONE_MD) — nothing analyzed, saved or
deleted. A refused Analyze (no Participant ID) deletes nothing: its slots keep their clips so the
operator can fix the ID and press Analyze again.
"""

from __future__ import annotations

import html
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path

import scoring  # timepoint_qc: the v2 checks one capture can already fail (pure, stdlib only)

# ─────────────────────────── page copy ───────────────────────────

PAGE_TITLE = "EASE · Face & Voice Markers"

# {version} is filled by header_html() — the installed version, or "dev" in a checkout.
HEADER_TEMPLATE = """
<div class="ease-header-inner">
  <h1>EASE · Face &amp; Voice Markers <span class="ease-version">Version {version}</span></h1>
  <p class="ease-lede">Upload a participant’s before- and after-massage recordings to compare
  their face and voice markers.</p>
  <p class="ease-privacy">Runs on this computer · clips are deleted after analysis</p>
</div>
"""

STEP_TITLES = {
    "participant": "Step 1 · Participant",
    "recordings": "Step 2 · Recordings",
    "results": "Step 3 · Results",
}

PARTICIPANT_LABEL = "Participant ID"
PARTICIPANT_PLACEHOLDER = "e.g. EASE-014"
PARTICIPANT_INFO = "Required. Use the same study ID for the before and after recordings."

# Card per timepoint, keyed by the label do_analyze() stores results under.
CARD_TITLES = {"baseline": "Before massage", "post": "After massage"}
ANALYZE_LABELS = {"baseline": "Analyze before", "post": "Analyze after"}

CLIP_LABELS = {
    "silent": "Silent clip · face · ~20 s",
    "reading": "Picture description · voice · ~2 min",
}
# Upload drop-zone height (px). Compact so both cards fit on a laptop screen; it is also the
# preview height once a clip is uploaded.
CLIP_SLOT_HEIGHT = 200

REPORT_BUTTON = "Generate report"
DOWNLOAD_BUTTON = "Download CSV"
RESET_BUTTON = "Reset session"

CSV_NOTE = ("The CSV is de-identified: before, after and change rows of numbers only, "
            "with no clips or file names.")
RESET_NOTE = ("Between participants: clears this page and deletes any clips not yet analyzed. "
              "Saved results stay on this computer.")

REPORT_PLACEHOLDER_MD = ("Analyze both the **before** and **after** recordings, then press "
                         "**Generate report**.")
CHART_PLACEHOLDER = "The before → after chart appears here when you generate the report."
REPORT_STALE_MD = "Results changed. Press **Generate report**."
# do_analyze deletes a card's clips after every Analyze, also one that failed: any message asking
# for another Analyze ends with this (re-analyzing replaces the card's whole result, so both).
REANALYZE_NOTE = ("Clips are deleted after every Analyze, also one that did not finish. To analyze "
                  "again, upload **both** clips again from the camera app’s folder.")
# The Analyze button's answer when a slot still names a clip that is gone (usually a click before
# the slots were emptied after the previous Analyze): nothing is analyzed, saved or deleted.
CLIPS_GONE_MD = ("**Nothing was analyzed:** this card’s clips are no longer on this computer, so "
                 "nothing on the card changed. " + REANALYZE_NOTE)
# The chart's name for screen readers (alt text) and the API; not drawn on the page, where
# Gradio's label badge would cover the chart's own first title.
CHART_LABEL = "Before → after chart"

# Gradio's own upload-box text is Title Case ("Drop Video Here", "Click to Upload"); the rest of
# the page is sentence case. launch(i18n=...) overrides those built-in strings (English only: the
# lab's laptops run in English; another browser language keeps Gradio's own translation).
UPLOAD_TEXT_EN = {
    "upload_text.drop_video": "Drop a video here",
    "upload_text.click_to_upload": "Click to upload",
}

HOW_IT_WORKS_TITLE = "How this works"
HOW_IT_WORKS_MD = """
**Recordings.** At each time point the participant makes two short recordings in the laptop’s
built-in camera app, set up the same way before and after the massage. Upload them here; this
page does not record.

**What each clip is used for.** Each channel reads only its own clip. If a clip is missing, that
channel shows as n/a; it is never read from the other clip.

- **Silent clip (~20 s, no talking) → face.**
  [OpenFace 3.0](https://github.com/CMU-MultiComp-Lab/OpenFace-3.0) gives each facial action unit
  (AU) an uncalibrated occurrence score from 0 to 1 (higher = more evidence the AU is present),
  averaged over the clip. The face marker is a brow/forehead composite (AU01, AU04, AU09); at rest
  it mostly reflects AU01, the inner-brow raise. Talking moves the face, so the face is read only
  from this clip. MediaPipe also measures brow geometry on the same frames, shown in the report
  details as exploratory and never counted.
- **Picture description (~2 min: six pictures, ~20 s each) → voice.** The participant describes
  the same six pictures aloud, in the same order, before and after.
  [openSMILE](https://github.com/audeering/opensmile) extracts the eGeMAPS voice features: pitch,
  loudness and voice quality.

**How the change is scored.** One marker per channel is scored: the brow/forehead composite for
the face and pitch for the voice, lower = calmer, each against a rule-of-thumb band. A channel
whose before/after pair fails a quality check is shown but not scored. The other features are
described, never counted.

**Licences.** OpenFace 3.0 and openSMILE are both licensed for non-commercial research use only.
MediaPipe and its face-landmarker model are Apache-2.0.

**Data handling.** Everything runs on this computer. Each clip is deleted right after it is
analyzed; only the resulting numbers are saved. The CSV holds numbers only. Keep the master
recordings as the IRB plan requires.

**Timing.** Each Analyze takes about 10–30 seconds.

**Reading the results.** These are exploratory markers (measurable signals, not emotions) in a
research readout, not a clinical instrument.
"""


# ─────────────────────────── per-card status line ───────────────────────────

# Plain words for each non-"ok" channel status that do_analyze() can record.
_FACE_STATUS_WORDS = {
    "no clip": "face: no silent clip",
    "no face": "face: no face found",
    "backend error": "face: face engine error",
    "ok (speech detected)": "face: speech heard in the silent clip",
}
_VOICE_STATUS_WORDS = {
    "no clip": "voice: no description clip",
    "no audio": "voice: no audio in the description clip",
    "backend error": "voice: voice engine error",
    "no voiced speech": "voice: no speech heard in the description clip (check the microphone)",
}


def _warnings(entry: Mapping) -> list[str]:
    """Plain-language reasons this timepoint's analysis is not fully clean ([] if it is)."""
    out = []
    for key, words, channel in (("face_status", _FACE_STATUS_WORDS, "face"),
                                ("voice_status", _VOICE_STATUS_WORDS, "voice")):
        status = entry.get(key)
        if status is None or status == "ok":
            continue
        out.append(words.get(status, f"{channel}: {status}"))
    return out


# The card's label → the word scoring uses for that timepoint.
_WHEN = {"baseline": "before", "post": "after"}
RERECORD_NOTE = "this capture will not be scored as it is: re-record now, while the participant is here"


def _blocking_qc(entry: Mapping, label: str) -> list[str]:
    """scoring.timepoint_qc's messages for this card's capture (lower-case, for a list)."""
    msgs = scoring.timepoint_qc(dict(entry), _WHEN.get(label, "before"))
    return [m["message"][:1].lower() + m["message"][1:] for m in msgs]


def _status_div(kind: str, text: str) -> str:
    return (f'<div class="ease-status ease-status--{kind}" role="status">'
            f"{html.escape(text)}</div>")


# ── saved results for the ID typed (resume after a refresh or a restart) ──
LOAD_SAVED_LABEL = "Load saved results"
_TP_WORDS = {"baseline": "before", "post": "after"}


def fmt_capture_time(iso) -> str:
    """'2026-12-05T14:02:03.1' → '5 Dec 2026, 14:02' (the text as it is if it is not a time)."""
    from datetime import datetime
    try:
        t = datetime.fromisoformat(str(iso))
    except (TypeError, ValueError):
        return str(iso)
    return f"{t.day} {t:%b %Y, %H:%M}"


def saved_notice_html(participant: str, times: Mapping, skipped: int = 0) -> str:
    """The notice under the ID: which saved results this session can load, and when each was
    analyzed; and how many saved files for the ID could not be used."""
    parts = []
    if times:
        each = "; ".join(f"{_TP_WORDS[lb]} massage analyzed {fmt_capture_time(times[lb])}"
                         for lb in ("baseline", "post") if lb in times)
        parts.append(f"<p>Saved results for <b>{html.escape(participant)}</b> are on this computer: "
                     f"{html.escape(each)}. Load them to make the report without analyzing again.</p>")
    if skipped:
        files = "1 saved file" if skipped == 1 else f"{skipped} saved files"
        parts.append(f'<p class="ease-saved-skipped">{files} for this ID could not be loaded '
                     "(unreadable, or saved by a different EASE version).</p>")
    return f'<div class="ease-saved" role="status">{"".join(parts)}</div>' if parts else ""


def saved_loaded_html(participant: str, loaded: list, state: Mapping | None) -> str:
    """The notice after Load: what was loaded, and the next step."""
    what = " and ".join(_TP_WORDS[lb] for lb in loaded)
    noun = "results" if len(loaded) > 1 else "result"
    missing = [lb for lb in ("baseline", "post") if not isinstance((state or {}).get(lb), Mapping)]
    nxt = ("Press Generate report to see the change." if not missing
           else f"Analyze the {_TP_WORDS[missing[0]]} recording, then press Generate report.")
    return (f'<div class="ease-saved" role="status"><p>Loaded the saved {what} {noun} for '
            f"<b>{html.escape(participant)}</b>. {nxt}</p></div>")


def loaded_card_md(label: str, iso) -> str:
    """A card's message after its result was loaded from this computer."""
    return (f"**{CARD_TITLES.get(label, label)}: loaded.** Analyzed {fmt_capture_time(iso)} and saved "
            "on this computer. Its clips were deleted after that analysis, so to replace this result, "
            "upload both clips again and analyze.")


def card_running_html(stage: str | None, seconds: float) -> str:
    """The card's status line while its Analyze runs: the step it is on (do_analyze's own words,
    e.g. "Step 1 of 3 · reading the face in the silent clip") and the whole seconds so far. No
    percentage: the steps take very different times."""
    return _status_div("running", f"{stage or 'Starting the analysis'} · {int(seconds)} s")


def card_status_html(state: Mapping | None, label: str, stale: bool = False) -> str:
    """One-line status for a before/after card, as HTML for a gr.HTML component.

    `label` is "baseline" or "post" (the key do_analyze() stores the result under).
      • no result yet                → "Not analyzed yet"
      • result NOT saved to disk     → "Analyzed, but NOT saved …" (never a tick)
      • stale=True and a result exists (a new clip was uploaded after the last Analyze)
                                     → says the report still uses the earlier result
      • result, both channels "ok"   → "Analyzed ✓"
      • result, any other status, or a check scoring v2 will block this capture on whatever the
        other timepoint looks like (too few face frames, a face in too few frames, a description
        clip too short — scoring.timepoint_qc)
                                     → "Analyzed with warnings — <reasons>" (+ "re-record now")
    The words carry the meaning; the CSS class only adds a coloured dot.
    """
    entry = (state or {}).get(label)
    if not isinstance(entry, Mapping):
        return _status_div("idle", "Not analyzed yet")
    if entry.get("saved") is False:
        # do_analyze deleted the clips all the same, so "analyze again" means uploading them again
        return _status_div("error", "Analyzed, but NOT saved to this computer. See the message "
                                    "below, fix it, then upload the clips again and analyze again")
    if stale:
        return _status_div("stale", "New clip not analyzed yet; the report still uses the earlier result")
    reasons = _warnings(entry)
    blocking = _blocking_qc(entry, label)
    if blocking:
        return _status_div("warn", "Analyzed with warnings: " + "; ".join(reasons + blocking)
                           + ". " + RERECORD_NOTE[:1].upper() + RERECORD_NOTE[1:] + ".")
    loaded = " · loaded from this computer" if entry.get("loaded") else ""
    if reasons:
        return _status_div("warn", "Analyzed with warnings: " + "; ".join(reasons) + loaded)
    return _status_div("ok", "Analyzed ✓" + loaded)


def _entry_time(state: Mapping | None, label: str):
    entry = (state or {}).get(label)
    return entry.get("time") if isinstance(entry, Mapping) else None


def status_after_upload(state: Mapping | None, label: str) -> tuple[str, dict]:
    """A new clip landed in this card: (status html, pending marker). The marker remembers which
    result entry was current ("seen": its time stamp, or None), so a later Analyze can tell
    whether it actually replaced it."""
    return card_status_html(state, label, stale=True), {"seen": _entry_time(state, label)}


CLIPS_DELETED_STATUS = "Not analyzed: the clips were deleted, so upload them again"


def status_after_analyze(state: Mapping | None, label: str, pending: Mapping | None,
                         clips=()) -> tuple[str, dict | None]:
    """After an Analyze click: (status html, pending marker to keep). `clips` are the card's two
    upload slots as they were for that click (before the page empties them).

    If a clip was uploaded (pending) and the result entry is still the one seen at upload, the
    click was refused or failed — the new clip is still not analyzed, and the marker is kept:
      • a slot's clip is gone from disk (do_analyze failed partway, which deletes the clips all
        the same), or an earlier click found that ("deleted" in the marker, kept until the next
        upload, because the slots are emptied meanwhile) → "Not analyzed — the clips were deleted;
        upload them again" (+ that the report still uses the earlier result, when there is one);
      • otherwise (refused: the clips are still in their slots) → the "new clip not analyzed
        yet" note, or "Not analyzed. See the message below" when there is no earlier result.
    Otherwise the entry was replaced: the normal status, marker cleared."""
    entry = (state or {}).get(label)
    if isinstance(pending, Mapping) and _entry_time(state, label) == pending.get("seen"):
        keep = dict(pending)
        if keep.get("deleted") or any(clip_deleted(c) for c in (clips or ())):
            keep["deleted"] = True
            if isinstance(entry, Mapping):
                return (_status_div("warn", CLIPS_DELETED_STATUS + " (the report still uses the earlier "
                                            "result)"), keep)
            return _status_div("warn", CLIPS_DELETED_STATUS), keep
        if isinstance(entry, Mapping):
            return card_status_html(state, label, stale=True), keep
        return _status_div("warn", "Not analyzed. See the message below"), keep
    return card_status_html(state, label), None


def report_basis(state: Mapping | None) -> tuple:
    """Which results a report is built from: the before and after entries' time stamps (None
    for a timepoint not analyzed yet). Recorded when the report is generated."""
    return (_entry_time(state, "baseline"), _entry_time(state, "post"))


def report_is_stale(state: Mapping | None, basis) -> bool:
    """True when a report is on screen (`basis` = report_basis() at the time it was generated)
    and an Analyze has since replaced the before or the after result. A refused or failed Analyze
    leaves both entries — and so the report — as they were; no report on screen (basis None,
    e.g. after Reset session) is never stale."""
    return basis is not None and tuple(basis) != report_basis(state)


# ─────────────────────────── clip slots after Analyze ───────────────────────────


def clip_deleted(path) -> bool:
    """True when an upload slot held a clip that is no longer on disk: the page then empties
    that slot. Run after an Analyze click — do_analyze deletes the clips it was given once it has
    run (completed or failed partway), while a refused Analyze deletes nothing. An empty slot, or
    a clip still on disk (a refused Analyze, or a deletion that failed and was logged as
    WARNING PHI), is False: the slot is left as it is, so it always shows what is on disk."""
    if not path:
        return False
    try:
        return not Path(path).exists()
    except (OSError, TypeError, ValueError):
        return False


# ─────────────────────────── version + "About this install" ───────────────────────────
# The EASE manager's `start` passes EASE_VERSION (the installed version) and EASE_INSTALL_REPORT
# (data/install_reports/current.json, written by the install / update check). A checkout run
# without them shows "dev" and "not installed via the manager". Only the version, the pipeline
# epoch and the fingerprint are shown — never the report's location (it holds the user name).

DEV_VERSION = "dev"
ABOUT_TITLE = "About this install"
NOT_MANAGED = "not installed via the manager"
REPORT_UNREADABLE = "the install report could not be read"
# The measurements move in about the 6th significant digit with the processor's core count (the
# face engine's CPU arithmetic), and the fingerprint rounds to 6 digits: only laptops of the same
# model are promised the same one. Each update is checked against the same laptop's own values.
ABOUT_NOTE = ("The install fingerprint sums up this laptop’s measurements of the built-in test "
              "clips, taken by the check that runs at every install and update. Laptops of the same "
              "model on the same version should show the same fingerprint; a laptop with a different "
              "processor can differ in the last digits of a measurement, and so in the fingerprint.")
# gate.fingerprint() writes 8 upper-case hex characters; anything that is not hex is not shown.
_FINGERPRINT_RE = re.compile(r"[0-9A-Fa-f]{8,64}")


def app_version(environ: Mapping[str, str] | None = None) -> str:
    """The running version: EASE_VERSION when set (and not blank), otherwise "dev"."""
    env = os.environ if environ is None else environ
    return (env.get("EASE_VERSION") or "").strip() or DEV_VERSION


def header_html(version: str) -> str:
    """The page header with the version (HTML-escaped) next to the title."""
    return HEADER_TEMPLATE.format(version=html.escape(version))


def _install_fingerprint(version: str, report_path) -> str:
    """Plain text for the "Install fingerprint" row (never raises, never shows a path)."""
    if not report_path:
        return NOT_MANAGED
    path = Path(report_path)
    try:
        if not path.is_file():
            return NOT_MANAGED
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return REPORT_UNREADABLE
    fp = report.get("fingerprint") if isinstance(report, dict) else None
    if not isinstance(fp, str) or not _FINGERPRINT_RE.fullmatch(fp.strip()):
        return REPORT_UNREADABLE
    fp = fp.strip().upper()
    recorded_for = report.get("version")
    if isinstance(recorded_for, str) and recorded_for.strip() and recorded_for.strip() != version:
        return f"{fp} (recorded for version {recorded_for.strip()})"
    return fp


def about_html(version: str, pipeline_epoch: str, report_path) -> str:
    """Body of the closed "About this install" panel: version, pipeline epoch and the install
    fingerprint from the install report at `report_path` (None, or no file there → "not
    installed via the manager"; an unreadable report says so). Every value is HTML-escaped."""
    rows = (("Version", version),
            ("Pipeline epoch", pipeline_epoch),
            ("Install fingerprint", _install_fingerprint(version, report_path)))
    items = "\n".join(f"  <dt>{html.escape(k)}</dt><dd>{html.escape(str(v))}</dd>" for k, v in rows)
    return (f'<dl class="ease-about-list">\n{items}\n</dl>\n'
            f'<p class="ease-about-note">{html.escape(ABOUT_NOTE)}</p>\n')


# ─────────────────────────── launch port ───────────────────────────

DEFAULT_PORT = 7860


def launch_port(environ: Mapping[str, str] | None = None) -> int:
    """Port for demo.launch(): EASE_PORT when set (so a second copy can be previewed without
    touching the app already running on 7860), otherwise 7860.

    A malformed or out-of-range EASE_PORT raises ValueError instead of quietly falling back
    to 7860, which would collide with the running app.
    """
    env = os.environ if environ is None else environ
    raw = (env.get("EASE_PORT") or "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        raise ValueError(f"EASE_PORT must be a whole number from 1 to 65535 (got {raw!r}).") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"EASE_PORT must be a whole number from 1 to 65535 (got {port}).")
    return port


def launch_inbrowser(environ: Mapping[str, str] | None = None) -> bool:
    """inbrowser= for demo.launch(): a developer run (`python app.py`) opens a browser tab, but
    not when the EASE manager started the app (EASE_VERSION set and not blank) — its `start`
    opens EASE's own Edge app window (or the default browser) itself, so a second tab would only
    confuse a colleague."""
    env = os.environ if environ is None else environ
    return not (env.get("EASE_VERSION") or "").strip()
